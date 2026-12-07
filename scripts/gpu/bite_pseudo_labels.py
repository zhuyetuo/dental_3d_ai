"""Bite2Text 真实口扫的伪标签：现有分割模型 + 医生报告约束，给分割模型当额外训练数据。

1. split：按病人把 truth.json 分成训练 / 测试两半（有缺牙的病人、没提缺牙的病人各自对半分，固定种子），
   写 runs/real_missing/split.json。测试半以后用 eval_real_missing --patients 评估，训练半才拿来做伪标签。
2. make：训练半里报告“干净”的病人（没有乳牙滞留、没有其他牙位描述），每个颌：
   摆正朝向 → 深度模型分割 → 和网页同样的后处理（编号纠错、去小岛、合并被切开的牙）→ 牙弓顺序有警告的颌丢掉；
   每个象限按现有牙号排序，应有的牙 = 1–7 号去掉报告确认缺的；
     分出来的牙数 == 应有牙数：按顺序改成应有的牙号；
     多一颗且模型把最后一颗标成 8 号：前面按顺序改，8 号保留；
     其他情况：整个颌丢掉（没把握）。
   通过的颌写成标准朝向 OBJ + 逐顶点 FDI 标签，目录结构和 Teeth3DS 一样，`deep cache --extra-dir` 直接读。

    cd ml && ../.venv/bin/python ../scripts/gpu/bite_pseudo_labels.py split
    cd ml && ../.venv/bin/python ../scripts/gpu/bite_pseudo_labels.py make --out ../data/bite_pseudo --workers 4
"""
import argparse
import json
import multiprocessing as mp
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZIP = Path.home() / "zyt/dental_data/Bite2Text.zip"
TRUTH = ROOT / "runs/real_missing/truth.json"
SPLIT = ROOT / "runs/real_missing/split.json"
MODEL = ROOT / "models/segmentation/deep.pt"
UPPER_Q = (1, 2)


def jaw_of(fdi: int) -> str:
    return "upper" if fdi // 10 in (1, 2, 5, 6) else "lower"


def clean(t: dict) -> bool:
    return not t["primary_in_place"] and not t["other_mentions"]  # sentences 只是缺牙的原句，不用来筛


def do_split() -> None:
    truth = json.loads(TRUTH.read_text())
    rng = np.random.default_rng(20261119)
    out = {"train": [], "test": []}
    for group in ([p for p, t in truth.items() if t["missing"]], [p for p, t in truth.items() if not t["missing"]]):
        group = sorted(group)
        perm = rng.permutation(len(group))
        half = len(group) // 2
        out["train"] += [group[i] for i in perm[:half]]
        out["test"] += [group[i] for i in perm[half:]]
    out = {k: sorted(v) for k, v in out.items()}
    SPLIT.write_text(json.dumps(out, indent=1))
    n_miss = lambda ps: sum(len(truth[p]["missing"]) for p in ps)
    print(f"训练半 {len(out['train'])} 人（确认缺牙 {n_miss(out['train'])} 颗），测试半 {len(out['test'])} 人（{n_miss(out['test'])} 颗）")


PHANTOM_H = 4.5  # mm：高出牙龈不到这么多的“牙”是缺牙区的牙龈被认成了牙（真牙冠一般 6 mm 以上）


def drop_phantom(labels: np.ndarray, verts: np.ndarray, jaw: str, missing: set[int]):
    """多分出 1 颗的象限里，正好有一块高度 < PHANTOM_H 的：改成牙龈。返回 (新标签, 改了哪些)。"""
    labels = labels.copy()
    gum_z = np.median(verts[labels == 0][:, 2]) if (labels == 0).any() else 0.0
    dropped = []
    for q in ((1, 2) if jaw == "upper" else (3, 4)):
        present = sorted(int(v) for v in np.unique(labels) if v and v // 10 == q)
        expected = [q * 10 + i for i in range(1, 8) if q * 10 + i not in missing]
        if len(present) != len(expected) + 1:
            continue
        low = [f for f in present if np.percentile(np.abs(verts[labels == f][:, 2] - gum_z), 95) < PHANTOM_H]
        if len(low) == 1:
            labels[labels == low[0]] = 0
            dropped.append(low[0])
    return labels, dropped


def relabel(labels: np.ndarray, jaw: str, missing: set[int]):
    """返回 (新标签, 是否改动) 或 (None, 原因)。"""
    new = labels.copy()
    changed = False
    for q in ((1, 2) if jaw == "upper" else (3, 4)):
        present = sorted(int(v) for v in np.unique(labels) if v and v // 10 == q)
        expected = [q * 10 + i for i in range(1, 8) if q * 10 + i not in missing]
        if len(present) == len(expected):
            target = expected
        elif len(present) == len(expected) + 1 and present[-1] % 10 == 8:
            target = expected + [q * 10 + 8]
        else:
            return None, f"q{q} 分出 {len(present)} 颗，应有 {len(expected)}"
        for src, dst in zip(present, target):
            if src != dst:
                new[labels == src] = dst
                changed = True
    return new, changed


_SEG = None


def _one(job):
    pid, jaw, missing, out_dir = job
    global _SEG
    import trimesh

    from dental_ai.cache import CachingSegmenter, file_version
    from dental_ai.io import save_labels
    from dental_ai.orientation import OrientedSegmenter
    from dental_ai.pipeline import check_arch_order, correct_numbering, merge_split_teeth, remove_small_islands
    from dental_ai.segmentation.deep import DeepSegmenter

    if _SEG is None:
        _SEG = OrientedSegmenter(CachingSegmenter(DeepSegmenter(str(MODEL)), file_version(str(MODEL))))
    row = {"patient": pid, "jaw": jaw, "missing": sorted(missing)}
    try:
        z = zipfile.ZipFile(ZIP)
        with tempfile.NamedTemporaryFile(suffix=".stl") as tmp:
            tmp.write(z.read(f"{pid}/ios/ios_{jaw}.stl"))
            tmp.flush()
            mesh = trimesh.load(tmp.name)
        labels = _SEG.predict(mesh, jaw)
        canon = _SEG.last.apply(mesh)
        numbering = correct_numbering(mesh, labels, jaw, canonical_vertices=canon.vertices)
        labels = remove_small_islands(mesh, numbering.labels)
        labels, _ = merge_split_teeth(mesh, labels, jaw, points=canon.vertices)
        if check_arch_order(mesh, labels, jaw):
            row["skip"] = "牙弓顺序有警告"
            return row
        labels, dropped = drop_phantom(np.asarray(labels), np.asarray(canon.vertices), jaw, missing)
        row["phantom"] = dropped
        new, info = relabel(labels, jaw, missing)
        if new is None:
            row["skip"] = info
            return row
        row["changed"] = bool(info) or bool(dropped)
        d = Path(out_dir) / pid
        d.mkdir(parents=True, exist_ok=True)
        canon.export(d / f"{pid}_{jaw}.obj")
        save_labels(d / f"{pid}_{jaw}.json", new, jaw, pid)
        # 导出再读回的顶点数要一致，否则标签对不上
        n_v = sum(1 for line in open(d / f"{pid}_{jaw}.obj") if line.startswith("v "))
        assert n_v == len(new), f"导出顶点 {n_v} != 标签 {len(new)}"
        row["ok"] = True
    except Exception as exc:
        row["skip"] = f"出错 {type(exc).__name__}: {exc}"[:200]
    return row


def do_make(out: Path, workers: int, limit: int | None) -> None:
    truth = json.loads(TRUTH.read_text())
    split = json.loads(SPLIT.read_text())
    names = set(zipfile.ZipFile(ZIP).namelist())
    jobs = []
    for pid in split["train"]:
        t = truth[pid]
        if not clean(t):
            continue
        for jaw in ("upper", "lower"):
            if f"{pid}/ios/ios_{jaw}.stl" in names:
                jobs.append((pid, jaw, {f for f in t["missing"] if jaw_of(f) == jaw}, str(out)))
    jobs.sort(key=lambda j: not j[2])  # 有缺牙的颌先做
    jobs = jobs[:limit]
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} 个颌（其中有确认缺牙 {sum(bool(j[2]) for j in jobs)} 个）", flush=True)
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, jobs), 1):
            rows.append(r)
            if i % 25 == 0:
                print(f"[{i}/{len(jobs)}] {time.time() - t0:.0f} s", flush=True)
    (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    for kind, sub in (("有缺牙", [r for r in rows if r["missing"]]), ("没缺牙", [r for r in rows if not r["missing"]])):
        ok = [r for r in sub if r.get("ok")]
        print(f"{kind}：{len(sub)} 个颌，通过 {len(ok)}，其中改了牙号 {sum(r['changed'] for r in ok)}；"
              f"丢掉原因 {Counter(r['skip'].split(' ')[0] for r in sub if 'skip' in r).most_common(4)}", flush=True)
    print("PSEUDO_DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    m = sub.add_parser("make")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "split":
        do_split()
    else:
        do_make(a.out, a.workers, a.limit)


if __name__ == "__main__":
    main()
