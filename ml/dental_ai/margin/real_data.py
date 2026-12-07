"""颈缘线：真实预备体口扫（FDI 16 Crown Dataset，9513 / 1000 / 1000 例）。数据集给了整段口扫（dentition_mesh：预备体连同周围牙龈、
邻牙、对颌）和预备体网格（开边界就是颈缘线），所以能在真实口扫上训练和评测颈缘线检测。

- data：每例裁出“预备体 + 周围 3 mm 牙龈”（和流程里 learned.detect_in_scan 的裁法一样），存 verts / faces / feats / target / line，
  格式和 margin/scan_data.py 一样（learned.py 能直接读）；
- train：懒加载（数据太多不能全放内存），DataLoader 多进程取子集，验证只用前 max_val 例；
- eval：在口扫上比 几何方法（流程默认的 detect_margin）和 学习式（detect_in_scan）到真值颈缘线的距离。

    python -m dental_ai.margin.real_data data --data ~/zyt/dental_data/crownfusion/CrownFusion --split train --out ../data/margin_real/train
    python -m dental_ai.margin.real_data train --data-dir ../data/margin_real/train --val-dir ../data/margin_real/val --out ../models/margin/margin_real.pt
    python -m dental_ai.margin.real_data eval --data ~/zyt/dental_data/crownfusion/CrownFusion --split test --model ../models/margin/margin_real.pt --out ../runs/margin_real
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CLIP = 2.0


def scan_case(d: Path):
    """一例 → (上颌口扫网格, 每个顶点的牙号：16 = 预备体、15 / 17 = 邻牙、0 = 牙龈, 真值颈缘线, 预备体网格, 对颌网格)。"""
    import trimesh
    from scipy.spatial import cKDTree

    from ..eval_crownfusion import load_case, margin_loop

    pts, props, prep, crown = load_case(d)
    dent = trimesh.load(d / "dentition_mesh.ply", process=False)
    tree = cKDTree(pts[:, :3])
    # 预备体网格是重新网格化过的（顶点和口扫的不重合）：按到预备体表面的距离标（表面密采样，0.1 mm 以内 = 预备体）
    near_prep = cKDTree(trimesh.sample.sample_surface(prep, 400000, seed=0)[0])
    parts, labs, ant = [], [], []
    for b in dent.split(only_watertight=False):
        pr = props[tree.query(b.vertices)[1]]
        side, jaw_k = np.bincount(pr[:, 0] + 1).argmax() - 1, np.bincount(pr[:, 1]).argmax()
        if jaw_k == 1:
            ant.append(b)
            continue
        if np.bincount(pr[:, 2]).argmax() == 1:
            lab = np.where(near_prep.query(b.vertices)[0] < 0.1, 16, 0)
        else:
            lab = np.full(len(b.vertices), 15 if side == 1 else 17)
        parts.append(b)
        labs.append(lab)
    mesh = trimesh.util.concatenate(parts)
    return mesh, np.concatenate(labs).astype(np.int64), margin_loop(prep), prep, (trimesh.util.concatenate(ant) if ant else None)


def crop_scan(mesh, labels, fdi: int = 16, reach: float = 3.0):
    """和 learned.detect_in_scan 一样：这颗牙 + 离它 reach mm 以内的牙龈，取最大的连通块。返回 (裁剪网格, 裁剪里每个顶点是不是这颗牙)。"""
    from scipy.spatial import cKDTree

    v = np.asarray(mesh.vertices)
    tooth = labels == fdi
    near = cKDTree(v[tooth]).query(v, distance_upper_bound=reach)[0] <= reach
    keep_v = tooth | (near & (labels == 0))
    faces = np.asarray(mesh.faces)
    keep_f = np.flatnonzero(keep_v[faces].all(axis=1))
    crop = mesh.submesh([keep_f], append=True, repair=False)
    # 裁剪网格的顶点对回原网格（submesh 会重新编号）：按坐标找
    idx = cKDTree(v).query(np.asarray(crop.vertices))[1]
    is_tooth = tooth[idx]
    parts = crop.split(only_watertight=False)
    if len(parts) > 1:
        big = max(parts, key=lambda m: len(m.faces))
        j = cKDTree(np.asarray(crop.vertices)).query(np.asarray(big.vertices))[1]
        crop, is_tooth = big, is_tooth[j]
    return crop, is_tooth


def _data_case(args):
    d, out = args
    dest = out / f"{d.name}.npz"
    if dest.exists():
        return True
    try:
        from scipy.spatial import cKDTree

        from .detect import edge_sharpness, resample_loop

        mesh, labels, line, _, _ = scan_case(d)
        crop, is_tooth = crop_scan(mesh, labels)
        dense = resample_loop(line, 2000)
        v = np.asarray(crop.vertices)
        dist = cKDTree(dense).query(v)[0]
        target = np.where(is_tooth, 1.0, -1.0) * np.minimum(dist, CLIP) / CLIP
        feats = np.concatenate([v, crop.vertex_normals, edge_sharpness(crop)[:, None]], axis=1).astype(np.float32)
        np.savez(dest, verts=v.astype(np.float32), faces=np.asarray(crop.faces, np.int32), feats=feats, target=target.astype(np.float32),
                 line=dense.astype(np.float32))
        return True
    except Exception as exc:  # noqa: BLE001
        print("skip", d.name, type(exc).__name__, str(exc)[:120], flush=True)
        return False


def build_data(data: Path, split: str, out: Path, workers: int) -> int:
    import multiprocessing as mp

    ids = json.load(open(data / {"test": "testing.json", "val": "validation.json", "train": "training.json"}[split]))
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        return sum(pool.imap_unordered(_data_case, [(data / split / str(c), out) for c in ids], chunksize=8))


class _Sub:
    """训练样本：一例里随机取 N_POINTS 个顶点 + 随机旋转 / 缩放 / 平移（和 learned.train 一样）。"""

    def __init__(self, files, repeats):
        self.files, self.repeats = files, repeats

    def __len__(self):
        return len(self.files) * self.repeats

    def __getitem__(self, i):
        from .learned import N_POINTS, _prepare, _random_rotation

        rng = np.random.default_rng()
        z = np.load(self.files[i % len(self.files)])
        feats, target = z["feats"], z["target"]
        idx = rng.choice(len(feats), N_POINTS, replace=len(feats) < N_POINTS)
        x = _prepare(feats[idx], _random_rotation(rng, rng.random() < 0.5), rng.uniform(0.9, 1.1), rng.normal(0, 0.05, 3).astype(np.float32))
        return x.T.astype(np.float32), target[idx].astype(np.float32)


def line_err(pts, line):
    from scipy.spatial import cKDTree

    a, b = cKDTree(line).query(pts)[0], cKDTree(pts).query(line)[0]
    return float((a.mean() + b.mean()) / 2), float(max(np.percentile(a, 95), np.percentile(b, 95)))


def train(data_dirs, val_dir: Path, out: Path, epochs: int, batch_size: int, lr: float, repeats: int, max_val: int, workers: int,
          init: Path | None) -> None:
    import torch
    import trimesh

    from .learned import CLIP as LC, _model, detect

    device = "cuda"
    files = sorted(f for d in data_dirs for f in Path(d).glob("*.npz"))
    vfiles = sorted(Path(val_dir).glob("*.npz"))[:max_val]
    dl = torch.utils.data.DataLoader(_Sub(files, repeats), batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True,
                                     persistent_workers=True)
    torch.manual_seed(0)
    model = _model().to(device)
    if init:
        model.load_state_dict(torch.load(init, map_location=device)["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.05)
    print(json.dumps({"train": len(files), "val": len(vfiles), "steps_per_epoch": len(dl)}), flush=True)

    def validate():
        errs = []
        for f in vfiles:
            z = np.load(f)
            mesh = trimesh.Trimesh(z["verts"], z["faces"], process=False)
            try:
                pts, _ = detect(model, mesh, device, z["feats"])
                errs.append(line_err(pts, z["line"])[0])
            except Exception:  # noqa: BLE001
                errs.append(5.0)
        model.train()
        return float(np.mean(errs)), float(np.median(errs))

    best, t0 = float("inf"), time.time()
    if init:
        best = validate()[0]
        print(json.dumps({"epoch": 0, "val_line_mm": round(best, 4)}), flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)[:, 0]
            pred = pred.float()
            w = 1 + 4 * torch.exp(-((y.abs() * LC / 0.5) ** 2))
            loss = (w * torch.nn.functional.smooth_l1_loss(pred, y, beta=0.05, reduction="none")).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        vm, vmed = validate()
        print(json.dumps({"epoch": ep, "loss": round(tot / nb, 4), "val_line_mm": round(vm, 4), "val_median": round(vmed, 4),
                          "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        state = {"state": model.state_dict(), "epoch": ep, "val_line_mm": vm}
        torch.save(state, out.with_name(out.stem + ".last.pt"))
        if vm < best:
            best = vm
            torch.save(state, out)


def evaluate(data: Path, split: str, model_path: Path | None, out: Path, limit: int | None, workers: int = 1) -> None:
    """口扫上比颈缘线：几何方法（流程默认）、学习式（给了 --model）。距离 = 双向平均（mm），p95 = 双向 95%。"""
    from .detect import detect_margin, edge_sharpness
    from .learned import detect_in_scan

    ids = sorted(json.load(open(data / {"test": "testing.json", "val": "validation.json", "train": "training.json"}[split])), key=int)[:limit]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, cid in enumerate(ids):
        row = {"case": str(cid)}
        try:
            mesh, labels, line, _, _ = scan_case(data / split / str(cid))
        except Exception as exc:  # noqa: BLE001
            continue
        try:
            r = detect_margin(mesh, labels, 16, up=np.array([0, 1.0, 0]), sharpness=edge_sharpness(mesh))
            row["geo_mean"], row["geo_p95"] = line_err(r.points, line)
        except Exception as exc:  # noqa: BLE001
            row["geo_error"] = str(exc)[:80]
        if model_path:
            try:
                pts = detect_in_scan(model_path, mesh, labels, 16)
                row["learned_mean"], row["learned_p95"] = line_err(pts, line)
            except Exception as exc:  # noqa: BLE001
                row["learned_error"] = str(exc)[:80]
        rows.append(row)
        if k % 100 == 0:
            print(k, row, flush=True)
    json.dump(rows, open(out / "rows.json", "w"))
    s = {"n": len(rows)}
    for m in ("geo", "learned"):
        ok = [r for r in rows if f"{m}_mean" in r]
        if ok:
            a = np.array([r[f"{m}_mean"] for r in ok])
            s[m] = {"ok": len(ok), "fail": sum(f"{m}_error" in r for r in rows), "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
                    "p95_median": round(float(np.median([r[f"{m}_p95"] for r in ok])), 3), "within_0.2": round(float((a <= 0.2).mean()), 3),
                    "worse_than_0.5": round(float((a > 0.5).mean()), 3)}
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(s, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--data", type=Path, required=True); d.add_argument("--split", default="train")
    d.add_argument("--out", type=Path, required=True); d.add_argument("--workers", type=int, default=24)
    t = sub.add_parser("train")
    t.add_argument("--data-dir", type=Path, nargs="+", required=True); t.add_argument("--val-dir", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True); t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=8); t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--repeats", type=int, default=1); t.add_argument("--max-val", type=int, default=100)
    t.add_argument("--workers", type=int, default=12); t.add_argument("--init", type=Path)
    e = sub.add_parser("eval")
    e.add_argument("--data", type=Path, required=True); e.add_argument("--split", default="test")
    e.add_argument("--model", type=Path); e.add_argument("--out", type=Path, required=True); e.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "data":
        print("built", build_data(a.data, a.split, a.out, a.workers))
    elif a.cmd == "train":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        train(a.data_dir, a.val_dir, a.out, a.epochs, a.batch_size, a.lr, a.repeats, a.max_val, a.workers, a.init)
    else:
        evaluate(a.data, a.split, a.model, a.out, a.limit)


if __name__ == "__main__":
    main()
