"""标定局部牙弓坐标系（geometry.local_arch_frame）：只有目标牙 + 邻牙 + 对颌时，坐标系怎么对上全牙弓的口径。

Bite2Text 整副牙弓（上下颌咬合对齐、有分割标签）：每颗牙当目标，只留它和两侧邻牙（或只留一侧），对颌给整副，
算 local_frame_raw，和全牙弓坐标系（full_arch_frame）比：每个 (颌, 牙位, 两侧/一侧, 有无对颌) 取平均
颊舌 / 近远中偏角、左右方向角、正中矢状面点的偏移，写到 ml/dental_ai/local_frame_calib.json。
病例按编号 80% 标定 / 20% 留出，留出病例上报告局部坐标系和全牙弓坐标系的角度差。

CrownFusion（真实 16 预备体 + 15、17 + 对颌两颗牙，数据坐标：咬合 +y、左右 −z）：同样的做法标定上颌 16，写进 cf_table
（扩散 / 体素模型就是在这个数据坐标里训的；它的左右方向几乎垂直于 15→17 连线，和整副牙弓的口径差约 17°）。
train 标定，val 留出验证。

    .venv/bin/python scripts/calib_local_frame.py [--patients 993] [--workers 16] [--cf ~/zyt/dental_data/crownfusion/CrownFusion]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from dental_ai import geometry  # noqa: E402

LAB_DIRS = [ROOT / "runs/crown_quality/labels", ROOT / "data/bite_labels", ROOT / "data/bite_labels_prod"]


def _load(pid: str, jaw: str) -> trimesh.Trimesh:
    z = np.load(ROOT / f"data/bite2text_mesh/{pid}_{jaw}.npz")
    return trimesh.Trimesh(z["verts"], z["faces"], process=False)


def _labels(pid: str, jaw: str):
    for d in LAB_DIRS:
        f = d / f"{pid}_{jaw}.npy"
        if f.exists():
            return np.load(f).astype(int)
    return None


def _ang(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _windows(present, t, jaw):
    """(kind, 留下的牙)：两侧都留；只留近中侧；只留远中侧。邻牙必须紧挨着（中间不缺牙）。"""
    pos = {f: geometry.arch_position(f, jaw) for f in present}
    i = present.index(t)
    lo = present[i - 1] if i > 0 and abs(pos[present[i - 1]] - pos[t]) < 1.01 else None
    hi = present[i + 1] if i + 1 < len(present) and abs(pos[present[i + 1]] - pos[t]) < 1.01 else None
    out = []
    if lo is not None and hi is not None:
        out.append(("both", [lo, t, hi]))
    for nb in (lo, hi):
        if nb is not None:
            out.append(("mesial" if abs(pos[nb]) < abs(pos[t]) else "distal", [nb, t]))
    return out


def _one(pid: str) -> list[dict]:
    rows = []
    try:
        meshes = {"upper": _load(pid, "upper"), "lower": _load(pid, "lower")}
    except Exception:  # noqa: BLE001
        return rows
    for jaw, ant_jaw in (("upper", "lower"), ("lower", "upper")):
        m, ant = meshes[jaw], meshes[ant_jaw]
        lab = _labels(pid, jaw)
        if lab is None or len(lab) != len(m.vertices):
            continue
        try:
            fr = geometry.full_arch_frame(m, lab, jaw)
        except ValueError:
            continue
        present = sorted((int(f) for f in np.unique(lab) if f), key=lambda f: geometry.arch_position(f, jaw))
        if len(present) < 10:  # 全牙弓坐标系本身要靠谱
            continue
        oc = fr.occlusal
        for t in present:
            for kind, keep in _windows(present, t, jaw):
                sub = np.where(np.isin(lab, keep), lab, 0)
                for method, a_m in (("ant", ant), ("normals", None)):
                    try:
                        r = geometry.local_frame_raw(m, sub, jaw, antagonist=a_m, target=t)
                    except ValueError:
                        continue
                    if r.method != method:
                        continue
                    e2v = np.cross(r.up, r.along)
                    bl = float(np.degrees(np.arctan2(oc @ e2v, oc @ r.up)))
                    md = float(np.degrees(np.arctan2(oc @ r.along, oc @ r.up)))
                    a = r.along - (r.along @ oc) * oc
                    a /= np.linalg.norm(a)
                    e2 = np.cross(oc, a)
                    lat = fr.lateral - (fr.lateral @ oc) * oc
                    theta = float(np.degrees(np.arctan2(lat @ e2, lat @ a)))
                    d = fr.origin - r.center
                    rows.append({"pid": pid, "key": f"{jaw}/{t}/{kind}/{method}", "jaw": jaw, "t": t, "keep": keep, "bl": bl, "md": md,
                                 "theta": theta, "origin": [float(d @ a), float(d @ e2), float(d @ oc)], "raw_err": _ang(r.up, oc)})
    return rows


def _eval(pid: str) -> list[dict]:
    """留出病例：用标定好的 local_arch_frame 和全牙弓坐标系比。"""
    out = []
    try:
        meshes = {"upper": _load(pid, "upper"), "lower": _load(pid, "lower")}
    except Exception:  # noqa: BLE001
        return out
    for jaw, ant_jaw in (("upper", "lower"), ("lower", "upper")):
        m, ant = meshes[jaw], meshes[ant_jaw]
        lab = _labels(pid, jaw)
        if lab is None or len(lab) != len(m.vertices):
            continue
        try:
            fr = geometry.full_arch_frame(m, lab, jaw)
        except ValueError:
            continue
        present = sorted((int(f) for f in np.unique(lab) if f), key=lambda f: geometry.arch_position(f, jaw))
        if len(present) < 10:
            continue
        for t in present:
            for kind, keep in _windows(present, t, jaw):
                sub = np.where(np.isin(lab, keep), lab, 0)
                for method, a_m in (("ant", ant), ("normals", None)):
                    try:
                        lf = geometry.local_arch_frame(m, sub, jaw, antagonist=a_m, target=t)
                    except ValueError:
                        continue
                    out.append({"key": f"{jaw}/{t}/{kind}/{method}", "t": t, "kind": kind, "method": method,
                                "up_err": _ang(lf.occlusal, fr.occlusal), "lat_err": _ang(lf.lateral, fr.lateral),
                                # 正中矢状面位置：目标牙到两个平面的距离差（mm）
                                "mid_err": float(abs((m.vertices[lab == t].mean(0) - lf.origin) @ lf.lateral
                                                     - (m.vertices[lab == t].mean(0) - fr.origin) @ fr.lateral))})
    return out


CF_LAT = np.array([0.0, 0.0, -1.0])  # CrownFusion 数据坐标：咬合 +y，+z 患者右侧
CF_UP = np.array([0.0, 1.0, 0.0])


def _cf_crop(mesh, labels, keep):
    """只留 keep 里的牙（整块去掉其他牙的三角形，CrownFusion 没有牙龈，不能把邻牙标成 0 当牙龈）。"""
    fl = geometry.face_labels(mesh, labels)
    sub = mesh.submesh([np.flatnonzero(np.isin(fl, keep))], append=True, repair=False)
    idx = np.flatnonzero(np.isin(fl, keep))
    vid = np.unique(mesh.faces[idx])  # submesh(append) 按顶点首次出现的顺序重排，用最近点取回标签
    from scipy.spatial import cKDTree

    lab = labels[vid][cKDTree(mesh.vertices[vid]).query(sub.vertices)[1]]
    return sub, lab


def _cf_rows(args) -> list[dict]:
    """CrownFusion 一例：(两侧 / 只留 15 = 近中 / 只留 17 = 远中) × (有 / 没有对颌) 的原始局部方向和数据坐标的偏差；eval=True 时直接比校正后的坐标系。"""
    d, do_eval = args
    from dental_ai.eval_real_crown import build_arch

    try:
        mesh, labels, ant, *_ = build_arch(Path(d))
    except Exception:  # noqa: BLE001
        return []
    out = []
    oc = CF_UP
    for kind, keep in (("both", [15, 16, 17]), ("mesial", [15, 16]), ("distal", [16, 17])):
        m, lab = _cf_crop(mesh, labels, keep)
        if not all((lab == f).sum() > 100 for f in keep):
            continue
        for method, a_m in (("ant", ant), ("normals", None)):
            try:
                if do_eval:
                    lf = geometry.local_arch_frame(m, lab, "upper", antagonist=a_m, target=16)
                    out.append({"kind": kind, "method": method, "up_err": _ang(lf.occlusal, oc), "lat_err": _ang(lf.lateral, CF_LAT)})
                    continue
                r = geometry.local_frame_raw(m, lab, "upper", antagonist=a_m, target=16)
            except ValueError:
                continue
            if r.method != method:
                continue
            e2v = np.cross(r.up, r.along)
            a = r.along - (r.along @ oc) * oc
            a /= np.linalg.norm(a)
            e2 = np.cross(oc, a)
            out.append({"key": f"upper/16/{kind}/{method}", "bl": float(np.degrees(np.arctan2(oc @ e2v, oc @ r.up))),
                        "md": float(np.degrees(np.arctan2(oc @ r.along, oc @ r.up))),
                        "theta": float(np.degrees(np.arctan2(CF_LAT @ e2, CF_LAT @ a))),
                        # 正中矢状面上的点：和 eval_real_crown 的数据集坐标一样取 16 号往舌侧 24 mm
                        "origin": [float(x) for x in (np.array([0.0, 0.0, -24.0]) @ np.stack([a, e2, oc], 1))]})
    return out


def _fit(rows) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["key"]].append(r)
    table = {}
    for k, rs in sorted(by.items()):
        if len(rs) < 5:
            continue
        table[k] = {"n": len(rs), "bl": round(float(np.median([r["bl"] for r in rs])), 2), "md": round(float(np.median([r["md"] for r in rs])), 2),
                    "theta": round(float(np.median([r["theta"] for r in rs])), 2),
                    "origin": [round(float(x), 2) for x in np.median([r["origin"] for r in rs], axis=0)]}
    return table


def _summ(ev, metrics) -> dict:
    summary = {}
    for grp in ("both/ant", "mesial/ant", "distal/ant", "both/normals", "mesial/normals", "distal/normals"):
        kind, method = grp.split("/")
        e = [r for r in ev if r["kind"] == kind and r["method"] == method]
        if not e:
            continue
        s = {}
        for m_ in metrics:
            v = np.array([r[m_] for r in e])
            s[m_] = {"mean": round(float(v.mean()), 2), "p50": round(float(np.median(v)), 2), "p90": round(float(np.percentile(v, 90)), 2)}
        summary[grp] = {"n": len(e), **s}
        print(grp, json.dumps(summary[grp]), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--cf", type=Path, default=Path.home() / "zyt/dental_data/crownfusion/CrownFusion")
    ap.add_argument("--cf-n", type=int, default=3000, help="CrownFusion 训练集用多少例标定")
    ap.add_argument("--cf-only", action="store_true", help="Bite2Text 表沿用 --out 里已有的，只重算 CrownFusion 表")
    ap.add_argument("--out", type=Path, default=ROOT / "ml" / "dental_ai" / "local_frame_calib.json")
    a = ap.parse_args()
    if a.cf_only:
        meta = {k: v for k, v in json.loads(a.out.read_text()).items() if k not in ("cf_table", "cf_patients")}
        table = meta.pop("table")
        summary = {}
        _calib_cf(a, meta, table, summary)
        return
    pids = sorted({Path(p).stem.rsplit("_", 1)[0] for d in LAB_DIRS for p in glob.glob(str(d / "*.npy"))})[: a.patients]
    pids = [p for p in pids if (ROOT / f"data/bite2text_mesh/{p}_upper.npz").exists() and (ROOT / f"data/bite2text_mesh/{p}_lower.npz").exists()]
    n_train = int(len(pids) * 0.8)
    train, test = pids[:n_train], pids[n_train:]
    print(f"patients {len(pids)}: calib {len(train)} / held-out {len(test)}", flush=True)
    with Pool(a.workers, maxtasksperchild=20) as pool:
        rows = [r for rs in pool.imap_unordered(_one, train, chunksize=2) for r in rs]
    table = _fit(rows)
    meta = {"source": "scripts/calib_local_frame.py：table = Bite2Text 整副牙弓 vs 局部；cf_table = CrownFusion 数据坐标 vs 局部（上颌 16，26 镜像）",
            "patients": len(train)}
    a.out.write_text(json.dumps({**meta, "table": table}, ensure_ascii=False, indent=0))
    print("wrote", a.out, len(table), "entries", flush=True)
    geometry._LOCAL_CALIB = None  # 先只用 Bite2Text 表评 Bite2Text 留出病例（16 / 26 的 CrownFusion 表是另一个口径）
    with Pool(a.workers, maxtasksperchild=20) as pool:
        ev = [r for rs in pool.imap_unordered(_eval, test, chunksize=2) for r in rs]
    summary = {"bite2text": _summ(ev, ("up_err", "lat_err", "mid_err"))}
    for t in (16, 26, 36, 46, 15, 45, 11, 13):
        e = [r for r in ev if r["t"] == t and r["kind"] == "both" and r["method"] == "ant"]
        if e:
            print(t, "both/ant up %.1f lat %.1f mid %.1f mm (n=%d)" % (np.mean([r["up_err"] for r in e]), np.mean([r["lat_err"] for r in e]),
                                                                   np.mean([r["mid_err"] for r in e]), len(e)), flush=True)
    _calib_cf(a, meta, table, summary)


def _calib_cf(a, meta, table, summary) -> None:
    if a.cf and (a.cf / "train").is_dir():
        cf_train = sorted(str(p) for p in (a.cf / "train").iterdir() if p.is_dir())[: a.cf_n]
        cf_val = sorted(str(p) for p in (a.cf / "val").iterdir() if p.is_dir())
        print(f"CrownFusion: calib {len(cf_train)} / held-out {len(cf_val)}", flush=True)
        # 每个进程处理一批就换新的：CrownFusion 网格大，进程内存会越积越多（24 进程一起跑过把 125 GB 用满）
        with Pool(a.workers, maxtasksperchild=20) as pool:
            rows = [r for rs in pool.imap_unordered(_cf_rows, [(d, False) for d in cf_train], chunksize=2) for r in rs]
        cf_table = _fit(rows)
        a.out.write_text(json.dumps({**meta, "cf_patients": len(cf_train), "table": table, "cf_table": cf_table}, ensure_ascii=False, indent=0))
        print("cf_table", json.dumps(cf_table, ensure_ascii=False), flush=True)
        geometry._LOCAL_CALIB = None
        with Pool(a.workers, maxtasksperchild=20) as pool:
            ev = [r for rs in pool.imap_unordered(_cf_rows, [(d, True) for d in cf_val], chunksize=2) for r in rs]
        summary["crownfusion_val"] = _summ(ev, ("up_err", "lat_err"))
    p = ROOT / "runs" / "local_frame_calib_eval.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **summary}, indent=1))


if __name__ == "__main__":
    main()
