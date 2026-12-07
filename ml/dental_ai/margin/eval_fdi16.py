"""颈缘线：FDI 16 真实预备体口扫测试集上比 几何 / 学习式 / 融合（和线上 pipeline 的 MARGIN_METHOD=fused 同一套规则）。

分割误差模拟：预备体标签的边界沿咬合方向平移 offset mm（正 = 往预备体里收，负 = 往下放），只动真值线 3 mm 内的顶点。
几何方法的结果按 (病例, offset) 存盘，换模型重跑时不用再算。

    python -m dental_ai.margin.eval_fdi16 --data ~/zyt/dental_data/crownfusion/CrownFusion --models live=../models/margin/margin_scan_real.pt \
        new=../runs/margin_mix/ep10.pt --offsets 0 --out ../runs/margin_fdi16_eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FUSE_GATE, FUSE_LEN, SNAP = 0.8, 1.3, 0.5


def _loop_len(q):
    return float(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1).sum())


def _err(a, b):
    from scipy.spatial import cKDTree

    return float((cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2)


def shift_labels(mesh, labels, line, up, offset, fdi=16):
    from scipy.spatial import cKDTree

    if offset == 0:
        return labels
    v = np.asarray(mesh.vertices)
    dist, idx = cKDTree(line).query(v)
    above = (v - line[idx]) @ up
    near = (dist < 3.0) & ((labels == fdi) | (labels == 0))
    out = labels.copy()
    out[near] = np.where(above[near] > offset, fdi, 0)
    return out


def _case(args):
    data, split, cid, models, offsets, cache = args
    from .detect import detect_margin, edge_sharpness
    from .learned import detect_in_scan
    from .real_data import line_err, scan_case

    try:
        mesh, labels, line, prep, _ = scan_case(Path(data) / split / str(cid))
    except Exception as exc:  # noqa: BLE001
        return [{"case": str(cid), "offset": o, "error": "load " + str(exc)[:80]} for o in offsets]
    up = (prep.face_normals * prep.area_faces[:, None]).sum(0)
    up /= np.linalg.norm(up)
    sharp = edge_sharpness(mesh)
    rows = []
    for off in offsets:
        r = {"case": str(cid), "offset": off, "up_y": round(float(up[1]), 3)}
        lab = shift_labels(mesh, labels, line, up, off)
        gp = Path(cache) / f"{cid}_{off:+.2f}.npy"
        try:
            if gp.exists():
                g = np.load(gp)
            else:
                g = detect_margin(mesh, lab, 16, up=up, sharpness=sharp).points
                np.save(gp, g)
            r["geo_mean"], r["geo_p95"] = line_err(g, line)
        except Exception as exc:  # noqa: BLE001
            r["error"] = "geo " + str(exc)[:80]
            rows.append(r)
            continue
        for name, mp in models.items():
            try:
                L = detect_in_scan(mp, mesh, lab, 16)
            except Exception as exc:  # noqa: BLE001  线上：学习式不行 → 几何
                r[f"{name}_learned_fail"] = str(exc)[:60]
                r[f"{name}_fused_mean"], r[f"{name}_fused_p95"] = r["geo_mean"], r["geo_p95"]
                r[f"{name}_fused_how"] = "geo(learned failed)"
                continue
            r[f"{name}_learned_mean"], r[f"{name}_learned_p95"] = line_err(L, line)
            fused, how = g, "geo(gate)"
            if _err(L, g) < FUSE_GATE:
                try:
                    s = detect_margin(mesh, lab, 16, up=up, sharpness=sharp, initial=L, search_radius=SNAP, max_height_diff=SNAP).points
                    if _loop_len(s) < FUSE_LEN * _loop_len(g):
                        fused, how = s, "snap"
                    else:
                        how = "geo(len)"
                except ValueError:
                    how = "geo(snap failed)"
            r[f"{name}_fused_mean"], r[f"{name}_fused_p95"] = line_err(fused, line)
            r[f"{name}_fused_how"] = how
            if off == 0:  # 画图用
                np.save(Path(cache).parent / "lines" / f"{cid}_{name}_learned.npy", L)
                np.save(Path(cache).parent / "lines" / f"{cid}_{name}_fused.npy", fused)
        rows.append(r)
    return rows


def summarize(rows, methods):
    out = {}
    for off in sorted({r["offset"] for r in rows}):
        rs = [r for r in rows if r["offset"] == off and "geo_mean" in r]
        s = {"n": len(rs)}
        for m in methods:
            k = f"{m}_mean"
            ok = [r for r in rs if k in r]
            if not ok:
                continue
            a = np.array([r[k] for r in ok])
            p = np.array([r[f"{m}_p95"] for r in ok])
            s[m] = {"ok": len(ok), "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
                    "p95_of_case_means": round(float(np.percentile(a, 95)), 3), "median_case_p95": round(float(np.median(p)), 3),
                    "within_0.2": round(float((a <= 0.2).mean()), 3), "over_0.5": round(float((a > 0.5).mean()), 3)}
        for name in {m.split("_")[0] for m in methods if m != "geo"}:
            hows = [r.get(f"{name}_fused_how") for r in rs if f"{name}_fused_how" in r]
            s[f"{name}_fused_choice"] = {h: hows.count(h) for h in set(hows)}
        out[str(off)] = s
    return out


def main() -> None:
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="+", required=True, help="name=path")
    ap.add_argument("--offsets", type=float, nargs="+", default=[0.0])
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--geo-cache", type=Path)
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.models)
    models = {k: str(Path(v).resolve()) for k, v in models.items()}
    cache = a.geo_cache or a.out / "geo_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache.parent / "lines").mkdir(exist_ok=True)
    ids = sorted(json.load(open(a.data / {"test": "testing.json", "val": "validation.json"}[a.split])), key=int)[: a.limit]
    jobs = [(str(a.data), a.split, c, models, a.offsets, str(cache)) for c in ids]
    rows = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(_case, jobs, chunksize=4)):
            rows += part
            if k % 100 == 0:
                print(k, part[0], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rows.json").write_text(json.dumps(rows))
    methods = ["geo"] + [f"{n}_{t}" for n in models for t in ("learned", "fused")]
    s = summarize(rows, methods)
    s["errors"] = sum("error" in r for r in rows)
    (a.out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
