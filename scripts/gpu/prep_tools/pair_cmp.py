"""成对比较两份评分卡（同一批牙，自动颈缘线）：中位数、逐颗差的中位数，邻接没接触 / 压进去的比例。
    python pair_cmp.py base fix"""
import csv
import sys

import numpy as np

KEYS = ("ref_rmse", "ref_chamfer_l1", "ref_cusp_err", "ref_fossa_err", "off_side_low", "off_side_mid", "off_side_high", "off_occl",
        "mesial_gap", "distal_gap", "mesial_contact_area", "distal_contact_area", "height_vs_neighbors", "min_thickness", "occl_clearance")


def load(name):
    out = {}
    for r in csv.DictReader(open(f"/home/zyt/zyt/dental_3d_ai/runs/{name}/crowns.csv")):
        if r["kind"] == "auto" and not r.get("error"):
            out[(r["patient"], r["fdi"])] = r
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
print("共同的牙", len(common))


def f(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "") else np.nan


for grp, sel in (("全部", lambda k: True), ("磨牙", lambda k: int(k[1]) % 10 in (6, 7)), ("前磨牙", lambda k: int(k[1]) % 10 in (4, 5))):
    ks = [k for k in common if sel(k)]
    print(f"== {grp} n={len(ks)}")
    for k in KEYS:
        va = np.array([f(a[x], k) for x in ks])
        vb = np.array([f(b[x], k) for x in ks])
        ok = np.isfinite(va) & np.isfinite(vb)
        if not ok.any():
            continue
        d = vb[ok] - va[ok]
        print(f"   {k:22s} 旧 {np.median(va[ok]):+.3f}  新 {np.median(vb[ok]):+.3f}  逐颗差中位 {np.median(d):+.3f}  变好/变差(|差|>0.02) "
              f"{int((np.abs(vb[ok]) < np.abs(va[ok]) - 0.02).sum()) if 'gap' in k or 'off_' in k else int((d < -0.02).sum())}/"
              f"{int((np.abs(vb[ok]) > np.abs(va[ok]) + 0.02).sum()) if 'gap' in k or 'off_' in k else int((d > 0.02).sum())}")
    for n, rr in (("旧", a), ("新", b)):
        pr = [rr[x].get("printable") for x in ks]
        fo = np.array([f(rr[x], "outer_folds_off") for x in ks])
        co = np.array([f(rr[x], "components") for x in ks])
        if any(p not in (None, "") for p in pr):
            print(f"   可打印 {n}: 通过 {np.mean([p == 'True' for p in pr]):.0%}  外表面翻边(颈缘0.3mm外) 中位 {np.nanmedian(fo):.0f} 均值 {np.nanmean(fo):.1f} 最多 {np.nanmax(fo):.0f}  "
                  f"零翻边 {np.mean(fo == 0):.0%}  多碎块 {np.mean(co > 1):.0%}")
    for side in ("mesial_gap", "distal_gap"):
        for n, rr in (("旧", a), ("新", b)):
            v = np.array([f(rr[x], side) for x in ks])
            v = v[np.isfinite(v)]
            print(f"   {side} {n}: 没接触(>0.1) {np.mean(v > 0.1):.0%}  压进(<-0.1) {np.mean(v < -0.1):.0%}  n={len(v)}")
