import csv, json, sys
from pathlib import Path
import numpy as np

R = Path.home() / "zyt/dental_3d_ai/runs"
runs = sys.argv[1:]
D = {n: {(r["patient"], r["fdi"], r["kind"]): r for r in csv.DictReader(open(R / n / "crowns.csv"))} for n in runs}
# 真牙分割可疑的病例（rescore_bands.py 写的 ref_suspect.json）不进平均
try:
    sus = {tuple(k.rsplit("_", 1)[0].split("_")) for k, v in json.load(open(R / "ref_suspect.json")).items() if v["ref_suspect"]}
except FileNotFoundError:
    sus = set()
def f(r, c):
    try:
        return float(r.get(c) or "nan")
    except ValueError:
        return float("nan")
keys = sorted(k for k in set.intersection(*[set(d) for d in D.values()]) if (k[0], k[1]) not in sus)
if sus:
    print("不进平均（真牙分割可疑）：", ", ".join("_".join(s) for s in sorted(sus)))
for kind in ("auto", "truth"):
    ks = [k for k in keys if k[2] == kind]
    print(f"== {kind} n={len(ks)}")
    for c in ("ref_rmse", "ref_rmse_fixed", "ref_surf_p95", "ref_fscore_0.3", "ref_cusp_err", "margin_mean", "occl_clearance", "min_thickness", "height_vs_neighbors", "outer_folds"):
        print(f"{c:20s}", "  ".join(f"{n.replace('augev_',''):>16s}={np.nanmean([f(D[n][k], c) for k in ks]):7.3f}" for n in runs))
