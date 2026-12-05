"""组织面（预备体裙边实体里属于组织面的那部分）离预备体多远：按离颈缘的距离分段统计。 blockout.py <dump 根目录>..."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

for a in sys.argv[1:]:
    root = Path(a)
    d = next(p for p in root.iterdir() if p.is_dir() and p.name not in ("rb", "st"))
    die = trimesh.load(d / "die.ply", process=False)
    m = np.load(d / "margin.npy")
    sk = trimesh.load(root / "rb/prep_skirt.ply", process=False)
    P = np.asarray(trimesh.sample.sample_surface(sk, 200000, seed=0)[0])
    dm = cKDTree(m).query(P)[0]
    up = np.asarray(json.loads((d / "info.json").read_text())["up"], float)
    zrel = (P - m[cKDTree(m).query(P)[1]]) @ up
    sel = zrel > 0.02  # 颈缘以上（裙边是往下长的）
    P, dm = P[sel], dm[sel]
    _, dd, _ = trimesh.proximity.closest_point(die, P)
    print(root.name)
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 99)):
        s = (dm >= lo) & (dm < hi)
        if s.sum() > 50:
            print(f"  离颈缘 {lo}-{hi} mm：组织面离预备体 中位 {np.median(dd[s]):.2f} p90 {np.percentile(dd[s], 90):.2f} max {dd[s].max():.2f}  >0.3 占 {np.mean(dd[s] > 0.3) * 100:.0f}%")
