"""每个颈缘点（最终外表面底边）高度上，各层表面沿径向离颈缘点多远（正 = 在外）：取同高度 ±0.08、同方位 ±4° 的顶点里径向最大的。
    layer_off.py <dump 根目录>"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path.home() / "zyt/dental_3d_ai/ml"))
from dental_ai.margin.cervical import boundary_loops  # noqa: E402

root = Path(sys.argv[1])
d = next(p for p in root.iterdir() if p.is_dir() and p.name != "rb")
up = np.asarray(json.loads((d / "info.json").read_text())["up"])
rb = root / "rb"
out = trimesh.load(rb / "out.ply", process=False)
R = out.vertices[boundary_loops(out)[0]]
c = R.mean(0)
u = np.cross(up, [1.0, 0, 0]); u /= np.linalg.norm(u)
w = np.cross(up, u)


def pol(P):
    q = P - c
    return np.arctan2(q @ w, q @ u), np.hypot(q @ u, q @ w), q @ up


tR, rR, zR = pol(R)
for name in ("in_outer", "outer_skirt", "prep_skirt", "outer_solid", "shell", "vol", "cut"):
    f = rb / f"{name}.ply"
    if not f.exists():
        continue
    m = trimesh.load(f, process=False)
    V = np.asarray(m.vertices)
    if name.endswith("skirt"):  # 三角形汤：在边上多采点
        V = np.asarray(trimesh.sample.sample_surface(m, 400000, seed=0)[0])
    t, r, z = pol(V)
    offs = []
    for i in range(0, len(R), 3):
        s = (np.abs(z - zR[i]) < 0.08) & (np.abs(np.angle(np.exp(1j * (t - tR[i])))) < np.radians(4))
        if s.any():
            offs.append(r[s].max() - rR[i])
    offs = np.array(offs)
    print(f"{name:12s} 有值 {len(offs):3d}/{len(R) // 3 + 1}  径向偏外 中位 {np.median(offs):+.2f}  p10 {np.percentile(offs, 10):+.2f}  p90 {np.percentile(offs, 90):+.2f}")
