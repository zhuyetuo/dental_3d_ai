"""重建前外表面自身的壁厚：每个顶点沿 -法向射线打到对面的距离。统计 < 0.12 / 0.25 mm 的比例和所在高度（相对颈缘最高点）。
    outer_thick.py <dump 根目录>..."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

for a in sys.argv[1:]:
    root = Path(a)
    d = next(p for p in root.iterdir() if p.is_dir() and p.name != "rb")
    up = np.asarray(json.loads((d / "info.json").read_text())["up"])
    o = trimesh.load(root / "rb/in_outer.ply", process=False)
    V = np.asarray(o.vertices)[::2]
    N = np.asarray(o.vertex_normals)[::2]
    org = V - N * 1e-3
    loc, idx, _ = o.ray.intersects_location(org, -N, multiple_hits=False)
    t = np.full(len(V), np.inf)
    t[idx] = np.linalg.norm(loc - org[idx], axis=1)
    z = V @ up
    ztop = z.max()
    for thr in (0.12, 0.25):
        s = t < thr
        print(root.name, f"壁厚 < {thr} mm：{s.mean() * 100:.1f}% 顶点", (f"，离牙冠最高点 {np.percentile(ztop - z[s], [10, 50, 90]).round(2).tolist()} mm" if s.any() else ""))
    m = np.load(d / "margin.npy")
    c = m.mean(0)
    u = np.cross(up, [1.0, 0, 0]); u /= np.linalg.norm(u); w = np.cross(up, u)
    tm = np.arctan2((m - c) @ w, (m - c) @ u); oo = np.argsort(tm)
    te = np.concatenate([tm[oo] - 2 * np.pi, tm[oo], tm[oo] + 2 * np.pi]); ze = np.tile((m @ up)[oo], 3)
    tv = np.arctan2((V - c) @ w, (V - c) @ u)
    dz = z - np.interp(tv, te, ze)
    s = t < 0.12
    if s.any():
        print("   壁厚 < 0.12 的点相对本方位颈缘高度 dz 分位(10/50/90):", np.percentile(dz[s], [10, 50, 90]).round(2).tolist(),
              " 外表面最低处 dz:", round(float(dz.min()), 2))
    # 自交：射线命中距离为 0 附近（< 0.01）多半是外表面自己穿过自己
    print("   疑似自交（射线 0.01 mm 内命中）", int((t < 0.01).sum()))
