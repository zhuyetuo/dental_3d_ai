"""牙冠封闭性诊断：开口边、非流形边、碎块大小和位置。 python wt_diag.py crown.stl"""
import sys

import numpy as np
import trimesh
from trimesh.grouping import group_rows

m = trimesh.load(sys.argv[1], process=False)
m.merge_vertices()
es = m.edges_sorted
open_e = es[group_rows(es, require_count=1)]
cnt = np.unique(es, axis=0, return_counts=True)[1]
print("面", len(m.faces), "水密", m.is_watertight, "开口边", len(open_e), "非流形边(>2面)", int((cnt > 2).sum()))
parts = m.split(only_watertight=False)
c0 = m.vertices.mean(0)
for p in sorted(parts, key=lambda x: -len(x.faces)):
    print("  碎块 面数", len(p.faces), "面积", round(p.area, 3), "中心偏移", np.round(p.vertices.mean(0) - c0, 2), "水密", p.is_watertight)
if len(open_e):
    pts = m.vertices[open_e].mean(1)
    print("  开口边位置（相对中心）分位", np.round(np.percentile(pts - c0, [5, 50, 95], axis=0), 2).tolist())
