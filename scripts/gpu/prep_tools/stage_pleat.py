"""每一步外表面的褶 / 自交：壁厚（-法向射线）< 0.12 mm 的顶点比例、0.01 mm 内命中数、>90° 尖棱数。 stage_pleat.py <stage 目录>..."""
import sys
from pathlib import Path

import numpy as np
import trimesh

for a in sys.argv[1:]:
    print("==", a)
    for f in sorted(Path(a).glob("*.ply")):
        o = trimesh.load(f, process=False)
        V = np.asarray(o.vertices)
        N = np.asarray(o.vertex_normals)
        org = V - N * 1e-3
        loc, idx, _ = o.ray.intersects_location(org, -N, multiple_hits=False)
        t = np.full(len(V), np.inf)
        t[idx] = np.linalg.norm(loc - org[idx], axis=1)
        fn = o.face_normals
        adj = o.face_adjacency
        dot = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1)
        print(f"  {f.stem:22s} 顶点 {len(V):6d}  壁厚<0.12 {np.mean(t < 0.12) * 100:5.1f}%  <0.01 命中 {int((t < 0.01).sum()):4d}  >90°尖棱 {int((dot < 0).sum()):4d}")
