"""毛刺：相邻面夹角大的边（尖棱 / 薄片），按离颈缘线距离、高度、是否在外表面统计；另外数一下很小 / 很细长的三角形。"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

root = Path("/data/cases")
for cid in sys.argv[1:]:
    d = root / cid
    fdi = sorted((d / "result").glob("crown_*.stl"))[0].stem.split("_")[1]
    crown = trimesh.load(d / "result" / f"crown_{fdi}.stl", process=False)
    crown.merge_vertices()
    prep = trimesh.load(d / "result" / f"prep_{fdi}.stl", process=False)
    marg = np.asarray(json.load(open(d / "result" / "margins.json"))[fdi]["points"], float)
    fn = crown.face_normals
    adj = crown.face_adjacency
    dot = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1)
    e = crown.face_adjacency_edges
    mid = crown.vertices[e].mean(1)
    dm = cKDTree(marg).query(mid)[0]
    dp = cKDTree(prep.vertices).query(mid)[0]
    outer = dp > 0.15
    print(cid, fdi, "面数", len(crown.faces), "水密", crown.is_watertight, "朝向一致", crown.is_winding_consistent)
    for th, name in ((0.5, ">60°"), (0.0, ">90°"), (-0.5, ">120°")):
        b = dot < th
        print(f"   夹角{name}: 外表面 {int((b & outer).sum())}（离颈缘 <0.3 / 0.3-1 / 1-2 / >2 mm: "
              f"{int((b & outer & (dm < 0.3)).sum())} / {int((b & outer & (dm >= 0.3) & (dm < 1)).sum())} / {int((b & outer & (dm >= 1) & (dm < 2)).sum())} / {int((b & outer & (dm >= 2)).sum())}）  内表面 {int((b & ~outer).sum())}")
    tri = crown.triangles
    L = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2)
    asp = L.max(1) ** 2 / np.maximum(crown.area_faces * 4 / np.sqrt(3), 1e-12)
    ctr = crown.triangles_center
    dmf = cKDTree(marg).query(ctr)[0]
    print(f"   细长三角形(长宽比>20): {int((asp > 20).sum())}，其中离颈缘 <1 mm {int(((asp > 20) & (dmf < 1)).sum())}；中位边长 {np.median(crown.edges_unique_length):.3f} mm")
    sharp = (dot < 0.0) & outer
    np.save(f"/tmp/burr_{cid}.npy", mid[sharp])
