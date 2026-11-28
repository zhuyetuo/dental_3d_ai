"""线上牙冠的侧面：比原牙胖瘦（按高度分段，只看侧面）、毛刺（翻折 / 尖刺）在哪个高度、离颈缘线多远。"""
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
    orig = trimesh.load(d / f"original_{fdi}.stl", process=False)
    prep = trimesh.load(d / "result" / f"prep_{fdi}.stl", process=False)
    marg = np.asarray(json.load(open(d / "result" / "margins.json"))[fdi]["points"], float)
    up = crown.vertices.mean(0) - prep.vertices.mean(0)
    # 用颈缘线平面的法向当咬合方向（朝牙冠那边）
    c0 = marg.mean(0)
    _, _, vt = np.linalg.svd(marg - c0)
    nrm = vt[2] * np.sign(vt[2] @ up)
    h_c = (crown.vertices - c0) @ nrm
    hmax = h_c.max()
    # 牙冠外表面上的点：离预备体远的（内表面贴着预备体）
    pc, fi = trimesh.sample.sample_surface(crown, 60000, seed=1)
    fn = crown.face_normals[fi]
    dprep = cKDTree(prep.vertices).query(pc)[0]
    outer = dprep > 0.15
    side = outer & (np.abs(fn @ nrm) < 0.5)
    # 到原牙的有符号距离（正 = 牙冠在原牙外面 = 更胖）
    cp, dist, tid = trimesh.proximity.closest_point(orig, pc[side])
    sgn = np.sign(((pc[side] - cp) * orig.face_normals[tid]).sum(1))
    sd = sgn * dist
    hh = ((pc[side] - c0) @ nrm) / hmax
    # 原牙的有效高度范围：原牙也按同样的高度
    out = []
    for lo, hi in ((0.0, 0.33), (0.33, 0.66), (0.66, 1.0)):
        m = (hh >= lo) & (hh < hi) & (dist < 2.0)
        out.append(f"{lo:.2f}-{hi:.2f}: 中位 {np.median(sd[m]):+.2f} mm (n={m.sum()})")
    # 毛刺：相邻面法向夹角 > 120° 的边；位置
    fnc = crown.face_normals
    adj = crown.face_adjacency
    bad = (fnc[adj[:, 0]] * fnc[adj[:, 1]]).sum(1) < -0.5
    ctr = crown.triangles_center[adj[bad, 0]]
    hb = ((ctr - c0) @ nrm) / hmax
    dm = cKDTree(marg).query(ctr)[0]
    dpr = cKDTree(prep.vertices).query(ctr)[0]
    print(cid, "| 侧面胖瘦:", " ; ".join(out))
    print("   翻折边", int(bad.sum()), "| 高度分布(0底-1顶)", np.histogram(hb, bins=[-0.5, 0, 0.15, 0.33, 0.66, 1.1])[0].tolist(),
          "| 离颈缘线 <0.5/0.5-1.5/>1.5 mm", int((dm < 0.5).sum()), int(((dm >= 0.5) & (dm < 1.5)).sum()), int((dm >= 1.5).sum()),
          "| 在内表面(贴预备体)", int((dpr < 0.15).sum()), "| 面数", len(crown.faces), flush=True)
    np.save(f"/tmp/fold_ctr_{cid}.npy", ctr)
