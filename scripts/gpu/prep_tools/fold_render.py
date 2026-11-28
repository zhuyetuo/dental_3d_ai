"""翻边定位图：牙冠外表面 4 个侧面 + 咬合面，夹角>90° 的边标红。
    python fold_render.py out.png case_id [crown.stl 覆盖]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
out, cid = sys.argv[1], sys.argv[2]
d = Path("/data/cases") / cid
fdi = sorted((d / "result").glob("crown_*.stl"))[0].stem.split("_")[1]
crown = trimesh.load(sys.argv[3] if len(sys.argv) > 3 else d / "result" / f"crown_{fdi}.stl", process=False)
crown.merge_vertices()
prep = trimesh.load(d / "result" / f"prep_{fdi}.stl")
marg = np.asarray(json.load(open(d / "result" / "margins.json"))[fdi]["points"], float)
ant = trimesh.load(d / "antagonist.obj")
c0 = marg.mean(0)
near_ant = ant.vertices[cKDTree(ant.vertices).query(c0, k=2000)[1]].mean(0)
up = near_ant - c0
up /= np.linalg.norm(up)
_, _, vt = np.linalg.svd(marg - c0)
u = vt[0] - (vt[0] @ up) * up
u /= np.linalg.norm(u)
v = np.cross(up, u)

dp = cKDTree(prep.vertices).query(crown.triangles_center)[0]
fo = dp > 0.2
fn = crown.face_normals
adj = crown.face_adjacency
dot = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1)
e = crown.face_adjacency_edges
mid = crown.vertices[e].mean(1)
bad = (dot < 0) & fo[adj[:, 0]] & fo[adj[:, 1]]
bm, bn = mid[bad], fn[adj[bad, 0]] + fn[adj[bad, 1]]
dm = cKDTree(marg).query(bm)[0]
h = (bm - c0) @ up
print("翻边", int(bad.sum()), "离颈缘中位", np.round(np.median(dm), 2), "高度分位", np.round(np.percentile(h, [10, 50, 90]), 2))
# 按方位角统计（u 方向 = 颈缘主轴，大约近远中）
ang = np.degrees(np.arctan2((bm - c0) @ v, (bm - c0) @ u))
hist, _ = np.histogram(ang, bins=8, range=(-180, 180))
print("方位角 45° 一格 (-180..180):", hist.tolist())

m = crown.submesh([np.flatnonzero(fo)], append=True)
views = [("侧面 +u", u), ("侧面 +v", v), ("侧面 -u", -u), ("侧面 -v", -v), ("咬合面", up)]
fig, axs = plt.subplots(1, len(views), figsize=(4 * len(views), 4.4))
for ax, (vn, dvec) in zip(axs, views):
    ref = v if abs(dvec @ up) > 0.9 else up
    right = np.cross(ref, dvec); right /= np.linalg.norm(right)
    upv = np.cross(dvec, right)
    L = 0.7 * dvec + 0.5 * upv + 0.3 * right
    L /= np.linalg.norm(L)
    tri = np.asarray(m.vertices)[np.asarray(m.faces)] - c0
    n = np.asarray(m.face_normals)
    keep = n @ dvec > 0.05
    tri, n = tri[keep], n[keep]
    o = np.argsort(tri.mean(1) @ dvec)
    tri, n = tri[o], n[o]
    xy = np.stack([tri @ right, tri @ upv], axis=2)
    sh = np.clip(n @ L, 0, 1) * 0.8 + 0.15
    ax.add_collection(PolyCollection(xy, facecolors=np.clip(np.c_[sh * .82, sh * .88, sh * .97], 0, 1), edgecolors="none"))
    k = (bm - c0) @ dvec > 0
    p = bm[k] - c0
    ax.scatter(p @ right, p @ upv, s=6, c="red", zorder=5)
    ax.set_aspect("equal"); ax.axis("off"); ax.autoscale_view(); ax.set_title(vn)
fig.suptitle(f"{fdi} 号牙冠翻边（红点）共 {int(bad.sum())} 处")
fig.tight_layout()
fig.savefig(out, dpi=90)
print("ok")
