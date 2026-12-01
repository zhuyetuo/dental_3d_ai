"""咬合面 + 两个侧面放大对比：python occl_cmp.py out.png 标题1:病例1 标题2:病例2 ..."""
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
out = sys.argv[1]
items = [a.split(":", 1) for a in sys.argv[2:]]
root = Path("/data/cases")
fig, axs = plt.subplots(len(items), 3, figsize=(15, 5 * len(items)), squeeze=False)
for row, (title, cid) in enumerate(items):
    d = root / cid
    fdi = sorted((d / "result").glob("crown_*.stl"))[0].stem.split("_")[1]
    crown = trimesh.load(d / "result" / f"crown_{fdi}.stl")
    prep = trimesh.load(d / "result" / f"prep_{fdi}.stl")
    marg = np.asarray(json.load(open(d / "result" / "margins.json"))[fdi]["points"], float)
    ant = trimesh.load(d / "antagonist.obj")
    c0 = marg.mean(0)
    up = ant.vertices[cKDTree(ant.vertices).query(c0, k=2000)[1]].mean(0) - c0
    up /= np.linalg.norm(up)
    _, _, vt = np.linalg.svd(marg - c0)
    u = vt[0] - (vt[0] @ up) * up
    u /= np.linalg.norm(u)
    v = np.cross(up, u)
    dp = cKDTree(prep.vertices).query(crown.triangles_center)[0]
    m = crown.submesh([np.flatnonzero(dp > 0.2)], append=True)
    for col, (vn, dvec) in enumerate((("咬合面", up), ("颊侧", v), ("邻面", u))):
        ax = axs[row, col]
        ref = v if abs(dvec @ up) > 0.9 else up
        right = np.cross(ref, dvec); right /= np.linalg.norm(right)
        upv = np.cross(dvec, right)
        L = 0.5 * dvec + 0.6 * upv + 0.4 * right
        L /= np.linalg.norm(L)
        tri = np.asarray(m.vertices)[np.asarray(m.faces)] - c0
        n = np.asarray(m.face_normals)
        keep = n @ dvec > 0.0
        tri, n = tri[keep], n[keep]
        o = np.argsort(tri.mean(1) @ dvec)
        tri, n = tri[o], n[o]
        xy = np.stack([tri @ right, tri @ upv], axis=2)
        sh = np.clip(n @ L, 0, 1) ** 1.5 * 0.85 + 0.1
        ax.add_collection(PolyCollection(xy, facecolors=np.clip(np.c_[sh * .93, sh * .9, sh * .84], 0, 1), edgecolors="none"))
        ax.set_aspect("equal"); ax.axis("off"); ax.autoscale_view()
        ax.set_title(f"{title} {fdi} {vn}", fontsize=12)
fig.tight_layout()
fig.savefig(out, dpi=85)
print("ok")
