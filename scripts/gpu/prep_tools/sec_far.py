"""切口边界离颈缘最远的 6 个方位：过颈缘点、含“上”和径向的竖直剖面，画各层（直接用平面求交线段）。
    sec_far.py out.png <dump 根目录> [n_pick]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, str(Path.home() / "zyt/dental_3d_ai/ml"))
from dental_ai.margin.cervical import boundary_loops  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
root = Path(sys.argv[2])
d = next(p for p in root.iterdir() if p.is_dir() and p.name not in ("rb", "st"))
up = np.asarray(json.loads((d / "info.json").read_text())["up"], float)
up /= np.linalg.norm(up)
rb = root / "rb"
L = {k: trimesh.load(rb / f"{k}.ply", process=False) for k in ("in_outer", "outer_solid", "shell", "vol", "cut", "out", "prep_skirt") if (rb / f"{k}.ply").exists()}
die = trimesh.load(d / "die.ply", process=False)
out = L["out"]
R = out.vertices[boundary_loops(out)[0]]
B = L["cut"].vertices[boundary_loops(L["cut"])[0]]
dB, iR = cKDTree(R).query(B)
c = R.mean(0)
order = np.argsort(-dB)
pick = []
for i in order:
    if all(np.linalg.norm(B[i] - B[j]) > 1.5 for j in pick):
        pick.append(i)
    if len(pick) == 6:
        break
style = [("预备体裙边实体", L.get("prep_skirt"), "#f59f00", 3.0), ("预备体", die, "#555555", 1.6),("重建前外表面", L.get("in_outer"), "#2c7be5", 1.2), ("外表面实体", L.get("outer_solid"), "#15aabf", 0.8),
         ("保厚壳", L.get("shell"), "#ae3ec9", 1.0), ("体积面", L.get("vol"), "#2b8a3e", 1.2), ("最终外表面", out, "#e8590c", 2.0)]
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
for ax, i in zip(axes.ravel(), pick):
    p0 = R[iR[i]]
    hr = (p0 - c) - ((p0 - c) @ up) * up
    rad = hr / np.linalg.norm(hr)
    nrm = np.cross(up, rad)
    for name, m, col, lw in style:
        if m is None:
            continue
        seg = trimesh.intersections.mesh_plane(m, nrm, p0)
        if not len(seg):
            continue
        q = seg - p0
        xy = np.stack([q @ rad, q @ up], axis=-1)
        keep = (np.abs(xy) < 4).all(axis=(1, 2))
        if keep.any():
            ax.add_collection(LineCollection(xy[keep], colors=col, linewidths=lw, label=name))
    for pts, col, lab in ((R, "red", "颈缘环"), (B, "black", "切口边界")):
        q = pts - p0
        near = np.abs(q @ nrm) < 0.12
        ax.scatter(q[near] @ rad, q[near] @ up, s=14, c=col, zorder=6, label=lab)
    q = B[i] - p0
    ax.scatter([q @ rad], [q @ up], s=90, facecolors="none", edgecolors="k", lw=2, zorder=7)
    ax.set_xlim(-3, 2)
    ax.set_ylim(-1.5, 3)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(f"{d.name} 切口离颈缘 {dB[i]:.2f} mm（右 = 牙外侧，上 = 冠方）", fontsize=10)
axes[0, 0].legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=75)
print("ok", np.round(dB[pick], 2).tolist())
