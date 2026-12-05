"""颈缘处“竖直 + 径向”剖面（6 个方位）：预备体、重建前外表面、外表面实体、保厚壳、体积面、切口网格、最终外表面、颈缘。
    sec_rim.py out.png <dump 根目录>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

sys.path.insert(0, str(Path.home() / "zyt/dental_3d_ai/ml"))
from dental_ai.margin.cervical import boundary_loops  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
root = Path(sys.argv[2])
d = next(p for p in root.iterdir() if p.is_dir() and p.name != "rb")
up = np.asarray(json.loads((d / "info.json").read_text())["up"])
rb = root / "rb"
L = {k: trimesh.load(rb / f"{k}.ply", process=False) for k in ("in_outer", "outer_solid", "shell", "vol", "cut", "out")}
die = trimesh.load(d / "die.ply", process=False)
out = L["out"]
R = out.vertices[boundary_loops(out)[0]]
B = L["cut"].vertices[boundary_loops(L["cut"])[0]]
c = R.mean(0)
u = np.cross(up, [1.0, 0, 0]); u /= np.linalg.norm(u)
w = np.cross(up, u)
dR = R - c
thR = np.arctan2(dR @ w, dR @ u)
angs = np.linspace(-np.pi, np.pi, 6, endpoint=False) + 0.3
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
style = [("预备体", die, "#888888", 1.2), ("重建前外表面", L["in_outer"], "#2c7be5", 1.0), ("外表面实体", L["outer_solid"], "#1098ad", 0.8),
         ("保厚壳", L["shell"], "#ae3ec9", 0.8), ("体积面", L["vol"], "#2b8a3e", 1.0), ("最终外表面", out, "#e8590c", 1.8)]
for ax, a in zip(axes.ravel(), angs):
    rad = np.cos(a) * u + np.sin(a) * w
    nrm = np.cross(up, rad)
    i = int(np.argmin(np.abs(np.angle(np.exp(1j * (thR - a))))))
    p0 = R[i]
    for name, m, col, lw in style:
        try:
            s = m.section(plane_origin=c, plane_normal=nrm)
        except Exception:  # noqa: BLE001
            s = None
        if s is None:
            continue
        first = True
        for ent in s.discrete:
            q = ent - p0
            keep = (q @ rad) > -4 - 0 * q[:, 0]
            ax.plot(q @ rad, q @ up, color=col, lw=lw, label=name if first else None)
            first = False
    for pts, col, lab in ((R, "red", "颈缘（最终外表面底边）"), (B, "black", "切口边界")):
        q = pts - p0
        near = np.abs(q @ nrm) < 0.15
        ax.scatter(q[near] @ rad, q[near] @ up, s=16, c=col, zorder=6, label=lab)
    ax.set_xlim(-2.5, 1.5)
    ax.set_ylim(-1.0, 2.5)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(f"{d.name} 方位 {np.degrees(a):.0f}°（右 = 牙外侧）")
axes[0, 0].legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=80)
print("ok")
