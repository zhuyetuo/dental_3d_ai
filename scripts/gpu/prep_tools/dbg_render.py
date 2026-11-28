"""调试图：外表面（蓝）+ 组织面（橙），厚度<0.5 的顶点（紫）、翻边（红），在翻边最多的那个邻面角附近放大。
    python dbg_render.py out.png 补厚前 收尾"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
out, tags = sys.argv[1], sys.argv[2:]
D = [dict(np.load(f"/tmp/dbg_{t}.npz")) for t in tags]
last = D[-1]
up = last["up"]
c0 = last["margin"].mean(0)
fm = last["ov"][last["fold"]].mean(1)
# 翻边最多的方位：按方位角聚
_, _, vt = np.linalg.svd(last["margin"] - c0)
u = vt[0] - (vt[0] @ up) * up
u /= np.linalg.norm(u)
v = np.cross(up, u)


def faces_xy(V, F, dvec, right, upv, keep_center, rad):
    tri = V[F] - c0
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ctr = tri.mean(1)
    near = np.linalg.norm(ctr - keep_center, axis=1) < rad
    k = near
    tri, n = tri[k], n[k]
    o = np.argsort(tri.mean(1) @ dvec)
    tri, n = tri[o], n[o]
    xy = np.stack([tri @ right, tri @ upv], axis=2)
    return xy, n, tri.mean(1) @ dvec


rows = []
for side, dvec in (("+u 邻面", u), ("-u 邻面", -u)):
    sel = (fm - c0) @ dvec > 0
    if sel.sum() == 0:
        continue
    center = np.median(fm[sel] - c0, axis=0)
    rows.append((side, dvec, center))
fig, axs = plt.subplots(len(rows), len(D) * 2, figsize=(5 * len(D) * 2, 5 * len(rows)), squeeze=False)
for r, (side, dvec, center) in enumerate(rows):
    for j, d in enumerate(D):
        for kk, (vn, view) in enumerate((("正对邻面", dvec), ("剖面(从颊侧看)", v))):
            ax = axs[r, j * 2 + kk]
            right = np.cross(up, view); right /= np.linalg.norm(right)
            L = 0.6 * view + 0.6 * up + 0.3 * right; L /= np.linalg.norm(L)
            if kk == 1:
                # 剖面：只取靠近中心平面 ±0.4 mm 的三角形边
                for V, F, col in ((d["iv"], d["if_"], "orange"), (d["ov"], d["of"], "tab:blue")):
                    tri = V[F] - c0
                    s = tri @ view - center @ view
                    cut = (s.min(1) < 0) & (s.max(1) > 0)
                    for t in tri[cut]:
                        p = t @ np.c_[right, up]
                        ax.plot(np.r_[p[:, 0], p[0, 0]], np.r_[p[:, 1], p[0, 1]], color=col, lw=0.4)
                ax.set_title(f"{tags[j]} {side} 剖面（橙=组织面 蓝=外表面）", fontsize=9)
            else:
                for V, F, base in ((d["iv"], d["if_"], (1.0, .7, .4)), (d["ov"], d["of"], (.75, .85, 1.0))):
                    xy, n, _ = faces_xy(V, F, view, right, up, center, 4.0)
                    sh = np.clip(n @ L, 0, 1) * .8 + .2
                    keep = n @ view > 0
                    ax.add_collection(PolyCollection(xy[keep], facecolors=np.clip(np.c_[sh * base[0], sh * base[1], sh * base[2]][keep], 0, 1), edgecolors="none", alpha=0.9))
                thin = np.isfinite(d["t"]) & (d["t"] < 0.5)
                p = d["ov"][thin] - c0
                ax.scatter(p @ right, p @ up, s=4, c="purple", zorder=5)
                f2 = d["ov"][d["fold"]].mean(1) - c0
                ax.scatter(f2 @ right, f2 @ up, s=6, c="red", zorder=6)
                ax.set_title(f"{tags[j]} {side}（紫=厚度<0.5 红=翻边）", fontsize=9)
            ax.set_aspect("equal"); ax.autoscale_view()
            cx, cy = center @ right, center @ up
            ax.set_xlim(cx - 4, cx + 4); ax.set_ylim(cy - 4, cy + 4)
fig.tight_layout()
fig.savefig(out, dpi=80)
print("ok")
