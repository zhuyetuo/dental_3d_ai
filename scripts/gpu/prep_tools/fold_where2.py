"""翻边出在切口网格（等值面）还是过渡圈（loft 新加的顶点）；切口边界离颈缘多远。"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path.home() / "zyt/dental_3d_ai/ml"))
from dental_ai.generation.rebuild import fold_edges  # noqa: E402
from dental_ai.margin.cervical import boundary_loops  # noqa: E402

for root in sys.argv[1:]:
    root = Path(root)
    out = trimesh.load(root / "rb/out.ply", process=False)
    cut = trimesh.load(root / "rb/cut.ply", process=False)
    nc = len(cut.vertices)
    R = out.vertices[boundary_loops(out)[0]]
    B = cut.vertices[boundary_loops(cut)[0]]
    dB = cKDTree(R).query(B)[0]
    fc = fold_edges(cut)
    mc = cut.vertices[cut.face_adjacency_edges[fc]].mean(1)
    dmc = cKDTree(R).query(mc)[0] if len(mc) else np.zeros(0)
    fe = fold_edges(out)
    e = out.face_adjacency_edges[fe]
    mid = out.vertices[e].mean(1)
    dm = cKDTree(R).query(mid)[0]
    loft = (e >= nc).any(1)
    off = dm > 0.3
    print(root.name, f"切口边界离颈缘 中位 {np.median(dB):.2f} p95 {np.percentile(dB, 95):.2f} max {dB.max():.2f}",
          f"| 切口网格翻边 {len(fc)}（>0.3: {(dmc > 0.3).sum()}）",
          f"| 最终 >0.3 翻边 {off.sum()}：在过渡圈 {(off & loft).sum()}，在切口网格 {(off & ~loft).sum()}")
    print("   >0.3 翻边离颈缘距离分位 (10/50/90):", np.round(np.percentile(dm[off], [10, 50, 90]), 2).tolist() if off.any() else "-",
          " 高度(沿 z 相对颈缘最低)…")
    # 切口顶点被移动了多少（拉普拉斯 / 去翻边）
    mv = np.linalg.norm(out.vertices[:nc] - cut.vertices, axis=1)
    sel = np.unique(e[off & ~loft].ravel())
    sel = sel[sel < nc]
    if len(sel):
        print("   切口网格上的翻边顶点被挪了", np.round(np.percentile(mv[sel], [0, 50, 100]), 3).tolist(),
              "离切口边界", np.round(np.percentile(cKDTree(B).query(cut.vertices[sel])[0], [0, 50, 100]), 2).tolist())
