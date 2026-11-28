"""出口统一重建：所有调整（补厚、邻接、咬合）做完以后，把外表面重新生成一遍，保证输出的牙冠是干净、可打印的实体。

为什么：外表面是一张网格被贴颈缘、加厚、补厚、邻接、咬合、平滑一步步就地拉出来的，哪一步推得猛一点就会折出翻边、薄翼、尖刺，
一步一步打补丁堵不完（46 号修了邻接，16 号又是补厚）。这里不再修网格，而是：

1. 从最终外表面按面积均匀采样点 + 法向。翻过来的三角形（法向和周围平滑后的法向相反）上的点不要；
2. 最小厚度先在“点”上保证：偏薄的点沿组织面法向推到够厚——推的是点不是网格，不会推出折；
3. GPU 泊松重建（poisson.py，surface nets 提取，天然没有翻折、自相交）；
4. 泊松会把表面整体往里收 0.15–0.3 mm（46 号示例）：重建面每个顶点沿自己的法向贴回到目标点上，贴的量先在网格上平滑——
   干净曲面上沿法向的平滑小偏移不会折；
5. 颈缘一圈 band mm 的带子保留原网格（颈缘线精确），中间换成重建表面，拉链式缝合（voxel_crown.stitch_poisson）；
6. 缝好后量厚度，还差的地方同样沿重建面法向、平滑地补（几轮）。

另有 printable_report：出口检查（封闭、朝向一致、翻边、碎块、最薄），结果写进报告，不合格给警告。
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _adj(mesh: trimesh.Trimesh):
    e = mesh.edges_unique
    nv = len(mesh.vertices)
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1).astype(float)
    return e, nv, deg


def _smooth(mesh: trimesh.Trimesh, f: np.ndarray, iters: int, fixed: np.ndarray | None = None) -> np.ndarray:
    """逐顶点的量在网格上平滑（均匀拉普拉斯；fixed 的顶点保持原值）。"""
    e, nv, deg = _adj(mesh)
    f = np.asarray(f, float).copy()
    one = f.ndim == 1
    if one:
        f = f[:, None]
    keep = f[fixed].copy() if fixed is not None else None
    for _ in range(iters):
        acc = np.empty_like(f)
        for k in range(f.shape[1]):
            acc[:, k] = np.bincount(e[:, 0], f[e[:, 1], k], nv) + np.bincount(e[:, 1], f[e[:, 0], k], nv)
        f = 0.5 * f + 0.5 * acc / deg[:, None]
        if fixed is not None:
            f[fixed] = keep
    return f[:, 0] if one else f


def _ring_max(mesh: trimesh.Trimesh, v: np.ndarray, rings: int) -> np.ndarray:
    e = mesh.edges_unique
    v = np.asarray(v, float).copy()
    for _ in range(rings):
        m = v.copy()
        np.maximum.at(m, e[:, 0], v[e[:, 1]])
        np.maximum.at(m, e[:, 1], v[e[:, 0]])
        v = m
    return v


def _normals_smooth(mesh: trimesh.Trimesh, iters: int = 10) -> np.ndarray:
    n = _smooth(mesh, np.asarray(mesh.vertex_normals, float), iters)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def fold_edges(mesh: trimesh.Trimesh) -> np.ndarray:
    """相邻面法向点积 < 0（夹角 > 90°）的边（face_adjacency 下标）。"""
    fn = mesh.face_normals
    adj = mesh.face_adjacency
    return np.flatnonzero((fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1) < 0)


def _fit_to_points(pm: trimesh.Trimesh, P: np.ndarray, N: np.ndarray, rounds: int = 3, smooth: int = 6, reach: float = 0.6) -> trimesh.Trimesh:
    """重建面沿自己的法向贴回目标点（点到最近目标点沿目标法向的距离，平滑后再挪）。"""
    tree = cKDTree(P)
    v = np.asarray(pm.vertices, float).copy()
    for _ in range(rounds):
        m = trimesh.Trimesh(v, pm.faces, process=False)
        d, j = tree.query(v, k=8)
        w = np.exp(-(d / 0.15) ** 2)
        off = (((P[j] - v[:, None, :]) * N[j]).sum(2) * w).sum(1) / np.maximum(w.sum(1), 1e-9)
        off = np.where(d[:, 0] < reach, off, 0.0)
        off = _smooth(m, off, smooth)
        v = v + _normals_smooth(m, 3) * off[:, None]
    return trimesh.Trimesh(v, pm.faces, process=False)


def _thicken(mesh: trimesh.Trimesh, thickness_fn, crown_thickness: float, movable: np.ndarray, rounds: int = 6, log=None) -> float:
    """干净曲面上补厚：缺的量在 2 圈内取最大、平滑，沿曲面自己的（平滑过的）法向推。原地修改，返回最后的最薄。"""
    tmin = np.inf
    for r in range(rounds):
        v = np.asarray(mesh.vertices, float)
        t = np.full(len(v), np.inf)
        t[movable] = thickness_fn(v[movable])[0]
        fin = np.isfinite(t)
        tmin = float(t[fin].min()) if fin.any() else np.inf
        deficit = np.where(fin, np.clip(crown_thickness + 0.02 - t, 0.0, None), 0.0)
        if deficit.max() <= 0.02:
            break
        amt = np.maximum(_smooth(mesh, _ring_max(mesh, deficit, 2), 6, fixed=~movable), deficit)
        mesh.vertices = v + _normals_smooth(mesh, 3) * amt[:, None]
        if log:
            log(f"          补厚第 {r + 1} 轮：最薄 {tmin:.3f}，偏薄 {int((deficit > 0.02).sum())}，翻边 {len(fold_edges(mesh))}")
    return tmin


def rebuild_outer(outer: trimesh.Trimesh, inner: trimesh.Trimesh, thickness_fn, crown_thickness: float, margin: np.ndarray,
                  movable_from: float, n_points: int = 200_000, res: int = 192, sigma: float = 1.0, band: float = 0.6, log=None):
    """返回 (新外表面, 信息)；失败返回 (None, 信息)。

    thickness_fn(points) → (厚度, 组织面法向)；movable_from：离颈缘线这么远以内不补厚（和补厚的可动区一致）。"""
    from .poisson import poisson_mesh
    from .voxel_crown import _boundary_loops, stitch_poisson

    info: dict = {}
    sn = _normals_smooth(outer, 10)
    pts, fi = trimesh.sample.sample_surface(outer, n_points, seed=0)
    fn = np.asarray(outer.face_normals)[fi]
    ref = sn[np.asarray(outer.faces)[fi]].mean(1)
    good = (fn * ref).sum(1) > 0.2  # 翻过来的、和周围方向不一致的三角形上的点不要
    pts, nrm = np.asarray(pts, float)[good], fn[good]
    info["dropped_points"] = int((~good).sum())
    pts = np.vstack([pts, outer.vertices])
    nrm = np.vstack([nrm, sn])
    mov = cKDTree(margin).query(pts)[0] > movable_from
    # 点上补厚：推完以后在预备体尖角处最近的面会换一个，可能还薄——反复推到全部够厚
    q = pts.copy()
    pushed = np.zeros(len(q), bool)
    for _ in range(8):
        t, tn = thickness_fn(q[mov])
        need = np.where(np.isfinite(t), np.clip(crown_thickness + 0.03 - t, 0.0, None), 0.0)
        if need.max() <= 1e-3:
            break
        q[mov] += tn * need[:, None]
        pushed[np.flatnonzero(mov)[need > 0]] = True
    info["pushed_points"] = int(pushed.sum())
    if log:
        log(f"        点上补厚：推了 {int(pushed.sum())} 个点，剩下最缺 {need.max():.3f} mm")
    pm = poisson_mesh(q, nrm, res, sigma, 0.3)
    pm = _fit_to_points(pm, q, nrm)
    if log:
        d = cKDTree(q).query(np.asarray(pm.vertices))[0]
        log(f"        重建面离目标点：中位 {np.median(d):.3f}，95% {np.percentile(d, 95):.3f} mm；翻边 {len(fold_edges(pm))}")
    st = stitch_poisson(outer, pm, band=band, gap=0.15)
    if st is None or not st.is_winding_consistent or len(_boundary_loops(st)) != 1:
        info["fail"] = "stitch"
        return None, info
    movable = cKDTree(margin).query(st.vertices)[0] > movable_from
    if log:
        pv = np.asarray(pm.vertices)
        pmov = cKDTree(margin).query(pv)[0] > movable_from
        tp = thickness_fn(pv[pmov])[0]
        log(f"        重建面（缝合前）可动区最薄 {np.min(tp[np.isfinite(tp)]):.3f}，偏薄 {int((tp < crown_thickness - 0.01).sum())}")
        th = pv[pmov][tp < crown_thickness - 0.01]
        if len(th):
            dq, jq = cKDTree(q).query(th)
            tq = thickness_fn(q[jq])[0]
            log(f"          这些点最近的目标点：距离 {np.round(np.percentile(dq, [5, 50, 95]), 3)}，目标点厚度 {np.round(np.percentile(tq, [5, 50, 95]), 2)}，"
                f"目标点在可动区 {mov[jq].mean():.0%}，目标点被推过 {pushed[jq].mean():.0%}；它们自己的厚度 {np.round(np.percentile(thickness_fn(th)[0], [5, 50, 95]), 2)}")
        sv = np.asarray(st.vertices)
        ts = np.full(len(sv), np.inf)
        ts[movable] = thickness_fn(sv[movable])[0]
        thin = np.flatnonzero(ts < crown_thickness - 0.01)
        if len(thin):
            dpm = cKDTree(pv).query(sv[thin])[0]
            dold = cKDTree(np.asarray(outer.vertices)).query(sv[thin])[0]
            log(f"        缝合后偏薄 {len(thin)}：离重建面 {np.round(np.percentile(dpm, [5, 50, 95]), 3)}，离原网格 {np.round(np.percentile(dold, [5, 50, 95]), 3)}，"
                f"离颈缘 {np.round(np.percentile(cKDTree(margin).query(sv[thin])[0], [5, 50, 95]), 2)}，厚度 {np.round(np.percentile(ts[thin], [5, 50, 95]), 2)}")
    info["min_thickness"] = round(_thicken(st, thickness_fn, crown_thickness, movable, log=log), 3)
    info["folds"] = int(len(fold_edges(st)))
    return st, info


def printable_report(crown: trimesh.Trimesh, outer: trimesh.Trimesh, margin: np.ndarray, min_thickness: float,
                     crown_thickness: float) -> tuple[dict, list[str]]:
    """出口检查：能不能直接拿去打印。返回 (指标, 不合格项)。"""
    rep = {
        "watertight": bool(crown.is_watertight),
        "winding_consistent": bool(crown.is_winding_consistent),
        "volume_positive": bool(crown.volume > 0),
    }
    fe = fold_edges(outer)
    mid = outer.vertices[outer.face_adjacency_edges[fe]].mean(1) if len(fe) else np.zeros((0, 3))
    dm = cKDTree(margin).query(mid)[0] if len(mid) else np.zeros(0)
    rep["outer_folds"] = int(len(fe))
    rep["outer_folds_off_margin"] = int((dm > 0.3).sum())  # 颈缘 0.3 mm 内（缝合带）另算
    parts = crown.split(only_watertight=False)
    rep["components"] = int(len(parts))
    tri = crown.triangles
    L = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2)
    asp = L.max(1) ** 2 / np.maximum(crown.area_faces * 4 / np.sqrt(3), 1e-12)
    rep["sliver_faces"] = int((asp > 50).sum())
    rep["min_thickness_mm"] = round(float(min_thickness), 3)
    bad = []
    if not rep["watertight"]:
        bad.append("不封闭")
    if not rep["winding_consistent"] or not rep["volume_positive"]:
        bad.append("面朝向不一致")
    if rep["outer_folds_off_margin"] > 0:
        bad.append(f"外表面翻边 {rep['outer_folds_off_margin']} 处")
    if rep["components"] != 1:
        bad.append(f"有 {rep['components']} 个分离的碎块")
    if min_thickness < crown_thickness - 0.05:
        bad.append(f"最薄 {min_thickness:.2f} mm")
    rep["printable"] = not bad
    return rep, bad
