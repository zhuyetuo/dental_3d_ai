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


def winding_number(points: np.ndarray, tris: np.ndarray, chunk: int = 512, device: str = "cuda") -> np.ndarray:
    """广义绕数（立体角之和 / 4π，Van Oosterom 公式），GPU 上暴力算。封闭网格内部 ≈ ±1，外部 ≈ 0；网格有小洞、小褶也稳。"""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    T = torch.as_tensor(np.asarray(tris), dtype=torch.float32, device=device)  # (M,3,3)
    P = torch.as_tensor(np.asarray(points), dtype=torch.float32, device=device)
    out = torch.empty(len(P), device=device)
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk, None, None, :]
        a, b, c = T[None, :, 0] - p[:, :, 0], T[None, :, 1] - p[:, :, 0], T[None, :, 2] - p[:, :, 0]
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        det = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out[s:s + chunk] = 2 * torch.atan2(det, den).sum(1) / (4 * np.pi)
    return out.cpu().numpy()


def make_thickness(inner: trimesh.Trimesh, edge_margin: float = 0.3):
    """可靠的厚度：大小 = 到组织面的距离，正负 = 点在不在预备体里（组织面 + 颈缘处补一个盖子围成封闭体，用广义绕数判断）。
    原来按“最近三角形的法向”定正负，在预备体尖角 / 组织面自己的褶处会错（0.07 mm 内厚度从 1.14 跳到 0.24）。
    返回 fn(points) → (厚度, 推的方向：从组织面最近点指向点、在里面时反过来)。最近点落在组织面开放边缘 edge_margin 内的点记 +inf（同原来）。"""
    from ..margin.cervical import boundary_loops
    from ..meshdist import closest_point

    loops = boundary_loops(inner)
    v = np.asarray(inner.vertices, float)
    f = np.asarray(inner.faces)
    if loops:
        L = np.asarray(loops[0])
        c = len(v)
        # 盖子的走向要和组织面一致（不一致时绕数整体算错）：组织面里走过 L[0] → L[1] 的那个面，盖子就得走 L[1] → L[0]
        a, b = int(L[0]), int(L[1])
        fwd = ((f == a) & (np.roll(f, -1, axis=1) == b)).any()
        cap = np.stack([np.roll(L, -1), L, np.full(len(L), c)], 1) if fwd else np.stack([L, np.roll(L, -1), np.full(len(L), c)], 1)
        tris = np.vstack([v[f], np.concatenate([v, v[L].mean(0)[None]])[cap]])
        edge_tree = cKDTree(v[L])
    else:
        tris, edge_tree = v[f], None
    fnrm = np.asarray(inner.face_normals)
    # 绕数用粗化的封闭体算（顶点按 cell mm 的格子合并，三角形少十几倍）：离表面 near mm 以外粗化误差不影响里外判断；
    # 离表面 near 以内的点用最近三角形的法向定正负（这么近时法向判断可靠，粗化反而不准）
    cell = 0.25
    tv = tris.reshape(-1, 3)
    key = np.floor(tv / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cent = np.zeros((inv.max() + 1, 3))
    np.add.at(cent, inv, tv)
    cent /= np.bincount(inv)[:, None]
    tf = inv.reshape(-1, 3)
    keep = (tf[:, 0] != tf[:, 1]) & (tf[:, 1] != tf[:, 2]) & (tf[:, 0] != tf[:, 2])
    coarse = cent[tf[keep]]
    near = 0.2

    def fn(points):
        points = np.asarray(points, float)
        t = np.full(len(points), np.inf)
        nrm = np.zeros((len(points), 3))
        nrm[:, 2] = 1.0
        if not len(points):
            return t, nrm
        cp, d, tri = closest_point(inner, points)
        inside = np.einsum("ij,ij->i", points - cp, fnrm[tri]) < 0
        far_ = d >= near
        if far_.any():
            inside[far_] = np.abs(winding_number(points[far_], coarse)) > 0.5
        t = np.where(inside, -d, d)
        dirn = points - cp
        ln = np.linalg.norm(dirn, axis=1, keepdims=True)
        dirn = np.where(ln > 1e-6, dirn / np.maximum(ln, 1e-9), fnrm[tri])
        dirn = np.where(inside[:, None], -dirn, dirn)
        nrm = dirn
        if edge_tree is not None:
            t[edge_tree.query(cp)[0] < edge_margin] = np.inf
        return t, nrm

    return fn


def clean_manifold(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """去掉非流形边（3 个以上面共用）上的面，只留最大的连通块。泊松场里偶尔有小空腔，surface nets 提出来是挂在主体上的小气泡
    （16 号示例：96 面和 12 面的两个封闭小块，各靠一条非流形边连着，整颗牙冠就不封闭了）。"""
    from trimesh.grouping import group_rows

    es = m.edges_sorted
    multi = group_rows(es, require_count=None)
    bad = np.zeros(len(m.faces), bool)
    for g in multi:
        if len(g) > 2:
            bad[np.asarray(g) // 3] = True
    if bad.any():
        m = trimesh.Trimesh(m.vertices, np.asarray(m.faces)[~bad], process=False)
        m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        m = max(parts, key=lambda x: len(x.faces))
    return m


def _local_taubin_folds(mesh: trimesh.Trimesh, movable: np.ndarray, rounds: int = 8, ring: int = 3, iters: int = 6) -> None:
    """翻边处周围几圈的可动顶点做 Taubin（λ 0.5 / μ −0.53，不缩体积），原地修改。"""
    v = np.asarray(mesh.vertices, float).copy()
    f = np.asarray(mesh.faces)
    e, nv, deg = _adj(mesh)
    deg = deg[:, None]
    for _ in range(rounds):
        m = trimesh.Trimesh(v, f, process=False)
        fe = fold_edges(m)
        if not len(fe):
            break
        act = np.zeros(nv, bool)
        act[f[m.face_adjacency[fe].ravel()].ravel()] = True
        for _ in range(ring):
            a2 = act.copy()
            a2[e[act[e[:, 0]], 1]] = True
            a2[e[act[e[:, 1]], 0]] = True
            act = a2
        w = (act & movable)[:, None].astype(float)
        for _ in range(iters):
            for s in (0.5, -0.53):
                acc = np.empty_like(v)
                for k in range(3):
                    acc[:, k] = np.bincount(e[:, 0], v[e[:, 1], k], nv) + np.bincount(e[:, 1], v[e[:, 0], k], nv)
                v = v + s * (acc / deg - v) * w
    mesh.vertices = v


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
        dirs = np.zeros((len(v), 3))
        t[movable], dirs[movable] = thickness_fn(v[movable])
        fin = np.isfinite(t)
        tmin = float(t[fin].min()) if fin.any() else np.inf
        deficit = np.where(fin, np.clip(crown_thickness + 0.02 - t, 0.0, None), 0.0)
        if deficit.max() <= 0.03:
            break
        # 方向：从组织面最近点指向顶点（厚度增加最快的方向），在网格上平滑；量：2 圈内取最大再平滑，不小于自己缺的
        amt = np.maximum(_smooth(mesh, _ring_max(mesh, deficit, 2), 6, fixed=~movable), deficit)
        d = _smooth(mesh, dirs * deficit[:, None], 8, fixed=~movable)
        dn = np.linalg.norm(d, axis=1, keepdims=True)
        d = np.where(dn > 1e-9, d / np.maximum(dn, 1e-9), 0.0)
        mesh.vertices = v + d * amt[:, None]
        if log:
            log(f"          补厚第 {r + 1} 轮：最薄 {tmin:.3f}，偏薄 {int((deficit > 0.02).sum())}，翻边 {len(fold_edges(mesh))}")
    return tmin


def rebuild_outer(outer: trimesh.Trimesh, inner: trimesh.Trimesh, thickness_fn, crown_thickness: float, margin: np.ndarray,
                  movable_from: float, n_points: int = 80_000, res: int = 192, sigma: float = 1.0, band: float | None = None, log=None):
    """返回 (新外表面, 信息)；失败返回 (None, 信息)。

    thickness_fn(points) → (厚度, 组织面法向)；movable_from：离颈缘线这么远以内不补厚（和补厚的可动区一致）。"""
    import os

    from .poisson import poisson_mesh
    from .voxel_crown import _boundary_loops, stitch_poisson

    import time

    # 颈缘保留原网格的带宽（mm）；0.3 时 16 号缝合失败、46 翻边更多
    band = float(os.environ.get("REBUILD_BAND", "0.6")) if band is None else band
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
    # 点上补厚。厚度要求在可动区分界线前后平滑过渡（分界线外 0.5 mm 从 0 升起，里面 0.3 mm 到满）：
    # 突变时泊松把分界线外面本来就薄的颈部带过来，分界线上一圈偏薄（45 号示例 0.1 mm）
    dm = cKDTree(margin).query(pts)[0]
    x = np.clip((dm - (movable_from - 0.5)) / 0.8, 0.0, 1.0)
    target = crown_thickness * x * x * (3 - 2 * x) + 0.03 * (x > 0)
    idx = np.flatnonzero(x > 0)
    t0 = time.time()
    q = pts.copy()
    pushed = np.zeros(len(q), bool)
    t, tn = thickness_fn(q[idx])
    sel = np.isfinite(t) & (t < target[idx] + 0.3)  # 只有这些点可能需要推；后面几轮只复查它们（绕数要算到每个三角形，点少才快）
    idx, t, tn = idx[sel], t[sel], tn[sel]
    need = np.zeros(0)
    for it in range(8):
        if it:
            t, tn = thickness_fn(q[idx])
        need = np.where(np.isfinite(t), np.clip(target[idx] - t, 0.0, None), 0.0)
        if not len(need) or need.max() <= 1e-3:
            break
        q[idx] += tn * need[:, None]
        pushed[idx[need > 0]] = True
    info["pushed_points"] = int(pushed.sum())
    if log:
        log(f"        点上补厚：推了 {int(pushed.sum())} 个点，剩下最缺 {(need.max() if len(need) else 0):.3f} mm")
    info["t_point_push"] = round(time.time() - t0, 2)
    t0 = time.time()
    pm = poisson_mesh(q, nrm, res, sigma, 0.3)
    pm = clean_manifold(_fit_to_points(clean_manifold(pm), q, nrm))
    info["t_poisson_fit"] = round(time.time() - t0, 2)
    if log:
        d = cKDTree(q).query(np.asarray(pm.vertices))[0]
        log(f"        重建面离目标点：中位 {np.median(d):.3f}，95% {np.percentile(d, 95):.3f} mm；翻边 {len(fold_edges(pm))}")
    t0 = time.time()
    st = stitch_poisson(outer, pm, band=band, gap=0.15)
    info["t_stitch"] = round(time.time() - t0, 2)
    if st is None or not st.is_winding_consistent or len(_boundary_loops(st)) != 1:
        info["fail"] = "stitch"
        return None, info
    from trimesh.grouping import group_rows

    if any(len(g) > 2 for g in group_rows(st.edges_sorted, require_count=None)):  # 缝出非流形边：整颗牙冠不封闭，宁可不用
        info["fail"] = "non-manifold"
        return None, info
    parts = st.split(only_watertight=False)
    if len(parts) > 1:  # 脱开的小气泡（16 号示例 58 面、12 面的封闭小块）不要
        info["dropped_pieces"] = len(parts) - 1
        st = max(parts, key=lambda p: len(p.faces))
        if len(_boundary_loops(st)) != 1:
            info["fail"] = "pieces"
            return None, info
    # 保留下来的颈缘带是原网格，带着原来的翻边（16 号体素路示例颈缘 1 mm 内约 280 处）：翻边处局部 Taubin，颈缘线一圈不动
    rim = _boundary_loops(st)[0]
    d_rim = cKDTree(st.vertices[rim]).query(st.vertices)[0]
    band_tidy = int(os.environ.get("REBUILD_BAND_TIDY", "8"))
    if band_tidy:
        n0 = len(fold_edges(st))
        t0 = time.time()
        _local_taubin_folds(st, d_rim > 0.04, rounds=band_tidy)
        info["t_band_tidy"] = round(time.time() - t0, 2)
        if log:
            log(f"        颈缘带去翻边：{n0} → {len(fold_edges(st))}")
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
                f"目标点在可动区 {(x[jq] > 0).mean():.0%}，目标点被推过 {pushed[jq].mean():.0%}；它们自己的厚度 {np.round(np.percentile(thickness_fn(th)[0], [5, 50, 95]), 2)}")
        sv = np.asarray(st.vertices)
        ts = np.full(len(sv), np.inf)
        ts[movable] = thickness_fn(sv[movable])[0]
        thin = np.flatnonzero(ts < crown_thickness - 0.01)
        if len(thin):
            dpm = cKDTree(pv).query(sv[thin])[0]
            dold = cKDTree(np.asarray(outer.vertices)).query(sv[thin])[0]
            log(f"        缝合后偏薄 {len(thin)}：离重建面 {np.round(np.percentile(dpm, [5, 50, 95]), 3)}，离原网格 {np.round(np.percentile(dold, [5, 50, 95]), 3)}，"
                f"离颈缘 {np.round(np.percentile(cKDTree(margin).query(sv[thin])[0], [5, 50, 95]), 2)}，厚度 {np.round(np.percentile(ts[thin], [5, 50, 95]), 2)}")
    t0 = time.time()
    info["min_thickness"] = round(_thicken(st, thickness_fn, crown_thickness, movable, log=log), 3)
    info["t_thicken"] = round(time.time() - t0, 2)
    info["folds"] = int(len(fold_edges(st)))
    return st, info


def _cut_and_snap(pm: trimesh.Trimesh, rim: np.ndarray, polar, blend: float = 0.4):
    """整面重建的颈缘：泊松面按每个方位角上颈缘线的高度切掉下面的部分，切口一圈顶点吸到颈缘线（同方位角处），
    吸的位移在网格上平滑过渡（blend mm 内）。polar(points) → (θ, r, h)。返回开口只有一圈的网格，失败返回 None。"""
    from .voxel_crown import _boundary_loops

    th_r, _, h_r = polar(rim)
    o = np.argsort(th_r)
    tt = np.concatenate([th_r[o] - 2 * np.pi, th_r[o], th_r[o] + 2 * np.pi])

    def at(vals, th):
        return np.interp(th, tt, np.tile(vals[o], 3))

    v = np.asarray(pm.vertices, float)
    th, _, h = polar(v)
    above = h > at(h_r, th)
    f = np.asarray(pm.faces)
    keep = above[f].all(1)
    m = trimesh.Trimesh(v, f[keep], process=False)
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if not len(parts):
        return None
    m = max(parts, key=lambda p: len(p.faces))
    loops = _boundary_loops(m)
    if not loops:
        return None
    # 里面的小洞（切到泊松面上的小凹处）补上：扇形
    if len(loops) > 1:
        vv, ff = [np.asarray(m.vertices, float)], [np.asarray(m.faces)]
        nxt = len(vv[0])
        for L in loops[1:]:
            vv.append(vv[0][L].mean(0)[None])
            ff.append(np.array([[L[(i + 1) % len(L)], L[i], nxt] for i in range(len(L))]))
            nxt += 1
        m = trimesh.Trimesh(np.vstack(vv), np.vstack(ff), process=False)
        loops = _boundary_loops(m)
    b = loops[0]
    v = np.asarray(m.vertices, float)
    thb, _, _ = polar(v[b])
    target = np.stack([at(rim[:, k], thb) for k in range(3)], 1)
    disp = np.zeros_like(v)
    disp[b] = target - v[b]
    fixed = np.zeros(len(v), bool)
    fixed[b] = True
    d_b = cKDTree(v[b]).query(v)[0]
    far_ = d_b > blend
    fixed |= far_
    disp = _smooth(m, disp, 30, fixed=fixed)
    m.vertices = v + disp
    return m


def _cut_and_zip(pm: trimesh.Trimesh, rim: np.ndarray, polar, gap: float = 0.15):
    """整面重建的颈缘（拉链版）：泊松面在颈缘线上方 gap mm 处切开，切口和原颈缘线（rim，按顺序的一圈点）之间拉链式铺三角带。
    颈缘线原样保留；切口锯齿在 gap 这一条窄带里被三角带吸收，不用把锯齿硬吸到颈缘线上（那样会挤皱）。"""
    from .voxel_crown import _boundary_loops, _zipper

    th_r, _, h_r = polar(rim)
    o = np.argsort(th_r)
    tt = np.concatenate([th_r[o] - 2 * np.pi, th_r[o], th_r[o] + 2 * np.pi])
    v = np.asarray(pm.vertices, float)
    th, _, h = polar(v)
    above = h > np.interp(th, tt, np.tile(h_r[o], 3)) + gap
    f = np.asarray(pm.faces)
    m = trimesh.Trimesh(v, f[above[f].all(1)], process=False)
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if not len(parts):
        return None
    m = max(parts, key=lambda p: len(p.faces))
    loops = _boundary_loops(m)
    if not loops:
        return None
    if len(loops) > 1:  # 切口以外的小洞补上
        vv, ff = [np.asarray(m.vertices, float)], [np.asarray(m.faces)]
        nxt = len(vv[0])
        for L in loops[1:]:
            vv.append(vv[0][L].mean(0)[None])
            ff.append(np.array([[L[(i + 1) % len(L)], L[i], nxt] for i in range(len(L))]))
            nxt += 1
        m = trimesh.Trimesh(np.vstack(vv), np.vstack(ff), process=False)
        loops = _boundary_loops(m)
    b = np.asarray(loops[0])
    mv = np.asarray(m.vertices, float)
    # 两圈同一旋转方向（按方位角）
    thb = polar(mv[b])[0]
    if np.median(np.diff(np.unwrap(thb))) < 0:
        b = b[::-1]
    R = np.arange(len(rim))
    if np.median(np.diff(np.unwrap(th_r))) < 0:
        R = R[::-1]
    nm = len(mv)
    V = np.vstack([mv, rim])
    Z = _zipper(b, R + nm, V)
    # 三角带朝向跟着重建面
    zc = V[Z].mean(1)
    zn = np.cross(V[Z[:, 1]] - V[Z[:, 0]], V[Z[:, 2]] - V[Z[:, 0]])
    near = cKDTree(m.triangles_center).query(zc)[1]
    if (zn * m.face_normals[near]).sum() < 0:
        Z = Z[:, [0, 2, 1]]
    out = trimesh.Trimesh(V, np.vstack([np.asarray(m.faces), Z]), process=False)
    if not out.is_winding_consistent:  # 重建面自己的朝向和拉链带对不上：把重建面翻过来再拉
        Z2 = Z[:, [0, 2, 1]]
        out = trimesh.Trimesh(V, np.vstack([np.asarray(m.faces), Z2]), process=False)
    return out


def rebuild_full(outer: trimesh.Trimesh, outer_loop: np.ndarray, polar, up: np.ndarray, thickness_fn, crown_thickness: float,
                 margin: np.ndarray, movable_from: float, n_points: int = 80_000, res: int = 192, sigma: float = 1.0, log=None):
    """方案 A：整个外表面（含颈缘带）都从泊松重建，颈缘线靠切 + 吸保证，不缝合、不保留原网格。返回 (新外表面, 信息)。"""
    import time

    from .poisson import poisson_mesh
    from .voxel_crown import _boundary_loops

    info: dict = {"mode": "full"}
    t0 = time.time()
    sn = _normals_smooth(outer, 10)
    pts, fi = trimesh.sample.sample_surface(outer, n_points, seed=0)
    fn = np.asarray(outer.face_normals)[fi]
    ref = sn[np.asarray(outer.faces)[fi]].mean(1)
    good = (fn * ref).sum(1) > 0.2
    pts, nrm = np.asarray(pts, float)[good], fn[good]
    pts = np.vstack([pts, outer.vertices])
    nrm = np.vstack([nrm, sn])
    info["dropped_points"] = int((~good).sum())
    # 颈缘线往下延伸几圈假点（沿 −up，法向用颈缘处外表面的），让泊松面越过颈缘线、切口落在完整的面上（不然泊松在开口处往里卷）
    rim = np.asarray(outer.vertices[outer_loop], float)
    ext = [rim - up[None] * s for s in (0.1, 0.2, 0.35, 0.5)]
    ext_n = np.tile(sn[outer_loop], (len(ext), 1))
    pts = np.vstack([pts] + ext)
    nrm = np.vstack([nrm, ext_n])
    dm = cKDTree(margin).query(pts)[0]
    x = np.clip((dm - (movable_from - 0.5)) / 0.8, 0.0, 1.0)
    target = crown_thickness * x * x * (3 - 2 * x) + 0.03 * (x > 0)
    idx = np.flatnonzero(x > 0)
    q = pts.copy()
    t, tn = thickness_fn(q[idx])
    sel = np.isfinite(t) & (t < target[idx] + 0.3)
    idx, t, tn = idx[sel], t[sel], tn[sel]
    for it in range(8):
        if it:
            t, tn = thickness_fn(q[idx])
        need = np.where(np.isfinite(t), np.clip(target[idx] - t, 0.0, None), 0.0)
        if not len(need) or need.max() <= 1e-3:
            break
        q[idx] += tn * need[:, None]
    info["t_point_push"] = round(time.time() - t0, 2)
    t0 = time.time()
    pm = poisson_mesh(q, nrm, res, sigma, 0.5)
    import os

    # 贴回时偏移量在网格上平滑的次数：小了会把原网格上的褶（颈缘带）也贴回来
    pm = clean_manifold(_fit_to_points(clean_manifold(pm), q, nrm, smooth=int(os.environ.get("REBUILD_FIT_SMOOTH", "6"))))
    info["t_poisson_fit"] = round(time.time() - t0, 2)
    if log:
        log(f"        泊松 + 贴回后翻边 {len(fold_edges(pm))}")
    t0 = time.time()
    from trimesh.grouping import group_rows

    def ok(s):
        if s is None or len(_boundary_loops(s)) != 1:
            return "cut"
        if any(len(g) > 2 for g in group_rows(s.edges_sorted, require_count=None)):
            return "non-manifold"
        if not s.is_winding_consistent:
            return "winding"
        return None

    # 颈缘先试拉链（不挤皱），不行再试切开后吸到颈缘线
    st, why = None, None
    for name, fn_ in (("zip", _cut_and_zip), ("snap", _cut_and_snap)):
        try:
            cand = fn_(pm, rim, polar)
        except Exception as exc:  # noqa: BLE001
            cand, why = None, f"{name}: {type(exc).__name__}"
            continue
        why = ok(cand)
        if why is None:
            st = cand
            info["rim"] = name
            break
        why = f"{name}: {why}"
    info["t_cut"] = round(time.time() - t0, 2)
    if st is None:
        info["fail"] = why
        return None, info
    if log:
        log(f"        整面重建：切后面 {len(st.faces)}，翻边 {len(fold_edges(st))}，开口圈 {len(_boundary_loops(st)[0])} 点（原颈缘 {len(rim)}）")
    b = _boundary_loops(st)[0]
    d_rim = cKDTree(st.vertices[b]).query(st.vertices)[0]
    _local_taubin_folds(st, d_rim > 0.04, rounds=8)
    movable = cKDTree(margin).query(st.vertices)[0] > movable_from
    t0 = time.time()
    _thicken(st, thickness_fn, crown_thickness, movable, log=log)
    # 补厚推出来的褶再局部平滑一次，平滑可能薄一点，再补一次（量小，不会再推出褶）
    _local_taubin_folds(st, d_rim > 0.04, rounds=8)
    info["min_thickness"] = round(_thicken(st, thickness_fn, crown_thickness, movable, rounds=3, log=log), 3)
    info["t_thicken"] = round(time.time() - t0, 2)
    info["folds"] = int(len(fold_edges(st)))
    if log:
        log(f"        整面重建完成：翻边 {info['folds']}，最薄 {info['min_thickness']}")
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
