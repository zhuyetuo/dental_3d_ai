"""体积法出口重建（PREP_REBUILD=vol）：在体素网格上构造封闭实体，按构造保证可打印。

核心思路（docs/HANDOFF.md 3.1.4）：
1. 把外表面和组织面分别沿 -up 向下延伸成封闭体（裙边延到网格底面以下），
   在牙轴局部坐标系 (u, v, up) 的 0.06 mm 规则网格上，用 GPU 三轴（X/Y/Z 多数投票）
   射线奇偶求占据场：翻边是“正-反-正”多穿两次，奇偶不变，对 2000+ 处翻边天然免疫。
2. 组织面占据场并入组织面表面体素栅格化（防止去倒凹薄棱被漏掉），用 GPU 精确可分离 3D EDT 算 SDF。
   厚度按构造保证：phi = smooth_min(phi_outer - iso_bias, phi_prep - target_t)，
   高度门控用按方位角的颈缘底线 z_floor(θ)（防止深扇贝形颈缘误把轴面当颈缘以下）。
3. 严格亏格 0（χ = 2）保障：默认 close_r = 0（不侵蚀邻接凸点），仅当等值面亏格 > 0 时
   对合并实体做最小半径闭运算重提，彻底消灭原翻边留下的拓扑柄孔。
   GPU 单调鞍点消除 + 稀疏激活格 Surface Nets（显存峰值 < 150 MB，绝不 OOM）提取规则流形。
4. 整三角形流形切割 + 捏点/耳三角剥离 + 严格递增弧长多圈拉链连回精确颈缘外环，
   交替局部纯拉普拉斯与保流形 2-to-2 边翻转清零颈缘外翻边，保持原组织面完全不变。
"""
from __future__ import annotations

import os
import time

import numpy as np

def _resolve_device(device: str = "cuda") -> str:
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from ..margin.cervical import boundary_loops


def _ext_skirt(mesh: trimesh.Trimesh, loop: np.ndarray, z_skirt: float) -> np.ndarray:
    """把局部坐标系下的开放网格 (V, F) 沿边界环 loop 竖直向下延到 z_skirt，返回所有三角形 (M, 3, 3)。"""
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces, np.int64)
    L = np.asarray(loop, np.int64)
    n = len(L)
    top = v[L]
    bot = top.copy()
    bot[:, 2] = z_skirt
    a, b = int(L[0]), int(L[1])
    fwd = ((f == a) & (np.roll(f, -1, axis=1) == b)).any()
    nxt = (np.arange(n) + 1) % n
    if fwd:
        t1 = np.stack([top[nxt], top, bot], axis=1)
        t2 = np.stack([top[nxt], bot, bot[nxt]], axis=1)
    else:
        t1 = np.stack([top, top[nxt], bot[nxt]], axis=1)
        t2 = np.stack([top, bot[nxt], bot], axis=1)
    return np.vstack([v[f], t1, t2])


def _ray_parity_axis(tris_g, shape, ax: int, device: str = "cuda", chunk_pairs: int = 500_000):
    """沿坐标轴 ax 朝 +inf 发射射线，算奇偶占据。tris_g 为网格索引坐标 (M, 3, 3) GPU float64 张量。"""
    import torch

    a, b = (ax + 1) % 3, (ax + 2) % 3
    Na, Nb, Nc = shape[a], shape[b], shape[ax]
    eps_a = 1.37291e-4
    eps_b = 2.71828e-4
    ta = tris_g[:, :, a] - eps_a
    tb = tris_g[:, :, b] - eps_b
    tc = tris_g[:, :, ax]

    det = (ta[:, 1] - ta[:, 0]) * (tb[:, 2] - tb[:, 0]) - (ta[:, 2] - ta[:, 0]) * (tb[:, 1] - tb[:, 0])
    ia0 = torch.ceil(ta.min(dim=1).values).long().clamp(0, Na)
    ia1 = torch.floor(ta.max(dim=1).values).long().clamp(-1, Na - 1)
    ib0 = torch.ceil(tb.min(dim=1).values).long().clamp(0, Nb)
    ib1 = torch.floor(tb.max(dim=1).values).long().clamp(-1, Nb - 1)
    valid = (det.abs() > 1e-12) & (ia1 >= ia0) & (ib1 >= ib0)
    if not valid.any():
        return torch.zeros(shape, dtype=torch.bool, device=_resolve_device(device))

    ta, tb, tc = ta[valid], tb[valid], tc[valid]
    ia0, ia1, ib0, ib1 = ia0[valid], ia1[valid], ib0[valid], ib1[valid]
    na = ia1 - ia0 + 1
    nb = ib1 - ib0 + 1
    cnt = na * nb

    hits = torch.zeros(Na * Nb * Nc, dtype=torch.int32, device=_resolve_device(device))
    cum = torch.cumsum(cnt, dim=0)
    n_tris = len(cnt)
    s = 0
    while s < n_tris:
        base_cum = int(cum[s - 1].item()) if s > 0 else 0
        target = base_cum + chunk_pairs
        e = int(torch.searchsorted(cum, target, right=True).item())
        e = min(max(e, s + 1), n_tris)

        c_sub = cnt[s:e]
        total = int(c_sub.sum().item())
        t_id = torch.repeat_interleave(torch.arange(s, e, device=_resolve_device(device)), c_sub)
        starts = torch.cumsum(c_sub, dim=0) - c_sub
        local = torch.arange(total, device=_resolve_device(device)) - starts[t_id - s]
        ia = ia0[t_id] + local // nb[t_id]
        ib = ib0[t_id] + local % nb[t_id]

        pa = ia.double()
        pb = ib.double()
        a0, a1, a2 = ta[t_id, 0], ta[t_id, 1], ta[t_id, 2]
        b0, b1, b2 = tb[t_id, 0], tb[t_id, 1], tb[t_id, 2]
        e0 = (a1 - a0) * (pb - b0) - (b1 - b0) * (pa - a0)
        e1 = (a2 - a1) * (pb - b1) - (b2 - b1) * (pa - a1)
        e2 = (a0 - a2) * (pb - b2) - (b0 - b2) * (pa - a2)
        inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))
        if inside.any():
            ia_i = ia[inside]
            ib_i = ib[inside]
            tid_i = t_id[inside]
            e0i, e1i, e2i = e0[inside], e1[inside], e2[inside]
            area = e0i + e1i + e2i
            hit_c = (e1i * tc[tid_i, 0] + e2i * tc[tid_i, 1] + e0i * tc[tid_i, 2]) / area
            pos = hit_c > 0.0
            if pos.any():
                kmax = torch.floor(hit_c[pos]).long().clamp(max=Nc - 1)
                flat = (ia_i[pos] * Nb + ib_i[pos]) * Nc + kmax
                hits.index_add_(0, flat, torch.ones(len(flat), dtype=torch.int32, device=_resolve_device(device)))
        s = e

    hits = hits.view(Na, Nb, Nc)
    hits_above = torch.flip(torch.cumsum(torch.flip(hits, dims=[-1]), dim=-1), dims=[-1])
    occ_abc = (hits_above & 1) != 0
    inv_perm = [0, 0, 0]
    inv_perm[a] = 0
    inv_perm[b] = 1
    inv_perm[ax] = 2
    return occ_abc.permute(*inv_perm).contiguous()


def voxelize_solid_gpu(tris: np.ndarray, origin: np.ndarray, h: float, shape: tuple[int, int, int], device: str = "cuda") -> np.ndarray:
    """三轴（X/Y/Z）多数投票射线奇偶体素化，返回 bool numpy 数组 (Nx, Ny, Nz)。"""
    import torch

    device = _resolve_device(device)
    T = torch.as_tensor(np.ascontiguousarray(tris, dtype=np.float64), device=_resolve_device(device))
    O = torch.as_tensor(np.ascontiguousarray(origin, dtype=np.float64), device=_resolve_device(device))
    G = (T - O) / float(h)
    votes = torch.zeros(shape, dtype=torch.int8, device=_resolve_device(device))
    for ax in (0, 1, 2):
        votes += _ray_parity_axis(G, shape, ax, device=_resolve_device(device)).to(torch.int8)
    return (votes >= 2).cpu().numpy()


def _rasterize_surface(mesh: trimesh.Trimesh, origin: np.ndarray, h: float, shape: tuple[int, int, int], n_samples: int = 120_000) -> np.ndarray:
    """把网格表面高密度采样并栅格化到体素掩码中，确保任意薄棱 / 倒凹填补尖刺都不会被漏掉。"""
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=0)
    pts = np.vstack([np.asarray(pts, float), np.asarray(mesh.vertices, float)])
    ijk = np.rint((pts - origin[None]) / float(h)).astype(np.int64)
    ok = ((ijk >= 0) & (ijk < np.asarray(shape)[None])).all(axis=1)
    ijk = ijk[ok]
    mask = np.zeros(shape, dtype=bool)
    mask[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return mask


def _edt1d_gpu(D, dim: int):
    """沿张量 D 的指定维度做精确 1D 平方距离变换（低显存分块 <= 64 MB）。"""
    import torch

    D_perm = D.movedim(dim, -1).contiguous()
    orig_shape = D_perm.shape
    L = orig_shape[-1]
    B = D_perm.numel() // L
    flat = D_perm.view(B, L)
    idx = torch.arange(L, dtype=torch.float32, device=D.device)
    diff2 = (idx[:, None] - idx[None, :]) ** 2
    out = torch.empty_like(flat)
    chunk = max(1, int(16_000_000 // max(L * L, 1)))
    for s in range(0, B, chunk):
        sub = flat[s:s + chunk]
        out[s:s + chunk] = (sub[:, None, :] + diff2[None, :, :]).min(dim=-1).values
    return out.view(orig_shape).movedim(-1, dim).contiguous()


def _edt3d_gpu(mask_bool, device: str = "cuda"):
    """GPU 精确可分离 3D 欧氏距离变换（对 True 位置算到最近 False 位置的距离，单位：格）。"""
    import torch

    m = torch.as_tensor(mask_bool, dtype=torch.bool, device=_resolve_device(device))
    D = torch.where(m, torch.full(m.shape, 1e9, dtype=torch.float32, device=_resolve_device(device)), torch.zeros(m.shape, dtype=torch.float32, device=_resolve_device(device)))
    D = _edt1d_gpu(D, 0)
    D = _edt1d_gpu(D, 1)
    D = _edt1d_gpu(D, 2)
    return torch.sqrt(D.clamp(min=0.0))


def _gaussian3d_gpu(vol, sigma: float):
    """GPU 可分离 3D 高斯滤波。"""
    import torch
    import torch.nn.functional as F

    if sigma <= 0:
        return vol
    r = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=vol.device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    v = vol[None, None]
    v = F.pad(v, (r, r, 0, 0, 0, 0), mode="replicate")
    v = F.conv3d(v, k.view(1, 1, 1, 1, -1))
    v = F.pad(v, (0, 0, r, r, 0, 0), mode="replicate")
    v = F.conv3d(v, k.view(1, 1, 1, -1, 1))
    v = F.pad(v, (0, 0, 0, 0, r, r), mode="replicate")
    v = F.conv3d(v, k.view(1, 1, -1, 1, 1))
    return v[0, 0]


def _sdf_from_occ_gpu(occ: np.ndarray, h: float, sigma: float = 0.7, device: str = "cuda"):
    """GPU 二值占据场 → 有符号距离场（内部 < 0，外部 > 0，单位 mm），返回 GPU float32 张量。"""
    import torch

    m = torch.as_tensor(occ, dtype=torch.bool, device=_resolve_device(device))
    d_out = _edt3d_gpu(~m, device=_resolve_device(device))
    d_in = _edt3d_gpu(m, device=_resolve_device(device))
    phi = torch.where(m, -(d_in - 0.5), d_out - 0.5) * float(h)
    del m, d_out, d_in
    if sigma > 0:
        phi = _gaussian3d_gpu(phi, sigma)
    return phi


_EXACT_CACHE: dict = {}


def _exact_samples(tris: np.ndarray, h: float):
    """三角形上的密采样点、所在面的法向和 KD 树；同一组三角形（闭运算的几次重试）只建一次。"""
    tris = np.asarray(tris, float)
    import hashlib

    key = (hashlib.sha1(np.ascontiguousarray(tris).tobytes()).hexdigest(), float(h))  # 按内容（几十 MB 也只要几十毫秒）
    if _EXACT_CACHE.get("k") == key:
        return _EXACT_CACHE["v"]
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    ok = area2 > 1e-12
    tris, cr, area2 = tris[ok], cr[ok], area2[ok]
    nrm = cr / area2[:, None]
    total = float(area2.sum() * 0.5)
    n = int(np.clip(total / (0.3 * h) ** 2, 300_000, 2_500_000))
    rng = np.random.default_rng(0)
    fi = rng.choice(len(tris), size=n, p=area2 / area2.sum())
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    pts = tris[fi, 0] * (1 - r1)[:, None] + tris[fi, 1] * (r1 * (1 - r2))[:, None] + tris[fi, 2] * (r1 * r2)[:, None]
    v = (pts, nrm[fi], cKDTree(pts))
    _EXACT_CACHE.clear()
    _EXACT_CACHE.update(k=key, v=v)
    return v


def _refine_sdf_exact(phi, tris: np.ndarray, origin: np.ndarray, h: float, band_vox: float = 4.0, tol_vox: float = 1.0):
    """零面附近 ±band 内把 EDT 距离换成到三角形面片的点到平面距离（符号仍按占据场）。

    二值占据做 EDT 得到的距离是按体素台阶量化的：平缓的牙面上每跨一层体素就有一个台阶，等值面上表现为一圈圈
    等高线纹和成块的网格纹，后面的高斯 / Taubin 只能压小、去不掉。这里在零面附近用密采样点 + 法向的点到平面距离，
    几个最近点按距离加权，距离不再量化。和 EDT 相差超过 tol（翻边夹在实体里的面、比体素还薄的结构）的格子保留 EDT，
    所以翻边免疫这一点不变。返回 (phi, 换掉的比例)。
    """
    import torch

    band = band_vox * h
    sel = phi.abs() < band
    idx = sel.nonzero(as_tuple=False)
    if not len(idx):
        return phi, 0.0
    pts, pnrm, tree = _exact_samples(tris, h)
    q = idx.double().cpu().numpy() * h + np.asarray(origin, float)[None]
    # 超过 band + tol 的距离反正用不上（和 EDT 差太多会被拒），限定查询半径，远处的格子不用在树里找
    dd, ii = tree.query(q, k=6, workers=-1, distance_upper_bound=(band_vox + tol_vox + 0.5) * h)
    miss = ~np.isfinite(dd)
    ii = np.where(miss, 0, ii)
    pp = np.abs(((q[:, None, :] - pts[ii]) * pnrm[ii]).sum(-1))
    w = np.where(miss, 0.0, 1.0 / (np.where(miss, 1.0, dd) + 0.1 * h))
    wsum = w.sum(1)
    d = np.where(wsum > 0, np.minimum((pp * w).sum(1) / np.maximum(wsum, 1e-12), np.where(miss[:, 0], np.inf, dd[:, 0])), np.inf)
    old = phi[sel]
    d_t = torch.as_tensor(d, dtype=old.dtype, device=old.device)
    good = torch.isfinite(d_t) & ((d_t - old.abs()).abs() < tol_vox * h)
    new = torch.where(good, torch.where(old < 0, -d_t, d_t), old)
    out = phi.clone()
    out[sel] = new
    return out, round(float(good.float().mean()), 3)


def _binary_closing_gpu(occ: np.ndarray, iterations: int) -> np.ndarray:
    """和 scipy.ndimage.binary_closing(occ, iterations=n) 一样（6 邻域结构元、边界外当 0），在 GPU 上做。
    CPU 版在 230³ 的格子上闭运算 7 次要几十秒（16 号示例等值面这一步 85 s 的大头）。"""
    import torch
    import torch.nn.functional as F

    dev = _resolve_device("cuda")
    k = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float16 if dev == "cuda" else torch.float32, device=dev)
    k[0, 0, 1, 1, :] = 1
    k[0, 0, 1, :, 1] = 1
    k[0, 0, :, 1, 1] = 1
    x = torch.as_tensor(occ, device=dev)[None, None].to(k.dtype)

    def dil(t, pad_value):
        return (F.conv3d(F.pad(t, (1, 1, 1, 1, 1, 1), value=pad_value), k) > 0.5).to(k.dtype)

    for _ in range(iterations):
        x = dil(x, 0.0)
    for _ in range(iterations):  # 腐蚀 = 补集膨胀的补集；scipy 腐蚀时边界外当 0，补集里就是 1
        x = 1.0 - dil(1.0 - x, 1.0)
    return (x[0, 0] > 0.5).cpu().numpy()


def _margin_dist_gpu(origin: np.ndarray, h: float, shape: tuple[int, int, int], margin_pts: np.ndarray, device: str = "cuda"):
    """计算每个体素到密集颈缘点集的最近 3D 距离 d_margin（GPU 分片）。"""
    import torch

    Nx, Ny, Nz = shape
    M = torch.as_tensor(margin_pts, dtype=torch.float32, device=_resolve_device(device))
    xs = torch.arange(Nx, dtype=torch.float32, device=_resolve_device(device)) * h + float(origin[0])
    ys = torch.arange(Ny, dtype=torch.float32, device=_resolve_device(device)) * h + float(origin[1])
    zs = torch.arange(Nz, dtype=torch.float32, device=_resolve_device(device)) * h + float(origin[2])
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    d2_xy = ((xy[:, None, :] - M[None, :, :2]) ** 2).sum(dim=-1)
    mz = M[:, 2]

    d_out = torch.empty((Nx * Ny, Nz), dtype=torch.float32, device=_resolve_device(device))
    step = 8
    for k0 in range(0, Nz, step):
        k1 = min(k0 + step, Nz)
        dz = zs[k0:k1][None, :, None] - mz[None, None, :]
        d2 = d2_xy[:, None, :] + dz * dz
        d_out[:, k0:k1] = torch.sqrt(d2.min(dim=-1).values.clamp(min=0.0))
    return d_out.view(Nx, Ny, Nz)


def _margin_floor_grid(origin: np.ndarray, h: float, shape: tuple[int, int, int], margin_loc: np.ndarray, bins: int = 72, window: int = 3) -> np.ndarray:
    """在局部 (x, y) 网格上算各方位颈缘线的最低高度 z_floor(θ)（与 prep_crown._margin_floor 同口径），
    防止深扇贝形颈缘处 3D 最近点跳到高位邻面颈缘，误把轴面当成颈缘以下。"""
    t_m = np.arctan2(margin_loc[:, 1], margin_loc[:, 0])
    h_m = margin_loc[:, 2]
    k = np.floor((t_m + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    low = np.full(bins, np.inf)
    np.minimum.at(low, k, h_m)
    idx = np.arange(bins)
    ok = np.isfinite(low)
    low = np.interp(idx, idx[ok], low[ok], period=bins)
    low = np.min([np.roll(low, s) for s in range(-window, window + 1)], axis=0)

    Nx, Ny = shape[0], shape[1]
    xs = np.arange(Nx, dtype=float) * h + float(origin[0])
    ys = np.arange(Ny, dtype=float) * h + float(origin[1])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    theta = np.arctan2(gy, gx)
    x = (theta + np.pi) / (2 * np.pi) * bins - 0.5
    return np.interp(x, idx, low, period=bins).astype(np.float32)


# 前牙颈缘缝合实验开关（12-05，默认全关）：REBUILD_ANT_OPEN / BLEND / CUT / FLOOR / TLO / DM / LOFT /
# EMERGE（出龈收拢）/ CLOSE_BAND（闭运算避开颈缘带）/ DEFOLD（过渡带加强去折角）/ FLOODOCC（外表面按“走不到”体素化） / CUTC（切口方位绕颈缘中心）/ CGATE（邻接门槛按本方位颈缘）。
# 8 颗难例上逐个和组合试过，没有一个比现行做法稳定更好（不可打印 6/8 → 6–8/8）。根因：前牙外形在颈缘高度比颈缘宽 0.5–1.6 mm，
# 切口离颈缘远，过渡带太长就翻边；需要“外形在颈缘处收拢”这一级（模型或出龈轮廓），不是缝合局部能修好的。见 docs/HANDOFF.md。


def _margin_floor_local(origin: np.ndarray, h: float, shape: tuple[int, int, int], margin_loc: np.ndarray, z_floor: np.ndarray,
                        inset: float = 0.3, ramp: float = 0.5) -> np.ndarray:
    """前牙（12-05）：颈缘线水平轮廓以外（含颈缘本身）用同方位的颈缘高度，轮廓以内（轴壁）才用方位窗口最低高度 z_floor。
    只用 z_floor 时，预备体裙边在“窗口最低高度”和“本方位颈缘”之间那一段被当成颈缘以上、按冠厚外扩：前牙邻面颈缘比最低处
    高 3–5 mm，牙颈外面多出一圈 ~0.5 mm 的套子（体积面在颈缘高度比颈缘靠外 0.3–0.8 mm），切口只能切在套子上，颈缘带翻边。"""
    t = np.arctan2(margin_loc[:, 1], margin_loc[:, 0])
    r = np.hypot(margin_loc[:, 0], margin_loc[:, 1])
    o = np.argsort(t)
    te = np.concatenate([t[o] - 2 * np.pi, t[o], t[o] + 2 * np.pi])
    ze = np.tile(margin_loc[o, 2], 3)
    re = np.tile(r[o], 3)
    Nx, Ny = shape[0], shape[1]
    xs = np.arange(Nx, dtype=float) * h + float(origin[0])
    ys = np.arange(Ny, dtype=float) * h + float(origin[1])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    th = np.arctan2(gy, gx)
    rr = np.hypot(gx, gy)
    zm = np.interp(th, te, ze)
    rm = np.interp(th, te, re)
    wi = np.clip((rm - inset - rr) / ramp, 0.0, 1.0)
    wi = wi * wi * (3 - 2 * wi)
    return (wi * z_floor + (1.0 - wi) * np.maximum(zm, z_floor)).astype(np.float32)


def _margin_z_by_theta(origin: np.ndarray, h: float, shape: tuple[int, int, int], margin_loc: np.ndarray) -> np.ndarray:
    """每个 xy 格点按方位插值的颈缘高度（局部坐标，颈缘中心在原点）。"""
    t = np.arctan2(margin_loc[:, 1], margin_loc[:, 0])
    o = np.argsort(t)
    te = np.concatenate([t[o] - 2 * np.pi, t[o], t[o] + 2 * np.pi])
    ze = np.tile(margin_loc[o, 2], 3)
    xs = np.arange(shape[0], dtype=float) * h + float(origin[0])
    ys = np.arange(shape[1], dtype=float) * h + float(origin[1])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.interp(np.arctan2(gy, gx), te, ze).astype(np.float32)


def _emergence_converge(V: np.ndarray, outer_loop: np.ndarray, rim: np.ndarray, band: float = 1.2,
                        nbin: int = 72, max_shift: float = 2.0) -> tuple[np.ndarray, dict]:
    """出龈收拢（前牙，12-05）：外表面在颈缘高度比颈缘环宽时，按方位把颈缘以上 band mm 内的外表面水平径向收进来，
    颈缘高度处收满（外表面底部正好落在颈缘环上），往上平滑减到 0。切口于是贴着颈缘，过渡带短、不用往里折。
    V：局部坐标外表面顶点；rim：局部坐标颈缘环（冠颈缘 + 边缘厚度）。只往里收，不往外推。"""
    c = rim[:, :2].mean(0)
    tr = np.arctan2(rim[:, 1] - c[1], rim[:, 0] - c[0])
    rr = np.hypot(rim[:, 0] - c[0], rim[:, 1] - c[1])
    o = np.argsort(tr)
    te = np.concatenate([tr[o] - 2 * np.pi, tr[o], tr[o] + 2 * np.pi])

    def at(th, val):
        return np.interp(th, te, np.tile(val[o], 3))

    q = V[:, :2] - c
    th = np.arctan2(q[:, 1], q[:, 0])
    r = np.hypot(q[:, 0], q[:, 1])
    dz = V[:, 2] - at(th, rim[:, 2])
    rt = at(th, rr)
    kb = np.floor((th + np.pi) / (2 * np.pi) * nbin).astype(int) % nbin
    # 每个方位格：颈缘高度附近（-0.15 ~ +0.3 mm）外表面的最大半径 − 颈缘半径；没有就看外表面底边环
    near = (dz > -0.15) & (dz < 0.3)
    loop_mask = np.zeros(len(V), bool)
    loop_mask[np.asarray(outer_loop, int)] = True
    d = np.full(nbin, np.nan)
    ex = r - rt
    for b in range(nbin):
        sel = near & (kb == b)
        if not sel.any():
            sel = loop_mask & (kb == b)
        if sel.any():
            d[b] = ex[sel].max()
    ok = ~np.isnan(d)
    if ok.sum() < nbin // 3:
        return V, {"emerge": "skip"}
    xb = np.arange(nbin)
    d = np.interp(xb, np.concatenate([xb[ok] - nbin, xb[ok], xb[ok] + nbin]), np.tile(d[ok], 3))
    d = np.clip(d, 0.0, max_shift)
    for _ in range(2):  # 方位上轻微平滑，避免一格一格的台阶
        d = 0.5 * d + 0.25 * (np.roll(d, 1) + np.roll(d, -1))
    tb = (xb + 0.5) / nbin * 2 * np.pi - np.pi
    dv = np.interp(th, np.concatenate([tb - 2 * np.pi, tb, tb + 2 * np.pi]), np.tile(d, 3))
    w = np.clip(1.0 - dz / band, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    shift = np.minimum(dv * w, 0.7 * r)
    Vn = V.copy()
    scale = (r - shift) / np.maximum(r, 1e-6)
    Vn[:, 0] = c[0] + q[:, 0] * scale
    Vn[:, 1] = c[1] + q[:, 1] * scale
    return Vn, {"emerge_med": round(float(np.median(d)), 3), "emerge_max": round(float(d.max()), 3)}


def _cap_closed(mesh: trimesh.Trimesh, loop: np.ndarray, drop: float = 0.0) -> np.ndarray:
    """前牙（12-05）：开放网格沿边界环 loop 用扇形盖子封口（扇心 = 环的重心再往下 drop mm），返回三角形汤 (M, 3, 3)。
    代替竖直裙边：前牙邻面颈缘陡，从高处竖直挂下来的裙边会穿过下面的预备体面，射线奇偶体素化在穿过的地方里外颠倒。"""
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces, np.int64)
    L = np.asarray(loop, np.int64)
    top = v[L]
    ctr = top.mean(0)
    ctr[2] = ctr[2] - drop
    nxt = np.roll(top, -1, axis=0)
    cap = np.stack([top, nxt, np.broadcast_to(ctr, top.shape)], axis=1)
    return np.vstack([v[f], cap])


def _resolve_saddles_gpu(phi, max_iters: int = 30):
    """单调消除 3D 格网中导致 Surface Nets 产生 4-边的所有 2x2 面棋盘格 [-,+;+,-] 鞍点。"""
    import torch

    s = phi.clone()
    s = torch.where(s.abs() < 1e-6, torch.where(s >= 0, torch.full_like(s, 1e-6), torch.full_like(s, -1e-6)), s)
    for _ in range(max_iters):
        neg = s < 0
        c_xy = (neg[:-1, :-1, :] == neg[1:, 1:, :]) & (neg[1:, :-1, :] == neg[:-1, 1:, :]) & (neg[:-1, :-1, :] != neg[1:, :-1, :])
        c_yz = (neg[:, :-1, :-1] == neg[:, 1:, 1:]) & (neg[:, 1:, :-1] == neg[:, :-1, 1:]) & (neg[:, :-1, :-1] != neg[:, 1:, :-1])
        c_zx = (neg[:-1, :, :-1] == neg[1:, :, 1:]) & (neg[1:, :, :-1] == neg[:-1, :, 1:]) & (neg[:-1, :, :-1] != neg[1:, :, :-1])
        if not (c_xy.any() or c_yz.any() or c_zx.any()):
            break
        for mask, axes in ((c_xy, (0, 1)), (c_yz, (1, 2)), (c_zx, (0, 2))):
            pts = mask.nonzero(as_tuple=False)
            if not len(pts):
                continue
            a, b = axes
            offs = ((0, 0), (1, 0), (0, 1), (1, 1))
            coords, vals = [], []
            for da, db in offs:
                p = pts.clone()
                p[:, a] += da
                p[:, b] += db
                coords.append(p)
                vals.append(s[p[:, 0], p[:, 1], p[:, 2]])
            V = torch.stack(vals, dim=1)
            score = torch.where(V < 0, V.abs(), torch.full_like(V, 1e9))
            idx = score.argmin(dim=1)
            for k in range(4):
                sel = idx == k
                if sel.any():
                    p = coords[k][sel]
                    s[p[:, 0], p[:, 1], p[:, 2]] = 1e-4
    return s


def _surface_nets_rect(s, origin: np.ndarray, h: float) -> trimesh.Trimesh:
    """低显存稀疏激活格 GPU Surface Nets（仅对 ~1% 跨零立方体算角点与边，显存 < 60 MB），
    过零点夹紧 [0.15, 0.85] + 最平展对角线剖分。"""
    import torch

    Nx, Ny, Nz = s.shape
    dev = s.device
    s = torch.where(s.abs() < 1e-6, torch.where(s >= 0, torch.full_like(s, 1e-6), torch.full_like(s, -1e-6)), s)
    neg = s < 0
    Cx, Cy, Cz = Nx - 1, Ny - 1, Nz - 1
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
             if sum(abs(corners[i][t] - corners[j][t]) for t in range(3)) == 1]

    # 先用 bool 掩码找跨零立方体（仅占 ~15 MB，不分配全网格 8×float32 700 MB 张量）
    any_neg = torch.zeros((Cx, Cy, Cz), dtype=torch.bool, device=dev)
    any_pos = torch.zeros((Cx, Cy, Cz), dtype=torch.bool, device=dev)
    for a, b, c in corners:
        cn = neg[a:a + Cx, b:b + Cy, c:c + Cz]
        any_neg |= cn
        any_pos |= ~cn
    active = any_neg & any_pos
    del any_neg, any_pos
    ijk = active.nonzero(as_tuple=False)  # (A, 3)
    nv = len(ijk)
    if nv == 0:
        return trimesh.Trimesh()

    # 仅对激活的 A 个立方体取 8 个角点的值与插值边（< 5 MB）
    c_off = torch.tensor(corners, dtype=torch.long, device=dev)  # (8, 3)
    pts_c = ijk[:, None, :] + c_off[None, :, :]  # (A, 8, 3)
    vals = s[pts_c[:, :, 0], pts_c[:, :, 1], pts_c[:, :, 2]]  # (A, 8)
    acc = torch.zeros((nv, 3), dtype=torch.float32, device=dev)
    cnt = torch.zeros(nv, dtype=torch.float32, device=dev)
    c_flt = c_off.float()
    for i, j in edges:
        va, vb = vals[:, i], vals[:, j]
        cross = (va < 0) != (vb < 0)
        if not cross.any():
            continue
        t = (va / (va - vb).where(cross, torch.ones_like(va))).clamp(0.15, 0.85)
        pos = c_flt[i][None] + t[:, None] * (c_flt[j] - c_flt[i])[None]
        acc += pos * cross[:, None]
        cnt += cross
    verts_g = ijk.float() + acc / cnt[:, None].clamp(min=1.0)
    del pts_c, vals, acc, cnt

    vid = torch.full((Cx, Cy, Cz), -1, dtype=torch.long, device=dev)
    vid[active] = torch.arange(nv, device=dev)

    dims = (Nx, Ny, Nz)
    quads = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        sl0 = [slice(0, dims[k]) for k in range(3)]
        sl0[ax] = slice(0, dims[ax] - 1)
        sl1 = list(sl0)
        sl1[ax] = slice(1, dims[ax])
        s0 = neg[tuple(sl0)]
        s1 = neg[tuple(sl1)]
        cross = s0 != s1
        m = torch.zeros_like(cross)
        idx = [slice(None)] * 3
        idx[b] = slice(1, dims[b] - 1)
        idx[c] = slice(1, dims[c] - 1)
        m[tuple(idx)] = True
        cross = cross & m
        p = cross.nonzero(as_tuple=False)
        if not len(p):
            continue
        flip = s0[cross]
        q = []
        for db, dc in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            o = p.clone()
            o[:, b] += db
            o[:, c] += dc
            q.append(vid[o[:, 0], o[:, 1], o[:, 2]])
        q = torch.stack(q, dim=1)
        q = torch.where(flip[:, None], q, q.flip(1))
        quads.append(q)
    del vid
    Q = torch.cat(quads, dim=0)
    Q = Q[(Q >= 0).all(dim=1)]
    p0, p1, p2, p3 = verts_g[Q[:, 0]], verts_g[Q[:, 1]], verts_g[Q[:, 2]], verts_g[Q[:, 3]]

    def _nrm(pa, pb, pc):
        n = torch.cross(pb - pa, pc - pa, dim=-1)
        return n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    dot02 = (_nrm(p0, p1, p2) * _nrm(p0, p2, p3)).sum(dim=-1)
    dot13 = (_nrm(p0, p1, p3) * _nrm(p1, p2, p3)).sum(dim=-1)
    use13 = dot13 > dot02
    tA = torch.where(use13[:, None], Q[:, [0, 1, 3]], Q[:, [0, 1, 2]])
    tB = torch.where(use13[:, None], Q[:, [1, 2, 3]], Q[:, [0, 2, 3]])
    f = torch.cat([tA, tB], dim=0)
    verts = verts_g.cpu().numpy() * float(h) + np.asarray(origin, float)[None, :]
    m_out = trimesh.Trimesh(verts, f.cpu().numpy(), process=False)
    if m_out.is_watertight and m_out.volume < 0:
        m_out.invert()
    return m_out


def marching_tetrahedra_gpu(phi, origin: np.ndarray, h: float, device: str = "cuda") -> trimesh.Trimesh:
    """GPU Marching Tetrahedra（Kuhn 6-tet 剖分）：严格封闭流形兜底（低显存稀疏激活）。"""
    import torch

    S = torch.as_tensor(phi, dtype=torch.float32, device=_resolve_device(device))
    S = torch.where(S.abs() < 1e-5, torch.where(S >= 0, torch.full_like(S, 1e-5), torch.full_like(S, -1e-5)), S)
    Nx, Ny, Nz = S.shape
    Cx, Cy, Cz = Nx - 1, Ny - 1, Nz - 1
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    c_off = torch.tensor(corners, dtype=torch.long, device=_resolve_device(device))
    TETS = torch.tensor(
        [[0, 4, 6, 7], [0, 2, 3, 7], [0, 1, 5, 7],
         [0, 4, 7, 5], [0, 1, 7, 3], [0, 2, 7, 6]],
        dtype=torch.long, device=_resolve_device(device),
    )
    neg = S < 0
    any_neg = torch.zeros((Cx, Cy, Cz), dtype=torch.bool, device=_resolve_device(device))
    any_pos = torch.zeros((Cx, Cy, Cz), dtype=torch.bool, device=_resolve_device(device))
    for a, b, c in corners:
        cn = neg[a:a + Cx, b:b + Cy, c:c + Cz]
        any_neg |= cn
        any_pos |= ~cn
    ijk = (any_neg & any_pos).nonzero(as_tuple=False)
    del any_neg, any_pos
    if len(ijk) == 0:
        return trimesh.Trimesh()

    cube_pts = ijk[:, None, :] + c_off[None, :, :]
    cube_val = S[cube_pts[:, :, 0], cube_pts[:, :, 1], cube_pts[:, :, 2]]
    cube_flat = (cube_pts[:, :, 0] * Ny + cube_pts[:, :, 1]) * Nz + cube_pts[:, :, 2]
    tet_val = cube_val[:, TETS].reshape(-1, 4)
    tet_flat = cube_flat[:, TETS].reshape(-1, 4)
    tet_pts = cube_pts[:, TETS].reshape(-1, 4, 3)

    t_neg = tet_val < 0
    n_neg = t_neg.sum(dim=1)
    mask1, mask3, mask2 = (n_neg == 1), (n_neg == 3), (n_neg == 2)
    EVEN_1 = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2], [2, 0, 1, 3], [3, 0, 2, 1]], dtype=torch.long, device=_resolve_device(device))
    EVEN_2 = {(0, 1): [0, 1, 2, 3], (0, 2): [0, 2, 3, 1], (0, 3): [0, 3, 1, 2],
              (1, 2): [1, 2, 0, 3], (1, 3): [1, 3, 2, 0], (2, 3): [2, 3, 0, 1]}

    tri_u_list, tri_v_list, tri_pu_list, tri_pv_list, tri_su_list, tri_sv_list = [], [], [], [], [], []

    def _emit_tri(f_src, p_src, s_src, e_a, e_b):
        idx = torch.arange(len(f_src), device=_resolve_device(device))[:, None]
        tri_u_list.append(f_src[idx, e_a])
        tri_v_list.append(f_src[idx, e_b])
        tri_pu_list.append(p_src[idx, e_a])
        tri_pv_list.append(p_src[idx, e_b])
        tri_su_list.append(s_src[idx, e_a])
        tri_sv_list.append(s_src[idx, e_b])

    if mask1.any():
        f1, p1, s1, neg1 = tet_flat[mask1], tet_pts[mask1], tet_val[mask1], t_neg[mask1]
        perm = EVEN_1[neg1.long().argmax(dim=1)]
        _emit_tri(f1, p1, s1, perm[:, [0, 0, 0]], perm[:, [1, 2, 3]])
    if mask3.any():
        f3, p3, s3, neg3 = tet_flat[mask3], tet_pts[mask3], tet_val[mask3], t_neg[mask3]
        perm = EVEN_1[(~neg3).long().argmax(dim=1)]
        _emit_tri(f3, p3, s3, perm[:, [0, 0, 0]], perm[:, [1, 3, 2]])
    if mask2.any():
        f2, p2, s2, neg2 = tet_flat[mask2], tet_pts[mask2], tet_val[mask2], t_neg[mask2]
        code = neg2[:, 0].long() + neg2[:, 1].long() * 2 + neg2[:, 2].long() * 4 + neg2[:, 3].long() * 8
        lut = torch.zeros((16, 4), dtype=torch.long, device=_resolve_device(device))
        for (i, j), prm in EVEN_2.items():
            lut[(1 << i) | (1 << j)] = torch.tensor(prm, dtype=torch.long, device=_resolve_device(device))
        perm = lut[code]
        _emit_tri(f2, p2, s2, perm[:, [0, 0, 1]], perm[:, [2, 3, 3]])
        _emit_tri(f2, p2, s2, perm[:, [0, 1, 1]], perm[:, [2, 3, 2]])

    u = torch.cat(tri_u_list, dim=0)
    v = torch.cat(tri_v_list, dim=0)
    pu = torch.cat(tri_pu_list, dim=0)
    pv = torch.cat(tri_pv_list, dim=0)
    su = torch.cat(tri_su_list, dim=0)
    sv = torch.cat(tri_sv_list, dim=0)

    swap = u > v
    emin = torch.where(swap, v, u)
    emax = torch.where(swap, u, v)
    stride = int(Nx * Ny * Nz)
    keys = emin.reshape(-1) * stride + emax.reshape(-1)
    uniq_keys, inv = torch.unique(keys, return_inverse=True)
    first = torch.empty(len(uniq_keys), dtype=torch.long, device=_resolve_device(device))
    first.scatter_(0, inv, torch.arange(len(inv), device=_resolve_device(device)))

    pu_f = pu.reshape(-1, 3)[first].float()
    pv_f = pv.reshape(-1, 3)[first].float()
    su_f = su.reshape(-1)[first]
    sv_f = sv.reshape(-1)[first]
    t = (su_f / (su_f - sv_f)).clamp(0.0, 1.0)
    verts = (pu_f + t[:, None] * (pv_f - pu_f)).cpu().numpy() * float(h) + np.asarray(origin, float)[None, :]
    return trimesh.Trimesh(verts, inv.view(-1, 3).cpu().numpy(), process=False)


def _taubin(
    mesh: trimesh.Trimesh,
    iters: int = 4,
    fixed: np.ndarray | None = None,
    lam: float = 0.5,
    mu: float = -0.53,
    weights: np.ndarray | None = None,
) -> None:
    """原地 Taubin 平滑（不缩体积；fixed 的顶点不动；weights 可逐顶点缩放平滑强度以保护咬合尖峰）。"""
    v = np.asarray(mesh.vertices, float).copy()
    e = mesh.edges_unique
    nv = len(v)
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1).astype(float)[:, None]
    w = (~fixed)[:, None].astype(float) if fixed is not None else np.ones((nv, 1), dtype=float)
    if weights is not None:
        w = w * np.asarray(weights, dtype=float).reshape(-1, 1)
    for _ in range(iters):
        for s in (lam, mu):
            acc = np.empty_like(v)
            for k in range(3):
                acc[:, k] = np.bincount(e[:, 0], v[e[:, 1], k], nv) + np.bincount(e[:, 1], v[e[:, 0], k], nv)
            v = v + s * (acc / deg - v) * w
    mesh.vertices = v


def _laplacian(mesh: trimesh.Trimesh, iters: int = 6, fixed: np.ndarray | None = None, lam: float = 0.35) -> None:
    """原地纯拉普拉斯松弛（凸组合，绝不会把小三角形顶翻）。"""
    v = np.asarray(mesh.vertices, float).copy()
    e = mesh.edges_unique
    nv = len(v)
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1).astype(float)[:, None]
    w = (~fixed)[:, None].astype(float) if fixed is not None else 1.0
    for _ in range(iters):
        acc = np.empty_like(v)
        for k in range(3):
            acc[:, k] = np.bincount(e[:, 0], v[e[:, 1], k], nv) + np.bincount(e[:, 1], v[e[:, 0], k], nv)
        v = v + lam * (acc / deg - v) * w
    mesh.vertices = v


def _fast_fold_edges(v: np.ndarray, f: np.ndarray, adj: np.ndarray, thr: float = 0.0) -> np.ndarray:
    """给定固定拓扑 (f, adj)，纯 NumPy 计算相邻法向点积 < thr 的边下标。"""
    t = v[f]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(ln, 1e-12)
    return np.flatnonzero((fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1) < thr)


def _flip_fold_edges(mesh: trimesh.Trimesh, movable: np.ndarray, max_passes: int = 4) -> int:
    """严格保流形的 2-to-2 局部边翻转：仅在存在翻边时运行。"""
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces, np.int64).copy()
    total_flipped = 0

    def _fn(a, b, c):
        n = np.cross(v[b] - v[a], v[c] - v[a])
        ln = np.linalg.norm(n)
        return n / ln if ln > 1e-12 else np.zeros(3)

    # 先快速检查是否有翻边，零翻边直接 0 ms 返回
    if not len(_fast_fold_edges(v, f, mesh.face_adjacency)):
        return 0

    for p_i in range(max_passes):
        m = mesh if p_i == 0 else trimesh.Trimesh(v, f, process=False)
        adj = m.face_adjacency
        ae = m.face_adjacency_edges
        fe = _fast_fold_edges(v, f, adj)
        if not len(fe):
            break
        es = m.edges_unique
        edge_set = set(zip(es[:, 0].tolist(), es[:, 1].tolist()))
        touched_faces = set()
        flipped = 0
        for idx in fe:
            f0, f1 = int(adj[idx, 0]), int(adj[idx, 1])
            if f0 in touched_faces or f1 in touched_faces:
                continue
            u, w = int(ae[idx, 0]), int(ae[idx, 1])
            if not (movable[u] or movable[w]):
                continue
            t0, t1 = f[f0].tolist(), f[f1].tolist()
            p0 = t0.index(u)
            if t0[(p0 + 1) % 3] == w:
                a, b, c0 = u, w, t0[(p0 + 2) % 3]
            else:
                a, b, c0 = w, u, t0[(p0 + 1) % 3]
            c1s = [x for x in t1 if x != a and x != b]
            if len(c1s) != 1:
                continue
            c1 = c1s[0]
            if c0 == c1:
                continue
            k_new = (c0, c1) if c0 < c1 else (c1, c0)
            if k_new in edge_set:
                continue
            n_old0, n_old1 = _fn(a, b, c0), _fn(b, a, c1)
            dot_old = float(n_old0 @ n_old1)
            n_new0, n_new1 = _fn(c0, a, c1), _fn(c1, b, c0)
            if np.linalg.norm(n_new0) < 0.5 or np.linalg.norm(n_new1) < 0.5:
                continue
            dot_new = float(n_new0 @ n_new1)
            avg_old = n_old0 + n_old1
            if np.linalg.norm(avg_old) > 0.2 and (n_new0 @ avg_old < -0.1 or n_new1 @ avg_old < -0.1):
                continue
            if dot_new > max(dot_old + 0.03, 0.03):
                k_old = (a, b) if a < b else (b, a)
                edge_set.discard(k_old)
                edge_set.add(k_new)
                f[f0] = [c0, a, c1]
                f[f1] = [c1, b, c0]
                touched_faces.add(f0)
                touched_faces.add(f1)
                flipped += 1
        total_flipped += flipped
        if flipped == 0:
            break
    if total_flipped > 0:
        mesh.faces = f
    return total_flipped


def _local_laplacian_folds(
    mesh: trimesh.Trimesh,
    movable: np.ndarray,
    rounds: int = 10,
    ring: int = 2,
    iters: int = 4,
    thr: float = 0.0,
    edge_mask: np.ndarray | None = None,
) -> None:
    """仅对残留翻边（法向点积 < thr，且满足 edge_mask）周围几圈做纯拉普拉斯松弛。"""
    v = np.asarray(mesh.vertices, float).copy()
    f = np.asarray(mesh.faces)
    e = mesh.edges_unique
    adj = mesh.face_adjacency
    nv = len(v)
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1).astype(float)[:, None]
    for _ in range(rounds):
        fe = _fast_fold_edges(v, f, adj, thr=thr)
        if edge_mask is not None and len(fe):
            fe = fe[edge_mask[fe]]
        if not len(fe):
            break
        act = np.zeros(nv, bool)
        act[f[adj[fe].ravel()].ravel()] = True
        for _ in range(ring):
            a2 = act.copy()
            a2[e[act[e[:, 0]], 1]] = True
            a2[e[act[e[:, 1]], 0]] = True
            act = a2
        act &= movable
        if not act.any():
            break
        w = act[:, None].astype(float)
        for _ in range(iters):
            acc = np.empty_like(v)
            for k in range(3):
                acc[:, k] = np.bincount(e[:, 0], v[e[:, 1], k], nv) + np.bincount(e[:, 1], v[e[:, 0], k], nv)
            v = v + 0.4 * (acc / deg - v) * w
    mesh.vertices = v


def _smooth_scalar(mesh: trimesh.Trimesh, f: np.ndarray, iters: int = 4) -> np.ndarray:
    e = mesh.edges_unique
    nv = len(mesh.vertices)
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1).astype(float)
    f = np.asarray(f, float).copy()
    for _ in range(iters):
        acc = np.bincount(e[:, 0], f[e[:, 1]], nv) + np.bincount(e[:, 1], f[e[:, 0]], nv)
        f = 0.5 * f + 0.5 * acc / deg
    return f


def _monotone_arc_loft(cut_mesh: trimesh.Trimesh, b_loop: np.ndarray, rim_pts: np.ndarray, rings: int = 3, by_theta: bool = False):
    """把切口边界环 b_loop 严格流形地连到精确颈缘环 rim_pts（中间插 rings-1 圈均匀过渡）。"""
    mv = np.asarray(cut_mesh.vertices, float).copy()
    mf = np.asarray(cut_mesh.faces, np.int64)
    B = np.asarray(b_loop, np.int64)
    R = np.asarray(rim_pts, float)

    th_b = np.arctan2(mv[B, 1], mv[B, 0])
    if np.unwrap(th_b)[-1] < np.unwrap(th_b)[0]:
        B = B[::-1]
    th_r = np.arctan2(R[:, 1], R[:, 0])
    if np.unwrap(th_r)[-1] < np.unwrap(th_r)[0]:
        R = R[::-1]

    seg = np.linalg.norm(np.roll(R, -1, axis=0) - R, axis=1)
    tot_r = float(seg.sum())
    s_r = np.concatenate([[0.0], np.cumsum(seg[:-1])]) / max(tot_r, 1e-9)
    if by_theta:
        # 前牙（12-05）：颈缘环按“水平弧长”（只算 xy）参数化。前牙邻面颈缘陡（几 mm 高差），按 3D 弧长对应时切口环和颈缘环
        # 在邻面错开一大截方位，过渡带三角形拧着走 → 翻边。按水平弧长对应 ≈ 按方位对应，两环同一方位的点连在一起。
        seg = np.linalg.norm((np.roll(R, -1, axis=0) - R)[:, :2], axis=1) + 1e-6
        s_r = np.concatenate([[0.0], np.cumsum(seg[:-1])]) / float(seg.sum())

    sub = 5
    dense_p, dense_s = [], []
    for k in range(len(R)):
        p0, p1 = R[k], R[(k + 1) % len(R)]
        s0, s1 = s_r[k], (s_r[k + 1] if k + 1 < len(R) else 1.0)
        ts = np.linspace(0.0, 1.0, sub, endpoint=False)
        dense_p.append(p0[None] + ts[:, None] * (p1 - p0)[None])
        dense_s.append(s0 + ts * (s1 - s0))
    dense_p = np.vstack(dense_p)
    dense_s = np.concatenate(dense_s)

    if by_theta:
        # 切口环点按方位找颈缘上同方位的点（水平投影最近）
        _, nn = cKDTree(dense_p[:, :2] / np.linalg.norm(dense_p[:, :2], axis=1, keepdims=True).clip(1e-6)).query(
            mv[B, :2] / np.linalg.norm(mv[B, :2], axis=1, keepdims=True).clip(1e-6))
    else:
        _, nn = cKDTree(dense_p).query(mv[B])
    s_b_raw = dense_s[nn]
    start = int(np.argmin(s_b_raw))
    B = np.roll(B, -start)
    s_b_raw = np.roll(s_b_raw, -start)
    s_b = np.unwrap(s_b_raw * 2 * np.pi) / (2 * np.pi)
    s_b = s_b - s_b[0] + s_b_raw[0]
    seg_b = np.linalg.norm(np.roll(mv[B], -1, axis=0) - mv[B], axis=1)
    du_b = seg_b / max(float(seg_b.sum()), 1e-9)

    # 沿切口环 B 做 2 次轻微曲线平滑，拉直 1 格凹口锯齿
    for _ in range(2):
        pb = mv[B]
        mv[B] = 0.5 * pb + 0.25 * (np.roll(pb, 1, axis=0) + np.roll(pb, -1, axis=0))

    min_step = 0.25 * du_b
    for _ in range(8):
        for k in range(1, len(s_b)):
            if s_b[k] < s_b[k - 1] + min_step[k - 1]:
                s_b[k] = s_b[k - 1] + min_step[k - 1]
        span = (s_b[-1] + min_step[-1]) - s_b[0]
        if span > 1.0:
            s_b = s_b[0] + (s_b - s_b[0]) / span * (1.0 - min_step[-1])
        prev_s = np.concatenate([[s_b[-1] - 1.0], s_b[:-1]])
        next_s = np.concatenate([s_b[1:], [s_b[0] + 1.0]])
        s_b = 0.5 * s_b + 0.25 * (prev_s + next_s)
    for k in range(1, len(s_b)):
        if s_b[k] <= s_b[k - 1] + 1e-5:
            s_b[k] = s_b[k - 1] + max(1e-5, 0.1 * du_b[k - 1])
    span = s_b[-1] - s_b[0]
    if span >= 1.0 - 1e-4:
        s_b = s_b[0] + (s_b - s_b[0]) / span * (1.0 - 2e-4)

    verts_list = [mv]
    faces_list = [mf]
    cur_ring = B
    n_cur = len(mv)

    a0, b0 = int(B[0]), int(B[1])
    mesh_fwd = ((mf == a0) & (np.roll(mf, -1, axis=1) == b0)).any()

    s_r_ext = np.concatenate([s_r, [1.0]])
    R_ext = np.vstack([R, R[:1]])
    q_s = np.mod(s_b, 1.0)
    target_on_rim = np.stack([np.interp(q_s, s_r_ext, R_ext[:, k]) for k in range(3)], axis=1)

    for r_i in range(1, rings):
        alpha = r_i / rings
        mid_pts = (1.0 - alpha) * mv[B] + alpha * target_on_rim
        nxt_ring = np.arange(n_cur, n_cur + len(B), dtype=np.int64)
        verts_list.append(mid_pts)
        n_cur += len(B)
        i_idx = np.arange(len(B))
        j_idx = (i_idx + 1) % len(B)
        if mesh_fwd:
            f1 = np.stack([cur_ring[j_idx], cur_ring[i_idx], nxt_ring[i_idx]], axis=1)
            f2 = np.stack([cur_ring[j_idx], nxt_ring[i_idx], nxt_ring[j_idx]], axis=1)
        else:
            f1 = np.stack([cur_ring[i_idx], cur_ring[j_idx], nxt_ring[j_idx]], axis=1)
            f2 = np.stack([cur_ring[i_idx], nxt_ring[j_idx], nxt_ring[i_idx]], axis=1)
        faces_list.append(f1)
        faces_list.append(f2)
        cur_ring = nxt_ring

    rim_ring = np.arange(n_cur, n_cur + len(R), dtype=np.int64)
    verts_list.append(R)

    na, nb = len(cur_ring), len(rim_ring)
    sa = np.concatenate([s_b, [s_b[0] + 1.0]])
    shift = int(np.argmin(np.abs(np.mod(s_r - s_b[0] + 0.5, 1.0) - 0.5)))
    rim_rot = np.roll(rim_ring, -shift)
    s_r_rot = np.roll(s_r, -shift)
    s_r_rot = np.mod(s_r_rot - s_b[0], 1.0) + s_b[0]
    if s_r_rot[0] > s_b[0] + 0.5:
        s_r_rot[0] -= 1.0
    s_r_rot = np.unwrap(s_r_rot * 2 * np.pi) / (2 * np.pi)
    sb = np.concatenate([s_r_rot, [s_r_rot[0] + 1.0]])

    i = j = 0
    strip = []
    while i < na or j < nb:
        a0i, a1i = cur_ring[i % na], cur_ring[(i + 1) % na]
        b0i, b1i = rim_rot[j % nb], rim_rot[(j + 1) % nb]
        if i < na and (j == nb or sa[i + 1] <= sb[j + 1]):
            strip.append([a1i, a0i, b0i] if mesh_fwd else [a0i, a1i, b0i])
            i += 1
        else:
            strip.append([a0i, b0i, b1i] if mesh_fwd else [a0i, b1i, b0i])
            j += 1
    faces_list.append(np.asarray(strip, dtype=np.int64))
    out = trimesh.Trimesh(np.vstack(verts_list), np.vstack(faces_list), process=False)
    return out, rim_ring


def _manifold_cut_above(vol_mesh: trimesh.Trimesh, g: np.ndarray) -> trimesh.Trimesh | None:
    """在封闭流形上按 g >= 0 做整三角形切割，并剥离捏点（边界度 > 2）与锯齿耳三角（含 >=2 条边界边）。"""
    v = np.asarray(vol_mesh.vertices, float)
    f_all = np.asarray(vol_mesh.faces, np.int64)
    keep = (g >= 0.0)[f_all].all(axis=1)
    if not keep.any():
        return None
    f = f_all[keep]

    for _ in range(25):
        if len(f) < 20:
            return None
        e01 = np.sort(f[:, [0, 1]], axis=1)
        e12 = np.sort(f[:, [1, 2]], axis=1)
        e20 = np.sort(f[:, [2, 0]], axis=1)
        edges = np.vstack([e01, e12, e20])
        nv = len(v)
        keys = edges[:, 0] * nv + edges[:, 1]
        order = np.argsort(keys)
        ks = keys[order]
        diff = np.empty(len(ks), dtype=bool)
        diff[0] = True
        diff[1:] = ks[1:] != ks[:-1]
        starts = np.flatnonzero(diff)
        counts = np.diff(np.append(starts, len(ks)))
        bnd_pos = order[starts[counts == 1]]
        if not len(bnd_pos):
            break
        bnd_edges = edges[bnd_pos]
        bdeg = np.bincount(bnd_edges.ravel(), minlength=nv)
        bnd_face_idx = bnd_pos % len(f)
        fbnd = np.bincount(bnd_face_idx, minlength=len(f))

        pinch_v = bdeg > 2
        bad_f = (fbnd >= 2) | pinch_v[f].any(axis=1)
        if not bad_f.any():
            break
        f = f[~bad_f]

    if len(f) < 20:
        return None
    m = trimesh.Trimesh(v, f, process=False)
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if not parts:
        return None
    return max(parts, key=lambda p: len(p.faces))


def _is_strict_manifold_closed(m: trimesh.Trimesh) -> bool:
    from trimesh.grouping import group_rows

    if len(m.faces) < 20 or not m.is_watertight or not m.is_winding_consistent:
        return False
    return not any(len(g) != 2 for g in group_rows(m.edges_sorted, require_count=None))


class _ContactField:
    """体积法里的邻接：沿“牙冠 → 邻牙”的水平方向逐条线（垂直平面上 cell mm 一格）比较——牙冠占据在这条线上最靠邻牙的位置 far(格)
    和邻牙朝牙冠一侧表面的位置 near(格)，缝 = near − far（和评分卡 crown_quality.proximal 同一口径）。
    grow：在缝最小的那条线附近把距离场整侧往邻牙拉（权重沿接触方向单调、横向高斯衰减，和 contacts.py 的“整侧拉长”一样）；
    clip：越过邻牙表面 pen mm 以上的体素一律判为外面。都在提取表面之前做，提出来的仍是流形、没有翻边。"""

    def __init__(self, nb_loc_pts: np.ndarray, crown_loc_pts: np.ndarray, origin, h, shape, gate, cell: float = 0.25, device: str = "cuda", gate_w=None):
        import torch

        dev = _resolve_device(device)
        self.dev = dev
        self.h = float(h)
        self.origin = np.asarray(origin, float)
        self.true_idx = None
        # 方向和评分卡 crown_quality.proximal 完全一致：牙冠上部（最高处往下 4.5 mm）的中心 → 邻牙中心，水平投影。
        # 用整个牙冠中心时方向偏几度，斜着贴的接触面按评分卡量会差几百微米（45 号示例对 44：场里 0.03、评分卡 −0.44）
        zc = crown_loc_pts[:, 2]
        # 评分卡只看牙冠最高处往下 4.5 mm：接触做在这段以下，评分卡看不到，照样报缝（10534 对 17 0.43 mm、10539 0.15 mm）
        self.z_band = float(np.percentile(zc, 98) - float(os.environ.get("REBUILD_CONTACT_BAND", "4.3")))
        crown_loc_pts = crown_loc_pts[zc >= np.percentile(zc, 98) - 4.5]
        ax = nb_loc_pts.mean(0) - crown_loc_pts.mean(0)
        ax[2] = 0.0
        ax /= max(np.linalg.norm(ax), 1e-9)
        self.ax = ax
        self.bx = np.array([-ax[1], ax[0], 0.0])
        self.cell = cell
        s_c = crown_loc_pts @ ax
        self.med = float(np.median(s_c))
        s_n = nb_loc_pts @ ax
        keep = s_n > self.med
        b_n, z_n = nb_loc_pts[keep] @ self.bx, nb_loc_pts[keep, 2]
        self.b0 = float(min(b_n.min(), (crown_loc_pts @ self.bx).min())) - 1.0
        self.z0 = float(min(z_n.min(), crown_loc_pts[:, 2].min())) - 1.0
        nb_b = int((max(b_n.max(), (crown_loc_pts @ self.bx).max()) - self.b0) / cell) + 3
        nb_z = int((max(z_n.max(), crown_loc_pts[:, 2].max()) - self.z0) / cell) + 3
        self.nb_shape = (nb_b, nb_z)
        near = np.full(nb_b * nb_z, np.inf, np.float32)
        ib = ((b_n - self.b0) / cell).astype(int)
        iz = ((z_n - self.z0) / cell).astype(int)
        np.minimum.at(near, ib * nb_z + iz, s_n[keep].astype(np.float32))
        self.near = torch.as_tensor(near, device=dev)
        xs = torch.arange(shape[0], device=dev, dtype=torch.float32) * h + float(origin[0])
        ys = torch.arange(shape[1], device=dev, dtype=torch.float32) * h + float(origin[1])
        zs = torch.arange(shape[2], device=dev, dtype=torch.float32) * h + float(origin[2])
        X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
        self.s = X * float(ax[0]) + Y * float(ax[1])
        self.b = X * float(self.bx[0]) + Y * float(self.bx[1])
        self.z = Z
        del X, Y
        ibv = ((self.b - self.b0) / cell).floor().long().clamp(0, nb_b - 1)
        izv = ((self.z - self.z0) / cell).floor().long().clamp(0, nb_z - 1)
        self.idx = ibv * nb_z + izv
        # 限制越过时用周围 3×3 格里最近的邻牙位置（保守）：邻牙面和比较方向接近平行时，换一种格子切法（评分卡）量到的 near 能差零点几毫米
        near_dil = ndimage.minimum_filter(near.reshape(nb_b, nb_z), size=3, mode="nearest").ravel()
        bilinear = os.environ.get("REBUILD_CONTACT_BILINEAR", "1") == "1"
        if bilinear:
            fb = ((self.b - self.b0) / cell - 0.5).clamp(0, nb_b - 1.001)
            fz = ((self.z - self.z0) / cell - 0.5).clamp(0, nb_z - 1.001)
            b0i, z0i = fb.floor().long(), fz.floor().long()
            tb, tz = fb - b0i, fz - z0i

        def _field(arr):
            """按格取值；四角都有值的地方双线性插值（按格取值是 0.25 mm 一级的台阶，切出来的接触面上一道道横纹）。"""
            nd = torch.as_tensor(arr, device=dev)
            v = nd[self.idx]
            if bilinear:
                c00, c10 = nd[b0i * nb_z + z0i], nd[(b0i + 1) * nb_z + z0i]
                c01, c11 = nd[b0i * nb_z + z0i + 1], nd[(b0i + 1) * nb_z + z0i + 1]
                fin = torch.isfinite(c00) & torch.isfinite(c10) & torch.isfinite(c01) & torch.isfinite(c11)
                bil = (c00 * (1 - tb) + c10 * tb) * (1 - tz) + (c01 * (1 - tb) + c11 * tb) * tz
                v = torch.where(fin, bil, v)
            return v

        self.near_v = _field(near_dil)
        # 宽松的限制（clip_loose 用）：接触区（门控以上）不取 3×3 最小、用各格自己的值。邻牙面和接触方向斜时 3×3 最小比实际
        # 靠前零点一几毫米，牙冠被挡在邻牙外（16 号示例对 17 缝 0.21 mm，量的是真实三维最小距离）；颈部仍用保守的 3×3 最小
        self.near_loose = None
        if os.environ.get("REBUILD_CONTACT_LOOSE", "1") == "1":
            w = gate_w if gate_w is not None else gate.float()
            raw_v = _field(near)
            both = torch.isfinite(raw_v) & torch.isfinite(self.near_v)
            self.near_loose = torch.where(both, self.near_v + (raw_v - self.near_v) * w, self.near_v)
            del raw_v, both
        if bilinear:
            del fb, fz, b0i, z0i, tb, tz
        if os.environ.get("REBUILD_CONTACT_BAND", "4.3") != "0":
            gate = gate & (self.z >= self.z_band)
        self.gate = gate  # 颈缘线以上一定高度、且在评分卡量的那一段里才算邻接区（不在牙龈高度上拉）
        self.gate_w = gate_w  # 拉的时候用的软门控（硬门控在门槛高度上拉出一道台阶）
        self.beyond = self.s > self.med

    def setup_true(self, nb_dense_loc: np.ndarray):
        """真实三维距离（评分卡没穿入时报的就是这个）：逐线比较在斜着贴的接触面上会把“同一格里错开零点几毫米”的两点
        当成贴上（16 号示例对 17：格子里 −0.01，实际最近 0.07 mm）。在接触区附近一层薄板体素上预先量好到邻牙的距离。"""
        import torch

        sel = self.gate & self.beyond & torch.isfinite(self.near_v) & (self.s > self.near_v - 0.8) & (self.s < self.near_v + 0.3)
        idx = sel.nonzero(as_tuple=True)
        if not len(idx[0]):
            return
        q = torch.stack(idx, 1).double().cpu().numpy() * self.h + self.origin[None]
        keep = nb_dense_loc @ self.ax > self.med - 1.0
        if not keep.any():
            return
        d = cKDTree(nb_dense_loc[keep]).query(q, workers=-1, distance_upper_bound=1.5)[0]
        self.true_idx = idx
        self.true_d = torch.as_tensor(np.minimum(d, 9.0), dtype=torch.float32, device=self.dev)

    def true_gap(self, phi, norm: bool | None = None):
        """牙冠表面到邻牙的最小三维距离（近似）：表面内侧 0.3 mm 内的体素 x 上 d_邻牙(x) + phi(x)/|∇phi(x)|。
        除以梯度长度：clip 出来的场 phi = s − near(b,z) 在斜着贴的面上 |∇phi| > 1，直接加会把表面到体素的距离量大、缝估小
        （10534 对 17：估 0.014，实际 0.055）。REBUILD_CONTACT_TRUE_NORM=0 回到不除。"""
        import torch

        if self.true_idx is None:
            return float("inf")
        if norm is None:
            norm = os.environ.get("REBUILD_CONTACT_TRUE_NORM", "1") == "1"
        v = phi[self.true_idx]
        m = (v < 0) & (v > -0.3)
        if not bool(m.any()):
            return float("inf")
        vm = v[m]
        if norm:
            ii = [t[m] for t in self.true_idx]
            g2 = torch.zeros_like(vm)
            for a in range(3):
                n = phi.shape[a]
                lo = list(ii)
                hi = list(ii)
                lo[a] = (ii[a] - 1).clamp(0, n - 1)
                hi[a] = (ii[a] + 1).clamp(0, n - 1)
                g2 = g2 + ((phi[tuple(hi)] - phi[tuple(lo)]) / (2.0 * self.h)) ** 2
            vm = vm / g2.sqrt().clamp(min=1.0)
        vals = self.true_d[m] + vm
        j = int(torch.argmin(vals))
        self.true_at = tuple(t[m][j] for t in self.true_idx)  # 真实最近点所在体素（grow_true 用）
        return float(vals[j])

    def grow_true(self, phi, amount: float):
        """在上一次 true_gap 找到的真实最近点那条线上往邻牙拉 amount：格子比较说已经越过（斜面上的假越过）时
        前面按格子缝拉的那步不拉，牙冠在真实最近点那里根本没长到（46 号示例对 47：放宽到头还隔 0.034）。"""
        at = getattr(self, "true_at", None)
        if at is None:
            return phi
        return self.grow(phi, int(self.idx[at]), float(self.s[at]), amount)

    def gap(self, phi):
        """返回 (最小缝, 那条线的格号, 那条线上牙冠的 far)。"""
        import torch

        inside = (phi < 0) & self.gate & self.beyond
        far = torch.full((self.near.numel(),), -float("inf"), device=self.dev)
        far.scatter_reduce_(0, self.idx[inside], self.s[inside], reduce="amax")
        g = self.near - far
        g = torch.where(torch.isfinite(g), g, torch.full_like(g, float("inf")))
        k = int(torch.argmin(g))
        return float(g[k]), k, float(far[k])

    def grow(self, phi, k: int, far_k: float, amount: float, lateral: float | None = None):
        if lateral is None:
            lateral = float(os.environ.get("REBUILD_CONTACT_LATERAL", "2.0"))
        nb_z = self.nb_shape[1]
        bk = self.b0 + (k // nb_z + 0.5) * self.cell
        zk = self.z0 + (k % nb_z + 0.5) * self.cell
        L = max(2.0, 2.0 * abs(amount))
        a = ((self.s - far_k) / L + 1.0).clamp(0.0, 1.0)
        a = a * a * (3.0 - 2.0 * a)
        q2 = (self.b - bk) ** 2 + (self.z - zk) ** 2
        gw = self.gate_w if self.gate_w is not None else self.gate.float()
        w = a * (-q2 / (2.0 * lateral * lateral)).exp() * gw
        return phi - w * amount

    def clip(self, phi, pen: float, loose: float = 0.0):
        """loose：0 = 保守限制，1 = 宽松限制，中间按比例插。
        REBUILD_CONTACT_CLIP_K > 0 时用多项式 smooth-max 替代硬 max，消除邻接面一刀切的折棱。"""
        import torch

        nv = self.near_v
        if loose > 0 and self.near_loose is not None:
            nv = torch.where(torch.isfinite(self.near_loose), self.near_v + (self.near_loose - self.near_v) * float(loose), self.near_v)
        lim = self.s - (nv + pen)
        ok = torch.isfinite(nv) & self.beyond
        clip_k = float(os.environ.get("REBUILD_CONTACT_CLIP_K", "0.0"))
        if clip_k > 1e-4:
            # 多项式 smooth-max：在 |phi - lim| < clip_k 的过渡带平滑倒角，消除硬截断折棱
            hk = (0.5 + 0.5 * (phi - lim) / clip_k).clamp(0.0, 1.0)
            clipped = lim * (1.0 - hk) + phi * hk + clip_k * hk * (1.0 - hk)
            return torch.where(ok, clipped, phi)
        return torch.where(ok, torch.maximum(phi, lim), phi)


def _antagonist_cap(antagonist, to_loc, origin, h, shape, clearance: float, z_floor: float, r_ball: float | None = None):
    """对颌在牙冠局部坐标（z = 咬合方向）里每一列 (x, y) 允许的最高 z：对颌下表面高度往下让出 clearance 的球形偏移
    （min over |d| ≤ r of bottom(x + d) − sqrt(r² − |d|²)，r = clearance），斜面上也保证真实距离约 ≥ clearance。
    返回 (X, Y, 1) 的 torch 张量（没有对颌的列为 +inf），没有对颌点落在格子上时返回 None。"""
    import torch

    dev = _resolve_device("cuda")
    lo = np.asarray(origin, float)
    hi = lo + (np.asarray(shape) - 1) * h
    keep = np.flatnonzero(((antagonist.triangles_center[:, :2] > -1e9).all(1)))
    pts_w = np.asarray(trimesh.sample.sample_surface(antagonist.submesh([keep], append=True),
                                                     int(np.clip(antagonist.area / (h * h) * 3, 200_000, 3_000_000)), seed=3)[0])
    p = to_loc(pts_w)
    m = ((p[:, 0] >= lo[0] - 1) & (p[:, 0] <= hi[0] + 1) & (p[:, 1] >= lo[1] - 1) & (p[:, 1] <= hi[1] + 1) & (p[:, 2] > z_floor))
    p = p[m]
    if len(p) < 100:
        return None
    ix = np.round((p[:, 0] - lo[0]) / h).astype(int)
    iy = np.round((p[:, 1] - lo[1]) / h).astype(int)
    ok = (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
    bottom = np.full(shape[0] * shape[1], np.inf, np.float32)
    np.minimum.at(bottom, ix[ok] * shape[1] + iy[ok], p[ok, 2].astype(np.float32))
    bottom = ndimage.minimum_filter(bottom.reshape(shape[0], shape[1]), size=3, mode="nearest")  # 采样空格
    b = torch.as_tensor(bottom, device=dev)
    # 滚一个半径 R ≥ clearance 的球再整体上移 R − clearance：曲率半径 ≥ R（不出尖褶），真实距离仍 ≥ clearance
    r = max(clearance, float(os.environ.get("REBUILD_ANT_CAP_R", "0.8")) if r_ball is None else r_ball)
    k = int(np.ceil(r / h))
    lim = b - r
    if k > 0:
        pad = torch.nn.functional.pad(b[None, None], (k, k, k, k), value=float("inf"))[0, 0]
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                d2 = (dx * h) ** 2 + (dy * h) ** 2
                if d2 > r * r:
                    continue
                sh = pad[k + dx:k + dx + shape[0], k + dy:k + dy + shape[1]]
                lim = torch.minimum(lim, sh - float(np.sqrt(r * r - d2)))
    return (lim + (r - max(clearance, 0.0)))[:, :, None]


def rebuild_volume(
    outer: trimesh.Trimesh,
    outer_loop: np.ndarray,
    inner: trimesh.Trimesh,
    inner_loop: np.ndarray,
    frame,
    crown_thickness: float,
    margin: np.ndarray,
    movable_from: float,
    margin_thickness: float = 0.05,
    vox: float | None = None,
    log=None,
    neighbors: dict | None = None,
    contact_target: float = -0.03,
    anterior: bool = False,
    antagonist: trimesh.Trimesh | None = None,
    occl_clearance: float | None = None,
):
    """体积法重建外表面：低显存 GPU 体素化 + 按构造保厚度 + 严格亏格 0 Surface Nets + 精确颈缘切割连接。
    antagonist + occl_clearance：距离场里给牙冠加对颌上限（见 _antagonist_cap），邻接往外拉时不把咬合面顶进对颌。"""
    import torch
    from trimesh.grouping import group_rows

    from .rebuild import fold_edges

    t_start = time.time()
    info: dict = {"mode": "vol"}
    h = float(os.environ.get("REBUILD_VOX", "0.06")) if vox is None else float(vox)
    safety = float(os.environ.get("REBUILD_THICK_SAFETY", "0.05"))
    smooth_k = float(os.environ.get("REBUILD_SMIN_K", "0.14"))
    cut_gap = float(os.environ.get("REBUILD_CUT_GAP", "0.12"))
    # 前牙（切牙 / 尖牙）颈缘：邻面陡升 3–5 mm，按方位角对高度的几步在那里扯出细尖刺 / 楔形，切开后颈缘带翻边
    ant_open = int(os.environ.get("REBUILD_ANT_OPEN", "0")) if anterior else 0  # A：颈缘 ant_band 内外表面实体开运算（体素半径）
    ant_blend = float(os.environ.get("REBUILD_ANT_BLEND", "0")) if anterior else 0.0  # B：颈缘 ant_blend mm 内外表面内收
    ant_depth = float(os.environ.get("REBUILD_ANT_DEPTH", "1.5"))
    ant_band = float(os.environ.get("REBUILD_ANT_BAND", "1.5"))
    ant_cut = anterior and os.environ.get("REBUILD_ANT_CUT", "0") == "1"  # C：切口按垂直于颈缘线的局部高度
    sigma_outer = float(os.environ.get("REBUILD_SIGMA_OUTER", "0.8"))
    sigma_prep = float(os.environ.get("REBUILD_SIGMA_PREP", "0.7"))
    sigma_final = float(os.environ.get("REBUILD_SIGMA_FINAL", "0.65"))
    iso_bias = float(os.environ.get("REBUILD_ISO_BIAS", "0.01"))
    taubin_iters = int(os.environ.get("REBUILD_TAUBIN", "6"))
    # 零面附近换成精确距离（去等高线纹 / 网格纹，见 _refine_sdf_exact）；REBUILD_EXACT=0 回到纯 EDT
    exact = os.environ.get("REBUILD_EXACT", "1") == "1"
    sigma_exact = float(os.environ.get("REBUILD_SIGMA_EXACT", "0.0"))

    R = np.stack([frame.u, frame.v, frame.up], axis=1).astype(float)
    C = np.asarray(frame.center, float)

    def to_loc(p):
        return (np.asarray(p, float) - C) @ R

    def to_world(p):
        return np.asarray(p, float) @ R.T + C

    outer_loc = trimesh.Trimesh(to_loc(outer.vertices), np.asarray(outer.faces), process=False)
    inner_loc = trimesh.Trimesh(to_loc(inner.vertices), np.asarray(inner.faces), process=False)
    crown_margin_w = np.asarray(inner.vertices[inner_loop], float)
    rim_w = crown_margin_w + frame.radial(crown_margin_w) * margin_thickness
    crown_margin_loc = to_loc(crown_margin_w)
    margin_loc = to_loc(margin)
    rim_loc = to_loc(rim_w)
    ant_emerge = float(os.environ.get("REBUILD_ANT_EMERGE", "0")) if anterior else 0.0
    if ant_emerge > 0:
        _v, _ei = _emergence_converge(np.asarray(outer_loc.vertices, float), outer_loop, rim_loc, band=ant_emerge)
        outer_loc = trimesh.Trimesh(_v, np.asarray(outer_loc.faces), process=False)
        info.update(_ei)

    all_v = np.vstack([outer_loc.vertices, inner_loc.vertices, rim_loc])
    lo = all_v.min(axis=0)
    hi = all_v.max(axis=0)
    pad = max(crown_thickness + 0.7, 1.2)
    z_min_m = float(min(crown_margin_loc[:, 2].min(), rim_loc[:, 2].min()))
    origin = np.array([lo[0] - pad, lo[1] - pad, min(lo[2] - 0.6, z_min_m - 1.0)], dtype=float)
    top_corner = np.array([hi[0] + pad, hi[1] + pad, hi[2] + pad], dtype=float)
    ext = top_corner - origin
    max_dim = int(os.environ.get("REBUILD_MAX_DIM", "260"))
    if ext.max() / h > max_dim - 2:
        h = float(ext.max() / (max_dim - 2))
    shape = tuple(int(np.ceil(ext[k] / h)) + 1 for k in range(3))
    info["vox_mm"] = round(h, 4)
    info["grid"] = list(shape)

    z_skirt = float(origin[2] - 2.0)
    outer_tris = _ext_skirt(outer_loc, outer_loop, z_skirt)
    prep_tris = _ext_skirt(inner_loc, inner_loop, z_skirt)
    ant_cap = float(os.environ.get("REBUILD_ANT_PREPCAP", "-1")) if anterior else -1.0
    if ant_cap >= 0:
        prep_tris = _cap_closed(inner_loc, inner_loop, drop=ant_cap)
        info["ant_prepcap"] = ant_cap

    try:
        with torch.no_grad():
            # 3. GPU 三轴射线奇偶求占据场 + 组织面表面体素保底
            t0 = time.time()
            occ_outer_raw = voxelize_solid_gpu(outer_tris, origin, h, shape)
            occ_prep = voxelize_solid_gpu(prep_tris, origin, h, shape)
            occ_outer_raw = ndimage.binary_fill_holes(occ_outer_raw)
            if anterior and os.environ.get("REBUILD_ANT_FLOODOCC", "0") == "1":
                # 前牙（12-05）：前牙外表面牙冠中段常有褶 / 自交（壁厚 < 0.12 mm 的点占 1–7%，射线法几十处自交），射线奇偶体素化在那里
                # 打出隧道（close_r=0 的等值面亏格 10–120），只好一路加闭运算到半径 7，闭运算顺带把牙颈内凹填平 → 颈缘套子 → 颈缘带翻边。
                # 改成“从格子外面不穿过表面走不到的地方都算实体”：褶和自交包在里面的都算实体，开口朝外的凹槽仍保留。
                _skm = trimesh.Trimesh(outer_tris.reshape(-1, 3), np.arange(len(outer_tris) * 3).reshape(-1, 3), process=False)
                _surf = _rasterize_surface(_skm, origin, h, shape, n_samples=int(np.clip(_skm.area / (h * h) * 40, 500_000, 16_000_000)))
                _seed = np.zeros(shape, bool)
                for _ax in range(3):
                    for _end in (0, -1):
                        _sl = [slice(None)] * 3
                        _sl[_ax] = _end
                        _seed[tuple(_sl)] = True
                _seed &= ~_surf & ~occ_outer_raw
                _outside = ndimage.binary_propagation(_seed, mask=~_surf)
                _occ_f = ~_outside
                _ratio = float(_occ_f.sum()) / max(float(occ_outer_raw.sum()), 1.0)
                info["ant_floodocc_ratio"] = round(_ratio, 3)
                if 0.95 < _ratio < 1.25:
                    occ_outer_raw = _occ_f
                del _skm, _surf, _seed, _outside, _occ_f
            occ_prep = ndimage.binary_fill_holes(occ_prep)
            occ_prep_surf = occ_prep | _rasterize_surface(inner_loc, origin, h, shape)
            info["t_vox"] = round(time.time() - t0, 2)
            if not occ_outer_raw.any() or not occ_prep_surf.any():
                info["fail"] = "empty_vox"
                return None, info

            # 4. GPU 精确 3D EDT + 厚度按构造保证（方位角底线 z_floor 免疫深扇贝颈缘）
            t0 = time.time()
            phi_prep_raw = _sdf_from_occ_gpu(occ_prep_surf, h, sigma=0.0)
            if exact:
                phi_prep_raw, info["exact_prep"] = _refine_sdf_exact(phi_prep_raw, prep_tris, origin, h)
            sigma_env = float(os.environ.get("REBUILD_SIGMA_PREP_ENV", "2.5"))
            if sigma_env > 0:
                # 保厚度的那层壳（预备体外扩）在颈部常常比外表面靠外，预备体扫描上的小坑小包会原样印到牙冠颈部（一圈疙瘩）。
                # 先大半径平滑，再在平滑后比原场“变薄”的地方局部压回：max-pool 覆盖高斯支撑，所以压回量 ≥ 变薄量，厚度不减
                import torch.nn.functional as _F

                big = _gaussian3d_gpu(phi_prep_raw, sigma_env)
                ex = (big - phi_prep_raw).clamp(min=0.0)
                rr = max(1, int(round(3.0 * sigma_env)))
                ex = _F.max_pool3d(ex[None, None], kernel_size=2 * rr + 1, stride=1, padding=rr)[0, 0]
                phi_prep_sm = big - 1.02 * _gaussian3d_gpu(ex, sigma_env)
                del big, ex
            else:
                phi_prep_sm = _gaussian3d_gpu(phi_prep_raw, sigma_prep)
            phi_prep = torch.minimum(phi_prep_raw, phi_prep_sm)
            del phi_prep_raw, phi_prep_sm

            sub = 4
            dense_cm = np.vstack([
                crown_margin_loc + (t / sub) * (np.roll(crown_margin_loc, -1, axis=0) - crown_margin_loc)
                for t in range(sub)
            ])
            if len(dense_cm) > 512:
                dense_cm = dense_cm[np.linspace(0, len(dense_cm) - 1, 512, dtype=int)]
            dense_m = np.vstack([
                margin_loc + (t / sub) * (np.roll(margin_loc, -1, axis=0) - margin_loc)
                for t in range(sub)
            ])
            if len(dense_m) > 512:
                dense_m = dense_m[np.linspace(0, len(dense_m) - 1, 512, dtype=int)]

            dm_cm = _margin_dist_gpu(origin, h, shape, dense_cm)
            dm_m = _margin_dist_gpu(origin, h, shape, dense_m)
            if anterior and os.environ.get("REBUILD_ANT_DM", "0") == "1":
                # 前牙（12-05）：保厚只按“离冠颈缘多远”放开。前牙检测出的预备体颈缘有几段离冠颈缘 2 mm 以上，取两者较大值时
                # 冠颈缘处已按满厚 0.55 mm 外扩，体积面在颈缘高度多一圈套子 → 切口落在套子上、颈缘带翻边。后牙不变。
                dm_g = dm_cm
            else:
                dm_g = torch.maximum(dm_cm, dm_m)
            del dm_cm, dm_m

            _zf = _margin_floor_grid(origin, h, shape, crown_margin_loc)
            if anterior and os.environ.get("REBUILD_ANT_FLOOR", "0") == "1":
                _zf = _margin_floor_local(origin, h, shape, crown_margin_loc, _zf)
            z_floor_xy = torch.as_tensor(_zf, device=_resolve_device("cuda"))[:, :, None]
            zs_g = (torch.arange(shape[2], dtype=torch.float32, device=_resolve_device("cuda")) * h + float(origin[2]))[None, None, :]
            w_up = ((zs_g - z_floor_xy) / 0.20).clamp(0.0, 1.0)
            w_up = w_up * w_up * (3.0 - 2.0 * w_up)
            # 邻接只在颈缘线以上 contact_floor mm 起作用（牙龈高度上不拉）
            c_floor = float(os.environ.get("REBUILD_CONTACT_FLOOR", "0.8"))
            z_c_xy = z_floor_xy
            ant_cg = float(os.environ.get("REBUILD_ANT_CGATE", "0")) if anterior else 0.0
            if ant_cg > 0:
                # 前牙（12-05）：邻接只在“本方位”颈缘以上 ant_cg mm 起作用。原来按 ±15° 窗口里的最低颈缘高度算，前牙邻面颈缘比最低处
                # 高 3–5 mm，邻接一路长到颈缘，在邻面颈缘外立起一堵 1–1.7 mm 的墙（剖面上体积面在保厚壳和外表面外面），
                # 切口落在墙上，离颈缘 1 mm 以上 → 过渡带翻边。
                z_c_xy = torch.as_tensor(_margin_z_by_theta(origin, h, shape, crown_margin_loc), device=_resolve_device("cuda"))[:, :, None]
                c_floor = ant_cg
            contact_gate = (zs_g - z_c_xy) > c_floor
            contact_w = None
            if os.environ.get("REBUILD_CONTACT_SOFT", "1") == "1":
                contact_w = ((zs_g - z_c_xy - c_floor + 0.3) / 0.6).clamp(0.0, 1.0)
                contact_w = contact_w * contact_w * (3.0 - 2.0 * contact_w)
            del z_c_xy
            del z_floor_xy

            ramp_lo = 0.20
            ramp_hi = max(movable_from - 0.25, ramp_lo + 0.5)
            u = ((dm_g - ramp_lo) / (ramp_hi - ramp_lo)).clamp(0.0, 1.0)
            s = u * u * (3.0 - 2.0 * u)
            t_hi = float(crown_thickness + safety)
            t_lo = float(margin_thickness)
            ant_tlo = float(os.environ.get("REBUILD_ANT_TLO", "0")) if anterior else 0.0
            if ant_tlo > 0:
                # 前牙（12-05）：最小边缘厚度 t_lo 在本方位颈缘高度处收到 0、往上 ant_tlo mm 内恢复。否则保厚壳在颈缘高度（及以下裙边）
                # 比颈缘点靠外 ~t_lo，体积面在颈缘处多一圈套子，切口落在套子上，放样只能往里折 → 颈缘带翻边。后牙不变。
                _zm = torch.as_tensor(_margin_z_by_theta(origin, h, shape, crown_margin_loc), device=_resolve_device("cuda"))[:, :, None]
                wl = ((zs_g - _zm) / ant_tlo).clamp(0.0, 1.0)
                wl = wl * wl * (3.0 - 2.0 * wl)
                del _zm
                t_base = t_lo * wl
                target_t = t_base + (t_hi - t_base) * s * w_up
                del wl, t_base
            else:
                target_t = t_lo + (t_hi - t_lo) * s * w_up
            phi_shell = phi_prep - target_t
            if os.environ.get("REBUILD_DBG_RIM") == "1":
                _ij = np.clip(np.round((crown_margin_loc - np.asarray(origin)) / h).astype(int), 0, np.asarray(shape) - 1)
                _ix = tuple(torch.as_tensor(_ij[:, k], device=phi_prep.device) for k in range(3))
                _tt = target_t[_ix].float().cpu().numpy() if target_t.dim() == 3 else np.full(len(_ij), float(target_t))
                print("[dbg_rim] h", h, "origin", np.round(origin, 2), "margin center", np.round(crown_margin_loc.mean(0), 2),
                      "t_lo", t_lo, "t_hi", t_hi, flush=True)
                for _nm, _a in (("phi_prep", phi_prep[_ix].float().cpu().numpy()), ("target_t", _tt),
                                ("phi_shell", phi_shell[_ix].float().cpu().numpy()), ("dm_g", dm_g[_ix].float().cpu().numpy())):
                    print(f"[dbg_rim] {_nm:9s} p10 {np.percentile(_a, 10):+.3f} med {np.median(_a):+.3f} p90 {np.percentile(_a, 90):+.3f}", flush=True)
            ant_sup = None
            if ant_open > 0:
                import torch.nn.functional as _F

                _dev = _resolve_device("cuda")
                _o = torch.as_tensor(occ_outer_raw, dtype=torch.float32, device=_dev)[None, None]
                _k = 2 * ant_open + 1
                _er = 1.0 - _F.max_pool3d(1.0 - _o, _k, 1, ant_open)
                _op = _F.max_pool3d(_er, _k, 1, ant_open)[0, 0] > 0.5
                _near = dm_g < ant_band
                _new = torch.where(_near, _op, _o[0, 0] > 0.5)
                info["ant_open_removed"] = int(((_o[0, 0] > 0.5) & ~_new).sum())
                occ_outer_raw = _new.cpu().numpy()
                del _o, _er, _op, _near, _new
            if ant_blend > 0:
                _xb = (1.0 - dm_g / ant_blend).clamp(0.0, 1.0)
                ant_sup = ant_depth * _xb * _xb * (3.0 - 2.0 * _xb)
                del _xb
            # 邻接（体积法里做）：每颗邻牙一个逐线比较的场；REBUILD_CONTACT=0 关
            cfields = {}
            if neighbors and os.environ.get("REBUILD_CONTACT", "1") == "1":
                crown_pts = np.asarray(outer_loc.vertices, float)
                for nfdi, nb in neighbors.items():
                    if nb is None or not len(nb.faces):
                        continue
                    nb_pts = to_loc(np.asarray(trimesh.sample.sample_surface(nb, 20000, seed=0)[0]))
                    cfields[nfdi] = _ContactField(nb_pts, crown_pts, origin, h, shape, contact_gate.expand(shape),
                                                  gate_w=None if contact_w is None else contact_w.expand(shape))
                    if os.environ.get("REBUILD_CONTACT_TRUE", "1") == "1":
                        dense = to_loc(np.asarray(trimesh.sample.sample_surface(nb, int(np.clip(nb.area / 0.0009, 100_000, 400_000)), seed=1)[0]))
                        cfields[nfdi].setup_true(dense)
            z_cap = float(origin[2] + 3.0 * h)
            ant_lim = None
            if antagonist is not None and occl_clearance is not None and os.environ.get("REBUILD_ANT_CAP", "1") == "1":
                cap_c = float(occl_clearance)
                ant_lim = _antagonist_cap(antagonist, to_loc, origin, h, shape, cap_c, z_min_m)
                ant_bot = _antagonist_cap(antagonist, to_loc, origin, h, shape, 0.0, z_min_m, r_ball=0.0)  # 对颌真实底面，只用来判咬穿
                info["ant_cap"] = ant_lim is not None
            _dbg_dump = os.environ.get("REBUILD_DUMP")
            if _dbg_dump:  # 调试：两个裙边实体、保厚壳单独的等值面（世界坐标）
                os.makedirs(_dbg_dump, exist_ok=True)
                for _nm, _tr in (("outer_skirt", outer_tris), ("prep_skirt", prep_tris)):
                    _m = trimesh.Trimesh(to_world(_tr.reshape(-1, 3)), np.arange(len(_tr) * 3).reshape(-1, 3), process=False)
                    _m.export(os.path.join(_dbg_dump, f"{_nm}.ply"))
                _sm = _surface_nets_rect(phi_shell, origin, h)
                trimesh.Trimesh(to_world(_sm.vertices), np.asarray(_sm.faces), process=False).export(os.path.join(_dbg_dump, "shell.ply"))
            del dm_g, w_up, u, s, target_t, phi_prep
            info["t_edt"] = round(time.time() - t0, 2)

            # 5. 严格亏格 0（χ=2）且零翻边等值面：优先 close_r=0（零开运算侵蚀，保邻接点！），
            #    若亏格 > 0 或存在 1 格盲缝折角（vol_folds > 0）则对合并占据场加大闭运算半径重提
            t0 = time.time()
            vol_mesh = trimesh.Trimesh()
            iso_kind = "sn"
            close_used = 0
            occ_union_base = None
            best_cand = None
            parts_t = []
            info["t_iso_parts"] = parts_t

            def _tick(d, name, t_prev):  # 等值面这一步各小步耗时（GPU 先同步再计时）
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                now = time.time()
                d[name] = round(now - t_prev, 2)
                return now

            for close_r, sf in ((0, sigma_final), (1, 0.85), (2, 1.05), (4, 1.25), (7, 1.5)):
                close_used = close_r
                tp = {"c": close_r}
                parts_t.append(tp)
                tt = time.time()
                if close_r == 0:
                    if exact:
                        phi_outer, info["exact_outer"] = _refine_sdf_exact(_sdf_from_occ_gpu(occ_outer_raw, h, sigma=0.0), outer_tris, origin, h)
                        phi_outer = _gaussian3d_gpu(phi_outer, sigma_exact) - iso_bias
                    else:
                        phi_outer = _sdf_from_occ_gpu(occ_outer_raw, h, sigma=sigma_outer) - iso_bias
                    if ant_sup is not None:
                        phi_outer = phi_outer + ant_sup
                    if os.environ.get("REBUILD_DUMP"):
                        _om = _surface_nets_rect(phi_outer, origin, h)
                        trimesh.Trimesh(to_world(_om.vertices), np.asarray(_om.faces), process=False).export(
                            os.path.join(os.environ["REBUILD_DUMP"], "outer_solid.ply"))
                    hk = (0.5 + 0.5 * (phi_shell - phi_outer) / smooth_k).clamp(0.0, 1.0)
                    phi_final = phi_shell * (1.0 - hk) + phi_outer * hk - smooth_k * hk * (1.0 - hk)
                    del phi_outer, hk
                else:
                    if occ_union_base is None:
                        occ_union_base = occ_outer_raw | (phi_shell.cpu().numpy() < 0.0)
                    occ_c = (_binary_closing_gpu(occ_union_base, close_r) if os.environ.get("REBUILD_CLOSE_GPU", "1") == "1"
                             else ndimage.binary_closing(occ_union_base, iterations=close_r))
                    tt = _tick(tp, "close", tt)
                    ant_cb = float(os.environ.get("REBUILD_ANT_CLOSE_BAND", "0")) if anterior else 0.0
                    if ant_cb > 0:
                        # 前牙（12-05）：前牙切端薄，close_r=0 常因亏格 / 盲缝被拒，一路加到 close_r=7（0.4 mm 闭运算），
                        # 闭运算把牙颈的内凹（颈缘上方外形鼓出、颈缘处收回）整圈填平 → 颈缘高度多一圈套子、切口落在套子上、颈缘带翻边。
                        # 闭运算只用在本方位颈缘以上 ant_cb mm；颈缘带保留原占据场（切端等拓扑毛病不在这里）。
                        _zm = _margin_z_by_theta(origin, h, shape, crown_margin_loc)
                        _zs = np.arange(shape[2], dtype=np.float32) * h + float(origin[2])
                        _band = (_zs[None, None, :] - _zm[:, :, None]) < ant_cb
                        occ_c = np.where(_band, occ_union_base, occ_c)
                        info["ant_close_band"] = ant_cb
                        del _zm, _zs, _band
                    occ_c = ndimage.binary_fill_holes(occ_c)
                    tt = _tick(tp, "fill", tt)
                    if exact:  # 闭运算填掉的地方和原网格差得多，自动保留 EDT
                        phi_c, _ = _refine_sdf_exact(_sdf_from_occ_gpu(occ_c, h, sigma=0.0), outer_tris, origin, h)
                        phi_c = _gaussian3d_gpu(phi_c, max(sigma_exact, 0.5)) - iso_bias
                    else:
                        phi_c = _sdf_from_occ_gpu(occ_c, h, sigma=sigma_outer) - iso_bias
                    if ant_sup is not None:
                        phi_c = phi_c + ant_sup
                    hk = (0.5 + 0.5 * (phi_shell - phi_c) / smooth_k).clamp(0.0, 1.0)
                    phi_final = phi_shell * (1.0 - hk) + phi_c * hk - smooth_k * hk * (1.0 - hk)
                    del occ_c, phi_c, hk

                tt = _tick(tp, "sdf", tt)
                # 邻接：拉到邻牙（多拉 over mm 抵消后面的平滑），再把越过邻牙的部分切掉
                over = float(os.environ.get("REBUILD_CONTACT_OVER", "0.08"))
                pen = -float(contact_target)
                for nfdi, cf in cfields.items():
                    for _ in range(4):
                        g0, k0, far0 = cf.gap(phi_final)
                        if not np.isfinite(g0) or g0 > 3.0:
                            break
                        amt = g0 + pen + over
                        if amt <= 0.02:
                            break
                        phi_final = cf.grow(phi_final, k0, far0, amt)
                phi_final = torch.maximum(phi_final, z_cap - zs_g)
                if sf > 0:
                    phi_final = _gaussian3d_gpu(phi_final, sf)
                # 只在真咬穿时才上：实体部分高出“对颌底面”超过 REBUILD_ANT_CAP_TRIGGER（0.1 mm）。全局都切会把每颗咬合面削平一点
                # （评分卡：比邻牙矮 0.02–0.05、可打印掉），没咬穿的牙保持原样
                if ant_lim is not None:
                    trig = float(os.environ.get("REBUILD_ANT_CAP_TRIGGER", "0.1"))
                    hit = ant_bot is not None and bool(((phi_final < -h) & (zs_g - ant_bot > trig)).any())
                    info["ant_cap_hit"] = hit
                    if not hit:
                        ant_lim = None
                if ant_lim is not None:
                    # 对颌上限（12-10）：邻接整侧外拉（横向高斯 REBUILD_CONTACT_LATERAL 3.2 mm）会把咬合面一起抬高，F5032 16 号
                    # 抬了 1.1 mm、压进对颌 0.58 mm（拉宽 0.5 时 +0.29）。高于“对颌底面 − 间隙”的一律算外面；保厚壳（phi_shell < 0）不削，
                    # 预备体磨得不够时冠厚优先
                    cut = torch.minimum(zs_g - ant_lim, phi_shell)
                    kb = float(os.environ.get("REBUILD_ANT_CAP_BLEND", "0.15"))  # 平滑 max，切面和原表面之间不留折痕
                    hb = torch.clamp(kb - (phi_final - cut).abs(), min=0.0)
                    hard = torch.maximum(phi_final, cut)
                    phi_final = torch.maximum(hard, torch.minimum(hard + hb * hb / (4 * kb), phi_shell))
                # 网格回量（REBUILD_CONTACT_MESH=1）：体素里估的真实距离和提出网格（Surface Nets + Taubin）后实测的差零点零几毫米
                # （10534 对 17：估 0.017、网格上 0.059）。提出网格后用评分卡同一把尺子量，还有缝就按差值把这颗邻牙的停止阈值往下压，
                # 从同一个场重来一次；重来的结果更贴（且没压进超过 0.05）才用
                mesh_fb = bool(cfields) and os.environ.get("REBUILD_CONTACT_MESH", "1") == "1"
                # 缝的容差：量法改成确定的精确距离后没有采样抖动，从 0.03 收到 0.015（46 号示例对 45 量出 0.029，原来就不重来了）；
                # 压进那一侧仍按 0.03（目标本来就是压进 0.03）
                mesh_tol = float(os.environ.get("REBUILD_CONTACT_MESH_TOL", "0.015"))
                mesh_pen_tol = float(os.environ.get("REBUILD_CONTACT_MESH_PEN_TOL", "0.03"))
                true_tol = float(os.environ.get("REBUILD_CONTACT_TRUE_TOL", "0.02"))
                # 放宽到头（1.0）后真实距离还有缝：格子比较在斜面上报的“越过”是假的（46 号示例对 47：格子里越过 0.11、
                # 实际还隔 0.034），再允许格子上多越过几级；真不真压进由真实距离和网格回量把关。REBUILD_CONTACT_EXTRA=0 关
                extra_max = float(os.environ.get("REBUILD_CONTACT_EXTRA", "0.12"))
                grow_true_on = os.environ.get("REBUILD_CONTACT_GROW_TRUE", "1") == "1"
                levels_full = tuple((lv, 0.0) for lv in (0.0, 0.35, 0.45, 0.55, 0.6, 0.65, 0.7, 0.775, 0.85, 0.925, 1.0)) + tuple(
                    (1.0, e) for e in (0.02, 0.04, 0.06, 0.08, 0.1, 0.12) if e <= extra_max + 1e-9)
                phi_pre = phi_final
                del phi_final
                bias: dict = {}
                fb_hist = []
                fb_pick = None  # (score, cand, kind, eul, nf, info_part)
                for attempt in range(3 if mesh_fb else 1):
                    phi_final = phi_pre.clone() if mesh_fb else phi_pre
                    cgrid, ctrue, ctrue_raw, stopped = {}, {}, {}, {}
                    for nfdi, cf in cfields.items():
                        # 保守限制下还留着缝（网格里 > 0.01 mm）：这颗邻牙逐级放宽到宽松限制（见 _ContactField.near_loose），贴上就停
                        # 格子里贴上了但真实最近距离还 > 阈值（斜着贴的接触面）也接着放宽
                        loose = 0.0
                        tol_n = true_tol - bias.get(nfdi, 0.0)
                        tg = []
                        # 细台阶：0.35 → 0.7 一步跳过去时 10534 对 17 从缝 0.04 直接压进 0.13
                        levels = levels_full if cf.near_loose is not None else ((0.0, 0.0),)
                        for loose, extra in levels:
                            phi_c = cf.clip(phi_final, pen + extra, loose=loose)
                            g_c = cf.gap(phi_c)[0]
                            t_c = cf.true_gap(phi_c)
                            tg.append(round(t_c, 3))
                            if not np.isfinite(g_c) or (g_c <= 0.01 and not (t_c > tol_n and np.isfinite(t_c))):
                                break
                        # 放宽到头真实距离还有缝：在真实最近点那里按缺的量拉（见 grow_true），再按同一级限制，最多 3 轮
                        grew = False
                        if grow_true_on and cf.near_loose is not None:
                            for _ in range(3):
                                if not (np.isfinite(t_c) and t_c > tol_n and np.isfinite(g_c) and g_c <= 0.01):
                                    break
                                # 只补缺的量（多补 0.03 时 46 号示例对 47 从缝 0.034 拉成压进 0.07）
                                phi_final = cf.grow_true(phi_final, max(t_c - tol_n, 0.01))
                                grew = True
                                phi_c = cf.clip(phi_final, pen + extra, loose=loose)
                                g_c = cf.gap(phi_c)[0]
                                t_c = cf.true_gap(phi_c)
                                tg.append(round(t_c, 3))
                        phi_final = phi_c
                        # moved：放宽过或拉过（压进时只有这种才值得重来）
                        stopped[nfdi] = ((loose, extra), t_c, grew or (loose, extra) != levels[0])
                        ctrue_raw[str(nfdi)] = round(cf.true_gap(phi_c, norm=False), 3)
                        del phi_c
                        ctrue[str(nfdi)] = tg
                        inside = (phi_final < 0) & cf.beyond & torch.isfinite(cf.near_v)
                        mpen = float((cf.s - cf.near_v)[inside].max()) if bool(inside.any()) else float("nan")
                        cgrid[str(nfdi)] = (round(cf.gap(phi_final)[0], 3), round(mpen, 3), loose, extra)
                    phi_final[:2, :, :] = 1.0
                    phi_final[-2:, :, :] = 1.0
                    phi_final[:, :2, :] = 1.0
                    phi_final[:, -2:, :] = 1.0
                    phi_final[:, :, :2] = 1.0
                    phi_final[:, :, -2:] = 1.0
                    tt = _tick(tp, "contact", tt)

                    phi_clean = _resolve_saddles_gpu(phi_final)
                    tt = _tick(tp, "saddle", tt)
                    cand = _surface_nets_rect(phi_clean, origin, h)
                    tt = _tick(tp, "sn", tt)
                    parts = cand.split(only_watertight=False) if len(cand.faces) else []
                    cand = max(parts, key=lambda p: len(p.faces)) if parts else trimesh.Trimesh()
                    tt = _tick(tp, "split", tt)
                    kind = "sn"
                    if not _is_strict_manifold_closed(cand):
                        kind = "mt"
                        cand = marching_tetrahedra_gpu(phi_final, origin, h)
                        parts = cand.split(only_watertight=False) if len(cand.faces) else []
                        cand = max(parts, key=lambda p: len(p.faces)) if parts else trimesh.Trimesh()
                    tt = _tick(tp, "mt", tt)
                    del phi_final, phi_clean
                    eul, nf = None, None
                    if len(cand.faces) >= 20:
                        if taubin_iters > 0:
                            occl_w = float(os.environ.get("REBUILD_OCCL_PROTECT", "0.25"))
                            if occl_w < 0.999 and len(cand.vertices):
                                vc = np.asarray(cand.vertices, float)
                                vn = np.asarray(cand.vertex_normals, float)
                                z_top = float(np.percentile(vc[:, 2], 99))
                                # 顶部 2.2 mm 且法向朝上（咬合面牙尖与窝沟区）降低 Taubin 平滑强度，防止尖峰被磨矮
                                z_fac = np.clip((vc[:, 2] - (z_top - 2.6)) / 0.8, 0.0, 1.0)
                                n_fac = np.clip((vn[:, 2] - 0.25) / 0.35, 0.0, 1.0)
                                tw = 1.0 - (1.0 - occl_w) * (z_fac * n_fac)
                                _taubin(cand, iters=taubin_iters, weights=tw)
                            else:
                                _taubin(cand, iters=taubin_iters)
                        tt = _tick(tp, "taubin", tt)
                        _local_laplacian_folds(cand, np.ones(len(cand.vertices), bool), rounds=10, ring=2, iters=4)
                        tt = _tick(tp, "unfold", tt)
                        nf = len(_fast_fold_edges(np.asarray(cand.vertices, float), np.asarray(cand.faces), cand.face_adjacency))
                        eul = int(cand.euler_number)
                        tt = _tick(tp, "check", tt)
                    part = {"contact_grid": cgrid, "contact_true": ctrue, "contact_true_raw": ctrue_raw}
                    if not (mesh_fb and eul == 2 and nf == 0):
                        break
                    # 用评分卡的量法量这一版网格上的邻接
                    from ..crown_quality import proximal

                    vw = trimesh.Trimesh(to_world(cand.vertices), np.asarray(cand.faces), process=False)
                    pts = np.asarray(trimesh.sample.sample_surface(vw, 60000, seed=0)[0])
                    gm = {k: float(proximal(pts, float(vw.area), neighbors[k], np.asarray(frame.up, float), mesh=vw)["gap"]) for k in cfields}
                    tt = _tick(tp, "mesh_gap", tt)
                    fb_hist.append({str(k): round(v, 3) for k, v in gm.items()})
                    # 越贴越好；压进按两倍算，压进超过 0.05 不要
                    sc = max([(g if g > 0 else -2.0 * g) + (1.0 if g < -0.05 else 0.0) for g in gm.values()] or [0.0])
                    if fb_pick is None or sc < fb_pick[0]:
                        fb_pick = (sc, cand, kind, eul, nf, part)
                    redo = False
                    for k, g in gm.items():
                        lv, t_c, moved = stopped[k]
                        if g > mesh_tol and np.isfinite(t_c) and (grow_true_on or lv != levels_full[-1]) and cfields[k].near_loose is not None:
                            bias[k] = bias.get(k, 0.0) + (g - t_c if attempt == 0 else g - true_tol)
                            # 至少要比上次停下的真实距离再往前走一半的缝，不然重来停在同一处（16 号示例对 17：三次都是 0.020）
                            bias[k] = max(bias[k], true_tol - t_c + 0.5 * g)
                            redo = True
                        elif g < -mesh_pen_tol and moved and bias.get(k, 0.0) > -0.3:
                            # 压进：反过来把停止阈值往上抬（少放宽、少拉）
                            bias[k] = bias.get(k, 0.0) + g
                            redo = True
                    if not redo:
                        break
                del phi_pre
                if fb_pick is not None:
                    _, cand, kind, eul, nf, part = fb_pick
                    info["contact_mesh"] = fb_hist
                info.update(part)
                if eul is not None:
                    tp["euler"], tp["folds"] = eul, nf
                    score = (0 if eul == 2 else 1, nf)
                    if best_cand is None or score < best_cand[0]:
                        best_cand = (score, cand, kind, close_r)
                    if eul == 2 and nf == 0:
                        break
            del phi_shell, zs_g
            ant_sup = None
            cfields.clear()
            if best_cand is not None:
                _, vol_mesh, iso_kind, close_used = best_cand
    finally:
        if torch.cuda.is_available():
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    if len(vol_mesh.faces) < 20:
        info["fail"] = "empty_iso"
        return None, info
    info["iso"] = iso_kind
    info["close_r"] = close_used
    if os.environ.get("REBUILD_DBG_RIM") == "1":
        print("[dbg_rim] iso", iso_kind, "close_r", close_used, "parts", info.get("t_iso_parts"), "vol_folds", info.get("vol_folds"), "euler", info.get("euler"),
              {k: v for k, v in info.items() if k.startswith(("emerge", "ant_"))}, flush=True)
    info["euler"] = int(vol_mesh.euler_number)
    info["t_iso"] = round(time.time() - t0, 2)
    info["vol_faces"] = int(len(vol_mesh.faces))
    info["vol_folds"] = int(len(fold_edges(vol_mesh)))
    if neighbors and (log or os.environ.get("REBUILD_CONTACT_ISO") == "1"):  # 调试：等值面（切颈缘之前）上的邻接，和最终比较，看是哪一步推进去的
        try:
            from ..crown_quality import proximal

            vw = trimesh.Trimesh(to_world(vol_mesh.vertices), np.asarray(vol_mesh.faces), process=False)
            pts = np.asarray(trimesh.sample.sample_surface(vw, 60000, seed=0)[0])
            info["contacts_iso"] = {str(k): round(float(proximal(pts, float(vw.area), nb, np.asarray(frame.up, float), mesh=vw)["gap"]), 3)
                                    for k, nb in neighbors.items() if nb is not None and len(nb.faces)}
        except Exception as exc:  # noqa: BLE001
            info["contacts_iso_error"] = str(exc)[:100]
    if log:
        log(f"        体积法等值面({iso_kind},c={close_used},χ={info['euler']})：{len(vol_mesh.faces)} 面，水密 {vol_mesh.is_watertight}，翻边 {info['vol_folds']}（vox {info['t_vox']}s / edt {info['t_edt']}s / iso {info['t_iso']}s）")

    # 6. 在颈缘线上方 cut_gap 处做整三角形流形切割（按同方位角 θ 插值颈缘高度，防止扇贝形颈缘跨面误切）
    t0 = time.time()
    v_vol = np.asarray(vol_mesh.vertices, float)
    # 前牙（12-05）：方位角绕颈缘中心算（REBUILD_ANT_CUTC=1）。局部坐标原点不在颈缘中心（差 0.5 mm 左右），前牙邻面颈缘陡，
    # 方位差几度、插出来的颈缘高度就差 1 mm 以上，切口在邻面切高 / 切低
    _cc = crown_margin_loc[:, :2].mean(0) if (anterior and os.environ.get("REBUILD_ANT_CUTC", "0") == "1") else np.zeros(2)
    th_cm = np.arctan2(crown_margin_loc[:, 1] - _cc[1], crown_margin_loc[:, 0] - _cc[0])
    o_cm = np.argsort(th_cm)
    th_ext = np.concatenate([th_cm[o_cm] - 2 * np.pi, th_cm[o_cm], th_cm[o_cm] + 2 * np.pi])
    z_ext = np.tile(crown_margin_loc[o_cm, 2], 3)
    z_cm_at_v = np.interp(np.arctan2(v_vol[:, 1] - _cc[1], v_vol[:, 0] - _cc[0]), th_ext, z_ext)
    d_rim_v = cKDTree(rim_loc).query(v_vol)[0]
    z_rel = v_vol[:, 2] - z_cm_at_v
    if ant_cut:
        # 最近颈缘点处的局部“上”：咬合方向去掉颈缘切线分量（陡的邻面颈缘上是沿牙面往冠方，不是竖直）
        cm = crown_margin_loc
        dense = np.vstack([cm + (t / 4) * (np.roll(cm, -1, axis=0) - cm) for t in range(4)])
        tang = np.vstack([np.roll(cm, -1, axis=0) - cm] * 4)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        _, jj = cKDTree(dense).query(v_vol)
        T = tang[jj]
        upl = np.array([0.0, 0.0, 1.0])[None] - T[:, 2:3] * T
        upl /= np.maximum(np.linalg.norm(upl, axis=1, keepdims=True), 1e-9)
        z_rel = ((v_vol - dense[jj]) * upl).sum(1)
    g = z_rel + 0.4 * np.maximum(0.0, d_rim_v - 0.25) - cut_gap
    g = _smooth_scalar(vol_mesh, g, iters=3)
    cut_mesh = _manifold_cut_above(vol_mesh, g)
    if cut_mesh is None:
        info["fail"] = "empty_cut"
        return None, info
    loops = boundary_loops(cut_mesh)
    if not loops:
        info["fail"] = "no_loop"
        return None, info
    if len(loops) > 1:
        vv = [np.asarray(cut_mesh.vertices, float)]
        ff = [np.asarray(cut_mesh.faces, np.int64)]
        nxt = len(vv[0])
        mf0 = ff[0]
        for L in loops[1:]:
            L = np.asarray(L, np.int64)
            vv.append(vv[0][L].mean(0)[None])
            a0, b0 = int(L[0]), int(L[1])
            fwd = ((mf0 == a0) & (np.roll(mf0, -1, axis=1) == b0)).any()
            cap = np.array([[L[(i + 1) % len(L)], L[i], nxt] if fwd else [L[i], L[(i + 1) % len(L)], nxt] for i in range(len(L))], dtype=np.int64)
            ff.append(cap)
            nxt += 1
        cut_mesh = trimesh.Trimesh(np.vstack(vv), np.vstack(ff), process=False)
        loops = boundary_loops(cut_mesh)
    if len(loops) != 1:
        info["fail"] = f"loops_{len(loops)}"
        return None, info

    # 7. 按切口到颈缘实际距离自适应确定过渡圈数（避免出现 0.35 mm 长细条），严格单调拉链 + 清零翻边
    d_b_rim = cKDTree(rim_loc).query(cut_mesh.vertices[loops[0]])[0]
    n_rings = int(np.clip(np.ceil(float(np.percentile(d_b_rim, 95)) / 0.08), 3, 6))
    out_loc, rim_ring = _monotone_arc_loft(cut_mesh, loops[0], rim_loc, rings=n_rings,
                                           by_theta=anterior and os.environ.get("REBUILD_ANT_LOFT", "0") == "1")
    d_rim = cKDTree(out_loc.vertices[rim_ring]).query(out_loc.vertices)[0]
    fixed = np.ones(len(out_loc.vertices), bool)
    fixed[(d_rim > 1e-4) & (d_rim < cut_gap + 0.30)] = False
    fixed[rim_ring] = True
    _laplacian(out_loc, iters=8, fixed=fixed, lam=0.35)

    mov_fold = d_rim > 0.01
    for _ in range(3):
        _local_laplacian_folds(out_loc, mov_fold, rounds=15, ring=3, iters=6, thr=0.08)
        if _flip_fold_edges(out_loc, mov_fold, max_passes=4) == 0:
            break
    # 对仍落在颈缘 0.25 mm 以外的极少数顽固折角做多轮交替定向清零（之后不再做任何顶点外推，确保零翻边）
    for _ in range(6):
        ae_mid = out_loc.vertices[out_loc.face_adjacency_edges].mean(axis=1)
        edge_off = cKDTree(crown_margin_loc).query(ae_mid)[0] > 0.25
        fe_off = _fast_fold_edges(np.asarray(out_loc.vertices, float), np.asarray(out_loc.faces), out_loc.face_adjacency)
        if not len(fe_off) or not edge_off[fe_off].any():
            break
        _local_laplacian_folds(out_loc, mov_fold, rounds=25, ring=5, iters=6, thr=0.12, edge_mask=edge_off)
        _flip_fold_edges(out_loc, mov_fold, max_passes=4)

    ant_defold = int(os.environ.get("REBUILD_ANT_DEFOLD", "0")) if anterior else 0
    if ant_defold > 0:
        # 前牙（12-05）：前牙颈缘陡、切口离颈缘远（0.5–1.3 mm），过渡带上残留的折角落在颈缘 0.3–0.6 mm（可打印检查算这段），
        # 上面 6 轮清不掉。这里在过渡带里（离颈缘 ≤ 2 mm）用更大的邻域、更多轮继续松弛 + 翻边，直到 0.25 mm 外没有折角。
        band_mv = mov_fold & (d_rim < 2.0)
        for _ in range(ant_defold):
            ae_mid = out_loc.vertices[out_loc.face_adjacency_edges].mean(axis=1)
            edge_off = cKDTree(crown_margin_loc).query(ae_mid)[0] > 0.25
            fe_off = _fast_fold_edges(np.asarray(out_loc.vertices, float), np.asarray(out_loc.faces), out_loc.face_adjacency)
            if not len(fe_off) or not edge_off[fe_off].any():
                break
            _local_laplacian_folds(out_loc, band_mv, rounds=40, ring=8, iters=10, thr=0.2, edge_mask=edge_off)
            _flip_fold_edges(out_loc, band_mv, max_passes=6)
        fe_off = _fast_fold_edges(np.asarray(out_loc.vertices, float), np.asarray(out_loc.faces), out_loc.face_adjacency)
        info["ant_defold_left"] = int(len(fe_off))

    if any(len(g_) > 2 for g_ in group_rows(out_loc.edges_sorted, require_count=None)):
        info["fail"] = "non-manifold"
        return None, info
    if not out_loc.is_winding_consistent:
        info["fail"] = "winding"
        return None, info
    out_loops = boundary_loops(out_loc)
    if len(out_loops) != 1:
        info["fail"] = f"out_loops_{len(out_loops)}"
        return None, info

    out_world = trimesh.Trimesh(to_world(out_loc.vertices), np.asarray(out_loc.faces), process=False)
    dump = os.environ.get("REBUILD_DUMP")
    if dump:  # 调试：中间网格（世界坐标）
        os.makedirs(dump, exist_ok=True)
        outer.export(os.path.join(dump, "in_outer.ply"))
        trimesh.Trimesh(to_world(vol_mesh.vertices), np.asarray(vol_mesh.faces), process=False).export(os.path.join(dump, "vol.ply"))
        trimesh.Trimesh(to_world(cut_mesh.vertices), np.asarray(cut_mesh.faces), process=False).export(os.path.join(dump, "cut.ply"))
        out_world.export(os.path.join(dump, "out.ply"))
    info["t_cut"] = round(time.time() - t0, 2)
    info["t_total"] = round(time.time() - t_start, 2)
    info["folds"] = int(len(fold_edges(out_world)))
    if neighbors:
        # 最终邻接（和评分卡同一口径量）：> 0 有缝，< 0 挤进邻牙的深度
        try:
            from ..crown_quality import proximal

            pts = np.asarray(trimesh.sample.sample_surface(out_world, 60000, seed=0)[0])
            # 不排除颈缘附近的点：前磨牙牙冠矮，接触点本来就靠近颈缘，排除 0.5 mm 后 45 号示例反而误报 0.28 / 0.50 mm 的缝
            info["contacts_vol"] = {str(k): round(float(proximal(pts, float(out_world.area), nb, np.asarray(frame.up, float), mesh=out_world)["gap"]), 3)
                                    for k, nb in neighbors.items() if nb is not None and len(nb.faces)}
        except Exception as exc:  # noqa: BLE001
            info["contacts_vol_error"] = f"{type(exc).__name__}: {exc}"[:120]
    if log:
        log(f"        体积法完成：面数 {len(out_world.faces)}，翻边 {info['folds']}，邻接 {info.get('contacts_vol')}，耗时 {info['t_total']}s")
    return out_world, info
