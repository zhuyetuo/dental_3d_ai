"""预备体牙冠生成：冠内表面贴合预备体，冠外表面是牙齿形态，两者在颈缘线处缝合成封闭实体。

步骤：
1. 冠内表面（组织面）：取颈缘线以内的预备体表面，沿法向外偏粘接间隙（cement_gap）。
   间隙在离颈缘线 gap_taper mm 内从 0 渐变到设定值，保证颈缘处密合。预备体表面沿颈缘线精确切开
   （margin/cut.py），组织面的边界就是牙冠的实际颈缘，落在颈缘线上；
   然后沿就位方向（咬合方向）去除倒凹：从正上方看被预备体自身挡住的点，沿径向推到上方悬突的半径，
   否则牙冠戴不进去；
2. 冠外表面：把预备体当作“缺失牙”，复用 MirrorTemplateGenerator（对侧同名牙镜像、按邻牙缺隙缩放、
   有对颌时满足咬合距离）；再把外表面底部按高度单调重映射，让底边落到颈缘线外 margin_thickness mm 处；
3. 邻接与最小厚度：调整外表面，使与近远中邻牙的距离等于邻接距离（contacts.py）；
   外表面离冠内表面不足 crown_thickness 的地方（颈缘附近除外），沿法向向外推；
4. 缝合：外表面底边与冠内表面底边按绕牙轴的角度对齐，生成一圈三角带，输出封闭网格。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..detection.missing import detect_missing
from ..fdi import Jaw
from ..margin.cervical import boundary_loops
from ..margin.cut import margin_field, split_along_zero
from ..meshdist import closest_point
from ..preferences import DesignPreferences
from ..geometry import clean_crown, tooth_mesh
from .base import GenerationContext
from .contacts import adjust_contacts
from .occlusion import adjust_occlusion
from .mirror_template import MirrorTemplateGenerator


@dataclass
class PrepCrown:
    fdi: int
    mesh: trimesh.Trimesh
    info: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    die: trimesh.Trimesh | None = None  # 颈缘线以内的预备体表面（网页上看贴合用）


@dataclass
class _Frame:
    center: np.ndarray
    up: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def polar(self, pts: np.ndarray):
        d = pts - self.center
        x, y = d @ self.u, d @ self.v
        return np.arctan2(y, x), np.hypot(x, y), d @ self.up

    def radial(self, pts: np.ndarray) -> np.ndarray:
        d = pts - self.center
        d = d - (d @ self.up)[:, None] * self.up
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return d / np.maximum(n, 1e-9)


def _frame(margin: np.ndarray, up: np.ndarray) -> _Frame:
    up = up / np.linalg.norm(up)
    u = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(up, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    return _Frame(center=margin.mean(axis=0), up=up, u=u, v=np.cross(up, u))


def _inside_polygon(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """射线法判断点是否在多边形内（向量化）。"""
    inside = np.zeros(len(px), dtype=bool)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for a, b, c, d in zip(x0, y0, x1, y1):
        crosses = (b > py) != (d > py)
        xint = (c - a) * (py - b) / np.where(d - b == 0, 1e-12, d - b) + a
        inside ^= crosses & (px < xint)
    return inside


def extract_die(mesh: trimesh.Trimesh, margin: np.ndarray, frame: _Frame) -> trimesh.Trimesh:
    """沿颈缘线把网格精确切开，取内侧的预备体表面（最大连通块）。边界正好落在颈缘线上。"""
    _, _, mh = frame.polar(margin)
    poly = np.stack([(margin - frame.center) @ frame.u, (margin - frame.center) @ frame.v], axis=1)
    # 先只取颈缘线附近和以内的部分，减少切割的计算量
    d = mesh.vertices - frame.center
    above = d @ frame.up >= mh.min() - 1.0
    near = _inside_polygon(d @ frame.u, d @ frame.v, poly) | (_distance_to_loop(mesh.vertices, margin) < 1.5)
    keep = (above & near)[mesh.faces].all(axis=1)
    if not keep.any():
        raise ValueError("颈缘线以内没有预备体表面，请检查颈缘线")
    local = mesh.submesh([np.nonzero(keep)[0]], append=True, repair=False)
    ld = local.vertices - frame.center
    xy = np.stack([ld @ frame.u, ld @ frame.v], axis=1)
    inside_2d = _inside_polygon(xy[:, 0], xy[:, 1], poly)
    theta, _, h = frame.polar(local.vertices)
    margin_h = _margin_floor(margin, frame, theta)
    f = margin_field(xy, h, poly, inside_2d, margin_h)
    import os

    if os.environ.get("PREP_DIE", "geo") == "geo":
        # 沿网格判断里外：粗选范围也不按投影多边形（倾斜的轴壁投影在多边形外、离颈缘线又超过 1.5 mm 时，上面那步就已经把它丢了），
        # 改成离颈缘线中心的水平距离不超过颈缘线最大半径 + 2 mm
        _, rm, _ = frame.polar(margin)
        _, rv, _ = frame.polar(mesh.vertices)
        keep_g = (above & (rv < rm.max() + 2.0))[mesh.faces].all(axis=1)
        local_g = mesh.submesh([np.nonzero(keep_g)[0]], append=True, repair=False)
        # 先试“断开跨过颈缘线的边”（wall=0）：颈缘线两侧的里外都由连通性定，零点按距离插值正好落在线上；
        # 断边没断全（漏到外面）就退成“颈缘线附近 wall mm 当墙”并逐步加宽；都不行用原来的投影做法
        gd = local_g.vertices - frame.center
        gxy = np.stack([gd @ frame.u, gd @ frame.v], axis=1)
        gth, _, gh = frame.polar(local_g.vertices)
        f_hint = margin_field(gxy, gh, poly, _inside_polygon(gxy[:, 0], gxy[:, 1], poly), _margin_floor(margin, frame, gth))
        fg = None
        for wall, eps in ((0.0, 0.06), (0.0, 0.12), (0.0, 0.2), (0.35, 0.0), (0.6, 0.0), (1.0, 0.0)):
            fg = _geodesic_margin_field(local_g, margin, frame, wall=wall, eps=eps, hint=f_hint)
            if fg is not None:
                if os.environ.get("PREP_DEBUG"):
                    print(f"      切割：wall={wall} eps={eps}", flush=True)
                break
        if fg is not None:
            local, f = local_g, fg
    cut, values = split_along_zero(local, f)
    inner = (values <= 0)[cut.faces].all(axis=1)
    if not inner.any():
        raise ValueError("颈缘线以内没有预备体表面，请检查颈缘线")
    die = cut.submesh([np.nonzero(inner)[0]], append=True, repair=False)
    die.merge_vertices()
    # 只留最大连通块，补上扫描本身的小洞（真实口扫上一颗预备体有几百个）。不补的话组织面有洞，
    # 牙冠不封闭；内外判断在洞附近也不可靠，最小厚度的迭代会把外表面越推越远
    return clean_crown(die)


def _geodesic_margin_field(local: trimesh.Trimesh, margin: np.ndarray, frame: _Frame, wall: float = 0.35, eps: float = 0.06,
                           hint: np.ndarray | None = None):
    """沿网格本身判断“颈缘线以内”：颈缘线附近 wall mm 当作墙，从最高点沿网格连通扩出去的部分就是以内；
    值 = 到颈缘线的距离（以内为负）。和投影方向无关。原来的做法把颈缘线投到水平面上、按多边形判断里外，
    预备体轴壁一倾斜，一侧轴壁的投影就落到多边形外面被整片切掉（CrownFusion 10514：颈缘线在 y −3.2 … −0.3，
    切出来的预备体边界在 −0.1 … 2.8，牙冠短了最多 4 mm）。墙没合拢（扩出去的部分太大）或太小时返回 None，用原来的做法。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    v = np.asarray(local.vertices)
    d = _distance_to_loop(v, margin)
    free = d >= wall
    if free.sum() < 20:
        return None
    e = local.edges_unique
    ok = free[e[:, 0]] & free[e[:, 1]]
    if wall <= 0.0:  # 不设墙：只断开跨过颈缘线的边（边到颈缘折线的距离 < eps）
        ok &= ~_edges_crossing_loop(v, e, margin, d, eps=eps)
    n = len(v)
    g = coo_matrix((np.ones(int(ok.sum())), (e[ok, 0], e[ok, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    hgt = (v - frame.center) @ frame.up
    cand = np.flatnonzero(free)
    # 起点：投影落在颈缘线多边形里的最高点（一定在预备体顶上；整体最高点可能是邻牙牙尖）
    poly = np.stack([(margin - frame.center) @ frame.u, (margin - frame.center) @ frame.v], axis=1)
    dv = v - frame.center
    in_poly = _inside_polygon(dv @ frame.u, dv @ frame.v, poly)
    seeds = np.flatnonzero(free & in_poly)
    if not len(seeds):
        return None
    seed = seeds[np.argmax(hgt[seeds])]
    inside = lab == lab[seed]
    inside &= free
    if wall <= 0.0 and hint is not None:
        # 断边后被孤立出来的小块（颈缘线正好在肩台外缘直角处时，肩台边上一小圈点会和主体断开）：
        # 连通性说不清它们在哪侧，用投影做法的场定（颈缘线紧邻处它是准的）
        size = np.bincount(lab)
        small = size[lab] < max(20, 0.01 * len(v))
        inside[small] = hint[small] < 0
    # 墙里的点：看离它最近的非墙点在哪一侧
    wall_idx = np.flatnonzero(~free)
    if len(wall_idx):
        nn = cKDTree(v[cand]).query(v[wall_idx])[1]
        inside[wall_idx] = inside[cand[nn]]
    frac_in = inside.sum() / n
    # 颈缘线以下的部分（牙龈 / 根面）离颈缘线 wall 以外的点应当在另一个连通块里；以内的比例太小说明墙把预备体本身切碎了
    if frac_in < 0.1:
        return None
    # 漏了：以内的部分碰到了粗选范围的外边界（离颈缘线明显超过墙宽）。CrownFusion 10534 / 10541 / 10543 漏到牙龈，
    # 切出来的预备体边界离颈缘线 4 mm，牙冠底部摊成一个大盘
    ef = local.edges_sorted
    from trimesh.grouping import group_rows

    bnd = np.unique(ef[group_rows(ef, require_count=1)])
    # 只看粗选范围最外一圈（半径接近上限、或高度接近下限）；扫描小洞的边缘也是开放边界，不算
    _, rm_, hm_ = frame.polar(margin)
    _, rb_, hb_ = frame.polar(v[bnd]) if len(bnd) else (None, np.zeros(0), np.zeros(0))
    bnd = bnd[(rb_ > rm_.max() + 1.5) | (hb_ < hm_.min() - 0.5)]
    if len(bnd):
        leak = inside[bnd] & (d[bnd] > wall + 0.3)
        if leak.sum() > max(3, 0.01 * len(bnd)):
            return None
    return np.where(inside, -d, d)


def _edges_crossing_loop(v: np.ndarray, e: np.ndarray, loop: np.ndarray, d: np.ndarray, eps: float = 0.06) -> np.ndarray:
    """网格边里跨过闭合折线 loop 的（线段间最近距离 < eps）。只查离折线不远的边，每条边只和最近的 6 段折线比。"""
    a = np.asarray(loop, float)
    b = np.roll(a, -1, axis=0)
    elen = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    cand = np.flatnonzero(np.minimum(d[e[:, 0]], d[e[:, 1]]) < elen + eps)
    out = np.zeros(len(e), bool)
    if not len(cand):
        return out
    p0, p1 = v[e[cand, 0]], v[e[cand, 1]]
    _, nn = cKDTree((a + b) / 2).query((p0 + p1) / 2, k=min(6, len(a)))
    nn = np.atleast_2d(nn).reshape(len(cand), -1)
    best = np.full(len(cand), np.inf)
    for j in range(nn.shape[1]):
        best = np.minimum(best, _segment_distance(p0, p1, a[nn[:, j]], b[nn[:, j]]))
    out[cand] = best < eps
    return out


def _segment_distance(p0, p1, q0, q1) -> np.ndarray:
    """逐对线段 [p0, p1] 和 [q0, q1] 的最近距离（Ericson，Real-Time Collision Detection 5.1.9）。"""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = (d1 * d1).sum(1)
    e = (d2 * d2).sum(1)
    f = (d2 * r).sum(1)
    c = (d1 * r).sum(1)
    b = (d1 * d2).sum(1)
    den = np.maximum(a * e - b * b, 1e-12)
    s = np.clip((b * f - c * e) / den, 0.0, 1.0)
    t = (b * s + f) / np.maximum(e, 1e-12)
    s = np.where(t < 0, np.clip(-c / np.maximum(a, 1e-12), 0, 1), np.where(t > 1, np.clip((b - c) / np.maximum(a, 1e-12), 0, 1), s))
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm((p0 + d1 * s[:, None]) - (q0 + d2 * t[:, None]), axis=1)


def _margin_floor(margin: np.ndarray, frame: _Frame, theta: np.ndarray, bins: int = 72, window: int = 3) -> np.ndarray:
    """各方位附近（±window 个 5° 格子）颈缘线的最低高度。

    切割时用来排除颈缘线以下的部分（如肩台下方、多边形内侧的牙龈）。不能直接用同一方位的颈缘线高度：
    真实颈缘线随牙龈呈扇贝形，邻面处 2–3 mm 的升降只占很小的角度，颈缘线内侧的肩台点按方位
    对到的却是更高的那段颈缘线，会被误判为“在颈缘线以下”而切掉，切出来的边界满是向内的尖刺。"""
    t_m, _, h_m = frame.polar(margin)
    k = np.floor((t_m + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    low = np.full(bins, np.inf)
    np.minimum.at(low, k, h_m)
    idx = np.arange(bins)
    ok = np.isfinite(low)
    low = np.interp(idx, idx[ok], low[ok], period=bins)
    low = np.min([np.roll(low, s) for s in range(-window, window + 1)], axis=0)
    x = (theta + np.pi) / (2 * np.pi) * bins - 0.5
    return np.interp(x, idx, low, period=bins)


def _loop_by_angle(points: np.ndarray, frame: _Frame) -> tuple[np.ndarray, np.ndarray]:
    """按绕牙轴逆时针、从角度最小处开始排列闭合环，返回 (下标顺序, 展开后的角度)。"""
    theta, _, _ = frame.polar(points)
    # 环本身是有序的，只需要统一方向和起点
    unwrapped = np.unwrap(theta)
    order = np.arange(len(points))
    if unwrapped[-1] < unwrapped[0]:
        order = order[::-1]
    start = int(np.argmin(np.mod(theta[order], 2 * np.pi)))
    order = np.roll(order, -start)
    ang = np.unwrap(theta[order])
    ang = ang - ang[0] + np.mod(theta[order[0]], 2 * np.pi)
    return order, ang


def _interp_loop(points: np.ndarray, frame: _Frame, query_theta: np.ndarray) -> np.ndarray:
    """按角度在闭合环上插值。"""
    order, ang = _loop_by_angle(points, frame)
    p = points[order]
    ang = np.concatenate([ang, [ang[0] + 2 * np.pi]])
    p = np.vstack([p, p[:1]])
    q = np.mod(query_theta - ang[0], 2 * np.pi) + ang[0]
    return np.stack([np.interp(q, ang, p[:, k]) for k in range(3)], axis=1)


def _distance_to_loop(points: np.ndarray, loop: np.ndarray) -> np.ndarray:
    dense = np.vstack([loop[i] + (loop[(i + 1) % len(loop)] - loop[i]) * t for t in np.linspace(0, 1, 5, endpoint=False) for i in range(len(loop))])
    return cKDTree(dense).query(points)[0]


def make_intaglio(
    die: trimesh.Trimesh, margin: np.ndarray, frame: _Frame, cement_gap: float, gap_taper: float, block_out: bool, max_blockout: float = 2.0
):
    """冠内表面顶点：外偏粘接间隙，去倒凹。返回 (顶点, 去倒凹的最大外推量)。"""
    d = _distance_to_loop(die.vertices, margin)
    weight = np.clip(d / gap_taper, 0.0, 1.0)
    weight = weight * weight * (3 - 2 * weight)  # smoothstep
    verts = die.vertices + die.vertex_normals * (cement_gap * weight)[:, None]
    shift_max = 0.0
    if block_out:
        # 倒凹 = 从就位方向（正上方）看过去，被预备体自身挡住的点。只填补这些点：
        # 沿径向推到正上方挡住它的那一点的半径（填平悬突下面的凹陷），最多 max_blockout。
        # 不能推到“同一方位更高处的最大半径”：中央窝里的点（半径很小）也可能被窝沟壁挡住，
        # 那样会被推出 4–5 mm 到轴壁外，组织面整个变形（真实口扫上出现过）
        probe = trimesh.Trimesh(verts, die.faces, process=False)
        origins = verts + frame.up * 1e-3
        dirs = np.tile(frame.up, (len(verts), 1))
        occluded = probe.ray.intersects_any(origins, dirs)
        occluded &= weight > 0.0  # 颈缘线本身不动
        if occluded.any():
            idx = np.nonzero(occluded)[0]
            hits, ray, _ = probe.ray.intersects_location(origins[idx], dirs[idx], multiple_hits=False)
            _, r, _ = frame.polar(verts[idx[ray]])
            _, r_hit, _ = frame.polar(hits)
            push = np.zeros(len(verts))
            push[idx[ray]] = np.clip(r_hit - r, 0.0, max_blockout)
            verts = verts + frame.radial(verts) * push[:, None]
            shift_max = float(push.max())
    return verts, shift_max


def _surface_profile(outer: trimesh.Trimesh, frame: _Frame, thetas: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """外表面在 (方位角, 高度) 网格上的半径：从牙轴水平向外打射线，取最外的交点；打不到为 nan。"""
    T, H = np.meshgrid(thetas, heights, indexing="ij")
    d = np.cos(T.ravel())[:, None] * frame.u + np.sin(T.ravel())[:, None] * frame.v
    o = frame.center + H.ravel()[:, None] * frame.up
    loc, ray, _ = outer.ray.intersects_location(o, d, multiple_hits=True)
    r = np.full(len(o), np.nan)
    if len(ray):
        rr = ((loc - o[ray]) * d[ray]).sum(1)
        good = rr > 0
        best = np.full(len(o), -np.inf)
        np.maximum.at(best, ray[good], rr[good])
        r = np.where(np.isfinite(best), best, np.nan)
    return r.reshape(T.shape)


def _morph_outer_slide(outer: trimesh.Trimesh, loop: np.ndarray, margin: np.ndarray, frame: _Frame, thickness: float, band: float = 2.5) -> None:
    """贴颈缘，不改上面的牙面形状（PREP_MORPH=slide）。

    旧做法（_morph_outer）把底边以上 band 内的点按高度拉伸到颈缘线：生成的外表面底边一般比颈缘线高 0.4–1.3 mm，
    拉伸把上面较宽处的半径整体搬下来，颈部 0.5–4 mm 一整段比技师牙冠鼓 0.2–0.3 mm（真实病例颊侧轮廓 0.135 → 0.25 mm）。
    这里顶点高度照旧重新分布，但半径取“原外表面在新高度处的半径”（顶点沿原表面滑动，形状不变）；
    只有底边到颈缘线之间（再往上留一段让斜率接上）用三次 Hermite 从颈缘线外 thickness 过渡到原表面，上端切线和原表面一致。"""
    import os

    theta_b, r_b, h_b = frame.polar(outer.vertices[loop])
    order = np.argsort(theta_b)
    tb = np.concatenate([theta_b[order] - 2 * np.pi, theta_b[order], theta_b[order] + 2 * np.pi])

    def at(values: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.interp(theta, tb, np.tile(values[order], 3))

    target = _interp_loop(margin, frame, theta_b)
    _, r_t, h_t = frame.polar(target)
    r_t = r_t + thickness
    band = max(band, float((h_t - h_b).max()) + 1.5)

    old = np.asarray(outer.vertices, float).copy()
    theta, r, h = frame.polar(old)
    hb, rb, ht, rt = at(h_b, theta), at(r_b, theta), at(h_t, theta), at(r_t, theta)
    s = np.clip((h - hb) / band, 0.0, 1.0)
    new_h = np.where(s < 1.0, ht + s * (hb + band - ht), h)

    # 原表面的半径剖面 r(θ, h)
    nth = int(os.environ.get("PREP_SLIDE_NTH", "256"))
    th_grid = np.linspace(-np.pi, np.pi, nth, endpoint=False)
    h_lo = float(min(h_b.min(), h_t.min())) - 0.2
    h_hi = float((h_b + band).max()) + 0.2
    h_grid = np.arange(h_lo, h_hi + 0.05, 0.08)
    prof = _surface_profile(outer, frame, th_grid, h_grid)
    # 每个方位从下往上第一个有值的高度 = 该方位的原表面底边；底边以下的空位不填
    th_c = np.r_[th_grid - 2 * np.pi, th_grid, th_grid + 2 * np.pi]
    prof3 = np.vstack([prof, prof, prof])

    def sample(t, hh):
        i = np.clip(np.searchsorted(th_c, t) - 1, 0, len(th_c) - 2)
        a = (t - th_c[i]) / (th_c[i + 1] - th_c[i])
        jf = (hh - h_grid[0]) / (h_grid[1] - h_grid[0])
        j = np.clip(np.floor(jf).astype(int), 0, len(h_grid) - 2)
        b = np.clip(jf - j, 0, 1)
        q = [prof3[i, j], prof3[i + 1, j], prof3[i, j + 1], prof3[i + 1, j + 1]]
        w = [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
        num = sum(np.where(np.isnan(qq), 0, qq) * ww for qq, ww in zip(q, w))
        den = sum(np.where(np.isnan(qq), 0, ww) for qq, ww in zip(q, w))
        return np.where(den > 0.3, num / np.maximum(den, 1e-9), np.nan)

    # 过渡带上端 hu：底边（或颈缘，取高的）以上 lift；底边和颈缘半径差大时再加高，让过渡斜率不陡于 ~45°
    lift = float(os.environ.get("PREP_SLIDE_LIFT", "0.6"))
    hu = np.maximum(hb, ht) + lift + np.clip(np.abs(rb - rt) - np.maximum(hb - ht, 0.0), 0.0, 1.5)
    hu = np.minimum(hu, hb + band - 0.2)
    ru = sample(theta, hu)
    dr = (sample(theta, hu + 0.25) - sample(theta, hu - 0.25)) / 0.5  # 原表面在 hu 处的 dr/dh
    ru = np.where(np.isnan(ru), r + (rt - rb), ru)
    dr = np.where(np.isnan(dr), 0.0, np.clip(dr, -3.0, 3.0))
    L = np.maximum(hu - ht, 0.3)
    x = np.clip((new_h - ht) / L, 0.0, 1.0)
    h00, h01, h11 = 2 * x**3 - 3 * x**2 + 1, -2 * x**3 + 3 * x**2, x**3 - x**2
    slope0 = (ru - rt) / L  # 颈缘端用弦斜率（不额外鼓 / 凹）
    h10 = x**3 - 2 * x**2 + x
    r_blend = h00 * rt + h01 * ru + h10 * slope0 * L + h11 * dr * L
    r_surf = sample(theta, new_h)
    in_blend = new_h < hu
    new_r = np.where(in_blend, r_blend, np.where(np.isnan(r_surf), r, r_surf))
    new_r = np.where(s >= 1.0, r, new_r)
    d = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    new = frame.center + (new_r * d[:, 0])[:, None] * frame.u + (new_r * d[:, 1])[:, None] * frame.v + new_h[:, None] * frame.up
    new[loop] = target + frame.radial(target) * thickness
    disp = new - old
    fixed = np.zeros(len(old), bool)
    fixed[loop] = True
    disp = _smooth_field(outer, disp, fixed | (s >= 1.0), iters=int(os.environ.get("PREP_SLIDE_SMOOTH", "8")))
    outer.vertices = old + disp
    outer.vertices[loop] = new[loop]


def _morph_outer(outer: trimesh.Trimesh, loop: np.ndarray, margin: np.ndarray, frame: _Frame, thickness: float, band: float = 2.5) -> None:
    """把外表面的底边移到颈缘线外 thickness mm 处，用按高度单调的重映射，保证不折叠。

    在每个方位 θ 上：供体底边高度 h_b(θ)、半径 r_b(θ)；目标是颈缘线的 h_m(θ)、r_m(θ) + thickness。
    底边以上 band mm 内的点，高度从 [h_b, h_b + band] 线性映射到 [h_m, h_b + band]，
    半径按同样的比例从“底边的偏移量”过渡到 0。按距离衰减直接拖动底边，会让底边上方的点
    比新底边还低，外表面在颈部向下折一下，钻进肩台。"""
    theta_b, r_b, h_b = frame.polar(outer.vertices[loop])
    order = np.argsort(theta_b)
    tb = np.concatenate([theta_b[order] - 2 * np.pi, theta_b[order], theta_b[order] + 2 * np.pi])

    def at(values: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.interp(theta, tb, np.tile(values[order], 3))

    target = _interp_loop(margin, frame, theta_b)
    _, r_t, h_t = frame.polar(target)
    r_t = r_t + thickness
    band = max(band, float((h_t - h_b).max()) + 1.5)

    old = np.asarray(outer.vertices, float).copy()
    theta, r, h = frame.polar(old)
    hb, rb, ht, rt = at(h_b, theta), at(r_b, theta), at(h_t, theta), at(r_t, theta)
    s = np.clip((h - hb) / band, 0.0, 1.0)  # 0 = 底边，1 = 不受影响
    new_h = np.where(s < 1.0, ht + s * (hb + band - ht), h)
    # 径向收口只在颈缘线以上 r_band（默认 1.5 mm）的穿龈轮廓带内完成，不再把整个 4–5 mm 牙冠高度的邻面往里吸凹
    import os
    r_band = float(os.environ.get("PREP_MORPH_RBAND", "1.5"))
    sr = np.clip((new_h - ht) / max(r_band, 0.3), 0.0, 1.0)
    wr = (1.0 - sr) ** 2 * (1.0 + 2.0 * sr)  # smoothstep: 颈缘 1 → r_band 处平滑归 0
    new_r = r + wr * (rt - rb)
    d = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    new = (
        frame.center
        + (new_r * d[:, 0])[:, None] * frame.u
        + (new_r * d[:, 1])[:, None] * frame.v
        + new_h[:, None] * frame.up
    )
    new[loop] = target + frame.radial(target) * thickness
    # 每个方位角单独算的位移在颈缘线陡升陡降处（邻面）相邻顶点差很多，颈部一圈被挤出尖棱（网页上看是侧面毛刺）：
    # 位移场在网格上平滑（底边固定在颈缘线上、带以外不动）。46 号示例：这一步的翻折 120 → 见 _smooth_field
    disp = new - old
    fixed = np.zeros(len(old), bool)
    fixed[loop] = True
    disp = _smooth_field(outer, disp, fixed | (s >= 1.0), iters=20)
    outer.vertices = old + disp
    outer.vertices[loop] = new[loop]


def _fix_winding_fast(mesh: trimesh.Trimesh) -> None:
    """统一三角形朝向（原地）：相邻两个面在公共边上的走向相同就是“不一致”；沿广度优先生成树传播要不要翻，每个连通块以第一个面为准。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    f = np.asarray(mesh.faces).copy()
    adj = mesh.face_adjacency
    if not len(adj):
        return
    e = mesh.face_adjacency_edges  # (A, 2) 公共边的两个顶点

    def forward(fi, a, b):  # 面 fi 里是否按 a → b 的方向走过这条边
        ff = f[fi]
        pos_a = np.argmax(ff == a[:, None], axis=1)
        return ff[np.arange(len(fi)), (pos_a + 1) % 3] == b

    same = forward(adj[:, 0], e[:, 0], e[:, 1]) == forward(adj[:, 1], e[:, 0], e[:, 1])  # 同向 = 不一致
    n = len(f)
    w = np.where(same, 2.0, 1.0)  # 边权编码“要不要翻”（2 = 翻），图本身只用来找生成树
    g = coo_matrix((np.r_[w, w], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(n, n)).tocsr()
    flip_pair = {}
    for (a, b), s in zip(adj.tolist(), same.tolist()):
        flip_pair[(a, b)] = flip_pair[(b, a)] = s
    flip = np.zeros(n, bool)
    _, lab = connected_components(g, directed=False)
    seen = np.zeros(n, bool)
    for root in np.unique(lab, return_index=True)[1]:
        order, pred = breadth_first_order(g, int(root), directed=False, return_predecessors=True)
        for x in order[1:]:
            p = pred[x]
            flip[x] = flip[p] ^ flip_pair[(int(p), int(x))]
        seen[order] = True
    f[flip] = f[flip][:, ::-1]
    mesh.faces = f


def _side_bulge(outer: trimesh.Trimesh, loop: np.ndarray, margin: np.ndarray, frame: _Frame, offsets) -> None:
    """侧面按相对高度（颈缘线 0 → 最高点 1）沿法向外加厚 offsets = (下, 中, 上) mm（三段中点 1/6、1/2、5/6 之间线性插值）。
    评分卡量到生成的牙冠侧面普遍比原牙瘦 0.2–0.35 mm（形状模型 + 扩散这条路）。只动侧面（法向和咬合方向夹角大），
    颈缘线 1.5 mm 内渐变到 0，位移在网格上平滑。"""
    off = np.asarray(offsets, float)
    if not np.any(off):
        return
    v = np.asarray(outer.vertices, float)
    theta, _, h = frame.polar(v)
    tm, _, hm_loop = frame.polar(margin)
    o = np.argsort(tm)
    hm = np.interp(theta, np.concatenate([tm[o] - 2 * np.pi, tm[o], tm[o] + 2 * np.pi]), np.tile(hm_loop[o], 3))
    top = float(np.percentile(h, 99.5))
    t = np.clip((h - hm) / np.maximum(top - hm, 1e-6), 0, 1)
    delta = np.interp(t, [1 / 6, 1 / 2, 5 / 6], off)
    n = outer.vertex_normals
    side = np.clip((0.75 - np.abs(n @ frame.up)) / 0.35, 0, 1)
    ramp = np.clip((_distance_to_loop(v, margin) - 0.3) / 1.2, 0, 1)
    disp = n * (delta * side * ramp)[:, None]
    fixed = np.zeros(len(v), bool)
    fixed[loop] = True
    outer.vertices = v + _smooth_field(outer, disp, fixed, iters=6)


def _smooth_field(mesh: trimesh.Trimesh, field: np.ndarray, fixed: np.ndarray, iters: int = 10) -> np.ndarray:
    """网格上平滑一个逐顶点的量（均匀拉普拉斯，fixed 的顶点保持原值）。"""
    e = mesh.edges_unique
    n = len(mesh.vertices)
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1).astype(float)
    f = np.asarray(field, float).copy()
    two_d = f.ndim == 1
    if two_d:
        f = f[:, None]
    keep = f[fixed].copy()
    for _ in range(iters):
        acc = np.empty_like(f)
        for k in range(f.shape[1]):
            acc[:, k] = np.bincount(e[:, 0], f[e[:, 1], k], n) + np.bincount(e[:, 1], f[e[:, 0], k], n)
        f = 0.5 * f + 0.5 * acc / deg[:, None]
        f[fixed] = keep
    return f[:, 0] if two_d else f


def _ring_max(mesh: trimesh.Trimesh, values: np.ndarray, rings: int = 2) -> np.ndarray:
    """逐顶点的量在邻近 rings 圈内取最大（灰度膨胀）。"""
    e = mesh.edges_unique
    v = np.asarray(values, float).copy()
    for _ in range(rings):
        m = v.copy()
        np.maximum.at(m, e[:, 0], v[e[:, 1]])
        np.maximum.at(m, e[:, 1], v[e[:, 0]])
        v = m
    return v


def _local_taubin(mesh: trimesh.Trimesh, movable: np.ndarray, rounds: int = 6, ring: int = 3, iters: int = 6, thr: float = 0.0) -> int:
    """皱褶处局部 Taubin 平滑（λ 0.5 / μ −0.53，不缩体积）：只动相邻面夹角大（法向点积 < thr，默认 > 90°）的地方周围几圈的可动顶点。
    切向摊平只能把翻过来的三角形摊开，挤皱的地方（法向来回翻但没翻过来）摊不平。原地修改，返回剩下的尖棱数。"""
    v = np.asarray(mesh.vertices, float).copy()
    f = np.asarray(mesh.faces)
    e = mesh.edges_unique
    n = len(v)
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1).astype(float)[:, None]
    left = 0
    for _ in range(rounds):
        m = trimesh.Trimesh(v, f, process=False)
        fn = m.face_normals
        adj = m.face_adjacency
        bad = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1) < thr
        left = int(bad.sum())
        if not left:
            break
        act = np.zeros(n, bool)
        act[f[adj[bad].ravel()].ravel()] = True
        for _ in range(ring):
            a2 = act.copy()
            a2[e[act[e[:, 0]], 1]] = True
            a2[e[act[e[:, 1]], 0]] = True
            act = a2
        act &= movable
        w = act[:, None].astype(float)
        for _ in range(iters):
            for s in (0.5, -0.53):
                acc = np.empty_like(v)
                for k in range(3):
                    acc[:, k] = np.bincount(e[:, 0], v[e[:, 1], k], n) + np.bincount(e[:, 1], v[e[:, 0], k], n)
                v = v + s * (acc / deg - v) * w
    mesh.vertices = v
    return left


def _unfold(mesh: trimesh.Trimesh, movable: np.ndarray, rounds: int = 15, ring: int = 4, inner: int = 10) -> int:
    """局部摊平翻折处（相邻面夹角 > 120°）：只动翻折处周围几圈的可动顶点，切向拉普拉斯（沿当前法向去掉法向分量，不改形状）。
    原地修改，返回剩下的翻折边数。"""
    v = np.asarray(mesh.vertices, float).copy()
    e = mesh.edges_unique
    n = len(v)
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1).astype(float)[:, None]
    left = 0
    for _ in range(rounds):
        m = trimesh.Trimesh(v, mesh.faces, process=False)
        fn = m.face_normals
        adj = m.face_adjacency
        bad = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1) < -0.5
        left = int(bad.sum())
        if not left:
            break
        act = np.zeros(n, bool)
        act[np.asarray(mesh.faces)[adj[bad].ravel()].ravel()] = True
        for _ in range(ring):
            a2 = act.copy()
            a2[e[act[e[:, 0]], 1]] = True
            a2[e[act[e[:, 1]], 0]] = True
            act = a2
        act &= movable
        w = act[:, None].astype(float)
        for _ in range(inner):
            nrm = trimesh.Trimesh(v, mesh.faces, process=False).vertex_normals
            acc = np.empty_like(v)
            for k in range(3):
                acc[:, k] = np.bincount(e[:, 0], v[e[:, 1], k], n) + np.bincount(e[:, 1], v[e[:, 0], k], n)
            lap = acc / deg - v
            v = v + 0.5 * (lap - (lap * nrm).sum(1, keepdims=True) * nrm) * w
    mesh.vertices = v
    return left


def _loft(a_idx: np.ndarray, a_ang: np.ndarray, b_idx: np.ndarray, b_ang: np.ndarray) -> np.ndarray:
    """两个按角度排好的闭合环之间的三角带（按角度交替推进）。"""
    faces = []
    i = j = 0
    na, nb = len(a_idx), len(b_idx)
    a_next = np.append(a_ang[1:], a_ang[0] + 2 * np.pi)
    b_next = np.append(b_ang[1:], b_ang[0] + 2 * np.pi)
    while i < na or j < nb:
        ai, bj = a_idx[i % na], b_idx[j % nb]
        if j >= nb or (i < na and a_next[i] <= b_next[j]):
            faces.append([ai, a_idx[(i + 1) % na], bj])
            i += 1
        else:
            faces.append([ai, b_idx[(j + 1) % nb], bj])
            j += 1
    return np.array(faces)


def _signed_thickness(points: np.ndarray, inner: trimesh.Trimesh, edge_margin: float = 0.3, return_normals: bool = False):
    """外表面点到组织面的有符号距离（组织面法向一侧为正）。

    最近点落在组织面开放边缘（颈缘）edge_margin 以内的点记为 +inf：那里用边缘三角形的法向判断内外不可靠，
    会被误判成“太薄”，最小厚度的迭代就把这些点一次次往外推（真实口扫上推出了 10 mm 以上）。"""
    from ..meshdist import _index

    points = np.asarray(points, float)
    n_all = len(points)
    t = np.full(n_all, np.inf)
    nrm = np.zeros((n_all, 3))
    nrm[:, 2] = 1.0
    # 离组织面明显很远、又在外侧的点一定够厚：只用三角形中心的 KD 树粗判，不求精确最近点（这一步原来占整颗牙冠 2/3 的时间，
    # 离得远的点精确求解时候选三角形很多）。在组织面里面的点（负厚度）不管多远都精确求
    idx = _index(inner)
    if len(idx["small"]):
        dc, ic = idx["tree"].query(points, k=1)
        tri0 = idx["small"][ic]
        sgn = np.einsum("ij,ij->i", points - idx["tris"][tri0].mean(axis=1), idx["normals"][tri0])
        exact = (dc - idx["r_max"] < 1.0) | (sgn < 0)  # 1 mm 以内（冠厚 0.5 的两倍）或在里面：精确
        t[~exact] = dc[~exact]
        nrm[~exact] = idx["normals"][tri0[~exact]]
    else:
        exact = np.ones(n_all, bool)
    if exact.any():
        cp, _, tri = closest_point(inner, points[exact])
        te = np.einsum("ij,ij->i", points[exact] - cp, inner.face_normals[tri])
        # 组织面开放边缘的 KD 树：组织面不变，算一次挂在缓存上（原来每次都重新找边界，占 10 秒以上）
        key = "dental_inner_edge_tree"
        if key not in inner._cache:
            loops = boundary_loops(inner)
            inner._cache[key] = cKDTree(inner.vertices[loops[0]]) if loops else None
        edge_tree = inner._cache[key]
        if edge_tree is not None:
            near_edge = edge_tree.query(cp)[0] < edge_margin
            te[near_edge] = np.inf
        t[exact] = te
        nrm[exact] = inner.face_normals[tri]
    return (t, nrm) if return_normals else t


def _occlusal_room(inner: trimesh.Trimesh, antagonist: trimesh.Trimesh, up: np.ndarray, min_area: float = 0.05) -> float | None:
    """冠内表面（预备体 + 粘接间隙）到对颌的最小空间（mm，三维真实距离；负数 = 数据里预备体已经和对颌重叠）。
    冠内表面按面积均匀采样，量每点到对颌的有符号距离，取“面积至少 min_area mm² 的那一小块”的值（去掉个别采样噪点，
    但不能用固定百分位：F5433 15 号预备体邻面留了一条没磨到的薄边，只占 0.19 mm²，第 0.5 百分位直接把它丢了，提示没报）。"""
    from ..crown_quality import signed_distance_to_surface

    n = 40_000
    pts = np.asarray(trimesh.sample.sample_surface(inner, n, seed=5)[0], float)
    d, _ = signed_distance_to_surface(pts, antagonist, cutoff=4.0)
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return None
    k = max(1, int(np.ceil(min_area / max(float(inner.area), 1e-6) * n)))
    return float(np.sort(d)[min(k, len(d) - 1)])


def generate_prep_crown(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    jaw: Jaw,
    fdi: int,
    margin: np.ndarray,
    up: np.ndarray,
    preferences: DesignPreferences | None = None,
    antagonist: trimesh.Trimesh | None = None,
    template_dir=None,
    gap_taper: float = 1.0,
    margin_thickness: float = 0.05,
    excluded_donors: set[int] | frozenset[int] = frozenset(),
    library=None,
    outer_generator=None,
) -> PrepCrown:
    prefs = preferences or DesignPreferences()
    # 颈缘线的点先吸附回网格表面：检测结果经过平滑，在凸棱处会稍微缩进牙体，
    # 人工编辑的点也可能略微离开表面；底边沿着离开表面的线走，牙冠就会切进肩台
    margin = closest_point(mesh, np.asarray(margin, dtype=float))[0]
    frame = _frame(margin, np.asarray(up, dtype=float))
    warnings: list[str] = []

    # 1. 冠内表面
    die = extract_die(mesh, margin, frame)
    if len(die.faces) < 20:
        raise ValueError(f"{fdi} 颈缘线以内几乎没有预备体表面，请检查颈缘线")
    inner_verts, blockout = make_intaglio(die, margin, frame, prefs.cement_gap, gap_taper, prefs.undercuts == "remove")
    inner = trimesh.Trimesh(inner_verts, die.faces, process=False)
    inner_loops = boundary_loops(inner)
    if not inner_loops:
        raise ValueError(f"{fdi} 的预备体表面没有开放边界")
    inner_loop = inner_loops[0]
    # 不拖动组织面：网格已经沿颈缘线切开，边界就在颈缘线上、也在原始牙面上。
    # （把组织面拉到颈缘线上会把附近的组织面拖到肩台下面，牙冠就穿进预备体了。）
    # 牙冠的实际颈缘 = 组织面边界（粘接间隙在这里为 0，与预备体表面重合）
    crown_margin = inner.vertices[inner_loop]

    # 2. 冠外表面：把预备体当作缺失牙生成
    without = np.where(labels == fdi, 0, labels)
    target = next((m for m in detect_missing(mesh, without, jaw, include_third_molars=True) if m.fdi == fdi), None)
    if target is None or (target.mesial is None and target.distal is None):
        raise ValueError(f"{fdi} 两侧都没有邻牙，无法确定牙冠方向和大小")
    ctx = GenerationContext(
        mesh=mesh, labels=without, jaw=jaw, antagonist=antagonist, excluded_donors=frozenset(excluded_donors)
    )
    generator = MirrorTemplateGenerator(template_dir=template_dir, preferences=prefs, library=library)
    outer_tooth = None
    if outer_generator is not None:  # 流程的生成器（形状模型 + 扩散补细节）：把预备体当缺失牙生成外形
        try:
            if getattr(outer_generator, "accepts_prep", False):  # 能看着颈缘线和预备体表面生成的形状模型
                cand = outer_generator.generate(ctx, target, margin=crown_margin, prep=die)
            elif getattr(outer_generator, "accepts_margin", False):  # 能看着颈缘线生成的（颈缘线条件扩散模型）
                cand = outer_generator.generate(ctx, target, margin=crown_margin)
            else:
                cand = outer_generator.generate(ctx, target)
            if len(boundary_loops(cand.crown)) == 1:
                outer_tooth = cand
            else:
                warnings.append(f"{fdi} 生成器的外表面边界不是一圈，改用镜像模板")
        except (LookupError, ValueError) as exc:
            warnings.append(f"{fdi} 生成器没能生成外表面（{exc}），改用镜像模板")
    if outer_tooth is None:
        outer_tooth = generator.generate(ctx, target, center=margin.mean(axis=0))
    outer = outer_tooth.crown.copy()
    outer_loops = boundary_loops(outer)
    if len(outer_loops) != 1:
        raise ValueError(f"外表面应只有一个开放边界，实际 {len(outer_loops)} 个")
    outer_loop = outer_loops[0]
    import os

    # 真实病例 30 例（完整流程、只比技师边缘以上）：slide 比 stretch 轮廓好 10 / 差 3、剖面好 12 / 差 2，但中位只好 0.003 mm；
    # 而 slide 在牙面上折出大量翻折（10531：重建前 >90° 尖棱 846 处、离颈缘 2–3 mm 几百处；stretch 186 处、几乎都在颈缘线上），
    # 体积重建清不干净（可打印 97% vs 100%）。默认仍用 stretch
    if os.environ.get("PREP_DUMP_STAGES"):
        os.makedirs(os.environ["PREP_DUMP_STAGES"], exist_ok=True)
        outer.export(os.path.join(os.environ["PREP_DUMP_STAGES"], "00_生成.ply"))
    if os.environ.get("PREP_MORPH", "stretch") == "slide":
        _morph_outer_slide(outer, outer_loop, crown_margin, frame, margin_thickness)
    else:
        _morph_outer(outer, outer_loop, crown_margin, frame, margin_thickness)

    # 侧面加厚（下 / 中 / 上，mm）：评分卡偶数号病人量到侧面比原牙瘦 0.13 / 0.20 / 0.23 mm，补回这么多；
    # 奇数号病人验证：瘦 0.17 / 0.20 / 0.25 → 0.07 / 0.09 / 0.16 mm，外形 RMSE 0.459 → 0.435
    side_off = [float(x) for x in os.environ.get("PREP_SIDE_OFFSET", "0.13,0.20,0.23").split(",")]
    if outer_tooth.info.get("voxel_skipped"):  # 16 / 26 体素路出错退回了扩散模型：形状差很多（真实病例轮廓 0.18 → 0.32 mm），要让人看到
        warnings.append(f"{fdi} 体素精修没用上（{str(outer_tooth.info['voxel_skipped'])[:80]}），外形用的是备用模型")
    # 体素模型 / 扩散生成模型这两条路侧面不瘦（体素评分卡 +0.0–0.5 mm；扩散 12-09 量到贴网格后侧面 +0.02 mm，
    # 再加厚就胖 0.2 mm、80% 的牙更差），不加
    src = str(outer_tooth.info.get("source", ""))
    if "voxel" not in src and "+flow:" not in src:
        _side_bulge(outer, outer_loop, crown_margin, frame, side_off)

    # 3. 邻接 + 最小厚度（颈缘线附近 gap_taper + 0.5 mm 内的顶点不动、不检查）
    dmarg = _distance_to_loop(outer.vertices, margin)
    far = dmarg > gap_taper + 0.5
    before = _signed_thickness(outer.vertices[far], inner) if far.any() else np.array([np.inf])
    neighbors = {f: tooth_mesh(mesh, without, f) for f in (target.mesial, target.distal) if f is not None}

    def enforce_thickness():
        # 只在第一轮查全部可动顶点；这一步里顶点只会往外推（只会变厚），所以后面几轮只复查一开始就离冠厚不到 0.3 mm 的顶点
        # （46 号示例一颗牙冠原来要查 45 次全部顶点，占一半时间）
        nv = len(outer.vertices)
        t0 = _signed_thickness(outer.vertices[far], inner)
        cand = np.zeros(nv, bool)
        cand[np.flatnonzero(far)[t0 < prefs.crown_thickness + 0.3]] = True
        if not cand.any():
            return
        first = True
        for _ in range(8):
            if first:
                t = t0[cand[far]]
                _, normals = _signed_thickness(outer.vertices[cand], inner, return_normals=True)
                first = False
            else:
                t, normals = _signed_thickness(outer.vertices[cand], inner, return_normals=True)
            # 每次最多外推一个冠厚；沿组织面在最近点处的法向推（一定让厚度增加）。
            # 用外表面自己的顶点法向不行：折叠、补洞处法向朝里，越推越薄，真实口扫上推出了 10 mm
            deficit = np.clip(prefs.crown_thickness - t, 0.0, prefs.crown_thickness)
            if deficit.max() <= 1e-4:
                break
            # 逐顶点各推各的会推出尖刺（侧面毛刺）：推的量先在周围 2 圈取最大、再平滑，推出来是一块平滑的鼓包
            push = np.zeros((nv, 3))
            push[cand] = normals * deficit[:, None]
            mag = np.zeros(nv)
            mag[cand] = deficit
            mag = _ring_max(outer, mag, 2)
            dirs = _smooth_field(outer, push, ~far, iters=10)
            dn = np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs = np.where(dn > 1e-9, dirs / np.maximum(dn, 1e-9), 0.0)
            amount = _smooth_field(outer, mag, ~far, iters=6)
            full = np.zeros(nv)
            full[cand] = deficit
            amount = np.maximum(amount, full)  # 平滑不能把该推的量抹小（评分卡上最小厚度掉到 0.07 mm）
            outer.vertices[far] = outer.vertices[far] + (dirs * amount[:, None])[far]
        # 平滑推法在个别地方方向会互相抵消（16 号示例最薄 −1.2 mm 推不出来），旁边被一起推的顶点也可能被推薄：
        # 全部可动顶点再查一次，还不够厚的按原来的办法逐点推，保证不比原来差
        nfold("  补厚-平滑推后")
        t_all = _signed_thickness(outer.vertices[far], inner)
        cand = np.zeros(nv, bool)
        cand[np.flatnonzero(far)[t_all < prefs.crown_thickness + 0.05]] = True
        if dbg:
            print(f"        逐点补: {int((t_all < prefs.crown_thickness - 1e-4).sum())} 个偏薄，最薄 {t_all.min():.3f}", flush=True)
        if not cand.any():
            return
        for _ in range(12):
            t, normals = _signed_thickness(outer.vertices[cand], inner, return_normals=True)
            deficit = np.clip(prefs.crown_thickness - t, 0.0, prefs.crown_thickness)
            if deficit.max() <= 1e-4:
                break
            outer.vertices[cand] = outer.vertices[cand] + normals * deficit[:, None]

    # 补冠厚、邻接都会在弯处挤出皱褶（46 号示例补冠厚一步 +150 处尖棱，邻面角上看得见）：每一步之后皱褶处局部 Taubin 平滑
    tidy = os.environ.get("PREP_TIDY", "taubin")

    def smooth_creases():
        if tidy == "taubin":
            _local_taubin(outer, far)
        elif tidy == "unfold":
            _unfold(outer, far)

    dbg = os.environ.get("PREP_DEBUG")

    def nfold(tag):  # PREP_DEBUG=1：打印每一步之后外表面的尖棱 / 翻折数和离颈缘的分布（找翻边是哪一步出来的）
        _sd = os.environ.get("PREP_DUMP_STAGES")
        if _sd:  # 调试：每一步之后的外表面存成 PLY（按顺序编号），找褶 / 自交是哪一步出来的
            os.makedirs(_sd, exist_ok=True)
            _k = len([f for f in os.listdir(_sd) if f.endswith(".ply")])
            outer.export(os.path.join(_sd, f"{_k:02d}_{tag.strip().replace(' ', '_')}.ply"))
        if dbg:
            fn = outer.face_normals
            adj = outer.face_adjacency
            dot = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1)
            dm_e = dmarg[outer.face_adjacency_edges[dot < 0]].mean(1)
            hist = np.histogram(dm_e, bins=[0, 0.5, 1.0, 1.5, 2.0, 3.0, 99])[0].tolist()
            print(f"      {tag:24s} >90° {int((dot < 0).sum()):4d}  >120° {int((dot < -0.5).sum()):4d}  离颈缘 0/.5/1/1.5/2/3: {hist}", flush=True)

    # 邻接推力在可动区边上渐变（离不动带 ramp_w mm 内从 0 平滑升到 1），不在交界处拉出台阶
    ramp_w = float(os.environ.get("PREP_CONTACT_RAMP", "1.0"))
    contact_ramp = None
    if ramp_w > 0:
        x = np.clip((dmarg - (gap_taper + 0.5)) / ramp_w, 0.0, 1.0)
        contact_ramp = x * x * (3 - 2 * x)
    # 前牙（12-05）：生成器给的外表面是干净的（0 处自交），褶 / 自交都是后面在网格上就地补冠厚、贴邻接（再加咬合磨）一步步推出来的
    # （3 颗难例：贴颈缘后自交 5–35 处，补厚 / 邻接 / 咬合后 14–132 处，壁厚 < 0.12 mm 的顶点 1–7%）。体积法出口重建按构造保冠厚、
    # 在距离场里做邻接，所以有显卡走体积法时前牙跳过这几步网格操作，外表面不再起褶，体素化不打隧道、不用加闭运算填平牙颈。
    # PREP_ANT_MESHADJ：full = 照旧；occl = 只留咬合磨；none = 全跳过
    try:
        import torch as _torch_a
        _vol_ok = _torch_a.cuda.is_available() and os.environ.get("PREP_REBUILD", "vol") == "vol"
    except ImportError:
        _vol_ok = False
    _ant_adj = os.environ.get("PREP_ANT_MESHADJ", "full") if (fdi % 10 <= 3 and _vol_ok) else "full"

    def _adj_contacts(*a, **k):
        if _ant_adj == "full":
            return adjust_contacts(*a, **k)
        return {}, []

    def _adj_occlusion(*a, **k):
        if _ant_adj in ("full", "occl"):
            return adjust_occlusion(*a, **k)
        return {}, []

    def _adj_thickness():
        if _ant_adj == "full":
            enforce_thickness()

    def _adj_smooth():
        if _ant_adj == "full":
            smooth_creases()

    nfold("补厚前")
    _adj_thickness()
    nfold("补厚1")
    _adj_smooth()
    nfold("平滑1")
    occlusion: dict = {}
    if antagonist is not None:
        occlusion, occlusion_warnings = _adj_occlusion(outer, antagonist, np.asarray(up, dtype=float), prefs.prep_occlusion_distance, far)
        warnings += [f"{fdi} {w}" for w in occlusion_warnings]
    # 邻接不做平滑：前磨牙邻面颈缘线高，接触点就在分界上方 1–2 mm，平滑会把推力抹掉（评分卡上邻接间隙变成 +0.2 mm）
    nfold("咬合1")
    contacts, contact_warnings = _adj_contacts(outer, neighbors, prefs.contacts_distance, far, ramp=contact_ramp, iterations=24)
    nfold("邻接1")
    _adj_smooth()
    nfold("平滑2")
    _adj_thickness()  # 退开邻牙、平滑时可能变薄，再补一次厚度
    nfold("补厚2")
    # 平滑会把邻接处刚推出来的小鼓包也抹掉（评分卡上近中没接触的牙 21% → 45%）：再调一次邻接
    contacts, contact_warnings = _adj_contacts(outer, neighbors, prefs.contacts_distance, far, ramp=contact_ramp, iterations=24)
    nfold("邻接2")
    _adj_smooth()
    nfold("平滑3")
    _adj_thickness()  # 第二次退开邻牙、平滑也可能变薄（评分卡上个别磨牙最薄 0.12 mm）
    nfold("补厚3")
    # 最后再贴一次邻接、之后不再平滑：上面的局部 Taubin 会把接触凸点抹掉一点（11-28 起邻接单测差 0.02–0.05 mm 过不了）。
    # 多数是往外贴；个别要往回缩时可能薄一点，后面的最薄检查会报出来。有显卡时体积法还会在距离场里再做一次邻接
    try:
        import torch as _torch0
        _cuda0 = _torch0.cuda.is_available()
    except ImportError:
        _cuda0 = False

    if os.environ.get("PREP_FINAL_CONTACT", "0" if _cuda0 else "1") == "1":
        contacts, contact_warnings = _adj_contacts(outer, neighbors, prefs.contacts_distance, far, ramp=contact_ramp, iterations=24)
        nfold("邻接3")
    if antagonist is not None:  # 邻接、补厚度都可能又顶到对颌：最后再磨一遍（只磨不抬），和缺失牙流程一样
        again, _ = _adj_occlusion(outer, antagonist, np.asarray(up, dtype=float), prefs.prep_occlusion_distance, far, lift=False)
        nfold("咬合2")
        occlusion["occlusal_clearance_mm"] = again.get("occlusal_clearance_mm")
        occlusion["occlusal_reduction_mm"] = round(occlusion.get("occlusal_reduction_mm", 0.0) + again.get("occlusal_reduction_mm", 0.0), 3)
    # 出口统一重建（见 rebuild.py）：前面每一步都在就地拉网格，难免折出翻边 / 薄翼；这里从最终外表面采点、在点上保证最小厚度、
    # 泊松重建、颈缘带缝回，输出的外表面天然没有翻折。还没调好（厚度量法在预备体尖角处不可靠，见 docs/HANDOFF.md），默认关，PREP_REBUILD=1 打开
    rebuild_info: dict = {}
    try:
        import torch as _torch
        _has_cuda = _torch.cuda.is_available()
    except ImportError:
        _has_cuda = False
    rb_mode = os.environ.get("PREP_REBUILD", "vol" if _has_cuda else "0")
    if rb_mode in ("1", "full", "vol"):
        from .rebuild import make_thickness, rebuild_full, rebuild_outer

        # 厚度用广义绕数定正负（原来的按最近三角形法向定，在预备体尖角处会错）
        thick = make_thickness(inner)
        lg = (lambda s: print(s, flush=True)) if dbg else None
        new_outer = None
        if rb_mode == "vol":  # 体积法：0.05 mm 体素三轴射线占据 + 按构造保厚度 + 流形等值面 + 精确颈缘连接
            from .volumetric import rebuild_volume

            new_outer, rebuild_info = rebuild_volume(
                outer, outer_loop, inner, inner_loop, frame,
                prefs.crown_thickness, margin, gap_taper + 0.5, margin_thickness=margin_thickness, log=lg,
                neighbors=neighbors, contact_target=prefs.contacts_distance, anterior=fdi % 10 <= 3,
                antagonist=antagonist, occl_clearance=prefs.prep_occlusion_distance,
            )
            cv = rebuild_info.get("contacts_vol")
            if new_outer is not None and cv:
                # 邻接在体积法里重新做过：报告和警告按最终牙冠量到的为准（之前那次调整的“未达到目标”作废）
                contacts = {int(k): v for k, v in cv.items()}
                # 只报“有缝”：距离场里已保证接触区越过邻牙不超过 0.03 mm；量出来更深的压进在颈缘线上（颈缘由预备体定、
                # 前磨牙牙颈部和邻牙挨得近，45 号示例 −0.49），不是邻接做错了，报出来会误导
                contact_warnings = [f"与 {k} 的邻接有 {v:.2f} mm 的缝（目标 {prefs.contacts_distance:.2f} mm）"
                                    for k, v in contacts.items() if v is not None and prefs.contacts_distance + 0.1 < v <= 3.0]
        elif rb_mode == "full":  # 方案 A：整面重建，颈缘靠拉链 / 切 + 吸
            new_outer, rebuild_info = rebuild_full(outer, outer_loop, frame.polar, np.asarray(frame.up, float), thick,
                                                   prefs.crown_thickness, margin, gap_taper + 0.5, log=lg)
        if new_outer is None and rb_mode != "vol":  # 方案 B（整面重建失败时的退路）：保留颈缘带、缝合
            first_fail = rebuild_info.get("fail")
            new_outer, rebuild_info = rebuild_outer(outer, inner, thick, prefs.crown_thickness, margin, gap_taper + 0.5, log=lg)
            if first_fail:
                rebuild_info["full_fail"] = first_fail
        if new_outer is not None:
            outer = new_outer
            outer_loop = boundary_loops(outer)[0]
            # 体积法里外表面底边与可打印检查均以实际颈缘 crown_margin（组织面边界）为准，far 保持同一口径
            dmarg = _distance_to_loop(outer.vertices, crown_margin if rb_mode == "vol" else margin)
            far = dmarg > gap_taper + 0.5
            nfold("重建后")
            if rb_mode == "vol" and os.environ.get("PREP_POST_CONTACT", "0") == "1" and neighbors:
                def _off_folds(m):
                    fn = m.face_normals
                    adj = m.face_adjacency
                    bad_e = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1) < -0.5
                    if not bad_e.any():
                        return 0
                    dm_e = dmarg[m.face_adjacency_edges[bad_e]].mean(1)
                    return int((dm_e > 0.3).sum())

                pr_w = max(ramp_w, 0.5)
                px = np.clip((dmarg - (gap_taper + 0.5)) / pr_w, 0.0, 1.0)
                post_ramp = px * px * (3 - 2 * px)
                base_folds = _off_folds(outer)
                new_contacts = {}
                new_cwarn = []
                for nfdi, nsurf in neighbors.items():
                    v_prev = outer.vertices.copy()
                    c_one, w_one = adjust_contacts(outer, {nfdi: nsurf}, prefs.contacts_distance, far, ramp=post_ramp, iterations=12)
                    disp = outer.vertices - v_prev
                    max_disp = float(np.linalg.norm(disp, axis=1).max()) if len(disp) else 0.0
                    if max_disp > 0.35:
                        outer.vertices = v_prev + disp * (0.35 / max_disp)
                    ok = False
                    for alpha in (1.0, 0.5):
                        if alpha < 1.0:
                            outer.vertices = v_prev + (outer.vertices - v_prev) * alpha
                        f_now = _off_folds(outer)
                        t_now = float(np.min(thick(outer.vertices[far])[0])) if far.any() else np.inf
                        if f_now <= base_folds and t_now >= prefs.crown_thickness - 0.02:
                            ok = True
                            base_folds = f_now
                            break
                    if not ok:
                        outer.vertices = v_prev
                    else:
                        new_contacts.update(c_one)
                        new_cwarn += w_one
                if new_contacts:
                    contacts.update(new_contacts)
                    contact_warnings = new_cwarn
                nfold("重建后邻接")
        else:
            warnings.append(f"{fdi} 出口重建失败（{rebuild_info.get('fail')}），用原网格")
        after = thick(outer.vertices[far])[0] if far.any() else np.array([np.inf])
    else:
        after = _signed_thickness(outer.vertices[far], inner) if far.any() else np.array([np.inf])
    if np.isfinite(after).any() and float(np.min(after)) < prefs.crown_thickness - 0.05:
        warnings.append(f"{fdi} 咬合空间不够：最薄处 {float(np.min(after)):.2f} mm，低于设定的 {prefs.crown_thickness:.2f} mm（预备体咬合面要多磨一些）")
    occl_room = None
    if antagonist is not None:
        try:
            occl_room = _occlusal_room(inner, antagonist, np.asarray(up, dtype=float))
        except Exception:  # noqa: BLE001 — 只是提示，量不出来不影响出冠
            occl_room = None
        need = prefs.crown_thickness + prefs.prep_occlusion_distance
        # 冠厚优先：磨得不够时冠不会变薄、而是顶到对颌，上面“最薄处”的提示报不出来，这里直接量预备体到对颌的空间
        if occl_room is not None and occl_room < need - 0.1 and not any("咬合空间不够" in w for w in warnings):
            warnings.append(f"{fdi} 预备体咬合面磨得不够：离对颌最近只有 {occl_room:.2f} mm，冠厚 {prefs.crown_thickness:.2f} + "
                            f"咬合间隙 {prefs.prep_occlusion_distance:.2f} 需要 {need:.2f} mm；牙冠保了厚度，会顶到对颌"
                            f"（建议预备体再磨约 {need - occl_room:.1f} mm，或上机后调咬合）")
    warnings += contact_warnings

    # 4. 缝合：外表面法向朝外，组织面翻转（实体的外法向在组织面上指向预备体）
    inner.invert()
    n_outer = len(outer.vertices)
    o_order, o_ang = _loop_by_angle(outer.vertices[outer_loop], frame)
    i_order, i_ang = _loop_by_angle(inner.vertices[inner_loop], frame)
    strip = _loft(outer_loop[o_order], o_ang, inner_loop[i_order] + n_outer, i_ang)
    crown = trimesh.Trimesh(
        np.vstack([outer.vertices, inner.vertices]),
        np.vstack([outer.faces, inner.faces + n_outer, strip]),
        process=False,
    )
    if not crown.is_winding_consistent:  # 不一致时才修；trimesh.repair.fix_normals 在 8 万个面上要 15 秒，这里用图的广度优先一次算完
        _fix_winding_fast(crown)
    if crown.volume < 0:
        crown.invert()
    if not crown.is_watertight:
        warnings.append(f"{fdi} 牙冠网格不封闭，请检查颈缘线")
    if blockout > 0.2:
        warnings.append(f"{fdi} 预备体有倒凹，组织面最多填补了 {blockout:.2f} mm")
    # 出口检查：能不能直接打印（封闭、朝向、翻边、碎块、最薄）
    from .rebuild import printable_report

    printable, bad = printable_report(crown, outer, crown_margin, float(np.min(after)) if np.isfinite(after).any() else np.inf,
                                      prefs.crown_thickness)
    if bad and rb_mode in ("1", "full", "vol"):
        warnings.append(f"{fdi} 可打印检查未通过：" + "、".join(bad))

    info = {
        "type": "prep_crown",
        "source": outer_tooth.info.get("source"),
        "voxel_skipped": outer_tooth.info.get("voxel_skipped"),
        "scale": outer_tooth.info.get("scale"),
        "cement_gap_mm": prefs.cement_gap,
        "min_thickness_before_mm": round(float(before.min()), 3),
        "min_thickness_mm": round(float(after.min()), 3),
        "blockout_max_mm": round(blockout, 3),
        "volume_mm3": round(float(crown.volume), 2),
        "margin_points": int(len(crown_margin)),
        "contacts_mm": {str(k): v for k, v in contacts.items()},
        "printable": printable,
        "rebuild": rebuild_info,
        **occlusion,
        "occlusal_room": occl_room,
    }
    return PrepCrown(fdi=fdi, mesh=crown, info=info, warnings=warnings, die=die)
