"""牙冠质量评分卡：一颗牙冠（天然牙或生成的）在邻接、咬合、形态三方面的量化指标。

只做测量，不做判断：及格线由天然牙在同一套指标上的分布给出（见 eval_crown.py）。所有距离的单位是 mm。

邻接（每侧邻牙一组，前缀 mesial_ / distal_）：
- gap：> 0 是牙冠表面到邻牙表面的最小距离（有缝）；< 0 是挤进邻牙的最大深度。天然牙和邻牙在口扫上连成一片，
  接触点就在两颗牙的分界线上，所以量出来接近 0；
- contact_area：离邻牙 0.1 mm 以内的牙冠表面积（mm²）。

咬合（给了对颌才有，前缀 occl_）：
- clearance：牙冠表面到对颌表面的最小有符号距离。> 0 没咬上，< 0 穿进了对颌；
- penetration_area：穿入对颌超过 0.05 mm 的牙冠表面积（mm²），生成的牙冠这一项应当接近 0；
- contact_area：离对颌 0.2 mm 以内的表面积（mm²）；paper_area：0.1 mm 以内的（“虚拟咬合纸”的印记面积）；
- contacts：接触区的个数（0.2 mm 以内的点按 0.6 mm 连成的簇）。

形态（不需要参考牙）：
- relief：咬合面的起伏，牙尖到窝沟的高度差（咬合面内圈高度的 95% 分位 − 5% 分位）；
- detail：咬合面的细节量，高度图减去它的平滑版本（σ = 0.8 mm）后的均方根。偏平滑的牙冠这一项低；
- height_vs_neighbors：牙冠最高处 − 两侧邻牙最高处的平均值，沿咬合方向；
- arch_offset：牙冠中心偏离两侧邻牙中心连线的水平距离（颊舌向错位）。

- cusps：牙尖个数；fossa_depth：牙尖顶到中央窝的深度（从咬合面高度图上自动找标志点，见 occlusal_landmarks）；

有参考牙（被去掉的真牙）时另外给出 eval_generation.compare 的形状误差，以及：
- ref_rmse、ref_hausdorff：参考牙表面到牙冠表面的距离的均方根、最大值；
- ref_cusp_err：真牙的每个牙尖到最近的生成牙尖的距离（平均）；ref_cusp_count_diff：牙尖数之差（生成 − 真牙）；
- ref_fossa_err：中央窝位置的偏差。
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from trimesh.grouping import group_rows

from .generation.contacts import signed_distance_to_surface
from .margin.cervical import boundary_loops
from .meshdist import closest_point

CONTACT_MM = 0.1  # 邻接：这么近算接触
OCCL_CONTACT_MM = 0.2  # 咬合：这么近算接触（口扫的咬合配准本身有 0.1 mm 量级的误差）
PENETRATION_MM = 0.05
PAPER_MM = 0.1  # “虚拟咬合纸”：离对颌 100 μm 以内算咬合印记（柴笑寒等 2026 的做法）


def _sample(mesh: trimesh.Trimesh, n: int = 12000) -> np.ndarray:
    return np.asarray(trimesh.sample.sample_surface(mesh, n, seed=0)[0])


def _crop(surface: trimesh.Trimesh, points: np.ndarray, reach: float) -> trimesh.Trimesh | None:
    """只留 surface 上离 points 的包围盒 reach 以内的三角形（对颌是整个颌，只有牙冠对面那一小片有用）。"""
    lo, hi = points.min(axis=0) - reach, points.max(axis=0) + reach
    v = np.asarray(surface.vertices)
    inside = np.all((v >= lo) & (v <= hi), axis=1)
    faces = np.asarray(surface.faces)
    keep = inside[faces].all(axis=1)
    if keep.sum() < 10:
        return None
    return surface.submesh([np.flatnonzero(keep)], append=True, repair=False)


def _surface_dist(points: np.ndarray, other: np.ndarray, neighbor: trimesh.Trimesh) -> np.ndarray:
    dist = cKDTree(other).query(points)[0]
    close = np.flatnonzero(dist <= 1.0)  # 靠近邻牙的点换成到三角面的精确距离（到采样点的距离有 0.1 mm 量级的下限）
    if len(close):
        dist[close] = closest_point(neighbor, points[close])[1]
    return dist


def proximal(points: np.ndarray, area: float, neighbor: trimesh.Trimesh, up: np.ndarray, band: float = 4.5, cell: float = 0.25,
             exact: bool = True, mesh: trimesh.Trimesh | None = None, margin_band: float = 0.3) -> dict:
    """只看牙冠上部（最高处往下 band 以内）：邻接点都在这一段里，封闭的生成牙冠在牙龈下的底座不算。

    有缝时 gap = 两个表面的最小距离。挤进邻牙的深度不能靠“在邻牙表面的哪一侧”来判断：邻牙是按标签切出来的开放曲面，
    边界就在邻接点旁边，内外判断在那里不可靠（试过，会把贴得很好的牙冠判成穿入 1 mm 以上）。这里沿近远中方向
    逐条线比较：同一条线上，牙冠朝邻牙一侧的表面越过了邻牙朝牙冠一侧的表面多少。

    给了 mesh（牙冠网格）时 gap 和压进深度另外在确定的点上量：网格的全部顶点 + 三角形中心，缝再加上邻牙顶点到牙冠三角面的距离。
    随机采样在接触点附近会抖：16 号示例同一个牙冠只换采样种子，对 17 量出 0.019–0.038，表面间实际最近 0.008；
    对 15 在 0 和压进 0.05 之间跳。contact_area 仍按均匀采样的 points 算（要按面积加权）。

    mesh 是开口的（预备体牙冠在颈缘处开口）时，压进深度不算颈缘线 margin_band 以内的点：颈缘线由预备体定，
    设计改不了它，邻牙分割在牙龈处又常和它叠在一起（45 号示例对 44：最深的点就在颈缘线上，−0.35）。缝照常算这些点
    （前磨牙接触点本来就靠近颈缘）。"""
    up = up / np.linalg.norm(up)
    n_all = len(points)
    floor = np.percentile(points @ up, 98) - band
    points = points[points @ up >= floor]
    area = area * len(points) / n_all
    other = _sample(neighbor, 12000)
    dist = _surface_dist(points, other, neighbor)
    contact_area = float((dist <= CONTACT_MM).mean() * area)
    dpts = points  # 量压进深度用的点
    if mesh is not None and len(mesh.faces):
        dp = np.vstack([np.asarray(mesh.vertices, float), np.asarray(mesh.triangles_center, float)])
        # 原来的采样点也留着：粗网格（扫描的天然牙）上压进可能落在大三角形中间；细网格上确定的点已经足够密，采样点改不了结果
        points = np.vstack([dp[dp @ up >= floor], points])
        dist = _surface_dist(points, other, neighbor)
        dpts = points
        e = mesh.edges_sorted
        rim = np.unique(e[group_rows(e, require_count=1)])
        if len(rim):
            dpts = points[cKDTree(np.asarray(mesh.vertices)[rim]).query(points)[0] > margin_band]
    axis = other.mean(axis=0) - points.mean(axis=0)
    axis -= (axis @ up) * up
    axis /= np.linalg.norm(axis)
    side = np.cross(up, axis)
    lo_h, lo_t = points @ up, points @ side
    h0, t0 = lo_h.min(), lo_t.min()
    shape = (int((lo_h.max() - h0) / cell) + 1, int((lo_t.max() - t0) / cell) + 1)

    def cells(p):
        ih, it = np.floor((p @ up - h0) / cell).astype(int), np.floor((p @ side - t0) / cell).astype(int)
        ok = (ih >= 0) & (ih < shape[0]) & (it >= 0) & (it < shape[1])
        return ih[ok], it[ok], (p @ axis)[ok]

    far = np.full(shape, -np.inf)  # 牙冠在每条线上朝邻牙一侧的表面
    ih, it, sc = cells(dpts)
    np.maximum.at(far, (ih, it), sc)
    near = np.full(shape, np.inf)  # 邻牙在每条线上朝牙冠一侧的表面（只算在牙冠中心外侧的点）
    ih, it, sn = cells(other)
    beyond = sn > float(np.median(points @ axis))
    np.minimum.at(near, (ih[beyond], it[beyond]), sn[beyond])
    both = np.isfinite(far) & np.isfinite(near)
    depth = float((far - near)[both].max()) if both.any() else 0.0
    if depth > 0.03 and exact:
        depth = _exact_line_depth(dpts, neighbor, axis, up, side, h0, t0, shape, cell, near, float(np.median(points @ axis)))
    if depth > 0.03:
        return {"gap": -depth, "contact_area": contact_area}
    gap = float(dist.min())
    if mesh is not None and len(mesh.faces):
        # 邻牙三角面比牙冠粗，最近点常落在邻牙的顶点 / 边界上，从邻牙那边也量一次
        nv = np.asarray(neighbor.vertices, float)
        nv = nv[(nv @ up >= floor) & (cKDTree(points).query(nv)[0] <= gap + 0.1)]
        if len(nv):
            gap = min(gap, float(closest_point(mesh, nv)[1].min()))
    return {"gap": gap, "contact_area": contact_area}


def _exact_line_depth(points, neighbor, axis, up, side, h0, t0, shape, cell, near, med, max_rays: int = 6000) -> float:
    """逐格比较在斜着贴的接触面上会误报压进：同一格（0.25 mm）里牙冠朝邻牙最靠前的点和邻牙朝牙冠最靠后的点横向错开，
    斜面上沿接触方向就差 0.25·tanθ（46 号示例对 45：格子里 −0.12，实际表面还隔着 0.016 mm）。这里只复核格子里报压进的那些牙冠点：
    从每个点沿接触方向打一条线，量邻牙朝牙冠一侧的表面在这同一条线上的位置（精确到三角面），压进 = 点越过它多少。
    线从邻牙边上擦过、没打中邻牙的（开放曲面的边界外）不算压进，和原来“边界附近不可靠”的处理一致。"""
    ih = np.clip(np.floor((points @ up - h0) / cell).astype(int), 0, shape[0] - 1)
    it = np.clip(np.floor((points @ side - t0) / cell).astype(int), 0, shape[1] - 1)
    s = points @ axis
    over = s - near[ih, it]
    cand = np.flatnonzero(np.isfinite(over) & (over > 0.03))
    if not len(cand):
        return 0.0
    if len(cand) > max_rays:
        cand = cand[np.argsort(-over[cand])[:max_rays]]
    p = points[cand]
    origins = p + (med - s[cand])[:, None] * axis[None]  # 线从牙冠中心那一侧（和逐格比较里“邻牙只算中心外侧”同一个起点）往邻牙打
    dirs = np.repeat(axis[None], len(p), axis=0)
    from trimesh.ray.ray_triangle import RayMeshIntersector

    loc, ray_i, _ = RayMeshIntersector(neighbor).intersects_location(origins, dirs, multiple_hits=True)
    if not len(loc):
        return 0.0
    s_hit = loc @ axis
    ok = s_hit > med
    first = np.full(len(p), np.inf)
    np.minimum.at(first, ray_i[ok], s_hit[ok])
    d = s[cand] - first
    d = d[np.isfinite(d)]
    return float(max(d.max(), 0.0)) if len(d) else 0.0


def occlusion(points: np.ndarray, area: float, antagonist: trimesh.Trimesh) -> dict:
    near = _crop(antagonist, points, 4.0)
    if near is None:
        return {"clearance": None, "penetration_area": 0.0, "contact_area": 0.0, "contacts": 0}
    d, _ = signed_distance_to_surface(points, near, cutoff=3.0)
    ok = np.isfinite(d)
    if not ok.any():
        return {"clearance": None, "penetration_area": 0.0, "contact_area": 0.0, "contacts": 0}
    touching = ok & (d <= OCCL_CONTACT_MM)
    n_contacts = 0
    if touching.sum() >= 3:
        p = points[touching]
        pairs = cKDTree(p).query_pairs(0.6, output_type="ndarray")
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
        _, comp = connected_components(graph, directed=False)
        n_contacts = int((np.bincount(comp) >= 3).sum())
    return {
        "clearance": float(d[ok].min()),
        "penetration_area": float((ok & (d < -PENETRATION_MM)).mean() * area),
        "contact_area": float(touching.mean() * area),
        "paper_area": float((ok & (d <= PAPER_MM)).mean() * area),
        "contacts": n_contacts,
    }


def _frame(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    up = up / np.linalg.norm(up)
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.3:
        a = np.cross(up, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    return a, np.cross(up, a)


def occlusal_table(points: np.ndarray, up: np.ndarray, cell: float = 0.2, inset: float = 1.5, sigma: float = 0.8, depth: float = 4.0) -> dict:
    """咬合面的起伏和细节量。把牙冠上部（最高处往下 depth 以内，大致到外形高点）沿咬合方向投影成高度图（每格取最高点），
    只看离轮廓 inset 以内的内圈。只取上部是因为封闭的生成牙冠带着牙龈下的底座，天然牙没有，整颗投影两者的轮廓不可比。"""
    a, b = _frame(up)
    points = points[points @ up >= np.percentile(points @ up, 98) - depth]
    x, y, h = points @ a, points @ b, points @ up
    ix = np.floor((x - x.min()) / cell).astype(int)
    iy = np.floor((y - y.min()) / cell).astype(int)
    grid = np.full((ix.max() + 1, iy.max() + 1), -np.inf)
    np.maximum.at(grid, (ix, iy), h)
    filled = np.isfinite(grid)
    filled = ndimage.binary_closing(filled, iterations=2)
    inner = ndimage.distance_transform_edt(filled) * cell >= inset
    valid = inner & np.isfinite(grid)
    if valid.sum() < 30:
        return {"relief": None, "detail": None}
    z = np.where(valid, grid, 0.0)
    weight = ndimage.gaussian_filter(valid.astype(float), sigma / cell)
    smooth = ndimage.gaussian_filter(z, sigma / cell) / np.maximum(weight, 1e-6)
    heights = grid[valid]
    return {
        "relief": float(np.percentile(heights, 95) - np.percentile(heights, 5)),
        "detail": float(np.sqrt(np.mean((grid[valid] - smooth[valid]) ** 2))),
    }


def occlusal_landmarks(points: np.ndarray, up: np.ndarray, cell: float = 0.2, sigma: float = 0.4, depth: float = 4.0,
                       window: float = 1.8, prominence: float = 0.25) -> dict:
    """咬合面上的解剖标志点，从高度图上自动找（不需要标注）：
    - cusps：牙尖顶，平滑后的高度图上的局部最高点（window 范围内最高、比咬合面内圈的中位高度高出 prominence 以上、离轮廓 0.6 mm 以上）；
    - fossa：中央窝，离轮廓 2 mm 以上的内圈里最低的点；
    - fossa_depth：牙尖顶的平均高度 − 中央窝的高度（牙尖到窝有多深）。
    返回三维坐标。牙尖数和窝的深度不需要参考牙；有参考牙时比较两者标志点的位置（见 score_crown 的 ref_cusp_err、ref_fossa_err）。"""
    up = up / np.linalg.norm(up)
    a, b = _frame(up)
    points = points[points @ up >= np.percentile(points @ up, 98) - depth]
    x, y, h = points @ a, points @ b, points @ up
    x0, y0 = x.min(), y.min()
    ix = np.floor((x - x0) / cell).astype(int)
    iy = np.floor((y - y0) / cell).astype(int)
    grid = np.full((ix.max() + 1, iy.max() + 1), -np.inf)
    np.maximum.at(grid, (ix, iy), h)
    have = np.isfinite(grid)
    edge = ndimage.distance_transform_edt(ndimage.binary_closing(have, iterations=2)) * cell
    out = {"cusps": np.zeros((0, 3)), "fossa": None, "fossa_depth": None}
    if (have & (edge >= 2.0)).sum() < 10:
        return out
    weight = ndimage.gaussian_filter(have.astype(float), sigma / cell)
    smooth = ndimage.gaussian_filter(np.where(have, grid, 0.0), sigma / cell) / np.maximum(weight, 1e-6)
    smooth[~have] = -np.inf

    def position(i, j):
        return a * (x0 + (i + 0.5) * cell) + b * (y0 + (j + 0.5) * cell) + up * smooth[i, j]

    size = int(round(window / cell)) | 1
    inner = have & (edge >= 2.0)
    base = float(np.median(smooth[have & (edge >= 1.0)]))
    peak = have & (edge >= 0.6) & (smooth == ndimage.maximum_filter(smooth, size=size)) & (smooth >= base + prominence)
    out["cusps"] = np.array([position(i, j) for i, j in zip(*np.nonzero(peak))]).reshape(-1, 3)
    low = np.where(inner, smooth, np.inf)
    i, j = np.unravel_index(np.argmin(low), low.shape)
    out["fossa"] = position(i, j)
    if len(out["cusps"]):
        out["fossa_depth"] = float((out["cusps"] @ up).mean() - smooth[i, j])
    return out


def _top(points: np.ndarray, up: np.ndarray) -> float:
    return float(np.percentile(points @ up, 98))


def placement(points: np.ndarray, neighbor_points: list[np.ndarray], up: np.ndarray) -> dict:
    out = {"height_vs_neighbors": None, "arch_offset": None}
    if not neighbor_points:
        return out
    out["height_vs_neighbors"] = _top(points, up) - float(np.mean([_top(p, up) for p in neighbor_points]))
    if len(neighbor_points) == 2:
        up = up / np.linalg.norm(up)

        def flat(p):  # 牙冠上半部分的水平中心
            top = p[p @ up > np.percentile(p @ up, 50)]
            c = top.mean(axis=0)
            return c - (c @ up) * up

        c, n1, n2 = flat(points), flat(neighbor_points[0]), flat(neighbor_points[1])
        axis = (n2 - n1) / np.linalg.norm(n2 - n1)
        rel = c - n1
        out["arch_offset"] = float(np.linalg.norm(rel - (rel @ axis) * axis))
    return out



# 固定口径：按“离真牙最高点多少毫米”分段算误差。颈缘线以上能比的高度随预备体模拟变（旧模拟约 5.8 mm、校准模拟约 7.7 mm），
# 整体 RMSE 有一部分是尺子变了；分段后每段在不同模拟下比的是同一块真牙
REF_BANDS = ((0.0, 2.0), (2.0, 4.0), (4.0, 5.5))


def ref_bands(crown: trimesh.Trimesh, reference: trimesh.Trimesh, up: np.ndarray, n: int = 12000) -> dict:
    axis = np.asarray(up, float) / np.linalg.norm(up)
    pts = _sample(reference, n)
    depth = float((pts @ axis).max()) - pts @ axis
    d = closest_point(crown, pts)[1]
    out = {}
    for lo, hi in REF_BANDS:
        m = (depth >= lo) & (depth < hi)
        key = f"ref_rmse_{lo:g}_{hi:g}".replace(".", "p")
        out[key] = float(np.sqrt(np.mean(d[m] ** 2))) if m.sum() > 50 else None
    m = depth < REF_BANDS[-1][1]
    out["ref_rmse_fixed"] = float(np.sqrt(np.mean(d[m] ** 2))) if m.sum() > 50 else None
    return out


def score_crown(
    crown: trimesh.Trimesh,
    up: np.ndarray,
    mesial: trimesh.Trimesh | None = None,
    distal: trimesh.Trimesh | None = None,
    antagonist: trimesh.Trimesh | None = None,
    reference: trimesh.Trimesh | None = None,
    *,
    proximal_audit: bool = False,
) -> dict:
    """crown：牙冠（开放的牙冠面或封闭实体都可以）；up：咬合方向（指向对颌）。返回一行指标，缺的项为 None。"""
    points = _sample(crown)
    area = float(crown.area)
    row: dict = {"watertight": bool(crown.is_watertight)}
    neighbor_points = []
    for side, neighbor in (("mesial", mesial), ("distal", distal)):
        if neighbor is None or len(neighbor.faces) == 0:
            continue
        proximal_score = proximal(points, area, neighbor, up, mesh=crown)
        row.update({f"{side}_{k}": v for k, v in proximal_score.items()})
        if proximal_audit:
            from .proximal_audit import audit_proximal

            axis = up / np.linalg.norm(up)
            floor = float(np.percentile(points @ axis, 98)) - 4.5
            review = audit_proximal(crown, neighbor, axis, floor, proximal_score["gap"])
            row.update({f"{side}_{k}": v for k, v in review.items()})
        neighbor_points.append(_sample(neighbor, 4000))
    if antagonist is not None:
        row.update({f"occl_{k}": v for k, v in occlusion(points, area, antagonist).items()})
    # 高度图每格取最高点，点少了会抖（斜面上一格内高度就差 0.2 mm），封闭的生成牙冠还有一半的点落在底座上；
    # 这里单独密采样，保证天然牙和生成牙冠每格都有几十个点，细节量才可比
    dense = _sample(crown, 200000)
    row.update(occlusal_table(dense, up))
    marks = occlusal_landmarks(dense, up)
    row.update({"cusps": len(marks["cusps"]), "fossa_depth": marks["fossa_depth"]})
    row.update(placement(points, neighbor_points, up))
    if reference is not None:
        from .eval_generation import compare

        row.update({f"ref_{k}": v for k, v in compare(crown, reference, up).items()})
        # 参考牙表面每个点到牙冠表面的距离（只算这个方向：封闭的生成牙冠多一个底座，参考牙没有对应的部分）。
        # RMSE、Hausdorff 是文献里常用的两项（柴笑寒等 2026、DentalGEN），口径和它们不完全一样，只用来看量级
        d = closest_point(crown, _sample(reference, 8000))[1]
        row.update({"ref_rmse": float(np.sqrt(np.mean(d**2))), "ref_hausdorff": float(d.max())})
        row.update(ref_bands(crown, reference, up))
        # 标志点：真牙的每个牙尖到最近的生成牙尖有多远；牙尖数差多少；中央窝差多远
        real = occlusal_landmarks(_sample(reference, 200000), up)
        row["ref_cusp_count_diff"] = len(marks["cusps"]) - len(real["cusps"])
        row["ref_cusp_err"] = (float(cKDTree(marks["cusps"]).query(real["cusps"])[0].mean())
                               if len(marks["cusps"]) and len(real["cusps"]) else None)
        row["ref_fossa_err"] = (float(np.linalg.norm(marks["fossa"] - real["fossa"]))
                                if marks["fossa"] is not None and real["fossa"] is not None else None)
    return row


# 各牙位天然牙冠近远中宽（mm，教科书均值）。评分卡的“真牙”来自分割，两颗牙被分成一颗时近远中宽会翻倍，
# 拿它当真值会让分数失真（F5433 15 号：14.5 mm）。超出正常的 0.6–1.6 倍就标为可疑、不进平均。
MD_WIDTH = {1: 8.5, 2: 6.5, 3: 7.5, 4: 7.0, 5: 6.8, 6: 10.5, 7: 9.5, 8: 8.5}
MD_WIDTH_LOWER = {1: 5.0, 2: 5.5, 3: 7.0, 4: 7.0, 5: 7.0, 6: 11.0, 7: 10.5, 8: 10.0}


def reference_suspect(fdi: int, reference, up, mesial=None, distal=None, lo: float = 0.6, hi: float = 1.6) -> dict:
    """真牙（分割得到）的近远中宽是否在该牙位正常范围内。近远中方向取两侧邻牙中心连线（去掉咬合方向分量）。
    返回 {"ref_md_mm", "ref_md_ratio", "ref_suspect"}；邻牙都没有时只按最长水平轴量。"""
    v = np.asarray(reference.vertices if hasattr(reference, "vertices") else reference, float)
    u = np.asarray(up, float)
    u = u / np.linalg.norm(u)
    c = v.mean(0)
    cs = [np.asarray(m.vertices if hasattr(m, "vertices") else m, float).mean(0) for m in (mesial, distal) if m is not None]
    if len(cs) == 2:
        md = cs[1] - cs[0]
    elif len(cs) == 1:
        md = cs[0] - c
    else:
        h = (v - c) - np.outer((v - c) @ u, u)
        md = np.linalg.eigh(h.T @ h)[1][:, -1]
    md = md - (md @ u) * u
    md = md / np.linalg.norm(md)
    w = float(np.ptp(v @ md))
    table = MD_WIDTH if int(fdi) // 10 in (1, 2, 5, 6) else MD_WIDTH_LOWER
    ratio = w / table.get(int(fdi) % 10, 8.0)
    return {"ref_md_mm": round(w, 2), "ref_md_ratio": round(ratio, 2), "ref_suspect": bool(ratio > hi or ratio < lo)}
