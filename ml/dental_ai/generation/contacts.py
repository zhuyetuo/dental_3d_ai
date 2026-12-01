"""邻接面调整：让生成的牙冠与近、远中邻牙的距离等于设计参数里的邻接距离。

对每颗邻牙迭代：
1. 牙冠表面每个可动顶点到邻牙表面的有符号距离（沿邻牙表面法向，邻牙外为正、穿入为负）；
2. 取最小值 d_min 和对应的接触点 c；与目标的差 Δ = d_min − target；
3. 牙冠靠邻牙这一侧沿“朝向邻牙”的方向整体拉长 / 缩回 Δ（Δ > 0 时靠近，< 0 时退开），权重沿这个方向单调、横向高斯衰减；
4. 直到 |Δ| 足够小。

颈缘、底边附近的顶点不动（由调用方通过 movable 指定），所以不会破坏和底面、组织面的缝合。
"""

from __future__ import annotations

import os

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..margin.cervical import boundary_loops
from ..meshdist import closest_point


def _surface_trees(surface: trimesh.Trimesh):
    """曲面顶点的 KD 树、开放边缘（折线加密后）的 KD 树。挂在 trimesh 的缓存上：咬合、邻接调整对同一个曲面要查几十次，
    每次都重建要占一小半时间。"""
    cache = surface._cache
    key = "dental_signed_distance_trees"
    if key in cache:
        return cache[key]
    edge_tree = None
    loops = boundary_loops(surface)
    if loops:
        # 边界折线加密，近似“到边界线段”的距离
        a = np.concatenate([surface.vertices[loop] for loop in loops])
        b = np.concatenate([surface.vertices[np.roll(loop, -1)] for loop in loops])
        edge_tree = cKDTree(np.concatenate([a + (b - a) * t for t in np.linspace(0, 1, 8, endpoint=False)]))
    trees = (cKDTree(surface.vertices), edge_tree)
    cache[key] = trees
    return trees


def signed_distance_to_surface(
    points: np.ndarray, surface: trimesh.Trimesh, edge_margin: float = 0.03, cutoff: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """到开放曲面（邻牙牙冠）的有符号距离（沿最近三角形法向，法向一侧为正）。返回 (距离, 最近三角形的法向)。

    最近点就落在曲面开放边缘上（edge_margin 以内）的点记为 +inf：这些点在曲面“范围之外”
    （如邻牙牙颈线以下、牙龈高度上的点），用边缘三角形的法向判断内外不可靠，会被误判为穿入。
    只排除最近点“在边上”的点，不排除最近点“靠近边”的点：真实口扫的邻牙标签边界在邻面处
    一直升到接触点，接触区就挨着开放边缘，排除范围大了（以前是 0.5 mm）就找不到接触。

    离邻牙顶点超过 cutoff 的点不算精确距离，直接用到最近顶点的距离（正数，法向记为 0）：
    真实口扫的牙冠有上万个顶点，全部求最近三角形要十几秒，而邻接只关心靠近邻牙的那一小片。"""
    vertex_tree, edge_tree = _surface_trees(surface)
    d = vertex_tree.query(points)[0]
    normals = np.zeros_like(points, dtype=float)
    near = np.nonzero(d <= cutoff)[0]
    if len(near):
        # 法向取“并列最近的几个三角形的法向之和”：最近点落在棱上时，只取一个三角形的法向，正负会随选中哪一个而变
        cp, _, tri, normals[near] = closest_point(surface, points[near], return_normal=True)
        # 大小用到最近点的真实距离，法向只决定正负。最近点落在棱或边上时，点到最近点的连线并不沿法向，
        # 只取法向分量会把“隔着 0.9 mm、在侧面”的点算成“只差 0.03 mm”
        offset = points[near] - cp
        along = np.einsum("ij,ij->i", offset, normals[near])
        sign = np.where(along < 0, -1.0, 1.0)
        length = np.linalg.norm(offset, axis=1)
        d[near] = sign * length
        # 返回的方向也改成“最近点 → 点”的方向（穿入时取反），和距离一致；点正对着三角形时它就是法向。
        # 邻接调整沿这个方向移动顶点：最近点在棱上时沿法向移动并不会靠近邻牙
        ok = length > 1e-9
        normals[near[ok]] = offset[ok] / length[ok, None] * sign[ok, None]
        if edge_tree is not None and edge_margin > 0:
            on_edge = edge_tree.query(cp)[0] < edge_margin
            d[near[on_edge]] = np.inf
    return d, normals


class _Overlap:
    """核对“穿入邻牙”是不是真的：沿牙冠 → 邻牙的方向逐条线看，顶点有没有越过邻牙朝向牙冠一侧的表面。

    真实口扫上邻牙是按标签切出来的开放曲面，边界就在邻接点旁边。牙冠上靠近这条边界的顶点，最近的三角形常常是
    邻牙侧壁的背面，按法向算出来是“穿入零点几毫米”，其实还隔着一条缝（Bite2Text 上量到过：报告 −0.03 mm 已到位，
    实际还差 0.9 mm）。越过了才算穿入；没越过的按“在外面”处理，距离取绝对值。"""

    def __init__(self, crown_points: np.ndarray, surface: trimesh.Trimesh, cell: float = 0.3):
        other = np.asarray(trimesh.sample.sample_surface(surface, 15000, seed=0)[0])
        axis = other.mean(axis=0) - crown_points.mean(axis=0)
        self.axis = axis / np.linalg.norm(axis)
        a = np.cross(self.axis, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) < 0.3:
            a = np.cross(self.axis, [0.0, 1.0, 0.0])
        self.a = a / np.linalg.norm(a)
        self.b = np.cross(self.axis, self.a)
        self.cell = cell
        s = other @ self.axis
        beyond = s > float(np.median(crown_points @ self.axis))  # 只要邻牙在牙冠中心外侧的那些点
        self.near: dict[tuple[int, int], float] = {}
        for key, value in zip(self._cells(other[beyond]), s[beyond]):
            if value < self.near.get(key, np.inf):
                self.near[key] = float(value)

    def _cells(self, points: np.ndarray) -> list[tuple[int, int]]:
        ia = np.floor(points @ self.a / self.cell).astype(int)
        ib = np.floor(points @ self.b / self.cell).astype(int)
        return list(zip(ia.tolist(), ib.tolist()))

    def depth(self, points: np.ndarray) -> np.ndarray:
        """每个点沿邻牙方向越过邻牙表面多深（> 0 = 越过；那条线上没有邻牙时为 −inf）。和评分卡量“挤进邻牙”的口径一样。"""
        s = points @ self.axis
        return np.array([s_i - self.near.get(key, np.inf) for key, s_i in zip(self._cells(points), s)], dtype=float)

    def crossed(self, points: np.ndarray, tolerance: float = 0.02) -> np.ndarray:
        s = points @ self.axis
        return np.array([s_i > self.near.get(key, np.inf) - tolerance for key, s_i in zip(self._cells(points), s)], dtype=bool)


def adjust_contacts(
    crown: trimesh.Trimesh,
    neighbors: dict[int, trimesh.Trimesh],
    target: float,
    movable: np.ndarray,
    radius: float = 2.0,
    iterations: int = 12,
    tolerance: float = 0.01,
    max_gap: float = 3.0,
    ramp: np.ndarray | None = None,
) -> tuple[dict[int, float], list[str]]:
    """原地修改 crown.vertices。返回 ({邻牙: 调整后的最小有符号距离}, 警告)。

    ramp：可动顶点的推力系数（0–1，按顶点）。可动区紧挨着不动的颈缘带，推 1 mm 以上时交界处被拉出台阶、
    网格翻折（46 号邻面角）：靠近不动带的顶点推力渐变到 0。接触点本身系数小于 1 时多迭代几次也能到位。"""
    result, warnings = {}, []
    idx = np.nonzero(movable)[0]
    rw = np.ones(len(idx)) if ramp is None else np.asarray(ramp, float)[idx]
    if len(idx) == 0:
        return result, ["没有可调整的顶点，跳过邻接调整"]
    sigma2 = (radius / 2) ** 2
    stretch = os.environ.get("CONTACT_MODE", "stretch") == "stretch"

    def weights(contact, toward, delta, retract: bool = False):
        if stretch:
            # 整个邻面一侧沿接触方向“拉长”：沿 toward 的坐标 s（接触点为 0，往牙冠里为负）上从 −L 到 0 平滑升到 1，
            # 位移随 s 单调，任何一条沿 toward 的线上顶点顺序不变 → 不会翻折。横向（颊舌、咬合龈向）按宽高斯衰减。
            # 回缩（retract=True，即穿入邻牙往回退）时必须用更宽的横向半径（默认 6 mm）：
            # 否则在 10 mm 宽的磨牙上用 2 mm 只把邻面正中掏凹、颊舌两角原地不动，留下两片突出尖耳。
            rel = crown.vertices[idx] - contact
            s = rel @ toward
            L = max(2.5 if retract else 2.0, 2.0 * abs(delta))
            a = np.clip(1.0 + s / L, 0.0, 1.0)
            a = a * a * (3 - 2 * a)
            q2 = (rel ** 2).sum(axis=1) - s ** 2
            sl = float(os.environ.get("CONTACT_LATERAL_BACK", "2.5")) if retract else float(os.environ.get("CONTACT_LATERAL", "2.0"))
            return a * np.exp(-q2 / (2 * sl * sl)) * rw
        # 原来的：接触点上 σ = 1 mm 的高斯鼓包（CONTACT_MODE=gauss）
        return np.exp(-((crown.vertices[idx] - contact) ** 2).sum(axis=1) / (2 * sigma2)) * rw

    # 越过邻牙超过 guard 才回缩，缩到还越过 guard_to（缩到 0.02 时没接触的牙 26% → 37%，比压进更糟）
    # 只用在预备体牙冠（调用方给了 ramp）：缺失牙那条路用上以后，36 号和 37 回缩完留 0.1 mm 的缝（单测 test_templates 抓到；
    # 原来报告的是回缩前的距离，缝被藏住了）
    guard = float(os.environ.get("CONTACT_GUARD", "0.1" if ramp is not None else "0"))
    guard_to = float(os.environ.get("CONTACT_GUARD_TO", "0.05"))
    for fdi, surface in neighbors.items():
        d_min = np.inf
        check = _Overlap(crown.vertices[idx], surface)
        for _ in range(iterations):
            d, normals = signed_distance_to_surface(crown.vertices[idx], surface)
            fake = np.flatnonzero(np.isfinite(d) & (d < 0))
            if len(fake):
                fake = fake[~check.crossed(crown.vertices[idx[fake]])]
                d[fake] = -d[fake]  # 在邻牙侧壁的背面、但并没有越过它：其实在外面
                normals[fake] = -normals[fake]
            k = int(np.argmin(d))
            d_min = float(d[k])
            if not np.isfinite(d_min):
                break
            if d_min > max_gap:
                warnings.append(f"与 {fdi} 的间隙 {d_min:.1f} mm 太大（可能是牙间隙），未调整邻接")
                break
            delta = d_min - target
            if abs(delta) <= tolerance:
                break
            if delta < 0 and rw[k] < 0.35:
                break
            contact = crown.vertices[idx[k]]
            toward = -normals[k]  # 邻牙法向朝外，朝向邻牙就是反方向
            w = weights(contact, toward, delta, retract=(delta < 0))
            if os.environ.get("CONTACT_PUSH", "fixed") == "normal":  # 试过：邻接压进邻牙 0.26 mm、翻折更多，默认不用
                # 每个顶点沿自己的法向挪（只取朝邻牙方向的分量）：相当于局部偏移曲面。整片沿同一个方向推，
                # 在邻面和咬合面交界的弯处会把网格挤皱（网页上 46 号邻面角上的皱褶）
                vn = np.asarray(crown.vertex_normals)[idx]
                proj = np.clip((vn * toward).sum(axis=1), 0.0, None)  # 背对邻牙的顶点不动
                crown.vertices[idx] = crown.vertices[idx] + (w * delta * proj)[:, None] * vn
            else:
                crown.vertices[idx] = crown.vertices[idx] + (w * delta)[:, None] * toward
        # 沿邻牙方向逐条线核对：最小距离只看得见“最近点可靠”的顶点，邻牙标签边界旁边的顶点（记成 +inf）整侧拉长时
        # 会一起越过邻牙（评分卡上挤进 > 0.1 mm 的牙 30% → 40%）。哪条线越过超过 guard，就从那个点往回缩
        if guard > 0 and np.isfinite(d_min) and d_min <= max_gap:
            for _ in range(8):
                dep = check.depth(crown.vertices[idx])
                j = int(np.argmax(dep))
                if not dep[j] > guard:
                    break
                back = dep[j] - guard_to
                w = weights(crown.vertices[idx[j]], check.axis, back, retract=True)
                if w[j] < 0.35:  # 这个点挨着不动的颈缘带，缩不动（不能反复猛推咬合面）
                    break
                crown.vertices[idx] = crown.vertices[idx] - (w * back)[:, None] * check.axis
            # 回缩可能缩过头、把接触拉开（46 号单元测试：回缩后和 45 留 0.016 mm 的缝，原来只报回缩前的距离）：
            # 重新量；有缝就小步往邻牙拉，每步之后核对没有越过 guard，越过了就撤回这一步、停
            for _ in range(6):
                d, normals = signed_distance_to_surface(crown.vertices[idx], surface)
                fake = np.flatnonzero(np.isfinite(d) & (d < 0))
                if len(fake):
                    fake = fake[~check.crossed(crown.vertices[idx[fake]])]
                    d[fake] = -d[fake]
                    normals[fake] = -normals[fake]
                k = int(np.argmin(d))
                d_min = float(d[k])
                delta = d_min - target
                if not np.isfinite(d_min) or delta <= tolerance or rw[k] < 0.35:
                    break
                prev = crown.vertices[idx].copy()
                dep0 = float(check.depth(prev).max())  # 别处原本就缩不动的越过（挨着颈缘带）不算这一步的错
                w = weights(crown.vertices[idx[k]], -normals[k], delta)
                crown.vertices[idx] = prev + (w * delta)[:, None] * (-normals[k])
                if check.depth(crown.vertices[idx]).max() > max(guard, dep0 + 0.01):
                    crown.vertices[idx] = prev
                    break
            d, _ = signed_distance_to_surface(crown.vertices[idx], surface)
            fake = np.flatnonzero(np.isfinite(d) & (d < 0))
            if len(fake):
                fake = fake[~check.crossed(crown.vertices[idx[fake]])]
                d[fake] = -d[fake]
            if np.isfinite(d).any():
                d_min = float(np.min(d))  # 报告最终的距离
        result[fdi] = round(d_min, 3) if np.isfinite(d_min) else None
        if np.isfinite(d_min) and d_min <= max_gap and abs(d_min - target) > 0.05:
            warnings.append(f"与 {fdi} 的邻接距离 {d_min:.2f} mm，未达到目标 {target:.2f} mm")
    return result, warnings
