"""牙弓坐标系与子网格工具。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .fdi import Jaw, QUADRANTS, mirror, quadrant


def face_labels(mesh: trimesh.Trimesh, labels: np.ndarray) -> np.ndarray:
    """面标签 = 三个顶点标签的众数；三者都不同时取第一个顶点。"""
    fl = labels[mesh.faces]
    a, b, c = fl[:, 0], fl[:, 1], fl[:, 2]
    return np.where(b == c, b, a)


def submesh(mesh: trimesh.Trimesh, face_mask: np.ndarray) -> trimesh.Trimesh:
    faces = np.nonzero(face_mask)[0]
    if len(faces) == 0:
        return trimesh.Trimesh()
    return mesh.submesh([faces], append=True, repair=False)


def tooth_mesh(mesh: trimesh.Trimesh, labels: np.ndarray, fdi: int, clean: bool = True) -> trimesh.Trimesh:
    crown = submesh(mesh, face_labels(mesh, labels) == fdi)
    return clean_crown(crown) if clean and len(crown.faces) else crown


def clean_crown(crown: trimesh.Trimesh) -> trimesh.Trimesh:
    """把按标签切出来的牙冠整理成“一个开放边界（牙颈）”的曲面。

    真实口扫上，切出来的牙冠有几十到几百个小洞（扫描本身的小洞、个别三角形归了牙龈），
    还有脱离主体的小碎片，牙颈边界也常有夹点（边界自己碰到自己）。只保留面积最大的连通块，
    除最长的边界环（牙颈）外的环都用扇形补上。"""
    parts = crown.split(only_watertight=False)
    if len(parts) > 1:
        crown = max(parts, key=lambda m: m.area)
    crown = trimesh.Trimesh(crown.vertices.copy(), crown.faces.copy(), process=False)
    crown.remove_unreferenced_vertices()

    from .margin.cervical import boundary_loops  # 避免循环导入

    loops = boundary_loops(crown)  # 按三角形绕序、在夹点处拆开的简单环，最长的是牙颈
    if len(loops) <= 1:
        return crown
    vertices, new_faces = [crown.vertices], [crown.faces]
    n = len(crown.vertices)
    for loop in loops[1:]:
        center = n + len(vertices) - 1
        vertices.append(crown.vertices[loop].mean(axis=0)[None])
        # 环的走向与所在三角形的绕序相同，补洞的三角形要反过来
        new_faces.append(np.column_stack([np.roll(loop, -1), loop, np.full(len(loop), center)]))
    return trimesh.Trimesh(np.vstack(vertices), np.vstack(new_faces), process=False)


def fill_small_holes(mesh: trimesh.Trimesh, max_perimeter: float = 15.0) -> trimesh.Trimesh:
    """补上周长不超过 max_perimeter（mm）的洞，只加三角形、不加顶点，逐顶点标签仍然对得上。

    真实口扫（如 Teeth3DS）有几千个零点几毫米的小洞，显示时会透出背景，满屏黑点。扫描外缘很长，不受影响。"""
    from .margin.cervical import boundary_loops  # 避免循环导入

    new_faces = [mesh.faces]
    for loop in boundary_loops(mesh):
        p = mesh.vertices[loop]
        if np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum() > max_perimeter:
            continue
        # 以第一个顶点为扇心；环的走向与所在三角形的绕序相同，补洞的三角形要反过来
        i = np.arange(1, len(loop) - 1)
        new_faces.append(np.column_stack([loop[i + 1], loop[i], np.full(len(i), loop[0])]))
    out = mesh.copy()
    out.faces = np.vstack(new_faces)
    return out


def gum_mesh(mesh: trimesh.Trimesh, labels: np.ndarray) -> trimesh.Trimesh:
    return submesh(mesh, face_labels(mesh, labels) == 0)


def tooth_centroids(mesh: trimesh.Trimesh, labels: np.ndarray) -> dict[int, np.ndarray]:
    return {
        int(fdi): mesh.vertices[labels == fdi].mean(axis=0)
        for fdi in np.unique(labels)
        if fdi != 0
    }


@dataclass
class ArchFrame:
    """牙弓局部坐标系。

    occlusal: 咬合平面法向，指向牙冠（牙尖）方向
    lateral:  从患者右侧指向左侧
    origin:   正中矢状面上的一点
    """

    origin: np.ndarray
    occlusal: np.ndarray
    lateral: np.ndarray

    def reflect(self, points: np.ndarray) -> np.ndarray:
        """关于正中矢状面（过 origin、法向 lateral）镜像。"""
        d = (points - self.origin) @ self.lateral
        return points - 2.0 * d[:, None] * self.lateral

    def height(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.occlusal


def estimate_arch_frame(mesh: trimesh.Trimesh, labels: np.ndarray, jaw: Jaw, antagonist: trimesh.Trimesh | None = None,
                        target: int | None = None) -> ArchFrame:
    """牙弓坐标系。整副牙弓（至少 LOCAL_FRAME_MAX_TEETH 颗、左右两侧都有）用全牙弓的做法；
    局部牙弓（如只有 16 预备体 + 15、17 + 对颌）退回 local_arch_frame：邻牙定方向、对颌定咬合方向，按牙位标定表校正。
    antagonist / target 只在局部牙弓时用（target = 要生成的牙；不给就取现存牙中间那颗）。"""
    n_teeth = len([f for f in np.unique(labels) if f != 0])
    if n_teeth >= LOCAL_FRAME_MAX_TEETH:
        try:
            return full_arch_frame(mesh, labels, jaw)
        except ValueError as exc:
            full_err = exc
    else:
        full_err = ValueError(f"只有 {n_teeth} 颗牙")
    try:
        return local_arch_frame(mesh, labels, jaw, antagonist=antagonist, target=target)
    except ValueError as exc:
        raise ValueError(f"牙弓坐标系估不出来：{full_err}；局部坐标系也不行：{exc}") from exc


# 少于这么多颗牙就不用全牙弓的做法：牙齿质心拟合平面要牙齿沿牙弓铺开，三五颗牙（几乎共线）拟合出来的法向是乱的
LOCAL_FRAME_MAX_TEETH = 6
LOCAL_FRAME_CALIB = Path(__file__).resolve().parent / "local_frame_calib.json"
_LOCAL_CALIB: dict | None = None


def arch_position(fdi: int, jaw: Jaw) -> float:
    """牙弓上从患者右侧到左侧的位置：右侧 8..1 → −7.5..−0.5，左侧 1..8 → 0.5..7.5。"""
    right_q, _ = QUADRANTS[jaw]
    p = int(fdi) % 10
    return -(p - 0.5) if quadrant(int(fdi)) == right_q else p - 0.5


@dataclass
class LocalFrameRaw:
    """局部坐标系的原始估计（未按牙位校正）。"""

    target: int
    kind: str  # "both"：目标牙两侧都有邻牙；"mesial" / "distal"：只有近中 / 远中一侧的邻牙
    method: str  # "ant"：有对颌（定咬合方向正负）；"normals"：没有对颌，正负按牙龈定
    center: np.ndarray  # 目标牙顶点质心（目标牙不在网格里时取两侧邻牙质心的中点）
    along: np.ndarray  # 沿牙弓方向（患者右 → 左）= 两侧邻牙质心连线，单位向量
    up: np.ndarray  # 咬合方向（未校正，垂直于 along），单位向量


def local_frame_raw(mesh: trimesh.Trimesh, labels: np.ndarray, jaw: Jaw, antagonist: trimesh.Trimesh | None = None,
                    target: int | None = None) -> LocalFrameRaw:
    """只看目标牙和两侧最近的邻牙（+ 对颌）：
    - 沿牙弓方向 = 近中侧邻牙质心 → 远中侧邻牙质心（按患者右 → 左排）；只有一侧邻牙时用目标牙质心补另一端；
    - 咬合方向 = 这几颗牙表面的面积加权法向和（开口曲面的法向和只取决于边界环 = 牙颈 / 颈缘线围成的面，朝牙冠），
      去掉沿牙弓分量；对颌（附近 15 mm 内的质心方向）只用来定正负。对颌方向本身很散，不直接用：
      CrownFusion（对颌只有两颗牙）上按平均偏差校正后，法向和离数据集咬合方向 5.8°，对颌方向 11.6°，两者相加 7.2°。"""
    labels = np.asarray(labels)
    centroids = tooth_centroids(mesh, labels)
    teeth = sorted(centroids, key=lambda f: arch_position(f, jaw))
    if not teeth:
        raise ValueError("没有牙")
    if target is None:
        target = teeth[len(teeth) // 2]
    target = int(target)
    tpos = arch_position(target, jaw)
    before = [f for f in teeth if arch_position(f, jaw) < tpos]
    after = [f for f in teeth if arch_position(f, jaw) > tpos]
    lo, hi = (before[-1] if before else None), (after[0] if after else None)
    if lo is None and hi is None:
        raise ValueError("目标牙两侧都没有邻牙")
    if (lo is None or hi is None) and target not in centroids:
        raise ValueError("目标牙不在网格里、又只有一侧邻牙")
    p0 = centroids[lo] if lo is not None else centroids[target]
    p1 = centroids[hi] if hi is not None else centroids[target]
    along = p1 - p0
    if np.linalg.norm(along) < 1e-6:
        raise ValueError("邻牙质心重合")
    along = along / np.linalg.norm(along)
    center = centroids[target] if target in centroids else (p0 + p1) / 2
    window = [f for f in (lo, target, hi) if f is not None and f in centroids]

    sel = np.isin(face_labels(mesh, labels), window)
    nsum = (np.asarray(mesh.face_normals)[sel] * np.asarray(mesh.area_faces)[sel, None]).sum(axis=0)
    if np.linalg.norm(nsum) < 1e-9:
        raise ValueError("牙面法向和为零")
    nsum = nsum / np.linalg.norm(nsum)
    vant = None
    if antagonist is not None and len(antagonist.vertices):
        c = np.mean([centroids[f] for f in window], axis=0)
        av = np.asarray(antagonist.vertices)
        near = av[np.linalg.norm(av - c, axis=1) < 15.0]
        if len(near) >= 50:
            vant = near.mean(axis=0) - c
            vant = vant / max(np.linalg.norm(vant), 1e-9)
    if vant is not None:  # 法向和朝对颌那边（三角形绕序反了的网格法向朝里，这里一并翻过来）
        up, method = (nsum if nsum @ vant >= 0 else -nsum), "ant"
    else:
        up, method = nsum, "normals"
        gum = labels == 0
        if gum.any():  # 牙冠在牙龈的 +up 侧
            v = np.asarray(mesh.vertices)
            if (v[~gum] @ up).mean() < (v[gum] @ up).mean():
                up = -up
    up = up - (up @ along) * along
    up = up / np.linalg.norm(up)
    if lo is not None and hi is not None:
        kind = "both"
    else:  # 只有一侧：留下的是近中（离中线近）还是远中的邻牙，两种情况的平均偏差不一样
        nb = lo if lo is not None else hi
        kind = "mesial" if abs(arch_position(nb, jaw)) < abs(tpos) else "distal"
    return LocalFrameRaw(target=target, kind=kind, method=method, center=center, along=along, up=up)


def _local_calib(jaw: Jaw, target: int, kind: str, method: str) -> dict:
    """牙位标定表（scripts/calib_local_frame.py 在整副牙弓 + 对颌上算的平均偏差）。没有这颗牙就取同象限最近的牙位。"""
    global _LOCAL_CALIB
    if _LOCAL_CALIB is None:
        import json

        _LOCAL_CALIB = json.loads(LOCAL_FRAME_CALIB.read_text()) if LOCAL_FRAME_CALIB.exists() else {}
    table = _LOCAL_CALIB.get("table", {})
    q, p = divmod(int(target), 10)
    # 有 CrownFusion 标定（上颌 16：真实局部牙弓，也是扩散 / 体素模型训练用的数据坐标）就用它；26 按左右镜像换算
    # （沿牙弓方向镜像后反向：近远中偏角、左右方向角、沿牙弓的偏移变号，颊舌偏角和其余偏移不变）
    cf = _LOCAL_CALIB.get("cf_table", {})
    for k in (kind, "both"):
        row = cf.get(f"{jaw}/{target}/{k}/{method}")
        if row is not None:
            return row
        twin = cf.get(f"{jaw}/{mirror(int(target))}/{k}/{method}")
        if twin is not None:
            o = twin["origin"]
            return {**twin, "md": -twin["md"], "theta": -twin["theta"], "origin": [-o[0], o[1], o[2]]}
    for dp in sorted(range(-8, 9), key=abs):
        for k in (kind, "both"):
            row = table.get(f"{jaw}/{q * 10 + p + dp}/{k}/{method}")
            if row is not None and 1 <= p + dp <= 8:
                return row
    raise ValueError(f"局部坐标系标定表里没有 {jaw} {target}（{LOCAL_FRAME_CALIB.name}）")


def local_arch_frame(mesh: trimesh.Trimesh, labels: np.ndarray, jaw: Jaw, antagonist: trimesh.Trimesh | None = None,
                     target: int | None = None) -> ArchFrame:
    """局部牙弓（只有目标牙 + 两侧邻牙 + 对颌）的牙弓坐标系：local_frame_raw 的原始方向，按牙位标定表校正：
    咬合方向加上平均颊舌 / 近远中偏角（全牙弓的咬合平面法向和单颗牙附近的方向本来就差一个随牙位变的角，Wilson / Spee 曲线），
    左右方向 = 沿牙弓方向在咬合平面里转该牙位的平均角度，正中矢状面上的点 = 目标牙质心 + 该牙位的平均偏移。
    16 / 26 按 CrownFusion 的数据坐标标定（模型训练用的口径；它的左右方向几乎垂直于 15→17，和整副牙弓的口径差约 17°），
    其他牙位按 Bite2Text 整副牙弓标定。留出验证见 scripts/calib_local_frame.py 的输出。"""
    r = local_frame_raw(mesh, labels, jaw, antagonist=antagonist, target=target)
    cal = _local_calib(jaw, r.target, r.kind, r.method)
    e2 = np.cross(r.up, r.along)
    up = r.up + np.tan(np.radians(cal["bl"])) * e2 + np.tan(np.radians(cal["md"])) * r.along
    up = up / np.linalg.norm(up)
    a = r.along - (r.along @ up) * up
    a = a / np.linalg.norm(a)
    e2 = np.cross(up, a)
    th = np.radians(cal["theta"])
    lateral = np.cos(th) * a + np.sin(th) * e2
    o = cal["origin"]
    origin = r.center + o[0] * a + o[1] * e2 + o[2] * up
    return ArchFrame(origin=origin, occlusal=up, lateral=lateral)


def full_arch_frame(mesh: trimesh.Trimesh, labels: np.ndarray, jaw: Jaw) -> ArchFrame:
    """整副牙弓：牙齿质心拟合咬合平面，左右同名牙对定正中矢状面。"""
    centroids = tooth_centroids(mesh, labels)
    if len(centroids) < 3:
        raise ValueError("牙齿数量太少，无法估计牙弓坐标系")
    pts = np.array(list(centroids.values()))

    # 牙齿质心大致共面：最小主成分即咬合平面法向
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center)
    normal = vt[2]
    # 法向朝向牙冠：牙齿顶点整体应在牙龈顶点的 +normal 侧
    tooth_h = mesh.vertices[labels != 0] @ normal
    gum_h = mesh.vertices[labels == 0] @ normal
    if len(gum_h) and tooth_h.mean() < gum_h.mean():
        normal = -normal

    right_q, left_q = QUADRANTS[jaw]
    right = [c for f, c in centroids.items() if quadrant(f) == right_q]
    left = [c for f, c in centroids.items() if quadrant(f) == left_q]
    if not right or not left:
        raise ValueError("需要左右两侧都有牙齿才能估计正中矢状面")
    # 左右方向和正中矢状面：优先只用左右两侧都存在的同名牙对（每对“左 − 右”取平均）。
    # 直接用两侧全部牙的质心之差，一侧缺牙时两侧牙数不对称，方向会偏转好几度，
    # 镜像供体和镜像位置在牙弓末端就会偏出几毫米
    pairs = [(c, centroids[mirror(f)]) for f, c in centroids.items() if quadrant(f) == right_q and mirror(f) in centroids]
    if len(pairs) >= 2:
        lateral = np.mean([b - a for a, b in pairs], axis=0)
        origin = np.mean([(a + b) / 2 for a, b in pairs], axis=0)
    else:
        lateral = np.mean(left, axis=0) - np.mean(right, axis=0)
        origin = (np.mean(left, axis=0) + np.mean(right, axis=0)) / 2
    lateral -= (lateral @ normal) * normal
    lateral /= np.linalg.norm(lateral)
    return ArchFrame(origin=origin, occlusal=normal, lateral=lateral)
