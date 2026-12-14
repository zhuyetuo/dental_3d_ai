"""合成牙弓：用于测试和前后端联调，在拿到真实口扫数据之前也能跑通整个流程。

网格是一张高度场：牙龈是平缓的马蹄形隆起，每颗牙是牙弓抛物线上的一个凸包，
牙齿区域与牙龈区域共享边，因此每颗牙都有真实的开放边界（牙颈线）。
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .fdi import Jaw, arch_order, expected_width


def synthetic_arch(
    jaw: Jaw = "lower",
    missing: tuple[int, ...] = (),
    resolution: float = 0.35,
    curvature: float = 0.045,
    band: float | None = None,
    prepared: tuple[int, ...] = (),
    label_offset: float = 0.0,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """返回 (网格, 逐顶点 FDI 标签)。

    坐标：单位 mm，与 Teeth3DS 标准坐标系一致（见 orientation.py）：牙冠朝 +Z，+Y 指向后方（磨牙），
    +X 下颌为患者左侧、上颌为患者右侧。
    band：只保留离牙弓曲线 band mm 以内的部分，得到真实口扫那样的马蹄形轮廓；None 表示保留整块矩形。
    prepared：做成肩台预备体的牙号。预备体是“平顶 + 陡峭轴壁 + 0.8 mm 宽的水平肩台”，
        颈缘线就是肩台外缘（一个圆），真值记在 mesh.metadata["margins"][fdi] = (cx, cy, 半径)。
    label_offset：预备体的分割标签比真实颈缘线向外多出（>0）或向内缩进（<0）多少 mm，
        用来模拟分割边界的误差。
    """
    order = arch_order(jaw)
    widths = np.array([expected_width(f) for f in order])
    # 沿抛物线 y = curvature * x^2 按弧长排牙，中线位于两颗中切牙之间
    xs = np.linspace(-40, 40, 4001)
    ys = curvature * xs**2
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
    arc -= np.interp(0, xs, arc)
    edges = np.concatenate([[0], np.cumsum(widths)])
    edges -= edges[len(order) // 2]
    centers_s = (edges[:-1] + edges[1:]) / 2
    cx = np.interp(centers_s, arc, xs)
    cy = curvature * cx**2

    gx = np.arange(cx.min() - 8, cx.max() + 8, resolution)
    gy = np.arange(-8, cy.max() + 8, resolution)
    X, Y = np.meshgrid(gx, gy)

    # 点到牙弓曲线的距离（离散近似）
    curve = cKDTree(np.stack([xs, ys], axis=1))
    d_curve = curve.query(np.stack([X.ravel(), Y.ravel()], axis=1))[0].reshape(X.shape)
    Z = 4.0 * np.exp(-(d_curve**2) / (2 * 4.0**2))  # 牙龈嵴

    labels = np.zeros(X.shape, dtype=np.int64)
    best = np.zeros(X.shape)
    margins = {}
    for f, x0, y0, w in zip(order, cx, cy, widths):
        if f in missing:
            continue
        r = w * 0.45
        rr = np.hypot(X - x0, Y - y0)
        if f in prepared:
            r_margin = 0.8 * r
            r_wall = r_margin - 0.8  # 肩台宽 0.8 mm
            r_top = r_wall - 0.5
            h = np.where(rr <= r_top, 4.5, np.where(rr <= r_wall, 4.5 - 3.5 * (rr - r_top) / (r_wall - r_top), 1.0))
            h = np.where(rr <= r_margin, h, 0.0)
            margins[f] = (float(x0), float(y0), float(r_margin))
            best = np.where(h > best, h, best)
            labels[rr <= r_margin + label_offset] = f
            continue
        bump = np.clip(1 - rr**2 / r**2, 0, None)
        h = 7.0 * np.sqrt(bump)
        inside = (h > 0) & (h > best)
        best = np.where(inside, h, best)
        labels[inside] = f
    Z = Z + best

    ny, nx = X.shape
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    if jaw == "upper":
        # 上颌“翻过来”看，患者左侧在 -X：关于 YZ 平面镜像（并翻转三角形绕序，保持法向朝外）
        verts[:, 0] *= -1
        faces = faces[:, ::-1]
        margins = {f: (-x0, y0, r) for f, (x0, y0, r) in margins.items()}
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.metadata["margins"] = margins
    labels = labels.ravel()
    if band is not None:
        keep = (d_curve.ravel() <= band)[faces].all(axis=1)
        used = np.unique(faces[keep])
        remap = np.full(len(verts), -1)
        remap[used] = np.arange(len(used))
        mesh = trimesh.Trimesh(verts[used], remap[faces[keep]], process=False)
        mesh.metadata["margins"] = margins
        labels = labels[used]
    return mesh, labels


def simulate_missing(mesh: trimesh.Trimesh, labels: np.ndarray, jaw: Jaw, teeth) -> tuple[trimesh.Trimesh, np.ndarray]:
    """在真实口扫上模拟缺牙：把牙齿顶点沿咬合方向压到周围一圈牙龈的高度（再低 0.3 mm），并标成牙龈。

    顶点和三角形都不删，顶点顺序不变，原来的真牙可以直接用作生成结果的对照。"""
    from .geometry import estimate_arch_frame

    mesh, labels = mesh.copy(), np.asarray(labels).copy()
    up = estimate_arch_frame(mesh, labels, jaw).occlusal
    v = mesh.vertices.copy()
    edges = mesh.edges_unique

    def flat(p):
        return p - np.outer(p @ up, up)

    for fdi in teeth:
        t = labels == fdi
        if not t.any():
            raise ValueError(f"网格中没有牙齿 {fdi}")
        cross = edges[t[edges[:, 0]] != t[edges[:, 1]]].ravel()
        ring = np.unique(cross[labels[cross] == 0])
        _, idx = cKDTree(flat(v[ring])).query(flat(v[t]), k=6)
        target = (v[ring] @ up)[idx].mean(axis=1) - 0.3
        v[t] += np.outer(target - v[t] @ up, up)
        labels[t] = 0
    mesh.vertices = v
    return mesh, labels


def pick_closed_gap(labels: np.ndarray, rng: np.random.Generator) -> tuple[int, ...]:
    """随机选“缺牙且间隙闭合”的牙，分布照着真实病例：正畸拔除左右对称的前磨牙最常见，其次是第一磨牙、
    单颗前磨牙、侧切牙（先天缺失）、尖牙。只选远中还有牙的（要有牙可以前移）。"""
    present = {int(f) for f in np.unique(labels) if f > 0}
    quads = sorted({f // 10 for f in present})

    def ok(f):
        return f in present and any(g in present for g in range(f + 1, f // 10 * 10 + 8))

    kind = rng.choice(["premolar_pair", "molar", "premolar", "lateral", "canine", "any"], p=[0.4, 0.2, 0.15, 0.1, 0.05, 0.1])
    if kind == "premolar_pair":
        p = int(rng.choice([4, 5]))
        teeth = [q * 10 + p for q in quads if ok(q * 10 + p)]
    elif kind == "lateral":
        teeth = [q * 10 + 2 for q in quads if ok(q * 10 + 2)]
        teeth = teeth if rng.random() < 0.5 else teeth[:1]
    else:
        pos = {"molar": [6], "premolar": [4, 5], "canine": [3], "any": [1, 2, 3, 4, 5, 6]}[kind]
        cand = [q * 10 + p for q in quads for p in pos if ok(q * 10 + p)]
        teeth = [int(rng.choice(cand))] if cand else []
    if len(present) - len(teeth) < 6:
        return ()
    return tuple(int(t) for t in teeth)


def simulate_closed_gap(mesh: trimesh.Trimesh, labels: np.ndarray, jaw: Jaw, teeth, closure: float = 1.0,
                        reach: float = 8.0) -> tuple[trimesh.Trimesh, np.ndarray]:
    """在真实口扫上模拟“缺牙且间隙已闭合”（正畸拔牙后关闭间隙、先天缺牙后邻牙移过来）。

    去掉这颗牙，把同一象限里远中的牙连同附近的牙龈一起向近中平移一个牙宽（× closure），合拢缺隙；这颗牙下面的牙龈被压缩成一条缝
    （压扁的三角形删掉，不留破洞——真实口扫上缺牙处没有洞，留了洞模型会学成“有洞就是缺牙”）。
    其余牙的牙号不变——46 移到 45 的位置上仍然是 46，模型要靠牙的形态而不是数数来编号。
    离牙 reach mm 以外的牙龈（腭部）不动，中间平滑过渡。返回新网格（去掉了没用到的顶点）和对应的标签。
    远中没有牙的不处理（那是游离端缺失，用 simulate_missing）。"""
    v = np.asarray(mesh.vertices, float).copy()
    faces = np.asarray(mesh.faces)
    labels = np.asarray(labels).copy()
    gone = np.zeros(len(v), bool)
    area0 = trimesh.triangles.area(v[faces])
    for fdi in sorted(teeth, key=lambda f: -(f % 10)):  # 从远中往近中做
        q = fdi // 10
        tooth = (labels == fdi) & ~gone
        distal = sorted(int(f) for f in np.unique(labels[~gone]) if f // 10 == q and f % 10 > fdi % 10)
        if not tooth.any() or not distal:
            continue
        alive = np.flatnonzero((labels > 0) & ~gone)
        dist, idx = cKDTree(v[alive]).query(v)
        owner = labels[alive][idx]  # 每个顶点归最近的那颗牙
        u = v[tooth].mean(axis=0) - v[labels == distal[0]].mean(axis=0)
        u /= np.linalg.norm(u)  # 远中 → 近中
        s = (v - v[tooth].mean(axis=0)) @ u
        lo, hi = np.percentile(s[tooth], [2, 98])  # 这颗牙沿牙弓方向的范围
        side = np.where(np.isin(owner, distal), 1.0, 0.0)
        mine = owner == fdi
        side[mine] = np.clip((hi - s[mine]) / (hi - lo), 0, 1)  # 这颗牙的范围内：远中一侧跟着移，近中一侧不动
        weight = side * np.clip(1 - dist / reach, 0, 1)
        weight[(labels > 0) & np.isin(labels, distal)] = 1.0
        v += np.outer(weight * (hi - lo) * closure, u)
        gone |= tooth
    keep_face = ~gone[faces].any(axis=1) & (trimesh.triangles.area(v[faces]) > 0.05 * area0)  # 去掉这颗牙和被压扁的牙龈三角形
    faces = faces[keep_face]
    used = np.unique(faces)
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return trimesh.Trimesh(v[used], remap[faces], process=False), labels[used]


# 11-25 按 FDI 16 Crown Dataset 1500 个真实预备体（技师牙冠当原牙）校准：颊舌磨除量各高度相差 0.1 mm 内、咬合面 2.0（真实 1.8）、
# 颈缘线起伏 2.4（真实 2.7）、邻面也磨（中部 0.8 mm，真实 1.6；口扫拍不到邻面下部，再多磨会穿出牙面）
REAL_PREP_KW = dict(proximal_from="gum", proximal_band=0.3, occlusal=2.5, occlusal_floor=0.35, margin_above_gum=0.0,
                    scallop=0.15, axial=0.8, taper_deg=2.0)

# 12-03 复核：上面那组在 CF16 30 例上实测 咬合磨除 0.82（真实 1.75）、近远中中部 0.00（真实 1.59），旧注释不成立。
# v2（平咬合台 + 轮廓随牙 + 聚合角包络）实测：occlusal 1.2→咬合磨除 1.42、1.6→1.87；axial 0.9→近远中 1.13 / 颊舌 1.17
# （真实 1.59 / 1.24），插值取下面这组。仍缺的是高度：模拟 3.0 mm vs 真实 4.3 mm，真实颈缘平均在龈下约 2 mm，
# 需要另做“排龈 / 龈下颈缘”模拟；切牙也还差（顶部比例 0.2 vs 0.09）。
# 12-04 加排龈（retract_gingiva，龈下 1.5 mm）：按公开各牙位代型 + CF16 的形状统计（中位数偏差 / 四分位距），
# 同一组 v2 参数 loss 2.12 → 1.19；磨牙高度 2.67 → 3.62（真实 4.14）、聚合角 64° → 22°（真实 36°），
# 前磨牙 3.04 → 3.70（真实 4.33）、57° → 27°（真实 27°）。聚合角包络放到 11°（排龈后根面直，3° 时总聚合角只剩 10–18°）。
# 还差：邻面颈缘起伏 2.5 mm（真实 1.3–1.5，和 scallop 参数无关——口扫在接触点以下没有牙面，邻面颈缘只能落在扫描到的地方），
# 前牙仍是薄片、偏矮。用排龈时目标牙冠要用新标签（simulate_preparation_v2(..., return_labels=True)），根面那一圈算牙冠。
# 12-04 晚：上面“邻面起伏 2.5”查清了——邻面接触点以下口扫没有牙面，预备体邻面是个缺口，真值颈缘点顺着缺口边往上爬。
# 加 fill_proximal（_fill_proximal 按柱坐标插值补邻面轴壁、去掉缺口边上的假颈缘点）后起伏可控，重新扫：
# 前磨牙 高 4.32（真实 4.33）聚合角 27.7°（27.1°）起伏 1.33（1.28）；磨牙 3.92（4.14）28.4°（36.4°）1.24（1.50）。
# 前牙仍差（loss 切牙 2.5、尖牙 1.9）：只用于后牙。
REAL_PREP_KW_V2 = dict(occlusal=1.5, axial=1.0, taper_deg=16.0, round_sigma=0.0, flatten=0.7, scallop=0.35,
                       margin_above_gum=0.0, proximal_band=0.3, retract=0.75, fill_proximal=True)

# 12-05 前牙：v2 把斜的舌面当咬合面、在水平面里平均高度，整颗切牙被拍成矮台（切牙高 2.2 mm，真实 5.3）；聚合角包络
# 按颈缘线算高度、邻面底半径从唇舌侧插值，近远中又被收窄 2–3 mm。改成前牙模式（唇舌面沿法向内收、切端沿牙轴截短、
# 包络从每个方位最低的牙面算起；切端按剩余厚度截——唇舌各磨 1 mm 后不到 0.8 mm 厚的那段整段截掉，不留薄刀刃），
# 40 个病人切牙 309 / 尖牙 156 颗和公开真实代型比：形状 loss 2.04 → 1.28（切牙 高 4.47 / 真实 5.33，高宽比 0.76 / 0.81；
# 尖牙 5.20 / 5.80，0.89 / 0.89；不按厚度截 loss 1.12，但切端是 1 mm 以下的薄片，不像真实预备体）。
# 还差：切端偏平（顶部比例 0.17 vs 0.09）、颈缘起伏偏大（2.8 vs 1.6——scallop 再小颈缘一圈就收窄，两者此消彼长）。
REAL_PREP_KW_V2_ANTERIOR = dict(REAL_PREP_KW_V2, anterior=True, incisal=1.0, incisal_min_thick=0.8, taper_deg=8.0, scallop=0.6)


# 12-13 按真实预备体重新校准的后牙参数（前磨牙 16 个技师代型、磨牙 27 个代型 + 599 个 CrownFusion 预备体，比颈缘宽长短轴、
# 长短比、颈缘上 2 mm 处收拢、高度）：和真实的总误差 1.32 → 0.58。改动：邻面补片用两侧直线连（原来按半径插值补成外鼓圆弧，
# 颈缘被补圆，长短比 1.01 vs 真实 1.50）、补片也按聚合角收、排龈保留 30% 龈缘起伏。前磨牙颈缘 6.5×4.8（真实 7.7×5.1）、
# 磨牙 9.2×8.3（11.6×9.4）；颈缘上 2 mm 短轴方向收得不够（0.92 vs 0.75）。前牙没校准，沿用 REAL_PREP_KW_V2_ANTERIOR。
REAL_PREP_KW_V2_CAL = dict(REAL_PREP_KW_V2, fill_chord=True, fill_taper=16.0, retract_keep_scallop=0.3)


def simulate_preparation_v2_cal(mesh, labels, jaw, fdi: int, **over):
    """排龈 + v2 预备（后牙用 REAL_PREP_KW_V2_CAL）。返回 (预备后整颌, 真值颈缘点, 预备后标签, 排龈后整颌, 排龈后标签)。
    over 里的 retract / retract_keep_scallop / retract_papilla / retract_root_taper 给排龈，其余给 simulate_preparation_v2。"""
    kw = {**(REAL_PREP_KW_V2_ANTERIOR if fdi % 10 <= 3 else REAL_PREP_KW_V2_CAL), **over}
    m_r, lab_r = retract_gingiva(mesh, labels, jaw, fdi, depth=kw.pop("retract", 0.0), keep_scallop=kw.pop("retract_keep_scallop", 1.0),
                                 papilla=kw.pop("retract_papilla", 1.5), root_taper_deg=kw.pop("retract_root_taper", 8.0))
    prep, truth, lab_p = simulate_preparation_v2(m_r, lab_r, jaw, fdi, return_labels=True, **kw)
    return prep, truth, lab_p, m_r, lab_r


def prep_kw_v2(fdi: int) -> dict:
    """按牙位取 v2 模拟参数：前牙（牙号 1–3）用 REAL_PREP_KW_V2_ANTERIOR，后牙用 REAL_PREP_KW_V2。"""
    return dict(REAL_PREP_KW_V2_ANTERIOR if fdi % 10 <= 3 else REAL_PREP_KW_V2)


def _gum_islands_on_tooth(mesh: trimesh.Trimesh, labels: np.ndarray, fdi: int, frac: float = 0.05) -> np.ndarray:
    """贴着 fdi 号牙、比最大那块牙龈小很多（< frac）的牙龈连通块顶点：分割在牙面上标错的小块。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    labels = np.asarray(labels)
    gum = labels == 0
    e = mesh.edges_unique
    m = gum[e[:, 0]] & gum[e[:, 1]]
    g = coo_matrix((np.ones(int(m.sum())), (e[m, 0], e[m, 1])), shape=(len(labels), len(labels)))
    _, comp = connected_components(g, directed=False)
    ids, cnt = np.unique(comp[gum], return_counts=True)
    small = set(ids[cnt < frac * cnt.max()].tolist())
    touch_e = e[(labels[e[:, 0]] == fdi) & gum[e[:, 1]]][:, 1].tolist() + e[(labels[e[:, 1]] == fdi) & gum[e[:, 0]]][:, 0].tolist()
    keep = {int(comp[i]) for i in touch_e} & small
    if not keep:
        return np.zeros(0, dtype=int)
    return np.flatnonzero(gum & np.isin(comp, list(keep)))


def simulate_preparation(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    jaw: Jaw,
    fdi: int,
    margin_above_gum: float = 0.8,
    axial: float = 1.0,
    occlusal: float = 1.5,
    taper_deg: float = 6.0,
    scallop: float = 0.4,
    proximal_band: float = 1.0,
    proximal_from: str = "all",
    occlusal_floor: float = 0.5,
    proximal_max_rise: float | None = None,  # 12-11：邻面高处也磨满（默认关；0.5 会把预备体磨到约 72% 宽，评分卡做窄预备体对比用）
    clean_gum: bool = False,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """在真实口扫上把一颗牙“磨”成肩台预备体，返回 (网格, 真值颈缘线上的点)。

    颈缘线放在牙颈线（低通平滑、起伏幅度乘 scallop）上方 margin_above_gum mm；颈缘线以上的部分沿水平方向向牙轴内收
    axial mm（越往上收得越多，形成 taper_deg 的聚合角），并整体压低 occlusal mm。跨过颈缘线的三角形
    被拉成近似水平的肩台，肩台外缘就是颈缘线。顶点、三角形和标签都不变（整颗牙仍标为 fdi）。
    返回的真值颈缘线是肩台外缘那一圈没有移动的顶点。
    proximal_band：邻面离邻牙 / 牙龈多近开始减小磨除量（mm）。1.0 时邻面平滑过渡、没有棱（原来的做法）；
    0.2 时邻面也磨出台阶，终止线和颊舌侧一样清楚（真实预备体邻面也有终止线，11-23 起颈缘线评估用这个）。
    proximal_from："all" = 离邻牙和牙龈都渐变（原来的做法，接触点处不磨，邻面几乎没磨）；"gum" = 只在牙龈处渐变，
    邻面照样磨（和真实预备体一样离开邻牙），并切开预备体和邻牙之间的三角形。
    occlusal_floor：咬合面压低后最少保留原来颈缘线以上高度的比例。
    proximal_max_rise：不磨的邻面过渡只留在颈缘线以上这么高（mm）以内，再往上照样磨。不设时（原来的做法）
    邻面贴着龈乳头的牙面一直到接触点都不磨，留下一条竖着的薄鳍（12-11：F5032 16 牙冠包住它鼓出毛刺、F5433 15 顶到对颌）。
    clean_gum：（12-11）分割把本牙牙面上的小块标成牙龈（F5032 16 牙高 70% 处 69 个点），或龈乳头标签一直爬到牙面上，
    这些点不跟着磨、留在原高度，和磨低的本牙点连成竖起来的长条三角形（毛刺），牙冠包住它就鼓出毛刺 / 顶到对颌。
    打开后：贴着本牙的小块牙龈岛（不到最大那块牙龈 5%）当本牙一起磨；一头磨过、一头是没动的牙龈、竖直跨度 > 1 mm 的
    三角形切掉。
    11-25 按 FDI 16 Crown Dataset 1500 个真实预备体校准过的参数见 REAL_PREP_KW。"""
    from .geometry import estimate_arch_frame
    from .margin.cervical import cervical_line

    mesh = mesh.copy()
    up = estimate_arch_frame(mesh, labels, jaw).occlusal
    t = np.nonzero(labels == fdi)[0]
    v = mesh.vertices
    if clean_gum:
        t = np.union1d(t, _gum_islands_on_tooth(mesh, labels, fdi))
    axis = v[t].mean(axis=0)
    u = np.cross(up, [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    w = np.cross(up, u)

    def polar(p):
        d = p - axis
        return np.arctan2(d @ w, d @ u), d @ up

    # 牙颈线高度随方位角变化：取 4 阶以内的傅里叶分量（保留邻面处的扇贝形起伏，去掉锯齿）
    theta_c, h_c = polar(cervical_line(mesh, labels, fdi, smooth_iters=0))
    k = np.arange(5)
    basis = np.concatenate([np.cos(np.outer(theta_c, k)), np.sin(np.outer(theta_c, k[1:]))], axis=1)
    coef = np.linalg.lstsq(basis, h_c, rcond=None)[0]

    # 标签边界在邻面处一直升到接触点（高 3–4 mm），真实预备体的颈缘线只随牙龈起伏 1–2 mm：起伏幅度压到 40%
    # 拟合曲线的最低点不能低于实测牙颈线最低点：切牙牙颈线起伏 ~7 mm，4 阶拟合在唇侧会冲到牙面以下 0.5 mm 多，
    # 颈缘线整圈落在牙外，下面找不到颈缘处的牙面（原来 Bite2Text 切牙 30/48 在这里报错、被悄悄跳过）
    floor = max(float((basis @ coef).min()), float(h_c.min()))

    def margin_height(theta):
        b = np.concatenate([np.cos(np.outer(theta, k)), np.sin(np.outer(theta, k[1:]))], axis=1)
        return floor + scallop * (b @ coef - floor) + margin_above_gum

    theta, h = polar(v[t])
    hm = margin_height(theta)
    above = h > hm
    idx = t[above]
    d = v[idx] - axis
    horiz = d - np.outer(d @ up, up)
    r = np.linalg.norm(horiz, axis=1)
    rise = h[above] - hm[above]
    # 颈缘线处（各方位）牙面的半径；轴壁从这里内收 axial，再按聚合角向上收拢。
    # 牙冠最凸处比颈部宽，只按比例内收会留下倒凹，真实预备体的轴壁不会有倒凹
    bins = 72
    for win in (0.3, 0.6, 1.0, 1.5, 2.5):  # 颈缘附近一个牙面点都没有时逐步放宽（0.3 能找到的牙结果不变）
        near = np.abs(h - hm) < win
        if near.any():
            break
    kb = np.floor((theta[near] + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    rd = np.linalg.norm((v[t][near] - axis) - np.outer((v[t][near] - axis) @ up, up), axis=1)
    r_margin = np.full(bins, np.nan)
    for b in range(bins):
        if (kb == b).any():
            r_margin[b] = rd[kb == b].max()
    ok = ~np.isnan(r_margin)
    r_margin = np.interp(np.arange(bins), np.nonzero(ok)[0], r_margin[ok], period=bins)
    x = (theta[above] + np.pi) / (2 * np.pi) * bins - 0.5
    wall = np.interp(x, np.arange(bins), r_margin, period=bins) - axial - rise * np.tan(np.radians(taper_deg))
    target = np.minimum(r - axial, wall)
    scale = np.maximum(target, 0.35 * r) / np.maximum(r, 1e-9)  # 细的切牙不要收过轴心
    top = rise.max()
    lowered = rise * max(top - occlusal, occlusal_floor * top) / top  # 高度按比例压低，颈缘线处不动
    # 邻面：口扫只拍到接触点，标签边界以下没有牙面。在那里照样内收会在预备体和牙龈之间拉出一道
    # 竖直的“悬崖”（大倒凹）。离非本牙顶点 1 mm 以内逐渐减小磨除量，邻面成为刃状边缘
    others = np.nonzero(labels != fdi)[0] if proximal_from == "all" else np.nonzero(labels == 0)[0]
    dist = cKDTree(v[others]).query(v[idx])[0]
    weight = np.clip(dist / max(proximal_band, 1e-3), 0.0, 1.0)
    weight = weight * weight * (3 - 2 * weight)
    if proximal_max_rise is not None:  # 高出颈缘 proximal_max_rise 以上的牙面照样磨（不留薄鳍）
        weight = np.maximum(weight, _smoothstep(rise / max(proximal_max_rise, 1e-3)))
    scale = 1.0 - weight * (1.0 - scale)
    new = axis + horiz * scale[:, None] + np.outer(hm[above] + lowered, up)
    v[idx] = v[idx] + weight[:, None] * (new - v[idx])
    mesh.vertices = v
    if proximal_from != "all":  # 切开磨过的牙面和邻牙之间被拉长的三角形
        fl = labels[mesh.faces]
        mv = np.zeros(len(v), dtype=bool)
        mv[idx] = True
        bridge = (fl == fdi).any(1) & ((fl != fdi) & (fl != 0)).any(1) & mv[mesh.faces].any(1)
        mesh.update_faces(~bridge)

    if clean_gum:  # 切掉一头磨过、一头是没动的牙龈的竖直长条三角形（毛刺）
        mv = np.zeros(len(v), dtype=bool)
        mv[idx] = True
        f = np.asarray(mesh.faces)
        hz = v[f] @ up
        mixed = mv[f].any(1) & ~mv[f].all(1) & ((labels[f] == 0) & ~mv[f]).any(1)
        mesh.update_faces(~(mixed & (hz.max(1) - hz.min(1) > 1.0)))

    # 真值颈缘线：颊舌侧是肩台外缘（与磨过的顶点相邻、没有动的本牙顶点），
    # 邻面是磨过的区域贴着非本牙顶点的那一圈（刃状边缘）
    moved = np.zeros(len(v), dtype=bool)
    moved[idx] = True
    e = mesh.edges_unique
    cross = e[moved[e[:, 0]] != moved[e[:, 1]]]
    ends = np.unique(cross.ravel())
    outer = ends[~moved[ends] & (labels[ends] == fdi)]
    rim = e[(labels[e[:, 0]] == fdi) != (labels[e[:, 1]] == fdi)].ravel()
    rim = np.unique(rim[moved[rim]])
    truth = np.concatenate([outer, rim])
    return mesh, mesh.vertices[truth]


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _gsmooth(src: np.ndarray, val: np.ndarray, query: np.ndarray, sigma: float, cell: float = 0.3) -> np.ndarray:
    """按距离（mm）做高斯平均，和网格疏密无关：src 先按 cell 体素格合并（每格取均值），再在 2.5σ 内加权。
    口扫三角形边长 ~0.1 mm，逐顶点法向噪声大，按邻接迭代平滑要几百次才抹得开 1–2 mm。"""
    key = np.floor(src / cell).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    m = len(cnt)
    rep = np.zeros((m, 3))
    np.add.at(rep, inv, src)
    rep /= cnt[:, None]
    val2 = val.reshape(len(val), -1)
    rv = np.zeros((m, val2.shape[1]))
    np.add.at(rv, inv, val2)
    rv /= cnt[:, None]
    D = cKDTree(query).sparse_distance_matrix(cKDTree(rep), 2.5 * sigma, output_type="coo_matrix")
    wq = np.exp(-(D.data ** 2) / (2 * sigma * sigma)) * cnt[D.col]
    num = np.zeros((len(query), val2.shape[1]))
    np.add.at(num, D.row, wq[:, None] * rv[D.col])
    den = np.bincount(D.row, weights=wq, minlength=len(query))
    out = num / np.maximum(den, 1e-12)[:, None]
    # 2.5σ 内没有点的（不会发生在本牙上）保持原值
    miss = den <= 1e-12
    if miss.any():
        nn = cKDTree(rep).query(query[miss])[1]
        out[miss] = rv[nn]
    return out.reshape((len(query),) + val.shape[1:])


def retract_gingiva(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    jaw: Jaw,
    fdi: int,
    depth: float = 1.5,
    band: float | None = None,
    root_taper_deg: float = 8.0,
    keep_scallop: float = 1.0,
    papilla: float = 1.5,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """排龈 / 龈下颈缘（12-04）：自然牙口扫只拍到龈缘，真实预备体颈缘平均在龈下约 2 mm（CF16 技师牙冠高出颈缘 6.6 mm，
    自然牙冠高出牙颈线 4.4 mm），模拟出来的代型整体矮 1.3 mm。这里把紧贴本牙、离牙颈线 band mm 以内的牙龈顶点
    挪到牙颈线往根方延伸 depth mm 的根面上（半径按各方位的牙颈半径、按 root_taper_deg 往根方收），改标成本牙。
    再往外的牙龈不动，中间被拉开的三角形就是排龈后的龈沟壁。顶点数、三角形不变，返回 (网格, 新标签)。
    之后照常调 simulate_preparation(_v2)，颈缘线自然落到新的牙颈线（龈下 depth mm）。
    keep_scallop < 1：新牙颈线只保留原来起伏的这个比例（邻面标签边界一直升到接触点，原样往下平移起伏 2.5 mm，
    真实颈缘 1.3–1.5 mm）：邻面高处往下延伸得更多。"""
    from .geometry import estimate_arch_frame

    labels = np.asarray(labels).copy()
    if depth <= 0:
        return mesh, labels
    band = depth if band is None else band
    mesh = mesh.copy()
    up = estimate_arch_frame(mesh, labels, jaw).occlusal
    v = np.asarray(mesh.vertices).copy()
    t = np.nonzero(labels == fdi)[0]
    if len(t) < 30:
        raise ValueError(f"{fdi}: 牙面点太少")
    axis = v[t].mean(axis=0)
    u = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(up, [0.0, 1.0, 0.0])
    u = u / np.linalg.norm(u)
    w = np.cross(up, u)

    def polar(p):
        d = p - axis
        hz = d - np.outer(d @ up, up)
        return np.arctan2(d @ w, d @ u), d @ up, hz

    # 牙颈线 = 本牙和牙龈相邻的本牙顶点
    e = mesh.edges_unique
    le = labels[e]
    bnd = np.unique(np.concatenate([e[(le[:, 0] == fdi) & (le[:, 1] == 0), 0], e[(le[:, 1] == fdi) & (le[:, 0] == 0), 1]]))
    if len(bnd) < 10:
        raise ValueError(f"{fdi}: 找不到牙颈线")
    tb, hb, hzb = polar(v[bnd])
    rb = np.linalg.norm(hzb, axis=1)
    bins = 72
    kb = np.floor((tb + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    R = np.full(bins, np.nan)
    Hc = np.full(bins, np.nan)
    for b in range(bins):
        s = kb == b
        if s.any():
            R[b], Hc[b] = np.median(rb[s]), np.median(hb[s])
    ok = np.isfinite(R)
    if ok.sum() < 3:
        raise ValueError(f"{fdi}: 牙颈线方位太少")
    xs = np.arange(bins)
    R = np.interp(xs, xs[ok], R[ok], period=bins)
    Hc = np.interp(xs, xs[ok], Hc[ok], period=bins)
    R = (np.roll(R, 1) + 2 * R + np.roll(R, -1)) / 4
    Hc = (np.roll(Hc, 1) + 2 * Hc + np.roll(Hc, -1)) / 4

    # 要挪的牙龈：离牙颈线 band 以内，且最近的牙是本牙（牙间乳头按最近的牙分）
    g = np.nonzero(labels == 0)[0]
    if len(g) == 0:
        return mesh, labels
    lo = float(Hc.min())
    d, _ = cKDTree(v[bnd]).query(v[g], distance_upper_bound=band + papilla)
    near = np.isfinite(d)
    g, d = g[near], d[near]
    teeth = np.nonzero(labels > 0)[0]
    own = labels[teeth[cKDTree(v[teeth]).query(v[g])[1]]] == fdi
    # 牙间乳头（离本牙近、但最近的牙是邻牙的牙龈）：排龈时一起压下去，压到本牙新牙颈线以下 0.2 mm，
    # 不然邻面那一段颈缘线卡在接触点高度（口扫拍不到邻面下部，乳头网格一直连到接触点）
    pap = g[~own]
    if len(pap) and papilla > 0:
        tp, hp, _ = polar(v[pap])
        xp = (tp + np.pi) / (2 * np.pi) * bins - 0.5
        hpa = np.interp(xp, xs, Hc, period=bins)
        bottom = hpa - depth - (1.0 - keep_scallop) * (hpa - lo) - 0.2
        dz = np.minimum(bottom - hp, 0.0)
        v[pap] = v[pap] + np.outer(dz, up)
    sel = own & (d <= band)
    g, d = g[sel], d[sel]
    if len(g) == 0:
        mesh.vertices = v
        return mesh, labels
    tg, _, hzg = polar(v[g])
    x = (tg + np.pi) / (2 * np.pi) * bins - 0.5
    r_at = np.interp(x, xs, R, period=bins)
    h_at = np.interp(x, xs, Hc, period=bins)
    drop = depth + (1.0 - keep_scallop) * (h_at - lo)  # 各方位往根方延伸的总深度
    s = drop * np.clip(d / band, 0.0, 1.0)
    dirn = hzg / np.maximum(np.linalg.norm(hzg, axis=1, keepdims=True), 1e-9)
    r_new = np.maximum(r_at - s * np.tan(np.radians(root_taper_deg)), 0.3 * r_at)
    v[g] = axis + dirn * r_new[:, None] + np.outer(h_at - s, up)
    mesh.vertices = v
    labels[g] = fdi
    return mesh, labels


def _chord_fill(interp, xs, rx, centers, inset: float = 0.0):
    """每个空方位：射线和缺口两侧最近的已有方位点 (半径, 角度) 连成的线段求交；缺口超过 150° 时退回按角度插值。"""
    out = interp.copy()
    nb = len(centers)
    order = np.argsort(xs)
    xs, rx = xs[order], rx[order]
    for k in range(len(xs)):
        b0, b1 = xs[k], xs[(k + 1) % len(xs)]
        gap = (b1 - b0) % nb
        if gap <= 1:
            continue
        if gap * 360.0 / nb > 120:  # 这一行几乎没拍到牙面（多在颈缘最底几行）：不补，按角度插值会补出一整圈牙外的假颈缘
            for g in range(1, gap):
                out[(b0 + g) % nb] = np.nan
            continue
        r0, r1 = rx[k], rx[(k + 1) % len(xs)]
        a0, a1 = centers[b0], centers[b1]
        p0 = r0 * np.array([np.cos(a0), np.sin(a0)])
        p1 = r1 * np.array([np.cos(a1), np.sin(a1)])
        e = p1 - p0
        for g in range(1, gap):
            bb = (b0 + g) % nb
            dvec = np.array([np.cos(centers[bb]), np.sin(centers[bb])])
            den = dvec[0] * (-e[1]) - dvec[1] * (-e[0])
            if abs(den) < 1e-9:
                continue
            sv = (p0[0] * (-e[1]) - p0[1] * (-e[0])) / den
            if sv > 0:  # inset：邻面轴壁比两侧连线再往里收（缺口中间最深，两头为 0）——真实邻面颈缘比线角连线窄
                out[bb] = max(sv - inset * np.sin(np.pi * g / gap), 0.3 * sv)
    return out


def _fill_proximal(mesh, labels, fdi, axis, up, u, w, margin_height, truth_pts, bins: int = 72, dh: float = 0.25, chord: bool = False, inset: float = 0.0, taper_deg: float = 0.0):
    """补邻面轴壁（12-04）：口扫在接触点以下拍不到邻面，预备体邻面从接触点往下是个缺口（真值颈缘点顺着缺口边往上爬，
    邻面颈缘起伏量出来 2.5 mm，真实 1.3–1.5）。把本牙表面按柱坐标 (方位角, 高度) 分格，每格取最大半径（外表面）；
    每个方位从颈缘线到这一列最高的已有格之间的空格，按同一高度上左右最近的已有方位插值半径（邻面轴壁基本是平的），
    生成补片三角形（不和原网格缝合，标成本牙）。真值颈缘：去掉比颈缘线高 0.5 mm 以上的点（缺口边），补上补片最底一行。"""
    v = np.asarray(mesh.vertices)
    t = np.nonzero(labels == fdi)[0]
    d = v[t] - axis
    th = np.arctan2(d @ w, d @ u)
    h = d @ up
    r = np.linalg.norm(d - np.outer(h, up), axis=1)
    centers = (np.arange(bins) + 0.5) / bins * 2 * np.pi - np.pi
    mh = margin_height(centers)
    # 行按“颈缘线以上的高度”分（和颈缘线平行），最底一行就落在颈缘线上，补片下沿不会是台阶
    rel = h - margin_height(th)
    nh = int(np.ceil(float(rel.max()) / dh)) + 1
    if nh < 3:
        return mesh, labels, truth_pts
    kb = np.floor((th + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    kh = np.floor(rel / dh + 0.5).astype(int)
    ok = (kh >= 0) & (kh < nh)
    R = np.full((bins, nh), np.nan)
    np.fmax.at(R, (kb[ok], kh[ok]), r[ok])
    hrel = np.arange(nh) * dh
    filled = np.zeros_like(R, dtype=bool)
    Rf = R.copy()
    if chord:
        Rw = np.full_like(R, np.nan)
        for j in range(nh):
            win = R[:, max(j - 2, 0): j + 3]
            ok_w = np.isfinite(win).any(1)
            Rw[ok_w, j] = np.nanmax(win[ok_w], axis=1)
    for j in range(nh):
        Rj = Rw[:, j] if chord else R[:, j]
        occ = np.isfinite(Rj)
        if occ.sum() < 2:
            continue
        xs = np.nonzero(occ)[0]
        interp = np.interp(np.arange(bins), xs, Rj[xs], period=bins)
        if chord:  # 12-13：缺口两侧的牙面点连直线（平的邻面轴壁）；按方位角插半径会鼓成圆弧，近远中宽出 1.5–2 mm、颈缘线变圆
            interp = _chord_fill(interp, xs, Rj[xs], centers, inset)
        for b in range(bins):
            col = np.isfinite(R[b])
            if occ[b] or not col.any() or j > np.nonzero(col)[0].max():
                continue
            if not np.isfinite(interp[b]):
                continue
            # 补的邻面轴壁也按聚合角往上收（补片在去倒凹那步之后加，原来是竖直的，近远中方向几乎不收拢）
            Rf[b, j] = max(interp[b] - hrel[j] * np.tan(np.radians(taper_deg)), 0.5 * interp[b])
            filled[b, j] = True
    if not filled.any():
        return mesh, labels, truth_pts
    # 补片：格点 (b, j) → 顶点；四个角都有半径、且至少一个是补的格子 → 两个三角形
    idx = -np.ones((bins, nh), dtype=np.int64)
    pts = []
    for b in range(bins):
        for j in range(nh):
            if np.isfinite(Rf[b, j]):
                idx[b, j] = len(pts)
                a = centers[b]
                pts.append(axis + Rf[b, j] * (np.cos(a) * u + np.sin(a) * w) + (mh[b] + hrel[j]) * up)
    faces = []
    for b in range(bins):
        b2 = (b + 1) % bins
        for j in range(nh - 1):
            q = [idx[b, j], idx[b2, j], idx[b2, j + 1], idx[b, j + 1]]
            if min(q) < 0 or not (filled[b, j] or filled[b2, j] or filled[b2, j + 1] or filled[b, j + 1]):
                continue
            faces += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    if not faces:
        return mesh, labels, truth_pts
    pts = np.asarray(pts)
    used = np.unique(np.asarray(faces))
    remap = -np.ones(len(pts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    n0 = len(v)
    new_v = np.vstack([v, pts[used]])
    new_f = np.vstack([np.asarray(mesh.faces), remap[np.asarray(faces)] + n0])
    out = trimesh.Trimesh(new_v, new_f, process=False)
    lab = np.concatenate([labels, np.full(len(used), fdi, dtype=labels.dtype)])
    # 真值颈缘线
    dt = truth_pts - axis
    tth = np.arctan2(dt @ w, dt @ u)
    keep = (dt @ up) < margin_height(tth) + 0.5
    bottoms = []
    for b in range(bins):
        js = np.nonzero(filled[b])[0]
        if len(js) and (not np.isfinite(R[b, : js.min()]).any()):
            j = js.min()
            a = centers[b]
            bottoms.append(axis + Rf[b, j] * (np.cos(a) * u + np.sin(a) * w) + (mh[b] + hrel[j]) * up)
    tp = truth_pts[keep]
    if bottoms:
        tp = np.vstack([tp, np.asarray(bottoms)])
    return out, lab, tp


def simulate_preparation_v2(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    jaw: Jaw,
    fdi: int,
    margin_above_gum: float = 0.0,
    scallop: float = 0.15,
    axial: float = 1.0,
    occlusal: float = 1.8,
    taper_deg: float = 6.0,
    flatten: float = 0.7,
    round_sigma: float = 0.5,
    proximal_band: float = 0.3,
    normal_sigma: float = 1.0,
    flatten_sigma: float = 1.5,
    retract: float = 0.0,
    retract_keep_scallop: float = 1.0,
    retract_papilla: float = 1.5,
    retract_root_taper: float = 8.0,
    fill_proximal: bool = False,
    fill_chord: bool = False,
    fill_inset: float = 0.0,
    fill_taper: float = 0.0,
    return_labels: bool = False,
    anterior: bool | None = None,
    incisal: float = 1.8,
    incisal_min_thick: float = 1.0,
    **_ignored,
):
    """第二版预备体模拟（12-04）：和真实预备体（CrownFusion 16、public-datasets 各牙位代型）对着看改的。

    第一版按半径缩放、高度按比例压低：咬合面的牙尖窝沟整套保留（只是变矮），俯视轮廓被半径上限收成圆形，
    邻面几乎没磨（16 号近远中中部磨除 0 mm，真实 1.6 mm），咬合面实际只磨了 0.8 mm（真实 1.75 mm）。真实预备体是
    “平坦的咬合台 + 沿牙自身轮廓内收、向上收拢的直轴壁 + 圆钝的线角”。这一版：
    1. 颈缘线和第一版一样（牙颈线低通 + scallop 压起伏 + margin_above_gum）；
    2. 颈缘线以上的牙面沿各自法向内收：轴面 axial、咬合面 occlusal（按法向和咬合方向的夹角过渡）——轮廓跟着牙形走；
    3. 咬合面高度做图拉普拉斯平滑，按 flatten 比例拍平窝沟（真实预备体咬合面只剩大致的颊舌斜面）；
    4. 去倒凹 + 聚合角：每个方位上，各高度的半径不超过“颈缘处内收后的半径 − 高度 × tan(taper)”——轴壁从肩台直着往上收；
    5. 线角圆钝：磨过的区域按 round_sigma mm 做位置高斯平均（颈缘一圈不动）；
    法向、拍平、圆钝都按距离（mm）高斯平均（_gsmooth），口扫三角形 ~0.1 mm、逐顶点法向噪声大，按邻接迭代抹不开；
    6. 邻面：离牙龈 proximal_band mm 以内渐变（口扫拍不到接触点以下的牙面），切开和邻牙之间被拉长的三角形。
    retract > 0：先排龈（retract_gingiva，龈下 retract mm），本牙标签会多出根面那一圈；要新标签用 return_labels=True。
    前牙（anterior=None 时按牙号 1–3 自动）：舌面是斜的、牙很薄，按“法向朝上算咬合面 + 水平面里平均高度”会把整颗牙
    拍成一片矮台（12-04 实测切牙高 2.2 mm，真实 5.3）。前牙改成：唇舌面一律沿法向内收 axial，切端沿牙轴截短 incisal mm，不拍平。
    返回 (网格, 真值颈缘线上的点[, 新标签])，顶点顺序不变。"""
    from .geometry import estimate_arch_frame
    from .margin.cervical import cervical_line

    if retract > 0:
        mesh, labels = retract_gingiva(mesh, labels, jaw, fdi, depth=retract, keep_scallop=retract_keep_scallop,
                                       papilla=retract_papilla, root_taper_deg=retract_root_taper)
    labels = np.asarray(labels)
    mesh = mesh.copy()
    up = estimate_arch_frame(mesh, labels, jaw).occlusal
    t = np.nonzero(labels == fdi)[0]
    v = np.asarray(mesh.vertices).copy()
    axis = v[t].mean(axis=0)
    u = np.cross(up, [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    w = np.cross(up, u)

    def polar(p):
        d = p - axis
        return np.arctan2(d @ w, d @ u), d @ up

    def horiz_of(p):
        d = p - axis
        return d - np.outer(d @ up, up)

    theta_c, h_c = polar(cervical_line(mesh, labels, fdi, smooth_iters=0))
    k = np.arange(5)

    def basis(th):
        return np.concatenate([np.cos(np.outer(th, k)), np.sin(np.outer(th, k[1:]))], axis=1)

    coef = np.linalg.lstsq(basis(theta_c), h_c, rcond=None)[0]
    floor = max(float((basis(theta_c) @ coef).min()), float(h_c.min()))

    def margin_height(th):
        return floor + scallop * (basis(th) @ coef - floor) + margin_above_gum

    theta, h = polar(v[t])
    hm_t = margin_height(theta)
    above = h > hm_t
    idx = t[above]
    if len(idx) < 30:
        raise ValueError(f"{fdi}: 颈缘线以上牙面太少")
    hm = hm_t[above]
    p0 = v[idx]

    # 2. 沿法向内收
    vn = np.asarray(mesh.vertex_normals)[idx]
    if np.mean(np.einsum("ij,ij->i", horiz_of(p0), vn)) < 0:  # 法向统一朝外
        vn = -vn
    vn = _gsmooth(p0, vn, p0, sigma=normal_sigma)  # 1 mm 量级抹平：内收 1–2 mm 时不打褶
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    if anterior is None:
        anterior = fdi % 10 <= 3
    if anterior:
        wocc = np.zeros(len(idx))
        p = p0 - vn * axial
        h0 = (p0 - axis) @ up
        cap = float(np.percentile(h0, 99.5)) - incisal
        # 唇舌方向 = 牙面水平投影里最窄的主方向；从上往下找第一个“磨完还剩 incisal_min_thick”的高度
        hz0 = horiz_of(p0)
        ll = np.linalg.svd(hz0 - hz0.mean(0), full_matrices=False)[2][1]
        need = 2 * axial + incisal_min_thick
        for hh in np.arange(cap, float(h0.min()) + 1.0, -0.2):
            sl = np.abs(h0 - hh) < 0.25
            if sl.sum() >= 10 and float(np.ptp(hz0[sl] @ ll)) >= need:
                cap = float(hh)
                break
        hp_a = (p - axis) @ up
        p = p + np.outer(np.minimum(hp_a, cap) - hp_a, up)
    else:
        wocc = _smoothstep(((vn @ up) - 0.25) / 0.5)
        p = p0 - vn * (axial * (1 - wocc) + occlusal * wocc)[:, None]

    n = len(idx)

    # 3. 咬合面拍平：只平滑高度（在水平面上按距离做高斯平均，只用朝咬合面的点）
    hp = (p - axis) @ up
    hz2 = horiz_of(p)
    occ = wocc > 0.3
    if occ.sum() > 10:
        hs = _gsmooth(hz2[occ], hp[occ], hz2, sigma=flatten_sigma)
    else:
        hs = hp
    hn = hp + flatten * wocc * (hs - hp)
    th_p, _ = polar(p)
    hn = np.maximum(hn, margin_height(th_p) + 0.3)  # 不磨到颈缘线以下
    p = p + np.outer(hn - hp, up)

    # 4. 去倒凹 + 聚合角
    th_p, hh = polar(p)
    rel = hh - margin_height(th_p)
    hz = horiz_of(p)
    rr = np.linalg.norm(hz, axis=1)
    bins = 72
    kb = np.floor((th_p + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    base = np.full(bins, np.nan)
    rel0 = np.zeros(bins)
    if anterior:  # 每个方位从该方位最低点起算
        rel0[:] = np.nan
        for bb in range(bins):
            s = kb == bb
            if s.any():
                rel0[bb] = max(float(rel[s].min()), 0.0)
        ok0 = np.isfinite(rel0)
        rel0 = np.interp(np.arange(bins), np.nonzero(ok0)[0], rel0[ok0], period=bins) if ok0.any() else np.zeros(bins)
    low = rel < rel0[kb] + 0.6
    for bb in range(bins):
        s = low & (kb == bb)
        if s.any():
            base[bb] = rr[s].max()
    ok = np.isfinite(base)
    if ok.sum() < 3:  # 颈缘附近一圈都没有点（极少）：用整颗牙的最大半径
        for bb in range(bins):
            s = kb == bb
            base[bb] = rr[s].max() if s.any() else np.nan
        ok = np.isfinite(base)
    base = np.interp(np.arange(bins), np.nonzero(ok)[0], base[ok], period=bins)
    base = (np.roll(base, 1) + 2 * base + np.roll(base, -1)) / 4
    x = (th_p + np.pi) / (2 * np.pi) * bins - 0.5
    rel_t = rel - np.interp(x, np.arange(bins), rel0, period=bins)
    allowed = np.interp(x, np.arange(bins), base, period=bins) - np.maximum(rel_t, 0) * np.tan(np.radians(taper_deg))
    r0 = np.linalg.norm(horiz_of(p0), axis=1)
    rn = np.clip(np.minimum(rr, allowed), 0.3 * r0, None)
    p = p + hz * ((rn / np.maximum(rr, 1e-9)) - 1)[:, None]

    # 5. 线角圆钝：位置按距离高斯平均（凸角被磨圆，平面不变），颈缘旁 0.6 mm 内渐变到不动
    if round_sigma > 0:
        ps = _gsmooth(p, p, p, sigma=round_sigma)
        wr = _smoothstep((rel - 0.1) / 0.5)
        p = p + wr[:, None] * (ps - p)

    # 6. 邻面：离牙龈近的渐变
    gum = np.nonzero(labels == 0)[0]
    wgt = _smoothstep(cKDTree(v[gum]).query(p0)[0] / max(proximal_band, 1e-3)) if len(gum) else np.ones(n)
    v[idx] = p0 + wgt[:, None] * (p - p0)
    mesh.vertices = v
    fl = labels[mesh.faces]
    mv = np.zeros(len(v), dtype=bool)
    mv[idx] = True
    bridge = (fl == fdi).any(1) & ((fl != fdi) & (fl != 0)).any(1) & mv[mesh.faces].any(1)
    mesh.update_faces(~bridge)

    moved = mv
    e = mesh.edges_unique
    cross = e[moved[e[:, 0]] != moved[e[:, 1]]]
    ends = np.unique(cross.ravel())
    outer = ends[~moved[ends] & (labels[ends] == fdi)]
    if fill_chord and len(outer):  # 12-13：被拉长的三角形（毛刺）一头连着的没动点离磨过的面 1–2 mm，混进颈缘线成了牙外的零星点
        mv_idx = np.nonzero(moved)[0]
        outer = outer[cKDTree(mesh.vertices[mv_idx]).query(mesh.vertices[outer])[0] < 0.8]
    rim = e[(labels[e[:, 0]] == fdi) != (labels[e[:, 1]] == fdi)].ravel()
    rim = np.unique(rim[moved[rim]])
    truth = np.concatenate([outer, rim])
    truth_pts = mesh.vertices[truth]
    if anterior:
        # 前牙真值颈缘（12-05）：“没动的本牙顶点里挨着动过的” 在切牙上会混进标签串到根面 / 牙龈的长尾巴、口扫邻面缺口的边，
        # 20 颗验证牙颈缘高差 3.7–6.8 mm（真实起伏 ~1.6）、离预备体最远 2.6 mm，牙冠流程拿到的是一条乱线。
        # 改成按定义取：每个方位上、颈缘线高度 margin_height(θ) 处（−0.25–+0.05 mm，还没被磨的原牙面）半径最大的点（外表面）。
        # 补邻面（fill_proximal）是按后牙柱坐标格子补的，在薄的切牙上补出一整圈牙外的假颈缘，前牙不用
        tv = np.nonzero(labels == fdi)[0]
        th_t, h_t = polar(v[tv])
        rel_t = h_t - margin_height(th_t)
        r_t = np.linalg.norm(horiz_of(v[tv]), axis=1)
        nb_m = 120
        kb_t = np.floor((th_t + np.pi) / (2 * np.pi) * nb_m).astype(int) % nb_m
        win = (rel_t > -0.25) & (rel_t < 0.05)
        pts_m = []
        for bb in range(nb_m):
            s = np.nonzero(win & (kb_t == bb))[0]
            if len(s):
                pts_m.append(v[tv[s[np.argmax(r_t[s])]]])
        if len(pts_m) >= 0.5 * nb_m:
            truth_pts = np.asarray(pts_m)
        if return_labels:
            return mesh, truth_pts, labels
        return mesh, truth_pts
    if fill_proximal:
        mesh, labels, truth_pts = _fill_proximal(mesh, labels, fdi, axis, up, u, w, margin_height, truth_pts, chord=fill_chord, inset=fill_inset, taper_deg=fill_taper)
    if return_labels:
        return mesh, truth_pts, labels
    return mesh, truth_pts


def prep_spike_faces(original_vertices: np.ndarray, prep: trimesh.Trimesh, labels: np.ndarray, fdi: int, up: np.ndarray,
                     min_span: float = 1.0) -> int:
    """模拟预备体上的毛刺三角形数：本牙相关、一个顶点磨过一个没动、竖直方向拉长超过 min_span（mm）的面。
    来源：分割把牙面上一小块标成牙龈、或邻面靠近邻牙的薄条没磨到，留在原高度，和磨低了的点连成竖着的长条三角形；
    生成的牙冠要包住它，就会在那里鼓出毛刺。真实预备体（医生磨的）没有这种东西，评分卡和对比页用它标出“毛刺来自测试数据”。
    （12-11 试过在模拟里去掉：牙冠对预备体细节太敏感，整体偏差反而变大，所以只标不改。）"""
    V1 = np.asarray(prep.vertices)
    F = np.asarray(prep.faces)
    up = np.asarray(up, float) / np.linalg.norm(up)
    mv = np.linalg.norm(V1 - np.asarray(original_vertices), axis=1) > 1e-6
    hz = V1[F] @ up
    sp = (labels[F] == fdi).any(1) & mv[F].any(1) & ~mv[F].all(1) & (hz.max(1) - hz.min(1) > min_span)
    return int(sp.sum())

