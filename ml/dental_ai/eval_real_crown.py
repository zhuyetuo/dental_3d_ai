"""真实预备体评测（FDI 16 Crown Dataset = CrownFusion 测试集，真实磨好的 16 号预备体 + 技师设计的牙冠 + 邻牙 15/17 + 对颌）。

和线上完全一样的流程出牙冠（generate_prep_crown + 线上的外表面生成器，由环境变量决定用哪套模型），再和技师牙冠比：
- 整体形状：7 个方向（咬合面、颊、舌、近中、远中、两个斜向）正交投影的轮廓——重合度 IoU、轮廓线平均距离（mm）。
  表面距离平均（RMSE / CD）会把比例、凸点位置这类整体差别冲淡，看图一眼就看得出的差别它不一定反映出来；
- 细节：沿近远中（x）切 15 刀、颊舌（z）切 15 刀、水平（y）切 6 层，逐个剖面比曲线距离；
  x / z 剖面顶部的高度曲线去掉 0.5 mm 以上的低频，剩下的凹凸：起伏幅度（生成 / 技师）和位置相关系数。
数据坐标：y 朝咬合面，x 从近中（15）到远中（17），z 颊舌向，单位 mm（eval_crownfusion）。

    # 出牙冠（可以分片并行：--shard 0/3、1/3、2/3）
    python -m dental_ai.eval_real_crown gen --data ~/zyt/dental_data/crownfusion/CrownFusion --split test --n 60 --out ../runs/real/live
    # 打分 + 两两比较
    python -m dental_ai.eval_real_crown score --data ... --runs ../runs/real/old ../runs/real/live --out ../runs/real/cmp_old_live
    # 对比图（技师 / 各版本：多角度渲染 + 剖面叠加）
    python -m dental_ai.eval_real_crown fig --data ... --runs ../runs/real/old ../runs/real/live --cases 10057 10123 --out ../runs/real/fig
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

VIEWS = {  # 名字: (看的方向 = 从这个方向看过去，屏幕“上”方向)。正交投影的轮廓正反两面一样，所以只取一面 + 四个斜向
    "咬合面": ((0, -1, 0), (0, 0, 1)),
    "颊侧": ((0, 0, -1), (0, 1, 0)),
    "近中": ((1, 0, 0), (0, 1, 0)),
    "斜颊": ((0, -0.7071, -0.7071), (0, 0.7071, -0.7071)),
    "斜舌": ((0, -0.7071, 0.7071), (0, 0.7071, 0.7071)),
    "斜近中": ((0.7071, -0.7071, 0), (0.7071, 0.7071, 0)),
    "斜远中": ((-0.7071, -0.7071, 0), (-0.7071, 0.7071, 0)),
}
SCORE_VER = "2"  # 打分口径变了就改，缓存（每例 score_cache.json）随之失效


def nearest(query: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最近点（距离, 下标）。有 GPU 用 torch 分块算（矩阵乘法找候选、再用差向量算精确距离），没有就多核 KD 树。
    原来单线程 cKDTree：牙冠 20 万面中心对预备体 30 万点要 38 s（一例打分 45 s 里的大头）。"""
    query = np.asarray(query, np.float64)
    ref = np.asarray(ref, np.float64)
    try:
        import torch

        if not torch.cuda.is_available() or os.environ.get("EVAL_GPU", "1") != "1":
            raise ImportError
    except ImportError:
        return cKDTree(ref).query(query, workers=-1)
    c = ref.mean(0)
    R = torch.as_tensor(ref - c, dtype=torch.float32, device="cuda")
    r2 = (R * R).sum(1)
    out_i = torch.empty(len(query), dtype=torch.long, device="cuda")
    Q = torch.as_tensor(query - c, dtype=torch.float32, device="cuda")
    step = max(256, int(2.5e8 // max(len(ref), 1)))
    for s in range(0, len(query), step):
        q = Q[s:s + step]
        d2 = r2[None, :] - 2.0 * (q @ R.T)  # |q|² 每行一样，不影响 argmin
        out_i[s:s + step] = d2.argmin(1)
    idx = out_i.cpu().numpy()
    d = np.linalg.norm(query - ref[idx], axis=1)
    return d, idx


def _cases(data: Path, split: str, n: int, start: int = 0):
    names = sorted(p.name for p in (data / split).iterdir() if p.is_dir())
    return names[start:start + n]


def build_arch(d: Path):
    """局部牙弓（和 scripts/make_cf_demos.py 一样）：上颌 15 / 16 预备体 / 17 + 标签，对颌，技师牙冠，预备体，颈缘线。"""
    from .eval_crownfusion import load_case, margin_loop

    pts, props, prep, crown = load_case(d)
    dent = trimesh.load(d / "dentition_mesh.ply", process=False)
    tree = cKDTree(pts[:, :3])
    up_parts, up_labels, ant_parts = [], [], []
    for b in dent.split(only_watertight=False):
        pr = props[tree.query(b.vertices)[1]]
        side, jaw_k = np.bincount(pr[:, 0] + 1).argmax() - 1, np.bincount(pr[:, 1]).argmax()
        if jaw_k == 1:
            ant_parts.append(b)
            continue
        if np.bincount(pr[:, 2]).argmax() == 1:
            # 预备体用 prep_mesh.ply（完整到颈缘线）。口扫拼接件里的那块去牙龈时被切短了（10514：只到 y −0.2，颈缘线在 −3.2 … −0.3），
            # 用它提组织面，牙冠就短了最多 3 mm（12-01 评测踩过）
            continue
        up_parts.append(b)
        up_labels.append(np.full(len(b.vertices), 15 if side == 1 else 17))
    up_parts.append(prep)
    up_labels.append(np.full(len(prep.vertices), 16))
    mesh = trimesh.util.concatenate(up_parts)
    labels = np.concatenate(up_labels).astype(np.int64)
    ant = trimesh.util.concatenate(ant_parts) if ant_parts else None
    return mesh, labels, ant, crown, prep, margin_loop(prep)


def _patch_arch_frame() -> None:
    """局部牙弓只有 15 / 16 / 17，线上的牙弓坐标系估不出来（要左右两侧的牙）。数据坐标是对齐好的：
    y 朝咬合面，+z 是患者右侧（eval_crownfusion：标准坐标 = (z, x, y)，标准 +x = 上颌患者右侧），
    所以 咬合 = +y、左右（右 → 左）= −z、正中矢状面上的点 ≈ 16 号往舌侧 24 mm。只在原来的估计失败时用。"""
    import sys

    from . import geometry

    orig = geometry.estimate_arch_frame

    def patched(mesh, labels, jaw, **kw):
        # 12-10 起线上自己会在局部牙弓上用邻牙 + 对颌定局部坐标系（geometry.local_arch_frame）；默认评测就走线上的，
        # EVAL_FRAME=dataset 才用下面的数据集坐标（和 12-10 以前的评测结果对比用）
        if os.environ.get("EVAL_FRAME", "local") != "dataset":
            return orig(mesh, labels, jaw, **kw)
        try:
            return geometry.full_arch_frame(mesh, labels, jaw)
        except ValueError:
            c16 = np.asarray(mesh.vertices)[np.asarray(labels) == 16].mean(0)
            return geometry.ArchFrame(origin=c16 + np.array([0.0, 0.0, -24.0]), occlusal=np.array([0.0, 1.0, 0.0]),
                                      lateral=np.array([0.0, 0.0, -1.0]))

    for name, mod in list(sys.modules.items()):
        if name.startswith("dental_ai") and getattr(mod, "estimate_arch_frame", None) is orig:
            mod.estimate_arch_frame = patched


class _Fixed:
    """已经算好的外表面交给 generate_prep_crown（它负责贴颈缘、厚度、邻接、咬合、出口重建、组织面和封闭）。"""

    accepts_prep = True
    accepts_margin = True

    def __init__(self, crown, source):
        self.crown, self.source = crown, source

    def generate(self, ctx, target, margin=None, prep=None):
        from .generation.base import GeneratedTooth

        return GeneratedTooth(fdi=16, crown=self.crown.copy(), method="learned", info={"source": self.source})


_MODELS: dict = {}


def outer_vox(d: Path):
    """11-29 线上 16 号的外表面（和 scripts/make_cf_demos.py 一样）：形状模型在数据坐标里直接出网格（看邻牙、颈缘线、预备体、对颌），
    贴到体素模型的点上，泊松重建 + 技师咬合面库借起伏。局部牙弓上线上的上下文构造跑不通（现存牙太少），所以走这条等价的路。"""
    import torch

    from .eval_crownfusion import load_case, run_case, surface_points
    from .generation import voxel_crown as vc
    from .generation.learned import load_model

    if "shape" not in _MODELS:
        _MODELS["shape"] = load_model(Path(os.environ["PREP_SHAPE_MODEL"]), "cuda")[0]
        _MODELS["vox"] = vc.load(Path(os.environ["PREP_VOXEL_MODEL"]), "cuda")
    pts, props, prep, _ = load_case(d)
    _, outer = run_case(_MODELS["shape"], d, 1.0, True, True, "cuda")
    pp = surface_points(prep, vc.N_PREP, int(d.name) + 1)
    c = vc.crop_center(pp)
    bt = {"prep": torch.tensor(pp - c, dtype=torch.float32)[None],
          "ctx": torch.tensor(np.concatenate([pts[:, :3] - c, (props[:, 1:2] + 1)], 1), dtype=torch.float32)[None]}
    vp, vn = vc.predict_points(_MODELS["vox"], vc.make_inputs(bt, "cuda"))[0]
    vp, vn = vp.float().cpu().numpy() + c, vn.float().cpu().numpy()
    v, f = vc.fit_mesh(np.asarray(outer.vertices), np.asarray(outer.faces), [], vp, 150, 0.5)
    lib_dir = Path(os.environ["PREP_VOXEL_MODEL"]).parent / "occl_library"
    v, f, _ = vc.occlusal_surface(v, f, vp, vn, lib_dir)
    m = trimesh.Trimesh(v, f, process=False)
    if ((m.triangles_center - v.mean(axis=0)) * m.face_normals).sum() < 0:
        m.invert()
    return m


def gen(a) -> None:
    """按线上配置出牙冠：每例写 <out>/<病例>/crown.stl、info.json。--outer vox：外表面走 outer_vox（11-29 线上 16 号的做法）。"""
    from .generation.learned import make_generator
    from .generation.prep_crown import generate_prep_crown
    from .pipeline import _prep_outer_generator
    from .preferences import DesignPreferences
    from .generation import mirror_template  # noqa: F401  (先导入，补丁才能替换它里面的引用)

    _patch_arch_frame()
    # 按步骤关掉牙冠流程的后处理（只为评测拆分每一步的影响）：EVAL_SKIP=contacts,occlusion,taubin
    skip = set(filter(None, os.environ.get("EVAL_SKIP", "").split(",")))
    from .generation import prep_crown as _pc

    if "contacts" in skip:
        _pc.adjust_contacts = lambda *a_, **k_: ({}, [])
    if "occlusion" in skip:
        _pc.adjust_occlusion = lambda *a_, **k_: ({}, [])
    if "taubin" in skip:
        _pc._local_taubin = lambda *a_, **k_: 0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "env.json").write_text(json.dumps({k: v for k, v in os.environ.items()
                                              if k.startswith(("PREP_", "RADIAL_", "VOXEL", "OCCL", "GEN_", "REBUILD", "CONTACT", "TEMPLATE"))},
                                             ensure_ascii=False, indent=1))
    prefs = DesignPreferences()
    if os.environ.get("EVAL_THICK"):  # 只为拆分步骤：EVAL_THICK=0 关掉补冠厚
        import dataclasses
        prefs = dataclasses.replace(prefs, crown_thickness=float(os.environ["EVAL_THICK"]))
    if os.environ.get("EVAL_OCCL"):  # 对颌目标间隙（mm）
        import dataclasses

        prefs = dataclasses.replace(prefs, prep_occlusion_distance=float(os.environ["EVAL_OCCL"]))
    generator = make_generator(template_dir=os.environ.get("TEMPLATE_DIR"), preferences=prefs)
    outer_gen = _prep_outer_generator(generator) if os.environ.get("PREP_OUTER", "mirror") == "learned" else None
    names = _cases(Path(a.data), a.split, a.n, a.start)
    k, m = (int(x) for x in a.shard.split("/"))
    for i, cid in enumerate(names):
        if i % m != k:
            continue
        dst = out / cid
        if (dst / "info.json").exists() and json.loads((dst / "info.json").read_text()).get("ok"):
            continue  # 失败的（显存不够等）重跑
        dst.mkdir(exist_ok=True)
        t0 = time.time()
        try:
            mesh, labels, ant, _, _, margin = build_arch(Path(a.data) / a.split / cid)
            og = outer_gen
            # 来源名字里要有 "voxel"：线上体素路（16 / 26）跳过侧面加厚（prep_crown 里按来源判断），评测要一致
            src = "learned+voxel:形状模型 + 体素精修 + 咬合面库（11-29 线上 16 号）"
            if a.outer == "vox":
                outer = outer_vox(Path(a.data) / a.split / cid)
                outer.export(dst / "outer_raw.ply")
                og = _Fixed(outer, src)
            elif a.outer.startswith("file:"):  # 复用之前算好的外表面（只重跑后半段，对比各步骤）
                outer = trimesh.load(Path(a.outer[5:]) / cid / "outer_raw.ply", process=False)
                outer.export(dst / "outer_raw.ply")
                og = _Fixed(outer, src)
            pc = generate_prep_crown(mesh, labels, "upper", 16, margin, np.array([0.0, 1.0, 0.0]), preferences=prefs, antagonist=ant,
                                     library=getattr(generator, "library", None), outer_generator=og)
            pc.mesh.export(dst / "crown.stl")
            if pc.die is not None:
                pc.die.export(dst / "die.stl")
            info = {"ok": True, "seconds": round(time.time() - t0, 1), "warnings": pc.warnings,
                    **{k2: v for k2, v in pc.info.items() if isinstance(v, (int, float, str, bool, dict))}}
        except Exception as exc:  # noqa: BLE001
            info = {"ok": False, "seconds": round(time.time() - t0, 1), "error": f"{type(exc).__name__}: {exc}"[:300],
                    "trace": traceback.format_exc()[-1500:]}
        (dst / "info.json").write_text(json.dumps(info, ensure_ascii=False, default=str))
        print(cid, info.get("ok"), info.get("seconds"), info.get("error", ""), flush=True)


# ---------------- 打分 ----------------

def outer_part(crown: trimesh.Trimesh, prep: trimesh.Trimesh, tol: float = 0.3) -> trimesh.Trimesh:
    """生成的牙冠是封闭实体：只留外表面，和技师牙冠（外表面）同口径。按朝向分：组织面贴着预备体、法向朝预备体里面；
    外表面法向朝外。原来按“离预备体 0.15 mm 以外”分，颈部贴着预备体的薄壁会被当成组织面去掉，比较时看不见颈部偏薄。"""
    ps, fi = trimesh.sample.sample_surface(prep, 300000, seed=0)
    pn = np.asarray(prep.face_normals)[fi]
    # 预备体法向统一朝外（朝远离预备体中心的一侧占多数）
    if ((np.asarray(ps) - np.asarray(prep.vertices).mean(0)) * pn).sum(1).mean() < 0:
        pn = -pn
    d, j = nearest(crown.triangles_center, ps)
    inner = (d < tol) & ((np.asarray(crown.face_normals) * pn[j]).sum(1) < 0)
    return crown.submesh([np.flatnonzero(~inner)], append=True)


def crop_to_tech_edge(g: trimesh.Trimesh, tech: trimesh.Trimesh, bins: int = 72) -> trimesh.Trimesh:
    """技师牙冠文件（outer_crown.ply）只到它自己的边缘：比颈缘线平均高 0.25 mm、个别高 1.4 mm（颈缘那圈薄边不在文件里）。
    生成的牙冠贴到真实颈缘线，多出的这一圈不该算形状偏差：按方位角（绕 y 轴，y = 咬合方向）只留技师边缘以上的部分。"""
    from trimesh.grouping import group_rows

    e = tech.edges_sorted
    b = np.unique(e[group_rows(e, require_count=1)])
    if not len(b):
        return g
    tv = np.asarray(tech.vertices)
    c = tv.mean(0)
    bt = np.arctan2(tv[b, 2] - c[2], tv[b, 0] - c[0])
    k = np.floor((bt + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    edge = np.full(bins, np.nan)
    for i in range(bins):  # 每个方位格子里技师边缘的高度（取中位，边缘一圈本来就是一条线）
        s = tv[b[k == i], 1]
        if len(s):
            edge[i] = np.median(s)
    idx = np.arange(bins)
    ok = np.isfinite(edge)
    if ok.sum() < bins // 3:
        return g
    edge = np.interp(idx, idx[ok], edge[ok], period=bins)
    tc = g.triangles_center
    th = np.arctan2(tc[:, 2] - c[2], tc[:, 0] - c[0])
    x = (th + np.pi) / (2 * np.pi) * bins - 0.5
    keep = tc[:, 1] >= np.interp(x, idx, edge, period=bins)
    if keep.sum() < 0.5 * len(keep):
        return g
    return g.submesh([np.flatnonzero(keep)], append=True)


def _basis(view):
    d, u = np.asarray(view[0], float), np.asarray(view[1], float)
    d /= np.linalg.norm(d)
    u = u - (u @ d) * d
    u /= np.linalg.norm(u)
    return d, np.cross(u, d), u


def silhouette(m: trimesh.Trimesh, view, lo, n, px: float = 0.05):
    d, r, u = _basis(view)
    p = np.asarray(trimesh.sample.sample_surface(m, 250000, seed=0)[0])
    ij = np.floor((np.stack([p @ r, p @ u], 1) - lo) / px).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < n[0]) & (ij[:, 1] < n[1])
    mask = np.zeros(n, bool)
    mask[ij[ok, 0], ij[ok, 1]] = True
    mask = ndimage.binary_closing(mask, iterations=3)
    return ndimage.binary_fill_holes(mask)


def sil_metrics(gen_m, tech_m, px: float = 0.05) -> dict:
    out = {}
    for name, view in VIEWS.items():
        d, r, u = _basis(view)
        allp = np.vstack([gen_m.vertices, tech_m.vertices])
        pr = np.stack([allp @ r, allp @ u], 1)
        lo = pr.min(0) - 0.5
        n = tuple(np.ceil((pr.max(0) + 0.5 - lo) / px).astype(int) + 1)
        a, b = silhouette(gen_m, view, lo, n, px), silhouette(tech_m, view, lo, n, px)
        iou = (a & b).sum() / max((a | b).sum(), 1)
        ea = a & ~ndimage.binary_erosion(a)
        eb = b & ~ndimage.binary_erosion(b)
        da = ndimage.distance_transform_edt(~eb)[ea] * px
        db = ndimage.distance_transform_edt(~ea)[eb] * px
        out[name] = {"iou": float(iou), "contour_mm": float((da.mean() + db.mean()) / 2) if len(da) and len(db) else np.nan,
                     "contour_p95": float(np.percentile(np.concatenate([da, db]), 95)) if len(da) and len(db) else np.nan,
                     "area_ratio": float(a.sum() / max(b.sum(), 1))}
    return out


def _section_pts(m: trimesh.Trimesh, normal, origin, step: float = 0.03):
    try:
        segs = trimesh.intersections.mesh_plane(m, normal, origin)
    except Exception:  # noqa: BLE001
        return np.zeros((0, 3))
    if len(segs) == 0:
        return np.zeros((0, 3))
    a, b = segs[:, 0], segs[:, 1]
    L = np.linalg.norm(b - a, axis=1)
    k = np.maximum(1, np.ceil(L / step).astype(int))
    t = np.concatenate([np.linspace(0, 1, kk, endpoint=False) for kk in k])
    i = np.repeat(np.arange(len(segs)), k)
    return a[i] + (b[i] - a[i]) * t[:, None]


def _top_profile(p, hcoord, vcoord, lo, hi, step=0.05):
    """剖面顶部（咬合面一侧）的高度曲线：按水平坐标分格取最高点。"""
    bins = np.arange(lo, hi + step, step)
    idx = np.digitize(p @ hcoord, bins) - 1
    h = np.full(len(bins), np.nan)
    ok = (idx >= 0) & (idx < len(bins))
    np.fmax.at(h, idx[ok], (p @ vcoord)[ok])
    return h


def section_metrics(gen_m, tech_m, n_xz: int = 15, n_y: int = 6) -> dict:
    tv = np.asarray(tech_m.vertices)
    lo, hi = tv.min(0), tv.max(0)
    res = {"x": [], "z": [], "y": []}
    detail_amp, detail_corr = [], []
    up = np.array([0.0, 1.0, 0.0])
    for ax, n in (("x", n_xz), ("z", n_xz), ("y", n_y)):
        k = "xyz".index(ax)
        normal = np.eye(3)[k]
        if ax == "y":
            qs = np.linspace(0.35, 0.92, n)  # 只看中上部（颈缘附近由预备体决定）
        else:
            qs = np.linspace(0.12, 0.88, n)
        for q in qs:
            o = lo + (hi - lo) * q
            pg, pt = _section_pts(gen_m, normal, o), _section_pts(tech_m, normal, o)
            if len(pg) < 10 or len(pt) < 10:
                res[ax].append(np.nan)
                continue
            dg = nearest(pg, pt)[0]
            dt = nearest(pt, pg)[0]
            res[ax].append(float((dg.mean() + dt.mean()) / 2))
            if ax != "y":
                hc = np.eye(3)[2 if ax == "x" else 0]  # 剖面里的水平方向
                a0, a1 = lo @ hc, hi @ hc
                hg, ht = _top_profile(pg, hc, up, a0, a1), _top_profile(pt, hc, up, a0, a1)
                ok = np.isfinite(hg) & np.isfinite(ht)
                # 只看咬合面上那一段（顶部 2.5 mm 以内的格子）
                ok &= ht > np.nanmax(ht) - 2.5
                if ok.sum() > 30:
                    sg = ndimage.gaussian_filter1d(np.where(ok, hg, np.nanmean(hg[ok])), 10)  # 10 格 = 0.5 mm
                    st = ndimage.gaussian_filter1d(np.where(ok, ht, np.nanmean(ht[ok])), 10)
                    rg, rt = (hg - sg)[ok], (ht - st)[ok]
                    if rt.std() > 1e-4:
                        detail_amp.append(float(rg.std() / rt.std()))
                        if rg.std() > 1e-4:
                            detail_corr.append(float(np.corrcoef(rg, rt)[0, 1]))
    out = {f"sec_{ax}_mm": float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for ax, v in res.items()}
    out["sec_mm"] = float(np.nanmean([out["sec_x_mm"], out["sec_z_mm"], out["sec_y_mm"]]))
    out["detail_amp_ratio"] = float(np.median(detail_amp)) if detail_amp else np.nan
    out["detail_corr"] = float(np.median(detail_corr)) if detail_corr else np.nan
    return out


def _score_key(run: Path, cid: str) -> str:
    """缓存键：牙冠文件和 info.json 的内容 + 打分口径版本 + 裁剪开关。"""
    import hashlib

    h = hashlib.sha1(f"{SCORE_VER}|{os.environ.get('EVAL_CROP', '1')}".encode())
    for n in ("crown.stl", "crown.ply", "info.json"):
        p = run / cid / n
        if p.exists():
            h.update(n.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def score_case(data: Path, split: str, run: Path, cid: str) -> dict | None:
    cache = run / cid / "score_cache.json"
    key = None
    if os.environ.get("EVAL_CACHE", "1") == "1" and (run / cid / "info.json").exists():
        key = _score_key(run, cid)
        try:
            c = json.loads(cache.read_text())
            if c.get("key") == key:
                return c["row"]
        except (OSError, ValueError, KeyError):
            pass
    try:
        row = _score_case(data, split, run, cid)
    except Exception as exc:  # noqa: BLE001
        return {"case": cid, "ok": False, "error": f"打分出错 {type(exc).__name__}: {exc}"[:200]}
    if key and row is not None and row.get("ok"):
        try:
            cache.write_text(json.dumps({"key": key, "row": row}, ensure_ascii=False, default=float))
        except OSError:
            pass
    return row


def _limit_threads(n: int) -> None:
    """每个打分进程只用 n 个线程（不限的话每个进程开满 64 个，4 个进程互相抢，一半时间耗在内核里）。"""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(n)
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass


def _score_case(data: Path, split: str, run: Path, cid: str) -> dict | None:
    info_p = run / cid / "info.json"
    if not info_p.exists():
        return None
    info = json.loads(info_p.read_text())
    if not info.get("ok"):
        return {"case": cid, "ok": False, "error": info.get("error")}
    from .eval_crownfusion import load_case

    _, _, prep, tech = load_case(data / split / cid)
    f = next((run / cid / n for n in ("crown.stl", "crown.ply") if (run / cid / n).exists()), None)  # crown.ply：进牙冠流程之前的外表面
    if f is None:
        return None
    crown = trimesh.load(f, process=False, force="mesh")
    g = outer_part(crown, prep)
    if os.environ.get("EVAL_CROP", "1") == "1":
        g = crop_to_tech_edge(g, tech)
    sil = sil_metrics(g, tech)
    sec = section_metrics(g, tech)
    pg = np.asarray(trimesh.sample.sample_surface(g, 30000, seed=0)[0])
    pt = np.asarray(trimesh.sample.sample_surface(tech, 30000, seed=0)[0])
    cd = float((nearest(pg, pt)[0].mean() + nearest(pt, pg)[0].mean()) / 2)
    pr = info.get("printable") or {}
    return {"case": cid, "ok": True, "cd_mm": cd, "source": info.get("source"), "warnings": info.get("warnings"),
            "sil_iou": float(np.mean([v["iou"] for v in sil.values()])),
            "sil_contour_mm": float(np.nanmean([v["contour_mm"] for v in sil.values()])),
            "sil": sil, **sec, "seconds": info.get("seconds"), "printable": pr.get("printable"),
            "contacts": info.get("contacts_mm"), "min_thickness": info.get("min_thickness_mm")}


def score(a) -> None:
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in a.runs]
    names = sorted(set.intersection(*[{p.name for p in r.iterdir() if (p / "info.json").exists()} for r in runs]))
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    nthr = max(1, (os.cpu_count() or 4) // max(a.workers, 1))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # spawn 出的子进程启动时就读这些
        os.environ[k] = str(nthr)
    all_rows = {}
    for r in runs:
        # spawn：子进程里要用 CUDA（fork 出来的子进程不能用）
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_limit_threads, initargs=(nthr,)) as ex:
            rows = [x for x in ex.map(score_case, [data] * len(names), [a.split] * len(names), [r] * len(names), names) if x]
        all_rows[r.name] = {x["case"]: x for x in rows}
        (out / f"rows_{r.name}.json").write_text(json.dumps(rows, ensure_ascii=False, default=float))
    keys = ["sil_iou", "sil_contour_mm", "sec_mm", "sec_x_mm", "sec_z_mm", "sec_y_mm", "detail_amp_ratio", "detail_corr", "cd_mm", "seconds"]
    better_high = {"sil_iou", "detail_corr"}
    lines = [f"共同病例 {len(names)}"]
    for r, rows in all_rows.items():
        ok = [x for x in rows.values() if x.get("ok")]
        from collections import Counter

        lines.append(f"== {r}：成功 {len(ok)}/{len(rows)}，可打印 {np.mean([bool(x.get('printable')) for x in ok]):.0%}，"
                     f"外表面来源 {dict(Counter(str(x.get('source'))[:40] for x in ok))}")
        for k in keys:
            v = np.array([x[k] for x in ok if x.get(k) is not None and np.isfinite(x[k])], float)
            if len(v):
                lines.append(f"   {k:18s} 中位 {np.median(v):.3f}  均值 {v.mean():.3f}")
        for vn in VIEWS:
            v = np.array([x["sil"][vn]["contour_mm"] for x in ok], float)
            lines.append(f"   轮廓 {vn:4s} 中位 {np.nanmedian(v):.3f} mm  IoU {np.nanmedian([x['sil'][vn]['iou'] for x in ok]):.3f}")
    rn = list(all_rows)
    for i in range(len(rn)):
        for j in range(i + 1, len(rn)):
            A, B = all_rows[rn[i]], all_rows[rn[j]]
            common = [c for c in names if A.get(c, {}).get("ok") and B.get(c, {}).get("ok")]
            lines.append(f"== 成对 {rn[i]} → {rn[j]}（{len(common)} 例）")
            for k in keys:
                d = np.array([B[c][k] - A[c][k] for c in common if np.isfinite(A[c].get(k, np.nan)) and np.isfinite(B[c].get(k, np.nan))])
                if not len(d):
                    continue
                good = (d > 0.005) if k in better_high else (d < -0.005)
                bad = (d < -0.005) if k in better_high else (d > 0.005)
                if k == "detail_amp_ratio":  # 越接近 1 越好
                    a1 = np.array([abs(np.log(A[c][k])) for c in common if A[c][k] > 0 and B[c][k] > 0])
                    b1 = np.array([abs(np.log(B[c][k])) for c in common if A[c][k] > 0 and B[c][k] > 0])
                    good, bad = (b1 < a1 - 0.02), (b1 > a1 + 0.02)
                lines.append(f"   {k:18s} 差中位 {np.median(d):+.3f}  {rn[j]} 好 {int(good.sum())} / 差 {int(bad.sum())}")
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt)
    print(txt)


# ---------------- 对比图 ----------------

def fig(a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    from .eval_crownfusion import load_case

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in a.runs]
    colors = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
    for cid in a.cases:
        _, _, prep, tech = load_case(data / a.split / cid)
        meshes = [("技师", tech)]
        for r in runs:
            p = r / cid / "crown.stl"
            if p.exists():
                meshes.append((r.name, outer_part(trimesh.load(p, process=False), prep)))
        views = ["咬合面", "颊侧", "近中", "斜颊"]
        n_sec = 3
        fig_, axs = plt.subplots(len(meshes) + 2, len(views), figsize=(4 * len(views), 3.6 * (len(meshes) + 2)), squeeze=False)
        tv = np.asarray(tech.vertices)
        c0 = tv.mean(0)
        for row, (name, m) in enumerate(meshes):
            for col, vn in enumerate(views):
                ax = axs[row, col]
                d, r_, u = _basis(VIEWS[vn])
                L = -0.5 * d + 0.6 * u + 0.4 * r_
                L /= np.linalg.norm(L)
                tri = np.asarray(m.vertices)[np.asarray(m.faces)] - c0
                nrm = np.asarray(m.face_normals)
                keep = nrm @ (-d) > 0
                tri, nrm = tri[keep], nrm[keep]
                o = np.argsort(-(tri.mean(1) @ d))
                tri, nrm = tri[o], nrm[o]
                xy = np.stack([tri @ r_, tri @ u], axis=2)
                sh = np.clip(nrm @ L, 0, 1) ** 1.4 * 0.85 + 0.1
                base = (0.95, 0.9, 0.8) if name == "技师" else (0.82, 0.88, 0.97)
                ax.add_collection(PolyCollection(xy, facecolors=np.clip(np.c_[sh * base[0], sh * base[1], sh * base[2]], 0, 1), edgecolors="none"))
                ax.set_aspect("equal"); ax.axis("off"); ax.autoscale_view()
                ax.set_title(f"{name} {vn}", fontsize=11)
        # 剖面：近远中方向 3 刀（x 法向）、颊舌向 3 刀（z 法向）
        lo, hi = tv.min(0), tv.max(0)
        for srow, ax_k in ((len(meshes), 0), (len(meshes) + 1, 2)):
            for col, q in enumerate(np.linspace(0.25, 0.75, n_sec)):
                ax = axs[srow, col]
                normal = np.eye(3)[ax_k]
                o = lo + (hi - lo) * q
                hc = np.eye(3)[2 if ax_k == 0 else 0]
                for i, (name, m) in enumerate(meshes):
                    p = _section_pts(m, normal, o, 0.02)
                    if len(p):
                        ax.scatter(p @ hc, p[:, 1], s=0.4, c="black" if name == "技师" else colors[(i - 1) % 4], label=name)
                ax.set_aspect("equal")
                ax.set_title(f"{'近远中' if ax_k == 0 else '颊舌向'}剖面 {q:.0%}", fontsize=10)
                if col == 0:
                    ax.legend(markerscale=12, fontsize=8, loc="lower left")
            axs[srow, -1].axis("off")
        fig_.suptitle(f"病例 {cid}（技师 = 米色 / 黑点）", fontsize=13)
        fig_.tight_layout()
        fig_.savefig(out / f"{cid}.png", dpi=70)
        plt.close(fig_)
        print("fig", cid, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--data", required=True)
    g.add_argument("--split", default="test")
    g.add_argument("--n", type=int, default=60)
    g.add_argument("--start", type=int, default=0)
    g.add_argument("--shard", default="0/1")
    g.add_argument("--outer", default="pipeline", help="pipeline / vox / file:<之前的 run 目录>")
    g.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--data", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--workers", type=int, default=16)
    s.add_argument("--out", required=True)
    f = sub.add_parser("fig")
    f.add_argument("--data", required=True)
    f.add_argument("--split", default="test")
    f.add_argument("--runs", nargs="+", required=True)
    f.add_argument("--cases", nargs="+", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gen": gen, "score": score, "fig": fig}[a.cmd](a)


if __name__ == "__main__":
    main()
