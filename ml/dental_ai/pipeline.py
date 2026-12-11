"""端到端流程：分割 → 缺牙检测 → 生成缺失牙 → 封底 → 导出。

    python -m dental_ai.pipeline lower.stl --jaw lower --labels lower.json --out out/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .detection.missing import detect_missing
from .fdi import Jaw, arch_order
from .generation.base import GenerationContext, ToothGenerator
from .generation.contacts import adjust_contacts
from .generation.occlusion import adjust_occlusion
from .generation.learned import make_generator
from .generation.mirror_template import MirrorTemplateGenerator
from .generation.prep_crown import generate_prep_crown
from .geometry import estimate_arch_frame, gum_mesh, tooth_mesh
from .io import export_colored_ply, load_mesh, save_labels
from .margin.base_surface import close_with_gum_base
from .margin.cervical import all_cervical_lines, boundary_loops
from .margin.detect import detect_margin, edge_sharpness
from .orientation import OrientedSegmenter
from .preferences import DesignPreferences
from .segmentation.base import LabelFileSegmenter, Segmenter
from .segmentation.numbering import correct_numbering
from .segmentation.postprocess import check_arch_order, merge_split_teeth, remove_small_islands
from .segmentation.remote import RemoteSegmenter


def _prep_outer_generator(generator):
    """预备体牙冠外表面：_prep_outer_generator_base 的生成器；设了 PREP_SDF_MODEL 时用端到端 3D SDF 模型；
    设了 PREP_VOXEL_MODEL 时，上颌第一磨牙改用“形状模型网格贴到体素模型的点上”（generation/voxel_crown.py）；
    设了 PREP_FLOW_MODEL 时，后牙改用扩散生成模型的点 + 调咬合（generation/flow_crown.py），其他牙位 / 出错退回体素路。"""
    g = _prep_outer_generator_base(generator)
    sdf = os.environ.get("PREP_SDF_MODEL")
    if sdf and Path(sdf).is_file():
        from .generation.sdf_crown import SdfCrownGenerator

        return SdfCrownGenerator(g, sdf)
    fb = getattr(g, "fallback", None)
    shape = fb if getattr(fb, "name", "") == "learned" else (g if getattr(g, "name", "") == "learned" else None)
    if shape is None:
        return g
    vox = os.environ.get("PREP_VOXEL_MODEL")
    if vox and Path(vox).is_file():
        from .generation.voxel_crown import VoxelRefinedGenerator

        g = VoxelRefinedGenerator(g, shape, vox)
    flow = os.environ.get("PREP_FLOW_MODEL")  # 扩散生成模型（后牙），不覆盖的牙位 / 出错时退回上面的体素路
    if flow and Path(flow).is_file():
        from .generation.flow_crown import FlowRefinedGenerator

        g = FlowRefinedGenerator(g, shape, flow)
    return g


def _prep_outer_generator_base(generator):
    """预备体牙冠外表面用的生成器：和缺失牙同一个，风格换成 PREP_OUTER_STYLE（默认天然风格，预备体评分卡上不碰对颌）。"""
    import copy

    style = os.environ.get("PREP_OUTER_STYLE", "natural")
    model = os.environ.get("PREP_OUTER_MODEL")  # 预备体外表面单独的扩散模型（如颈缘线条件模型）；不设就和缺失牙同一个
    shape = os.environ.get("PREP_SHAPE_MODEL")  # 预备体外表面单独的形状模型（如颈缘线条件形状模型）
    if getattr(generator, "style", None) is None or (getattr(generator, "style", None) == style and not model and not shape):
        return generator
    g = copy.copy(generator)  # 浅拷贝：共用已经加载的模型，只改风格
    g.style = style
    if model:
        from pathlib import Path as _P

        g.model_path, g._model = _P(model), None
        if os.environ.get("PREP_OUTER_REFINE"):  # 外表面单独设从形状模型出发的程度（"none" = 从噪声开始完整生成）
            v = os.environ["PREP_OUTER_REFINE"]
            g.refine = None if v == "none" else float(v)
    if shape and getattr(g, "fallback", None) is not None:
        from pathlib import Path as _P

        g.fallback = copy.copy(g.fallback)
        g.fallback.model_path, g.fallback._model = _P(shape), None
    return g


def run(
    mesh: trimesh.Trimesh,
    jaw: Jaw,
    segmenter: Segmenter,
    out_dir: str | Path,
    generator: ToothGenerator | None = None,
    antagonist: trimesh.Trimesh | None = None,
    preferences: DesignPreferences | None = None,
    fix_numbering: bool = True,
    prepared_teeth: list[int] | None = None,
    margin_overrides: dict[int, dict] | None = None,
    generate_teeth: list[int] | None = None,
) -> dict:
    """prepared_teeth：预备体牙号，为它们检测颈缘线。
    margin_overrides：人工编辑过的颈缘线 {牙号: {"points": [...], "control": [...]}}，直接沿用，不再自动检测。
    generate_teeth：只生成这些缺失牙；None = 检测到的全部，[] = 只分割不生成。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefs = preferences or DesignPreferences()
    generator = generator or MirrorTemplateGenerator(preferences=prefs)

    labels = segmenter.predict(mesh, jaw)
    orientation = getattr(segmenter, "last", None)
    numbering = None
    merged: list[tuple[int, int]] = []
    if segmenter.postprocess:
        # 编号纠错要在去碎片之前：去碎片会把“同一牙号的第二块”并到邻居里，吞掉被标重号的那颗牙
        if fix_numbering:
            canonical = orientation.apply(mesh).vertices if orientation else None
            numbering = correct_numbering(mesh, labels, jaw, canonical_vertices=canonical)
            labels = numbering.labels
        labels = remove_small_islands(mesh, labels)
        # 一颗牙被分成两个牙号（缺牙间隙闭合的牙列上常见）：合并，空出来的牙号由缺牙检测报出
        labels, merged = merge_split_teeth(mesh, labels, jaw, points=orientation.apply(mesh).vertices if orientation else None)
    save_labels(out / "labels.json", labels, jaw)
    export_colored_ply(out / "segmentation.ply", mesh, labels)

    report: dict = {
        "jaw": jaw,
        "segmenter": segmenter.name,
        "preferences": prefs.to_dict(),
        "orientation": {"symmetry_error_mm": round(orientation.symmetry_error, 3)} if orientation else None,
        "numbering": numbering.to_dict() if numbering else None,
        "teeth": sorted(int(v) for v in np.unique(labels) if v != 0),
        "warnings": check_arch_order(mesh, labels, jaw) + (numbering.warnings if numbering else [])
        + [f"{s} 和 {o} 是同一颗牙被分成了两个牙号，已合并为 {o}；缺的可能是 {s} 也可能是 {o}，请确认牙号" for s, o in merged],
        "missing": [],
        "generated": [],
        "generate_teeth": None if generate_teeth is None else sorted(generate_teeth),
    }
    (out / "cervical_lines.json").write_text(json.dumps(all_cervical_lines(mesh, labels)))

    missing = detect_missing(mesh, labels, jaw)
    report["missing"] = [m.to_dict() for m in missing]

    ctx = GenerationContext(
        mesh=mesh, labels=labels, jaw=jaw, antagonist=antagonist, excluded_donors=frozenset(prepared_teeth or [])
    )
    # 局部牙弓（只有预备体 + 邻牙 + 对颌）时按第一颗预备体的邻牙和对颌定局部坐标系
    up = estimate_arch_frame(mesh, labels, jaw, antagonist=antagonist, target=min(prepared_teeth) if prepared_teeth else None).occlusal
    gum = gum_mesh(mesh, labels)

    margins, report["margins"] = {}, {}
    overrides = margin_overrides or {}
    present = set(report["teeth"])
    sharpness = None
    for fdi in sorted(set(prepared_teeth or [])):
        if fdi in overrides:
            margins[str(fdi)] = {**overrides[fdi], "source": "manual"}
        elif fdi not in present:
            report["warnings"].append(f"预备体 {fdi} 不在分割结果中，无法检测颈缘线")
            continue
        else:
            if sharpness is None:
                sharpness = edge_sharpness(mesh)
            learned = None
            method = os.environ.get("MARGIN_METHOD", "geometric")
            if method in ("learned", "fused"):  # 学习式颈缘线（模拟口扫上训的模型），不行再用几何方法；fused 见下
                try:
                    from .margin.learned import detect_in_scan

                    model_path = os.environ.get("MARGIN_MODEL", str(Path(__file__).resolve().parents[2] / "models/margin/margin.pt"))
                    learned = detect_in_scan(model_path, mesh, labels, fdi)
                except (ValueError, FileNotFoundError, RuntimeError) as exc:
                    report["warnings"].append(f"{fdi} 学习式颈缘线没用上（{exc}），改用几何方法")
            if learned is not None and method == "fused":
                # 融合（11-25）：学习式的线和几何方法的线平均差不到 0.8 mm 才信学习式，再在它附近 0.5 mm 内贴到棱上；
                # 差得多多半是学习式找偏了，用几何。校准过的模拟预备体上颈缘线误差 0.555 → 0.469 mm
                try:
                    geo = detect_margin(mesh, labels, fdi, up=up, sharpness=sharpness)
                    d = (cKDTree(geo.points).query(learned)[0].mean() + cKDTree(learned).query(geo.points)[0].mean()) / 2
                    snap = None
                    if d < float(os.environ.get("MARGIN_FUSE_GATE", "0.8")):
                        snap = detect_margin(mesh, labels, fdi, up=up, sharpness=sharpness, initial=learned,
                                             search_radius=0.5, max_height_diff=0.5)

                    def _loop_len(q):
                        return float(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1).sum())

                    # 来回折的线（比几何线长 30% 以上）不要：11-25 快速对比颈缘线误差 0.469 → 0.445 mm，p90 0.81 → 0.63 mm
                    if snap is not None and \
                            _loop_len(snap.points) < float(os.environ.get("MARGIN_FUSE_LEN", "1.3")) * _loop_len(geo.points):
                        margins[str(fdi)] = {**snap.to_dict(), "method": "fused"}
                    else:
                        margins[str(fdi)] = {**geo.to_dict(), "method": "fused-geometric"}
                        report["warnings"] += geo.warnings
                except ValueError as exc:
                    report["warnings"].append(f"{fdi} 颈缘线检测失败: {exc}")
                    continue
            elif learned is not None:
                margins[str(fdi)] = {"points": learned.tolist(), "source": "auto", "method": "learned", "confidence": None}
            else:
                try:
                    prox = os.environ.get("MARGIN_PROXIMAL", "off")  # 邻面留在分割边界上的距离（mm），如 "2,4"；"off"（默认）不用
                    keep = None if prox == "off" else tuple(float(x) for x in prox.split(","))
                    result = detect_margin(mesh, labels, fdi, up=up, sharpness=sharpness, proximal_keep=keep)
                except ValueError as exc:
                    report["warnings"].append(f"{fdi} 颈缘线检测失败: {exc}")
                    continue
                margins[str(fdi)] = result.to_dict()
                report["warnings"] += result.warnings
        m = margins[str(fdi)]
        report["margins"][str(fdi)] = {"source": m["source"], "confidence": m.get("confidence"), "method": m.get("method")}
    (out / "margins.json").write_text(json.dumps(margins))

    # 预备体牙冠：有颈缘线的预备体
    for key, m in margins.items():
        fdi = int(key)
        if fdi not in present or len(m.get("points") or []) < 4:
            continue
        try:
            crown = generate_prep_crown(
                mesh, labels, jaw, fdi, np.asarray(m["points"]), up, preferences=prefs, antagonist=antagonist,
                excluded_donors=set(prepared_teeth or []),
                library=getattr(generator, "library", None),
                # PREP_OUTER=learned：外表面也用流程的生成器（形状模型 + 扩散），默认还是镜像模板
                outer_generator=_prep_outer_generator(generator) if os.environ.get("PREP_OUTER", "mirror") == "learned" else None,
            )
        except (LookupError, ValueError) as exc:
            report["warnings"].append(f"{fdi} 预备体牙冠生成失败: {exc}")
            continue
        name = f"crown_{fdi}.stl"
        crown.mesh.export(out / name)
        prep_file = {}
        if crown.die is not None and len(crown.die.faces):  # 预备体单独存一份：网页上看牙冠和预备体的贴合
            crown.die.export(out / f"prep_{fdi}.stl")
            prep_file = {"prep_file": f"prep_{fdi}.stl"}
        report["warnings"] += crown.warnings
        report["generated"].append(
            {"fdi": fdi, "file": name, "method": "prep_crown", "watertight": bool(crown.mesh.is_watertight), **prep_file, **crown.info}
        )
    for target in missing:
        if target.kind == "closed":
            continue
        if generate_teeth is not None and target.fdi not in generate_teeth:
            continue
        try:
            tooth = generator.generate(ctx, target)
            # 邻接调整：底边 1 mm 以内的顶点不动，保证封底不受影响
            boundary = tooth.crown.vertices[boundary_loops(tooth.crown)[0]]
            movable = cKDTree(boundary).query(tooth.crown.vertices)[0] > 1.0
            # 只和真正相邻的牙做邻接（连续缺失时，隔着缺失牙的邻牙不算）
            order = arch_order(jaw, include_third_molars=True)
            neighbors = {
                f: tooth_mesh(mesh, labels, f)
                for f in (target.mesial, target.distal)
                if f is not None and abs(order.index(f) - order.index(target.fdi)) == 1
            }
            fit_occlusion = antagonist is not None and prefs.occlusion_distance is not None
            if fit_occlusion:  # 先咬合后邻接：抬高、磨低都沿咬合方向，不影响近远中的距离
                occlusion, occlusion_warnings = adjust_occlusion(tooth.crown, antagonist, up, prefs.occlusion_distance)
                tooth.info.update(occlusion)
                report["warnings"] += [f"{target.fdi} {w}" for w in occlusion_warnings]
            contacts, contact_warnings = adjust_contacts(tooth.crown, neighbors, prefs.contacts_distance, movable)
            if fit_occlusion:  # 邻接调整会把牙面往邻牙方向推，可能又离对颌太近：再磨一遍（只磨不抬）
                again, _ = adjust_occlusion(tooth.crown, antagonist, up, prefs.occlusion_distance, lift=False)
                tooth.info["occlusal_clearance_mm"] = again["occlusal_clearance_mm"]
                tooth.info["occlusal_reduction_mm"] = round(tooth.info.get("occlusal_reduction_mm", 0.0) + again["occlusal_reduction_mm"], 3)
            solid = close_with_gum_base(tooth.crown, gum, up, relief=prefs.gum_relief, taper=prefs.emergence_taper)
            # 封底前要把底边切成扇贝形，而生成牙冠的底边在邻面处正好升到接触点旁边，接触点那一小块常被切掉：评分卡上
            # 流程报告“已到位”的邻面里约两成封底后有 0.15–0.45 mm 的缝。所以封底后在实体上再调一次，底面和虚拟颈缘线不动
            part = np.zeros(len(solid.vertices), dtype=bool)
            part[: solid.metadata["crown_vertices"]] = True
            contacts, contact_warnings = adjust_contacts(solid, neighbors, prefs.contacts_distance, part)
            if fit_occlusion:
                # 封底部分也能往下退：末端牙远中的牙龈升高（磨牙后垫），封底跟着升高会顶进对颌（末端牙评分卡上 13% 的穿入都在这里）
                again, _ = adjust_occlusion(solid, antagonist, up, prefs.occlusion_distance, None, lift=False)
                tooth.info["occlusal_clearance_mm"] = again["occlusal_clearance_mm"]
                tooth.info["occlusal_reduction_mm"] = round(tooth.info.get("occlusal_reduction_mm", 0.0) + again["occlusal_reduction_mm"], 3)
            tooth.info["contacts_mm"] = {str(k): v for k, v in contacts.items()}
            report["warnings"] += contact_warnings
        except (LookupError, ValueError) as exc:
            report["warnings"].append(f"{target.fdi} 生成失败: {exc}")
            continue
        name = f"tooth_{target.fdi}.stl"
        solid.export(out / name)
        report["generated"].append(
            {"fdi": target.fdi, "file": name, "method": tooth.method, "watertight": bool(solid.is_watertight), **tooth.info}
        )

    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="口扫网格 → 分割 → 缺牙检测 → 生成缺失牙")
    p.add_argument("mesh")
    p.add_argument("--jaw", choices=["upper", "lower"], required=True)
    p.add_argument("--labels", help="Teeth3DS 格式标签文件（直接使用，不调用分割模型）")
    p.add_argument("--segmenter-url", help="分割服务地址，如 http://localhost:8001（services/tgnet）")
    p.add_argument("--no-orient", action="store_true", help="调用分割服务前不做朝向归一化（输入已经是标准朝向时使用）")
    p.add_argument("--no-fix-numbering", action="store_true", help="不做编号纠错")
    p.add_argument("--prepared", type=int, nargs="*", default=[], help="预备体牙号，为它们检测颈缘线，如 --prepared 46 36")
    p.add_argument("--antagonist", help="对颌网格，用于咬合约束")
    p.add_argument("--gen-model", help="学习式生成模型（generation/learned.py 训练的 toothgen_open.pt）；不填用对侧镜像 / 模板，也可用环境变量 GEN_MODEL")
    p.add_argument("--templates", help="标准牙模板库目录（<jaw>_<position>.stl，见 models/README.md）")
    p.add_argument("--preferences", help="设计参数 JSON 文件，字段见 dental_ai.preferences")
    p.add_argument("--out", default="out")
    args = p.parse_args()

    if args.labels:
        segmenter: Segmenter = LabelFileSegmenter(args.labels)
    elif args.segmenter_url:
        segmenter = RemoteSegmenter(args.segmenter_url, name="tgnet")
        if not args.no_orient:
            segmenter = OrientedSegmenter(segmenter)
    else:
        p.error("需要 --labels 或 --segmenter-url")
    prefs = DesignPreferences.from_dict(json.loads(Path(args.preferences).read_text()) if args.preferences else None)
    report = run(
        load_mesh(args.mesh),
        args.jaw,
        segmenter,
        args.out,
        generator=make_generator(args.gen_model, template_dir=args.templates, preferences=prefs),
        antagonist=load_mesh(args.antagonist) if args.antagonist else None,
        preferences=prefs,
        fix_numbering=not args.no_fix_numbering,
        prepared_teeth=args.prepared,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
