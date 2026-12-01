"""网页演示用的示例病例（仓库 demo/ 目录，见 demo/README.md）。

demos.json 里每个示例是一份配置：用哪个原始扫描、去掉哪些牙、哪些牙磨成预备体、是否带标注。
修改版在这里现场生成，不分发（Teeth3DS 是 CC BY-NC-ND 4.0）。
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
from dental_ai.io import parse_obj, save_labels
from dental_ai.synthetic import REAL_PREP_KW, simulate_missing, simulate_preparation

DEMO_DIR = Path(os.environ.get("DEMO_DIR", Path(__file__).resolve().parents[2] / "demo"))


def segmenter_available() -> bool:
    if os.environ.get("SEGMENTER_URL"):
        return True
    models = [os.environ.get(k) for k in ("DEEP_MODEL", "BASELINE_MODEL")]
    return any(m and os.path.exists(m) for m in models)


def _scan_dir(demo: dict) -> Path:
    return DEMO_DIR / ("local/scans" if demo.get("local") else "scans")


def list_demos() -> list[dict]:
    """仓库里的示例（demo/demos.json）+ 本地示例（demo/local/demos.json，不提交，见 scripts/make_demos.py --local）。"""
    demos = []
    for path, local in ((DEMO_DIR / "demos.json", False), (DEMO_DIR / "local" / "demos.json", True)):
        if path.exists():
            demos += [dict(d, local=local) for d in json.loads(path.read_text())]
    ok = segmenter_available()
    out = []
    for d in demos:
        reason = None
        if d.get("precomputed"):  # 离线算好的示例（如局部牙弓）：目录里有 result/report.json 就能用
            if not (DEMO_DIR / "local" / d["precomputed"] / "result" / "report.json").exists():
                reason = "本地示例数据不存在（运行 scripts/make_cf_demos.py）"
        elif not (_scan_dir(d) / f"{d['scan']}.obj.gz").exists():
            reason = "本地示例数据不存在（运行 scripts/make_demos.py --local）"
        elif d.get("requires") == "segmenter" and not ok:
            reason = "需要分割模型（GPU 服务或 CPU 基线）"
        cat = d.get("category")
        if not cat:
            if d.get("labels", True) is False:
                cat = "seg_gen" if (d.get("prepared") or d.get("missing")) else "segment"
            else:
                cat = "generate"
        out.append(dict(d, category=cat, available=reason is None, unavailable_reason=reason))
    return out


def get_demo(demo_id: str) -> dict:
    demo = next((d for d in list_demos() if d["id"] == demo_id), None)
    if demo is None:
        raise KeyError(demo_id)
    return demo


def precomputed_report(demo: dict) -> dict | None:
    """预计算示例的结果报告；普通示例返回 None。"""
    if not demo.get("precomputed"):
        return None
    return json.loads((DEMO_DIR / "local" / demo["precomputed"] / "result" / "report.json").read_text())


def materialize(demo: dict, target_dir: Path) -> dict[str, str]:
    """生成示例病例的文件，返回 {"mesh": 文件名, "labels": 文件名（可能没有）}。"""
    if demo.get("precomputed"):  # 整个目录（含 result/）复制过去
        import shutil

        src = DEMO_DIR / "local" / demo["precomputed"]
        shutil.copytree(src, target_dir, dirs_exist_ok=True)
        files = {"mesh": "mesh.obj"}
        for name in ("labels", "antagonist"):
            for f in src.glob(f"{name}.*"):
                files[name] = f.name
        for f in src.glob("original_*.stl"):
            files[f.stem] = f.name
        return files
    stem = demo["scan"]
    with gzip.open(_scan_dir(demo) / f"{stem}.obj.gz", "rt", encoding="utf-8", errors="replace") as f:
        mesh = parse_obj(f)
    with gzip.open(_scan_dir(demo) / f"{stem}.json.gz", "rt") as f:
        labels = np.asarray(json.load(f)["labels"], dtype=np.int64)
    jaw = demo["jaw"]
    originals = {}
    for fdi in [*demo.get("missing", []), *demo.get("prepared", [])]:  # 被去掉 / 磨成预备体的真牙留一份，网页上可以叠在生成的牙上对比
        if (labels == fdi).any():
            from dental_ai.geometry import tooth_mesh

            tooth_mesh(mesh, labels, fdi).export(target_dir / f"original_{fdi}.stl")
            originals[f"original_{fdi}"] = f"original_{fdi}.stl"
    if demo.get("missing"):
        mesh, labels = simulate_missing(mesh, labels, jaw, demo["missing"])
    for fdi in demo.get("prepared", []):
        # 默认用按 1500 个真实预备体校准的模拟（邻面也磨、咬合面多磨）；示例里写 "prep_sim": "v1" 用原来的
        kw = {} if demo.get("prep_sim") == "v1" else REAL_PREP_KW
        mesh, _ = simulate_preparation(mesh, labels, jaw, fdi, **kw)
    files = {"mesh": "mesh.obj", **originals}
    mesh.export(target_dir / "mesh.obj")  # trimesh 写 OBJ 保留全部顶点，标签仍一一对应
    if demo.get("labels", True):
        save_labels(target_dir / "labels.json", labels, jaw, patient_id=stem)
        files["labels"] = "labels.json"
    else:
        save_labels(target_dir / "gt_labels.json", labels, jaw, patient_id=stem)
        files["gt_labels"] = "gt_labels.json"
    if demo.get("antagonist"):  # 上下颌成对的示例：另一个颌原样当对颌（和主扫描咬合对齐）
        with gzip.open(_scan_dir(demo) / f"{demo['antagonist']}.obj.gz", "rb") as f:
            (target_dir / "antagonist.obj").write_bytes(f.read())
        files["antagonist"] = "antagonist.obj"
    return files

