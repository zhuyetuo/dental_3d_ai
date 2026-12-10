from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from dental_ai.fdi import arch_order
from dental_ai.io import load_labels, save_labels
from dental_ai.preferences import DesignPreferences

from . import demos, jobs, storage

app = FastAPI(title="Dental 3D AI", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MESH_SUFFIXES = {".stl", ".ply", ".obj"}


def _get_case(case_id: str) -> dict:
    try:
        return storage.load_case(case_id)
    except KeyError:
        raise HTTPException(404, "病例不存在") from None


async def _save_upload(case_id: str, upload: UploadFile, stem: str, allowed: set[str]) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"{upload.filename}: 只支持 {', '.join(sorted(allowed))}")
    name = f"{stem}{suffix}"
    storage.case_path(case_id, name).write_bytes(await upload.read())
    return name


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


def _splineseg_urls() -> list[str]:
    cand = [
        os.environ.get("SPLINESEG_URL"),
        "http://splineseg:8002",
        os.environ.get("SEGMENTER_FUSION_URL"),
    ]
    out: list[str] = []
    for u in cand:
        if u:
            u = u.rstrip("/")
            if u not in out:
                out.append(u)
    return out


def _splineseg_request(path: str, method: str = "GET", timeout: int = 3) -> dict:
    import urllib.request

    last_err: Exception | None = None
    for base in _splineseg_urls():
        try:
            req = urllib.request.Request(f"{base}{path}", data=b"" if method == "POST" else None, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(str(last_err))


@app.get("/api/gpu/splineseg")
def splineseg_status() -> dict:
    try:
        data = _splineseg_request("/health", "GET", timeout=3)
        return {"available": True, **data}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "loaded": False, "gpu_mb": 0, "error": str(exc)}


@app.post("/api/gpu/splineseg/release")
def splineseg_release() -> dict:
    try:
        data = _splineseg_request("/unload", "POST", timeout=15)
        return {"available": True, **data}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"无法释放 splineseg 显存：{exc}") from exc


@app.post("/api/cases", status_code=201)
async def create_case(
    jaw: Literal["upper", "lower"] = Form(...),
    mesh: UploadFile = File(...),
    labels: UploadFile | None = File(None),
    antagonist: UploadFile | None = File(None),
    preferences: str | None = Form(None, description="设计参数 JSON，字段见 dental_ai.preferences.DesignPreferences"),
    prepared: str | None = Form(None, description="预备体牙号，逗号分隔，如 46,36"),
    generate: str | None = Form(None, description="生成哪些缺失牙：auto（默认，检测到的全部）、none（只分割），或牙号逗号分隔"),
) -> dict:
    try:
        prefs = DesignPreferences.from_dict(json.loads(preferences) if preferences else None)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f"设计参数无效: {exc}") from None
    try:
        prepared_teeth = sorted({int(t) for t in (prepared or "").replace("，", ",").split(",") if t.strip()})
    except ValueError:
        raise HTTPException(400, f"预备体牙号格式错误: {prepared}") from None
    _check_teeth(jaw, prepared_teeth)
    generate_teeth = _parse_generate(jaw, generate)
    case = storage.create_case(jaw, prefs.to_dict())
    case["prepared_teeth"] = prepared_teeth
    case["generate_teeth"] = generate_teeth
    files = case["files"]
    files["mesh"] = await _save_upload(case["id"], mesh, "mesh", MESH_SUFFIXES)
    if labels is not None:
        files["labels"] = await _save_upload(case["id"], labels, "labels", {".json"})
    if antagonist is not None:
        files["antagonist"] = await _save_upload(case["id"], antagonist, "antagonist", MESH_SUFFIXES)
    storage.save_case(case)
    return case


COMPARE_DIR = demos.DEMO_DIR / "local" / "compare"


@app.get("/api/compare/{path:path}")
def compare_file(path: str) -> FileResponse:
    """牙冠效果对比页的数据（scripts/make_web_compare.py 离线算好，demo/local/compare/<版本>/）。"""
    base = COMPARE_DIR.resolve()
    f = (base / path).resolve()
    if base not in f.parents or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "no-cache"} if f.suffix == ".json" else None)


@app.get("/api/demos")
def list_demos() -> list[dict]:
    """网页演示用的示例病例（仓库 demo/ 目录）。"""
    return demos.list_demos()


@app.post("/api/demos/{demo_id}", status_code=201)
def create_demo_case(demo_id: str, background: BackgroundTasks) -> dict:
    """用示例病例新建一个病例并开始处理。"""
    try:
        demo = demos.get_demo(demo_id)
    except KeyError:
        raise HTTPException(404, "示例不存在") from None
    if not demo["available"]:
        raise HTTPException(409, demo["unavailable_reason"])
    case = storage.create_case(demo["jaw"], DesignPreferences().to_dict())
    case["files"] = demos.materialize(demo, storage.case_path(case["id"]))
    case["prepared_teeth"] = sorted(demo.get("prepared", []))
    case["demo"] = {"id": demo["id"], "title": demo["title"]}
    report = demos.precomputed_report(demo)
    if report is not None:  # 离线算好的示例：直接是完成状态
        from datetime import datetime, timezone

        case.update(status="done", report=report, finished_at=datetime.now(timezone.utc).isoformat())
        storage.save_case(case)
        return case
    case["status"] = "queued"
    storage.save_case(case)
    jobs.submit(case["id"], background)
    return case


@app.get("/api/cases")
def list_cases() -> list[dict]:
    return storage.list_cases()


@app.get("/api/cases/{case_id}")
def get_case(case_id: str) -> dict:
    return _get_case(case_id)


@app.post("/api/cases/{case_id}/run", status_code=202)
def run_case(case_id: str, background: BackgroundTasks) -> dict:
    case = _get_case(case_id)
    if case["status"] == "running":
        raise HTTPException(409, "任务正在运行")
    case["status"] = "queued"
    storage.save_case(case)
    jobs.submit(case_id, background)
    return case


def _check_teeth(jaw: str, teeth) -> None:
    invalid = sorted(int(t) for t in set(teeth) - set(arch_order(jaw, include_third_molars=True)))
    if invalid:
        raise HTTPException(400, f"{jaw} 不允许的牙号: {invalid}")


def _parse_generate(jaw: str, value: str | None) -> list[int] | None:
    value = (value or "auto").strip().lower()
    if value == "auto":
        return None
    if value == "none":
        return []
    try:
        teeth = sorted({int(t) for t in value.replace("，", ",").split(",") if t.strip()})
    except ValueError:
        raise HTTPException(400, f"生成牙号格式错误: {value}") from None
    _check_teeth(jaw, teeth)
    return teeth


class GenerateUpdate(BaseModel):
    teeth: list[int] | None  # None = 检测到的缺失牙全部生成，[] = 不生成


@app.put("/api/cases/{case_id}/generate")
def update_generate(case_id: str, body: GenerateUpdate) -> dict:
    """选择生成哪些缺失牙。之后调用 /run 重新计算（分割结果沿用）。"""
    case = _get_case(case_id)
    if case["status"] in ("queued", "running"):
        raise HTTPException(409, "任务正在运行，结束后再修改")
    if body.teeth is not None:
        _check_teeth(case["jaw"], body.teeth)
    case["generate_teeth"] = None if body.teeth is None else sorted(set(body.teeth))
    storage.save_case(case)
    return case


@app.post("/api/cases/{case_id}/resegment", status_code=202)
def resegment(case_id: str, background: BackgroundTasks) -> dict:
    """丢掉上传的 / 人工修正的标签，重新用模型自动分割并重新计算（历史版本的标签文件保留）。"""
    case = _get_case(case_id)
    if case["status"] in ("queued", "running"):
        raise HTTPException(409, "任务正在运行")
    case["files"].pop("labels", None)
    case["status"] = "queued"
    storage.save_case(case)
    jobs.submit(case_id, background)
    return case


class PreparedUpdate(BaseModel):
    teeth: list[int]


@app.put("/api/cases/{case_id}/prepared")
def update_prepared(case_id: str, body: PreparedUpdate) -> dict:
    """设置哪些牙是预备体。之后调用 /run 会为新增的预备体自动检测颈缘线。"""
    case = _get_case(case_id)
    if case["status"] in ("queued", "running"):
        raise HTTPException(409, "任务正在运行，结束后再修改")
    _check_teeth(case["jaw"], body.teeth)
    case["prepared_teeth"] = sorted(set(body.teeth))
    storage.save_case(case)
    return case


class MarginLine(BaseModel):
    points: list[list[float]]  # 网格表面上的闭合折线
    control: list[list[float]] | None = None  # 编辑用的控制点


class MarginsUpdate(BaseModel):
    margins: dict[int, MarginLine]


@app.put("/api/cases/{case_id}/margins")
def update_margins(case_id: str, body: MarginsUpdate) -> dict:
    """保存人工编辑的颈缘线。和标签一样按版本保存，第一次修改前保留自动检测结果（margins_model.json）。"""
    case = _get_case(case_id)
    if case["status"] in ("queued", "running"):
        raise HTTPException(409, "任务正在运行，结束后再保存")
    _check_teeth(case["jaw"], body.margins.keys())
    for fdi, line in body.margins.items():
        if len(line.points) < 4 or any(len(p) != 3 for p in line.points):
            raise HTTPException(400, f"{fdi} 的颈缘线至少要 4 个三维点")
    edits = case.setdefault("margin_edits", [])
    auto = storage.case_path(case_id, "result", "margins.json")
    if not edits and auto.exists():
        shutil.copyfile(auto, storage.case_path(case_id, "margins_model.json"))
        case["files"]["margins_model"] = "margins_model.json"
    # 在上一版的基础上合并：没提交的牙保持不变
    previous = {}
    if case["files"].get("margins"):
        previous = json.loads(storage.case_path(case_id, case["files"]["margins"]).read_text())
    merged = {**previous, **{str(k): {**v.model_dump(), "source": "manual"} for k, v in body.margins.items()}}
    version = len(edits) + 1
    name = f"margins_edit_{version:03d}.json"
    storage.case_path(case_id, name).write_text(json.dumps(merged))
    edits.append({"version": version, "file": name, "created_at": datetime.now(timezone.utc).isoformat(), "teeth": sorted(body.margins)})
    case["files"]["margins"] = name
    case["prepared_teeth"] = sorted(set(case.get("prepared_teeth", [])) | set(body.margins))
    storage.save_case(case)
    return case


class LabelsUpdate(BaseModel):
    labels: list[int]


@app.put("/api/cases/{case_id}/labels")
def update_labels(case_id: str, body: LabelsUpdate) -> dict:
    """保存人工修正后的逐顶点标签。之后调用 /run 会用这份标签重新计算下游步骤。

    每次修改保存为新版本（labels_edit_001.json …）；第一次修改前把模型的原始预测另存为
    labels_model.json，“模型预测 → 人工修正”成对保留，用作训练数据。
    """
    case = _get_case(case_id)
    if case["status"] in ("queued", "running"):
        raise HTTPException(409, "任务正在运行，结束后再保存")
    current = storage.case_path(case_id, "result", "labels.json")
    if not current.exists():
        raise HTTPException(409, "还没有分割结果，请先运行")
    base, _ = load_labels(current)
    new = np.asarray(body.labels, dtype=np.int64)
    if len(new) != len(base):
        raise HTTPException(400, f"标签数量 {len(new)} 与顶点数 {len(base)} 不一致")
    valid = {0, *arch_order(case["jaw"], include_third_molars=True)}
    invalid = sorted(int(v) for v in set(np.unique(new).tolist()) - valid)
    if invalid:
        raise HTTPException(400, f"{case['jaw']} 不允许的牙号: {invalid}")

    edits = case.setdefault("label_edits", [])
    if not edits:
        shutil.copyfile(current, storage.case_path(case_id, "labels_model.json"))
        case["files"]["labels_model"] = "labels_model.json"
        case["model_segmenter"] = (case.get("report") or {}).get("segmenter")
    version = len(edits) + 1
    name = f"labels_edit_{version:03d}.json"
    save_labels(storage.case_path(case_id, name), new, case["jaw"], patient_id=case_id)
    edits.append(
        {
            "version": version,
            "file": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "changed_vertices": int((new != base).sum()),
        }
    )
    case["files"]["labels"] = name
    storage.save_case(case)
    return case


class TransformUpdate(BaseModel):
    matrix: list[float]  # 4x4，行优先，作用在原始生成结果上


def _generated_file(case: dict, fdi: int) -> str:
    report = case.get("report") or {}
    item = next((g for g in report.get("generated", []) if g["fdi"] == fdi), None)
    if item is None:
        raise HTTPException(404, f"没有生成 {fdi}")
    return item["file"]


@app.put("/api/cases/{case_id}/generated/{fdi}/transform")
def update_generated_transform(case_id: str, fdi: int, body: TransformUpdate) -> dict:
    """保存生成牙的手动调整（移动、旋转、缩放）。原始生成结果另存为 *.orig.stl，每次都从原始结果变换。"""
    import trimesh

    case = _get_case(case_id)
    if len(body.matrix) != 16:
        raise HTTPException(400, "matrix 需要 16 个数（4x4，行优先）")
    matrix = np.asarray(body.matrix, dtype=float).reshape(4, 4)
    if not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix[:3, :3])) < 1e-6 or np.any(matrix[3] != [0, 0, 0, 1]):
        raise HTTPException(400, "matrix 不是有效的仿射变换")
    name = _generated_file(case, fdi)
    path = storage.case_path(case_id, "result", name)
    original = path.with_name(path.stem + ".orig.stl")
    if not original.exists():
        shutil.copyfile(path, original)
    mesh = trimesh.load(original)
    mesh.apply_transform(matrix)  # 行列式为负（镜像）时 trimesh 会翻转三角形绕序
    mesh.export(path)
    case.setdefault("adjustments", {})[str(fdi)] = {"matrix": body.matrix, "at": datetime.now(timezone.utc).isoformat()}
    case["finished_at"] = datetime.now(timezone.utc).isoformat()  # 文件版本号，前端重新加载
    storage.save_case(case)
    return case


@app.get("/api/cases/{case_id}/export.stl")
def export_generated(case_id: str) -> FileResponse:
    """全部生成牙（缺失牙 + 预备体牙冠，含手动调整）合并成一个 STL。"""
    import trimesh

    case = _get_case(case_id)
    files = [g["file"] for g in (case.get("report") or {}).get("generated", [])]
    if not files:
        raise HTTPException(404, "没有生成结果")
    merged = trimesh.util.concatenate([trimesh.load(storage.case_path(case_id, "result", f)) for f in files])
    out = storage.case_path(case_id, "result", "all_generated.stl")
    merged.export(out)
    return FileResponse(out, media_type="model/stl", filename=f"case_{case_id[:8]}_generated.stl")


@app.get("/api/cases/{case_id}/files/{path:path}")
def get_file(case_id: str, path: str) -> FileResponse:
    _get_case(case_id)
    try:
        file = storage.case_path(case_id, path)
    except KeyError:
        raise HTTPException(404) from None
    if not file.is_file() or file.name == "case.json":
        raise HTTPException(404)
    return FileResponse(file)


_SLICE_MESH_CACHE: dict[str, tuple] = {}


def _load_case_slice_meshes(case_id: str, fdi: int, c: dict):
    import trimesh

    key = f"{case_id}:{fdi}:{c.get('finished_at', '')}"
    if key in _SLICE_MESH_CACHE:
        return _SLICE_MESH_CACHE[key]
    gen_entry = next((g for g in (c.get("report") or {}).get("generated", []) if int(g.get("fdi", 0)) == fdi), None)
    if not gen_entry:
        raise HTTPException(404, f"未找到 {fdi} 号生成牙冠")
    pred_path = storage.case_path(case_id, f"result/{gen_entry['file']}")
    if not pred_path.exists():
        raise HTTPException(404, f"生成牙冠文件不存在: {gen_entry['file']}")
    pred = trimesh.load(str(pred_path), force="mesh", process=False)

    gt = None
    orig_name = (c.get("files") or {}).get(f"original_{fdi}")
    if orig_name:
        op = storage.case_path(case_id, orig_name)
        if op.exists():
            gt = trimesh.load(str(op), force="mesh", process=False)

    prep = None
    prep_file = gen_entry.get("prep_file") or f"prep_{fdi}.stl"
    pp = storage.case_path(case_id, f"result/{prep_file}")
    if pp.exists():
        prep = trimesh.load(str(pp), force="mesh", process=False)

    ant = None
    ant_name = (c.get("files") or {}).get("antagonist")
    if ant_name:
        ap = storage.case_path(case_id, ant_name)
        if ap.exists():
            ant = trimesh.load(str(ap), force="mesh", process=False)

    if len(_SLICE_MESH_CACHE) >= 4:
        _SLICE_MESH_CACHE.pop(next(iter(_SLICE_MESH_CACHE)))
    _SLICE_MESH_CACHE[key] = (pred, gt, prep, ant)
    return pred, gt, prep, ant


@app.get("/api/cases/{case_id}/slices/{fdi}")
def case_triplanar_slices(
    case_id: str,
    fdi: int,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    step: float = 0.25,
    only_contours: bool = False,
) -> dict:
    from dental_ai.slice_eval import evaluate_triplanar, get_slice_contours

    c = storage.load_case(case_id)
    if c is None:
        raise HTTPException(404, "case not found")
    pred, gt, prep, ant = _load_case_slice_meshes(case_id, fdi, c)
    summary = None
    if not only_contours:
        if gt is not None:
            summary = evaluate_triplanar(pred, gt, step_mm=max(0.05, min(1.0, float(step))))
        else:
            bmin, bmax = pred.bounds[0], pred.bounds[1]
            ctr = 0.5 * (bmin + bmax)
            summary = {
                "step_mm": step,
                "bounds_min": [round(float(v), 3) for v in bmin],
                "bounds_max": [round(float(v), 3) for v in bmax],
                "cusp_max_diff_mm": None,
                "cusp_p95_diff_mm": None,
                "axes": {
                    ax: {
                        "n_slices": 0,
                        "min_mm": round(float(bmin[i]), 3),
                        "max_mm": round(float(bmax[i]), 3),
                        "center_mm": round(float(ctr[i]), 3),
                        "mean_mm": None,
                        "p95_mm": None,
                        "max_mm_err": None,
                        "worst_coord_mm": round(float(ctr[i]), 3),
                        "worst_mean_mm": None,
                    }
                    for i, ax in enumerate(("x", "y", "z"))
                },
            }
    bmin = pred.bounds[0] if gt is None else (pred.bounds[0] if summary is None else summary["bounds_min"])
    bmax = pred.bounds[1] if gt is None else (pred.bounds[1] if summary is None else summary["bounds_max"])
    coords = {
        "x": float(x) if x is not None else float(0.5 * (bmin[0] + bmax[0])),
        "y": float(y) if y is not None else float(0.5 * (bmin[1] + bmax[1])),
        "z": float(z) if z is not None else float(0.5 * (bmin[2] + bmax[2])),
    }
    slices = {
        ax: get_slice_contours(pred, gt, ax, coords[ax], prep=prep, antagonist=ant)
        for ax in ("x", "y", "z")
    }
    return {"fdi": fdi, "has_gt": gt is not None, "summary": summary, "slices": slices}
