"""网页“牙冠效果对比”页的数据：每例 真牙冠 / 现网生成 / 对照版本 三栏点云（+ 预备体、对颌、邻牙），和训练效果图同一种查看器。

病例分组：
  固定病例：评分卡 20 人里按牙位挑的 6 颗（每个版本都一样，看同一颗牙随版本怎么变）
  实际病例：真实口扫里真实磨好的预备体（整副牙弓 + 对颌），真值是技师 CAD 设计的牙冠（--real 目录，现在 1 例）
  最好 / 最差：评分卡其余牙里按外形误差（ref_rmse）挑的各 3 颗

输入：
  --cur  现网流程的评分卡网格（eval_prep_crown CARD_DUMP 目录，每颗牙 crown / real / prep / ant / mesial / distal / up）+ crowns.csv
  --ref  对照版本的同样目录（可选，比如体素路）
  --real  真实病例目录（可选；在这里用和网页同一个流程现算）
输出 demo/local/compare/<tag>/（cases.json + 每例 *.bin），并登记到 demo/local/compare/index.json（网页的版本下拉框）。

    PYTHONPATH=ml .venv/bin/python scripts/make_web_compare.py --tag 2026-12-11 --title "..." \
        --cur runs/web_dump/cur --cur-csv runs/web_cur/crowns.csv --ref runs/web_dump/vox --ref-label "体素路（12-09 以前的现网）" \
        --real ~/zyt/dental_data/elosdent_crown_eval
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

ERR_MAX = 0.4  # mm，误差色标上限
RAD_Q = 0.004  # mm，点半径量化一格
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- 点云编码（和训练效果图的查看器同一格式） ----------------
def q16(p):
    return np.clip(np.round(p * 2000), -32767, 32767).astype(np.int16)


def q8(n):
    return np.clip(np.round(n * 127), -127, 127).astype(np.int8)


def nn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a 的每个点到 b 的最近距离（GPU 分块）。"""
    if len(a) == 0 or len(b) == 0:
        return np.full(len(a), 9.0, np.float32)
    A = torch.as_tensor(a, dtype=torch.float32, device=DEV)
    B = torch.as_tensor(b, dtype=torch.float32, device=DEV)
    out = [torch.cdist(A[i:i + 8192], B).min(1).values for i in range(0, len(A), 8192)]
    return torch.cat(out).cpu().numpy()


def radii(p: np.ndarray) -> np.ndarray:
    """每个点的覆盖半径（第 6 近邻距离）→ uint8，查看器按它画点的大小。"""
    P = torch.as_tensor(p, dtype=torch.float32, device=DEV)
    k = min(7, len(P))
    d = torch.cat([torch.cdist(P[i:i + 4096], P).topk(k, largest=False).values[:, -1] for i in range(0, len(P), 4096)])
    return np.clip(np.round(d.cpu().numpy() / RAD_Q), 1, 255).astype(np.uint8)


def write_part(path: Path, P: np.ndarray, N: np.ndarray, E: np.ndarray | None) -> int:
    e8 = np.zeros(len(P), np.uint8) if E is None else np.clip(np.round(E / ERR_MAX * 255), 0, 255).astype(np.uint8)
    path.write_bytes(q16(P).tobytes() + q8(N).tobytes() + e8.tobytes() + radii(P).tobytes())
    return len(P)


def sample(mesh: trimesh.Trimesh, density: float = 140.0, nmax: int = 60_000, nmin: int = 3_000, seed: int = 0):
    """按面积撒点（每 mm² density 个），法向朝外（网格朝向不对时按质心翻）。"""
    n = int(np.clip(mesh.area * density, nmin, nmax))
    p, fi = trimesh.sample.sample_surface(mesh, n, seed=seed)
    nr = np.asarray(mesh.face_normals)[fi]
    if ((p - p.mean(0)) * nr).sum(1).mean() < 0:
        nr = -nr
    return np.asarray(p, float), np.asarray(nr, float)


def _in_polygon(q: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """2D 点是否在多边形内（射线法，向量化）。"""
    x, y = q[:, :1], q[:, 1:2]
    a, b = poly, np.roll(poly, -1, axis=0)
    cross = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-12) + a[:, 0])
    return cross.sum(1) % 2 == 1


def outer_points(crown: trimesh.Trimesh, prep: trimesh.Trimesh | None, seed: int = 1,
                 margin: np.ndarray | None = None, up: np.ndarray | None = None):
    """牙冠外表面的点：去掉组织面。
    有颈缘线时（真实病例）：颈缘线圈住的范围里，同一位置上低于牙冠顶面 0.4 mm 以上的点 = 组织面。
    技师 CAD 牙冠的组织面离口扫预备体约 1 mm（代型间隙 + 扫描配准），按离预备体的距离判断去不干净。
    没有颈缘线时（评分卡）：离预备体 < 0.25 mm 且法向朝向预备体的点。"""
    crown = crown.copy()
    crown.merge_vertices()  # STL 每个三角形各自的顶点：合并后才能统一绕序、让法向都朝外
    trimesh.repair.fix_normals(crown)
    p, nr = sample(crown, seed=seed)
    if margin is not None and up is not None and len(margin) >= 3:
        y = up / np.linalg.norm(up)
        x = np.cross(y, [0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.cross(y, [1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
        q, h = p @ np.stack([x, z]).T, p @ y
        inside = _in_polygon(q, margin @ np.stack([x, z]).T)
        cell = np.floor((q - q.min(0)) / 0.25).astype(np.int64)
        key = cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1]
        top = np.full(key.max() + 1, -np.inf)
        np.maximum.at(top, key, h)
        keep = ~(inside & (h < top[key] - 0.4))
        return p[keep], nr[keep]
    if prep is None or len(prep.vertices) == 0:
        return p, nr
    # 组织面贴着预备体、法向和预备体表面法向相反（指向空腔）；外表面在颈部和预备体重合时法向同向，必须留着。
    # 以前用“离预备体 < 0.06 mm 一律去掉”，把邻接面、颈部这些和预备体重合的外表面也去掉了，网页上看着像掏了洞。
    # 判据：沿法向（朝外）打一条射线，1.5 mm 内打到预备体的才是组织面。外表面的法向背离预备体，永远打不到。
    d = cKDTree(np.asarray(prep.sample(60_000), float)).query(p)[0]
    cand = np.flatnonzero(d < 1.0)
    keep = np.ones(len(p), bool)
    if len(cand):
        o = p[cand] + nr[cand] * 1e-3
        loc, ri, _ = prep.ray.intersects_location(o, nr[cand], multiple_hits=False)
        hit = np.zeros(len(cand), bool)
        hit[ri] = np.linalg.norm(loc - o[ri], axis=1) < 1.5
        keep[cand[hit]] = False
    return p[keep], nr[keep]


def frame(up: np.ndarray, center: np.ndarray, mesial: np.ndarray | None, distal: np.ndarray | None):
    """查看器坐标：y = 咬合方向，x = 近中 → 远中，原点 = 真牙冠中心。返回 f(points) 和 g(normals)。"""
    y = up / np.linalg.norm(up)
    if mesial is not None and distal is not None and len(mesial) and len(distal):
        x = distal.mean(0) - mesial.mean(0)
    else:
        x = np.cross(y, [0.0, 0.0, 1.0])
    x = x - (x @ y) * y
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(y, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    R = np.stack([x, y, z])
    return (lambda P: (np.asarray(P) - center) @ R.T), (lambda N: np.asarray(N) @ R.T)


def crop(mesh: trimesh.Trimesh | None, center: np.ndarray, radius: float) -> trimesh.Trimesh | None:
    if mesh is None or len(mesh.faces) == 0:
        return None
    keep = np.flatnonzero(np.linalg.norm(mesh.triangles_center - center, axis=1) < radius)
    return mesh.submesh([keep], append=True) if len(keep) else None


def export_case(wd: Path, idx: int, group: str, name: str, parts: dict, up: np.ndarray, metrics: dict, ref_label: str | None) -> dict:
    """parts: gt / rec / ref（牙冠网格）、prep、ant、mesial、distal（可缺）。"""
    gt_m = parts["gt"]
    prep = parts.get("prep")
    mk = {"margin": parts.get("margin"), "up": up}
    # 技师 CAD 牙冠是实体：和生成的一样去掉组织面；评分卡的真值（原来的牙）法向朝外、离预备体远，这一步对它不起作用
    gp, gn = outer_points(gt_m, prep, seed=0, **mk)
    center = gp.mean(0)
    mes = np.asarray(parts["mesial"].vertices) if parts.get("mesial") is not None else None
    dis = np.asarray(parts["distal"].vertices) if parts.get("distal") is not None else None
    fp, fn = frame(up, center, mes, dis)
    rp, rn = outer_points(parts["rec"], prep, **mk)
    n = {}
    e_rec = nn(rp, gp)
    e_gt = nn(gp, rp)
    n["gt"] = write_part(wd / f"{idx}_gt.bin", fp(gp), fn(gn), e_gt)
    n["rec"] = write_part(wd / f"{idx}_rec.bin", fp(rp), fn(rn), e_rec)
    out = {"i": idx, "group": group, "name": name, "n": n, **metrics,
           "cd": round(float((e_rec.mean() + e_gt.mean()) / 2), 4),
           "p90": round(float(np.quantile(e_rec, 0.9)), 3), "hole": round(float((e_gt > 0.3).mean()), 4)}
    if parts.get("ref") is not None:
        vp, vn = outer_points(parts["ref"], prep, seed=2, **mk)
        e_v, e_gv = nn(vp, gp), nn(gp, vp)
        n["vox"] = write_part(wd / f"{idx}_vox.bin", fp(vp), fn(vn), e_v)
        out["vox_cd"] = round(float((e_v.mean() + e_gv.mean()) / 2), 4)
    if prep is not None:
        pc = crop(prep, center, 9.0)
        if pc is not None:
            pp, pn = sample(pc, density=60, nmax=25_000, seed=3)
            n["prep"] = write_part(wd / f"{idx}_prep.bin", fp(pp), fn(pn), None)
    for key, dens in (("ant", 50), ("mesial", 40), ("distal", 40)):
        m = crop(parts.get(key), center, 9.0)
        if m is not None and len(m.faces) > 50:
            p, nr = sample(m, density=dens, nmax=30_000, seed=4)
            n[key] = write_part(wd / f"{idx}_{key}.bin", fp(p), fn(nr), None)
    return out


# ---------------- 评分卡网格（模拟预备体，真值 = 原来的牙） ----------------
def load_dump(d: Path) -> dict:
    out = {}
    for nm in ("crown", "real", "ant", "mesial", "distal", "prep"):
        f = d / f"{nm}.ply"
        out[nm] = trimesh.load(f, process=False) if f.exists() else None
    out["up"] = np.load(d / "up.npy")
    return out


def card_rows(csv_path: Path) -> dict:
    rows = {}
    for r in csv.DictReader(open(csv_path)):
        if r.get("kind") == "auto" and not r.get("error"):
            rows[(r["patient"], int(r["fdi"]))] = r
    return rows


def fnum(r, k):
    try:
        v = float(r.get(k, ""))
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def card_metrics(r: dict) -> dict:
    m = {"rmse": fnum(r, "ref_rmse"), "occl": fnum(r, "occl_clearance"), "mes": fnum(r, "mesial_gap"), "dis": fnum(r, "distal_gap"),
         "thick": fnum(r, "min_thickness"), "printable": r.get("printable") == "True", "source": r.get("source", ""),
         "room": fnum(r, "occl_room"), "prep_spikes": int(fnum(r, "prep_spikes") or 0)}
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}


def kind_of(fdi: int) -> str:
    return "磨牙" if fdi % 10 >= 6 else "前磨牙"


def pick_card(rows: dict, cur: Path, n_fixed: int = 6, n_best: int = 3, n_worst: int = 3):
    keys = sorted(k for k in rows if (cur / f"{k[0]}_{k[1]}_auto" / "crown.ply").exists())
    molar = [k for k in keys if k[1] % 10 >= 6]
    pre = [k for k in keys if k[1] % 10 < 6]
    take = lambda L, m: [L[int(i)] for i in np.linspace(0, len(L) - 1, m)] if len(L) >= m else L  # noqa: E731
    fixed = take(molar, n_fixed // 2) + take(pre, n_fixed - n_fixed // 2)
    rest = sorted((k for k in keys if k not in fixed and fnum(rows[k], "ref_rmse") is not None), key=lambda k: fnum(rows[k], "ref_rmse"))
    return fixed, rest[:n_best], rest[::-1][:n_worst]


# ---------------- 实际病例（真实预备体 + 技师 CAD 牙冠，整副牙弓） ----------------
# 目录里每例：upper_scan.stl / antagonist_scan.stl（真实口扫）、cad_crown.stl（技师设计的牙冠，真值）、geometry.json（咬合方向）、
# margin_corrected/labels.json + margins.json（人工核对过的牙号和颈缘线，只用扫描本身定的，不看 CAD 牙冠）。
# FDI 16 Crown Dataset 只有三颗牙的局部牙弓，线上流程估不了牙弓坐标系，跑不了，所以不在这里。
def real_cases(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if (d / "cad_crown.stl").exists() and (d / "margin_corrected" / "margins.json").exists())


def register_truth(cad: trimesh.Trimesh, rec: trimesh.Trimesh, prep: trimesh.Trimesh):
    """技师 CAD 牙冠文件和口扫不在同一个坐标系里（case_001 是上下颠倒的：开口朝对颌）。
    试 不翻 / 绕三根轴各转 180°，每种先把质心对到生成牙冠上、再刚体 ICP 到生成牙冠外形，取残差最小的。
    之后再独立核对：配准后 CAD 组织面应贴着预备体。只刚体变换，不缩放，形状本身不动。"""
    c0 = cad.vertices.mean(0)
    tgt = np.asarray(trimesh.sample.sample_surface(rec, 30000, seed=1)[0])  # 点云目标（KD 树），比对网格求最近点快得多
    best = None
    for axis in (None, [1, 0, 0], [0, 1, 0], [0, 0, 1]):
        T = np.eye(4) if axis is None else trimesh.transformations.rotation_matrix(np.pi, axis, c0)
        T = trimesh.transformations.translation_matrix(rec.vertices.mean(0) - c0) @ T
        src = trimesh.transform_points(np.asarray(trimesh.sample.sample_surface(cad, 6000, seed=0)[0]), T)
        M, _, cost = trimesh.registration.icp(src, tgt, max_iterations=80, reflection=False, scale=False)
        if best is None or cost < best[0]:
            best = (cost, M @ T, axis)
    out = cad.copy()
    out.apply_transform(best[1])
    pts = np.asarray(out.sample(20000))
    dprep = cKDTree(np.asarray(prep.sample(60000))).query(pts)[0]
    print(f"truth registration: flip axis {best[2]}, icp cost {best[0]:.3f}, CAD pts within 0.5 mm of prep {float((dprep < 0.5).mean()):.3f}", flush=True)
    return out


def real_build(d: Path, with_ref: bool):
    """一例真实病例：和网页同一个流程（pipeline.run）出现网牙冠；with_ref 时再不设 PREP_FLOW_MODEL 跑一遍当对照。"""
    import tempfile

    from dental_ai.eval_generation import _Fixed
    from dental_ai.generation.learned import make_generator
    from dental_ai.geometry import tooth_mesh
    from dental_ai.io import load_labels, load_mesh
    from dental_ai.pipeline import run

    upper = load_mesh(d / "upper_scan.stl")
    lower = load_mesh(d / "antagonist_scan.stl")
    labels, _ = load_labels(d / "margin_corrected" / "labels.json")
    margins = json.loads((d / "margin_corrected" / "margins.json").read_text())
    fdi = int(next(iter(margins)))
    up = np.asarray(json.loads((d / "geometry.json").read_text())["opposing_direction"], float)
    gen = make_generator(os.environ.get("GEN_MODEL", str(ROOT / "models/generation/toothgen_open.pt")))
    out = {"gt": trimesh.load(d / "cad_crown.stl", process=False), "prep": tooth_mesh(upper, labels, fdi), "ant": lower, "up": up,
           "mesial": tooth_mesh(upper, labels, fdi - 1) if (labels == fdi - 1).any() else None,
           "distal": tooth_mesh(upper, labels, fdi + 1) if (labels == fdi + 1).any() else None, "fdi": fdi,
           "margin": np.asarray(margins[str(fdi)]["points"], float)}
    warns = []
    flow = os.environ.get("PREP_FLOW_MODEL")
    for key in ("rec", "ref") if with_ref else ("rec",):
        if key == "ref":
            os.environ.pop("PREP_FLOW_MODEL", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rep = run(upper, "upper", _Fixed(labels), tmp, generator=gen, antagonist=lower, prepared_teeth=[fdi], generate_teeth=[],
                          margin_overrides={fdi: {"points": margins[str(fdi)]["points"]}})
                g = next((x for x in rep["generated"] if x["fdi"] == fdi), None)
                if g is None:
                    raise RuntimeError("没生成：" + "; ".join(rep["warnings"])[:200])
                out[key] = trimesh.load(Path(tmp) / g["file"], process=False)
                if key == "rec":
                    warns = [w for w in rep["warnings"] if str(fdi) in w]
                    out["source"] = g.get("source", "")
        except Exception as exc:  # noqa: BLE001
            print("real fail", d.name, key, type(exc).__name__, exc, flush=True)
            if key == "rec":
                return None, []
        finally:
            if flow is not None:
                os.environ["PREP_FLOW_MODEL"] = flow
    out["gt"] = register_truth(out["gt"], out["rec"], out["prep"])
    return out, warns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--cur", type=Path, required=True)
    ap.add_argument("--cur-csv", type=Path, required=True)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--ref-label", default="对照版本")
    ap.add_argument("--real", type=Path, help="真实病例目录（每例一个子目录，格式见 real_cases）")
    ap.add_argument("--out", type=Path, default=ROOT / "demo" / "local" / "compare")
    a = ap.parse_args()
    wd = a.out / a.tag
    wd.mkdir(parents=True, exist_ok=True)
    rows = card_rows(a.cur_csv)
    fixed, best, worst = pick_card(rows, a.cur)
    meta = []
    plan = [("固定病例", k) for k in fixed]
    plan_tail = [("最好", k) for k in best] + [("最差", k) for k in worst]
    i = 0
    for group, (pid, fdi) in plan:
        meta_i = card_case(a, wd, i, group, pid, fdi, rows)
        if meta_i:
            meta.append(meta_i)
            i += 1
    if a.real:
        for d in real_cases(a.real):
            parts, warns = real_build(d, a.ref is not None)
            if parts is None:
                continue
            fdi = parts.pop("fdi")
            m = {"source": parts.pop("source", ""), "warnings": warns[:6], "real": True}
            meta.append(export_case(wd, i, "实际病例", f"{kind_of(fdi)} {fdi} · 真实预备体 {d.name}", parts, parts.pop("up"), m, a.ref_label))
            print(json.dumps({"case": meta[-1]["name"], "cd": meta[-1]["cd"], "vox_cd": meta[-1].get("vox_cd")}, ensure_ascii=False), flush=True)
            i += 1
    for group, (pid, fdi) in plan_tail:
        meta_i = card_case(a, wd, i, group, pid, fdi, rows)
        if meta_i:
            meta.append(meta_i)
            i += 1
    (wd / "cases.json").write_text(json.dumps({
        "tag": a.tag, "title": a.title, "err_max": ERR_MAX, "rad_q": RAD_Q,
        "labels": {"gt": "真牙冠", "rec": "现网生成", "vox": a.ref_label if a.ref else None},
        "made": datetime.now().strftime("%Y-%m-%d %H:%M"), "cases": meta}, ensure_ascii=False))
    idx_p = a.out / "index.json"
    idx = json.loads(idx_p.read_text()) if idx_p.exists() else []
    idx = [x for x in idx if x["tag"] != a.tag] + [{"tag": a.tag, "title": a.title, "made": datetime.now().strftime("%Y-%m-%d %H:%M"), "n": len(meta)}]
    idx_p.write_text(json.dumps(idx, ensure_ascii=False, indent=1))
    print("wrote", wd, len(meta), "cases")


def card_case(a, wd: Path, i: int, group: str, pid: str, fdi: int, rows: dict) -> dict | None:
    """显卡被别的任务占满时（out of memory）等一会儿重试，不让病例悄悄少掉。"""
    import time

    import torch

    for attempt in range(4):
        out = _card_case(a, wd, i, group, pid, fdi, rows)
        if out != "oom":
            return out
        torch.cuda.empty_cache()
        time.sleep(30 * (attempt + 1))
    return None


def _card_case(a, wd: Path, i: int, group: str, pid: str, fdi: int, rows: dict):
    d = a.cur / f"{pid}_{fdi}_auto"
    try:
        cur = load_dump(d)
        parts = {"gt": cur["real"], "rec": cur["crown"], "prep": cur["prep"], "ant": cur["ant"], "mesial": cur["mesial"], "distal": cur["distal"]}
        if a.ref and (a.ref / d.name / "crown.ply").exists():
            parts["ref"] = trimesh.load(a.ref / d.name / "crown.ply", process=False)
        m = card_metrics(rows[(pid, fdi)])
        name = f"{kind_of(fdi)} {fdi} · {pid}"
        out = export_case(wd, i, group, name, parts, cur["up"], m, a.ref_label)
        print(json.dumps({"case": name, "group": group, "cd": out["cd"], "vox_cd": out.get("vox_cd")}, ensure_ascii=False), flush=True)
        return out
    except Exception as exc:  # noqa: BLE001
        print("case fail", pid, fdi, type(exc).__name__, str(exc).splitlines()[0][:200], flush=True)
        return "oom" if "out of memory" in str(exc) else None


if __name__ == "__main__":
    main()
