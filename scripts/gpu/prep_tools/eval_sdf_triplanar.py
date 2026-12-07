"""在固定验证集病例上对比 sdf_crown 模型推理结果与真值的 XYZ 三轴 2D 剖面指标（CUDA 加速）。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dental_ai.generation import sdf_crown as _sc
from dental_ai.generation.sdf_crown import HALF, _SdfDS, build_sdf_unet, make_sdf_inputs, make_sdf_target, set_grid
from dental_ai.generation.volumetric import _surface_nets_rect
from dental_ai.slice_eval import evaluate_triplanar


def _sdf_to_mesh(sdf_3d: torch.Tensor):
    origin = np.array([-HALF, -HALF, -HALF], dtype=np.float64)
    return _surface_nets_rect(sdf_3d, origin, _sc.VOX)


def evaluate_model(ckpt_path: Path, val_dir: Path, n_cases: int = 20, step_mm: float = 0.1) -> dict:
    device = torch.device("cuda")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    set_grid(int(ck.get("grid", 96)))
    model = build_sdf_unet(int(ck.get("f0", 32))).to(device)
    model.load_state_dict(ck["state"])
    model.eval()

    files = sorted(val_dir.glob("*.npz"))[:n_cases]
    per_case = []
    t0 = time.time()

    ds = _SdfDS(files, False)
    with torch.no_grad():
        for idx, f in enumerate(files):
            item = ds[idx]
            prep = torch.from_numpy(item["prep"]).to(device)
            ctx = torch.from_numpy(item["ctx"]).to(device)
            ct = torch.from_numpy(item["ct"]).to(device)
            pos = torch.from_numpy(item["pos"]).to(device)
            nrm = torch.from_numpy(item["nrm"]).to(device)

            x = make_sdf_inputs(prep, ctx, ct, device).unsqueeze(0)
            y = make_sdf_target(pos, nrm, device).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x).float()

            near = (y.abs() < 0.8).float()
            near_l1 = float((near * (pred - y).abs()).sum() / near.sum().clamp(min=1.0))
            p_in, g_in = (pred < 0), (y < 0)
            vol_iou = float((p_in & g_in).sum() / (p_in | g_in).sum().clamp(min=1))

            pm = _sdf_to_mesh(pred[0, 0])
            gm = _sdf_to_mesh(y[0, 0])
            if pm is None or gm is None or len(pm.faces) < 100 or len(gm.faces) < 100:
                continue

            # vox_cache 中 Y 轴是咬合朝上，交换 Y/Z 给 slice_eval 以便 cusp_max_diff 对应真实牙尖高度
            pm_eval = pm.copy()
            gm_eval = gm.copy()
            pm_eval.vertices = pm.vertices[:, [0, 2, 1]]
            gm_eval.vertices = gm.vertices[:, [0, 2, 1]]

            tri = evaluate_triplanar(pm_eval, gm_eval, step_mm=step_mm, use_cuda=True)
            ax = tri["axes"]
            per_case.append({
                "case": f.stem,
                "near_l1_mm": round(near_l1, 4),
                "vol_iou": round(vol_iou, 4),
                "x_mean_mm": ax["x"]["mean_mm"],
                "y_mean_mm": ax["y"]["mean_mm"],
                "z_mean_mm": ax["z"]["mean_mm"],
                "tri_mean_mm": round(float(np.mean([ax["x"]["mean_mm"], ax["y"]["mean_mm"], ax["z"]["mean_mm"]])), 4),
                "tri_p95_mm": round(float(np.mean([ax["x"]["p95_mm"], ax["y"]["p95_mm"], ax["z"]["p95_mm"]])), 4),
                "cusp_abs_diff_mm": round(abs(tri["cusp_max_diff_mm"]), 4),
                "cusp_signed_diff_mm": tri["cusp_max_diff_mm"],
                "cusp_p95_abs_diff_mm": round(abs(tri["cusp_p95_diff_mm"]), 4),
                "cusp_p95_signed_diff_mm": tri["cusp_p95_diff_mm"],
            })

    def avg(key):
        vals = [r[key] for r in per_case if r[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        "ckpt": str(ckpt_path),
        "n_cases": len(per_case),
        "step_mm": step_mm,
        "elapsed_s": round(time.time() - t0, 1),
        "near_l1_mm": avg("near_l1_mm"),
        "vol_iou": avg("vol_iou"),
        "x_mean_mm": avg("x_mean_mm"),
        "y_mean_mm": avg("y_mean_mm"),
        "z_mean_mm": avg("z_mean_mm"),
        "tri_mean_mm": avg("tri_mean_mm"),
        "tri_p95_mm": avg("tri_p95_mm"),
        "cusp_abs_diff_mm": avg("cusp_abs_diff_mm"),
        "cusp_signed_diff_mm": avg("cusp_signed_diff_mm"),
        "cusp_p95_abs_diff_mm": avg("cusp_p95_abs_diff_mm"),
        "cusp_p95_signed_diff_mm": avg("cusp_p95_signed_diff_mm"),
        "per_case": per_case,
    }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--val", type=Path, default=Path("data/vox_cache/val"))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    res = evaluate_model(args.ckpt, args.val, args.n, args.step)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {k: v for k, v in res.items() if k != "per_case"}
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
