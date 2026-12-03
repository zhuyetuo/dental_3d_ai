"""XYZ 三轴 CT 式 2D 剖面对比评测模块（纯 numpy + trimesh，不依赖 torch）。

功能：
1. 沿 X / Y / Z 三个正交轴面以指定步长（默认 0.1 mm，可细到 0.01 mm）截取生成牙冠与原始牙的精确 2D 轮廓线。
2. 计算三轴 2D 轮廓误差（均值、P95、最大值、最差切片位置）以及关键临床指标：
   - 牙尖峰高差（pred_max_z - gt_max_z，负值表示牙尖偏矮）
   - 咬合面顶部 5% 高度差
   - 邻接区（中间高度带）轮廓误差
3. 提供单层三轴 2D 切片轮廓导出（供 Web 端 CT 式交互剖面对比器实时渲染）。

CLI 用法：
    python -m dental_ai.slice_eval --pred crown_46.stl --gt original_46.stl [--step 0.1] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

AXIS_INFO = {
    "x": (0, (1, 2), np.array([1.0, 0.0, 0.0])),  # X 切片 → (Y, Z) 平面
    "y": (1, (0, 2), np.array([0.0, 1.0, 0.0])),  # Y 切片 → (X, Z) 平面
    "z": (2, (0, 1), np.array([0.0, 0.0, 1.0])),  # Z 切片 → (X, Y) 平面
}


def _slice_segments_2d(mesh: trimesh.Trimesh | None, axis: str, coord: float) -> np.ndarray:
    """纯向量化 NumPy 正交平面求交，返回 (M, 2, 2) 的 2D 线段数组 [(u1,v1), (u2,v2)]（< 1 ms/层）。"""
    if mesh is None or len(mesh.faces) == 0:
        return np.zeros((0, 2, 2), dtype=np.float32)
    ax_idx, (u_idx, v_idx), _ = AXIS_INFO[axis]
    bmin, bmax = mesh.bounds
    if coord < bmin[ax_idx] - 1e-4 or coord > bmax[ax_idx] + 1e-4:
        return np.zeros((0, 2, 2), dtype=np.float32)
    # 缓存三角形顶点视图
    tris = getattr(mesh, "_cached_tris_f32", None)
    if tris is None:
        tris = np.asarray(mesh.vertices[mesh.faces], dtype=np.float32)
        mesh._cached_tris_f32 = tris
    d = tris[:, :, ax_idx] - np.float32(coord)
    # 轻微扰动恰好落在平面上的顶点，避免退化共面
    d = np.where(d == 0.0, np.float32(1e-7), d)
    pos = d > 0.0
    npos = pos.sum(axis=1)
    hit = (npos == 1) | (npos == 2)
    if not hit.any():
        return np.zeros((0, 2, 2), dtype=np.float32)
    t = tris[hit]
    dh = d[hit]
    ph = pos[hit]
    # 找到孤立顶点（与另外两个顶点异号的那一个），交点就在它连向另外两点的两条边上
    lone_is_pos = npos[hit] == 1
    lone_mask = np.where(lone_is_pos[:, None], ph, ~ph)
    # 按每个三角形里 lone 顶点的索引 (0, 1, 2) 重排为 (a, b, c)，其中 a 是孤立顶点
    i0 = np.argmax(lone_mask, axis=1)
    i1 = (i0 + 1) % 3
    i2 = (i0 + 2) % 3
    rows = np.arange(len(t))
    va, vb, vc = t[rows, i0], t[rows, i1], t[rows, i2]
    da, db, dc = dh[rows, i0], dh[rows, i1], dh[rows, i2]
    tab = (da / (da - db))[:, None]
    tac = (da / (da - dc))[:, None]
    p1 = va + tab * (vb - va)
    p2 = va + tac * (vc - va)
    return np.stack([p1[:, [u_idx, v_idx]], p2[:, [u_idx, v_idx]]], axis=1).astype(np.float32)


def _segments_to_points(segs: np.ndarray, spacing: float = 0.1) -> np.ndarray:
    """把 2D 线段均匀重采样为点云，便于计算稳定的 2D 轮廓距离。"""
    if len(segs) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    p0 = segs[:, 0, :]
    p1 = segs[:, 1, :]
    lens = np.linalg.norm(p1 - p0, axis=1)
    pts = [p0, p1]
    long_mask = lens > spacing
    if long_mask.any():
        for a, b, L in zip(p0[long_mask], p1[long_mask], lens[long_mask]):
            k = int(min(32, np.ceil(L / spacing)))
            if k > 1:
                t = np.linspace(0.0, 1.0, k + 1, dtype=np.float32)[1:-1, None]
                pts.append(a[None, :] * (1.0 - t) + b[None, :] * t)
    return np.concatenate(pts, axis=0)


def _contour_metrics_2d(pred_segs: np.ndarray, gt_segs: np.ndarray, axis: str) -> dict[str, float | None]:
    """计算单张 2D 切片上 pred 与 gt 轮廓的对称距离与峰高差。"""
    p_pts = _segments_to_points(pred_segs)
    g_pts = _segments_to_points(gt_segs)
    if len(p_pts) == 0 or len(g_pts) == 0:
        return {"mean_mm": None, "p95_mm": None, "max_mm": None, "top_diff_mm": None}
    d_pg, _ = cKDTree(g_pts).query(p_pts)
    d_gp, _ = cKDTree(p_pts).query(g_pts)
    d_all = np.concatenate([d_pg, d_gp])
    # 对于 X/Y 剖面，第二维 v 是 Z 轴（咬合高度方向），可直接测该切面的最高点高度差
    top_diff = None
    if axis in ("x", "y"):
        top_diff = float(p_pts[:, 1].max() - g_pts[:, 1].max())
    return {
        "mean_mm": round(float(d_all.mean()), 4),
        "p95_mm": round(float(np.percentile(d_all, 95)), 4),
        "max_mm": round(float(d_all.max()), 4),
        "top_diff_mm": round(top_diff, 4) if top_diff is not None else None,
    }




def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _slice_points_2d_gpu(tris: "torch.Tensor", ax_idx: int, u_idx: int, v_idx: int, coord: float) -> "torch.Tensor":
    """GPU 向量化正交平面求交：返回 (P, 2) 的 2D 轮廓采样点（线段两端点+中点）。"""
    import torch

    d = tris[:, :, ax_idx] - coord
    d = torch.where(d == 0.0, torch.full_like(d, 1e-7), d)
    pos = d > 0.0
    npos = pos.sum(dim=1)
    hit = (npos == 1) | (npos == 2)
    if not hit.any():
        return tris.new_zeros((0, 2))
    t = tris[hit]
    dh = d[hit]
    ph = pos[hit]
    lone_mask = torch.where((npos[hit] == 1)[:, None], ph, ~ph)
    i0 = lone_mask.to(torch.int64).argmax(dim=1)
    i1 = (i0 + 1) % 3
    i2 = (i0 + 2) % 3
    rows = torch.arange(t.shape[0], device=t.device)
    va, vb, vc = t[rows, i0], t[rows, i1], t[rows, i2]
    da, db, dc = dh[rows, i0], dh[rows, i1], dh[rows, i2]
    tab = (da / (da - db)).unsqueeze(1)
    tac = (da / (da - dc)).unsqueeze(1)
    p1 = (va + tab * (vb - va))[:, [u_idx, v_idx]]
    p2 = (va + tac * (vc - va))[:, [u_idx, v_idx]]
    mid = 0.5 * (p1 + p2)
    return torch.cat([p1, mid, p2], dim=0)


def _evaluate_triplanar_cuda(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh,
    step_mm: float = 0.1,
) -> dict[str, Any]:
    """CUDA 加速版 XYZ 三轴 2D 剖面扫描评测（0.1 mm ~300 层约百毫秒，0.01 mm ~3000 层约 1-2 秒）。"""
    import torch

    device = torch.device("cuda")
    bmin = np.minimum(pred.bounds[0], gt.bounds[0])
    bmax = np.maximum(pred.bounds[1], gt.bounds[1])
    center = 0.5 * (bmin + bmax)

    pred_z = pred.vertices[:, 2]
    gt_z = gt.vertices[:, 2]
    cusp_max_diff = float(pred_z.max() - gt_z.max())
    cusp_p95_diff = float(np.percentile(pred_z, 95) - np.percentile(gt_z, 95))

    p_tris = torch.from_numpy(np.asarray(pred.vertices[pred.faces], dtype=np.float32)).to(device)
    g_tris = torch.from_numpy(np.asarray(gt.vertices[gt.faces], dtype=np.float32)).to(device)

    axes_summary: dict[str, Any] = {}
    with torch.no_grad():
        for axis in ("x", "y", "z"):
            ax_idx, (u_idx, v_idx), _ = AXIS_INFO[axis]
            lo = float(bmin[ax_idx]) + step_mm * 0.5
            hi = float(bmax[ax_idx]) - step_mm * 0.5
            coords = [float(center[ax_idx])] if hi <= lo else np.arange(lo, hi, step_mm).tolist()

            # 预存每三角形在当前轴上的 [min, max] 区间，快速筛掉不相交的三角形
            p_lo = p_tris[:, :, ax_idx].amin(dim=1)
            p_hi = p_tris[:, :, ax_idx].amax(dim=1)
            g_lo = g_tris[:, :, ax_idx].amin(dim=1)
            g_hi = g_tris[:, :, ax_idx].amax(dim=1)

            means, p95s, maxs = [], [], []
            worst_mean = -1.0
            worst_coord = float(center[ax_idx])

            for c in coords:
                pm = (p_lo <= c) & (p_hi >= c)
                gm = (g_lo <= c) & (g_hi >= c)
                if not (pm.any() and gm.any()):
                    continue
                p_pts = _slice_points_2d_gpu(p_tris[pm], ax_idx, u_idx, v_idx, c)
                g_pts = _slice_points_2d_gpu(g_tris[gm], ax_idx, u_idx, v_idx, c)
                if p_pts.shape[0] == 0 or g_pts.shape[0] == 0:
                    continue
                # 超密切片上限下采样，防止 cdist 显存峰值过大
                if p_pts.shape[0] > 4096:
                    p_pts = p_pts[:: (p_pts.shape[0] // 4096 + 1)]
                if g_pts.shape[0] > 4096:
                    g_pts = g_pts[:: (g_pts.shape[0] // 4096 + 1)]
                dist = torch.cdist(p_pts, g_pts)
                d_pg = dist.amin(dim=1)
                d_gp = dist.amin(dim=0)
                d_all = torch.cat([d_pg, d_gp], dim=0)
                m_val = float(d_all.mean().item())
                p95_val = float(torch.quantile(d_all, 0.95).item())
                mx_val = float(d_all.max().item())
                means.append(m_val)
                p95s.append(p95_val)
                maxs.append(mx_val)
                if m_val > worst_mean:
                    worst_mean = m_val
                    worst_coord = c

            axes_summary[axis] = {
                "n_slices": len(means),
                "min_mm": round(float(bmin[ax_idx]), 3),
                "max_mm": round(float(bmax[ax_idx]), 3),
                "center_mm": round(float(center[ax_idx]), 3),
                "mean_mm": round(float(np.mean(means)), 4) if means else None,
                "p95_mm": round(float(np.mean(p95s)), 4) if p95s else None,
                "max_mm_err": round(float(np.max(maxs)), 4) if maxs else None,
                "worst_coord_mm": round(float(worst_coord), 3),
                "worst_mean_mm": round(float(worst_mean), 4) if worst_mean >= 0 else None,
            }

    return {
        "step_mm": step_mm,
        "device": "cuda",
        "bounds_min": [round(float(v), 3) for v in bmin],
        "bounds_max": [round(float(v), 3) for v in bmax],
        "cusp_max_diff_mm": round(cusp_max_diff, 4),
        "cusp_p95_diff_mm": round(cusp_p95_diff, 4),
        "axes": axes_summary,
    }


def evaluate_triplanar(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh,
    step_mm: float = 0.2,
    use_cuda: bool = True,
) -> dict[str, Any]:
    """沿 XYZ 三轴扫描切片，优先使用 CUDA 加速，无 GPU 时自动回退 CPU。"""
    if use_cuda and _has_cuda():
        return _evaluate_triplanar_cuda(pred, gt, step_mm=step_mm)
    bmin = np.minimum(pred.bounds[0], gt.bounds[0])
    bmax = np.maximum(pred.bounds[1], gt.bounds[1])
    center = 0.5 * (bmin + bmax)

    # 全局牙尖高度差（假设 Z 轴为咬合方向；也给出顶部 5% 分位高度差防单点毛刺）
    pred_z = pred.vertices[:, 2]
    gt_z = gt.vertices[:, 2]
    cusp_max_diff = float(pred_z.max() - gt_z.max())
    cusp_p95_diff = float(np.percentile(pred_z, 95) - np.percentile(gt_z, 95))

    axes_summary: dict[str, Any] = {}
    for axis in ("x", "y", "z"):
        ax_idx = AXIS_INFO[axis][0]
        lo = float(bmin[ax_idx]) + step_mm * 0.5
        hi = float(bmax[ax_idx]) - step_mm * 0.5
        if hi <= lo:
            coords = [float(center[ax_idx])]
        else:
            coords = np.arange(lo, hi, step_mm).tolist()
        means, p95s, maxs, valid_coords = [], [], [], []
        worst_mean = -1.0
        worst_coord = float(center[ax_idx])
        for c in coords:
            ps = _slice_segments_2d(pred, axis, c)
            gs = _slice_segments_2d(gt, axis, c)
            m = _contour_metrics_2d(ps, gs, axis)
            if m["mean_mm"] is not None:
                means.append(m["mean_mm"])
                p95s.append(m["p95_mm"])
                maxs.append(m["max_mm"])
                valid_coords.append(c)
                if m["mean_mm"] > worst_mean:
                    worst_mean = m["mean_mm"]
                    worst_coord = c
        axes_summary[axis] = {
            "n_slices": len(means),
            "min_mm": round(float(bmin[ax_idx]), 3),
            "max_mm": round(float(bmax[ax_idx]), 3),
            "center_mm": round(float(center[ax_idx]), 3),
            "mean_mm": round(float(np.mean(means)), 4) if means else None,
            "p95_mm": round(float(np.mean(p95s)), 4) if p95s else None,
            "max_mm_err": round(float(np.max(maxs)), 4) if maxs else None,
            "worst_coord_mm": round(float(worst_coord), 3),
            "worst_mean_mm": round(float(worst_mean), 4) if worst_mean >= 0 else None,
        }

    return {
        "step_mm": step_mm,
        "device": "cpu",
        "bounds_min": [round(float(v), 3) for v in bmin],
        "bounds_max": [round(float(v), 3) for v in bmax],
        "cusp_max_diff_mm": round(cusp_max_diff, 4),
        "cusp_p95_diff_mm": round(cusp_p95_diff, 4),
        "axes": axes_summary,
    }


def _pack_segs(segs: np.ndarray) -> list[list[float]]:
    if len(segs) == 0:
        return []
    return np.round(segs.reshape(-1, 4), 3).tolist()


def get_slice_contours(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh | None,
    axis: str,
    coord: float,
    prep: trimesh.Trimesh | None = None,
    antagonist: trimesh.Trimesh | None = None,
) -> dict[str, Any]:
    """获取指定轴面和坐标处的 2D 叠加轮廓线段和该层误差指标（供 Web 端实时绘制）。"""
    ps = _slice_segments_2d(pred, axis, coord)
    gs = _slice_segments_2d(gt, axis, coord) if gt is not None else np.zeros((0, 2, 2), dtype=np.float32)
    prs = _slice_segments_2d(prep, axis, coord) if prep is not None else np.zeros((0, 2, 2), dtype=np.float32)
    ants = _slice_segments_2d(antagonist, axis, coord) if antagonist is not None else np.zeros((0, 2, 2), dtype=np.float32)
    # 若有对颌，裁切对颌线段到牙冠 2D 视野附近（±6 mm）避免整条对颌拉大画布
    if len(ants) > 0 and (len(ps) > 0 or len(gs) > 0):
        ref = ps if len(ps) > 0 else gs
        umin, vmin = ref.reshape(-1, 2).min(axis=0) - 6.0
        umax, vmax = ref.reshape(-1, 2).max(axis=0) + 6.0
        mid = 0.5 * (ants[:, 0, :] + ants[:, 1, :])
        keep = (mid[:, 0] >= umin) & (mid[:, 0] <= umax) & (mid[:, 1] >= vmin) & (mid[:, 1] <= vmax)
        ants = ants[keep]
    metrics = _contour_metrics_2d(ps, gs, axis) if gt is not None else {}
    return {
        "axis": axis,
        "coord_mm": round(float(coord), 3),
        "pred": _pack_segs(ps),
        "gt": _pack_segs(gs),
        "prep": _pack_segs(prs),
        "antagonist": _pack_segs(ants),
        "metrics": metrics,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="XYZ 三轴 CT 式 2D 剖面对比评测")
    p.add_argument("--pred", type=Path, required=True, help="生成牙冠 STL/OBJ/PLY")
    p.add_argument("--gt", type=Path, required=True, help="原始牙 / 技师牙冠 STL/OBJ/PLY")
    p.add_argument("--step", type=float, default=0.1, help="切片步长（mm），默认 0.1")
    p.add_argument("--out", type=Path, default=None, help="可选：保存 JSON 报告路径")
    args = p.parse_args()

    pred = trimesh.load(str(args.pred), force="mesh", process=False)
    gt = trimesh.load(str(args.gt), force="mesh", process=False)
    res = evaluate_triplanar(pred, gt, step_mm=args.step)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    print(txt)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
