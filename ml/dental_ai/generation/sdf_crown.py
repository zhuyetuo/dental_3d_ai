"""Exp 5: Direct 3D Neural SDF Crown Generator.

Input: 3-channel truncated 3D Euclidean Distance Fields on a 96^3 grid (20 mm cube, ~0.208 mm/voxel):
  ch0: prep distance field (0..5 mm, normalized to 0..1)
  ch1: neighbor teeth distance field (0..5 mm, normalized to 0..1)
  ch2: antagonist teeth distance field (0..5 mm, normalized to 0..1)

Output: 1-channel continuous truncated Signed Distance Field phi_outer(x) in [-2.5, +2.5] mm
  (negative inside crown, positive outside crown).

At inference, the predicted SDF is extracted directly via GPU Surface Nets (no point cloud,
no FFT Poisson, no template deformation/projection), and fed into prep_crown + volumetric.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .voxel_crown import HALF, N_PREP, R_DATA, crop_center

GRID = 96
SPAN = 2.0 * HALF  # 20.0 mm
VOX = SPAN / GRID  # ~0.2083 mm


def set_grid(grid: int) -> None:
    global GRID, VOX
    GRID = int(grid)
    VOX = SPAN / GRID
TRUNC = 2.5  # mm
IN_TRUNC = 5.0  # mm


def _edt3d_batch(occ: "torch.Tensor", voxel_size: float) -> "torch.Tensor":
    """Exact separable 3D Euclidean Distance Transform on GPU for a single (G, G, G) bool tensor."""
    import torch

    INF = 1e9
    d2 = torch.where(occ, torch.zeros((), dtype=torch.float32, device=occ.device), torch.full((), INF, dtype=torch.float32, device=occ.device))
    for dim in (0, 1, 2):
        N = d2.shape[dim]
        idx = torch.arange(N, device=occ.device, dtype=torch.float32)
        dist2_1d = (idx[:, None] - idx[None, :]) ** 2
        if dim == 0:
            # (N, G, G) -> (G*G, N)
            flat = d2.permute(1, 2, 0).reshape(-1, N)
            out = (flat[:, None, :] + dist2_1d[None, :, :]).min(dim=2).values
            d2 = out.reshape(d2.shape[1], d2.shape[2], N).permute(2, 0, 1)
        elif dim == 1:
            flat = d2.permute(0, 2, 1).reshape(-1, N)
            out = (flat[:, None, :] + dist2_1d[None, :, :]).min(dim=2).values
            d2 = out.reshape(d2.shape[0], d2.shape[2], N).permute(0, 2, 1)
        else:
            flat = d2.reshape(-1, N)
            out = (flat[:, None, :] + dist2_1d[None, :, :]).min(dim=2).values
            d2 = out.reshape(d2.shape[0], d2.shape[1], N)
    return torch.sqrt(d2.clamp(min=0.0)) * voxel_size


def _pts_to_occ(pts: "torch.Tensor", device) -> "torch.Tensor":
    import torch

    occ = torch.zeros((GRID, GRID, GRID), dtype=torch.bool, device=device)
    if len(pts) == 0:
        return occ
    ijk = torch.floor((pts + HALF) / VOX).long()
    ok = ((ijk >= 0) & (ijk < GRID)).all(1)
    ijk = ijk[ok]
    if len(ijk):
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return occ


def _poisson_sign(pts: "torch.Tensor", nrm: "torch.Tensor", device) -> "torch.Tensor":
    """Compute smooth inside/outside sign (-1 inside, +1 outside) on GRID^3 via spectral Poisson."""
    import torch

    G = GRID
    u = ((pts + HALF) / VOX).clamp(0.0, G - 1.001)
    i0 = u.long()
    f = u - i0.float()
    V = torch.zeros((3, G * G * G), dtype=torch.float32, device=device)
    for dx in (0, 1):
        wx = f[:, 0] if dx else (1.0 - f[:, 0])
        ix = (i0[:, 0] + dx).clamp(max=G - 1)
        for dy in (0, 1):
            wy = f[:, 1] if dy else (1.0 - f[:, 1])
            iy = (i0[:, 1] + dy).clamp(max=G - 1)
            for dz in (0, 1):
                wz = f[:, 2] if dz else (1.0 - f[:, 2])
                iz = (i0[:, 2] + dz).clamp(max=G - 1)
                w = wx * wy * wz
                flat = (ix * G + iy) * G + iz
                for c in range(3):
                    V[c].index_add_(0, flat, w * nrm[:, c])
    V = V.view(3, G, G, G)
    k = torch.fft.fftfreq(G, d=VOX, device=device) * (2.0 * np.pi)
    kz = torch.fft.rfftfreq(G, d=VOX, device=device) * (2.0 * np.pi)
    kx, ky, kzg = torch.meshgrid(k, k, kz, indexing="ij")
    k2 = kx * kx + ky * ky + kzg * kzg
    div_hat = 1j * (kx * torch.fft.rfftn(V[0]) + ky * torch.fft.rfftn(V[1]) + kzg * torch.fft.rfftn(V[2]))
    gauss = torch.exp(-0.5 * (1.2 * VOX) ** 2 * k2)
    chi_hat = torch.where(k2 > 0, -div_hat / k2.clamp(min=1e-12), torch.zeros_like(div_hat)) * gauss
    chi = torch.fft.irfftn(chi_hat, s=(G, G, G))
    # Iso-level at input surface points
    flat0 = (i0[:, 0] * G + i0[:, 1]) * G + i0[:, 2]
    iso = chi.reshape(-1)[flat0].median()
    # 定向：网格最外两层远离牙冠，多数体素应在外面（+1）。
    # 不能用点云中心判断：开口的浅牙面（后牙口扫）中心常落在壳外，整颗会内外标反。
    d = chi - iso
    inner = d[2:-2, 2:-2, 2:-2]
    n_shell = d.numel() - inner.numel()
    out_high = (d > 0).sum() - (inner > 0).sum()
    flip = 1.0 if 2 * int(out_high) >= n_shell else -1.0
    return torch.where(d * flip < 0, -1.0, 1.0)


def make_sdf_inputs(prep_pts: "torch.Tensor", ctx_pts: "torch.Tensor", ctx_type: "torch.Tensor", device) -> "torch.Tensor":
    """Build (3, G, G, G) normalized truncated EDT input tensor for one sample."""
    import torch

    occ_p = _pts_to_occ(prep_pts, device)
    occ_n = _pts_to_occ(ctx_pts[ctx_type == 1], device)
    occ_a = _pts_to_occ(ctx_pts[ctx_type == 2], device)
    ch0 = _edt3d_batch(occ_p, VOX).clamp(max=IN_TRUNC) / IN_TRUNC
    ch1 = _edt3d_batch(occ_n, VOX).clamp(max=IN_TRUNC) / IN_TRUNC if occ_n.any() else torch.ones((GRID, GRID, GRID), device=device)
    ch2 = _edt3d_batch(occ_a, VOX).clamp(max=IN_TRUNC) / IN_TRUNC if occ_a.any() else torch.ones((GRID, GRID, GRID), device=device)
    return torch.stack([ch0, ch1, ch2], dim=0)


def make_sdf_target(crown_pts: "torch.Tensor", crown_nrm: "torch.Tensor", device) -> "torch.Tensor":
    """Build (1, G, G, G) continuous truncated SDF target in [-TRUNC, +TRUNC] mm."""
    occ_c = _pts_to_occ(crown_pts, device)
    dist = _edt3d_batch(occ_c, VOX)
    sign = _poisson_sign(crown_pts, crown_nrm, device)
    sdf = (sign * dist).clamp(-TRUNC, TRUNC)
    return sdf.unsqueeze(0)


def build_sdf_unet(f0: int = 32):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock3D(nn.Module):
        def __init__(self, cin: int, cout: int):
            super().__init__()
            self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()
            self.n1, self.c1 = nn.GroupNorm(8, cout), nn.Conv3d(cout, cout, 3, padding=1, bias=False)
            self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv3d(cout, cout, 3, padding=1, bias=False)

        def forward(self, x):
            x = self.skip(x)
            h = F.silu(self.c1(self.n1(x)))
            return F.silu(self.c2(self.n2(h)) + x)

    class SdfCrownUNet(nn.Module):
        def __init__(self):
            super().__init__()
            fm = [f0, f0 * 2, f0 * 4, f0 * 8]
            self.e0 = ResBlock3D(3, fm[0])
            self.e1 = ResBlock3D(fm[0], fm[1])
            self.e2 = ResBlock3D(fm[1], fm[2])
            self.e3 = ResBlock3D(fm[2], fm[3])
            self.u2 = nn.ConvTranspose3d(fm[3], fm[2], 2, stride=2, bias=False)
            self.d2 = ResBlock3D(fm[2] * 2, fm[2])
            self.u1 = nn.ConvTranspose3d(fm[2], fm[1], 2, stride=2, bias=False)
            self.d1 = ResBlock3D(fm[1] * 2, fm[1])
            self.u0 = nn.ConvTranspose3d(fm[1], fm[0], 2, stride=2, bias=False)
            self.d0 = ResBlock3D(fm[0] * 2, fm[0])
            self.head = nn.Conv3d(fm[0], 1, 1)

        def forward(self, x):
            s0 = self.e0(x)
            s1 = self.e1(F.max_pool3d(s0, 2))
            s2 = self.e2(F.max_pool3d(s1, 2))
            s3 = self.e3(F.max_pool3d(s2, 2))
            h = self.d2(torch.cat([self.u2(s3), s2], dim=1))
            h = self.d1(torch.cat([self.u1(h), s1], dim=1))
            h = self.d0(torch.cat([self.u0(h), s0], dim=1))
            return TRUNC * torch.tanh(self.head(h))

    return SdfCrownUNet()


class _SdfDS:
    def __init__(self, files: list[Path], train: bool):
        self.files = files
        self.train = train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        prep = d["prep"].astype(np.float32)
        ctx = d["ctx"].astype(np.float32)
        ct = d["ctx_type"].astype(np.int64)
        cr = d["crown"].astype(np.float32)
        pos, nrm = cr[:, :3], cr[:, 3:6]
        if self.train:
            a = np.random.uniform(-0.15, 0.15)
            ca, sa = np.cos(a), np.sin(a)
            R = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], dtype=np.float32)
            sh = np.random.uniform(-0.5, 0.5, 3).astype(np.float32)
            prep = prep @ R.T + sh
            ctx = ctx @ R.T + sh
            pos = pos @ R.T + sh
            nrm = nrm @ R.T
        return {"prep": prep, "ctx": ctx, "ct": ct, "pos": pos, "nrm": nrm}


def triplanar_slice_loss(pred: "torch.Tensor", gt: "torch.Tensor") -> "torch.Tensor":
    """对称 XYZ 三轴 2D 剖面可微损失（无 2D Dice 膨胀偏置）：

    1. 三轴逐层对称 2D 轮廓带 L1（每层非空切片权重均等，既防止牙尖被平均淹没，又保持内外完全对称、不外扩）。
    2. 三轴 2D 轮廓边缘梯度 L1（直接惩罚 X/Y/Z 切面上的邻面鼓包、凹陷与边缘模糊）。
    """
    import torch

    # 1) 三轴逐层对称近表面 L1（每层切片归一化后平均，小面积牙尖切片与中间层同权，且严格对称无偏置）
    near = (gt.abs() < 0.8).float()
    err = (pred - gt).abs() * near
    slice_l1 = []
    for reduce_dims in ((3, 4), (2, 4), (2, 3)):  # X切片(YZ), Y切片(XZ), Z切片(XY)
        cnt = near.sum(dim=reduce_dims)
        valid = (cnt > 2.0).float()
        per_slice = err.sum(dim=reduce_dims) / cnt.clamp(min=1.0)
        slice_l1.append((per_slice * valid).sum() / valid.sum().clamp(min=1.0))
    l_tri_l1 = (slice_l1[0] + slice_l1[1] + slice_l1[2]) / 3.0

    # 2) 三轴 2D 轮廓边缘梯度匹配（对应 X/Y/Z 切片上的零等值面边界）
    p_occ = torch.sigmoid(-8.0 * pred)
    g_occ = torch.sigmoid(-8.0 * gt)
    dp_x = p_occ[:, :, 1:, :, :] - p_occ[:, :, :-1, :, :]
    dg_x = g_occ[:, :, 1:, :, :] - g_occ[:, :, :-1, :, :]
    dp_y = p_occ[:, :, :, 1:, :] - p_occ[:, :, :, :-1, :]
    dg_y = g_occ[:, :, :, 1:, :] - g_occ[:, :, :, :-1, :]
    dp_z = p_occ[:, :, :, :, 1:] - p_occ[:, :, :, :, :-1]
    dg_z = g_occ[:, :, :, :, 1:] - g_occ[:, :, :, :, :-1]
    band_x = ((gt[:, :, 1:, :, :].abs() < 1.0) | (gt[:, :, :-1, :, :].abs() < 1.0)).float()
    band_y = ((gt[:, :, :, 1:, :].abs() < 1.0) | (gt[:, :, :, :-1, :].abs() < 1.0)).float()
    band_z = ((gt[:, :, :, :, 1:].abs() < 1.0) | (gt[:, :, :, :, :-1].abs() < 1.0)).float()
    l_edge = (
        (band_x * (dp_x - dg_x).abs()).sum() / band_x.sum().clamp(min=1.0)
        + (band_y * (dp_y - dg_y).abs()).sum() / band_y.sum().clamp(min=1.0)
        + (band_z * (dp_z - dg_z).abs()).sum() / band_z.sum().clamp(min=1.0)
    ) / 3.0

    return l_tri_l1 + 1.0 * l_edge


def sdf_loss(pred: "torch.Tensor", gt: "torch.Tensor", w_tri: float = 0.35) -> "torch.Tensor":
    import torch
    import torch.nn.functional as F

    near = (gt.abs() < 0.8).float()
    # 牙尖高 Y 区域加权（vox_cache 坐标系中 Y 轴 dim=3 为咬合朝上）：顶部 30% 高度带近表面权重 1.6x，防止牙尖被抹矮
    y_idx = torch.linspace(0.0, 1.0, gt.shape[3], device=gt.device, dtype=gt.dtype).view(1, 1, 1, -1, 1)
    occ_y = ((gt < 0).float().amax(dim=(2, 4), keepdim=True))
    y_top = (occ_y * y_idx).amax(dim=3, keepdim=True).clamp(min=0.35)
    y_bot = (occ_y * y_idx + (1.0 - occ_y)).amin(dim=3, keepdim=True)
    y_rel = (y_idx - y_bot) / (y_top - y_bot).clamp(min=0.1)
    cusp_boost = 1.0 + 0.6 * (y_rel > 0.7).float() * near

    w = (1.0 + 4.0 * near) * cusp_boost
    l_l1 = (w * (pred - gt).abs()).mean()
    # Zero-crossing occupancy BCE
    l_bce = F.binary_cross_entropy_with_logits(-5.0 * pred, (gt < 0).float())
    # Eikonal gradient + 表面法线余弦方向损失（保留尖锐咬合嵴与平滑邻接凸度）
    gx = (pred[:, :, 2:, 1:-1, 1:-1] - pred[:, :, :-2, 1:-1, 1:-1]) / (2.0 * VOX)
    gy = (pred[:, :, 1:-1, 2:, 1:-1] - pred[:, :, 1:-1, :-2, 1:-1]) / (2.0 * VOX)
    gz = (pred[:, :, 1:-1, 1:-1, 2:] - pred[:, :, 1:-1, 1:-1, :-2]) / (2.0 * VOX)
    gnorm = torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-8)
    band = (gt[:, :, 1:-1, 1:-1, 1:-1].abs() < 1.5).float()
    l_eik = (band * (gnorm - 1.0) ** 2).sum() / band.sum().clamp(min=1.0)

    ggx = (gt[:, :, 2:, 1:-1, 1:-1] - gt[:, :, :-2, 1:-1, 1:-1]) / (2.0 * VOX)
    ggy = (gt[:, :, 1:-1, 2:, 1:-1] - gt[:, :, 1:-1, :-2, 1:-1]) / (2.0 * VOX)
    ggz = (gt[:, :, 1:-1, 1:-1, 2:] - gt[:, :, 1:-1, 1:-1, :-2]) / (2.0 * VOX)
    ggnorm = torch.sqrt(ggx * ggx + ggy * ggy + ggz * ggz + 1e-8)
    cos_sim = (gx * ggx + gy * ggy + gz * ggz) / (gnorm * ggnorm + 1e-6)
    near_in = (gt[:, :, 1:-1, 1:-1, 1:-1].abs() < 0.8).float()
    l_nrm = (near_in * (1.0 - cos_sim)).sum() / near_in.sum().clamp(min=1.0)

    total = l_l1 + 0.2 * l_bce + 0.05 * l_eik + 0.15 * l_nrm
    if w_tri > 0.0:
        total = total + w_tri * triplanar_slice_loss(pred, gt)
    return total


def train(
    cache_dir: Path,
    val_dir: Path,
    out: Path,
    epochs: int = 8,
    batch: int = 4,
    lr: float = 3e-4,
    f0: int = 32,
    max_train: int | None = None,
    init_ckpt: Path | None = None,
    w_tri: float = 0.35,
    grid: int = 96,
    extra_cache: Path | None = None,
    multi_tooth: bool = False,
    exclude: Path | None = None,
):
    import torch
    from torch.utils.data import DataLoader

    set_grid(grid)
    device = torch.device("cuda")
    tr_files = sorted(cache_dir.glob("*.npz"))
    if max_train:
        tr_files = tr_files[:max_train]
    if extra_cache is not None and extra_cache.exists():
        extra_files = sorted(extra_cache.glob("*.npz"))
        tr_files = tr_files + extra_files
        multi_tooth = True
    if exclude is not None:  # 每行一个样本名（F2005_45）或病人号（F2005）
        ex = set(exclude.read_text(encoding="utf-8").split())
        n0 = len(tr_files)
        tr_files = [f for f in tr_files if f.stem not in ex and f.stem.split("_")[0] not in ex]
        print(json.dumps({"excluded": n0 - len(tr_files)}), flush=True)
    va_files = sorted(val_dir.glob("*.npz"))[:200]
    print(json.dumps({"train": len(tr_files), "val": len(va_files), "grid": GRID, "vox_mm": round(VOX, 4), "f0": f0}), flush=True)

    def _collate(items):
        return {k: [torch.as_tensor(d[k]) for d in items] for k in items[0]}

    tr_dl = DataLoader(_SdfDS(tr_files, True), batch_size=batch, shuffle=True, num_workers=2, drop_last=True, collate_fn=_collate)
    va_dl = DataLoader(_SdfDS(va_files, False), batch_size=batch, shuffle=False, num_workers=2, collate_fn=_collate)

    model = build_sdf_unet(f0).to(device)
    if init_ckpt is not None and init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        print(json.dumps({"warm_start": str(init_ckpt), "w_tri": w_tri}), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tr_dl), pct_start=0.05)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best_val = 1e9

    def build_batch(b):
        xs, ys = [], []
        for i in range(len(b["prep"])):
            xs.append(make_sdf_inputs(b["prep"][i].to(device), b["ctx"][i].to(device), b["ct"][i].to(device), device))
            ys.append(make_sdf_target(b["pos"][i].to(device), b["nrm"][i].to(device), device))
        return torch.stack(xs), torch.stack(ys)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for step, b in enumerate(tr_dl, 1):
            x, y = build_batch(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
                loss = sdf_loss(pred.float(), y, w_tri=w_tri)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += loss.item()
        model.eval()
        va_l1, va_iou, n_va = 0.0, 0.0, 0
        with torch.no_grad():
            for b in va_dl:
                x, y = build_batch(b)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x).float()
                near = y.abs() < 0.8
                va_l1 += float((pred - y).abs()[near].mean().item()) * len(x)
                inter = ((pred < 0) & (y < 0)).sum((1, 2, 3, 4)).float()
                union = ((pred < 0) | (y < 0)).sum((1, 2, 3, 4)).float().clamp(min=1.0)
                va_iou += float((inter / union).sum().item())
                n_va += len(x)
        va_l1 /= max(n_va, 1)
        va_iou /= max(n_va, 1)
        row = {"epoch": ep, "loss": round(tr_loss / len(tr_dl), 4), "val_near_l1_mm": round(va_l1, 4),
               "val_vol_iou": round(va_iou, 4), "minutes": round((time.time() - t0) / 60, 1)}
        print(json.dumps(row), flush=True)
        if va_l1 < best_val:
            best_val = va_l1
            tmp = out.with_suffix(".tmp")
            torch.save({"state": model.state_dict(), "f0": f0, "grid": GRID, "multi_tooth": multi_tooth, "epoch": ep, "val": row}, tmp)
            tmp.replace(out)


def load_sdf_model(path: Path, device: str = "cuda"):
    import torch

    ck = torch.load(path, map_location=device, weights_only=False)
    set_grid(int(ck.get("grid", 96)))
    m = build_sdf_unet(int(ck.get("f0", 32))).to(device)
    m.load_state_dict(ck["state"])
    return m.eval()


class SdfCrownGenerator:
    """Drop-in generator for FDI 16/26 that directly predicts continuous 3D crown SDF."""

    name = "learned+sdf"
    accepts_margin = True
    accepts_prep = True
    TEETH = (16, 26)

    def __init__(self, base, model_path: str | Path):
        self.base = base
        self.model_path = Path(model_path)
        self._model = None

    def __getattr__(self, k):
        if k in ("base",):
            raise AttributeError(k)
        return getattr(self.base, k)

    def _gen_base(self, ctx, target, margin, prep):
        b = self.base
        if getattr(b, "accepts_prep", False):
            return b.generate(ctx, target, margin=margin, prep=prep)
        if getattr(b, "accepts_margin", False):
            return b.generate(ctx, target, margin=margin)
        return b.generate(ctx, target)

    def generate(self, ctx, target, margin=None, prep=None):
        if target.fdi not in self.TEETH or prep is None or len(prep.faces) < 20:
            return self._gen_base(ctx, target, margin, prep)
        try:
            return self._generate(ctx, target, margin, prep)
        except Exception as exc:  # noqa: BLE001
            tooth = self._gen_base(ctx, target, margin, prep)
            tooth.info["sdf_skipped"] = f"{type(exc).__name__}: {exc}"
            return tooth

    def _generate(self, ctx, target, margin, prep):
        import os
        import torch
        import trimesh

        from ..geometry import estimate_arch_frame
        from .base import GeneratedTooth
        from .learned import canonical_rotation
        from .volumetric import _surface_nets_rect

        if self._model is None:
            self._model = load_sdf_model(self.model_path, "cuda")
        rot = canonical_rotation(estimate_arch_frame(ctx.mesh, ctx.labels, ctx.jaw, antagonist=ctx.antagonist, target=target.fdi), ctx.jaw)
        sign = np.array([-1.0, 1.0, 1.0]) if (target.fdi // 10) in (2, 3) else np.ones(3)
        A = rot.T @ np.diag(sign) @ R_DATA
        to_data = lambda x: np.asarray(x, float) @ A  # noqa: E731
        pp, _ = trimesh.sample.sample_surface(prep, N_PREP, seed=1)
        pp = to_data(pp)
        c = crop_center(pp)
        labels = np.asarray(ctx.labels)
        nb = to_data(np.asarray(ctx.mesh.vertices)[np.isin(labels, [target.fdi - 1, target.fdi + 1])])
        if len(nb) < 200:
            raise ValueError("邻牙点太少")
        ant = np.zeros((0, 3))
        if ctx.antagonist is not None:
            av = np.asarray(ctx.antagonist.vertices)
            if ctx.antagonist_labels is not None and len(ctx.antagonist_labels) == len(av):
                av = av[np.asarray(ctx.antagonist_labels) > 0]
            ant = to_data(av)
            r = ant - c
            ant = ant[(np.abs(r[:, 0]) < 16) & (r[:, 1] > -1) & (r[:, 1] < 13) & (np.abs(r[:, 2]) < 9)]
        ctx_pts = np.concatenate([nb - c, ant - c], axis=0) if len(ant) else (nb - c)
        ctx_type = np.concatenate([np.ones(len(nb), dtype=np.int64), np.full(len(ant), 2, dtype=np.int64)]) if len(ant) else np.ones(len(nb), dtype=np.int64)

        device = torch.device("cuda")
        with torch.no_grad():
            x = make_sdf_inputs(
                torch.tensor(pp - c, dtype=torch.float32, device=device),
                torch.tensor(ctx_pts, dtype=torch.float32, device=device),
                torch.tensor(ctx_type, dtype=torch.long, device=device),
                device,
            ).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                phi = self._model(x)[0, 0].float()
            # Extract smooth zero-isosurface via GPU Surface Nets
            origin = np.array([-HALF, -HALF, -HALF], dtype=np.float64)
            m = _surface_nets_rect(phi, origin, VOX)
        if m is None or len(m.faces) < 200:
            raise ValueError("SDF 等值面太小")
        # Open the bottom of the closed crown solid at the lowest margin/prep plane so prep_crown can fit margin
        m = trimesh.Trimesh(np.asarray(m.vertices, float) + c, np.asarray(m.faces), process=False)
        comps = m.split(only_watertight=False)
        if comps:
            m = max(comps, key=lambda cm: len(cm.faces))
        # Trim bottom cap below prep min-y + 0.5 mm (data coords: y is occlusal-up)
        y_cut = float(np.percentile(pp[:, 1], 5)) + 0.3
        keep_f = m.triangles_center[:, 1] > y_cut
        if keep_f.sum() > 200:
            m = trimesh.Trimesh(m.vertices, m.faces[keep_f], process=True)
            comps = m.split(only_watertight=False)
            if comps:
                m = max(comps, key=lambda cm: len(cm.faces))
            from .voxel_crown import _boundary_loops, _fill_holes
            loops = _boundary_loops(m)
            if len(loops) > 1:
                ls = sorted(loops, key=len, reverse=True)
                small = [lp for lp in ls[1:] if len(lp) <= 80]
                if len(small) == len(ls) - 1:
                    m = _fill_holes(m, small, m)
        verts, faces = np.asarray(m.vertices, float), np.asarray(m.faces)
        extra = {}
        lib_dir = self.model_path.parent / "occl_library"
        if os.environ.get("OCCL_LIBRARY", "1") == "1" and (lib_dir / "keys.npz").exists():
            try:
                from .occl_library import borrow
                v1, extra = borrow(verts, faces, lib_dir)
                if isinstance(extra.get("occl_library"), int):
                    verts = v1
            except Exception as exc:  # noqa: BLE001
                extra["occl_library_skipped"] = f"{type(exc).__name__}: {exc}"
        crown = trimesh.Trimesh(verts @ np.linalg.inv(A), faces, process=False)
        if ((crown.triangles_center - crown.vertices.mean(axis=0)) * crown.face_normals).sum() < 0:
            crown.invert()
        info = {"source": f"sdf_crown:{self.model_path.name}", "placement": "sdf_crown", "sdf_grid": GRID}
        info.update(extra)
        return GeneratedTooth(fdi=target.fdi, crown=crown, method=self.name, info=info)


def main() -> None:
    p = argparse.ArgumentParser(description="Direct 3D Neural SDF Crown Generator")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, required=True)
    t.add_argument("--val", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--f0", type=int, default=32)
    t.add_argument("--max-train", type=int, default=None)
    t.add_argument("--init", type=Path, default=None, help="可选：从已有权重热启动微调")
    t.add_argument("--w-tri", type=float, default=0.35, help="三轴 2D 剖面损失权重")
    t.add_argument("--grid", type=int, default=96, help="3D SDF 网格分辨率（96 或 128）")
    t.add_argument("--extra-cache", type=Path, default=None, help="可选：额外多牙位训练缓存目录（如 data/vox_cache_bite/train）")
    t.add_argument("--exclude", type=Path, default=None, help="可选：不参与训练的样本名/病人号清单（演示、评测病人，残缺样本）")
    args = p.parse_args()
    if args.cmd == "train":
        train(args.cache, args.val, args.out, args.epochs, args.batch, args.lr, args.f0, args.max_train, args.init, args.w_tri, args.grid, args.extra_cache, exclude=args.exclude)


if __name__ == "__main__":
    main()
