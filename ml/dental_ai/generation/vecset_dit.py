"""分支 B：领域专用 VecSet 3D Shape VAE + 条件 Rectified Flow DiT（借鉴 Hunyuan3D-2 / 3DShape2VecSet / Dora）。

两阶段原生 3D 潜空间生成架构：
- Stage 1 (`CrownVecSetVAE`)：
    用 Perceiver Cross-Attention 将真实技师牙冠点云+法线压缩为 (B, N_lat=256, D_lat=32) 紧凑 3D 潜变量；
    解码器对任意 3D 查询点 q ∈ [-10, 10]³ mm 预测连续截断 SDF，学习“天然像技师雕出来的牙冠流形”。
- Stage 2 (`CrownCondDiT`)：
    将预备体 + 左右邻牙 + 对颌点云编码为条件 tokens，配合 FDI 牙位嵌入，在潜空间用 Rectified Flow（v = z1 - z0）
    以 12 步欧拉积分生成目标牙冠潜变量 z1，再解码为隐式场并接入 volumetric.py 保证颈缘/壁厚/邻接与 0 翻边可打印。

训练入口（GPU 空闲时执行）：
    bash scripts/gpu/prep_tools/train_branch_b_vecset.sh
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .sdf_crown import HALF, TRUNC, make_sdf_target
from .voxel_crown import crop_center
from .voxel_crown_v2 import fdi_to_class


def _fourier_pe(pts: "torch.Tensor", num_bands: int = 8) -> "torch.Tensor":
    """(B, M, 3) 归一化坐标 [-1, 1] → (B, M, 3 + 6 * num_bands) 多频正余弦位置编码。"""
    import torch

    freqs = (2.0 ** torch.arange(num_bands, device=pts.device, dtype=pts.dtype)) * math.pi
    ang = pts.unsqueeze(-1) * freqs  # (B, M, 3, num_bands)
    ang = ang.reshape(pts.shape[0], pts.shape[1], -1)
    return torch.cat([pts, torch.sin(ang), torch.cos(ang)], dim=-1)


def build_vecset_vae(n_lat: int = 256, d_lat: int = 32, dim: int = 256, heads: int = 4, depth: int = 4):
    """构建 Stage 1: CrownVecSetVAE（Perceiver 编码器 + 隐式 3D SDF 查询解码器）。"""
    import torch
    import torch.nn as nn

    class CrossAttnBlock(nn.Module):
        def __init__(self, d_q: int, d_kv: int, nhead: int):
            super().__init__()
            self.nq = nn.LayerNorm(d_q)
            self.nkv = nn.LayerNorm(d_kv)
            self.attn = nn.MultiheadAttention(d_q, nhead, kdim=d_kv, vdim=d_kv, batch_first=True)
            self.n2 = nn.LayerNorm(d_q)
            self.ff = nn.Sequential(nn.Linear(d_q, d_q * 2), nn.GELU(), nn.Linear(d_q * 2, d_q))

        def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
            q = q + self.attn(self.nq(q), self.nkv(kv), self.nkv(kv), need_weights=False)[0]
            return q + self.ff(self.n2(q))

    class CrownVecSetVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_lat = n_lat
            self.d_lat = d_lat
            self.dim = dim
            in_dim = (3 + 6 * 8) + 3  # Fourier(pos) + normal
            self.pt_proj = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.queries = nn.Parameter(torch.randn(1, n_lat, dim) * 0.02)
            self.enc_cross = CrossAttnBlock(dim, dim, heads)
            enc_layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            self.enc_self = nn.TransformerEncoder(enc_layer, num_layers=depth)
            self.to_mu_logvar = nn.Linear(dim, d_lat * 2)

            self.from_lat = nn.Linear(d_lat, dim)
            self.dec_self = nn.TransformerEncoder(enc_layer, num_layers=max(2, depth // 2))
            self.q_proj = nn.Sequential(nn.Linear(3 + 6 * 8, dim), nn.GELU(), nn.Linear(dim, dim))
            self.dec_cross = CrossAttnBlock(dim, dim, heads)
            self.out_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

        def encode(self, surf_pts: torch.Tensor, surf_nrm: torch.Tensor):
            pe = _fourier_pe(surf_pts / HALF)
            kv = self.pt_proj(torch.cat([pe, surf_nrm], dim=-1))
            q = self.queries.expand(surf_pts.shape[0], -1, -1)
            h = self.enc_self(self.enc_cross(q, kv))
            mu, logvar = self.to_mu_logvar(h).chunk(2, dim=-1)
            logvar = logvar.clamp(-10.0, 4.0)
            return mu, logvar

        def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
            if not self.training:
                return mu
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

        def decode(self, z: torch.Tensor, query_pts: torch.Tensor) -> torch.Tensor:
            lat = self.dec_self(self.from_lat(z))
            q = self.q_proj(_fourier_pe(query_pts / HALF))
            h = self.dec_cross(q, lat)
            return torch.tanh(self.out_head(h).squeeze(-1)) * TRUNC

        def forward(self, surf_pts: torch.Tensor, surf_nrm: torch.Tensor, query_pts: torch.Tensor):
            mu, logvar = self.encode(surf_pts, surf_nrm)
            z = self.reparameterize(mu, logvar)
            pred_sdf = self.decode(z, query_pts)
            return pred_sdf, mu, logvar

    return CrownVecSetVAE()


def build_cond_dit(n_lat: int = 256, d_lat: int = 32, dim: int = 256, heads: int = 4, depth: int = 6, n_cond: int = 128):
    """构建 Stage 2: 条件 3D Latent Rectified Flow DiT（预备体+邻牙+对颌 + FDI 条件生成牙冠潜变量）。"""
    import torch
    import torch.nn as nn

    class DiTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
            self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n2 = nn.LayerNorm(dim)
            self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n3 = nn.LayerNorm(dim, elementwise_affine=False)
            self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        def forward(self, x: torch.Tensor, cond: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
            s1, b1, g1, s2, b2, g2 = self.ada(t_emb).chunk(6, dim=-1)
            h = self.n1(x) * (1.0 + s1[:, None, :]) + b1[:, None, :]
            x = x + g1[:, None, :] * self.self_attn(h, h, h, need_weights=False)[0]
            x = x + self.cross_attn(self.n2(x), cond, cond, need_weights=False)[0]
            h2 = self.n3(x) * (1.0 + s2[:, None, :]) + b2[:, None, :]
            return x + g2[:, None, :] * self.ff(h2)

    class CrownCondDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(d_lat, dim)
            self.pos_emb = nn.Parameter(torch.randn(1, n_lat, dim) * 0.02)
            # 条件点云编码器：prep(0) / neighbor(1) / antagonist(2)
            self.type_emb = nn.Embedding(3, 32)
            self.ctx_proj = nn.Sequential(nn.Linear((3 + 6 * 8) + 32, dim), nn.GELU(), nn.Linear(dim, dim))
            self.ctx_q = nn.Parameter(torch.randn(1, n_cond, dim) * 0.02)
            self.ctx_pool = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.fdi_emb = nn.Embedding(16, dim)
            self.t_mlp = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.blocks = nn.ModuleList([DiTBlock() for _ in range(depth)])
            self.out_norm = nn.LayerNorm(dim)
            self.out_proj = nn.Linear(dim, d_lat)

        def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
            half = 32
            freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
            ang = t[:, None] * freqs[None, :] * 1000.0
            return self.t_mlp(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))

        def encode_context(self, ctx_pts: torch.Tensor, ctx_type: torch.Tensor) -> torch.Tensor:
            kv = self.ctx_proj(torch.cat([_fourier_pe(ctx_pts / HALF), self.type_emb(ctx_type.clamp(0, 2))], dim=-1))
            q = self.ctx_q.expand(ctx_pts.shape[0], -1, -1)
            return q + self.ctx_pool(q, kv, kv, need_weights=False)[0]

        def forward(self, z_t: torch.Tensor, t: torch.Tensor, ctx_pts: torch.Tensor, ctx_type: torch.Tensor, fdi_cls: torch.Tensor) -> torch.Tensor:
            t_emb = self._time_embed(t) + self.fdi_emb(fdi_cls)
            cond = self.encode_context(ctx_pts, ctx_type)
            x = self.in_proj(z_t) + self.pos_emb
            for blk in self.blocks:
                x = blk(x, cond, t_emb)
            return self.out_proj(self.out_norm(x))

        @torch.no_grad()
        def sample_flow(self, ctx_pts: torch.Tensor, ctx_type: torch.Tensor, fdi_cls: torch.Tensor, steps: int = 12) -> torch.Tensor:
            """Rectified Flow 欧拉积分采样：t=0 (高斯噪声) → t=1 (目标牙冠潜变量)。"""
            B = ctx_pts.shape[0]
            z = torch.randn((B, n_lat, d_lat), device=ctx_pts.device, dtype=ctx_pts.dtype)
            dt = 1.0 / steps
            for i in range(steps):
                t = torch.full((B,), i * dt, device=ctx_pts.device, dtype=ctx_pts.dtype)
                v = self.forward(z, t, ctx_pts, ctx_type, fdi_cls)
                z = z + v * dt
            return z

    return CrownCondDiT()


class _VecSetDS:
    def __init__(self, files: list[Path], train: bool, n_surf: int = 4096, n_ctx: int = 3072):
        self.files, self.train, self.n_surf, self.n_ctx = list(files), train, n_surf, n_ctx

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        z = np.load(self.files[i])
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        prep = z["prep"].astype(np.float32)
        ctx = z["ctx"].astype(np.float32)
        ct = z["ctx_type"].astype(np.int64)
        crown = z["crown"].astype(np.float32)
        fdi = int(z["fdi"]) if "fdi" in z.files else 16
        if ct.size and ct.max() >= 2 and not (ct == 0).any():
            ct = ct - 1
        c = crop_center(prep)
        sel_s = rng.choice(len(crown), self.n_surf, replace=len(crown) < self.n_surf)
        surf_pts = (crown[sel_s, :3] - c).astype(np.float32)
        surf_nrm = crown[sel_s, 3:6].astype(np.float32)

        # 组装统一条件点云：prep(0) + neighbor(1) + antagonist(2)
        n_p = self.n_ctx // 3
        n_c = self.n_ctx - n_p
        p_sel = prep[rng.choice(len(prep), n_p, replace=len(prep) < n_p)] - c
        c_idx = rng.choice(len(ctx), n_c, replace=len(ctx) < n_c)
        c_pts = np.concatenate([p_sel, ctx[c_idx] - c], axis=0).astype(np.float32)
        c_typ = np.concatenate([np.zeros(n_p, dtype=np.int64), (ct[c_idx] + 1).clip(1, 2)], axis=0)
        return {
            "surf_pts": surf_pts,
            "surf_nrm": surf_nrm,
            "ctx_pts": c_pts,
            "ctx_type": c_typ,
            "fdi_cls": np.int64(fdi_to_class(fdi)),
        }


def _filter_files(cache: list[Path], exclude: Path | None) -> list[Path]:
    files = sorted(f for c in cache for f in c.glob("*.npz"))
    if exclude is not None and exclude.exists():
        ex = set(exclude.read_text(encoding="utf-8").split())
        files = [f for f in files if f.stem not in ex and f.stem.split("_")[0] not in ex]
    return files


def train_vae(cache: list[Path], out: Path, epochs: int = 12, batch_size: int = 8, lr: float = 3e-4, kl_w: float = 1e-4, exclude: Path | None = None) -> None:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    files = _filter_files(cache, exclude)
    dl = torch.utils.data.DataLoader(_VecSetDS(files, True), batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True, pin_memory=(device.type == "cuda"))
    model = build_vecset_vae().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"stage": "branch_b_vae", "train": len(files), "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}), flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for b in dl:
            pts = b["surf_pts"].to(device, non_blocking=(device.type == "cuda"))
            nrm = b["surf_nrm"].to(device, non_blocking=(device.type == "cuda"))
            # 近表面查询点（沿法向 ±0.05..2.0 mm 扰动）+ 均匀空间采样，直接监督连续 SDF 零等值面
            B, M, _ = pts.shape
            n_q = 2048
            idx = torch.randint(0, M, (B, n_q), device=device)
            b_idx = torch.arange(B, device=device)[:, None]
            p_near = pts[b_idx, idx]
            n_near = nrm[b_idx, idx]
            off = torch.randn((B, n_q, 1), device=device) * 0.6
            q_pts = p_near + n_near * off
            gt_sdf = off.squeeze(-1).clamp(-TRUNC, TRUNC)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred_sdf, mu, logvar = model(pts, nrm, q_pts)
            l_rec = F.l1_loss(pred_sdf.float(), gt_sdf)
            l_kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
            loss = l_rec + kl_w * l_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(l_rec.item())
        print(json.dumps({"epoch": ep, "l1_mm": round(tot / max(len(dl), 1), 4), "min": round((time.time() - t0) / 60, 1)}), flush=True)
        torch.save({"state": model.state_dict(), "arch": "vecset_vae", "epoch": ep}, out)


def train_dit(cache: list[Path], vae_ckpt: Path, out: Path, epochs: int = 20, batch_size: int = 8, lr: float = 2e-4, exclude: Path | None = None) -> None:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    files = _filter_files(cache, exclude)
    dl = torch.utils.data.DataLoader(_VecSetDS(files, True), batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True, pin_memory=(device.type == "cuda"))
    vae = build_vecset_vae().to(device)
    vae.load_state_dict(torch.load(vae_ckpt, map_location=device, weights_only=False)["state"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    dit = build_cond_dit().to(device)
    opt = torch.optim.AdamW(dit.parameters(), lr=lr, weight_decay=1e-4)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"stage": "branch_b_dit", "train": len(files), "params_M": round(sum(p.numel() for p in dit.parameters()) / 1e6, 2)}), flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        dit.train()
        tot = 0.0
        for b in dl:
            pts = b["surf_pts"].to(device, non_blocking=(device.type == "cuda"))
            nrm = b["surf_nrm"].to(device, non_blocking=(device.type == "cuda"))
            ctx_pts = b["ctx_pts"].to(device, non_blocking=(device.type == "cuda"))
            ctx_type = b["ctx_type"].to(device, non_blocking=(device.type == "cuda"))
            fdi_cls = b["fdi_cls"].to(device, non_blocking=(device.type == "cuda"))
            with torch.no_grad():
                z1, _ = vae.encode(pts, nrm)
            z0 = torch.randn_like(z1)
            t = torch.rand((z1.shape[0],), device=device)
            z_t = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * z1
            target_v = z1 - z0
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred_v = dit(z_t, t, ctx_pts, ctx_type, fdi_cls)
            loss = F.mse_loss(pred_v.float(), target_v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        print(json.dumps({"epoch": ep, "rf_mse": round(tot / max(len(dl), 1), 4), "min": round((time.time() - t0) / 60, 1)}), flush=True)
        torch.save({"state": dit.state_dict(), "vae": str(vae_ckpt), "arch": "vecset_dit", "epoch": ep}, out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Branch B: VecSet 3D VAE + Conditioned Rectified Flow DiT")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("train-vae")
    v.add_argument("--cache", type=Path, nargs="+", required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--epochs", type=int, default=12)
    v.add_argument("--batch-size", type=int, default=8)
    v.add_argument("--lr", type=float, default=3e-4)
    v.add_argument("--exclude", type=Path, default=None)

    d = sub.add_parser("train-dit")
    d.add_argument("--cache", type=Path, nargs="+", required=True)
    d.add_argument("--vae", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--epochs", type=int, default=20)
    d.add_argument("--batch-size", type=int, default=8)
    d.add_argument("--lr", type=float, default=2e-4)
    d.add_argument("--exclude", type=Path, default=None)

    a = ap.parse_args()
    if a.cmd == "train-vae":
        train_vae(a.cache, a.out, a.epochs, a.batch_size, a.lr, exclude=a.exclude)
    elif a.cmd == "train-dit":
        train_dit(a.cache, a.vae, a.out, a.epochs, a.batch_size, a.lr, exclude=a.exclude)


if __name__ == "__main__":
    main()
