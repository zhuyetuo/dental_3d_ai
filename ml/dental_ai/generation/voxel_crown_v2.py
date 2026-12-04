"""分支 A：VoxelCrown v2 —— 128³ 连续 EDT 输入 + Bottleneck 3D Self-Attention + FDI 牙位 FiLM 调制 + 逐点精修。

相比 v1 (voxel_crown.py) 的三项核心原生 3D 升级：
1. 输入从二值 0/1 体素升级为 3 通道连续截断欧氏距离场（EDT: prep / neighbors / antagonist），保留亚体素邻接与咬合距离。
2. 在瓶颈层（8³ = 512 tokens）加入 2 层 3D Multi-Head Self-Attention，让网络全局感知近远中邻牙与对颌牙尖的相对空间位置。
3. 引入 FDI 牙位条件嵌入（16 类：上颌 1–8 / 下颌 1–8），通过 FiLM (scale, shift) 调制解码器各层，区分前磨牙与磨牙解剖先验。

训练入口（GPU 空闲时执行）：
    bash scripts/gpu/prep_tools/train_branch_a_voxv2.sh
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .sdf_crown import IN_TRUNC, _edt3d_batch
from .voxel_crown import GRID, HALF, N_CTX, N_GT, VOX, cmpl, crop_center, make_targets, surface_voxels


def fdi_to_class(fdi: int | None) -> int:
    """将 FDI 牙号映射到 0..15（镜像对称：1x/2x → 0..7，3x/4x → 8..15；未知默认上颌 6 → 5）。"""
    if not fdi or fdi <= 0:
        return 5
    quad = fdi // 10
    pos = max(1, min(8, fdi % 10)) - 1
    return pos if quad in (1, 2) else 8 + pos


class VoxV2Dataset:
    """兼容 CrownFusion（默认 FDI=16）与 Bite2Text 多牙位缓存（含 fdi 字段）的统一数据集。"""

    def __init__(self, files: list[Path], train: bool):
        self.files = list(files)
        self.train = train

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        import torch

        z = np.load(self.files[i])
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        prep = z["prep"].astype(np.float32)
        ctx = z["ctx"].astype(np.float32)
        ct = z["ctx_type"].astype(np.int64)
        crown = z["crown"].astype(np.float32)
        fdi = int(z["fdi"]) if "fdi" in z.files else 16
        if ct.size and ct.max() >= 2 and not (ct == 0).any():
            ct = ct - 1  # 统一到 0=邻牙, 1=对颌

        c = crop_center(prep)
        if self.train:
            c = c + rng.normal(0, 0.4, 3).astype(np.float32)
        gt = crown[rng.choice(len(crown), N_GT, replace=len(crown) < N_GT)]
        n_surf = 20000
        csurf = crown if len(crown) == n_surf else crown[rng.choice(len(crown), n_surf, replace=len(crown) < n_surf)]
        ctx6 = np.zeros((N_CTX, 4), np.float32)
        m = min(len(ctx), N_CTX)
        sel = rng.choice(len(ctx), m, replace=False)
        ctx6[:m, :3] = ctx[sel] - c
        ctx6[:m, 3] = ct[sel] + 1  # 1=邻牙, 2=对颌, 0=空

        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
        return {
            "prep": t(prep - c),
            "ctx": t(ctx6),
            "crown": t(csurf[:, :3] - c),
            "crown_n": t(csurf[:, 3:6]),
            "gt": t(np.concatenate([gt[:, :3] - c, gt[:, 3:]], axis=1)),
            "fdi_cls": torch.tensor(fdi_to_class(fdi), dtype=torch.long),
        }


def make_edt_inputs(batch: dict, device, grid: int = GRID):
    """构建 (B, 3, G, G, G) 连续截断 EDT 输入（0 = 表面，1 = ≥5 mm 远处）。"""
    import torch

    vox = (2.0 * HALF) / grid
    prep = batch["prep"].to(device, non_blocking=(device.type == "cuda"))
    ctx = batch["ctx"].to(device, non_blocking=(device.type == "cuda"))
    B = prep.shape[0]
    xs = []
    for b in range(B):
        p = prep[b]
        c_pts = ctx[b, :, :3]
        c_t = ctx[b, :, 3].long()

        def _occ(pts: torch.Tensor) -> torch.Tensor:
            occ = torch.zeros((grid, grid, grid), dtype=torch.bool, device=device)
            if pts.numel() == 0:
                return occ
            ijk = torch.floor((pts + HALF) / vox).long()
            ok = ((ijk >= 0) & (ijk < grid)).all(dim=1)
            ijk = ijk[ok]
            if ijk.numel():
                occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
            return occ

        occ_p = _occ(p)
        occ_n = _occ(c_pts[c_t == 1])
        occ_a = _occ(c_pts[c_t == 2])
        ch0 = _edt3d_batch(occ_p, vox).clamp(max=IN_TRUNC) / IN_TRUNC
        ch1 = _edt3d_batch(occ_n, vox).clamp(max=IN_TRUNC) / IN_TRUNC if occ_n.any() else torch.ones((grid, grid, grid), device=device)
        ch2 = _edt3d_batch(occ_a, vox).clamp(max=IN_TRUNC) / IN_TRUNC if occ_a.any() else torch.ones((grid, grid, grid), device=device)
        xs.append(torch.stack([ch0, ch1, ch2], dim=0))
    return torch.stack(xs, dim=0)


def build_v2_model(f0: int = 32, num_classes: int = 16, attn_heads: int = 4, attn_layers: int = 2):
    """构建 VoxelCrownV2：3D ResUNet + Bottleneck 3D Self-Attention + FDI FiLM 解码调制 + 表面逐点精修头。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FiLMResBlock3D(nn.Module):
        def __init__(self, cin: int, cout: int, cond_dim: int = 0):
            super().__init__()
            self.n1 = nn.GroupNorm(min(8, cin), cin)
            self.c1 = nn.Conv3d(cin, cout, 3, padding=1)
            self.n2 = nn.GroupNorm(min(8, cout), cout)
            self.c2 = nn.Conv3d(cout, cout, 3, padding=1)
            self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()
            self.film = nn.Linear(cond_dim, cout * 2) if cond_dim > 0 else None

        def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
            h = self.c1(F.silu(self.n1(x)))
            h = self.n2(h)
            if self.film is not None and cond is not None:
                scale, shift = self.film(cond).chunk(2, dim=-1)
                h = h * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
            h = self.c2(F.silu(h))
            return h + self.skip(x)

    class BottleneckAttn3D(nn.Module):
        def __init__(self, dim: int, heads: int = 4, layers: int = 2):
            super().__init__()
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=dim * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.tr = nn.TransformerEncoder(enc_layer, num_layers=layers)
            self.pos_mlp = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, C, D, H, W = x.shape
            coords = torch.stack(
                torch.meshgrid(
                    torch.linspace(-1, 1, D, device=x.device, dtype=x.dtype),
                    torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
                    torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
                    indexing="ij",
                ),
                dim=-1,
            ).reshape(1, D * H * W, 3)
            tokens = x.flatten(2).transpose(1, 2) + self.pos_mlp(coords)
            tokens = self.tr(tokens)
            return tokens.transpose(1, 2).view(B, C, D, H, W)

    class VoxelCrownV2(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [f0, f0 * 2, f0 * 4, f0 * 6, f0 * 8]
            cond_dim = 128
            self.fdi_emb = nn.Sequential(
                nn.Embedding(num_classes, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            self.stem = nn.Conv3d(3, ch[0], 3, padding=1)
            self.enc = nn.ModuleList([FiLMResBlock3D(ch[i], ch[i], cond_dim) for i in range(4)])
            self.down = nn.ModuleList([nn.Conv3d(ch[i], ch[i + 1], 2, stride=2) for i in range(4)])
            self.mid1 = FiLMResBlock3D(ch[4], ch[4], cond_dim)
            self.attn = BottleneckAttn3D(ch[4], heads=attn_heads, layers=attn_layers)
            self.mid2 = FiLMResBlock3D(ch[4], ch[4], cond_dim)
            self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
            self.dec = nn.ModuleList([FiLMResBlock3D(ch[i] * 2, ch[i], cond_dim) for i in reversed(range(4))])
            self.head = nn.Conv3d(ch[0], 4, 1)  # ch0: occ logit, ch1..3: surface normal
            self.refine_mlp = nn.Sequential(
                nn.Linear(ch[0] + 4, 64),
                nn.SiLU(),
                nn.Linear(64, 6),  # dx,dy,dz (in voxels) + nx,ny,nz
            )

        def forward(self, x: torch.Tensor, fdi_cls: torch.Tensor):
            cond = self.fdi_emb(fdi_cls)
            h = self.stem(x)
            skips = []
            for enc, dn in zip(self.enc, self.down):
                h = enc(h, cond)
                skips.append(h)
                h = dn(h)
            h = self.mid1(h, cond)
            h = self.attn(h)
            h = self.mid2(h, cond)
            for up, dec, sk in zip(self.up, self.dec, reversed(skips)):
                h = dec(torch.cat([up(h), sk], dim=1), cond)
            return self.head(h), h

        def refine_points(self, feat: torch.Tensor, logit: torch.Tensor, idx_list: list[torch.Tensor], grid: int = GRID):
            vox = (2.0 * HALF) / grid
            out = []
            for b, ijk in enumerate(idx_list):
                if ijk.numel() == 0:
                    z = feat.new_zeros((0, 3))
                    out.append((z, z))
                    continue
                f = feat[b, :, ijk[:, 0], ijk[:, 1], ijk[:, 2]].T
                l = logit[b, :, ijk[:, 0], ijk[:, 1], ijk[:, 2]].T
                delta = self.refine_mlp(torch.cat([f, l], dim=1).float())
                center = (ijk.float() + 0.5) * vox - HALF
                pos = center + torch.tanh(delta[:, :3]) * (1.5 * vox)
                nrm = F.normalize(l[:, 1:4].float() + delta[:, 3:6], dim=1)
                out.append((pos, nrm))
            return out

    return VoxelCrownV2()


def train(
    cache: list[Path],
    val: Path | None,
    out: Path,
    epochs: int = 8,
    batch_size: int = 4,
    lr: float = 2e-4,
    f0: int = 32,
    occl_w: float = 2.0,
    workers: int = 4,
    max_val: int = 100,
    exclude: Path | None = None,
) -> None:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    files = sorted(f for c in cache for f in c.glob("*.npz"))
    if exclude is not None and exclude.exists():
        ex = set(exclude.read_text(encoding="utf-8").split())
        n0 = len(files)
        files = [f for f in files if f.stem not in ex and f.stem.split("_")[0] not in ex]
        print(json.dumps({"excluded": n0 - len(files)}), flush=True)
    vfiles = sorted(val.glob("*.npz"))[:max_val] if val else []

    dl = torch.utils.data.DataLoader(VoxV2Dataset(files, True), batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True, pin_memory=(device.type == "cuda"))
    vdl = torch.utils.data.DataLoader(VoxV2Dataset(vfiles, False), batch_size=batch_size, num_workers=workers) if vfiles else None
    model = build_v2_model(f0=f0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total = max(1, epochs * len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    pw = torch.tensor(10.0, device=device)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    print(json.dumps({"branch": "A_voxel_crown_v2", "train": len(files), "val": len(vfiles), "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}), flush=True)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        agg = {"bce": 0.0, "nrm": 0.0, "cd": 0.0}
        for it, bt in enumerate(dl):
            with torch.no_grad():
                x = make_edt_inputs(bt, device)
                occ, tn = make_targets(bt, device)
            fdi_cls = bt["fdi_cls"].to(device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logit, feat = model(x, fdi_cls)
            logit = logit.float()
            bce = F.binary_cross_entropy_with_logits(logit[:, :1], occ, pos_weight=pw)
            m = occ[:, 0] > 0
            nrm = ((logit[:, 1:4] - tn) ** 2).sum(1)[m].mean()
            loss = bce + nrm
            if ep >= 2:
                gt = bt["gt"].to(device, non_blocking=(device.type == "cuda"))
                ref = model.refine_points(feat, logit, surface_voxels(logit.detach(), 12000))
                cl, pn, cdm = zip(*[cmpl(p, n, gt[b], occl_w) for b, (p, n) in enumerate(ref)])
                loss = loss + 10.0 * torch.stack(cl).mean() + 0.1 * torch.stack(pn).mean()
                agg["cd"] += torch.stack(cdm).mean().item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            agg["bce"] += bce.item()
            agg["nrm"] += nrm.item()
            if it % 200 == 0:
                print(json.dumps({"epoch": ep, "it": it, "bce": round(bce.item(), 4), "min": round((time.time() - t0) / 60, 1)}), flush=True)
        rec = {"epoch": ep, **{k: round(v / max(len(dl), 1), 4) for k, v in agg.items()}, "min": round((time.time() - t0) / 60, 1)}
        if vdl is not None:
            model.eval()
            v_cd, n_v = 0.0, 0
            with torch.no_grad():
                for bt in vdl:
                    x = make_edt_inputs(bt, device)
                    fdi_cls = bt["fdi_cls"].to(device, non_blocking=(device.type == "cuda"))
                    gt = bt["gt"].to(device, non_blocking=(device.type == "cuda"))
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logit, feat = model(x, fdi_cls)
                    ref = model.refine_points(feat, logit.float(), surface_voxels(logit.float(), 12000))
                    _, _, cdm = zip(*[cmpl(p, n, gt[b], 0.0) for b, (p, n) in enumerate(ref)])
                    v_cd += float(torch.stack(cdm).sum().item())
                    n_v += len(x)
            rec["val_cd"] = round(v_cd / max(n_v, 1), 4)
        print(json.dumps(rec), flush=True)
        score = rec.get("val_cd", rec["bce"])
        if score < best:
            best = score
            torch.save({"state": model.state_dict(), "f0": f0, "grid": GRID, "multi_tooth": True, "arch": "voxel_crown_v2", "epoch": ep, "val": rec}, out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Branch A: VoxelCrown v2 (3D Attention + FDI FiLM + EDT)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, nargs="+", required=True)
    t.add_argument("--val", type=Path, default=None)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--f0", type=int, default=32)
    t.add_argument("--occl-w", type=float, default=2.0)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--max-val", type=int, default=100)
    t.add_argument("--exclude", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.cache, a.val, a.out, a.epochs, a.batch_size, a.lr, a.f0, a.occl_w, a.workers, a.max_val, a.exclude)


if __name__ == "__main__":
    main()
