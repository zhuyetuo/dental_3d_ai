"""体素牙冠模型加强版（分支 A 改造，12-05）：在线上体素模型（voxel_crown.build_model）外面挂三样新东西，全部零初始化，
所以第 0 步的输出和线上模型完全一样，只在线上权重上接着练（热启动），不从零练：

1. 距离场输入：由输入的 0/1 体素（预备体 / 邻牙 / 对颌）在 GPU 上算截断距离场（≤5 mm），经一层卷积加到第一级编码特征上；
2. 瓶颈层 3D 自注意力（8³ = 512 个 token），残差门控（门 = 0 起步）；
3. 牙位（FDI）条件：解码器每级 FiLM 调制（scale / shift 线性层零初始化）。

损失在线上配方（占据 BCE + 法向 + CMPL）上加颈缘贴合：真值点里颈缘那一圈（缓存第 8 列，离颈缘线 0.5 mm 内）在 CMPL 里额外加权，
验证时单独报“真值颈缘点 → 预测点”的平均距离（val_margin）。

forward(x) 的签名和线上模型一样（牙位用 set_fdi 设，默认 16 号），voxel_crown.load / predict_points / 生成器都不用改调用方式。

    PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.voxel_crown_plus train \\
      --init models/generation/voxel_crown_multi.pt --cache data/vox_cache/train data/vox_cache_bite/train \\
      --val data/vox_cache_bite/val --exclude data/vox_lists/exclude_train.txt --out models/generation/voxel_crown_plus.pt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .voxel_crown import GRID, VOX, VoxDataset, build_model, make_inputs, make_targets, nn_dist, predict_points, surface_voxels

EDT_TRUNC = 5.0  # mm


def fdi_to_class(fdi: int | None) -> int:
    """FDI → 0..15（上颌 1..8 → 0..7，下颌 1..8 → 8..15；左右同类）。未知按 16 号。"""
    if not fdi or fdi <= 0:
        fdi = 16
    pos = max(1, min(8, fdi % 10)) - 1
    return pos if fdi // 10 in (1, 2) else 8 + pos


def edt_channels(x, trunc: float = EDT_TRUNC, chunk: int = 4096):
    """x (B,C,G,G,G) 0/1 → 截断欧氏距离场 / trunc（0 = 表面，1 = ≥trunc 远），分块做三遍一维平方距离最小化。"""
    import torch

    B, C, G = x.shape[0], x.shape[1], x.shape[-1]
    idx = torch.arange(G, device=x.device, dtype=torch.float32)
    d1 = (idx[:, None] - idx[None, :]) ** 2  # (G, G)
    big = (trunc / VOX + 2) ** 2
    out = torch.empty((B, C, G, G, G), device=x.device, dtype=torch.float32)
    with torch.no_grad():
        for b in range(B):
            for c in range(C):
                occ = x[b, c] > 0.5
                if not occ.any():
                    out[b, c] = 1.0
                    continue
                d2 = torch.where(occ, 0.0, big).float()
                for dim in range(3):
                    v = d2.movedim(dim, -1)
                    shp = v.shape
                    flat = v.reshape(-1, G)
                    res = torch.empty_like(flat)
                    for s in range(0, flat.shape[0], chunk):
                        res[s:s + chunk] = (flat[s:s + chunk, None, :] + d1[None]).min(2).values
                    d2 = res.reshape(shp).movedim(-1, dim)
                out[b, c] = (d2.clamp(max=big).sqrt() * VOX).clamp(max=trunc) / trunc
    return out


def build_plus(base, num_classes: int = 16, cond_dim: int = 128, heads: int = 8, layers: int = 2):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class VoxCrownPlus(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            fm = base.fm
            self.fm = fm
            self.edt_stem = nn.Conv3d(3, fm[0], 3, padding=1)
            nn.init.zeros_(self.edt_stem.weight)
            nn.init.zeros_(self.edt_stem.bias)
            self.fdi_emb = nn.Sequential(nn.Embedding(num_classes, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
            self.film = nn.ModuleList([nn.Linear(cond_dim, 2 * fm[i - 1]) for i in range(len(fm) - 1, 0, -1)])
            for f in self.film:
                nn.init.zeros_(f.weight)
                nn.init.zeros_(f.bias)
            d = fm[-1]
            layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d, dropout=0.0,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.attn = nn.TransformerEncoder(layer, num_layers=layers)
            self.pos = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
            self.attn_gate = nn.Parameter(torch.zeros(1))
            self.fdi_cls = fdi_to_class(16)

        def set_fdi(self, fdi):
            self.fdi_cls = fdi_to_class(int(fdi))

        def forward(self, x, fdi_cls=None):
            b = self.base
            B = x.shape[0]
            if fdi_cls is None:
                fdi_cls = torch.full((B,), self.fdi_cls, dtype=torch.long, device=x.device)
            cond = self.fdi_emb(fdi_cls)
            edt = edt_channels(x).to(x.dtype)
            skips = []
            h = x
            for i, e in enumerate(b.enc):
                if i:
                    h = F.max_pool3d(h, 2)
                h = e(h)
                if i == 0:
                    h = h + self.edt_stem(edt)
                skips.append(h)
            _, C, D, H, W = h.shape
            g = torch.linspace(-1, 1, D, device=h.device, dtype=h.dtype)
            coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(1, D * H * W, 3)
            t = h.flatten(2).transpose(1, 2)
            t = self.attn(t + self.pos(coords).to(t.dtype)) - t
            h = h + self.attn_gate.to(h.dtype) * t.transpose(1, 2).reshape(B, C, D, H, W)
            self.aux_out = []
            for j, (u, dcd) in enumerate(zip(b.up, b.dec)):
                h = dcd(u(h) + skips[-2 - j])
                sc, sh = self.film[j](cond).to(h.dtype).chunk(2, -1)
                h = h * (1 + sc[:, :, None, None, None]) + sh[:, :, None, None, None]
                if j < len(b.aux):
                    self.aux_out.append(b.aux[j](h))
            return b.head(h), h

        def refine_points(self, feat, logit, idx_list):
            return self.base.refine_points(feat, logit, idx_list)

    return VoxCrownPlus()


def load_plus(ck: dict, device="cuda"):
    m = build_plus(build_model(ck.get("f0", 32))).to(device)
    m.load_state_dict(ck["state"])
    return m.eval()


def cmpl_margin(pos, nrm, gt, occl_w: float = 0.0, margin_w: float = 0.0):
    """voxel_crown.cmpl + 颈缘额外权重：gt (M,8) 第 8 列是颈缘标记（离颈缘线 0.5 mm 内）。"""
    import torch

    k = gt[:, 6].abs()
    mg = gt[:, 7]
    w = torch.exp((k / k.mean().clamp(min=1e-6)).clamp(max=4)) + mg * (1 + margin_w)
    if occl_w:
        y = gt[:, 1]
        w = w * (1 + occl_w * torch.sigmoid((y - torch.quantile(y, 0.6)) / 0.5))
    d_gp, _ = nn_dist(gt[:, :3], pos)
    d_pg, i = nn_dist(pos, gt[:, :3])
    loss = (w * d_gp).sum() / w.sum() + (w[i] * d_pg).sum() / w[i].sum()
    nl = ((nrm - gt[i, 3:6]) ** 2).sum(1).mean()
    m = mg > 0.5
    md = d_gp[m].sqrt().mean() if m.any() else d_gp.new_zeros(())
    return loss, nl, (d_gp.sqrt().mean() + d_pg.sqrt().mean()) / 2, md


class PlusDataset(VoxDataset):
    def __getitem__(self, i):
        import torch

        d = super().__getitem__(i)
        z = np.load(self.files[i])
        d["fdi_cls"] = torch.tensor(fdi_to_class(int(z["fdi"]) if "fdi" in z.files else 16), dtype=torch.long)
        return d


def validate(model, vdl, device):
    """线上 validate 的口径（val_cd_l2 / val_cd）+ 颈缘：真值颈缘点 → 预测点平均距离（val_margin, mm）。"""
    import torch

    model.eval()
    cfs, cds, mds = [], [], []
    g = torch.Generator(device=device).manual_seed(0)
    for bt in vdl:
        x = make_inputs(bt, device)
        crown = bt["crown"].to(device)
        gt = bt["gt"].to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logit, feat = model(x, bt["fdi_cls"].to(device))
        with torch.no_grad():
            ref = model.refine_points(feat, logit.float(), surface_voxels(logit.float(), None))
        for b, (p, _) in enumerate(ref):
            a = p[torch.randperm(len(p), device=device, generator=g)[:10000]]
            t = crown[b][torch.randperm(crown.shape[1], device=device, generator=g)[:10000]]
            d1, _ = nn_dist(a, t)
            d2, _ = nn_dist(t, a)
            cfs.append((d1.mean() + d2.mean()).sqrt().item())
            cds.append(((d1.sqrt().mean() + d2.sqrt().mean()) / 2).item())
            m = gt[b, :, 7] > 0.5
            if m.any():
                dm, _ = nn_dist(gt[b, m, :3], p)
                mds.append(dm.sqrt().mean().item())
    model.train()
    return {"val_cd_l2": round(float(np.mean(cfs)), 4), "val_cd": round(float(np.mean(cds)), 4),
            "val_margin": round(float(np.mean(mds)), 4) if mds else None}


def train(init: Path, cache: list[Path], val: Path | None, out: Path, epochs: int, batch: int, lr: float, lr_base: float,
          workers: int, max_val: int, occl_w: float, margin_w: float, exclude: Path | None, max_iters: int) -> None:
    import torch
    import torch.nn.functional as F

    device = "cuda"
    files = sorted(f for c in cache for f in c.glob("*.npz"))
    if exclude is not None and exclude.exists():
        ex = set(exclude.read_text(encoding="utf-8").split())
        files = [f for f in files if f.stem not in ex and f.stem.split("_")[0] not in ex]
    vfiles = sorted(val.glob("*.npz"))[:max_val] if val else []
    dl = torch.utils.data.DataLoader(PlusDataset(files, True), batch_size=batch, shuffle=True, num_workers=workers,
                                     drop_last=True, persistent_workers=True, pin_memory=True)
    vdl = torch.utils.data.DataLoader(PlusDataset(vfiles, False), batch_size=batch, num_workers=workers) if vfiles else None
    ck0 = torch.load(init, map_location=device, weights_only=False)
    base = build_model(ck0.get("f0", 32))
    base.load_state_dict(ck0["state"], strict=False)
    model = build_plus(base).to(device)
    new = [p for n, p in model.named_parameters() if not n.startswith("base.")]
    opt = torch.optim.AdamW([{"params": list(model.base.parameters()), "lr": lr_base},
                             {"params": new, "lr": lr}], weight_decay=1e-5)
    n_it = len(dl) if not max_iters else min(len(dl), max_iters)
    total = epochs * n_it
    warm = min(300, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    pw = torch.tensor(10.0, device=device)
    print(json.dumps({"train": len(files), "val": len(vfiles), "iters_per_epoch": n_it,
                      "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                      "new_M": round(sum(p.numel() for p in new) / 1e6, 2), "margin_w": margin_w, "occl_w": occl_w}), flush=True)
    if vdl is not None:
        print(json.dumps({"epoch": 0, **validate(model, vdl, device)}), flush=True)  # = 线上模型
    out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        agg = {"bce": 0.0, "nrm": 0.0, "cmpl": 0.0, "cd": 0.0, "margin": 0.0}
        for it, bt in enumerate(dl):
            if it >= n_it:
                break
            with torch.no_grad():
                x = make_inputs(bt, device)
                occ, tn = make_targets(bt, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, feat = model(x, bt["fdi_cls"].to(device))
            logit = logit.float()
            bce = F.binary_cross_entropy_with_logits(logit[:, :1], occ, pos_weight=pw)
            m = occ[:, 0] > 0
            nrm = ((logit[:, 1:4] - tn) ** 2).sum(1)[m].mean()
            gt = bt["gt"].to(device)
            ref = model.refine_points(feat, logit, surface_voxels(logit.detach(), 12000))
            cl, pn, cdm, md = zip(*[cmpl_margin(p, n, gt[b], occl_w, margin_w) for b, (p, n) in enumerate(ref)])
            cl, pn = torch.stack(cl).mean(), torch.stack(pn).mean()
            loss = bce + nrm + 10 * cl + 0.1 * pn
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            agg["bce"] += bce.item(); agg["nrm"] += nrm.item(); agg["cmpl"] += cl.item()
            agg["cd"] += torch.stack(cdm).mean().item(); agg["margin"] += torch.stack(md).mean().item()
            if it % 200 == 0:
                print(json.dumps({"epoch": ep, "it": it, "bce": round(bce.item(), 4), "cd": round(torch.stack(cdm).mean().item(), 4),
                                  "gate": round(model.attn_gate.item(), 4), "min": round((time.time() - t0) / 60, 1)}), flush=True)
        rec = {"epoch": ep, **{k: round(v / n_it, 4) for k, v in agg.items()}, "minutes": round((time.time() - t0) / 60, 1)}
        if vdl is not None:
            rec.update(validate(model, vdl, device))
        print(json.dumps(rec), flush=True)
        state = {"arch": "plus", "state": model.state_dict(), "f0": ck0.get("f0", 32), "multi_tooth": ck0.get("multi_tooth", True),
                 "teeth": ck0.get("teeth", "posterior"), "init": str(init), "epoch": ep, "val": rec}
        torch.save(state, out.with_suffix(".last.pt"))
        score = rec.get("val_cd_l2", rec["cd"])
        if score < best:
            best = score
            torch.save(state, out)


def main() -> None:
    ap = argparse.ArgumentParser(description="体素牙冠模型加强版：线上模型热启动 + 距离场 / 注意力 / 牙位 + 颈缘贴合损失")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--init", type=Path, required=True)
    t.add_argument("--cache", type=Path, nargs="+", required=True)
    t.add_argument("--val", type=Path)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4, help="新加模块的学习率")
    t.add_argument("--lr-base", type=float, default=3e-5, help="线上模型那部分的学习率")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--max-val", type=int, default=100)
    t.add_argument("--occl-w", type=float, default=0.0)
    t.add_argument("--margin-w", type=float, default=4.0, help="颈缘点在 CMPL 里的额外权重")
    t.add_argument("--exclude", type=Path)
    t.add_argument("--max-iters", type=int, default=0, help="每轮最多迭代数（0 = 全部）")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.init, a.cache, a.val, a.out, a.epochs, a.batch_size, a.lr, a.lr_base, a.workers, a.max_val,
              a.occl_w, a.margin_w, a.exclude, a.max_iters)


if __name__ == "__main__":
    main()
