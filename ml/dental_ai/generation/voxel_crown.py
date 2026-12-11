"""体素牙冠模型（照 VBCD 的结构）：预备体、邻牙、对颌放进 128³ 体素（20 mm 立方体、0.156 mm 一格），
3D 残差 U-Net 出牙冠表面占据 + 法向，表面体素再用逐点精修器出亚体素偏移和法向（曲率 / 颈缘加权的倒角损失 CMPL）。

和 VBCD 原版的区别（原版代码不完整，这些是我们自己定的）：
- 立方体中心用预备体包围盒中心（+ 训练集平均的牙冠偏移），不用技师牙冠的包围盒（那是真值，推理时没有）；
- 输入 3 个通道（预备体 / 邻牙 / 对颌）分开，不是混在一个通道；
- 体素法向损失只在真值表面体素上算；
- 曲率 = 网格顶点法向和邻居的偏差 / 边长，颈缘 = 离牙冠开口边 0.5 mm 以内。

数据（FDI 16 Crown Dataset）坐标：y 朝咬合面，单位 mm。

    python -m dental_ai.generation.voxel_crown cache --data ~/zyt/dental_data/crownfusion/CrownFusion --split train --out ../data/vox_cache/train
    python -m dental_ai.generation.voxel_crown train --cache ../data/vox_cache/train --val ../data/vox_cache/val --out ../runs/voxel/vox.pt
    python -m dental_ai.generation.voxel_crown eval --data ... --split test --model ../runs/voxel/vox.pt --out ../runs/voxel/cf_test
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

GRID, VOX = 128, 0.15625  # 128 × 0.15625 = 20 mm
HALF = GRID * VOX / 2
Y_OFF = 1.26  # 训练集：技师牙冠包围盒中心比预备体包围盒中心高 1.26 mm（y）
N_CROWN, N_GT, N_PREP, N_CTX = 60000, 8192, 40000, 30000


# ---------------------------------------------------------------- 缓存
def _cache_case(args):
    import trimesh
    from scipy.spatial import cKDTree

    from ..eval_crownfusion import load_case, rim_points

    d, out = args
    dest = out / f"{d.name}.npz"
    if dest.exists():
        return True
    try:
        pts, props, prep, crown = load_case(d)
        seed = int(d.name)
        p, fi = trimesh.sample.sample_surface(crown, N_CROWN, seed=seed)
        nrm = np.asarray(crown.face_normals)[fi]
        if ((p - p.mean(0)) * nrm).sum(1).mean() < 0:
            nrm = -nrm
        vn = np.asarray(crown.vertex_normals)
        e, ln = crown.edges_unique, crown.edges_unique_length
        val = (1 - (vn[e[:, 0]] * vn[e[:, 1]]).sum(1)) / np.maximum(ln, 1e-3)
        n = len(vn)
        k = (np.bincount(e[:, 0], val, n) + np.bincount(e[:, 1], val, n)) / np.maximum(
            np.bincount(e[:, 0], None, n) + np.bincount(e[:, 1], None, n), 1)
        kp = k[np.asarray(crown.faces)[fi]].mean(1)
        rim = rim_points(crown)
        mg = (cKDTree(rim).query(p)[0] < 0.5) if len(rim) else np.zeros(len(p), bool)
        pp, _ = trimesh.sample.sample_surface(prep, N_PREP, seed=seed + 1)
        tooth = props[:, 1] == 0
        np.savez(dest, crown=np.concatenate([p, nrm, kp[:, None], mg[:, None]], 1).astype(np.float16),
                 prep=pp.astype(np.float32), ctx=pts[:, :3].astype(np.float32), ctx_type=(~tooth).astype(np.int8))
        return True
    except Exception as exc:  # noqa: BLE001
        print("skip", d.name, type(exc).__name__, exc, flush=True)
        return False


def build_cache(data: Path, split: str, out: Path, workers: int) -> int:
    import multiprocessing as mp

    ids = json.load(open(data / {"test": "testing.json", "val": "validation.json", "train": "training.json"}[split]))
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        return sum(pool.imap_unordered(_cache_case, [(data / split / str(c), out) for c in ids], chunksize=8))


def crop_center(prep: np.ndarray) -> np.ndarray:
    return (prep.min(0) + prep.max(0)) / 2 + np.array([0, Y_OFF, 0])


class VoxDataset:
    def __init__(self, files, train: bool):
        self.files, self.train = list(files), train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch

        z = np.load(self.files[i])
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        prep, ctx, ct, crown = z["prep"], z["ctx"], z["ctx_type"].astype(np.int64), z["crown"].astype(np.float32)
        if ct.size and ct.max() >= 2 and not (ct == 0).any():
            ct = ct - 1  # 兼容 Bite2Text 缓存（1=邻牙, 2=对颌）→ 统一到 0=邻牙, 1=对颌
        c = crop_center(prep)
        if self.train:
            c = c + rng.normal(0, 0.4, 3)  # 中心抖动，推理时预备体估的中心也会偏
        gt = crown[rng.choice(len(crown), N_GT, replace=len(crown) < N_GT)]
        n_surf = 20000
        csurf = crown if len(crown) == n_surf else crown[rng.choice(len(crown), n_surf, replace=len(crown) < n_surf)]
        ctx6 = np.zeros((N_CTX, 4), np.float32)
        m = min(len(ctx), N_CTX)
        sel = rng.choice(len(ctx), m, replace=False)
        ctx6[:m, :3], ctx6[:m, 3] = ctx[sel] - c, ct[sel] + 1  # 1 = 邻牙、2 = 对颌、0 = 空
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
        return {"prep": t(prep - c), "ctx": t(ctx6), "crown": t(csurf[:, :3] - c), "crown_n": t(csurf[:, 3:6]),
                "gt": t(np.concatenate([gt[:, :3] - c, gt[:, 3:]], 1)), "center": t(c)}


# ---------------------------------------------------------------- 体素化（GPU）
def voxelize(points, channel, b_idx, B, C, device):
    """points (M,3) mm（立方体中心为原点）、channel (M,) 通道、b_idx (M,) 样本 → (B,C,G,G,G) 0/1。"""
    import torch

    ijk = torch.floor((points + HALF) / VOX).long()
    ok = ((ijk >= 0) & (ijk < GRID)).all(1)
    ijk, channel, b_idx = ijk[ok], channel[ok], b_idx[ok]
    g = torch.zeros(B * C * GRID ** 3, device=device)
    flat = (((b_idx * C + channel) * GRID + ijk[:, 0]) * GRID + ijk[:, 1]) * GRID + ijk[:, 2]
    g[flat] = 1
    return g.view(B, C, GRID, GRID, GRID)


def make_inputs(batch, device):
    import torch

    prep, ctx = batch["prep"].to(device), batch["ctx"].to(device)
    B = prep.shape[0]
    bp = torch.arange(B, device=device).repeat_interleave(prep.shape[1])
    bc = torch.arange(B, device=device).repeat_interleave(ctx.shape[1])
    t = ctx[..., 3].reshape(-1).long()
    keep = t > 0
    pts = torch.cat([prep.reshape(-1, 3), ctx[..., :3].reshape(-1, 3)[keep]])
    ch = torch.cat([torch.zeros(len(bp), dtype=torch.long, device=device), t[keep]])
    return voxelize(pts, ch, torch.cat([bp, bc[keep]]), B, 3, device)


def make_targets(batch, device):
    """真值：表面占据 (B,1,G³) + 每个表面体素的平均法向 (B,3,G³)。"""
    import torch

    crown, cn = batch["crown"].to(device), batch["crown_n"].to(device)
    B, M = crown.shape[:2]
    ijk = torch.floor((crown.reshape(-1, 3) + HALF) / VOX).long()
    b = torch.arange(B, device=device).repeat_interleave(M)
    ok = ((ijk >= 0) & (ijk < GRID)).all(1)
    flat = ((b * GRID + ijk[:, 0]) * GRID + ijk[:, 1]) * GRID + ijk[:, 2]
    flat, nn_ = flat[ok], cn.reshape(-1, 3)[ok]
    occ = torch.zeros(B * GRID ** 3, device=device)
    occ[flat] = 1
    nsum = torch.zeros(B * GRID ** 3, 3, device=device).index_add_(0, flat, nn_)
    nsum = torch.nn.functional.normalize(nsum, dim=1)
    return occ.view(B, 1, GRID, GRID, GRID), nsum.view(B, GRID, GRID, GRID, 3).permute(0, 4, 1, 2, 3)


# ---------------------------------------------------------------- 网络
def build_model(f0: int = 32, levels: int = 5):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RB(nn.Module):  # VBCD 的 ResNetBlock，顺序 GroupNorm → Conv → ReLU
        def __init__(self, cin, cout):
            super().__init__()
            self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()
            self.n1, self.c1 = nn.GroupNorm(8, cout), nn.Conv3d(cout, cout, 3, padding=1, bias=False)
            self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv3d(cout, cout, 3, padding=1, bias=False)

        def forward(self, x):
            x = self.skip(x)
            h = F.relu(self.c1(self.n1(x)))
            return F.relu(self.c2(self.n2(h)) + x)

    class VoxCrown(nn.Module):
        def __init__(self):
            super().__init__()
            fm = [f0 * 2 ** i for i in range(levels)]
            self.fm = fm
            self.enc = nn.ModuleList([RB(3 if i == 0 else fm[i - 1], fm[i]) for i in range(levels)])
            self.up = nn.ModuleList([nn.ConvTranspose3d(fm[i], fm[i - 1], 3, stride=2, padding=1, output_padding=1, bias=False)
                                     for i in range(levels - 1, 0, -1)])
            self.dec = nn.ModuleList([RB(fm[i - 1], fm[i - 1]) for i in range(levels - 1, 0, -1)])
            self.head = nn.Conv3d(fm[0], 4, 1)  # 占据 logit + 法向
            # 多尺度监督（MADCrowner）：除最后一级外每级解码器出一个占据 logit，和下采样的真值比（只在训练时用）
            self.aux = nn.ModuleList([nn.Conv3d(fm[i - 1], 1, 1) for i in range(levels - 1, 1, -1)])
            self.refine = nn.Sequential(nn.Linear(fm[0] + 4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 6))
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)

        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                if i:
                    x = F.max_pool3d(x, 2)
                x = e(x)
                skips.append(x)
            self.aux_out = []
            for j, (u, d) in enumerate(zip(self.up, self.dec)):
                x = d(u(x) + skips[-2 - j])  # VBCD：跳连相加
                if j < len(self.aux):
                    self.aux_out.append(self.aux[j](x))
            return self.head(x), x

        def refine_points(self, feat, logit, idx_list):
            """idx_list：每个样本的表面体素下标 (N,3) → 精修后的点 (N,3) mm（立方体中心为原点）、法向 (N,3)。"""
            out = []
            for b, ijk in enumerate(idx_list):
                f = feat[b, :, ijk[:, 0], ijk[:, 1], ijk[:, 2]].T.float()
                lg = logit[b, :, ijk[:, 0], ijk[:, 1], ijk[:, 2]].T.float()
                o = self.refine(torch.cat([f, lg], 1))
                pos = (ijk.float() + 0.5) * VOX - HALF + 2 * VOX * torch.tanh(o[:, :3])  # 偏移最多 2 格
                out.append((pos, F.normalize(o[:, 3:] + lg[:, 1:4], dim=1)))
            return out

    return VoxCrown()


def surface_voxels(logit, cap: int | None, gen=None):
    """logit (B,4,G³) → 每个样本 sigmoid > 0.5 的体素下标；cap 限制个数（随机取）。"""
    import torch

    out = []
    for b in range(logit.shape[0]):
        ijk = (logit[b, 0] > 0).nonzero()
        if len(ijk) == 0:  # 一个都没有：取最大的 1000 个
            flat = logit[b, 0].flatten().topk(1000)[1]
            ijk = torch.stack([flat // GRID ** 2, flat // GRID % GRID, flat % GRID], 1)
        if cap and len(ijk) > cap:
            ijk = ijk[torch.randperm(len(ijk), device=ijk.device, generator=gen)[:cap]]
        out.append(ijk)
    return out


def nn_dist(a, b, chunk: int = 4096):
    """a (N,3)、b (M,3) → a 每个点到 b 的最近距离平方、下标。"""
    import torch

    ds, ids = [], []
    for s in range(0, len(a), chunk):
        d = torch.cdist(a[s:s + chunk], b)
        m, i = d.min(1)
        ds.append(m ** 2)
        ids.append(i)
    return torch.cat(ds), torch.cat(ids)


def cmpl(pos, nrm, gt, occl_w: float = 0.0):
    """VBCD 的 CMPL：双向最近点距离平方，按 exp(|曲率|/平均) + 颈缘 加权；外加法向 MSE。gt (M,8)：xyz、法向、曲率、颈缘。"""
    import torch

    k = gt[:, 6].abs()
    w = torch.exp((k / k.mean().clamp(min=1e-6)).clamp(max=4)) + gt[:, 7]
    if occl_w:  # 咬合面加权：真值点里靠上（y 高）的那部分
        y = gt[:, 1]
        w = w * (1 + occl_w * torch.sigmoid((y - torch.quantile(y, 0.6)) / 0.5))
    d_gp, _ = nn_dist(gt[:, :3], pos)
    d_pg, i = nn_dist(pos, gt[:, :3])
    loss = (w * d_gp).sum() / w.sum() + (w[i] * d_pg).sum() / w[i].sum()
    nl = ((nrm - gt[i, 3:6]) ** 2).sum(1).mean()
    return loss, nl, (d_gp.sqrt().mean() + d_pg.sqrt().mean()) / 2


# ---------------------------------------------------------------- 训练
def train(cache: list[Path], val: Path | None, out: Path, epochs: int, batch: int, lr: float, f0: int,
          refine_from: int, workers: int, init: Path | None, max_val: int, occl_w: float = 0.0, deep_sup: float = 0.0,
          exclude: Path | None = None, teeth: str = "posterior") -> None:
    import torch
    import torch.nn.functional as F

    device = "cuda"
    files = sorted(f for c in cache for f in c.glob("*.npz"))
    multi_tooth = len(cache) > 1
    if exclude is not None and exclude.exists():
        ex = set(exclude.read_text(encoding="utf-8").split())
        n0 = len(files)
        files = [f for f in files if f.stem not in ex and f.stem.split("_")[0] not in ex]
        print(json.dumps({"excluded": n0 - len(files), "multi_tooth": multi_tooth}), flush=True)
    vfiles = sorted(val.glob("*.npz"))[:max_val] if val else []
    dl = torch.utils.data.DataLoader(VoxDataset(files, True), batch_size=batch, shuffle=True, num_workers=workers,
                                     drop_last=True, persistent_workers=True, pin_memory=True)
    vdl = torch.utils.data.DataLoader(VoxDataset(vfiles, False), batch_size=batch, num_workers=workers) if vfiles else None
    model = build_model(f0).to(device)
    if init:
        miss = model.load_state_dict(torch.load(init, map_location=device, weights_only=False)["state"], strict=False)
        print(json.dumps({"init_missing": list(miss.missing_keys)}), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    pw = torch.tensor(10.0, device=device)
    best = float("inf")
    print(json.dumps({"train": len(files), "val": len(vfiles), "params_M": sum(p.numel() for p in model.parameters()) / 1e6}), flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        use_ref = ep > refine_from
        agg = {"bce": 0.0, "nrm": 0.0, "cmpl": 0.0, "pn": 0.0, "cd": 0.0}
        for it, bt in enumerate(dl):
            with torch.no_grad():
                x = make_inputs(bt, device)
                occ, tn = make_targets(bt, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, feat = model(x)
            logit = logit.float()
            bce = F.binary_cross_entropy_with_logits(logit[:, :1], occ, pos_weight=pw)
            m = occ[:, 0] > 0
            nrm = ((logit[:, 1:4] - tn) ** 2).sum(1)[m].mean()
            loss = bce + nrm
            if deep_sup:
                for k, a in enumerate(model.aux_out):
                    f = GRID // a.shape[-1]
                    tgt = F.max_pool3d(occ, f)
                    loss = loss + deep_sup * F.binary_cross_entropy_with_logits(a.float(), tgt, pos_weight=pw)
            if use_ref:
                gt = bt["gt"].to(device)
                ref = model.refine_points(feat, logit, surface_voxels(logit.detach(), 12000))
                cl, pn, cdm = zip(*[cmpl(p, n, gt[b], occl_w) for b, (p, n) in enumerate(ref)])
                cl, pn = torch.stack(cl).mean(), torch.stack(pn).mean()
                loss = loss + 10 * cl + 0.1 * pn  # 距离平方 mm² 量级小，放大
                agg["cmpl"] += cl.item(); agg["pn"] += pn.item(); agg["cd"] += torch.stack(cdm).mean().item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            agg["bce"] += bce.item(); agg["nrm"] += nrm.item()
            if it % 200 == 0:
                print(json.dumps({"epoch": ep, "it": it, "bce": round(bce.item(), 4), "min": round((time.time() - t0) / 60, 1)}), flush=True)
        rec = {"epoch": ep, **{k: round(v / len(dl), 4) for k, v in agg.items()}, "minutes": round((time.time() - t0) / 60, 1)}
        if vdl is not None:
            rec.update(validate(model, vdl, device))
        print(json.dumps(rec), flush=True)
        state = {"state": model.state_dict(), "f0": f0, "multi_tooth": multi_tooth, "teeth": teeth if multi_tooth else "16", "epoch": ep, "val": rec}
        torch.save(state, out.with_suffix(".last.pt"))
        score = rec.get("val_cd_l2", rec["cd"] or rec["bce"])
        if use_ref and score < best:
            best = score
            torch.save(state, out)


def predict_points(model, x, n_out: int | None = None):
    """输入体素 → 每个样本精修后的点、法向（立方体坐标）。"""
    import torch

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logit, feat = model(x)
    with torch.no_grad():
        return model.refine_points(feat, logit.float(), surface_voxels(logit.float(), None))


def validate(model, vdl, device):
    import torch

    model.eval()
    cds, cfs, ns = [], [], []
    g = torch.Generator(device=device).manual_seed(0)
    for bt in vdl:
        x = make_inputs(bt, device)
        crown = bt["crown"].to(device)
        for b, (p, _) in enumerate(predict_points(model, x)):
            ns.append(len(p))
            a = p[torch.randperm(len(p), device=device, generator=g)[:10000]]
            t = crown[b][torch.randperm(crown.shape[1], device=device, generator=g)[:10000]]
            d1, _ = nn_dist(a, t)
            d2, _ = nn_dist(t, a)
            cfs.append((d1.mean() + d2.mean()).sqrt().item())
            cds.append(((d1.sqrt().mean() + d2.sqrt().mean()) / 2).item())
    model.train()
    return {"val_cd_l2": round(float(np.mean(cfs)), 4), "val_cd": round(float(np.mean(cds)), 4), "val_pts": int(np.mean(ns))}


def load(path: Path, device="cuda"):
    import torch

    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("arch") == "plus":  # 加强版（voxel_crown_plus：线上模型 + 距离场 / 注意力 / 牙位）
        from .voxel_crown_plus import load_plus

        return load_plus(ck, device)
    if ck.get("arch") == "crown_flow":  # 潜空间流匹配（crown_flow），包成体素模型的接口
        from .crown_flow import load_flow

        return load_flow(ck, device)
    m = build_model(ck.get("f0", 32)).to(device)
    m.load_state_dict(ck["state"], strict=False)  # 旧模型没有多尺度头
    return m.eval()


def evaluate(data: Path, split: str, model_path: Path, out: Path, limit: int | None) -> None:
    """真实预备体测试集：和 eval_crownfusion 一样的 CD-L2（各 1 万点：技师牙冠网格表面采样 vs 生成的点）。"""
    import torch
    from scipy.spatial import cKDTree

    from ..eval_crownfusion import load_case, surface_points

    model = load(model_path)
    ids = json.load(open(data / {"test": "testing.json", "val": "validation.json", "train": "training.json"}[split]))[:limit]
    out.mkdir(parents=True, exist_ok=True)
    rows, t_inf = [], []
    for k, cid in enumerate(ids):
        d = data / split / str(cid)
        pts, props, prep, crown = load_case(d)
        pp = surface_points(prep, N_PREP, int(cid) + 1)
        c = crop_center(pp)
        bt = {"prep": torch.tensor(pp - c, dtype=torch.float32)[None],
              "ctx": torch.tensor(np.concatenate([pts[:, :3] - c, (props[:, 1:2] + 1)], 1), dtype=torch.float32)[None]}
        torch.cuda.synchronize(); t = time.time()
        p, n = predict_points(model, make_inputs(bt, "cuda"))[0]
        torch.cuda.synchronize(); t_inf.append(time.time() - t)
        p = p.cpu().numpy() + c
        rng = np.random.default_rng(1)
        a10 = p[rng.choice(len(p), 10000, replace=len(p) < 10000)]
        b10 = surface_points(crown, 10000, 1)
        da, db = cKDTree(b10).query(a10)[0], cKDTree(a10).query(b10)[0]
        rows.append({"case": str(cid), "cd_l2_cf": float(np.sqrt((da ** 2).mean() + (db ** 2).mean())),
                     "cd": float((da.mean() + db.mean()) / 2), "gen_to_gt": float(da.mean()), "gt_to_gen": float(db.mean()),
                     "height_err": float(p[:, 1].max() - np.asarray(crown.vertices)[:, 1].max()), "n_pts": len(p)})
        if k < 12:
            np.save(out / f"{cid}_pts.npy", np.concatenate([p, n.cpu().numpy()], 1).astype(np.float32))
    json.dump(rows, open(out / "rows.json", "w"))
    s = {"n": len(rows), **{k: {"median": round(float(np.median([r[k] for r in rows])), 3), "mean": round(float(np.mean([r[k] for r in rows])), 3)}
                           for k in ("cd_l2_cf", "cd", "gen_to_gt", "gt_to_gen", "height_err", "n_pts")},
         "ms_per_case": round(1000 * float(np.median(t_inf[3:] or t_inf)), 1)}
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(s, ensure_ascii=False))


def fit_mesh(verts, faces, fixed, pts, iters: int = 150, lap: float = 0.5, trunc: float = 1.0, subdivide: bool = True):
    """把网格贴到点上：顶点位移 = 优化“网格表面采样 ↔ 点”的双向倒角 + 位移场的拉普拉斯平滑；fixed 顶点（底边）不动。
    点 → 网格方向距离超过 trunc mm 的点不算（体素零散的外层点）。返回 (顶点, 面)。"""
    import torch
    import trimesh

    if subdivide:  # 细分一次：形状模型网格顶点少，窝沟出不来
        from trimesh.grouping import group_rows

        verts, faces = trimesh.remesh.subdivide(verts, faces)
        es = trimesh.Trimesh(verts, faces, process=False).edges_sorted
        fixed = np.unique(es[group_rows(es, require_count=1)]) if len(fixed) else []  # 细分后的开口边上的点（原底边 + 新中点）
    dev = "cuda"
    V0 = torch.tensor(verts, dtype=torch.float32, device=dev)
    F_ = torch.tensor(np.asarray(faces), dtype=torch.long, device=dev)
    P = torch.tensor(pts, dtype=torch.float32, device=dev)
    n = len(V0)
    e = torch.cat([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]])
    e = torch.cat([e, e.flip(1)])
    deg = torch.zeros(n, device=dev).index_add_(0, e[:, 0], torch.ones(len(e), device=dev))
    free = torch.ones(n, 1, device=dev)
    if len(fixed):
        free[torch.tensor(fixed, dtype=torch.long, device=dev)] = 0
    D = torch.zeros_like(V0, requires_grad=True)
    opt = torch.optim.Adam([D], lr=0.02)
    g = torch.Generator(device=dev).manual_seed(0)
    NS = 12000
    for _ in range(iters):
        V = V0 + D * free
        fi = torch.randint(0, len(F_), (NS,), device=dev, generator=g)
        uv = torch.rand(NS, 2, device=dev, generator=g)
        flip = uv.sum(1) > 1
        uv[flip] = 1 - uv[flip]
        tri = V[F_[fi]]
        s = tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
        p = P[torch.randint(0, len(P), (NS,), device=dev, generator=g)]
        dm = torch.cdist(s, p)  # 一次算两个方向
        d_sp = dm.min(1)[0] ** 2
        d_ps = dm.min(0)[0] ** 2
        d_ps = d_ps[d_ps < trunc ** 2]
        Dm = D * free
        lp = Dm - torch.zeros_like(Dm).index_add_(0, e[:, 0], Dm[e[:, 1]]) / deg[:, None]
        loss = d_sp.mean() + d_ps.mean() + lap * (lp ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (V0 + D * free).detach().cpu().numpy().astype(float), np.asarray(faces)


def poisson_project(verts, faces, pts, nrm, sigma: float = 1.0, blend: float = 1.0, taubin: int = 3, subdivide: bool = True,
                    groove: float | None = None):
    """贴好的网格 → 顶点投影到体素点 + 法向做的泊松重建表面上（光滑，去掉逐顶点贴点带来的小凹凸）。
    开边界（底边）不动，离底边 blend mm 以内线性过渡；泊松表面被裁掉的地方（离它 1.5 mm 以上）不投。再做几次 Taubin 平滑。"""
    import trimesh
    from scipy.spatial import cKDTree
    from trimesh.grouping import group_rows

    from .poisson import poisson_mesh

    pm = poisson_mesh(pts, nrm, 192, sigma, 0.3)
    import os

    from .poisson import deepen_grooves

    # 窝沟加深（数据坐标 y 朝咬合面）：泊松表面上窄沟 × (1 + groove)。不刻线（窝沟锐化默认关）时 1.75 倍沟深约 0.227 mm（技师 0.228）
    groove = float(os.environ.get("VOXEL_GROOVE", 1.75)) if groove is None else groove
    if groove > 0:
        pm = deepen_grooves(pm, groove)
    if subdivide:  # 再细分一次，投影后窝沟、牙尖更圆顺
        verts, faces = trimesh.remesh.subdivide(np.asarray(verts, float), np.asarray(faces))
    v = np.asarray(verts, float).copy()
    m = trimesh.Trimesh(v, faces, process=False)
    es = m.edges_sorted
    rim = np.unique(es[group_rows(es, require_count=1)])
    w = np.clip(cKDTree(v[rim]).query(v)[0] / blend, 0, 1) if len(rim) else np.ones(len(v))
    w_rim = w
    cp, dist, _ = trimesh.proximity.closest_point(pm, v)
    w = w * (dist < 1.5)
    out = trimesh.Trimesh(v + w[:, None] * (cp - v), faces, process=False)
    if taubin:
        trimesh.smoothing.filter_taubin(out, lamb=0.5, nu=-0.53, iterations=taubin)
        if len(rim):
            out.vertices[rim] = v[rim]
    iters = int(os.environ.get("VOXEL_UNTANGLE", 30))
    if iters > 0:  # 去折叠：投影时凹处的顶点挤在一起、小三角形翻过来（渲染成白点、侧面条纹）
        uv = untangle(np.asarray(out.vertices, float), np.asarray(faces), pm, w_rim, iters)
        rel = float(os.environ.get("VOXEL_COLLAPSE", 0.5))
        if rel > 0:  # 摊不开的针状小三角形：短边合并掉（底边不动），再摊 10 轮
            uv, faces, _ = collapse_short(uv, np.asarray(faces), rel)
            m2 = trimesh.Trimesh(uv, faces, process=False)
            es2 = m2.edges_sorted
            rim2 = np.unique(es2[group_rows(es2, require_count=1)])
            w2 = np.clip(cKDTree(uv[rim2]).query(uv)[0] / blend, 0, 1) if len(rim2) else np.ones(len(uv))
            uv = untangle(uv, faces, pm, w2, 10)
        band = float(os.environ.get("VOXEL_STITCH", 0.6))
        if band > 0:  # 中间换成泊松表面自己的网格（没有翻折），底边一条带留着，两者缝起来
            try:
                st = stitch_poisson(trimesh.Trimesh(uv, faces, process=False), pm, band=band, gap=0.15)
            except Exception:  # noqa: BLE001
                st = None
            if st is not None and st.is_winding_consistent and len(_boundary_loops(st)) == 1:
                return np.asarray(st.vertices, float), np.asarray(st.faces)
        return uv, np.asarray(faces)
    return np.asarray(out.vertices, float), np.asarray(faces)


def occlusal_surface(verts, faces, pts, nrm, lib_dir, anterior: bool = False):
    """贴好的网格 → 最终外表面（数据坐标）：泊松重建表面 + 咬合面起伏。
    有技师咬合面库（lib_dir，OCCL_LIBRARY=1 默认开）时：泊松表面不加深窝沟，咬合面比 1 mm 细的起伏借检索 + 对齐后的技师牙冠；
    没有库或出错时：泊松表面 + 窝沟加深（VOXEL_GROOVE）+ 窝沟锐化（默认关）。返回 (verts, faces, info)。"""
    import os
    from pathlib import Path

    info = {}
    lib_dir = Path(lib_dir)
    if anterior:  # 前牙（切牙、尖牙）没有窝沟：咬合面库是 16 号的技师牙冠、窝沟加深 / 锐化都是给后牙的，只要光滑的泊松表面
        v, f = poisson_project(verts, faces, pts, nrm, groove=0.0)
        return v, f, {"occl_library": "anterior_skip"}
    if os.environ.get("OCCL_LIBRARY", "1") == "1" and (lib_dir / "keys.npz").exists():
        try:
            from .occl_library import borrow

            v0, f0 = poisson_project(verts, faces, pts, nrm, groove=0.0)
            v1, info = borrow(v0, f0, lib_dir)
            if isinstance(info.get("occl_library"), int):
                return v1, f0, info
        except Exception as exc:  # noqa: BLE001
            info = {"occl_library_skipped": f"{type(exc).__name__}: {exc}"}
    v, f = poisson_project(verts, faces, pts, nrm)
    from .groove_sharpen import sharpen  # 窝沟锐化：沿窝沟中心线刻窄 V 沟（默认关，VOXEL_SHARPEN 打开）

    try:
        v, f = sharpen(v, f)
    except Exception as exc:  # noqa: BLE001
        info["sharpen_skipped"] = f"{type(exc).__name__}: {exc}"
    return v, f, info


def _nbr_mean(v, e, deg):
    """每个顶点的邻点平均（np.bincount，比 np.add.at 快很多）。"""
    n = len(v)
    out = np.empty_like(v)
    for k in range(v.shape[1]):
        out[:, k] = np.bincount(e[:, 0], v[e[:, 1], k], n) + np.bincount(e[:, 1], v[e[:, 0], k], n)
    return out / deg


def _boundary_loops(m):
    """按面的方向走的开口圈（有序顶点索引），按长度从大到小。"""
    from trimesh.grouping import group_rows

    f = np.asarray(m.faces)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    be = e[group_rows(np.sort(e, 1), require_count=1)]
    nxt = {int(a): int(b) for a, b in be}
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, x = [], s
        while x not in seen and x in nxt:
            seen.add(x)
            loop.append(x)
            x = nxt[x]
        if len(loop) > 2:
            loops.append(np.array(loop))
    return sorted(loops, key=len, reverse=True)


def _fill_holes(P, holes, ref):
    """补洞：每个洞从中心扇形三角化，中心点放到 ref（原来的牙冠网格）表面上；洞较大时加一圈中间点。补完的地方 Taubin 几次。"""
    import trimesh

    v = [np.asarray(P.vertices, float)]
    f = [np.asarray(P.faces)]
    n0 = len(v[0])
    new_ids = []
    for L in holes:
        L = np.asarray(L)
        ring = v[0][L]
        c = ring.mean(0)
        c = trimesh.proximity.closest_point(ref, c[None])[0][0]
        base = n0 + sum(len(x) for x in v[1:])
        if len(L) > 24:  # 大洞：加一圈半径一半的中间点
            mid = 0.5 * (ring + c)
            mid = trimesh.proximity.closest_point(ref, mid)[0]
            v.append(mid)
            v.append(c[None])
            k = len(L)
            mids = base + np.arange(k)
            ci = base + k
            for i in range(k):
                a, b = L[i], L[(i + 1) % k]
                ma, mb = mids[i], mids[(i + 1) % k]
                f.append(np.array([[b, a, ma], [b, ma, mb], [mb, ma, ci]]))
            new_ids += list(mids) + [ci]
        else:
            v.append(c[None])
            ci = base
            k = len(L)
            f.append(np.array([[L[(i + 1) % k], L[i], ci] for i in range(k)]))
            new_ids.append(ci)
    V = np.vstack(v)
    F = np.vstack(f)
    out = trimesh.Trimesh(V, F, process=False)
    # 补的点和洞边一圈 Taubin
    e = out.edges_unique
    nv = len(V)
    act = np.zeros(nv, bool)
    act[new_ids] = True
    for L in holes:
        act[np.asarray(L)] = True
    deg = np.maximum(np.bincount(e.ravel(), minlength=nv), 1).astype(float)[:, None]
    w = act[:, None].astype(float)
    for _ in range(6):
        for s in (0.5, -0.53):
            acc = np.empty_like(V)
            for k in range(3):
                acc[:, k] = np.bincount(e[:, 0], V[e[:, 1], k], nv) + np.bincount(e[:, 1], V[e[:, 0], k], nv)
            V = V + s * (acc / deg - V) * w
    return trimesh.Trimesh(V, F, process=False)


def _zipper(A, B, P):
    """两圈（同一旋转方向）之间铺三角形带，P 是两圈共用的顶点数组。"""
    from scipy.spatial import cKDTree

    n, m = len(A), len(B)
    B = np.roll(B, -int(cKDTree(P[B]).query(P[A[0]])[1]))
    i = j = 0
    tris = []
    while i < n or j < m:
        a0, a1 = A[i % n], A[(i + 1) % n]
        b0, b1 = B[j % m], B[(j + 1) % m]
        da = np.linalg.norm(P[a1] - P[b0]) if i < n else np.inf
        db = np.linalg.norm(P[a0] - P[b1]) if j < m else np.inf
        if da <= db:
            tris.append((a0, a1, b0))
            i += 1
        else:
            tris.append((a0, b1, b0))
            j += 1
    return np.array(tris)


def stitch_poisson(m, pm, band: float = 0.6, keep_near: float = 0.5, gap: float = 0.15, iters: int = 30):
    """牙冠网格 = m 靠底边 band mm 的一条带（底边贴颈缘线，不动）+ 中间直接用泊松表面 pm 自己的网格（没有翻折），缝起来，
    缝合处摊平贴回。40 例上翻折再降一大截、底边不动、形状不变。失败返回 None。"""
    import trimesh
    from scipy.spatial import cKDTree

    v = np.asarray(m.vertices, float)
    rl = _boundary_loops(m)
    if not rl:
        return None
    rim = rl[0]
    d_rim = cKDTree(v[rim]).query(v)[0]
    B = m.submesh([np.flatnonzero((d_rim[np.asarray(m.faces)] < band).any(1))], append=True, repair=False)
    pv, pf = np.asarray(pm.vertices, float), np.asarray(pm.faces)
    inner_v = v[d_rim >= band]
    if not len(inner_v):
        return None
    ok = (cKDTree(v[rim]).query(pv)[0] >= band + gap) & (cKDTree(inner_v).query(pv)[0] < keep_near)
    P = pm.submesh([np.flatnonzero(ok[pf].all(1))], append=True, repair=False)
    if not len(P.faces):
        return None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    fa = P.face_adjacency
    nF = len(P.faces)
    _, lab = connected_components(coo_matrix((np.ones(len(fa)), (fa[:, 0], fa[:, 1])), shape=(nF, nF)), directed=False)
    big = np.bincount(lab).argmax()
    P = P.submesh([np.flatnonzero(lab == big)], append=True, repair=False)
    # 泊松网格（surface nets）面片排成方格，打光能看到格子纹：内部 Taubin 3 次（边界不动）
    pvv = np.asarray(P.vertices, float).copy()
    pe = P.edges_unique
    pdeg = np.maximum(np.bincount(pe.ravel(), minlength=len(pvv)), 1).astype(float)[:, None]
    pb = np.zeros(len(pvv), bool)
    for L in _boundary_loops(P):
        pb[L] = True
    for _ in range(3):
        for s in (0.5, -0.53):
            d_ = _nbr_mean(pvv, pe, pdeg) - pvv
            pvv[~pb] += s * d_[~pb]
    P = trimesh.Trimesh(pvv, P.faces, process=False)
    # 方向和原网格一致（泊松网格的朝向不一定和牙冠网格一样）
    near_m = cKDTree(v).query(P.triangles_center)[1]
    if (P.face_normals * m.vertex_normals[near_m]).sum(1).mean() < 0:
        P.invert()
    lp = _boundary_loops(P)
    if len(lp) > 1:  # 泊松表面被裁掉的地方在中间留下洞（真实口扫上常见），缝完开口不止一圈、整个缝合被弃用：先补上
        P = _fill_holes(P, lp[1:], m)
    lb, lp = _boundary_loops(B), _boundary_loops(P)
    if len(lb) < 2 or not lp:
        return None
    bv, ppv = np.asarray(B.vertices), np.asarray(P.vertices)
    rim_b = min(lb[:2], key=lambda L: cKDTree(v[rim]).query(bv[L])[0].mean())
    inner = max([L for L in lb if L is not rim_b], key=len)
    outer = lp[0]
    ta = np.roll(bv[inner], -1, 0) - bv[inner]
    near = cKDTree(ppv[outer]).query(bv[inner])[1]
    tb = (np.roll(ppv[outer], -1, 0) - ppv[outer])[near]
    if (ta * tb).sum() < 0:
        outer = outer[::-1]
    nb = len(bv)
    V = np.vstack([bv, ppv])
    Z = _zipper(inner, outer + nb, V)
    zn = np.cross(V[Z[:, 1]] - V[Z[:, 0]], V[Z[:, 2]] - V[Z[:, 0]])
    if (zn * m.vertex_normals[cKDTree(v).query(V[Z].mean(1))[1]]).sum() < 0:  # 缝合带的朝向跟着原网格
        Z = Z[:, [0, 2, 1]]
    F = np.vstack([np.asarray(B.faces), np.asarray(P.faces) + nb, Z])
    out = trimesh.Trimesh(V, F, process=False)
    out.remove_unreferenced_vertices()
    extra = _boundary_loops(out)[1:]  # 缝合处偶尔漏一两个三角形：底边以外的小开口补上
    if extra and max(len(L) for L in extra) <= 30:
        vv, ff = [np.asarray(out.vertices, float)], [np.asarray(out.faces)]
        nxt = len(vv[0])
        for L in extra:
            if len(L) == 3:
                ff.append(np.array([[L[2], L[1], L[0]]]))
            else:
                vv.append(vv[0][L].mean(0)[None])
                ff.append(np.array([[L[(i + 1) % len(L)], L[i], nxt] for i in range(len(L))]))
                nxt += 1
        out = trimesh.Trimesh(np.vstack(vv), np.vstack(ff), process=False)
    # 缝合处摊平：底边不动，离底边 0.3 mm 起逐渐放开，只动离底边 band + 0.6 mm 以内
    v = np.asarray(out.vertices, float).copy()
    f = np.asarray(out.faces)
    r2 = _boundary_loops(out)[0]
    d = cKDTree(v[r2]).query(v)[0]
    W = (np.clip((d - 0.3) / 0.7, 0, 1) * (d < band + 0.6))[:, None]
    e = out.edges_unique
    deg = np.maximum(np.bincount(e.ravel(), minlength=len(v)), 1).astype(float)[:, None]
    pn = np.asarray(pm.vertex_normals)
    tree = cKDTree(pv)
    on = (tree.query(v)[0] < 0.3)[:, None]
    act = np.flatnonzero(W[:, 0] > 0)
    _, j = tree.query(v[act])
    for it in range(iters):
        lap = _nbr_mean(v, e, deg) - v
        if it % 10 == 0:  # 网格法向（泊松裁掉、贴不回的地方用）隔几轮更新一次
            n = trimesh.Trimesh(v, f, process=False).vertex_normals
        va = v[act]
        la = lap[act]
        na = np.where(on[act], pn[j], n[act])  # 贴得上泊松的用泊松法向，其余用网格法向
        v2 = va + 0.6 * (la - (la * na).sum(1, keepdims=True) * na) * W[act]
        _, j = tree.query(v2)
        q, nq = pv[j], pn[j]
        v[act] = v2 + (W[act] * on[act]) * (-((v2 - q) * nq).sum(1, keepdims=True) * nq)
    return trimesh.Trimesh(v, f, process=False)


def collapse_short(v, f, rel: float = 0.5, rounds: int = 6):
    """短于 rel × 中位边长的边合并成中点（底边一圈不动；只合并两端共有两个邻点的边，不产生非流形）。返回 (v, f, 合并数)。"""
    import trimesh
    from trimesh.grouping import group_rows

    v = np.asarray(v, float).copy()
    f = np.asarray(f).copy()
    total = 0
    for _ in range(rounds):
        m = trimesh.Trimesh(v, f, process=False)
        e = m.edges_unique
        L = m.edges_unique_length
        es = m.edges_sorted
        rim = np.zeros(len(v), bool)
        rim[np.unique(es[group_rows(es, require_count=1)])] = True
        cand = np.flatnonzero((L < rel * np.median(L)) & ~rim[e[:, 0]] & ~rim[e[:, 1]])
        if not len(cand):
            break
        cand = cand[np.argsort(L[cand])]
        nbr = [set() for _ in range(len(v))]
        for a, b in e:
            nbr[a].add(b)
            nbr[b].add(a)
        remap = np.arange(len(v))
        locked = np.zeros(len(v), bool)
        n = 0
        for k in cand:
            a, b = e[k]
            if locked[a] or locked[b] or len(nbr[a] & nbr[b]) != 2:
                continue
            v[a] = 0.5 * (v[a] + v[b])
            remap[b] = a
            locked[list(nbr[a] | nbr[b])] = True
            locked[a] = locked[b] = True
            n += 1
        if n == 0:
            break
        total += n
        f = remap[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        used = np.unique(f)
        new = -np.ones(len(v), int)
        new[used] = np.arange(len(used))
        v, f = v[used], new[f]
    return v, f, total


def untangle(v, faces, pm, w, iters: int = 30, step: float = 0.5):
    """切向松弛 + 贴回泊松表面：顶点沿表面摊开、不改形状，把投影产生的翻折三角形摊平（6 例上翻折 ~6600 → ~2300、
    粗糙度 7.8° → 4.7°，窝沟位置和 CD-L2 不变）。w：每个顶点能动的权重（底边一圈为 0）。
    贴回用泊松表面顶点的最近点 + 切平面投影（比精确最近点快得多）。"""
    import trimesh
    from scipy.spatial import cKDTree

    v = np.asarray(v, float).copy()
    e = trimesh.Trimesh(v, faces, process=False).edges_unique
    deg = np.maximum(np.bincount(e.ravel(), minlength=len(v)), 1).astype(float)[:, None]
    pv, pn = np.asarray(pm.vertices, float), np.asarray(pm.vertex_normals, float)
    tree = cKDTree(pv)
    w = np.asarray(w, float)[:, None]
    for _ in range(iters):
        lap = _nbr_mean(v, e, deg) - v
        _, j = tree.query(v)
        n = pn[j]
        v2 = v + step * (lap - (lap * n).sum(1, keepdims=True) * n) * w
        dist, j = tree.query(v2)
        q, n = pv[j], pn[j]
        proj = v2 - ((v2 - q) * n).sum(1, keepdims=True) * n
        v = v2 + (w * (dist < 1.5)[:, None]) * (proj - v2)
    return v


def evaluate_mesh(data: Path, split: str, model_path: Path, shape_path: Path, out: Path, limit: int | None,
                  iters: int, lap: float, trunc: float, free_rim: bool = False) -> None:
    """真实预备体测试集，网格上的指标：形状模型出网格（底边贴颈缘）→ 贴到体素模型的点上 → 和 eval_crownfusion 一样算指标。
    每例同时记形状模型本身的指标（配对比较）。"""
    import torch
    import trimesh
    from scipy.spatial import cKDTree

    from ..eval_crownfusion import load_case, margin_loop, occlusal_metrics, rim_points, run_case, surface_points
    from .learned import antagonist_points, load_model

    vox = load(model_path)
    shape, _ = load_model(shape_path, "cuda")
    ids = sorted(json.load(open(data / {"test": "testing.json", "val": "validation.json", "train": "training.json"}[split])), key=int)[:limit]
    out.mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    R = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])
    for k, cid in enumerate(ids):
        d = data / split / str(cid)
        r = run_case(shape, d, 1.0, True, True, "cuda")
        if r is None:
            continue
        base, gen = r
        pts, props, prep, crown = load_case(d)
        t0 = time.time()
        pp = surface_points(prep, N_PREP, int(cid) + 1)
        c = crop_center(pp)
        bt = {"prep": torch.tensor(pp - c, dtype=torch.float32)[None],
              "ctx": torch.tensor(np.concatenate([pts[:, :3] - c, (props[:, 1:2] + 1)], 1), dtype=torch.float32)[None]}
        p, _ = predict_points(vox, make_inputs(bt, "cuda"))[0]
        p = p.cpu().numpy() + c
        verts, faces = fit_mesh(np.asarray(gen.vertices), np.asarray(gen.faces), [] if free_rim else shape.boundary.cpu().numpy(),
                                p, iters, lap, trunc)
        torch.cuda.synchronize(); times.append(time.time() - t0)
        m = trimesh.Trimesh(verts, faces, process=False)
        a10, b10 = surface_points(m, 10000, 1), surface_points(crown, 10000, 1)
        da, db = cKDTree(b10).query(a10)[0], cKDTree(a10).query(b10)[0]
        a, b = surface_points(m, 20000), surface_points(crown, 20000)
        d_ab, d_ba = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]
        margin = margin_loop(prep)
        row = {"case": str(cid), "cd_l2_cf": float(np.sqrt((da ** 2).mean() + (db ** 2).mean())),
               "cd": float((d_ab.mean() + d_ba.mean()) / 2), "gen_to_gt": float(d_ab.mean()), "gt_to_gen": float(d_ba.mean()),
               "p95": float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))),
               "rim_to_margin": float(cKDTree(margin).query(rim_points(m))[0].mean()),
               "height_err": float(verts[:, 1].max() - np.asarray(crown.vertices)[:, 1].max()),
               "pts_height_err": float(p[:, 1].max() - np.asarray(crown.vertices)[:, 1].max()),
               "pts_far": float((cKDTree(b).query(p)[0] > 0.5).mean())}
        antm = props[:, 1] == 1
        if antm.sum() >= 64:
            xyz, nrm = pts[:, :3].astype(float) @ R.T, pts[:, 3:].astype(float) @ R.T
            row.update(occlusal_metrics(trimesh.Trimesh(verts @ R.T, faces, process=False), antagonist_points(xyz[antm], nrm[antm])))
        row.update({f"shape_{kk}": base[kk] for kk in ("cd_l2_cf", "cd", "height_err", "bite10", "inter_n") if kk in base})
        rows.append(row)
        if k < 12:
            m.export(out / f"{cid}_vox.ply")
            gen.export(out / f"{cid}_shape.ply")
            crown.export(out / f"{cid}_gt.ply")
        if k % 100 == 0:
            print(k, json.dumps({kk: round(v, 3) for kk, v in row.items() if isinstance(v, float)}), flush=True)
    json.dump(rows, open(out / "rows.json", "w"))
    keys = [kk for kk in rows[0] if kk != "case"]
    s = {"n": len(rows), **{kk: {"median": round(float(np.median([r[kk] for r in rows if kk in r])), 3),
                                 "mean": round(float(np.mean([r[kk] for r in rows if kk in r])), 3)} for kk in keys},
         "s_per_case_vox_fit": round(float(np.median(times)), 2)}
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(s, ensure_ascii=False))


R_DATA = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])  # 标准坐标 = 数据坐标 @ R_DATA.T（和 eval_crownfusion 的 s=+1 一样）


class VoxelRefinedGenerator:
    """预备体牙冠外表面：上颌第一磨牙（16 / 26，26 镜像成 16）用“形状模型网格 + 体素模型的点”——形状模型出网格，
    贴到体素模型的精修点上（底边也跟着走）。其他牙位、没有预备体、出错时交给 base（原来的生成器）。"""

    name = "learned+voxel"
    TAG = "voxel"
    accepts_margin = True
    accepts_prep = True
    TEETH = (16, 26)
    POSTERIOR_TEETH = (14, 15, 16, 17, 24, 25, 26, 27, 34, 35, 36, 37, 44, 45, 46, 47)
    ALL_TEETH = tuple(q * 10 + k for q in (1, 2, 3, 4) for k in range(1, 8))

    def __init__(self, base, shape, model_path, iters: int = 150, lap: float = 0.5, init: str = "shape"):
        self.base, self.shape, self.model_path = base, shape, Path(model_path)
        self.iters, self.lap, self.init = iters, lap, init
        self._model = None
        self._teeth = self.TEETH
        try:
            import os
            import torch
            ck = torch.load(self.model_path, map_location="cpu", weights_only=False)
            if ck.get("multi_tooth") or os.environ.get("VOXEL_MULTI_TOOTH", "0") == "1":
                self._teeth = self.POSTERIOR_TEETH
            if ck.get("teeth") == "all" and os.environ.get("VOXEL_ANTERIOR", "1") != "0":  # 训练里有前牙模拟数据
                self._teeth = self.ALL_TEETH
        except Exception:
            pass

    def __getattr__(self, k):  # style、library 等照 base 的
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
        if target.fdi not in self._teeth or prep is None or len(prep.faces) < 20:
            return self._gen_base(ctx, target, margin, prep)
        try:
            try:
                return self._generate(ctx, target, margin, prep)
            except RuntimeError as exc:  # 显存不够（和训练 / 别的任务共用一块卡）：清一下缓存再试一次，不行再退回
                if "out of memory" not in str(exc).lower():
                    raise
                import torch

                print(f"[voxel] {target.fdi} 显存不够，清缓存重试一次", flush=True)
                torch.cuda.empty_cache()
                return self._generate(ctx, target, margin, prep)
        except Exception as exc:  # noqa: BLE001
            import traceback

            print(f"[voxel] {target.fdi} 体素路出错，退回 base：{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}", flush=True)
            tooth = self._gen_base(ctx, target, margin, prep)
            tooth.info["voxel_skipped"] = f"{type(exc).__name__}: {exc}"
            return tooth

    def _predict(self, pp, c, nb, ant, target, tooth):
        """数据坐标的预备体 / 邻牙 / 对颌点 → 外表面点和外法向（数据坐标）。体素模型版；扩散路（flow_crown）换掉这一步。"""
        import torch

        if self._model is None:
            self._model = load(self.model_path)
        ctx4 = np.concatenate([np.c_[nb - c, np.ones(len(nb))], np.c_[ant - c, np.full(len(ant), 2.0)]])
        bt = {"prep": torch.tensor(pp - c, dtype=torch.float32)[None], "ctx": torch.tensor(ctx4, dtype=torch.float32)[None]}
        if hasattr(self._model, "set_fdi"):  # 加强版按牙位调制
            self._model.set_fdi(target.fdi)
        p, pn = predict_points(self._model, make_inputs(bt, "cuda"))[0]
        return p.float().cpu().numpy() + c, pn.float().cpu().numpy()

    def _surface(self, verts, faces, p, pn, target):
        """贴好的网格 → 最终外表面（数据坐标），返回 (verts, faces, info)。"""
        return occlusal_surface(verts, faces, p, pn, self.model_path.parent / "occl_library", anterior=target.fdi % 10 <= 3)

    def _generate(self, ctx, target, margin, prep):
        import torch  # noqa: F401
        import trimesh

        from ..geometry import estimate_arch_frame
        from .learned import canonical_rotation

        import os

        init = os.environ.get("VOXEL_INIT", self.init)
        if init == "base":  # 贴合起点用 base 的结果（形状模型 + 扩散补的牙尖窝沟），细节更多
            tooth = self._gen_base(ctx, target, margin, prep)
            if "learned_fallback" in tooth.info or "mirror" in str(tooth.info.get("source", "")):
                raise ValueError("base 没用形状模型")
        else:
            tooth = self.shape.generate(ctx, target, margin=margin, prep=prep)
            if not str(tooth.info.get("source", "")).startswith("learned"):
                raise ValueError("形状模型没出结果（" + str(tooth.info.get("learned_fallback")) + "）")
        lap = float(os.environ.get("VOXEL_LAP", self.lap))
        rot = canonical_rotation(estimate_arch_frame(ctx.mesh, ctx.labels, ctx.jaw, antagonist=ctx.antagonist, target=target.fdi), ctx.jaw)
        sign = np.array([-1.0, 1, 1]) if (target.fdi // 10) in (2, 3) else np.ones(3)
        A = rot.T @ np.diag(sign) @ R_DATA  # 世界坐标 @ A = 数据坐标
        to_data = lambda x: np.asarray(x, float) @ A  # noqa: E731
        rng = np.random.default_rng(0)
        pp, _ = trimesh.sample.sample_surface(prep, N_PREP, seed=1)
        pp = to_data(pp)
        c = crop_center(pp)
        from .learned import local_context_enabled, local_neighbors, opposing_teeth

        labels = np.asarray(ctx.labels)
        nb_fdi = [target.fdi - 1, target.fdi + 1]
        if local_context_enabled():  # 两侧各最近的现存牙（紧挨着的缺了往外找）
            ex = np.array(sorted({int(f) for f in np.unique(labels) if f > 0 and f != target.fdi
                                  and (f // 10 in (1, 2)) == (target.fdi // 10 in (1, 2)) and (labels == f).sum() >= 200}))
            if len(ex):
                nb_fdi = [int(ex[i]) for i in local_neighbors(ex, target.fdi)]
        nb = to_data(np.asarray(ctx.mesh.vertices)[np.isin(labels, nb_fdi)])
        ant = np.zeros((0, 3))
        if ctx.antagonist is not None:  # 和训练数据一样只要对颌的牙（不要牙龈），范围也照训练数据（缺隙上方一段）
            av = np.asarray(ctx.antagonist.vertices)
            if ctx.antagonist_labels is not None and len(ctx.antagonist_labels) == len(av):
                al = np.asarray(ctx.antagonist_labels)
                opp = np.isin(al, opposing_teeth(target.fdi))
                # 只要咬合的 3 颗（CONTEXT_LOCAL）；标签里没有这几颗就退回所有牙
                av = av[opp] if (local_context_enabled() and opp.sum() >= 64) else av[al > 0]
            ant = to_data(av)
            r = ant - c
            ant = ant[(np.abs(r[:, 0]) < 16) & (r[:, 1] > -1) & (r[:, 1] < 13) & (np.abs(r[:, 2]) < 9)]
        if len(nb) < 200:
            raise ValueError("邻牙点太少")
        nb = nb[rng.choice(len(nb), min(len(nb), 15000), replace=False)]
        if len(ant):
            ant = ant[rng.choice(len(ant), min(len(ant), 15000), replace=False)]
        p, pn = self._predict(pp, c, nb, ant, target, tooth)
        if os.environ.get("VOXEL_DUMP"):  # 调试：存下输入、输出（数据坐标）
            Path(os.environ["VOXEL_DUMP"]).mkdir(parents=True, exist_ok=True)
            np.savez(Path(os.environ["VOXEL_DUMP"]) / f"{target.fdi}_{len(pp)}_{int(c[0] * 1000)}.npz", prep=pp, nb=nb, ant=ant, pts=p, c=c,
                     shape=to_data(tooth.crown.vertices))
        surface = os.environ.get("VOXEL_SURFACE", "poisson")
        direct_ok = False
        if os.environ.get("VOXEL_DIRECT", "0") == "1" and surface == "poisson":
            from .poisson import poisson_mesh
            pm = poisson_mesh(p, pn, 192, 1.0, 0.3)
            comps = pm.split(only_watertight=False)
            if comps:
                pm = max(comps, key=lambda c: len(c.faces))
            loops = _boundary_loops(pm)
            if len(loops) > 1:
                loops_sorted = sorted(loops, key=len, reverse=True)
                small_holes = [lp for lp in loops_sorted[1:] if len(lp) <= 80]
                if len(small_holes) == len(loops_sorted) - 1:
                    pm = _fill_holes(pm, small_holes, pm)
                    loops = _boundary_loops(pm)
            if len(loops) == 1 and len(pm.faces) > 500:
                verts, faces = np.asarray(pm.vertices, float), np.asarray(pm.faces)
                lib_dir = self.model_path.parent / "occl_library"
                if os.environ.get("OCCL_LIBRARY", "1") == "1" and (lib_dir / "keys.npz").exists() and target.fdi % 10 > 3:
                    try:
                        from .occl_library import borrow
                        v1, extra = borrow(verts, faces, lib_dir)
                        if isinstance(extra.get("occl_library"), int):
                            verts = v1
                        tooth.info.update(extra)
                    except Exception as exc:  # noqa: BLE001
                        tooth.info["occl_library_skipped"] = f"{type(exc).__name__}: {exc}"
                tooth.info["voxel_direct"] = True
                direct_ok = True
        if not direct_ok:
            verts, faces = fit_mesh(to_data(tooth.crown.vertices), np.asarray(tooth.crown.faces), [], p, self.iters, lap,
                                    subdivide=len(tooth.crown.vertices) < 5000)
            fit_v, fit_f = verts.copy(), np.asarray(faces).copy()
            if surface == "poisson":  # 逐顶点贴点会带体素点的噪声（表面密密麻麻的小凹凸），投到泊松重建的光滑表面上
                verts, faces, extra = self._surface(verts, faces, p, pn, target)
                tooth.info.update(extra)
            if os.environ.get("STAGE_DUMP"):  # 调试：各步（点 / 贴合网格 / 泊松投影后）存下来，数据坐标
                Path(os.environ["STAGE_DUMP"]).mkdir(parents=True, exist_ok=True)
                raw = getattr(self, "_raw_pts", None)
                np.savez(Path(os.environ["STAGE_DUMP"]) / f"{self.TAG}_{target.fdi}_{int(abs(c[0]) * 1000)}_{int(abs(c[2]) * 1000)}.npz",
                         A=A, c=c, pts=p, nrm=pn, raw=raw if raw is not None else p, fit_v=fit_v, fit_f=fit_f,
                         fin_v=np.asarray(verts), fin_f=np.asarray(faces), shape_v=to_data(tooth.crown.vertices),
                         shape_f=np.asarray(tooth.crown.faces), prep=pp)
        crown = trimesh.Trimesh(verts @ np.linalg.inv(A), faces, process=False)
        if ((crown.triangles_center - crown.vertices.mean(axis=0)) * crown.face_normals).sum() < 0:
            crown.invert()
        tooth.crown = crown
        tooth.method = self.name
        tooth.info["source"] = f"{tooth.info.get('source')}+{self.TAG}:{self.model_path.name}"
        tooth.info["voxel_points"] = int(len(p))
        tooth.info["voxel_surface"] = surface
        return tooth


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--data", type=Path, required=True); c.add_argument("--split", default="train")
    c.add_argument("--out", type=Path, required=True); c.add_argument("--workers", type=int, default=16)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, nargs="+", required=True); t.add_argument("--val", type=Path)
    t.add_argument("--out", type=Path, required=True); t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=4); t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--f0", type=int, default=32); t.add_argument("--refine-from", type=int, default=2)
    t.add_argument("--workers", type=int, default=8); t.add_argument("--init", type=Path)
    t.add_argument("--max-val", type=int, default=200)
    t.add_argument("--occl-w", type=float, default=0.0, help="CMPL 里咬合面（牙冠上部）点的额外权重")
    t.add_argument("--deep-sup", type=float, default=0.0, help="多尺度监督的权重（0 = 不用）")
    t.add_argument("--exclude", type=Path, default=None, help="不参与训练的样本/病人清单")
    t.add_argument("--teeth", default="posterior", choices=["posterior", "all"], help="all = 训练数据含前牙，推理时前牙也走体素模型")
    e = sub.add_parser("eval")
    e.add_argument("--data", type=Path, required=True); e.add_argument("--split", default="test")
    e.add_argument("--model", type=Path, required=True); e.add_argument("--out", type=Path, required=True)
    e.add_argument("--limit", type=int)
    e.add_argument("--shape-model", type=Path, help="给了就在网格上评测：形状模型的网格贴到体素点上")
    e.add_argument("--iters", type=int, default=150); e.add_argument("--lap", type=float, default=0.5)
    e.add_argument("--trunc", type=float, default=1.0)
    e.add_argument("--free-rim", action="store_true", help="底边也跟着点走（不固定在颈缘线上）")
    a = ap.parse_args()
    if a.cmd == "cache":
        print("cached", build_cache(a.data, a.split, a.out, a.workers))
    elif a.cmd == "train":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        train(a.cache, a.val, a.out, a.epochs, a.batch_size, a.lr, a.f0, a.refine_from, a.workers, a.init, a.max_val, a.occl_w, a.deep_sup, a.exclude, a.teeth)
    elif a.shape_model:
        evaluate_mesh(a.data, a.split, a.model, a.shape_model, a.out, a.limit, a.iters, a.lap, a.trunc, a.free_rim)
    else:
        evaluate(a.data, a.split, a.model, a.out, a.limit)


if __name__ == "__main__":
    main()
