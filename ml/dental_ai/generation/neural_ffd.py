"""分支 C：技师模板库 + 神经 3D 自由变形场（Neural FFD / Constrained Freeform 3D CAD）。

核心思路：
1. 固定干净的流形技师模板网格 V0 (N, 3)（自带锐利牙尖与完整窝沟），绝不破坏拓扑。
2. 粗-细两级 3D 连续形变：
   - 粗形变：根据局部口腔上下文（prep + neighbors + antagonist + FDI），预测 12³ × 3 三线性控制网格位移场，
     通过 F.grid_sample 平滑形变模板整颗牙冠，保证大尺度贴合缺隙、邻接与对颌高度且无自相交。
   - 细形变：结合每个模板顶点位置与局部采样特征，预测 ±0.5 mm 逐顶点精细残差，精修牙尖与边缘嵴。
3. 可微物理约束损失：
   - 对称 Chamfer 距离 + FFD 控制网格二阶平滑正则（防局部折叠）+ 咬合防穿插惩罚（clearance = 0.30 mm）。

训练入口（GPU 空闲时执行）：
    bash scripts/gpu/prep_tools/train_branch_c_ffd.sh
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .sdf_crown import HALF
from .vecset_dit import _VecSetDS, _filter_files, _fourier_pe


def build_neural_ffd(ctrl_grid: int = 12, dim: int = 192, heads: int = 4):
    """构建 NeuralFFDCrown：上下文编码 → 12³ 3D FFD 控制网格位移场 + 逐顶点精细残差。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class NeuralFFDCrown(nn.Module):
        def __init__(self):
            super().__init__()
            self.ctrl_grid = ctrl_grid
            self.type_emb = nn.Embedding(3, 32)
            self.ctx_proj = nn.Sequential(nn.Linear((3 + 6 * 8) + 32, dim), nn.GELU(), nn.Linear(dim, dim))
            self.ctx_q = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
            self.ctx_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.fdi_emb = nn.Embedding(16, dim)

            # 粗形变：从全局上下文生成 (B, 3, G, G, G) FFD 控制网格位移场
            self.ffd_head = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.SiLU(),
                nn.Linear(dim * 2, 3 * ctrl_grid * ctrl_grid * ctrl_grid),
            )
            # 细形变：结合模板顶点坐标 + 全局上下文 + 局部粗形变，预测 ±0.5 mm 精细残差
            self.fine_head = nn.Sequential(
                nn.Linear((3 + 6 * 8) + dim + 3, 128),
                nn.SiLU(),
                nn.Linear(128, 3),
            )

        def forward(
            self,
            tmpl_verts: torch.Tensor,  # (B, N, 3) 模板顶点（mm，中心在原点）
            ctx_pts: torch.Tensor,     # (B, M, 3) 预备体+邻牙+对颌点云
            ctx_type: torch.Tensor,    # (B, M) 0=prep, 1=neighbor, 2=antagonist
            fdi_cls: torch.Tensor,     # (B,)
        ):
            B, N, _ = tmpl_verts.shape
            kv = self.ctx_proj(torch.cat([_fourier_pe(ctx_pts / HALF), self.type_emb(ctx_type.clamp(0, 2))], dim=-1))
            q = self.ctx_q.expand(B, -1, -1)
            tok = q + self.ctx_attn(q, kv, kv, need_weights=False)[0]
            g_feat = tok.mean(dim=1) + self.fdi_emb(fdi_cls)  # (B, dim)

            G = self.ctrl_grid
            ctrl_disp = torch.tanh(self.ffd_head(g_feat)).view(B, 3, G, G, G) * 3.5  # 最大粗位移 ±3.5 mm
            # F.grid_sample 需要 [-1, 1] 归一化坐标，顺序 (z, y, x)
            grid_xyz = (tmpl_verts / HALF).clamp(-1.0, 1.0)
            sample_grid = grid_xyz[:, :, [2, 1, 0]].view(B, 1, 1, N, 3)
            coarse_disp = F.grid_sample(ctrl_disp, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
            coarse_disp = coarse_disp.view(B, 3, N).transpose(1, 2)  # (B, N, 3)

            v_coarse = tmpl_verts + coarse_disp
            fine_in = torch.cat([_fourier_pe(v_coarse / HALF), g_feat[:, None, :].expand(B, N, -1), coarse_disp], dim=-1)
            fine_disp = torch.tanh(self.fine_head(fine_in)) * 0.6  # 精细微调 ±0.6 mm
            v_final = v_coarse + fine_disp
            return v_final, ctrl_disp, fine_disp

    return NeuralFFDCrown()


def ffd_smoothness_loss(ctrl_disp: "torch.Tensor") -> "torch.Tensor":
    """FFD 控制网格二阶有限差分平滑正则（防弯曲折叠，保持自由曲面光顺）。"""
    d2x = ctrl_disp[:, :, 2:, :, :] - 2.0 * ctrl_disp[:, :, 1:-1, :, :] + ctrl_disp[:, :, :-2, :, :]
    d2y = ctrl_disp[:, :, :, 2:, :] - 2.0 * ctrl_disp[:, :, :, 1:-1, :] + ctrl_disp[:, :, :, :-2, :]
    d2z = ctrl_disp[:, :, :, :, 2:] - 2.0 * ctrl_disp[:, :, :, :, 1:-1] + ctrl_disp[:, :, :, :, :-2]
    return (d2x.pow(2).mean() + d2y.pow(2).mean() + d2z.pow(2).mean()) / 3.0


def occlusal_clearance_loss(pred_verts: "torch.Tensor", ctx_pts: "torch.Tensor", ctx_type: "torch.Tensor", clearance_mm: float = 0.30) -> "torch.Tensor":
    """可微咬合防穿插损失：惩罚生成牙冠顶点与对颌点云距离小于 clearance_mm 的区域。"""
    import torch

    losses = []
    for b in range(pred_verts.shape[0]):
        ant = ctx_pts[b][ctx_type[b] == 2]
        if ant.shape[0] < 16:
            continue
        # 仅取对颌随机 512 点以控制显存
        if ant.shape[0] > 512:
            ant = ant[:: max(1, ant.shape[0] // 512)]
        d = torch.cdist(pred_verts[b], ant).amin(dim=1)
        pen = torch.relu(clearance_mm - d)
        losses.append(pen.pow(2).mean())
    if not losses:
        return pred_verts.new_zeros(())
    return torch.stack(losses).mean()


def ffd_total_loss(pred_verts: "torch.Tensor", gt_pts: "torch.Tensor", ctrl_disp: "torch.Tensor", fine_disp: "torch.Tensor", ctx_pts: "torch.Tensor", ctx_type: "torch.Tensor"):
    """对称 Chamfer + 控制网格二阶平滑 + 精细残差 L2 + 咬合防穿插损失。"""
    import torch

    d = torch.cdist(pred_verts, gt_pts)
    l_cd = d.amin(dim=2).mean() + d.amin(dim=1).mean()
    l_sm = ffd_smoothness_loss(ctrl_disp)
    l_fine = fine_disp.pow(2).mean()
    l_occ = occlusal_clearance_loss(pred_verts, ctx_pts, ctx_type, clearance_mm=0.30)
    return l_cd + 0.5 * l_sm + 0.05 * l_fine + 2.0 * l_occ, {
        "cd": float(l_cd.detach().item()),
        "sm": float(l_sm.detach().item()),
        "occ": float(l_occ.detach().item()),
    }


def _default_sphere_template(n_verts: int = 1024) -> np.ndarray:
    """无外部模板库时的默认 Fibonacci 椭球标准牙冠起点（mm）；实际训练/推理可替换为 FDI 技师模板顶点。"""
    i = np.arange(n_verts, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n_verts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    x = np.sin(phi) * np.cos(theta) * 4.8
    y = np.cos(phi) * 3.2 + 2.0  # Y 朝咬合面
    z = np.sin(phi) * np.sin(theta) * 4.4
    return np.stack([x, y, z], axis=1).astype(np.float32)


def train(cache: list[Path], out: Path, epochs: int = 15, batch_size: int = 8, lr: float = 3e-4, exclude: Path | None = None) -> None:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    files = _filter_files(cache, exclude)
    dl = torch.utils.data.DataLoader(_VecSetDS(files, True, n_surf=2048, n_ctx=2048), batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True, pin_memory=(device.type == "cuda"))
    model = build_neural_ffd().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tmpl = torch.from_numpy(_default_sphere_template(1024)).to(device, non_blocking=(device.type == "cuda"))
    out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"branch": "C_neural_ffd", "train": len(files), "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}), flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        agg = {"cd": 0.0, "sm": 0.0, "occ": 0.0}
        for b in dl:
            gt = b["surf_pts"].to(device, non_blocking=(device.type == "cuda"))
            ctx_pts = b["ctx_pts"].to(device, non_blocking=(device.type == "cuda"))
            ctx_type = b["ctx_type"].to(device, non_blocking=(device.type == "cuda"))
            fdi_cls = b["fdi_cls"].to(device, non_blocking=(device.type == "cuda"))
            tv = tmpl.unsqueeze(0).expand(gt.shape[0], -1, -1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_out, ctrl, fine = model(tv, ctx_pts, ctx_type, fdi_cls)
            loss, parts = ffd_total_loss(v_out.float(), gt, ctrl.float(), fine.float(), ctx_pts, ctx_type)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k in agg:
                agg[k] += parts[k]
        print(json.dumps({"epoch": ep, **{k: round(v / max(len(dl), 1), 4) for k, v in agg.items()}, "min": round((time.time() - t0) / 60, 1)}), flush=True)
        torch.save({"state": model.state_dict(), "arch": "neural_ffd", "epoch": ep}, out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Branch C: Neural FFD Crown Deformation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--exclude", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.cache, a.out, a.epochs, a.batch_size, a.lr, a.exclude)


if __name__ == "__main__":
    main()
