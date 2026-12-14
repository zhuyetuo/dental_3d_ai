"""牙冠潜空间流匹配生成（分支 B 的长训版，12-06）：点集 VAE（牙冠表面 → 256×32 潜变量 → 无符号距离 + 法向）+ 条件流匹配 DiT
（预备体 / 邻牙 / 对颌点 + 牙位 → 潜变量）。为长训设计：

- 可续训：每轮写 <out>.last.pt（含优化器 / 步数 / EMA），每 --snap-hours 小时另存一份快照；--resume 接着练。
- 距离场监督：查询点 = 表面附近（多尺度高斯扰动）+ 立方体内均匀；真值 = 到最近表面点的距离（截断 TR）+ 那个点的外法向。
  不用有符号距离：缓存里的牙冠表面底部是开口的，颈缘下方“里 / 外”没定义，有符号距离在那里乱翻号、提面时冒出大片假面
  （12-06 冒烟：30% 的点离牙冠 > 1 mm）。无符号距离远处一定大，不会有假面；法向单独一个头预测，方向一致。
- 验证（写进日志，训练监控页直接画）：VAE 重建 / DiT 采样 → 移动立方体网格 → 和真值点的倒角距离（mm）；
  DiT 验证同时给出线上体素模型在同一批验证样本上的距离（baseline），一眼看出差多少。
- DiT：每层全量交叉注意力看条件点（不先压成少数 token，预备体颈缘细节要留住），adaLN 时间 / 牙位调制，EMA 0.999。
- 接进出冠流程：存档 arch = "crown_flow"，voxel_crown.load 认它，返回一个和体素模型接口一样的包装（forward(x) / refine_points），
  所以 eval_real_crown 和训练监控的真实病例评测不用改。输入体素 → 体素中心当条件点（训练时条件点也量化到体素中心，分布一致）。

    PYTHONPATH=ml python -m dental_ai.generation.crown_flow vae --out models/generation/crown_flow_vae.pt ...
    PYTHONPATH=ml python -m dental_ai.generation.crown_flow dit --vae models/generation/crown_flow_vae.pt --out models/generation/crown_flow.pt ...
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

from .voxel_crown import GRID, HALF, VOX, crop_center, nn_dist

TR = 2.0  # 距离截断 mm
# 表示方式。sdf：有符号距离（牙冠下方开口，里外靠泊松封口，开口处会长假面，12-06 门槛没过）；
# band：不分里外，只学“离表面 < BAND 吗”+ 位移到最近表面点（门槛上表面带误报 25%，不用）；
# shell：外表面 + 被牙冠罩住的预备体面（组织面）拼成闭合薄壳，里外由最近点法向定、深处都在外；提面后去掉贴预备体的点。
import os as _os
REP = _os.environ.get("CROWN_FLOW_REP", "shell")
BAND = 0.2
INTAGLIO_DROP = 0.25  # 旧规则：提面后离预备体这么近的点算组织面（只留作对比）
INTAGLIO_NEAR = 0.35  # 新规则：这么近 且 法向和预备体外法向点积 < INTAGLIO_DOT（朝里）才算组织面
INTAGLIO_FAR = float(_os.environ.get("CROWN_FLOW_IFAR", "0"))  # 第二档默认关：12-06 试过 1.0，咬合数据残留不降、颈缘反被多删
# 提面投影用牛顿步（步长 = 距离 / |梯度|²）：12-07 量到场在表面附近梯度长度 ≈1.4–1.5，按单位梯度走一步会过冲 40–50%，
# 点在零面两侧来回跳 → 侧面一圈圈细纹（粗糙度 14 µm，真牙冠 1.3 µm）。
NEWTON = _os.environ.get("CROWN_FLOW_NEWTON", "1") == "1"
JITTER = _os.environ.get("CROWN_FLOW_JITTER", "1") == "1"
PROJ_ITERS = int(_os.environ.get("CROWN_FLOW_PROJ_ITERS", "3"))
FRAG_FILTER =_os.environ.get("CROWN_FLOW_FRAG", "1") == "1"  # 去组织面后只留主体连通块
INTAGLIO_DOT = float(_os.environ.get("CROWN_FLOW_IDOT", "-0.2"))
N_ENC, N_SDF = 4096, 16384
N_ENC_I, N_SDF_I = 1500, 6000  # shell：组织面点数
N_PREP_S = 8192  # 去组织面用的预备体点


def shell_dir(f) -> Path:
    """缓存 npz 对应的组织面边车文件（data/vox_cache* → data/vox_shell*）。"""
    f = Path(f)
    return f.parent.parent.parent / f.parent.parent.name.replace("vox_cache", "vox_shell") / f.parent.name / f.name


def intaglio(cp, cn, prep, k=12):
    """预备体上被牙冠罩住的部分 + 法向（指向预备体里面 = 壳体外法向）。都是同一坐标系 torch 张量。"""
    import torch

    # 预备体法向（PCA），朝向最近牙冠点那边；沿法向射线 3 mm 内碰到牙冠外表面、且牙冠那里法向也朝外（同向）才算被罩住。
    # 只看“最近牙冠点”会把冠缘外面伸出去的预备体也算进来，冠缘处里外号成扇形漏出去（12-06 切片图）。
    _, j = nn_dist(prep, cp)
    v = cp[j] - prep
    nb = torch.cat([torch.cdist(prep[i:i + 4096], prep).topk(k, largest=False).indices for i in range(0, len(prep), 4096)])
    x = prep[nb] - prep[nb].mean(1, keepdim=True)
    n = torch.linalg.eigh(x.transpose(1, 2) @ x).eigenvectors[:, :, 0]
    n = torch.where(((n * v).sum(1) < 0)[:, None], -n, n)  # 朝牙冠
    hit = torch.zeros(len(prep), dtype=torch.bool, device=prep.device)
    for t in torch.arange(0.1, 3.01, 0.1, device=prep.device):
        r = prep + t * n
        d2, jj = nn_dist(r, cp)
        hit |= (d2.sqrt() < 0.15) &((cn[jj] * n).sum(1) > 0.3)
    return prep[hit], -n[hit]


def build_shell(caches, dev="cuda", n_keep=16000, shard=(0, 1)):
    """给每个缓存算组织面边车（GPU），已有的跳过；shard=(k,n) 只做第 k 份，可多进程并行。"""
    import torch

    done = 0
    for c in caches:
        for f in sorted(Path(c).glob("*.npz"))[shard[0]::shard[1]]:
            o = shell_dir(f)
            if o.exists():
                continue
            z = np.load(f)
            rng = np.random.default_rng(0)
            crn, prp = z["crown"][:, :6], z["prep"]
            crn = crn[rng.choice(len(crn), min(len(crn), 40000), replace=False)]  # 降采样提速（边车只留 1.6 万点）
            prp = prp[rng.choice(len(prp), min(len(prp), 24000), replace=False)]
            cr = torch.tensor(crn, dtype=torch.float32, device=dev)
            prep = torch.tensor(prp, dtype=torch.float32, device=dev)
            p, n = intaglio(cr[:, :3], cr[:, 3:6], prep)
            a = np.c_[p.cpu().numpy(), n.cpu().numpy()].astype(np.float32)
            if len(a) > n_keep:
                a = a[np.random.default_rng(0).choice(len(a), n_keep, replace=False)]
            o.parent.mkdir(parents=True, exist_ok=True)
            np.savez(o, ip=a)
            done += 1
            if done % 500 == 0:
                print(json.dumps({"shell_built": done}), flush=True)
    print(json.dumps({"shell_built": done, "done": True}), flush=True)


def prep_normals(prep, shell=None, k=16):
    """预备体点的外法向（PCA）。定向：给了 shell（提出来的壳体点）就沿 ±法向打射线，先碰到壳外表面的那边是外
    （牙冠壁 1~2 mm，预备体粗得多，往里要很远才碰到对面）；两边都碰不到的用离质心方向；最后 16 近邻多数票统一方向。
    只按质心定向在咬合数据这种不规则预备体上会翻（12-06 去组织面对比，F 例残留一大片）。"""
    import torch

    nb = torch.cat([torch.cdist(prep[i:i + 4096], prep).topk(k, largest=False).indices for i in range(0, len(prep), 4096)])
    x = prep[nb] - prep[nb].mean(1, keepdim=True)
    n = torch.linalg.eigh(x.transpose(1, 2) @ x).eigenvectors[:, :, 0]
    n = torch.where(((n * (prep - prep.mean(0))).sum(1) < 0)[:, None], -n, n)
    if shell is not None and len(shell):
        ts = torch.arange(0.3, 3.01, 0.15, device=prep.device)
        first = []
        for sgn in (1.0, -1.0):
            hit = torch.full((len(prep),), float("inf"), device=prep.device)
            for t in ts.flip(0):  # 从远到近，最后留下最近的命中
                d2, _ = nn_dist(prep + sgn * t * n, shell)
                hit = torch.where(d2.sqrt() < 0.2, t.expand_as(hit), hit)
            first.append(hit)
        flip = first[1] < first[0]
        n = torch.where(flip[:, None], -n, n)
        n = torch.where(((n[nb] * n[:, None]).sum(-1) > 0).float().mean(1, keepdim=True) < 0.5, -n, n)
    return n


def drop_intaglio(pos, nrm, ijk, prep):
    """去掉组织面（贴着预备体、外法向朝预备体里面的点）；prep (M,3) 同坐标系。
    12-06 之前只按距离（离预备体 0.25 mm 内全删）：冠缘处牙冠收成刀刃，外表面也贴着预备体，被一起删掉 → 颈缘参差、缺一圈。
    现在：离预备体 < INTAGLIO_NEAR 且 法向和预备体外法向反向（点积 < -0.2）才算组织面；再用 16 近邻投票去掉零星误判，边界齐。"""
    import torch

    if prep is None or len(pos) == 0 or len(prep) == 0:
        return pos, nrm, ijk
    p, n = pos.float(), torch.nn.functional.normalize(nrm.float(), dim=1)
    pr = prep.float()
    d2, j = nn_dist(p, pr)
    pn = prep_normals(pr, p)
    dot = (n * pn[j]).sum(1)
    dd = d2.sqrt()
    # 第二档：咬合数据内层双壳离预备体稍远（0.35~1 mm），法向明显朝里才删（外表面法向朝外，不会误删）
    intag = (((dd < INTAGLIO_NEAR) & (dot < INTAGLIO_DOT)) | ((dd < INTAGLIO_FAR) & (dot < -0.6))).float()
    k = min(16, len(p))
    nb = torch.cat([torch.cdist(p[i:i + 4096], p).topk(k, largest=False).indices for i in range(0, len(p), 4096)])
    keep = intag[nb].mean(1) < 0.5
    pos, nrm, ijk = pos[keep], nrm[keep], ijk[keep]
    if FRAG_FILTER and len(pos) > 100:
        keep = main_pieces(pos.float())
        pos, nrm, ijk = pos[keep], nrm[keep], ijk[keep]
    return pos, nrm, ijk


def main_pieces(p, link=0.3, k=12, min_frac=0.2):
    """按 link mm 连通把点分块，只留最大块和不小于它 min_frac 的块（咬合数据壳体双层，去完组织面还剩零星内层碎片，12-06）。
    GPU 上近邻图 + 标签传播（取邻居最小标签 + 指针跳跃 + 反向传，近邻不一定对称）。"""
    import torch

    k = min(k, len(p))
    d, nb = [], []
    for i in range(0, len(p), 4096):
        dd, ii = torch.cdist(p[i:i + 4096], p).topk(k, largest=False)
        d.append(dd); nb.append(ii)
    d, nb = torch.cat(d), torch.cat(nb)
    nb = torch.where(d < link, nb, torch.arange(len(p), device=p.device)[:, None])
    lab = torch.arange(len(p), device=p.device)
    for _ in range(1000):
        new = torch.minimum(lab[nb].min(1).values, lab)
        new = new.scatter_reduce(0, nb.reshape(-1), new[:, None].expand_as(nb).reshape(-1), "amin")
        new = new[new]
        if torch.equal(new, lab):
            break
        lab = new
    _, inv, cnt = torch.unique(lab, return_inverse=True, return_counts=True)
    return cnt[inv] >= min_frac * cnt.max()


N_PREP, N_NB, N_ANT = 1024, 768, 512
N_CTX = N_PREP + N_NB + N_ANT
PE_BANDS = 8
# 形状编码器自己的频段数（12-06：8 段最高频周期 0.16 mm，表面出等高线状波纹 → 试 6 段）；梯度约束、颈缘加采样同样可开关
VAE_PE = int(_os.environ.get("CROWN_FLOW_PE", "8"))
CDROP = float(_os.environ.get("CROWN_FLOW_CDROP", "0"))
ADROP = float(_os.environ.get("CROWN_FLOW_ADROP", "0"))
GEO_W = float(_os.environ.get("CROWN_FLOW_GEO", "0"))
GUIDE = float(_os.environ.get("CROWN_FLOW_GUIDE", "1"))
AGUIDE = float(_os.environ.get("CROWN_FLOW_AGUIDE", "0"))
GRAD_W = float(_os.environ.get("CROWN_FLOW_GRAD", "0"))
N_MARGIN = int(_os.environ.get("CROWN_FLOW_MARGIN", "0"))
# 解码器查询坐标只用前 QPE 个频段（0 = 和编码器一样）。12-07：8 段最高频周期 0.16 mm，侧面等高线状细纹练到平台也不消；
# 只关查询侧的高频、编码器不动 → 潜空间不变，可以只微调解码器，已经在训的扩散模型照用。
VAE_QPE = int(_os.environ.get("CROWN_FLOW_QPE", "0"))
# 颈缘碎片清理边车目录（每例一个 .npy 保留掩码，没有文件就全留）；空 = 不清理
CLEAN_DIR = _os.environ.get("CROWN_FLOW_CLEAN", "")
# 12-08：线上体素模型的预测当额外条件（类型 3）。体素模型咬合面位置准（0.10 mm），扩散模型表面干净，取两边长处。
# N_VOXC：每例取多少个体素预测点（0 = 不用，行为和以前一样）；VDROP：训练时按概率只丢这路条件（也可用于引导）；
# VOXC_NOISE：训练时给体素预测点加的抖动（mm，整体平移 + 逐点），体素模型在训练集上练过、比验证集准，免得扩散模型照抄。
N_VOXC = int(_os.environ.get("CROWN_FLOW_VOXC", "0"))
VDROP = float(_os.environ.get("CROWN_FLOW_VDROP", "0"))
VOXC_NOISE = float(_os.environ.get("CROWN_FLOW_VOXC_NOISE", "0"))
# 12-12 训练增强（只在训练集上，验证不加）。牙冠生成会跟着预备体的宽窄走（预备体邻面多磨、宽度到 72% 时，
# 评分卡牙冠和真牙偏差 0.29 → 0.54 mm），真实预备体邻面每侧磨 1–1.6 mm，比模拟窄得多；另外咬合方向估偏 17° 时验证集 0.23 → 0.29。
AUG_REDUCE = float(_os.environ.get("CROWN_FLOW_AUG_REDUCE", "0"))  # 轴面最多再往里收多少 mm（近远中 / 颊舌各自随机）
AUG_OCCL = float(_os.environ.get("CROWN_FLOW_AUG_OCCL", "0"))  # 咬合面最多再降多少 mm
AUG_P = float(_os.environ.get("CROWN_FLOW_AUG_P", "0.7"))  # 多大比例的样本做磨除量增强
AUG_YAW = float(_os.environ.get("CROWN_FLOW_AUG_YAW", "0"))  # 绕咬合轴（Y）随机转 ±多少度


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def augment_geometry(rng, prep, ctx, cp, cn, ip):
    """训练增强。坐标已减去裁剪中心，Y 朝咬合面。
    1) 磨除量：预备体（和贴着它的组织面 ip）按随机量再往里收（水平方向，近远中 X / 颊舌 Z 各自随机），咬合面再降；
       颈缘处（预备体底部 1 mm 内）渐变到不动。外表面目标不变 → 模型学到牙冠外形不跟着预备体宽窄走。
    2) 偏转：全部（预备体、邻牙、对颌、牙冠、组织面）一起绕 Y 转 ±AUG_YAW 度。"""
    if (AUG_REDUCE or AUG_OCCL) and len(prep) > 10 and rng.random() < AUG_P:
        a = (prep[:, [0, 2]].min(0) + prep[:, [0, 2]].max(0)) / 2  # 包围盒中心（中位数会被咬合面上密的点带偏，收完整体偏移）
        y0, y1 = np.percentile(prep[:, 1], 2), np.percentile(prep[:, 1], 99.5)
        dx, dz = rng.uniform(0, AUG_REDUCE, 2) if AUG_REDUCE else (0.0, 0.0)
        do = rng.uniform(0, AUG_OCCL) if AUG_OCCL else 0.0

        def deform(q):
            q = q.copy()
            h = q[:, 1] - y0
            w = _smooth(h / 1.0)
            r = q[:, [0, 2]] - a
            rn = np.linalg.norm(r, axis=1) + 1e-6
            amt = (dx * r[:, 0] ** 2 + dz * r[:, 1] ** 2) / rn ** 2 * w
            amt = amt * _smooth(rn / 3.0)  # 离轴心 3 mm 内渐变到 0：映射单调（收量 ≤2 mm 时不翻折），中间不出环
            q[:, [0, 2]] = a + r * ((rn - amt) / rn)[:, None]
            q[:, 1] = q[:, 1] - do * _smooth(h / max(y1 - y0, 1.0))
            return q

        prep = deform(prep)
        if ip is not None and len(ip):
            ip = np.c_[deform(ip[:, :3]), ip[:, 3:]]
    if AUG_YAW:
        th = np.deg2rad(rng.uniform(-AUG_YAW, AUG_YAW))
        c_, s_ = np.cos(th), np.sin(th)
        R = np.array([[c_, 0, s_], [0, 1, 0], [-s_, 0, c_]], np.float32)
        prep, ctx, cp, cn = prep @ R.T, ctx @ R.T, cp @ R.T, cn @ R.T
        if ip is not None and len(ip):
            ip = np.c_[ip[:, :3] @ R.T, ip[:, 3:] @ R.T]
    return prep, ctx, cp, cn, ip


def vox_pred_path(f) -> Path:
    """缓存 npz 对应的体素模型预测（data/vox_cache/train/x.npz → data/vox_pred/vox_cache/train/x.npy）。"""
    f = Path(f)
    return f.parent.parent.parent / "vox_pred" / f.parent.parent.name / f.parent.name / (f.stem + ".npy")


def clean_path(f) -> Path:
    f = Path(f)
    return Path(CLEAN_DIR) / f.parent.parent.name / f.parent.name / (f.stem + ".npy")


def fdi_to_class(fdi) -> int:
    if not fdi or int(fdi) <= 0:
        fdi = 16
    fdi = int(fdi)
    pos = max(1, min(8, fdi % 10)) - 1
    return pos if fdi // 10 in (1, 2) else 8 + pos


def fourier(p, bands=None):
    import torch

    x = p / HALF
    f = (2.0 ** torch.arange(PE_BANDS if bands is None else bands, device=p.device, dtype=p.dtype)) * math.pi
    a = (x[..., None] * f).flatten(-2)
    return torch.cat([x, a.sin(), a.cos()], -1)


PE_DIM = 3 + 6 * PE_BANDS


def _quant(p: np.ndarray) -> np.ndarray:
    """量化到体素中心（推理时条件点来自体素输入，训练也这样）。"""
    return (np.floor((p + HALF) / VOX) + 0.5) * VOX - HALF


def _pick(rng, a: np.ndarray, n: int):
    """取 n 个点，返回 (n,3) 和有效掩码；不够就重复，没有就全无效。"""
    if len(a) == 0:
        return np.zeros((n, 3), np.float32), np.zeros(n, bool)
    return a[rng.choice(len(a), n, replace=len(a) < n)].astype(np.float32), np.ones(n, bool)


class FlowDS:
    def __init__(self, files, train: bool):
        self.files, self.train = list(files), train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch

        z = np.load(self.files[i])
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        prep, ctx, ct = z["prep"], z["ctx"], z["ctx_type"].astype(np.int64)
        crown = z["crown"].astype(np.float32)
        if CLEAN_DIR:
            cp_ = clean_path(self.files[i])
            if cp_.exists():
                crown = crown[np.load(cp_)]
        if ct.size and ct.max() >= 2 and not (ct == 0).any():
            ct = ct - 1  # 统一 0 = 邻牙, 1 = 对颌
        c = crop_center(prep)
        if self.train:
            c = c + rng.normal(0, 0.4, 3)
        prep_c, ctx_c = (prep - c).astype(np.float32), (ctx - c).astype(np.float32)
        cr, cn = crown[:, :3] - c, crown[:, 3:6]
        ip = None
        if REP == "shell":
            ip = np.load(shell_dir(self.files[i]))["ip"]
            ip = np.c_[ip[:, :3] - c, ip[:, 3:]].astype(np.float32)
        if self.train and (AUG_REDUCE or AUG_OCCL or AUG_YAW):
            prep_c, ctx_c, cr, cn, ip = augment_geometry(rng, prep_c, ctx_c, cr, cn, ip)
        keep = (np.abs(cr) < HALF - 0.2).all(1)
        cr, cn = cr[keep], cn[keep]
        e = rng.choice(len(cr), N_ENC, replace=len(cr) < N_ENC)
        s = rng.choice(len(cr), N_SDF, replace=len(cr) < N_SDF)
        inbox = lambda a: a[(np.abs(a) < HALF).all(1)]  # noqa: E731
        pp, pm = _pick(rng, _quant(inbox(prep_c)), N_PREP)
        nb, nm = _pick(rng, _quant(inbox(ctx_c[ct == 0])), N_NB)
        an, am = _pick(rng, _quant(inbox(ctx_c[ct == 1])), N_ANT)
        cps, cts, cms = [pp, nb, an], [np.zeros(N_PREP), np.ones(N_NB), np.full(N_ANT, 2)], [pm, nm, am]
        if N_VOXC:
            vf = vox_pred_path(self.files[i])
            vp = np.load(vf)[:, :3].astype(np.float32) - c if vf.exists() else np.zeros((0, 3), np.float32)
            if self.train and VOXC_NOISE and len(vp):
                vp = vp + rng.normal(0, VOXC_NOISE, 3) + rng.normal(0, VOXC_NOISE / 2, vp.shape)
            vx, vm = _pick(rng, inbox(vp), N_VOXC)
            cps.append(vx); cts.append(np.full(N_VOXC, 3)); cms.append(vm)
        t = lambda a, dt=np.float32: torch.from_numpy(np.ascontiguousarray(a, dtype=dt))  # noqa: E731
        ps = inbox(prep_c)
        ps = ps[rng.choice(len(ps), N_PREP_S, replace=len(ps) < N_PREP_S)] if len(ps) else np.zeros((N_PREP_S, 3))
        if REP == "shell":
            ip = ip[(np.abs(ip[:, :3]) < HALF - 0.2).all(1)]
            if len(ip) == 0:
                ip = np.c_[cr[:1], cn[:1]]
            ie = ip[rng.choice(len(ip), N_ENC_I, replace=len(ip) < N_ENC_I)]
            isd = ip[rng.choice(len(ip), N_SDF_I, replace=len(ip) < N_SDF_I)]
            ep_, en_ = np.r_[cr[e], ie[:, :3]], np.r_[cn[e], ie[:, 3:]]
            sp_, sn_ = np.r_[cr[s], isd[:, :3]], np.r_[cn[s], isd[:, 3:]]
        else:
            ep_, en_, sp_, sn_ = cr[e], cn[e], cr[s], cn[s]
        return {"enc_p": t(ep_), "enc_n": t(en_), "sdf_p": t(sp_), "sdf_n": t(sn_), "prep_s": t(ps),
                "ctx": t(np.concatenate(cps)),
                "ctx_t": t(np.concatenate(cts), np.int64),
                "ctx_m": t(np.concatenate(cms), np.bool_),
                "fdi": torch.tensor(fdi_to_class(int(z["fdi"]) if "fdi" in z.files else 16)),
                "gt": t(np.concatenate([cr, cn], 1)[rng.choice(len(cr), 20000, replace=len(cr) < 20000)])}


# ------------------------------------------------------------------ 模型
def fps(p, n):
    """最远点采样：p (B,N,3) → 下标 (B,n)。从第 0 个点开始，确定性。"""
    import torch

    B, N, _ = p.shape
    idx = torch.zeros((B, n), dtype=torch.long, device=p.device)
    dist = torch.full((B, N), float("inf"), device=p.device)
    far = torch.zeros(B, dtype=torch.long, device=p.device)
    ar = torch.arange(B, device=p.device)
    with torch.no_grad():
        for i in range(n):
            idx[:, i] = far
            dist = torch.minimum(dist, ((p - p[ar, far][:, None]) ** 2).sum(-1))
            far = dist.argmax(1)
    return idx


def build_vae(n_lat=256, d_lat=32, dim=384, heads=6, depth=6, rep=None, pe=None, qpe=None):
    rep = rep or REP
    pe = VAE_PE if pe is None else pe
    qpe = VAE_QPE if qpe is None else qpe  # 坐标编码频段数：最高频周期 = 2*HALF/2^(pe-1)
    pe_dim = 3 + 6 * pe
    import torch
    import torch.nn as nn

    class Cross(nn.Module):
        def __init__(self):
            super().__init__()
            self.nq, self.nk = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.att = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n2 = nn.LayerNorm(dim)
            self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

        def forward(self, q, kv):
            k = self.nk(kv)
            q = q + self.att(self.nq(q), k, k, need_weights=False)[0]
            return q + self.ff(self.n2(q))

    def tr(n):
        return nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.0, "gelu", batch_first=True, norm_first=True), n)

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_lat, self.d_lat = n_lat, d_lat
            self.pe = pe
            self.qpe = qpe if 0 < qpe < pe else 0
            self.inp = nn.Sequential(nn.Linear(pe_dim + 3, dim), nn.GELU(), nn.Linear(dim, dim))
            self.q = nn.Parameter(torch.randn(1, n_lat, dim) * 0.02)
            self.enc_x = Cross()
            self.enc = tr(2)
            self.mlv = nn.Linear(dim, 2 * d_lat)
            self.up = nn.Linear(d_lat, dim)
            self.dec = tr(depth)
            self.qp = nn.Sequential(nn.Linear(pe_dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.dec_x = Cross()
            # 单例过拟合切片（12-06）：一层交叉注意力 + 线性头太平滑，1 mm 薄壳内外面糊在一起 → 查询侧两层 + MLP 头，
            # 编码器查询用输入点的最远点采样（潜变量各管一片，3DShape2VecSet 的点查询版本，比可学习查询细）。
            self.dec_x2 = Cross()
            out = 7 if rep == "band" else 4  # sdf：有符号距离 + 法向；band：表面带 logit + 位移 + 法向
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out))
            nn.init.zeros_(self.head[-1].weight)  # 输出线性、从 0 起步（tanh 会饱和卡死，12-06 冒烟发现）
            nn.init.zeros_(self.head[-1].bias)

        def encode(self, p, n):
            kv = self.inp(torch.cat([fourier(p, self.pe), n], -1))
            idx = fps(p, self.n_lat)
            qs = torch.gather(kv, 1, idx[..., None].expand(-1, -1, kv.shape[-1])) + self.q
            h = self.enc(self.enc_x(qs, kv))
            mu, lv = self.mlv(h).chunk(2, -1)
            return mu, lv.clamp(-10, 4)

        def lat(self, z):
            return self.dec(self.up(z))

        def query_full(self, lat, q):
            """(B,Q,4)：[..., 0] 有符号距离 mm（未截断的线性输出），[..., 1:] 法向（未归一化）。"""
            f = fourier(q, self.pe)
            if self.qpe:  # 查询侧关掉高频段（sin / cos 各 3×pe，按 坐标轴×频段 排）
                keep = (torch.arange(self.pe, device=q.device) < self.qpe).to(f.dtype).repeat(3)
                f = f * torch.cat([keep.new_ones(3), keep, keep])
            return self.head(self.dec_x2(self.dec_x(self.qp(f), lat), lat))

        def query(self, lat, q):
            return self.query_full(lat, q)[..., 0]

        def forward(self, p, n, q):
            mu, lv = self.encode(p, n)
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if self.training else mu
            return self.query_full(self.lat(z), q), mu, lv

    return VAE()


def null_cond(cp, ct, cm):
    """无条件分支的输入：所有条件点遮掉（cond 里会留第 0 个，这里把它放到原点、类型 0，训练和采样一致）。"""
    cp = cp.clone(); ct = ct.clone()
    cp[:, 0] = 0; ct[:, 0] = 0
    return cp, ct, cm.new_zeros(cm.shape)


def load_dit_state(dit, state):
    """读扩散模型参数；老存档只有 3 种条件类型、新模型有 4 种（加了体素预测）时，第 4 种用前 3 种的平均起步。"""
    w = dit.typ.weight
    if state["typ.weight"].shape[0] < w.shape[0]:
        state = dict(state)
        old = state["typ.weight"]
        state["typ.weight"] = torch_cat_rows(old, old.mean(0, keepdim=True).expand(w.shape[0] - old.shape[0], -1))
    dit.load_state_dict(state)


def torch_cat_rows(a, b):
    import torch

    return torch.cat([a, b.to(a)], 0)


def build_dit(n_lat=256, d_lat=32, dim=512, heads=8, depth=12, n_cls=16, n_typ=None):
    import torch
    import torch.nn as nn

    n_typ = (4 if N_VOXC else 3) if n_typ is None else n_typ

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
            self.sa = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n2 = nn.LayerNorm(dim)
            self.ca = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n3 = nn.LayerNorm(dim, elementwise_affine=False)
            self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
            nn.init.zeros_(self.ada[-1].weight)
            nn.init.zeros_(self.ada[-1].bias)

        def forward(self, x, c, pad, e):
            s1, b1, g1, s2, b2, g2 = self.ada(e)[:, None].chunk(6, -1)
            h = self.n1(x) * (1 + s1) + b1
            x = x + g1 * self.sa(h, h, h, need_weights=False)[0]
            x = x + self.ca(self.n2(x), c, c, key_padding_mask=pad, need_weights=False)[0]
            return x + g2 * self.ff(self.n3(x) * (1 + s2) + b2)

    class DiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(d_lat, dim)
            self.pos = nn.Parameter(torch.randn(1, n_lat, dim) * 0.02)
            self.typ = nn.Embedding(n_typ, dim)
            self.cin = nn.Sequential(nn.Linear(PE_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
            self.cenc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.0, "gelu", batch_first=True, norm_first=True), 2)
            self.cls = nn.Embedding(n_cls, dim)
            self.tm = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.out_n = nn.LayerNorm(dim, elementwise_affine=False)
            self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
            self.out = nn.Linear(dim, d_lat)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def temb(self, t):
            f = torch.exp(-math.log(10000) * torch.arange(128, device=t.device, dtype=torch.float32) / 128)
            a = t.float()[:, None] * 1000 * f
            return self.tm(torch.cat([a.sin(), a.cos()], -1))

        def cond(self, cp, ct, cm):
            c = self.cin(fourier(cp)) + self.typ(ct)
            pad = ~cm
            pad[:, 0] = False  # 至少留一个，免得整行全被遮住
            return self.cenc(c, src_key_padding_mask=pad), pad

        def forward(self, z, t, c, pad, fdi):
            e = self.temb(t) + self.cls(fdi)
            x = self.inp(z) + self.pos
            for b in self.blocks:
                x = b(x, c, pad, e)
            s, b_ = self.out_ada(e)[:, None].chunk(2, -1)
            return self.out(self.out_n(x) * (1 + s) + b_)

        @torch.no_grad()
        def sample(self, cp, ct, cm, fdi, steps=32, gen=None, guide=None, aguide=None, temp=1.0):
            """guide：整体条件引导 v = v_无 + w (v_有 - v_无)；aguide：对颌引导 v += a (v_有 - v_无对颌)。"""
            guide = GUIDE if guide is None else guide
            aguide = AGUIDE if aguide is None else aguide
            c, pad = self.cond(cp, ct, cm)
            if guide != 1:
                cu, pu = self.cond(*null_cond(cp, ct, cm))
            if aguide:
                ca, pa = self.cond(cp, ct, cm & (ct != 2))
            z = torch.randn((len(cp), n_lat, d_lat), device=cp.device, generator=gen) * temp
            ts = torch.linspace(0, 1, steps + 1, device=cp.device)
            for i in range(steps):
                t = ts[i].expand(len(cp))
                v = self.forward(z, t, c, pad, fdi)
                v2 = v
                if guide != 1:
                    vu = self.forward(z, t, cu, pu, fdi)
                    v2 = vu + guide * (v - vu)
                if aguide:
                    v2 = v2 + aguide * (v - self.forward(z, t, ca, pa, fdi))
                z = z + (ts[i + 1] - ts[i]) * v2
            return z

    return DiT()


# ------------------------------------------------------------------ 距离场真值 / 提面
def margin_bases(sp, n_out, n, device):
    """颈缘薄区：外表面点里离组织面 < 0.6 mm 的、组织面点里离外表面 < 0.6 mm 的（壳在冠缘收成刀刃的地方）。
    sp (B,N,3)，前 n_out 个是外表面、后面是组织面。返回 (B,n,3) 采样中心；某例没有薄区就退回随机表面点。"""
    import torch

    out = []
    for b in range(len(sp)):
        o, i = sp[b, :n_out], sp[b, n_out:]
        thin = torch.zeros(len(sp[b]), dtype=torch.bool, device=device)
        if len(i):
            thin[:n_out] = nn_dist(o, i)[0].sqrt() < 0.6
            thin[n_out:] = nn_dist(i, o)[0].sqrt() < 0.6
        pool = thin.nonzero()[:, 0]
        if len(pool) < 16:
            pool = torch.arange(len(sp[b]), device=device)
        out.append(sp[b][pool[torch.randint(0, len(pool), (n,), device=device)]])
    return torch.stack(out)


def sdf_targets(sp, sn, B, device, n_near=6144, n_unif=4096, n_out=None):
    """查询点 + 真值：到最近表面点的距离（截断 TR）、那个点的外法向。sp/sn (B,N,3) → q (B,Q,3), d (B,Q), n (B,Q,3)。
    n_out（shell：sp 前多少个是外表面）给了且 N_MARGIN > 0 时，另在颈缘薄区加 N_MARGIN 个近表面查询点。"""
    import torch

    idx = torch.randint(0, sp.shape[1], (B, n_near), device=device)
    base = torch.gather(sp, 1, idx[..., None].expand(-1, -1, 3))
    sig = torch.tensor([0.03, 0.15, 0.5, 1.5], device=device)[torch.randint(0, 4, (B, n_near), device=device)]
    parts = [base + torch.randn_like(base) * sig[..., None]]
    if N_MARGIN and n_out:
        mb = margin_bases(sp, n_out, N_MARGIN, device)
        ms = torch.tensor([0.03, 0.1, 0.3], device=device)[torch.randint(0, 3, (B, N_MARGIN), device=device)]
        parts.append(mb + torch.randn_like(mb) * ms[..., None])
    q = torch.cat(parts + [(torch.rand((B, n_unif, 3), device=device) * 2 - 1) * (HALF - 0.1)], 1)
    if REP == "band":  # 第 4 项换成位移（最近表面点 − 查询点）
        ds, ns, os_ = [], [], []
        for b in range(B):
            d2, i = nn_dist(q[b], sp[b])
            ds.append(d2.sqrt().clamp(max=TR))
            ns.append(sn[b][i])
            os_.append(sp[b][i] - q[b])
        return q, torch.stack(ds), torch.stack(ns), torch.stack(os_)
    # shell 和 sdf 走同一条路：shell 的 sp 里已含组织面，泊松解出来就是闭合薄壳（只用最近点法向在冠缘缝隙处会扇形漏号）
    from .sdf_crown import GRID as SG, HALF as SH, VOX as SV, _poisson_sign

    ds, ns, ss = [], [], []
    for b in range(B):
        d2, i = nn_dist(q[b], sp[b])
        d = d2.sqrt()
        v = q[b] - sp[b][i]
        cosv = (v * sn[b][i]).sum(1) / d.clamp(min=1e-6)
        # 里外：表面附近且方向清楚的用最近点法向；其余用整颗牙冠的泊松指示函数（全局解，自动把颈缘开口封上）。
        # 只看最近点法向会在实体深处和开口附近翻号出假面（12-06 冒烟）。
        sgrid = _poisson_sign(sp[b], sn[b], device)
        ijk = torch.floor((q[b] + SH) / SV).long().clamp(0, SG - 1)
        gsign = sgrid[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        local = (d < 0.3) & (cosv.abs() > 0.5)
        ss.append(torch.where(local, torch.sign(cosv) + (cosv == 0).float(), gsign))
        ds.append(d.clamp(max=TR))
        ns.append(sn[b][i])
    return q, torch.stack(ds), torch.stack(ns), torch.stack(ss)


def udf_loss(out, d, n, s):
    """混合距离场损失。out (B,Q,4)：[...,0] 有符号距离；s = ±1（里外说得清）/ 0（只监督大小）。
    返回 (总损失, 距离误差 L1)。"""
    import torch

    if out.shape[-1] == 7:  # band：s 是位移 (B,Q,3)
        o = out.float()
        lab = (d < BAND).float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(o[..., 0], lab, pos_weight=o.new_tensor(2.0))
        nearm = d < 1.0
        off_err = (o[..., 1:4] - s).norm(dim=-1)
        lo = off_err[nearm].mean() if nearm.any() else o.new_zeros(())
        nb = d < 0.5
        cos = torch.nn.functional.cosine_similarity(o[..., 4:7], n, dim=-1)
        ln = (1 - cos)[nb].mean() if nb.any() else o.new_zeros(())
        # 第二项报“表面带内的位移误差 mm”，相当于提面后点的误差
        band_err = off_err[d < BAND].mean() if (d < BAND).any() else lo
        return bce + 2.0 * lo + 0.1 * ln, band_err
    pd = out[..., 0].float().clamp(-TR, TR)
    err = torch.where(s != 0, (pd - s * d).abs(), (pd.abs() - d).abs())
    w = 1 + 4 * (d < 0.3)
    l1 = (err * w).mean()
    near = (d < 0.5) & (s != 0)
    cos = torch.nn.functional.cosine_similarity(out[..., 1:].float(), n, dim=-1)
    ln = (1 - cos)[near].mean() if near.any() else pd.new_zeros(())
    return l1 + 0.1 * ln, err.mean()


def vae_loss(vae, ep, en, q, gd, gn, gs, sp=None, sn=None, n_grad=2048):
    """前向 + 重建损失；GRAD_W > 0 且给了表面点 sp/sn 时加梯度约束：在 n_grad 个贴表面（±0.05 mm）的点上，
    距离场梯度方向 = 那个表面点的法向、长度 = 1（只监督数值和单独的法向头时，零面自己会起波纹、出针孔，12-06 效果图）。
    梯度只在这一小撮点上求（全查询点求二阶要 14 GB+）。返回 (rec, l1, mu, lv, grad_loss)。"""
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16):
        mu, lv = vae.encode(ep, en)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if vae.training else mu
        lat = vae.lat(z)
        out = vae.query_full(lat, q)
    rec, l1 = udf_loss(out, gd, gn, gs)
    lg = rec.new_zeros(())
    if GRAD_W > 0 and sp is not None:
        B = len(sp)
        idx = torch.randint(0, sp.shape[1], (B, n_grad), device=sp.device)
        base = torch.gather(sp, 1, idx[..., None].expand(-1, -1, 3))
        nt = torch.gather(sn, 1, idx[..., None].expand(-1, -1, 3))
        qg = (base + torch.randn_like(base) * 0.05).requires_grad_(True)
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel([SDPBackend.MATH]):  # flash 注意力不支持二阶导
            og = vae.query_full(lat, qg)[..., 0]
        g = torch.autograd.grad(og.float().sum(), qg, create_graph=True)[0]
        lg = (1 - torch.nn.functional.cosine_similarity(g, nt, dim=-1)).mean() + 0.1 * ((g.norm(dim=-1) - 1) ** 2).mean()
        rec = rec + GRAD_W * lg
    return rec, l1, mu, lv, lg


def decode_grid(vae, lat, res=96, chunk=65536):
    """lat (1, n_lat, dim) → (res,res,res) 无符号距离（立方体 [-HALF, HALF]）。"""
    import torch

    g = torch.linspace(-HALF, HALF, res, device=lat.device)
    q = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(1, -1, 3)
    s = torch.cat([vae.query(lat, q[:, k:k + chunk]) for k in range(0, q.shape[1], chunk)], 1)
    return s.reshape(res, res, res)


def surface_points(vae, lat, coarse=96, chunk=65536, iters=None, keep_tol=0.05, prep=None):
    iters = PROJ_ITERS if iters is None else iters
    """prep 给了就去掉组织面（shell 表示时贴着预备体的那层）。"""
    return drop_intaglio(*_surface_points(vae, lat, coarse, chunk, iters, keep_tol), prep if REP == "shell" else None)


def _surface_points(vae, lat, coarse=96, chunk=65536, iters=1, keep_tol=0.05):
    """表面上的点：粗网格找距离小的带 → 体素中心（GRID 分辨率）精确查询距离 + 梯度 → 沿梯度反方向投影到表面；
    法向用法向头（方向一致，朝外）。返回 (点 (N,3) mm, 外法向 (N,3), 体素下标 (N,3))；验证和接进出冠流程都用它。"""
    import torch

    lat = lat.float()
    if vae.head[-1].out_features == 7:
        return _surface_points_band(vae, lat, coarse, chunk, iters, keep_tol)
    with torch.no_grad():
        s = decode_grid(vae, lat, coarse).float()
    gc = torch.linspace(-HALF, HALF, coarse, device=lat.device)
    band = (s.abs() < 2.5 * (2 * HALF / (coarse - 1))).nonzero()
    if len(band) == 0:
        z = torch.zeros((0, 3), device=lat.device)
        return z, z, z.long()
    # 粗带 → 细体素：每个粗格周围的细体素
    fine = torch.floor((gc[band] + HALF) / VOX).long()
    off = torch.stack(torch.meshgrid(*[torch.arange(-1, 2, device=lat.device)] * 3, indexing="ij"), -1).reshape(-1, 3)
    fine = (fine[:, None] + off).reshape(-1, 3).clamp(0, GRID - 1)
    fine = torch.unique(fine[:, 0] * GRID * GRID + fine[:, 1] * GRID + fine[:, 2])
    ijk = torch.stack([fine // (GRID * GRID), fine // GRID % GRID, fine % GRID], 1)
    q = (ijk.float() + 0.5) * VOX - HALF
    if JITTER:  # 起点在体素内随机抖动（固定种子）：起点都在格子中心时，投到曲面上的点沿格子平面疏密成圈，渲染出一圈圈“等高线”
        gen = torch.Generator(device=q.device).manual_seed(0)
        q = q + (torch.rand(q.shape, generator=gen, device=q.device) - 0.5) * VOX
    sv, gr, nv = [], [], []
    with torch.enable_grad():
        for k in range(0, len(q), chunk):
            qq = q[k:k + chunk].clone().requires_grad_(True)
            o = vae.query_full(lat, qq[None])[0]
            gr.append(torch.autograd.grad(o[:, 0].sum(), qq)[0])
            sv.append(o[:, 0].detach())
            nv.append(o[:, 1:].detach())
    sv, gr, nv = torch.cat(sv), torch.cat(gr), torch.cat(nv)
    on = sv.abs() < 0.5 * VOX * 1.733  # 体素中心到零面的距离不超过半个体对角线
    if not bool(on.any()):
        z = torch.zeros((0, 3), device=lat.device)
        return z, z, z.long()
    pos, ijk, nv = q[on], ijk[on], nv[on]
    g = gr[on] if NEWTON else torch.nn.functional.normalize(gr[on], dim=1)
    d = sv[on]
    # 沿梯度投影到零面（迭代 + 复查，投不到零的剔除）
    for _ in range(iters):
        pos = pos - (d / (g * g).sum(1).clamp(min=1.0))[:, None] * g if NEWTON else pos - d[:, None] * g
        dd, gg, nn_ = [], [], []
        with torch.enable_grad():
            for k in range(0, len(pos), chunk):
                pp = pos[k:k + chunk].clone().requires_grad_(True)
                o = vae.query_full(lat, pp[None])[0]
                gg.append(torch.autograd.grad(o[:, 0].sum(), pp)[0])
                dd.append(o[:, 0].detach())
                nn_.append(o[:, 1:].detach())
        d, g, nv = torch.cat(dd), torch.cat(gg) if NEWTON else torch.nn.functional.normalize(torch.cat(gg), dim=1), torch.cat(nn_)
    keep = d.abs() < keep_tol
    return pos[keep], torch.nn.functional.normalize(g[keep], dim=1), ijk[keep]  # 有符号距离的梯度 = 外法向


def _surface_points_band(vae, lat, coarse, chunk, iters, keep_tol):
    """band 表示提面：粗网格找带 → 细体素中心（GRID）判带 → 加位移落到表面 → 再查一次位移收敛的才留。"""
    import torch

    def ask(p):
        with torch.no_grad():
            return torch.cat([vae.query_full(lat, p[None, k:k + chunk])[0] for k in range(0, len(p), chunk)]).float()

    gc = torch.linspace(-HALF, HALF, coarse, device=lat.device)
    with torch.no_grad():
        s = decode_grid(vae, lat, coarse).float()
    band = (s > -2.2).nonzero()  # sigmoid > 0.1：粗格间距比带宽大，放宽
    if len(band) == 0:
        z = torch.zeros((0, 3), device=lat.device)
        return z, z, z.long()
    fine = torch.floor((gc[band] + HALF) / VOX).long()
    off = torch.stack(torch.meshgrid(*[torch.arange(-1, 2, device=lat.device)] * 3, indexing="ij"), -1).reshape(-1, 3)
    fine = (fine[:, None] + off).reshape(-1, 3).clamp(0, GRID - 1)
    fine = torch.unique(fine[:, 0] * GRID * GRID + fine[:, 1] * GRID + fine[:, 2])
    ijk = torch.stack([fine // (GRID * GRID), fine // GRID % GRID, fine % GRID], 1)
    q = (ijk.float() + 0.5) * VOX - HALF
    o = ask(q)
    on = o[:, 0] > 0
    pos = q[on] + o[on, 1:4]
    if len(pos) == 0:
        z = torch.zeros((0, 3), device=lat.device)
        return z, z, z.long()
    for _ in range(iters):
        o2 = ask(pos)
        step = o2[:, 1:4]
        pos = pos + step
    keep = step.norm(dim=1) < 2 * keep_tol if iters else torch.ones(len(pos), dtype=torch.bool, device=pos.device)
    nrm = torch.nn.functional.normalize(o2[:, 4:7] if iters else o[on, 4:7], dim=1)
    pos, nrm = pos[keep], nrm[keep]
    ijk = torch.floor((pos + HALF) / VOX).long().clamp(0, GRID - 1)
    return pos, nrm, ijk


def chamfer(p, gt):
    """p (N,3) torch、gt (M,3) torch → 双向平均距离 mm。"""
    import torch

    if len(p) == 0:
        return float("nan")
    p = p.float()
    gt = gt.float()
    a = p[torch.from_numpy(np.random.default_rng(0).choice(len(p), 10000, replace=False)).to(p.device)] if len(p) > 10000 else p
    d1, _ = nn_dist(a, gt)
    d2, _ = nn_dist(gt, a)
    return float((d1.sqrt().mean() + d2.sqrt().mean()) / 2)


# ------------------------------------------------------------------ 训练公共
def _files(cache, exclude):
    files = sorted(f for c in cache for f in Path(c).glob("*.npz"))
    if exclude and Path(exclude).exists():
        ex = set(Path(exclude).read_text(encoding="utf-8").split())
        files = [f for f in files if f.stem not in ex and f.stem.split("_")[0] not in ex]
    return files


def _loader(files, train, bs, workers):
    import torch

    return torch.utils.data.DataLoader(FlowDS(files, train), batch_size=bs, shuffle=train, num_workers=workers,
                                       drop_last=train, persistent_workers=train and workers > 0, pin_memory=True)


def _to(bt, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in bt.items()}


class Saver:
    def __init__(self, out: Path, snap_hours: float):
        self.out, self.snap_h = Path(out), snap_hours
        self.last_snap = time.time()
        (self.out.parent / f"{self.out.stem}_snaps").mkdir(parents=True, exist_ok=True)

    def save(self, state, best: bool, step: int):
        import torch

        torch.save(state, self.out.with_suffix(".last.pt"))
        if best:
            torch.save(state, self.out)
        if time.time() - self.last_snap > self.snap_h * 3600:
            torch.save(state, self.out.parent / f"{self.out.stem}_snaps" / f"step{step:08d}.pt")
            self.last_snap = time.time()


def _sched(opt, warm, total):
    import torch

    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))


# ------------------------------------------------------------------ VAE
def val_vae(vae, vdl, dev, n_max=32):
    import torch

    vae.eval()
    cds, l1s = [], []
    with torch.no_grad():
        for bt in vdl:
            bt = _to(bt, dev)
            q, gd, gn, gs = sdf_targets(bt["sdf_p"], bt["sdf_n"], len(bt["sdf_p"]), dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, mu, _ = vae(bt["enc_p"], bt["enc_n"], q)
                lat = vae.lat(mu)
            l1s.append(float(udf_loss(out, gd, gn, gs)[1]))
            for b in range(len(mu)):
                if len(cds) >= n_max:
                    break
                try:  # 验证出错只记坏样本，绝不打断长训
                    v, _, _ = surface_points(vae, lat[b:b + 1], prep=bt["prep_s"][b])
                    cds.append(chamfer(v, bt["gt"][b, :, :3]))
                except Exception as e:  # noqa: BLE001
                    print(json.dumps({"val_error": repr(e)[:200]}), flush=True)
                    cds.append(float("nan"))
            if len(cds) >= n_max:
                break
    vae.train()
    med = float(np.nanmedian(cds)) if np.isfinite(cds).any() else float("inf")
    return {"val_l1": round(float(np.mean(l1s)), 4), "val_recon_cd": round(med, 4),
            "val_recon_bad": int(np.sum(~np.isfinite(cds)))}


def train_vae(a):
    import torch

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    files = _files(a.cache, a.exclude)
    dl = _loader(files, True, a.batch_size, a.workers)
    vdl = _loader(sorted(Path(a.val).glob("*.npz"))[:a.max_val], False, 4, 2) if a.val else None
    vae = build_vae().to(dev)
    if a.init:  # 从已有形状编码器起步
        vae.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["state"])
    if a.freeze_enc:  # 只练解码器：潜空间不变，已有扩散模型照用
        for m in (vae.inp, vae.enc_x, vae.enc, vae.mlv):
            for p in m.parameters():
                p.requires_grad_(False)
        vae.q.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in vae.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-5, betas=(0.9, 0.99))
    total = a.epochs * len(dl)
    sch = _sched(opt, 1000, total)
    step, ep0, best = 0, 0, float("inf")
    if a.resume and Path(a.out).with_suffix(".last.pt").exists():
        ck = torch.load(Path(a.out).with_suffix(".last.pt"), map_location=dev, weights_only=False)
        vae.load_state_dict(ck["state"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sched"])
        step, ep0, best = ck["step"], ck["epoch"], ck.get("best", best)
    sv = Saver(a.out, a.snap_hours)
    print(json.dumps({"stage": "vae", "pe": VAE_PE, "qpe": vae.qpe, "clean": CLEAN_DIR, "init": a.init, "freeze_enc": a.freeze_enc, "grad_w": GRAD_W, "n_margin": N_MARGIN, "train": len(files), "params_M": round(sum(p.numel() for p in vae.parameters()) / 1e6, 2),
                      "iters_per_epoch": len(dl), "resume_epoch": ep0}), flush=True)
    t0 = time.time()
    for ep in range(ep0 + 1, a.epochs + 1):
        agg = 0.0
        for it, bt in enumerate(dl):
            bt = _to(bt, dev)
            q, gd, gn, gs = sdf_targets(bt["sdf_p"], bt["sdf_n"], len(bt["sdf_p"]), dev,
                                        n_out=N_SDF if REP == "shell" else None)
            rec, _, mu, lv, lg = vae_loss(vae, bt["enc_p"], bt["enc_n"], q, gd, gn, gs, bt["sdf_p"], bt["sdf_n"])
            kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).float().mean()
            loss = rec + a.kl * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step(); sch.step(); step += 1
            if not math.isfinite(loss.item()):
                print(json.dumps({"epoch": ep, "it": it, "nan": True}), flush=True)
                raise SystemExit("NaN")
            agg += rec.item()
            if it % 200 == 0:
                print(json.dumps({"epoch": ep, "it": it, "rec": round(rec.item(), 4), "kl": round(kl.item(), 3), "grad": round(float(lg), 4),
                                  "lr": round(sch.get_last_lr()[0], 7), "min": round((time.time() - t0) / 60, 1)}), flush=True)
        rec_ = {"epoch": ep, "rec": round(agg / len(dl), 4), "minutes": round((time.time() - t0) / 60, 1)}
        if vdl is not None:
            try:
                rec_.update(val_vae(vae, vdl, dev))
            except Exception as e:  # noqa: BLE001
                vae.train()
                rec_["val_error"] = repr(e)[:200]
        score = rec_.get("val_recon_cd", float("inf") if vdl is not None else rec_["rec"])
        print(json.dumps(rec_), flush=True)
        is_best = score < best
        best = min(best, score)
        sv.save({"arch": "crown_flow_vae", "state": vae.state_dict(), "opt": opt.state_dict(), "sched": sch.state_dict(),
                 "step": step, "epoch": ep, "best": best, "val": rec_, "qpe": vae.qpe, "init": a.init}, is_best, step)


# ------------------------------------------------------------------ DiT
def latent_stats(vae, files, dev, n=1500):
    import torch

    dl = _loader(files[:: max(1, len(files) // n)], False, 16, 4)
    zs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bt in dl:
            bt = _to(bt, dev)
            zs.append(vae.encode(bt["enc_p"], bt["enc_n"])[0].float())
    z = torch.cat(zs)
    return z.mean((0, 1)), z.std((0, 1)).clamp(min=1e-3)


def baseline_voxel(vfiles, dev, n_max):
    """线上体素模型在同一批验证样本上的倒角距离（只算一次）。"""
    import os

    import torch

    from . import voxel_crown as vc

    m = vc.load(Path(os.environ.get("PREP_VOXEL_MODEL", Path(__file__).resolve().parents[3] / "models/generation/voxel_crown_multi.pt")), dev)
    ds = vc.VoxDataset(vfiles[:n_max], False)
    cds = []
    for i in range(len(ds)):
        bt = {k: v[None] for k, v in ds[i].items()}
        p, _ = vc.predict_points(m, vc.make_inputs(bt, dev))[0]
        g = FlowDS(vfiles[i:i + 1], False)[0]["gt"].to(dev)[:, :3]
        # VoxDataset 和 FlowDS 用同一个中心（验证不抖动），坐标一致
        cds.append(chamfer(p.float(), g))
    del m
    torch.cuda.empty_cache()
    return float(np.nanmedian(cds))


def val_dit(dit, vae, st, vdl, dev, n_max=32, steps=32):
    import torch

    dit.eval()
    mu_s, sd_s = st
    cds = []
    g = torch.Generator(device=dev).manual_seed(0)
    with torch.no_grad():
        for bt in vdl:
            bt = _to(bt, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = dit.sample(bt["ctx"], bt["ctx_t"], bt["ctx_m"], bt["fdi"], steps, g).float() * sd_s + mu_s
                lat = vae.lat(z)
            for b in range(len(z)):
                if len(cds) >= n_max:
                    break
                try:  # 验证出错只记坏样本，绝不打断长训
                    v, _, _ = surface_points(vae, lat[b:b + 1], prep=bt["prep_s"][b])
                    cds.append(chamfer(v, bt["gt"][b, :, :3]))
                except Exception as e:  # noqa: BLE001
                    print(json.dumps({"val_error": repr(e)[:200]}), flush=True)
                    cds.append(float("nan"))
            if len(cds) >= n_max:
                break
    dit.train()
    return {"val_sample_cd": round(float(np.nanmedian(cds)), 4), "val_sample_bad": int(np.sum(~np.isfinite(cds)))}


def load_vae(path, dev):
    import torch

    ck = path if isinstance(path, dict) else torch.load(path, map_location=dev, weights_only=False)
    pe = (ck["state"]["qp.0.weight"].shape[1] - 3) // 6
    vae = build_vae(rep="band" if ck["state"]["head.3.weight"].shape[0] == 7 else "sdf", pe=pe, qpe=ck.get("qpe", 0)).to(dev)
    vae.load_state_dict(ck["state"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def train_dit(a):
    import torch
    import torch.nn.functional as F

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    files = _files(a.cache, a.exclude)
    dl = _loader(files, True, a.batch_size, a.workers)
    vfiles = sorted(Path(a.val).glob("*.npz"))[:a.max_val] if a.val else []
    vdl = _loader(vfiles, False, 8, 2) if vfiles else None
    vae = load_vae(a.vae, dev)
    dit = build_dit().to(dev)
    ema = copy.deepcopy(dit).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(dit.parameters(), lr=a.lr, weight_decay=1e-4, betas=(0.9, 0.99))
    total = a.epochs * len(dl)
    sch = _sched(opt, 2000, total)
    step, ep0, best = 0, 0, float("inf")
    last = Path(a.out).with_suffix(".last.pt")
    if getattr(a, "init", "") and not (a.resume and last.exists()):
        ck0 = torch.load(a.init, map_location=dev, weights_only=False)
        load_dit_state(dit, ck0["state"]); load_dit_state(ema, ck0["state"])
        a._init_stats = (ck0["lat_mu"].to(dev), ck0["lat_sd"].to(dev), ck0.get("baseline_cd"))
        del ck0
    if a.resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        dit.load_state_dict(ck["train_state"]); ema.load_state_dict(ck["state"]); opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sched"])
        step, ep0, best = ck["step"], ck["epoch"], ck.get("best", best)
        st = (ck["lat_mu"].to(dev), ck["lat_sd"].to(dev))
        base = ck.get("baseline_cd")
    elif getattr(a, "_init_stats", None):
        st, base = a._init_stats[:2], a._init_stats[2]
    else:
        st = latent_stats(vae, files, dev)
        base = baseline_voxel(vfiles, dev, a.max_val) if vfiles else None
    sv = Saver(a.out, a.snap_hours)
    print(json.dumps({"stage": "dit", "train": len(files), "params_M": round(sum(p.numel() for p in dit.parameters()) / 1e6, 2),
                      "iters_per_epoch": len(dl), "resume_epoch": ep0, "baseline_voxel_cd": base,
                      "init": getattr(a, "init", ""), "cdrop": CDROP, "adrop": ADROP, "geo": GEO_W, "guide": GUIDE,
                      "aguide": AGUIDE, "voxc": N_VOXC, "vdrop": VDROP, "voxc_noise": VOXC_NOISE, "lr": a.lr,
                      "aug_reduce": AUG_REDUCE, "aug_occl": AUG_OCCL, "aug_p": AUG_P, "aug_yaw": AUG_YAW}), flush=True)
    t0 = time.time()
    for ep in range(ep0 + 1, a.epochs + 1):
        agg = 0.0
        for it, bt in enumerate(dl):
            bt = _to(bt, dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z1 = vae.encode(bt["enc_p"], bt["enc_n"])[0].float()
            z1 = (z1 - st[0]) / st[1]
            z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(len(z1), device=dev))  # logit-normal，中间时刻多练
            zt = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            cp_, ct_, cm_ = bt["ctx"], bt["ctx_t"], bt["ctx_m"]
            if VDROP:
                cm_ = torch.where((torch.rand(len(cp_), device=dev) < VDROP)[:, None], cm_ & (ct_ != 3), cm_)
            if CDROP or ADROP:
                u = torch.rand(len(cp_), device=dev)
                cm_ = torch.where((u < ADROP)[:, None], cm_ & (ct_ != 2), cm_)
                drop = u > 1 - CDROP
                if drop.any():
                    ncp, nct, ncm = null_cond(cp_, ct_, cm_)
                    cp_ = torch.where(drop[:, None, None], ncp, cp_)
                    ct_ = torch.where(drop[:, None], nct, ct_)
                    cm_ = torch.where(drop[:, None], ncm, cm_)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                c, pad = dit.cond(cp_, ct_, cm_)
                v = dit(zt, t, c, pad, bt["fdi"])
            loss = F.mse_loss(v.float(), z1 - z0)
            lgeo = loss.new_zeros(())
            if GEO_W > 0:
                # 预测的终点潜变量 → 解码 → 真牙冠表面点（外表面 + 组织面）上的距离应为 0；咬合面（法向朝上）点权重 ×3；
                # 只在 t 较大（接近成形）时有意义，按 t² 加权
                x1 = (zt + (1 - t[:, None, None]) * v.float()) * st[1] + st[0]
                ng = 2048
                gi = torch.randint(0, bt["sdf_p"].shape[1], (len(x1), ng), device=dev)
                gp = torch.gather(bt["sdf_p"], 1, gi[..., None].expand(-1, -1, 3))
                gn = torch.gather(bt["sdf_n"], 1, gi[..., None].expand(-1, -1, 3))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f_ = vae.query(vae.lat(x1), gp).float()
                w_ = 1 + 2 * (gn[..., 1] > 0.6).float()
                lgeo = (((f_.abs().clamp(max=1.0)) * w_).sum(1) / w_.sum(1) * t ** 2).mean()
                loss = loss + GEO_W * lgeo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
            opt.step(); sch.step(); step += 1
            with torch.no_grad():
                dcy = min(a.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), dit.parameters()):
                    pe.lerp_(pm, 1 - dcy)
            if not math.isfinite(loss.item()):
                print(json.dumps({"epoch": ep, "it": it, "nan": True}), flush=True)
                raise SystemExit("NaN")
            agg += loss.item()
            if it % 200 == 0:
                print(json.dumps({"epoch": ep, "it": it, "fm": round(loss.item(), 4), "geo": round(float(lgeo), 4),
                                  "lr": round(sch.get_last_lr()[0], 7),
                                  "min": round((time.time() - t0) / 60, 1)}), flush=True)
        rec = {"epoch": ep, "fm": round(agg / len(dl), 4), "minutes": round((time.time() - t0) / 60, 1)}
        if vdl is not None and (ep % a.val_every == 0 or ep == a.epochs):
            rec.update(val_dit(ema, vae, st, vdl, dev))
            rec["baseline_voxel_cd"] = base
        print(json.dumps(rec), flush=True)
        score = rec.get("val_sample_cd", float("inf"))
        is_best = score < best
        best = min(best, score)
        sv.save({"arch": "crown_flow", "state": ema.state_dict(), "train_state": dit.state_dict(), "opt": opt.state_dict(),
                 "sched": sch.state_dict(), "step": step, "epoch": ep, "best": best, "val": rec, "vae": str(a.vae),
                 "lat_mu": st[0].cpu(), "lat_sd": st[1].cpu(), "baseline_cd": base, "multi_tooth": True, "voxc": N_VOXC},
                is_best, step)


# ------------------------------------------------------------------ 接进出冠流程（和体素模型同接口）
def load_flow(ck: dict, device="cuda"):
    import torch
    import torch.nn as nn

    vae = load_vae(ck["vae"], device)
    dit = build_dit().to(device)
    dit.load_state_dict(ck["state"])
    dit.eval()
    mu, sd = ck["lat_mu"].to(device), ck["lat_sd"].to(device)

    class FlowAsVoxel(nn.Module):
        """forward(x 体素输入) → (logit (1,4,G,G,G), sdf 网格)；refine_points 把表面体素投影到零等值面。"""

        def __init__(self):
            super().__init__()
            self.vae, self.dit, self.fdi_cls = vae, dit, fdi_to_class(16)

        def set_fdi(self, fdi):
            self.fdi_cls = fdi_to_class(fdi)

        def forward(self, x):
            rng = np.random.default_rng(0)
            cps, cts, cms = [], [], []
            for ch, n in ((0, N_PREP), (1, N_NB), (2, N_ANT)):
                ijk = (x[0, ch] > 0.5).nonzero().float().cpu().numpy()
                p, m = _pick(rng, (ijk + 0.5) * VOX - HALF, n)
                cps.append(p); cms.append(m); cts.append(np.full(n, ch))
            dev = x.device
            cp = torch.from_numpy(np.concatenate(cps))[None].to(dev)
            ct = torch.from_numpy(np.concatenate(cts)).long()[None].to(dev)
            cm = torch.from_numpy(np.concatenate(cms))[None].to(dev)
            g = torch.Generator(device=dev).manual_seed(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.dit.sample(cp, ct, cm, torch.tensor([self.fdi_cls], device=dev), 32, g).float() * sd + mu
            lat = self.vae.lat(z)
            prep_v = (x[0, 0] > 0.5).nonzero().float() * VOX + 0.5 * VOX - HALF
            pos, nrm, ijk = surface_points(self.vae, lat, prep=prep_v)
            self._proj = (pos, nrm)
            logit = torch.full((1, 4, GRID, GRID, GRID), -10.0, device=dev)
            logit[0, 0, ijk[:, 0], ijk[:, 1], ijk[:, 2]] = 10.0
            logit[0, 1:, ijk[:, 0], ijk[:, 1], ijk[:, 2]] = nrm.T
            return logit, None

        def refine_points(self, feat, logit, idx_list):
            pos, nrm = self._proj
            return [(pos, nrm)]

    return FlowAsVoxel().eval()


def main():
    ap = argparse.ArgumentParser(description="牙冠潜空间流匹配（长训版）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("vae", "dit"):
        t = sub.add_parser(name)
        t.add_argument("--cache", nargs="+", default=["data/vox_cache/train", "data/vox_cache_bite/train"])
        t.add_argument("--val", default="data/vox_cache/val")
        t.add_argument("--exclude", default="data/vox_lists/exclude_train.txt")
        t.add_argument("--out", required=True)
        t.add_argument("--epochs", type=int, default=200)
        t.add_argument("--batch-size", type=int, default=16)
        t.add_argument("--lr", type=float, default=2e-4)
        t.add_argument("--workers", type=int, default=8)
        t.add_argument("--max-val", type=int, default=32)
        t.add_argument("--snap-hours", type=float, default=6)
        t.add_argument("--resume", action="store_true")
        if name == "vae":
            t.add_argument("--kl", type=float, default=1e-4)
            t.add_argument("--init", default="", help="从这个形状编码器存档起步")
            t.add_argument("--freeze-enc", action="store_true", help="冻结编码器只练解码器（潜空间不变）")
        else:
            t.add_argument("--vae", required=True)
            t.add_argument("--ema", type=float, default=0.999)
            t.add_argument("--val-every", type=int, default=2)
            t.add_argument("--init", default="", help="从这个扩散模型存档起步（微调）")
    s = sub.add_parser("shell", help="算组织面边车缓存")
    s.add_argument("--cache", nargs="+", default=["data/vox_cache/train", "data/vox_cache/val", "data/vox_cache_bite/train",
                                                   "data/vox_cache_bite/val"])
    s.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.cmd == "shell":
        k, n = map(int, a.shard.split("/"))
        return build_shell(a.cache, shard=(k, n))
    {"vae": train_vae, "dit": train_dit}[a.cmd](a)


if __name__ == "__main__":
    main()
