"""预备体牙冠外表面：扩散生成模型（crown_flow，形状编码器 + DiT）出外表面点，调咬合（刚好接触对颌），
再走体素路同一套网格流程（形状模型网格贴到这些点上 → 泊松表面），颈缘 / 封底 / 可打印检查都不变。

和体素路的区别：
- 点来自扩散生成（咬合面细节和真牙冠一致，体素模型会把细尖细沟磨平，细节锐利度 0.88）；
- 生成后调咬合（crown_eval.seat：咬合面顶部 2.5 mm 整块沿咬合方向平移到和对颌最大重叠 = FLOW_SEAT，默认 0）；
- 泊松表面不借技师咬合面库、不加深窝沟（细节已经在点里，再借会把生成的咬合面换掉）。
覆盖的牙位：训练数据里有的后牙（14–17 / 24–27 / 34–37 / 44–47）；其他牙位、出错时交给 base（原来的体素路 / 生成器）。

环境变量：PREP_FLOW_MODEL（服务用的精简权重，scripts/gpu/prep_tools/flow_export.py 导出）、FLOW_SEAT（mm，off 关调咬合）、
FLOW_STEPS（采样步数，默认 32）、FLOW_GUIDE（默认 1 = 不引导，12-08 扫过：引导不增加细节）。
FLOW_NSAMP（每颗牙采样几次，默认 1；>1 时挑和其他样本平均距离最小的那颗 = 中位样本，压掉单次采样的随机偏差）。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .voxel_crown import VoxelRefinedGenerator, poisson_project


class FlowRefinedGenerator(VoxelRefinedGenerator):
    name = "learned+flow"
    TAG = "flow"
    TEETH = VoxelRefinedGenerator.POSTERIOR_TEETH
    SIZE_MAX, SIZE_MIN = 1.45, 0.75  # 和形状模型牙冠的尺度比，超出算生成坏了

    def __init__(self, base, shape, model_path, iters: int = 150, lap: float = 0.5, init: str = "shape"):
        self.base, self.shape, self.model_path = base, shape, Path(model_path)
        self.iters, self.lap, self.init = iters, lap, init
        self._model = None
        self._teeth = self.TEETH
        s = os.environ.get("FLOW_SEAT", "0")
        self.seat = None if s.lower() in ("off", "none", "") else float(s)
        self.steps = int(os.environ.get("FLOW_STEPS", "32"))
        self.guide = float(os.environ.get("FLOW_GUIDE", "1"))
        self.nsamp = max(1, int(os.environ.get("FLOW_NSAMP", "1")))

    def _load(self):
        if self._model is None:
            import torch

            from . import crown_flow as cf

            ck = torch.load(self.model_path, map_location="cpu", weights_only=False)
            dit = cf.build_dit().to("cuda")
            dit.load_state_dict(ck["state"])
            dit.eval()
            vae = cf.load_vae(ck["vae"], "cuda")  # 精简权重里直接带解码器（dict），也可以是路径
            self._model = (dit, vae, ck["lat_mu"].to("cuda"), ck["lat_sd"].to("cuda"))
            del ck
        return self._model

    def _predict(self, pp, c, nb, ant, target, tooth):
        """数据坐标的预备体 / 邻牙 / 对颌点 → 扩散生成的外表面点和外法向（数据坐标）。输入整理和 FlowDS 验证时一样。"""
        import torch

        from . import crown_flow as cf
        from .crown_eval import seat

        dit, vae, mu, sd = self._load()
        rng = np.random.default_rng(0)
        inbox = lambda a: a[(np.abs(a) < cf.HALF).all(1)] if len(a) else np.zeros((0, 3))  # noqa: E731
        P, pm = cf._pick(rng, cf._quant(inbox(pp - c)), cf.N_PREP)
        Nb, nm = cf._pick(rng, cf._quant(inbox(nb - c)), cf.N_NB)
        An, am = cf._pick(rng, cf._quant(inbox(ant - c)), cf.N_ANT)
        ps = inbox(pp - c)
        ps = ps[rng.choice(len(ps), cf.N_PREP_S, replace=len(ps) < cf.N_PREP_S)]
        dev = "cuda"
        T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
        cp = T(np.concatenate([P, Nb, An]))[None]
        ct = T(np.concatenate([np.zeros(cf.N_PREP), np.ones(cf.N_NB), np.full(cf.N_ANT, 2)]), torch.long)[None]
        cm = T(np.concatenate([pm, nm, am]), torch.bool)[None]
        fdi = torch.tensor([cf.fdi_to_class(target.fdi)], device=dev)
        g = torch.Generator(device=dev).manual_seed(0)
        k = self.nsamp
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = dit.sample(cp.expand(k, -1, -1), ct.expand(k, -1), cm.expand(k, -1), fdi.expand(k), self.steps, g,
                           guide=self.guide).float() * sd + mu
            lat = vae.lat(z)
        cands = []
        for i in range(k):
            vi, ni, _ = cf.surface_points(vae, lat[i:i + 1], prep=T(ps))
            if len(vi) >= 2000:
                cands.append((vi.float(), ni.float()))
        if not cands:
            raise ValueError("扩散生成的表面点太少")
        pick = 0
        if len(cands) > 1:  # 中位样本：到其他样本的对称倒角距离之和最小
            sub = [c_[0][torch.randperm(len(c_[0]), generator=torch.Generator().manual_seed(1))[:4000].to(dev)] for c_ in cands]
            D = torch.zeros(len(sub), len(sub), device=dev)
            for i in range(len(sub)):
                for j in range(i + 1, len(sub)):
                    d = torch.cdist(sub[i], sub[j])
                    D[i, j] = D[j, i] = 0.5 * (d.min(1).values.mean() + d.min(0).values.mean())
            pick = int(D.sum(1).argmin())
            tooth.info["flow_nsamp"] = len(cands)
            tooth.info["flow_spread_mm"] = round(float(D.sum() / (len(sub) * (len(sub) - 1))), 3)
        v, n = cands[pick]
        if len(v) < 2000:
            raise ValueError(f"扩散生成的表面点太少（{len(v)}）")
        # 生成坏了（偶尔出一大团，评分卡 F2048 14 号）：点的三个主方向尺度和形状模型的牙冠比，正常 0.97–1.28，超出就退回体素路
        import trimesh

        sh = trimesh.sample.sample_surface(tooth.crown, 20000, seed=0)[0]
        spread = lambda x: np.sqrt(np.sort(np.linalg.eigvalsh(np.cov((x - x.mean(0)).T))))  # noqa: E731
        r = spread(v.float().cpu().numpy()) / spread(np.asarray(sh))
        tooth.info["flow_size_ratio"] = [round(float(x), 3) for x in r]
        if r.max() > self.SIZE_MAX or r.min() < self.SIZE_MIN:
            raise ValueError(f"扩散生成的牙冠大小不对（和形状模型比 {r.min():.2f}–{r.max():.2f}）")
        s = 0.0
        self._raw_pts = v.cpu().numpy() + c
        if self.seat is not None and len(ant) >= 300:
            v, s = seat(v, T(ant - c), self.seat)
        tooth.info["flow_seat_mm"] = round(float(s), 3)
        tooth.info["flow_steps"] = self.steps
        return v.cpu().numpy() + c, n.cpu().numpy()

    def _surface(self, verts, faces, p, pn, target):
        v, f = poisson_project(verts, faces, p, pn, groove=0.0)
        return v, f, {"occl_library": "flow_skip"}
