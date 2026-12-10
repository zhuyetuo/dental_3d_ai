"""导出网页服务用的扩散生成模型精简权重：只留 DiT 权重 + 潜变量归一化 + 解码器（不要优化器状态，1.2 GB → 几百 MB）。
    python flow_export.py models/generation/crown_flow_ft.pt models/generation/crown_flow_serve.pt"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
vae = torch.load(ck["vae"], map_location="cpu", weights_only=False)
out = {"state": ck["state"], "lat_mu": ck["lat_mu"], "lat_sd": ck["lat_sd"], "epoch": ck.get("epoch"),
       "vae": {k: vae[k] for k in ("state", "qpe") if k in vae}, "src": src, "vae_src": ck["vae"]}
torch.save(out, dst)
print(dst, "epoch", out["epoch"])
