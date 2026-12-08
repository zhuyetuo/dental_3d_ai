"""绾夸笂浣撶礌妯″瀷鐨勯娴嬬粨鏋滅紦瀛橈紙缁欐墿鏁ｇ敓鎴愭ā鍨嬪綋鏉′欢鐢級銆?
姣忎緥涓€涓?.npy锛坒loat16锛孨脳6锛氱偣 + 娉曞悜锛屽師濮嬪潗鏍?= 缂撳瓨鍧愭爣锛屾病鍑忛澶囦綋涓績锛夛紝宸叉湁鐨勮烦杩囥€?鍚屾椂璁颁笅姣忎緥浣撶礌妯″瀷瀵圭湡鐗欏啝鐨勮窛绂伙紝鐪嬭缁冮泦涓婃槸涓嶆槸鏄庢樉姣旈獙璇侀泦鍑嗭紙浣撶礌妯″瀷鍦ㄨ缁冮泦涓婄粌杩?鈫?鏉′欢鈥滄硠棰樷€濓級銆?鐢ㄦ硶锛歅YTHONPATH=ml python scripts/gpu/prep_tools/vox_pred_cache.py data/vox_cache/train data/vox_cache/val ...
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dental_ai.generation import crown_flow as cf
from dental_ai.generation import voxel_crown as vc
from dental_ai.generation.voxel_crown import nn_dist

N_KEEP = 4096
dev = "cuda"
model = vc.load(Path("models/generation/voxel_crown_multi.pt"), dev)


def collate(items):
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


for d in sys.argv[1:]:
    files = [f for f in sorted(Path(d).glob("*.npz")) if not cf.vox_pred_path(f).exists()]
    print(json.dumps({"dir": d, "todo": len(files)}), flush=True)
    if not files:
        continue
    ds = vc.VoxDataset(files, False)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=16, collate_fn=collate)
    cds, t0, k = [], time.time(), 0
    g = torch.Generator(device=dev).manual_seed(0)
    for bt in dl:
        x = vc.make_inputs(bt, dev)
        for b, (p, n) in enumerate(vc.predict_points(model, x)):
            f = files[k]; k += 1
            p, n = p.float(), n.float()
            if len(p):
                t = bt["crown"][b].to(dev)
                a = p[torch.randperm(len(p), device=dev, generator=g)[:10000]]
                cds.append(float((nn_dist(a, t)[0].sqrt().mean() + nn_dist(t, a)[0].sqrt().mean()) / 2))
                if len(p) > N_KEEP:
                    i = torch.randperm(len(p), device=dev, generator=g)[:N_KEEP]
                    p, n = p[i], n[i]
            c = bt["center"][b].to(dev)
            out = cf.vox_pred_path(f)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, torch.cat([p + c, n], 1).cpu().numpy().astype(np.float16))
        if k % 800 < 8:
            print(json.dumps({"dir": d, "done": k, "min": round((time.time() - t0) / 60, 1),
                              "cd_median": round(float(np.median(cds)), 4)}), flush=True)
    print(json.dumps({"dir": d, "done": k, "cd_median": round(float(np.median(cds)), 4),
                      "cd_mean": round(float(np.mean(cds)), 4)}), flush=True)
