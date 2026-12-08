"""牙冠功能评估：咬合接触、邻接接触、咬合面细节。和真牙冠逐点像不像不重要（咬合面风格很多种），
重要的是能不能用、细节够不够。真牙冠在同一例上的数值就是"正常范围"的参照。

12-08：逐点距离（倒角距离）会奖励磨平的"平均形状"——线上体素模型距离小，但细尖细沟磨钝了（细节锐利度只有真牙冠 0.88）；
扩散生成模型风格不同所以距离大，细节和接触却和真牙冠一致。所以主指标改成这里的功能指标。

所有坐标是缓存坐标减预备体中心（和 FlowDS 验证时一致），咬合方向 +y。

12-08 改：对颌接触改用俯视高度图（每一列 牙冠顶面 - 对颌底面 = 重叠，>0 穿进，<0 间隙）。
原来的最近点 + 法向判断在对颌窝沟（凹面）处法向会翻，把间隙当成穿透，面积虚高；邻牙仍用最近点。
seat()：咬合面整块沿 +y 平移到和对颌刚好接触（技工调咬合），颈部和边缘不动，咬合面形状不变。
"""
from __future__ import annotations

import numpy as np

from .voxel_crown import HALF, crop_center, nn_dist

TOUCH = 0.1   # mm，比这近算接触
CELL = 0.1    # mm，面积 / 高度图格子


def _gauss(x, sigma):
    import torch
    import torch.nn.functional as F

    k = int(sigma * 3) * 2 + 1
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    y = F.conv2d(F.pad(x[None, None], (k // 2,) * 4, mode="replicate"), g.view(1, 1, 1, k))
    return F.conv2d(y, g.view(1, 1, k, 1))[0, 0]


def normals_out(q, k=12, kc=256):
    """点云 PCA 法向，朝外（背离较大邻域的重心，重心在牙体里面）。"""
    import torch

    idx = torch.cat([torch.cdist(q[i:i + 2048], q).topk(min(kc, len(q)), largest=False).indices for i in range(0, len(q), 2048)])
    x = q[idx[:, :k]] - q[idx[:, :k]].mean(1, keepdim=True)
    n = torch.linalg.eigh(x.transpose(1, 2) @ x).eigenvectors[:, :, 0]
    return torch.where((((q - q[idx].mean(1)) * n).sum(1) < 0)[:, None], -n, n)


def context(f, dev="cuda"):
    """一例的对颌 / 邻牙点和朝外法向（预备体中心坐标）。"""
    import torch

    z = np.load(f)
    ct = z["ctx_type"].astype(np.int64)
    if ct.size and ct.max() >= 2 and not (ct == 0).any():
        ct = ct - 1
    c = crop_center(z["prep"])
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
    out = {}
    for k, t in (("ant", 1), ("nb", 0)):
        p = T(z["ctx"][ct == t] - c)
        out[k] = (p, normals_out(p)) if len(p) > 300 else (p, None)
    return out


def _area(p):
    from scipy import ndimage

    if len(p) == 0:
        return 0.0, 0
    ijk = np.floor(p / CELL).astype(np.int64); ijk -= ijk.min(0)
    g = np.zeros(ijk.max(0) + 1, bool); g[tuple(ijk.T)] = True
    _, n = ndimage.label(ndimage.binary_dilation(g, iterations=2), structure=np.ones((3, 3, 3)))
    return float(g.sum()) * CELL * CELL, int(n)


def contact(crown, other, on):
    """牙冠点到另一颗牙：接触面积 mm²、接触点数（连通块）、是否接触。离得近且在对方法线背面才算穿进去。"""
    if len(crown) == 0 or on is None:
        return None
    d2, j = nn_dist(crown.float(), other)
    d = d2.sqrt()
    dot = ((crown.float() - other[j]) * on[j]).sum(1)
    sd = d.where(~((dot < 0) & (d < 0.5) & (dot.abs() > 0.5 * d)), -d)
    a, n = _area(crown[sd < TOUCH].float().cpu().numpy())
    return {"touch": bool((sd < TOUCH).any()), "area": round(a, 2), "n": n, "gap": round(float(sd.min().clamp(min=0)), 3)}


HCELL = 0.15  # mm，对颌重叠高度图格子


def _hmap(p, mode):
    import torch

    G = int(round(2 * HALF / HCELL))
    u = ((p[:, 0] + HALF) / HCELL).long().clamp(0, G - 1)
    w = ((p[:, 2] + HALF) / HCELL).long().clamp(0, G - 1)
    return torch.full((G * G,), -1e9 if mode == "amax" else 1e9, device=p.device).scatter_reduce(
        0, u * G + w, p[:, 1].float(), mode).view(G, G)


def occlusion(crown, ant):
    """俯视高度图上和对颌的重叠：max = 最大重叠（99.5% 分位，mm，>0 穿进），area = 重叠 > -TOUCH 的面积 mm²。"""
    import torch

    if crown is None or len(crown) == 0 or len(ant) < 300:
        return None
    hc, ha = _hmap(crown, "amax"), _hmap(ant, "amin")
    m = (hc > -1e8) & (ha < 1e8)
    if m.sum() < 20:
        return None
    o = (hc - ha)[m]
    mx = float(torch.quantile(o, 0.995))
    return {"touch": mx > -TOUCH, "area": round(float((o > -TOUCH).sum()) * HCELL * HCELL, 2), "max": round(mx, 3)}


def seat(v, ant, target=0.0, rigid=2.5, ramp=2.5, smax=0.6):
    """咬合面整块沿 +y 平移，使和对颌的最大重叠 = target（mm）。顶部 rigid mm 刚性平移（咬合面形状不变），
    往下 ramp mm 平滑过渡到 0，颈部 / 边缘不动。返回 (新点, 平移量)。最多移 smax mm。"""
    import torch

    r = occlusion(v, ant)
    if r is None:
        return v, 0.0
    ytop = v[:, 1].max()
    t = ((v[:, 1] - (ytop - rigid - ramp)) / ramp).clamp(0, 1)
    w = t * t * (3 - 2 * t)
    s = 0.0
    for _ in range(3):
        q = v.clone(); q[:, 1] += s * w
        s = float(torch.tensor(s + target - occlusion(q, ant)["max"]).clamp(-smax, smax))
    q = v.clone(); q[:, 1] += s * w
    return q, s


def detail(p):
    """咬合面细节：俯视高度图去掉 1 mm 尺度形状后的起伏（mm）、窝沟深度（起伏 95-5% 分位）、细节锐利度（0.2 mm 尺度曲率）。"""
    import torch

    p = p.float()
    G = int(round(2 * HALF / CELL))
    u = ((p[:, 0] + HALF) / CELL).long().clamp(0, G - 1)
    w = ((p[:, 2] + HALF) / CELL).long().clamp(0, G - 1)
    h = torch.full((G * G,), -1e9, device=p.device).scatter_reduce(0, u * G + w, p[:, 1], "amax").view(G, G)
    m = (h > -1e8).float()
    W = _gauss(m, 1.0)
    hf = _gauss(torch.where(m > 0, h, torch.zeros_like(h)), 1.0) / W.clamp(min=1e-6)
    mf = W > 0.3
    if mf.sum() < 200:
        return None
    occ = _gauss((mf & (hf > hf[mf].max() - 2.5)).float(), 2.0) > 0.95  # 咬合面：最高点往下 2.5 mm，往里收一点
    if occ.sum() < 200:
        return None
    sm = lambda s: _gauss(hf * mf, s) / _gauss(mf.float(), s).clamp(min=1e-6)  # noqa: E731
    res = (hf - sm(10.0))[occ]
    hs = sm(2.0)
    lap = (hs[:-2, 1:-1] + hs[2:, 1:-1] + hs[1:-1, :-2] + hs[1:-1, 2:] - 4 * hs[1:-1, 1:-1]) / CELL ** 2
    q = torch.quantile(res, torch.tensor([0.05, 0.95], device=res.device))
    return {"relief": round(float(res.std()), 4), "depth": round(float(q[1] - q[0]), 4),
            "curv": round(float(lap.abs()[occ[1:-1, 1:-1]].mean()), 3)}


def evaluate(crown, ctx, y0):
    """一颗牙冠的全部功能指标。y0：邻接只看这个高度以上（颈部挨着牙龈 / 切割边，不算邻接）。"""
    if crown is None or len(crown) == 0:
        return None
    return {"ant": occlusion(crown, ctx["ant"][0]), "nb": contact(crown[crown[:, 1] > y0], *ctx["nb"]), "detail": detail(crown)}


def summarize(rows, key, ref="真牙冠"):
    """rows: [{名字: evaluate 结果}]；返回 key 这一种牙冠的汇总（细节对真牙冠的比值中位、咬到对颌 / 邻牙的比例、接触面积中位）。"""
    rat = {k: [] for k in ("curv", "relief", "depth")}
    ant_t, nb_t, ant_a, ant_a_ref, ant_mx = [], [], [], [], []
    for r in rows:
        a, g = r.get(key), r.get(ref)
        if not a or not g:
            continue
        if a["detail"] and g["detail"]:
            for k in rat:
                rat[k].append(a["detail"][k] / max(g["detail"][k], 1e-6))
        if a["ant"] and g["ant"]:
            ant_t.append(a["ant"]["touch"]); ant_a.append(a["ant"]["area"]); ant_a_ref.append(g["ant"]["area"]); ant_mx.append(a["ant"]["max"])
        if a["nb"]:
            nb_t.append(a["nb"]["touch"])
    med = lambda x: round(float(np.median(x)), 3) if len(x) else None  # noqa: E731
    return {"n": len(rows), "curv_ratio": med(rat["curv"]), "relief_ratio": med(rat["relief"]), "depth_ratio": med(rat["depth"]),
            "ant_touch": round(float(np.mean(ant_t)), 3) if ant_t else None, "ant_area": med(ant_a), "ant_area_ref": med(ant_a_ref),
            "ant_max": med(ant_mx), "nb_touch": round(float(np.mean(nb_t)), 3) if nb_t else None}
