"""形状编码器效果图：验证牙冠 → 编码再解码 → 和真牙冠并排（咬合面 / 两个侧面 + 误差着色 + 两个剖面），
同时导出 3D 数据给网页查看器（<out 去掉 .png>_3d/）。

每次出图的牙冠分三组：
  固定对照 4 颗（每次都一样，看同一颗牙随训练怎么变）
  本次随机 4 颗（按轮数换：2 颗天然牙 + 2 颗不同牙位的咬合数据）
  当前最差 2 颗（在固定的 64 颗筛查池里按误差挑最大的；池的中位数 / 90% 分位也写进标题）

    PYTHONPATH=ml CROWN_FLOW_REP=shell python scripts/gpu/prep_tools/vae_vis.py <ckpt> <out.png> [--thumb thumb.png]
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dental_ai.generation import crown_flow as cf  # noqa: E402
from dental_ai.generation.voxel_crown import crop_center, nn_dist  # noqa: E402

R = Path.home() / "zyt/dental_3d_ai"
NAT, BITE = "data/vox_cache/val", "data/vox_cache_bite/val"
CASES = [(NAT, 0, "天然牙 A"), (NAT, 333, "天然牙 B"), (NAT, 666, "天然牙 C"), (BITE, 0, "咬合数据 D")]
VIEWS = [("咬合面", (0, 2), 1), ("侧面 1", (0, 1), 2), ("侧面 2", (2, 1), 0)]  # (名字, 投影两轴, 视线轴)；y 轴朝咬合面
RES = 360
LIM = 7.5  # mm，画面半宽
ERR_MAX = 0.4  # mm，误差色标上限
VIEWER = Path(__file__).with_name("vae_viewer3d.html")

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _gauss(x, sigma):
    """(H,W) 或 (C,H,W) 高斯模糊。"""
    import torch.nn.functional as F

    k = int(sigma * 3) * 2 + 1
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    y = x[None] if x.dim() == 3 else x[None, None]
    c = y.shape[1]
    y = F.conv2d(F.pad(y, (k // 2,) * 4, mode="replicate"), g.view(1, 1, 1, k).expand(c, 1, 1, k), groups=c)
    y = F.conv2d(y, g.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)
    return y[0] if x.dim() == 3 else y[0, 0]


def splat(p, n, axes, depth_ax, color=None, r=4, sigma=1.8):
    """正交投影渲染：点 → z-buffer 深度图 → 轻微平滑（约 0.06 mm）→ 由深度求法向 → 漫反射 + 一点高光。
    比逐点法向着色干净，几何细节（沟、尖）保留。p (N,3) torch；返回 (RES,RES,3)。"""
    dev = p.device
    px = 2 * LIM / (RES - 1)
    u = ((p[:, axes[0]] + LIM) / px).round().long()
    v = ((p[:, axes[1]] + LIM) / px).round().long()
    d = p[:, depth_ax].float()  # 越大越靠近观察者
    off = [(du, dv) for du in range(-r, r + 1) for dv in range(-r, r + 1) if du * du + dv * dv <= r * r + 1]
    U = torch.cat([u + du for du, _ in off]); V = torch.cat([v + dv for _, dv in off])
    D = d.repeat(len(off))
    C = color.repeat(len(off), 1) if color is not None else None
    ok = (U >= 0) & (U < RES) & (V >= 0) & (V < RES)
    pix, D = (V * RES + U)[ok], D[ok]
    best = torch.full((RES * RES,), -1e9, device=dev).scatter_reduce(0, pix, D, "amax")
    mask = (best > -1e8).float().reshape(RES, RES)
    dep = torch.where(best > -1e8, best, torch.zeros_like(best)).reshape(RES, RES)
    W = _gauss(mask, sigma)
    ds = _gauss(dep * mask, sigma) / W.clamp(min=1e-6)
    m2 = W > 0.45
    gv, gu = torch.gradient(ds)  # 行 = v，列 = u
    nrm = torch.stack([-gu / px, -gv / px, torch.ones_like(ds)], -1)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True)
    L = torch.tensor([-0.35, 0.45, 1.0], device=dev); L = L / L.norm()
    H = L + torch.tensor([0.0, 0.0, 1.0], device=dev); H = H / H.norm()
    diff = (nrm @ L).clamp(min=0)
    spec = (nrm @ H).clamp(min=0) ** 40
    if C is not None:
        C = C[ok]
        win = D >= best[pix] - 1e-6
        cimg = torch.zeros(RES * RES, 3, device=dev)
        cimg[pix[win]] = C[win]
        cimg = cimg.reshape(RES, RES, 3).permute(2, 0, 1)
        base = (_gauss(cimg * mask, sigma) / W.clamp(min=1e-6)).permute(1, 2, 0)
    else:
        base = torch.tensor([0.90, 0.87, 0.80], device=dev).expand(RES, RES, 3)
    rgb = (base * (0.2 + 0.72 * diff[..., None]) + 0.22 * spec[..., None]).clamp(0, 1)
    img = torch.where(m2[..., None], rgb, torch.ones_like(rgb))
    return img.flip(0).cpu().numpy()


def section(ax, gt, rec, axis, other):
    """剖面：axis 方向 |坐标|<0.12 mm 的薄片，真值黑、重建红。"""
    for P, c, s in ((gt, "k", 1.2), (rec, "#d0402b", 0.8)):
        m = P[:, axis].abs() < 0.12
        q = P[m].cpu().numpy()
        ax.scatter(q[:, other[0]], q[:, other[1]], s=s, c=c, linewidths=0)
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def _excluded():
    p = R / "data/vox_lists/exclude_train.txt"
    return set(p.read_text(encoding="utf-8").split()) if p.exists() else set()


EXCL = _excluded()


def files_of(d):
    """和训练一样跳过排除名单里的样本（如真牙冠混进邻牙的咬合数据）。"""
    return sorted(f for f in (R / d).glob("*.npz") if f.stem not in EXCL)


def tooth_kind(f):
    """咬合数据有牙位号：磨牙 / 前磨牙 / 前牙；天然牙数据没有牙位号。"""
    try:
        u = int(np.load(f)["fdi"]) % 10
    except Exception:
        return None
    return "磨牙" if u >= 6 else ("前磨牙" if u >= 4 else "前牙")


def recon(vae, f, dev, iters, keep_tol, full=True):
    """一例：编码 → 解码 → 提面去组织面；返回 dict（full=False 只算误差，给筛查池用）。"""
    b = cf.FlowDS([f], False)[0]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lat = vae.lat(vae.encode(b["enc_p"][None].to(dev), b["enc_n"][None].to(dev))[0])
    prep = b["prep_s"].to(dev).float()
    v, nrm, _ = cf.surface_points(vae, lat, prep=prep, iters=iters, keep_tol=keep_tol)
    z = np.load(f)  # 真牙冠用全部点画，验证时中心不抖动，和 FlowDS 同坐标
    cr = z["crown"].astype(np.float32)
    cr = np.c_[cr[:, :3] - crop_center(z["prep"]), cr[:, 3:6]]
    cr = cr[(np.abs(cr[:, :3]) < cf.HALF - 0.2).all(1)]
    gt = torch.tensor(cr, dtype=torch.float32, device=dev)
    v = v.float(); nrm = nrm.float()
    cd = cf.chamfer(v, gt[:, :3]) if len(v) else float("nan")
    out = {"cd": cd}
    if full:
        out.update(gt=gt, v=v, nrm=nrm, prep=prep,
                   err=nn_dist(v, gt[:, :3])[0].sqrt() if len(v) else torch.zeros(0, device=dev),
                   gerr=nn_dist(gt[:, :3], v)[0].sqrt() if len(v) else torch.full((len(gt),), 9.0, device=dev))
    return out


def pick_cases(epoch):
    """固定 4 + 随机 4（按轮数换）；返回 [(组, 文件, 名字)] 和筛查池文件。"""
    nat, bite = files_of(NAT), files_of(BITE)
    fixed = [(d, files_of(d)[min(i, len(files_of(d)) - 1)], n) for d, i, n in CASES if files_of(d)]
    used = {f for _, f, _ in fixed}
    out = [("固定对照", f, n) for _, f, n in fixed]
    rng = np.random.default_rng(int(epoch) if str(epoch).isdigit() else 0)
    cand = [f for f in nat if f not in used]
    for j, k in enumerate(rng.choice(len(cand), size=min(2, len(cand)), replace=False)):
        out.append(("本次随机", cand[k], f"天然牙 {cand[k].stem}"))
    kinds = {}
    for f in bite:
        if f not in used:
            kinds.setdefault(tooth_kind(f), []).append(f)
    ks = [k for k in kinds if kinds[k]]
    for k in rng.permutation(ks)[:2]:
        f = kinds[k][rng.integers(len(kinds[k]))]
        out.append(("本次随机", f, f"咬合数据 {k} {f.stem}"))
    prng = np.random.default_rng(12345)  # 筛查池固定，不同轮之间可比
    pn = [nat[i] for i in prng.choice(len(nat), size=min(48, len(nat)), replace=False)]
    pb = [bite[i] for i in prng.choice(len(bite), size=min(16, len(bite)), replace=False)]
    return out, [f for f in pn + pb if f not in used]


def q16(p):
    return np.clip(np.round(p * 2000), -32767, 32767).astype(np.int16)  # 0.5 µm 一格


def q8(n):
    return np.clip(np.round(n * 127), -127, 127).astype(np.int8)


RAD_Q = 0.004  # mm，点半径量化一格


def radii(p):
    """每个点的覆盖半径（第 6 近邻距离，mm）→ uint8：查看器按它画每个点多大，稀的地方（侧壁）点大、密的地方点小，不漏缝也不糊细节。"""
    p = torch.as_tensor(p, dtype=torch.float32, device="cuda")
    d = torch.cat([torch.cdist(p[i:i + 4096], p).topk(7, largest=False).values[:, 6] for i in range(0, len(p), 4096)])
    return np.clip(np.round(d.cpu().numpy() / RAD_Q), 1, 255).astype(np.uint8)


def export3d(wd: Path, idx, group, name, r):
    """一例 → 二进制：真牙冠 / 重建 / 预备体，各自 [点 int16×3][法向 int8×3][误差 uint8][半径 uint8]。"""
    parts = {}
    gt, v = r["gt"].cpu().numpy(), r["v"].cpu().numpy()
    for key, P, N, E in (("gt", gt[:, :3], gt[:, 3:6], r["gerr"].cpu().numpy()),
                         ("rec", v, r["nrm"].cpu().numpy(), r["err"].cpu().numpy())):
        e8 = np.clip(np.round(E / ERR_MAX * 255), 0, 255).astype(np.uint8)
        (wd / f"{idx}_{key}.bin").write_bytes(q16(P).tobytes() + q8(N).tobytes() + e8.tobytes() + radii(P).tobytes())
        parts[key] = len(P)
    try:
        prep = r["prep"]
        pn = cf.prep_normals(prep).cpu().numpy() if hasattr(cf, "prep_normals") else np.zeros((len(prep), 3))
        pp = prep.cpu().numpy()
        (wd / f"{idx}_prep.bin").write_bytes(q16(pp).tobytes() + q8(pn).tobytes() + np.zeros(len(pp), np.uint8).tobytes()
                                             + radii(pp).tobytes())
        parts["prep"] = len(pp)
    except Exception as e:  # 预备体只是参考，出错不影响主图
        print("prep export failed", e)
    p90 = float(torch.quantile(r["err"], 0.9)) if len(r["err"]) else None
    hole = float((r["gerr"] > 0.3).float().mean())
    return {"i": idx, "group": group, "name": name, "cd": round(r["cd"], 4), "p90": p90 and round(p90, 3),
            "hole": round(hole, 4), "n": parts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--thumb", default="")
    ap.add_argument("--iters", type=int, default=None, help="提面时把点往零面上拉的次数（默认用 crown_flow.PROJ_ITERS）")
    ap.add_argument("--keep-tol", type=float, default=0.05)
    ap.add_argument("--no-pool", action="store_true", help="不跑筛查池（快）")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ep = ck.get("epoch", "?")
    del ck
    vae = cf.load_vae(a.ckpt, dev)
    cases, pool = pick_cases(ep)

    pool_cd = []
    if not a.no_pool:
        for f in pool:
            try:
                pool_cd.append((recon(vae, f, dev, a.iters, a.keep_tol, full=False)["cd"], f))
            except Exception as e:
                print("pool fail", f.name, e)
        ok = sorted([x for x in pool_cd if x[0] == x[0]], key=lambda x: -x[0])
        for cd, f in ok[:2]:
            cases.append(("当前最差", f, f"{'咬合数据' if 'bite' in str(f) else '天然牙'} {f.stem}"))

    rows = []
    for g, f, name in cases:
        try:
            rows.append((g, name, recon(vae, f, dev, a.iters, a.keep_tol)))
        except Exception as e:
            print("case fail", name, e)

    # ---- 3D 数据 ----
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wd = out.with_name(out.stem + "_3d")
    wd.mkdir(exist_ok=True)
    meta = [export3d(wd, i, g, n, r) for i, (g, n, r) in enumerate(rows) if len(r["v"])]
    pc = np.array([x[0] for x in pool_cd if x[0] == x[0]])
    pool_stat = {"n": len(pc), "median": round(float(np.median(pc)), 4), "p90": round(float(np.quantile(pc, 0.9)), 4)} if len(pc) else None
    (wd / "cases.json").write_text(json.dumps({"epoch": ep, "err_max": ERR_MAX, "rad_q": RAD_Q, "pool": pool_stat, "cases": meta},
                                              ensure_ascii=False))
    if VIEWER.exists():
        shutil.copy(VIEWER, out.parent / "viewer3d.html")

    # ---- 图 ----
    nr = len(rows)
    cols = ["真牙冠 · 咬合面", "重建 · 咬合面", "真牙冠 · 侧面", "重建 · 侧面", "真牙冠 · 另一侧面", "重建 · 另一侧面",
            "误差（咬合面）", "纵剖面 1", "纵剖面 2"]
    fig, axs = plt.subplots(nr, len(cols), figsize=(2.6 * len(cols), 2.75 * nr), squeeze=False)
    cmap = plt.get_cmap("RdYlGn_r")
    for r, (g, name, d) in enumerate(rows):
        gt, v, nrm, err, cd = d["gt"], d["v"], d["nrm"], d["err"], d["cd"]
        gp, gn = gt[:, :3], gt[:, 3:6]
        imgs = [splat(gp, gn, *VIEWS[0][1:]), splat(v, nrm, *VIEWS[0][1:]) if len(v) else None,
                splat(gp, gn, *VIEWS[1][1:]), splat(v, nrm, *VIEWS[1][1:]) if len(v) else None,
                splat(gp, gn, *VIEWS[2][1:]), splat(v, nrm, *VIEWS[2][1:]) if len(v) else None]
        if len(v):
            ec = torch.tensor(cmap((err.clamp(max=ERR_MAX) / ERR_MAX).cpu().numpy())[:, :3], dtype=torch.float32, device=v.device)
            imgs.append(splat(v, nrm, *VIEWS[0][1:], color=ec))
        else:
            imgs.append(None)
        for c, im in enumerate(imgs):
            ax = axs[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            if im is None:
                ax.text(0.5, 0.5, "没提出表面", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(im, extent=[-LIM, LIM, -LIM, LIM])
        section(axs[r, 7], gp, v, 0, (2, 1))
        section(axs[r, 8], gp, v, 2, (0, 1))
        p90 = float(torch.quantile(err, 0.9)) if len(err) else float("nan")
        axs[r, 0].set_ylabel(f"【{g}】\n{name}\n误差 {cd:.3f} mm\n90% 点 < {p90:.2f} mm", fontsize=9)
    for c, t in enumerate(cols):
        axs[0, c].set_title(t, fontsize=9)
    ps = f" · 筛查池 {pool_stat['n']} 颗：中位 {pool_stat['median']:.3f} / 90% 分位 {pool_stat['p90']:.3f} mm" if pool_stat else ""
    fig.suptitle(f"形状编码器 第 {ep} 轮 · 重建 vs 真牙冠{ps}\n（误差色：绿 0 → 红 ≥{ERR_MAX} mm；剖面：黑 真值 / 红 重建）", fontsize=11, y=0.998)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.75 / (2.75 * nr)))  # 顶上留 0.75 英寸给标题，不压列名
    plt.savefig(a.out, dpi=150)
    plt.close(fig)
    if a.thumb and rows and len(rows[0][2]["v"]):
        d = rows[0][2]
        fig, ax = plt.subplots(1, 2, figsize=(3.6, 1.9))
        ax[0].imshow(splat(d["v"], d["nrm"], *VIEWS[0][1:])); ax[0].set_title(f"第 {ep} 轮", fontsize=9)
        section(ax[1], d["gt"][:, :3], d["v"], 0, (2, 1)); ax[1].set_title(f"{d['cd']:.3f} mm", fontsize=9)
        ax[0].set_xticks([]); ax[0].set_yticks([])
        plt.tight_layout(); plt.savefig(a.thumb, dpi=80); plt.close(fig)
    print(json.dumps({"epoch": ep, "cases": [[m["group"], m["name"], m["cd"]] for m in meta], "pool": pool_stat},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
