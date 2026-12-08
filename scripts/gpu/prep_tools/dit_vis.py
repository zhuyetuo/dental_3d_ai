"""扩散生成模型效果图：只给预备体 + 邻牙 + 对颌 → 生成牙冠，和真牙冠、线上体素模型并排。
病例选法、渲染、3D 导出都复用 vae_vis（固定对照 4 + 本次随机 4 + 当前最差 2）。

    PYTHONPATH=ml CROWN_FLOW_REP=shell python scripts/gpu/prep_tools/dit_vis.py <dit ckpt> <out.png> [--thumb t.png] [--vae 解码器]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import vae_vis as vv  # noqa: E402
from dental_ai.generation import crown_eval as ce  # noqa: E402
from dental_ai.generation import crown_flow as cf  # noqa: E402
from dental_ai.generation import voxel_crown as vc  # noqa: E402
from dental_ai.generation.voxel_crown import crop_center, nn_dist  # noqa: E402


def gt_of(f, dev):
    z = np.load(f)
    cr = z["crown"].astype(np.float32)
    cr = np.c_[cr[:, :3] - crop_center(z["prep"]), cr[:, 3:6]]
    cr = cr[(np.abs(cr[:, :3]) < cf.HALF - 0.2).all(1)]
    return torch.tensor(cr, dtype=torch.float32, device=dev)


# 调咬合目标：和对颌的最大重叠（mm）。0 = 刚好接触；CROWN_SEAT=off 关掉（看模型原始输出）
_seat = os.environ.get("CROWN_SEAT", "0")
SEAT = None if _seat.lower() in ("off", "none", "") else float(_seat)


def gen(dit, vae, st, f, dev, full=True):
    b = cf.FlowDS([f], False)[0]
    g = torch.Generator(device=dev).manual_seed(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = dit.sample(b["ctx"][None].to(dev), b["ctx_t"][None].to(dev), b["ctx_m"][None].to(dev),
                       b["fdi"][None].to(dev), 32, g).float() * st[1] + st[0]
        lat = vae.lat(z)
    prep = b["prep_s"].to(dev).float()
    v, nrm, _ = cf.surface_points(vae, lat, prep=prep)
    v, nrm = v.float(), nrm.float()
    s = 0.0
    if SEAT is not None and len(v):  # 调咬合：咬合面整块平移到和对颌刚好接触（颈部 / 边缘不动）
        ant = ce.context(f, dev)["ant"][0]
        if len(ant) >= 300:
            v, s = ce.seat(v, ant, SEAT)
    gt = gt_of(f, dev)
    cd = cf.chamfer(v, gt[:, :3]) if len(v) else float("nan")
    out = {"cd": cd, "v": v, "gt": gt, "seat": s}
    if full:
        out.update(gt=gt, v=v, nrm=nrm, prep=prep,
                   err=nn_dist(v, gt[:, :3])[0].sqrt() if len(v) else torch.zeros(0, device=dev),
                   gerr=nn_dist(gt[:, :3], v)[0].sqrt() if len(v) else torch.full((len(gt),), 9.0, device=dev))
    return out


def voxel(m, f, dev, gt):
    try:
        bt = {k: v[None] for k, v in vc.VoxDataset([f], False)[0].items()}
        p, n = vc.predict_points(m, vc.make_inputs(bt, dev))[0]
        p, n = p.float(), torch.nn.functional.normalize(n.float(), dim=1)
        return p, n, cf.chamfer(p, gt[:, :3])
    except Exception as e:  # noqa: BLE001  对照失败不影响主图
        print("voxel fail", f.name, e)
        z = torch.zeros(0, 3, device=dev)
        return z, z, float("nan")


EVAL_CACHE = vv.R / "runs/watch/_eval_cache"
EVAL_VER = "v2"  # v2：对颌接触改成俯视高度图重叠


def ref_eval(f, gt, vm, dev, ctx, y0):
    """真牙冠和体素模型的功能指标（和扩散模型无关）→ 按文件内容缓存到磁盘，每次出图不用重算。"""
    st = Path(f).stat()
    p = EVAL_CACHE / f"{EVAL_VER}_{Path(f).parent.parent.name}_{Path(f).parent.name}_{Path(f).stem}_{st.st_size}_{int(st.st_mtime)}.json"
    if p.exists():
        return json.loads(p.read_text())
    vx = voxel(vm, f, dev, gt)[0]
    r = {"真牙冠": ce.evaluate(gt[:, :3], ctx, y0), "体素": ce.evaluate(vx, ctx, y0) if len(vx) else None}
    EVAL_CACHE.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, ensure_ascii=False))
    return r


def func_line(func):
    """图标题里的一行功能指标。"""
    a = func.get("全部") or {}
    g, x = a.get("生成") or {}, a.get("体素") or {}
    if not g.get("curv_ratio"):
        return ""
    pc = lambda v: f"{v:.0%}" if v is not None else "—"  # noqa: E731
    b = (func.get("咬合数据") or {}).get("生成") or {}
    sl = "已调咬合（刚好接触对颌）" if SEAT == 0 else (f"已调咬合（重叠 {SEAT:+.2f} mm）" if SEAT is not None else "未调咬合")
    ba = f" · 咬合数据对颌接触面积 生成 {b['ant_area']:.1f} / 真牙冠 {b['ant_area_ref']:.1f} mm²" if b.get("ant_area") is not None else ""
    return (f"功能指标（筛查池，真牙冠 = 1）：细节锐利度 生成 {g['curv_ratio']:.2f} / 体素 {x.get('curv_ratio') or 0:.2f} · "
            f"起伏 生成 {g['relief_ratio']:.2f} · {sl} 咬到对颌 {pc(g['ant_touch'])}{ba} · 邻接 {pc(g['nb_touch'])}")


def section3(ax, gt, a, b, axis, other, ant=None):
    for P, c, s in ((ant if ant is not None else gt[:0], "#9a9a9a", 0.8), (gt, "k", 1.2), (b, "#3b6fd1", 0.6), (a, "#d0402b", 0.8)):
        if len(P):
            q = P[P[:, axis].abs() < 0.12].cpu().numpy()
            ax.scatter(q[:, other[0]], q[:, other[1]], s=s, c=c, linewidths=0)
    ax.set_xlim(-vv.LIM, vv.LIM); ax.set_ylim(-vv.LIM, vv.LIM); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--thumb", default="")
    ap.add_argument("--vae", default=os.environ.get("DIT_VIS_VAE", ""), help="换解码器（编码器相同才有意义）")
    ap.add_argument("--no-pool", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ep = ck.get("epoch", "?")
    vae = cf.load_vae(a.vae or ck["vae"], dev)
    dit = cf.build_dit().to(dev); dit.load_state_dict(ck["state"]); dit.eval()
    st = (ck["lat_mu"].to(dev), ck["lat_sd"].to(dev))
    del ck
    vm = vc.load(Path(os.environ.get("PREP_VOXEL_MODEL", vv.R / "models/generation/voxel_crown_multi.pt")), dev)
    cases, pool = vv.pick_cases(ep)

    pool_cd, frows = [], []
    if not a.no_pool:
        for f in pool:
            try:
                r = gen(dit, vae, st, f, dev, full=False)
                pool_cd.append((r["cd"], f))
            except Exception as e:  # noqa: BLE001
                print("pool fail", f.name, e)
                continue
            try:  # 功能指标：咬合接触 / 邻接 / 咬合面细节（出错只少这一例，不影响出图）
                ctx = ce.context(f, dev)
                y0 = float(r["gt"][:, 1].min()) + 2.0
                fr = ref_eval(f, r["gt"], vm, dev, ctx, y0)
                fr["生成"] = ce.evaluate(r["v"], ctx, y0)
                fr["bite"] = "bite" in str(f)
                frows.append(fr)
            except Exception as e:  # noqa: BLE001
                print("eval fail", f.name, e)
    func = {}
    for grp, sel in (("全部", lambda r: True), ("咬合数据", lambda r: r["bite"]), ("天然牙", lambda r: not r["bite"])):
        rs = [r for r in frows if sel(r)]
        if rs:
            func[grp] = {k: ce.summarize(rs, k) for k in ("生成", "体素", "真牙冠")}
    if pool_cd:
        ok = sorted([x for x in pool_cd if x[0] == x[0]], key=lambda x: -x[0])
        for cd, f in ok[:2]:
            cases.append(("当前最差", f, f"{'咬合数据' if 'bite' in str(f) else '天然牙'} {f.stem}"))

    rows = []
    for g, f, name in cases:
        try:
            r = gen(dit, vae, st, f, dev)
            r["vox"], r["vox_n"], r["vox_cd"] = voxel(vm, f, dev, r["gt"])
            try:
                r["ant"] = ce.context(f, dev)["ant"][0]
            except Exception:  # noqa: BLE001
                r["ant"] = None
            rows.append((g, name, r))
        except Exception as e:  # noqa: BLE001
            print("case fail", name, e)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    wd = out.with_name(out.stem + "_3d"); wd.mkdir(exist_ok=True)
    meta = [vv.export3d(wd, i, g, n, r) for i, (g, n, r) in enumerate(rows) if len(r["v"])]
    for m_, (_, _, r) in zip(meta, [x for x in rows if len(x[2]["v"])]):
        m_["vox_cd"] = None if r["vox_cd"] != r["vox_cd"] else round(r["vox_cd"], 4)
        vx = r["vox"]
        if len(vx):  # 体素模型的点也导出，3D 查看里作为第三栏对照
            e = nn_dist(vx, r["gt"][:, :3])[0].sqrt().cpu().numpy()
            e8 = np.clip(np.round(e / vv.ERR_MAX * 255), 0, 255).astype(np.uint8)
            P = vx.cpu().numpy()
            (wd / f"{m_['i']}_vox.bin").write_bytes(vv.q16(P).tobytes() + vv.q8(r["vox_n"].cpu().numpy()).tobytes()
                                                    + e8.tobytes() + vv.radii(P).tobytes())
            m_["n"]["vox"] = len(P)
    pc = np.array([x[0] for x in pool_cd if x[0] == x[0]])
    pool_stat = {"n": len(pc), "median": round(float(np.median(pc)), 4), "p90": round(float(np.quantile(pc, 0.9)), 4),
                 "func": func} if len(pc) else None
    (wd / "cases.json").write_text(json.dumps({"epoch": ep, "err_max": vv.ERR_MAX, "rad_q": vv.RAD_Q, "pool": pool_stat,
                                               "title": "扩散生成模型", "rec_label": "生成",
                                               "cases": meta}, ensure_ascii=False))
    if vv.VIEWER.exists():
        shutil.copy(vv.VIEWER, out.parent / "viewer3d.html")

    V = vv.VIEWS
    cols = ["真牙冠 · 咬合面", "生成 · 咬合面", "体素模型 · 咬合面", "真牙冠 · 侧面", "生成 · 侧面", "体素模型 · 侧面",
            "生成误差（咬合面）", "纵剖面 1", "纵剖面 2"]
    nr = len(rows)
    fig, axs = plt.subplots(nr, len(cols), figsize=(2.6 * len(cols), 2.75 * nr), squeeze=False)
    cmap = plt.get_cmap("RdYlGn_r")
    for r_, (g, name, d) in enumerate(rows):
        gp, v, nrm, err, vx = d["gt"][:, :3], d["v"], d["nrm"], d["err"], d["vox"]
        sp = lambda p, k: vv.splat(p, p, *V[k][1:]) if len(p) else None  # noqa: E731  splat 用深度求法向
        imgs = [sp(gp, 0), sp(v, 0), sp(vx, 0), sp(gp, 1), sp(v, 1), sp(vx, 1)]
        if len(v):
            ec = torch.tensor(cmap((err.clamp(max=vv.ERR_MAX) / vv.ERR_MAX).cpu().numpy())[:, :3], dtype=torch.float32, device=v.device)
            imgs.append(vv.splat(v, nrm, *V[0][1:], color=ec))
        else:
            imgs.append(None)
        for c, im in enumerate(imgs):
            ax = axs[r_, c]; ax.set_xticks([]); ax.set_yticks([])
            if im is None:
                ax.text(0.5, 0.5, "没有表面", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(im, extent=[-vv.LIM, vv.LIM, -vv.LIM, vv.LIM])
        section3(axs[r_, 7], gp, v, vx, 0, (2, 1), d.get("ant"))
        section3(axs[r_, 8], gp, v, vx, 2, (0, 1), d.get("ant"))
        vcd = f"{d['vox_cd']:.3f}" if d["vox_cd"] == d["vox_cd"] else "—"
        axs[r_, 0].set_ylabel(f"【{g}】\n{name}\n生成 {d['cd']:.3f} mm\n体素 {vcd} mm", fontsize=9)
    for c, t in enumerate(cols):
        axs[0, c].set_title(t, fontsize=9)
    ps = f" · 筛查池 {pool_stat['n']} 颗逐点距离：中位 {pool_stat['median']:.3f} / 90% 分位 {pool_stat['p90']:.3f} mm（仅参考）" if pool_stat else ""
    fl = func_line(func)
    fig.suptitle(f"扩散生成模型 第 {ep} 轮 · 只看预备体和邻牙/对颌生成 vs 真牙冠{ps}\n" + (fl + "\n" if fl else "") +
                 f"（误差色：绿 0 → 红 ≥{vv.ERR_MAX} mm；剖面：黑 真牙冠 / 红 生成 / 蓝 线上体素模型 / 灰 对颌）", fontsize=11, y=0.998)
    plt.tight_layout(rect=(0, 0, 1, 1 - (1.0 if fl else 0.75) / (2.75 * nr)))
    plt.savefig(a.out, dpi=150); plt.close(fig)
    if a.thumb and rows and len(rows[0][2]["v"]):
        d = rows[0][2]
        fig, ax = plt.subplots(1, 2, figsize=(3.6, 1.9))
        ax[0].imshow(vv.splat(d["v"], d["nrm"], *V[0][1:])); ax[0].set_title(f"第 {ep} 轮", fontsize=9)
        section3(ax[1], d["gt"][:, :3], d["v"], d["vox"], 0, (2, 1)); ax[1].set_title(f"{d['cd']:.3f} mm", fontsize=9)
        ax[0].set_xticks([]); ax[0].set_yticks([])
        plt.tight_layout(); plt.savefig(a.thumb, dpi=80); plt.close(fig)
    print(json.dumps({"epoch": ep, "cases": [[m["group"], m["name"], m["cd"], m.get("vox_cd")] for m in meta],
                      "pool": {k: v for k, v in (pool_stat or {}).items() if k != "func"}, "func": func},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
