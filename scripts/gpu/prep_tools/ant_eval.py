"""前牙预备体牙冠评测（模拟预备体，原牙当真值）：Bite2Text 留出病人（和造数据脚本的验证集同一批），每颌挑前牙模拟预备体，
按线上配置跑整条预备体牙冠流程，牙冠外表面和原牙比（颈缘线以上）。
    ant_eval.py gen <out_dir> <shard k/m> [n_patients]      环境变量同线上（PREP_VOXEL_MODEL 决定前牙走不走体素模型）
    ant_eval.py score <run1> <run2> ...
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path.home() / "zyt/dental_3d_ai"
sys.path.insert(0, str(ROOT / "ml"))
MESH = ROOT / "data/bite2text_mesh"
LBL = ROOT / "data/bite_labels"
TEETH = {"upper": (11, 21, 12, 22, 13, 23), "lower": (31, 41, 32, 42, 33, 43)}


def val_pids():
    pids = sorted({f.name.split("_")[0] for f in MESH.glob("*_upper.npz")})[:450]
    n_val = max(30, int(len(pids) * 0.1))
    return pids[-n_val:]


def load(pid, jaw):
    d = np.load(MESH / f"{pid}_{jaw}.npz")
    return trimesh.Trimesh(d["verts"], d["faces"], process=False)


def cases(n):
    out = []
    for i, pid in enumerate(val_pids()[:n]):
        for jaw in ("upper", "lower"):
            lp = LBL / f"{pid}_{jaw}.npy"
            if not lp.exists():
                continue
            lab = np.load(lp).astype(int)
            pres = set(np.unique(lab).tolist())
            cand = [f for f in TEETH[jaw] if f in pres and ((f - 1) in pres or (f + 1) in pres)]
            if cand:
                out.append((pid, jaw, cand[i % len(cand)]))  # 轮流挑中切牙 / 侧切牙 / 尖牙
    return out


def order_loop(pts, up):
    c = pts.mean(0)
    a = np.cross(up, [1.0, 0, 0]); a /= np.linalg.norm(a)
    b = np.cross(up, a)
    d = pts - c
    return pts[np.argsort(np.arctan2(d @ b, d @ a))]


def gen(out, shard, n):
    from dental_ai.geometry import estimate_arch_frame, tooth_mesh
    from dental_ai.generation.learned import make_generator
    from dental_ai.generation.prep_crown import generate_prep_crown
    from dental_ai.pipeline import _prep_outer_generator
    from dental_ai.preferences import DesignPreferences
    from dental_ai.synthetic import prep_kw_v2, retract_gingiva, simulate_preparation_v2

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prefs = DesignPreferences()
    if os.environ.get("ANT_UNDERCUTS"):  # 调试：keep = 不填倒凹
        prefs.undercuts = os.environ["ANT_UNDERCUTS"]
    generator = make_generator(template_dir=os.environ.get("TEMPLATE_DIR"), preferences=prefs)
    og = _prep_outer_generator(generator)
    k, m = (int(x) for x in shard.split("/"))
    only = set(filter(None, os.environ.get("ANT_ONLY", "").split(",")))  # 只跑这几颗（调试用，如 F4922_11）
    for i, (pid, jaw, fdi) in enumerate(cases(n)):
        if i % m != k or (only and f"{pid}_{fdi}" not in only):
            continue
        dst = out / f"{pid}_{fdi}"
        if (dst / "info.json").exists():
            continue
        dst.mkdir(exist_ok=True)
        t0 = time.time()
        try:
            mesh = load(pid, jaw)
            lab = np.load(LBL / f"{pid}_{jaw}.npy").astype(int)
            ant = load(pid, "lower" if jaw == "upper" else "upper")
            kw = prep_kw_v2(fdi)
            m_r, l_r = retract_gingiva(mesh, lab, jaw, fdi, depth=kw.pop("retract"))
            prep_arch, truth, l_p = simulate_preparation_v2(m_r, l_r, jaw, fdi, return_labels=True, **kw)
            up = estimate_arch_frame(prep_arch, l_p, jaw).occlusal
            gt = tooth_mesh(m_r, l_r, fdi)
            die = tooth_mesh(prep_arch, l_p, fdi)
            gt.export(dst / "gt.ply")
            die.export(dst / "die.ply")
            np.save(dst / "margin.npy", truth)
            pc = generate_prep_crown(prep_arch, l_p, jaw, fdi, order_loop(truth, up), up, preferences=prefs, antagonist=ant,
                                     library=getattr(generator, "library", None), outer_generator=og)
            pc.mesh.export(dst / "crown.stl")
            info = {"ok": True, "seconds": round(time.time() - t0, 1), "jaw": jaw, "up": up.tolist(),
                    "source": pc.info.get("source"), "warnings": pc.warnings}
        except Exception as exc:  # noqa: BLE001
            info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300], "trace": traceback.format_exc()[-1200:]}
        (dst / "info.json").write_text(json.dumps(info, ensure_ascii=False, default=str))
        print(pid, fdi, info.get("ok"), info.get("seconds"), info.get("source", ""), info.get("error", ""), flush=True)


def score_one(d):
    from scipy.spatial import cKDTree

    from dental_ai.eval_real_crown import outer_part

    info = json.loads((d / "info.json").read_text())
    if not info.get("ok"):
        return None
    gt = trimesh.load(d / "gt.ply", process=False)
    die = trimesh.load(d / "die.ply", process=False)
    crown = outer_part(trimesh.load(d / "crown.stl", process=False, force="mesh"), die)
    up = np.asarray(info["up"])
    hm = float(np.median(np.load(d / "margin.npy") @ up))
    g = trimesh.sample.sample_surface(gt, 30000, seed=0)[0]
    g = g[g @ up > hm + 0.3]
    c = trimesh.sample.sample_surface(crown, 30000, seed=0)[0]
    c = c[c @ up > hm + 0.3]
    da = cKDTree(c).query(g)[0]
    db = cKDTree(g).query(c)[0]
    return {"cd": float((da.mean() + db.mean()) / 2), "gt_to_gen": float(da.mean()), "gen_to_gt": float(db.mean()),
            "p95": float(np.percentile(np.concatenate([da, db]), 95)),
            "dh_top": float(np.percentile(c @ up, 99.5) - np.percentile(g @ up, 99.5)),
            "source": info.get("source", "")}


def score(runs):
    res = {}
    for r in runs:
        res[r] = {d.name: score_one(d) for d in sorted(Path(r).iterdir()) if (d / "info.json").exists()}
    keys = sorted(set.intersection(*[{k for k, v in x.items() if v} for x in res.values()]))
    print("共同病例", len(keys))
    for r in runs:
        v = [res[r][k] for k in keys]
        print(Path(r).name, " ".join(f"{m} 中位 {np.median([x[m] for x in v]):.3f} 均值 {np.mean([x[m] for x in v]):.3f}" for m in ("cd", "p95", "dh_top")),
              "| 来源", sorted({x["source"][:20] for x in v}))
    if len(runs) == 2:
        a = np.array([res[runs[0]][k]["cd"] for k in keys])
        b = np.array([res[runs[1]][k]["cd"] for k in keys])
        print(f"成对 cd：后者更好 {(b < a - 0.01).sum()} / 更差 {(b > a + 0.01).sum()} / 共 {len(keys)}")
        for cls, sel in (("切牙", [int(k.split('_')[1]) % 10 <= 2 for k in keys]), ("尖牙", [int(k.split('_')[1]) % 10 == 3 for k in keys])):
            sel = np.array(sel)
            if sel.any():
                print(f"  {cls} n={sel.sum()} cd 中位 {np.median(a[sel]):.3f} → {np.median(b[sel]):.3f}")
    json.dump(res, open(Path(runs[-1]) / "scores.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 30)
    else:
        score(sys.argv[2:])
