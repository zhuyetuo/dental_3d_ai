"""形状模型训练缓存：Bite2Text 口扫上按校准过的模拟（simulate_preparation_v2_cal）磨一颗后牙，格式同 CrownFusion 真实预备体缓存
（eval_crownfusion._cache_case）：目标牙 = 原来的牙（排龈后网格上的整颗牙），它的边界环换成模拟的颈缘线，带预备体表面点 + 法向，
target 指定只把这颗当目标；其他牙照旧（原来的边界环）。坐标和 cache-bite 一样转到标准坐标（牙冠 +z）。

12-13：原来形状模型训练时颈缘线输入是天然牙颈线（邻面升到接触点），只有 CrownFusion 一个牙位（16）有真实预备体；
推理时给的是预备体颈缘线（更低、更窄），模型按颈缘线大小定牙冠，窄预备体上牙冠跟着缩 1–1.5 mm。

用法（仓库根目录）：.venv/bin/python scripts/gpu/prep_tools/build_shape_sim_cache.py --out data/gen_cache/bite_v2cal
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ml"))
from dental_ai.generation.learned import RIM_POINTS, TOOTH_POINTS, _tooth_points, antagonist_points, canonical_rotation  # noqa: E402
from dental_ai.geometry import estimate_arch_frame, tooth_mesh  # noqa: E402
from dental_ai.margin.detect import resample_loop  # noqa: E402
from dental_ai.synthetic import simulate_preparation_v2_cal  # noqa: E402

POSTERIOR = {"upper": [14, 15, 16, 17, 24, 25, 26, 27], "lower": [34, 35, 36, 37, 44, 45, 46, 47]}
ANT_KEEP = 4096


def _mesh(path):
    d = np.load(path)
    return trimesh.Trimesh(vertices=d["verts"], faces=d["faces"], process=False)


def _one(args):
    pid, mesh_dir, lbl_dir, out, per_jaw = args
    from scipy.spatial import cKDTree

    n = 0
    for jaw, other in (("upper", "lower"), ("lower", "upper")):
        mp, lp, ap = mesh_dir / f"{pid}_{jaw}.npz", lbl_dir / f"{pid}_{jaw}.npy", mesh_dir / f"{pid}_{other}.npz"
        if not (mp.exists() and lp.exists() and ap.exists()):
            continue
        try:
            mesh, lab, ant_m = _mesh(mp), np.load(lp).astype(np.int64), _mesh(ap)
            if len(lab) != len(mesh.vertices):
                continue
            rot = canonical_rotation(estimate_arch_frame(mesh, lab, jaw), jaw)
            canon = trimesh.Trimesh(np.asarray(mesh.vertices) @ rot.T, mesh.faces, process=False)
            fdi, pts, rim = _tooth_points(canon, lab, seed=0)
        except Exception as exc:  # noqa: BLE001
            print("skip", pid, jaw, type(exc).__name__, exc, flush=True)
            continue
        if len(fdi) < 6:
            continue
        present = set(fdi.tolist())
        rng = np.random.default_rng(abs(hash(f"{pid}_{jaw}")) % (2**32))
        cands = [f for f in POSTERIOR[jaw] if f in present and ((f - 1) in present or (f + 1) in present)]
        rng.shuffle(cands)
        ov = np.asarray(ant_m.vertices) @ rot.T
        on = np.asarray(ant_m.vertex_normals) @ rot.T
        for f in cands[:per_jaw]:
            dest = out / f"{pid}_{f}.npz"
            if dest.exists():
                n += 1
                continue
            try:
                prep, truth, lab_p, m_r, lab_r = simulate_preparation_v2_cal(mesh, lab, jaw, f)
                die = tooth_mesh(prep, lab_p, f)
                gt = tooth_mesh(m_r, lab_r, f)
                if len(die.faces) < 100 or len(gt.faces) < 150 or len(truth) < 20:
                    continue
                t = int(np.flatnonzero(fdi == f)[0])
                # 目标牙：排龈后那颗牙的表面（颈部多露出来的一段也算，牙冠要一直做到颈缘线）
                gp, _ = trimesh.sample.sample_surface(gt, TOOTH_POINTS, seed=f)
                # 颈缘线：真值点按绕牙轴角度排成环，再均匀重采样
                up = rot.T @ np.array([0.0, 0.0, 1.0])  # 原坐标里的牙冠方向
                c = truth.mean(0)
                ax = np.cross(up, [1.0, 0.0, 0.0]); ax /= np.linalg.norm(ax); ay = np.cross(up, ax)
                loop = truth[np.argsort(np.arctan2((truth - c) @ ay, (truth - c) @ ax))]
                m = resample_loop(loop, 4 * RIM_POINTS)
                # 预备体表面点 + 朝外法向（只取磨过的牙，和 CrownFusion 的 prep_mesh 一样是整个代型）
                pp, fi = trimesh.sample.sample_surface(die, 4096, seed=f)
                pn = np.asarray(die.face_normals)[fi]
                if ((pp - pp.mean(0)) * pn).sum(1).mean() < 0:
                    pn = -pn
                P = pts.copy(); Rm = rim.copy()
                P[t] = gp @ rot.T
                Rm[t] = m[rng.choice(len(m), RIM_POINTS, replace=False)] @ rot.T
                p6 = np.concatenate([pp @ rot.T, pn @ rot.T], 1)
                # 对颌：离目标牙 12 mm 以内（和 cache-bite 一样的范围，只是围着这颗牙）
                idx = np.flatnonzero(np.isfinite(cKDTree(P[t]).query(ov, distance_upper_bound=14.0)[0]))
                if len(idx) < 64:
                    continue
                if len(idx) > ANT_KEEP:
                    idx = rng.choice(idx, ANT_KEEP, replace=False)
                a6 = antagonist_points(ov[idx], on[idx])
                np.savez_compressed(dest, fdi=fdi, pts=P.astype(np.float32), rim=Rm.astype(np.float32), ant=a6.astype(np.float16),
                                    target=np.int16(f), prep=p6.astype(np.float16))
                n += 1
            except Exception as exc:  # noqa: BLE001
                print("skip", pid, f, type(exc).__name__, exc, flush=True)
    return n


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--mesh-dir", type=Path, default=Path("data/bite2text_mesh"))
    a.add_argument("--lbl-dir", type=Path, default=Path("data/bite_labels"))
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--max-patients", type=int, default=450)
    a.add_argument("--per-jaw", type=int, default=3)
    a.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = a.parse_args()
    pids = sorted({f.name.split("_")[0] for f in args.mesh_dir.glob("*_upper.npz")})[: args.max_patients]
    n_val = max(30, int(len(pids) * 0.1))  # 和扩散模型缓存同样的病人划分（最后 10% 做验证）
    val = set(pids[-n_val:])
    tr, va = Path(str(args.out)), Path(str(args.out) + "_val")
    tr.mkdir(parents=True, exist_ok=True); va.mkdir(parents=True, exist_ok=True)
    t0, tot = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_one, (p, args.mesh_dir, args.lbl_dir, va if p in val else tr, args.per_jaw)) for p in pids]
        for i, fu in enumerate(as_completed(futs), 1):
            tot += fu.result()
            if i % 50 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] saved={tot} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE train={len(list(tr.glob('*.npz')))} val={len(list(va.glob('*.npz')))}", flush=True)


if __name__ == "__main__":
    main()
