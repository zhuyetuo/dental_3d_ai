"""从 Bite2Text 全颌上下颌口扫生成多牙位（后牙 14-17, 24-27, 34-37, 44-47）预备体+邻牙+对颌+原牙样本，
输出与 CrownFusion data/vox_cache 完全兼容的 .npz 格式（统一到 Y 朝上、右侧对称的局部坐标系）。

--sim old：第一版模拟（REAL_PREP_KW）。--sim v2：第二版 + 排龈（REAL_PREP_KW_V2，12-04）：先排龈（牙颈线往龈下延伸），
原牙（目标牙冠）也用排龈后的网格和新标签，多出来的根面那一圈算牙冠，和真实预备体颈缘在龈下一致。"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh

from dental_ai.generation.learned import canonical_rotation
from dental_ai.generation.sdf_crown import N_PREP, R_DATA, crop_center
from dental_ai.geometry import estimate_arch_frame, tooth_mesh
from dental_ai.synthetic import REAL_PREP_KW, prep_kw_v2, retract_gingiva, simulate_preparation, simulate_preparation_v2, simulate_preparation_v2_cal

N_CTX = 30000
POSTERIOR_UPPER = [14, 15, 16, 17, 24, 25, 26, 27]
POSTERIOR_LOWER = [34, 35, 36, 37, 44, 45, 46, 47]
ANTERIOR_UPPER = [11, 12, 13, 21, 22, 23]
ANTERIOR_LOWER = [31, 32, 33, 41, 42, 43]
TEETH = {"posterior": (POSTERIOR_UPPER, POSTERIOR_LOWER), "anterior": (ANTERIOR_UPPER, ANTERIOR_LOWER),
         "all": (ANTERIOR_UPPER + POSTERIOR_UPPER, ANTERIOR_LOWER + POSTERIOR_LOWER)}
N_CROWN = 20000  # 20k 表面点+法线足够 128³ Poisson 符号重建，且磁盘体积省 3 倍


def _load_npz_mesh(path: Path) -> trimesh.Trimesh:
    d = np.load(path)
    return trimesh.Trimesh(vertices=d["verts"], faces=d["faces"], process=False)


def _simulate(mesh, labels, jaw, fdi, sim):
    """返回 (目标原牙网格, 预备体所在的整颌网格, 预备体标签)。"""
    if sim == "old":
        prep_arch, _ = simulate_preparation(mesh, labels, jaw, fdi, **REAL_PREP_KW)
        return tooth_mesh(mesh, labels, fdi), prep_arch, labels
    if sim == "v2cal":  # 12-13 按真实预备体校准的模拟
        prep_arch, _, l_p, m_r, l_r = simulate_preparation_v2_cal(mesh, labels, jaw, fdi)
        return tooth_mesh(m_r, l_r, fdi), prep_arch, l_p
    kw = prep_kw_v2(fdi)  # 前牙 / 后牙各一组
    depth = kw.pop("retract", 0.0)
    m_r, l_r = retract_gingiva(mesh, labels, jaw, fdi, depth=depth)
    prep_arch, _, l_p = simulate_preparation_v2(m_r, l_r, jaw, fdi, return_labels=True, **kw)  # 补邻面会追加顶点
    return tooth_mesh(m_r, l_r, fdi), prep_arch, l_p


def _process_patient(args_tuple):
    pid, mesh_dir, lbl_dir, out_dir, max_per_patient, sim, teeth = args_tuple
    saved = 0
    upper, lower = TEETH[teeth]
    for jaw, fdi_list in (("upper", upper), ("lower", lower)):
        mp = mesh_dir / f"{pid}_{jaw}.npz"
        lp = lbl_dir / f"{pid}_{jaw}.npy"
        opp_jaw = "lower" if jaw == "upper" else "upper"
        ap = mesh_dir / f"{pid}_{opp_jaw}.npz"
        if not (mp.exists() and lp.exists() and ap.exists()):
            continue
        try:
            mesh = _load_npz_mesh(mp)
            labels = np.load(lp).astype(np.int64)
            ant = _load_npz_mesh(ap)
            if len(labels) != len(mesh.vertices):
                continue
            rot = canonical_rotation(estimate_arch_frame(mesh, labels, jaw), jaw)
        except Exception:
            continue

        present = set(int(v) for v in np.unique(labels) if v > 0)
        rng = np.random.default_rng(abs(hash(f"{pid}_{jaw}")) % (2**32))
        cands = [f for f in fdi_list if f in present and ((f - 1) in present or (f + 1) in present)]
        rng.shuffle(cands)
        for fdi in cands[:max_per_patient]:
            out_path = out_dir / f"{pid}_{fdi}.npz"
            if out_path.exists():
                saved += 1
                continue
            try:
                if len(tooth_mesh(mesh, labels, fdi).faces) < 150:
                    continue
                gt_tooth, prep_arch, plab = _simulate(mesh, labels, jaw, fdi, sim)
                die = tooth_mesh(prep_arch, plab, fdi)
                if len(die.faces) < 100:
                    continue

                # 统一镜像到右侧对称系（2x / 3x 镜像 X）
                quad = fdi // 10
                sign = np.array([-1.0, 1.0, 1.0]) if quad in (2, 3) else np.ones(3)
                A = rot.T @ np.diag(sign) @ R_DATA
                to_data = lambda x: np.asarray(x, dtype=np.float64) @ A  # noqa: E731

                pp, _ = trimesh.sample.sample_surface(die, N_PREP, seed=1)
                pp = to_data(pp)
                c = crop_center(pp)
                pp_c = (pp - c).astype(np.float32)

                # 左右邻牙 + 对颌局部点云
                nb_mask = np.isin(labels, [fdi - 1, fdi + 1])
                nb_v = to_data(mesh.vertices[nb_mask]) - c
                if len(nb_v) < 150:
                    continue
                an_v = to_data(ant.vertices) - c
                an_v = an_v[np.linalg.norm(an_v, axis=1) < 15.0]
                if len(an_v) < 100:
                    continue
                n_nb = min(len(nb_v), N_CTX // 2)
                n_an = min(len(an_v), N_CTX - n_nb)
                nb_idx = rng.choice(len(nb_v), n_nb, replace=False)
                an_idx = rng.choice(len(an_v), n_an, replace=False)
                ctx_pts = np.concatenate([nb_v[nb_idx], an_v[an_idx]], axis=0).astype(np.float32)
                ctx_type = np.concatenate([np.ones(n_nb, dtype=np.int8), np.full(n_an, 2, dtype=np.int8)])

                # 原始牙表面点 + 法线（镜像时需要保证法线朝外）
                c_pts, f_idx = trimesh.sample.sample_surface(gt_tooth, N_CROWN, seed=2)
                c_nrm = gt_tooth.face_normals[f_idx]
                c_pts_d = to_data(c_pts) - c
                c_nrm_d = to_data(c_nrm)
                c_nrm_d /= np.linalg.norm(c_nrm_d, axis=1, keepdims=True).clip(1e-8)
                # 12-05：口扫分割标签偶尔串到远处（目标牙冠里混进离预备体 8–20 mm 的杂点），这种样本训练时补全损失爆掉，
                # 前牙约 2%：超出体素框（±10 mm）或离预备体 6 mm 以上的点超过 0.2% 就不要
                from scipy.spatial import cKDTree

                if (np.abs(c_pts_d) >= 9.8).any(1).mean() > 0.002 or (cKDTree(pp_c).query(c_pts_d)[0] > 6.0).mean() > 0.002:
                    continue
                # 确保法线朝向牙冠外部
                if ((c_pts_d - c_pts_d.mean(axis=0)) * c_nrm_d).sum() < 0:
                    c_nrm_d = -c_nrm_d
                crown_arr = np.zeros((N_CROWN, 8), dtype=np.float16)
                crown_arr[:, :3] = c_pts_d.astype(np.float16)
                crown_arr[:, 3:6] = c_nrm_d.astype(np.float16)

                np.savez(
                    out_path,
                    crown=crown_arr,
                    prep=pp_c,
                    ctx=ctx_pts,
                    ctx_type=ctx_type,
                    fdi=np.int16(fdi),
                )
                saved += 1
            except Exception:
                continue
    return saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh-dir", type=Path, default=Path("data/bite2text_mesh"))
    p.add_argument("--lbl-dir", type=Path, default=Path("data/bite_labels"))
    p.add_argument("--out", type=Path, default=Path("data/vox_cache_bite"))
    p.add_argument("--max-patients", type=int, default=450)
    p.add_argument("--per-jaw", type=int, default=3)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    p.add_argument("--sim", choices=["old", "v2", "v2cal"], default="old")
    p.add_argument("--teeth", choices=list(TEETH), default="posterior", help="前牙只能配 --sim v2")
    args = p.parse_args()

    pids = sorted({f.name.split("_")[0] for f in args.mesh_dir.glob("*_upper.npz")})[: args.max_patients]
    n_val = max(30, int(len(pids) * 0.1))
    val_pids = set(pids[-n_val:])
    tr_dir = args.out / "train"
    va_dir = args.out / "val"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(pid, args.mesh_dir, args.lbl_dir, va_dir if pid in val_pids else tr_dir, args.per_jaw, args.sim, args.teeth) for pid in pids]
    t0 = time.time()
    total = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_patient, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            total += fut.result()
            if i % 50 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] saved={total} elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"DONE: train={len(list(tr_dir.glob('*.npz')))} val={len(list(va_dir.glob('*.npz')))}", flush=True)


if __name__ == "__main__":
    main()
