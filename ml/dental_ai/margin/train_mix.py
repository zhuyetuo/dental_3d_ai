"""颈缘线学习式模型：混合训练（FDI 16 真实预备体口扫 + 校准过的模拟口扫预备体 + 130 个各牙位代型）。

- FDI 16（margin/real_data.py data 生成的 npz，9513 例）：真实预备体，但只有 16 号牙；
- 模拟口扫预备体（margin/scan_data.py --sim real 生成的 npz）：带牙龈、各牙位；
- 代型（teethPreparationData 的 *.vtp + intellident 的 *__die.ply）：各牙位真实预备体，量少，按 --die-repeats 多抽几次。
代型第一次用时转成 npz 存到 --die-cache（按文件名 + 大小 + 修改时间做键），以后直接读。
代型按固定随机种子留 1/8 当验证集（不参与训练）；FDI 16 用 val 划分的前 --max-val 例。每轮都存一份权重，最后按两个验证集挑。

    python -m dental_ai.margin.train_mix --fdi ../data/margin_real/train --fdi-val ../data/margin_real/val \
        --sim ../data/margin_scan_real --dies "../data/prep_margin/training Data" ../data/margin_public/split/train \
        --die-cache ../data/margin_dies_npz --init ../models/margin/margin_scan_real.pt --out ../runs/margin_mix
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def die_npz(files, cache: Path) -> list[Path]:
    from .learned import case_arrays

    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files:
        st = f.stat()
        key = hashlib.sha1(f"{f.name}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
        dest = cache / f"{f.stem}_{key}.npz"
        if not dest.exists():
            mesh, feats, target, line = case_arrays(f)
            np.savez(dest, verts=np.asarray(mesh.vertices, np.float32), faces=np.asarray(mesh.faces, np.int32), feats=feats.astype(np.float32),
                     target=target.astype(np.float32), line=np.asarray(line, np.float32))
        out.append(dest)
    return out


class _Mix:
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from .learned import N_POINTS, _prepare, _random_rotation

        rng = np.random.default_rng()
        z = np.load(self.files[i])
        feats, target = z["feats"], z["target"]
        idx = rng.choice(len(feats), N_POINTS, replace=len(feats) < N_POINTS)
        x = _prepare(feats[idx], _random_rotation(rng, rng.random() < 0.5), rng.uniform(0.9, 1.1), rng.normal(0, 0.05, 3).astype(np.float32))
        return x.T.astype(np.float32), target[idx].astype(np.float32)


def main() -> None:
    import torch
    import trimesh

    from .learned import CLIP as LC, _model, case_files, detect
    from .real_data import line_err

    ap = argparse.ArgumentParser()
    ap.add_argument("--fdi", type=Path, required=True); ap.add_argument("--fdi-val", type=Path, required=True)
    ap.add_argument("--sim", type=Path, nargs="*", default=[]); ap.add_argument("--dies", type=Path, nargs="*", default=[])
    ap.add_argument("--die-cache", type=Path, required=True); ap.add_argument("--die-repeats", type=int, default=20)
    ap.add_argument("--sim-repeats", type=int, default=1)
    ap.add_argument("--init", type=Path); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--max-val", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    fdi = sorted(a.fdi.glob("*.npz"))
    sim = sorted(f for d in a.sim for f in d.glob("*.npz"))
    dies = die_npz(case_files(a.dies), a.die_cache) if a.dies else []
    order = np.random.default_rng(0).permutation(len(dies))
    n_dv = max(2, len(dies) // 8) if dies else 0
    die_val, die_tr = [dies[i] for i in order[:n_dv]], [dies[i] for i in order[n_dv:]]
    (a.out / "die_val.json").write_text(json.dumps([f.name for f in die_val]))
    files = fdi + sim * a.sim_repeats + die_tr * a.die_repeats
    fval = sorted(a.fdi_val.glob("*.npz"))[: a.max_val]
    val_sets = {"fdi": [np.load(f) for f in fval], "die": [np.load(f) for f in die_val]}

    device = "cuda"
    dl = torch.utils.data.DataLoader(_Mix(files), batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True)
    torch.manual_seed(0)
    model = _model().to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device)["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.05)
    print(json.dumps({"fdi": len(fdi), "sim": len(sim), "die_train": len(die_tr), "die_val": len(die_val), "fdi_val": len(fval),
                      "steps_per_epoch": len(dl)}), flush=True)

    def validate():
        res = {}
        for name, cases in val_sets.items():
            errs = []
            for z in cases:
                mesh = trimesh.Trimesh(z["verts"], z["faces"], process=False)
                try:
                    pts, _ = detect(model, mesh, device, z["feats"])
                    errs.append(line_err(pts, z["line"])[0])
                except Exception:  # noqa: BLE001
                    errs.append(5.0)
            res[name] = round(float(np.mean(errs)), 4)
            res[name + "_median"] = round(float(np.median(errs)), 4)
        model.train()
        return res

    t0 = time.time()
    if a.init:
        print(json.dumps({"epoch": 0, **validate()}), flush=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)[:, 0]
            pred = pred.float()
            w = 1 + 4 * torch.exp(-((y.abs() * LC / 0.5) ** 2))
            loss = (w * torch.nn.functional.smooth_l1_loss(pred, y, beta=0.05, reduction="none")).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        v = validate()
        print(json.dumps({"epoch": ep, "loss": round(tot / nb, 4), **v, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        torch.save({"state": model.state_dict(), "epoch": ep, "val": v}, a.out / f"ep{ep:02d}.pt")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
