"""用评分卡存下的网格（CARD_DUMP）重算固定口径分段误差，不用重新生成。"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path.home() / "zyt/dental_3d_ai/ml"))
from dental_ai.crown_quality import closest_point, ref_bands, reference_suspect  # noqa: E402

ROOT = Path.home() / "zyt/dental_3d_ai/runs/web_dump"
CACHE = Path.home() / "zyt/dental_3d_ai/runs/band_cache"


def one(dd: Path):
    key = CACHE / f"{dd.parent.name}__{dd.name}.json"
    if key.exists():
        return dd.parent.name, dd.name, json.loads(key.read_text())
    try:
        crown = trimesh.load(dd / "crown.ply", process=False)
        real = trimesh.load(dd / "real.ply", process=False)
        up = np.load(dd / "up.npy")
        r = ref_bands(crown, real, up)
        ax = up / np.linalg.norm(up)
        v = np.asarray(real.vertices) @ ax
        r["ref_height"] = float(v.max() - v.min())
        d = closest_point(crown, real.sample(8000))[1]
        r["ref_rmse_all"] = float(np.sqrt(np.mean(d**2)))
    except Exception as e:  # noqa: BLE001
        r = {"error": str(e)}
    key.write_text(json.dumps(r))
    return dd.parent.name, dd.name, r


def main():
    CACHE.mkdir(exist_ok=True)
    runs = sys.argv[1:]
    jobs = [d for r in runs for d in sorted((ROOT / r).iterdir()) if (d / "crown.ply").exists()]
    res = {}
    with ProcessPoolExecutor(12) as ex:
        for run, case, r in ex.map(one, jobs):
            res.setdefault(run, {})[case] = r
    # 真牙分割可疑（近远中宽超出该牙位正常 0.6–1.6 倍，如两颗分成一颗）的病例不进平均
    sus = {}
    for d in jobs:
        if d.name in sus:
            continue
        nb = {s: trimesh.load(d / f"{s}.ply", process=False) for s in ("mesial", "distal") if (d / f"{s}.ply").exists()}
        r = reference_suspect(int(d.name.split("_")[1]), trimesh.load(d / "real.ply", process=False), np.load(d / "up.npy"),
                              nb.get("mesial"), nb.get("distal"))
        sus[d.name] = r
    bad = sorted({n.rsplit("_", 1)[0] for n, r in sus.items() if r["ref_suspect"]})
    print("真牙可疑、不进平均：" + (", ".join(f"{b}（近远中 {sus[b + '_truth']['ref_md_mm'] if b + '_truth' in sus else '?'} mm）" for b in bad) or "无"))
    json.dump(sus, open(ROOT.parent / "ref_suspect.json", "w"))
    keys = ["ref_height", "ref_rmse_all", "ref_rmse_fixed", "ref_rmse_0_2", "ref_rmse_2_4", "ref_rmse_4_5p5"]
    for mode in ("truth", "auto"):
        common = set.intersection(*[{c for c, r in res[run].items() if c.endswith(mode) and "error" not in r} for run in runs])
        common = {c for c in common if not sus.get(c, {}).get("ref_suspect")}
        print(f"== {mode} n={len(common)}")
        for k in keys:
            vals = []
            for run in runs:
                v = [res[run][c][k] for c in common if res[run][c].get(k) is not None]
                vals.append(f"{run}={np.mean(v):6.3f}" if v else f"{run}=  -   ")
            print(f"  {k:16s} " + "  ".join(vals))
    json.dump(res, open(ROOT.parent / "band_rescore.json", "w"))


if __name__ == "__main__":
    main()
