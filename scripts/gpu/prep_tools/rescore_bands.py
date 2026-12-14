"""用评分卡存下的网格（CARD_DUMP）重算固定口径分段误差，不用重新生成。"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path.home() / "zyt/dental_3d_ai/ml"))
from dental_ai.crown_quality import closest_point, ref_bands  # noqa: E402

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
    keys = ["ref_height", "ref_rmse_all", "ref_rmse_fixed", "ref_rmse_0_2", "ref_rmse_2_4", "ref_rmse_4_5p5"]
    for mode in ("truth", "auto"):
        common = set.intersection(*[{c for c, r in res[run].items() if c.endswith(mode) and "error" not in r} for run in runs])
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
