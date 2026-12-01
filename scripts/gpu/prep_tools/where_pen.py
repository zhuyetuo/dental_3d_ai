"""评分卡口径的“挤进邻牙”最深的那条线在哪：python where_pen.py crown.stl case_id 邻牙fdi
在 worker 里跑（用 /tmp/trace_out 里的牙冠和病例原始口扫）。"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/app")
from app import storage  # noqa: E402
from dental_ai.geometry import tooth_mesh  # noqa: E402
from dental_ai.io import load_mesh  # noqa: E402

crown = trimesh.load(sys.argv[1], process=False)
cid, nf = sys.argv[2], int(sys.argv[3])
out = Path(sys.argv[1]).parent
labels = np.asarray(json.load(open(out / "labels.json"))["labels"] if (out / "labels.json").exists() else None)
case = storage.load_case(cid)
mesh = load_mesh(storage.case_path(cid, case["files"]["mesh"]))
nb = tooth_mesh(mesh, labels, nf)
fdi = int(Path(sys.argv[1]).stem.split("_")[1])
prep = trimesh.load(out / f"prep_{fdi}.stl")
marg = np.asarray(json.load(open(out / "margins.json"))[str(fdi)]["points"], float)
ant = load_mesh(storage.case_path(cid, case["files"]["antagonist"]))
c0 = marg.mean(0)
from scipy.spatial import cKDTree  # noqa: E402

up = ant.vertices[cKDTree(ant.vertices).query(c0, k=2000)[1]].mean(0) - c0
up /= np.linalg.norm(up)
pts = np.asarray(trimesh.sample.sample_surface(crown, 60000, seed=0)[0])
band = 4.5
cell = 0.25
P = pts[pts @ up >= np.percentile(pts @ up, 98) - band]
other = np.asarray(trimesh.sample.sample_surface(nb, 12000, seed=0)[0])
axis = other.mean(0) - P.mean(0)
axis -= (axis @ up) * up
axis /= np.linalg.norm(axis)
side = np.cross(up, axis)
h0, t0 = (P @ up).min(), (P @ side).min()
shape = (int(((P @ up).max() - h0) / cell) + 1, int(((P @ side).max() - t0) / cell) + 1)


def cells(p):
    ih, it = np.floor((p @ up - h0) / cell).astype(int), np.floor((p @ side - t0) / cell).astype(int)
    ok = (ih >= 0) & (ih < shape[0]) & (it >= 0) & (it < shape[1])
    return ih[ok], it[ok], (p @ axis)[ok], p[ok]


far = np.full(shape, -np.inf)
ih, it, sc, _ = cells(P)
np.maximum.at(far, (ih, it), sc)
near = np.full(shape, np.inf)
ih2, it2, sn, pn = cells(other)
beyond = sn > float(np.median(P @ axis))
np.minimum.at(near, (ih2[beyond], it2[beyond]), sn[beyond])
both = np.isfinite(far) & np.isfinite(near)
dep = np.where(both, far - near, -np.inf)
k = np.unravel_index(np.argmax(dep), dep.shape)
print("最深越过", round(float(dep[k]), 3), "格", k, "格高度(离牙冠顶)", round(float((P @ up).max() - (h0 + k[0] * cell)), 2), "mm")
cp =P[(np.floor((P @ up - h0) / cell).astype(int) == k[0]) & (np.floor((P @ side - t0) / cell).astype(int) == k[1])]
print("牙冠点数", len(cp), "离颈缘", np.round(cKDTree(marg).query(cp)[0].min(), 2) if len(cp) else None,
      "离颈缘线所在高度", np.round(float((cp @ up).mean() - (marg @ up).mean()), 2) if len(cp) else None)
nsel = beyond & (ih2 == k[0]) & (it2 == k[1])
print("  邻牙点数", int(nsel.sum()), "邻牙点离牙冠中心水平距离", np.round(np.percentile((pn[nsel] - P.mean(0)) @ axis, [0, 50]), 2) if nsel.any() else None)
# 越过 > 0.1 的线有多少、分布在什么高度
bad = dep > 0.1
print("  越过 >0.1 的线", int(bad.sum()), "高度(离牙冠顶) 分位", np.round(np.percentile((P @ up).max() - (h0 + np.argwhere(bad)[:, 0] * cell), [0, 50, 100]), 2) if bad.any() else None)
