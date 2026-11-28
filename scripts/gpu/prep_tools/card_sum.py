import csv
import json
import sys

import numpy as np

name = sys.argv[1]
s = json.load(open(f"/home/zyt/zyt/dental_3d_ai/runs/{name}/summary.json"))
for k in ("auto", "truth"):
    print(k, "n", s[k]["n"], {m: s[k][m]["median"] for m in s[k] if isinstance(s[k][m], dict)})
rows = [r for r in csv.DictReader(open(f"/home/zyt/zyt/dental_3d_ai/runs/{name}/crowns.csv")) if r["kind"] == "auto" and not r["error"]]
for grp, f in (("磨牙", lambda r: int(r["fdi"]) % 10 == 6), ("前磨牙", lambda r: int(r["fdi"]) % 10 in (4, 5))):
    sub = [r for r in rows if f(r)]
    out = {}
    for m in ("off_side_low", "off_side_mid", "off_side_high", "off_occl", "ref_rmse", "occl_clearance", "min_thickness"):
        v = np.array([float(r[m]) for r in sub if r.get(m) not in (None, "")])
        out[m] = round(float(np.median(v)), 3) if len(v) else None
    srcs = {}
    for r in sub:
        k = (r["source"] or "")[:40]
        srcs[k] = srcs.get(k, 0) + 1
    print(grp, len(sub), out)
    print("  来源", srcs)
