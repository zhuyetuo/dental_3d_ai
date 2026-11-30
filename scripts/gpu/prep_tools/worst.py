"""评分卡里翻边最多的牙：python worst.py 卡名 [卡名2]"""
import csv
import sys

for name in sys.argv[1:]:
    rows = [r for r in csv.DictReader(open(f"/home/zyt/zyt/dental_3d_ai/runs/{name}/crowns.csv")) if r["kind"] == "auto" and not r.get("error")]
    rows.sort(key=lambda r: -float(r.get("outer_folds_off") or 0))
    print("==", name, "共", len(rows))
    for r in rows[:12]:
        print(f"  {r['patient']} {r['fdi']} 翻边 {r.get('outer_folds_off')}/{r.get('outer_folds')} 来源 {r.get('source')} 最薄 {r.get('min_thickness')} rmse {float(r['ref_rmse']):.3f}")
    import numpy as np
    fo = np.array([float(r.get("outer_folds_off") or 0) for r in rows])
    src = np.array([("voxel" in (r.get("source") or "")) for r in rows])
    print("  体素路", int(src.sum()), "颗 翻边中位", np.median(fo[src]) if src.any() else None, "；其他", int((~src).sum()), "颗 翻边中位", np.median(fo[~src]))
    print("  翻边分布 0/1-10/11-50/51-200/>200:", [int((fo == 0).sum()), int(((fo >= 1) & (fo <= 10)).sum()), int(((fo > 10) & (fo <= 50)).sum()),
                                               int(((fo > 50) & (fo <= 200)).sum()), int((fo > 200).sum())])
