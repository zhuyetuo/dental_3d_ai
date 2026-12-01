"""没接触（>0.1）的牙列表，两份卡对照：python open_list.py 基准 新版"""
import csv
import sys

def load(n):
    return {(r["patient"], r["fdi"]): r for r in csv.DictReader(open(f"/home/zyt/zyt/dental_3d_ai/runs/{n}/crowns.csv")) if r["kind"] == "auto" and not r["error"]}

a, b = load(sys.argv[1]), load(sys.argv[2])
for side in ("mesial_gap", "distal_gap"):
    print("==", side)
    for k in sorted(set(a) & set(b)):
        va, vb = a[k].get(side), b[k].get(side)
        if vb not in ("", None) and float(vb) > 0.1:
            print(f"  {k[0]} {k[1]}  旧 {float(va) if va else float('nan'):+.3f}  新 {float(vb):+.3f}  printable {b[k].get('printable')}")
