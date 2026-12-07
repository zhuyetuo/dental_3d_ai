#!/bin/bash
# Bite2Text 伪标签 → 分割模型接着训练 → 测试半上和原模型比。日志：runs/pseudo/run.log
# 用法：nohup setsid bash scripts/gpu/pseudo_train.sh > runs/pseudo/run.log 2>&1 &
set -uo pipefail
ulimit -n "$(ulimit -Hn)"
cd ~/zyt/dental_3d_ai/ml
PY=../.venv/bin/python
log() { echo "[$(date +%H:%M)] $*"; }
log "1/5 生成伪标签（训练半）"
$PY ../scripts/gpu/bite_pseudo_labels.py make --out ../data/bite_pseudo --workers 6 2>&1 | grep -v -i warn | grep -v '^\['
log "2/5 训练缓存"
$PY -m dental_ai.segmentation.deep cache --extra-dir ../data/bite_pseudo --workers 24 --out ../data/deep_cache_pseudo 2>&1 | tail -2
log "3/5 混合缓存：原缓存全部 + 伪标签（有缺牙的颌复制 3 份）"
MIX=../data/deep_cache_mix; rm -rf $MIX; mkdir -p $MIX
ln -s "$(realpath ../data/deep_cache)"/*.npz $MIX/ 2>/dev/null || find "$(realpath ../data/deep_cache)" -name '*.npz' -exec ln -s {} $MIX/ \;
cp ../data/deep_cache/stats.json $MIX/
python3 - <<'PY'
import json, os
from pathlib import Path
rows = json.load(open("../data/bite_pseudo/rows.json"))
miss = {f"{r['patient']}_{r['jaw']}" for r in rows if r.get("ok") and r["missing"]}
src = Path("../data/deep_cache_pseudo").resolve(); mix = Path("../data/deep_cache_mix")
n = 0
for f in src.glob("*.npz"):
    os.symlink(f, mix / f.name); n += 1
    if f.stem in miss:
        for k in (1, 2):
            os.symlink(f, mix / f"{f.stem}__p{k}.npz"); n += 1
print(f"伪标签文件 {n} 个（有缺牙的颌 {len(miss)} 个 ×3）")
PY
ls $MIX | wc -l
log "4/5 接着训练（从 deep.pt 起，学习率 3e-4，12 轮）"
$PY -u -m dental_ai.segmentation.deep train --cache $MIX --epochs 12 --n-points 8000 --batch-size 8 \
  --init ../models/segmentation/deep.pt --lr 3e-4 --out ../models/segmentation/deep_pseudo.pt 2>&1 | grep -v -i warn
log "5/5 测试半上评估：原模型 vs 伪标签模型"
for m in deep deep_pseudo; do
  [ -f ../models/segmentation/$m.pt ] || { log "没有 $m.pt（验证集上没比起点好，没保存）"; continue; }
  $PY -m dental_ai.eval_real_missing run --zip ~/zyt/dental_data/Bite2Text.zip --truth ../runs/real_missing/truth.json \
    --split ../runs/real_missing/split.json:test --model ../models/segmentation/$m.pt --out ../runs/pseudo/eval_$m --workers 16 2>&1 \
    | grep -v -i warn | python3 -c "import sys,json; t=sys.stdin.read(); s=json.loads(t[t.index('{'):]); print('$m', s['confirmed_missing'], '对照误报', s['controls']['jaws_with_any_reported'], '/', s['controls']['jaws'])"
done
log PSEUDO_TRAIN_DONE
