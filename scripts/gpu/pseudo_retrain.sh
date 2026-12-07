#!/bin/bash
# 伪标签第 2 次：同样的混合缓存，最后一轮权重另存（deep_pseudo_last.pt），测试半上和原模型比真实缺牙检出率
set -uo pipefail
ulimit -n "$(ulimit -Hn)"
cd ~/zyt/dental_3d_ai/ml
PY=../.venv/bin/python
log() { echo "[$(date +%H:%M)] $*"; }
log "训练 12 轮（从 deep.pt 起，lr 3e-4），最后一轮另存"
$PY -u -m dental_ai.segmentation.deep train --cache ../data/deep_cache_mix --epochs 12 --n-points 8000 --batch-size 8 \
  --init ../models/segmentation/deep.pt --lr 3e-4 --out ../models/segmentation/deep_pseudo.pt \
  --save-last ../models/segmentation/deep_pseudo_last.pt 2>&1 | grep -v -i warn
log "测试半评估 deep_pseudo_last"
$PY -m dental_ai.eval_real_missing run --zip ~/zyt/dental_data/Bite2Text.zip --truth ../runs/real_missing/truth.json \
  --split ../runs/real_missing/split.json:test --model ../models/segmentation/deep_pseudo_last.pt --out ../runs/pseudo/eval_deep_pseudo_last --workers 16 2>&1 \
  | grep -v -i warn | python3 -c "import sys,json; t=sys.stdin.read(); s=json.loads(t[t.index('{'):]); print('deep_pseudo_last', s['confirmed_missing'], '对照误报', s['controls']['jaws_with_any_reported'], '/', s['controls']['jaws'])"
log PSEUDO_RETRAIN_DONE
