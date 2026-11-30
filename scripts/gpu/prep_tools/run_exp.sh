#!/bin/bash
# Standardized paired scorecard runner vs prep_card_vol60 baseline
# Usage: bash scripts/gpu/prep_tools/run_exp.sh <exp_name> [patients=20] [extra_env_exports...]
set -e
EXP_NAME=${1:?need exp_name}
PATIENTS=${2:-20}
shift 2 || true

cd ~/zyt/dental_3d_ai
(
  cd ml
  for kv in $(docker exec dental_3d_ai-worker-1 env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_|TEMPLATE_|STYLE|LIBRARY|DIFF|OCCL|LEARNED|SHAPE)' ); do
    k=${kv%%=*}; v=${kv#*=}
    v=${v//\/models\//$(realpath ../models)/}
    export "$k=$v"
  done
  export PREP_REBUILD=vol
  for kv in "$@"; do
    export "$kv"
  done
  ../.venv/bin/python -m dental_ai.eval_prep_crown \
    --zip /home/zyt/zyt/dental_data/Bite2Text.zip \
    --seg-model ../models/segmentation/deep.pt \
    --gen-model ../models/generation/toothgen_open.pt \
    --patients "$PATIENTS" --workers 2 \
    --labels-from ../runs/crown_quality/labels --prep-sim real \
    --out "../runs/${EXP_NAME}" > "../runs/${EXP_NAME}.log" 2>&1
)
.venv/bin/python scripts/gpu/prep_tools/pair_cmp.py prep_card_vol60 "${EXP_NAME}" > "runs/${EXP_NAME}.cmp" 2>&1
.venv/bin/python scripts/gpu/prep_tools/worst.py "${EXP_NAME}" >> "runs/${EXP_NAME}.cmp" 2>&1
.venv/bin/python -c "
import csv
from collections import Counter
rows=[r for r in csv.DictReader(open('runs/${EXP_NAME}/crowns.csv')) if r['kind']=='auto' and not r.get('error')]
errs=[r for r in csv.DictReader(open('runs/${EXP_NAME}/crowns.csv')) if r.get('error')]
print('重建方式', Counter(r.get('rebuild_mode') for r in rows), '失败', Counter(r.get('rebuild_fail') for r in rows))
print('可打印', Counter(r.get('printable') for r in rows), '报错数', len(errs))
" >> "runs/${EXP_NAME}.cmp" 2>&1
echo "EXP_DONE:${EXP_NAME}" >> "runs/${EXP_NAME}.cmp"
