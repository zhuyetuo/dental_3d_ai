#!/bin/bash
# 体积法 20 人评分卡，和 rb0（重建关）成对比（--workers 2 避免 4 进程并发挤爆 24G 显存）
cd ~/zyt/dental_3d_ai
.venv/bin/python -m py_compile ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/volumetric.py || exit 1
(
  cd ml
  for kv in $(docker exec dental_3d_ai-worker-1 env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_|TEMPLATE_|STYLE|LIBRARY|DIFF|OCCL|LEARNED|SHAPE)' ); do
    k=${kv%%=*}; v=${kv#*=}
    v=${v//\/models\//$(realpath ../models)/}
    export "$k=$v"
  done
  export PREP_REBUILD=vol
  ../.venv/bin/python -m dental_ai.eval_prep_crown --zip /home/zyt/zyt/dental_data/Bite2Text.zip --seg-model ../models/segmentation/deep.pt \
    --gen-model ../models/generation/toothgen_open.pt --patients ${1:-20} --workers 2 --labels-from ../runs/crown_quality/labels --prep-sim real \
    --out ../runs/prep_card_vol > ../runs/prep_card_vol.log 2>&1
)
.venv/bin/python scripts/gpu/prep_tools/pair_cmp.py prep_card_rb0 prep_card_vol > runs/prep_card_vol.cmp 2>&1
.venv/bin/python scripts/gpu/prep_tools/worst.py prep_card_vol >> runs/prep_card_vol.cmp 2>&1
.venv/bin/python -c "
import csv
rows=[r for r in csv.DictReader(open('runs/prep_card_vol/crowns.csv')) if r['kind']=='auto' and not r['error']]
errs=[r for r in csv.DictReader(open('runs/prep_card_vol/crowns.csv')) if r.get('error')]
from collections import Counter
print('重建方式', Counter(r.get('rebuild_mode') for r in rows), '失败', Counter(r.get('rebuild_fail') for r in rows))
print('可打印', Counter(r.get('printable') for r in rows), '报错数', len(errs))
" >> runs/prep_card_vol.cmp 2>&1
echo VOL_CARD_DONE >> runs/prep_card_vol.cmp
