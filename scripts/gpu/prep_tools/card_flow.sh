#!/bin/bash
# 预备体评分卡：线上 worker 的环境变量 + 额外的 KEY=VAL（如 PREP_FLOW_MODEL=...），成对比较用
#   bash card_flow.sh <out> <patients> [KEY=VAL ...]
cd ~/zyt/dental_3d_ai/ml
OUT=$1; N=$2; shift 2
for kv in $(docker exec dental_3d_ai-worker-1 env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_|TEMPLATE_|STYLE|LIBRARY|DIFF|OCCL|LEARNED|SHAPE|REBUILD_)' ); do
  k=${kv%%=*}; v=${kv#*=}
  v=${v//\/models\//$(realpath ../models)/}
  export "$k=$v"
done
for kv in "$@"; do export "$kv"; done
env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_|FLOW_|REBUILD_)' | sort > ../runs/$OUT.env
../.venv/bin/python -m dental_ai.eval_prep_crown --zip /home/zyt/zyt/dental_data/Bite2Text.zip --seg-model ../models/segmentation/deep.pt \
  --gen-model ../models/generation/toothgen_open.pt --patients $N --workers ${CARD_WORKERS:-8} --labels-from ../runs/crown_quality/labels --prep-sim real \
  --out ../runs/$OUT > ../runs/$OUT.log 2>&1
echo CARD_DONE >> ../runs/$OUT.log
