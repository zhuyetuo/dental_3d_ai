#!/bin/bash
# 预备体评分卡（真实校准的模拟预备体，60 人），用和线上 worker 一样的环境变量（模型路径 /models → 仓库 models/）
cd ~/zyt/dental_3d_ai/ml
OUT=${1:-prep_card_live}
for kv in $(docker exec dental_3d_ai-worker-1 env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_|TEMPLATE_|STYLE|LIBRARY|DIFF|OCCL|LEARNED|SHAPE)' ); do
  k=${kv%%=*}; v=${kv#*=}
  v=${v//\/models\//$(realpath ../models)/}
  export "$k=$v"
done
env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_)' | sort > ../runs/$OUT.env
../.venv/bin/python -m dental_ai.eval_prep_crown --zip /home/zyt/zyt/dental_data/Bite2Text.zip --seg-model ../models/segmentation/deep.pt \
  --gen-model ../models/generation/toothgen_open.pt --patients 60 --labels-from ../runs/crown_quality/labels --prep-sim real \
  --out ../runs/$OUT > ../runs/$OUT.log 2>&1
echo CARD_DONE >> ../runs/$OUT.log
