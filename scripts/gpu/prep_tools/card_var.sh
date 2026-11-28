#!/bin/bash
# 变体评分卡（前 N 个病人）：card_var.sh 名字 N  环境变量在调用前 export
cd ~/zyt/dental_3d_ai/ml
OUT=$1; N=${2:-20}
for kv in $(docker exec dental_3d_ai-worker-1 env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_|TEMPLATE_|STYLE|LIBRARY|DIFF|OCCL|LEARNED|SHAPE)' ); do
  k=${kv%%=*}; v=${kv#*=}
  v=${v//\/models\//$(realpath ../models)/}
  export "$k=$v"
done
../.venv/bin/python -m dental_ai.eval_prep_crown --zip /home/zyt/zyt/dental_data/Bite2Text.zip --seg-model ../models/segmentation/deep.pt \
  --gen-model ../models/generation/toothgen_open.pt --patients $N --labels-from ../runs/crown_quality/labels --prep-sim real \
  --out ../runs/$OUT > ../runs/$OUT.log 2>&1
echo CARD_DONE >> ../runs/$OUT.log
