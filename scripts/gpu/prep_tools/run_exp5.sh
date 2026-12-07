#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
(
  cd ml
  for kv in $(docker exec dental_3d_ai-worker-1 env | grep -E '^(GEN_|RADIAL_|PREP_|MARGIN_|VOXEL_|TEMPLATE_|STYLE|LIBRARY|DIFF|OCCL|LEARNED|SHAPE)' ); do
    k=${kv%%=*}; v=${kv#*=}
    v=${v//\/models\//$(realpath ../models)/}
    export "$k=$v"
  done
  export PREP_REBUILD=vol
  export PREP_SDF_MODEL=/home/zyt/zyt/dental_3d_ai/models/generation/sdf_crown_exp5.pt
  ../.venv/bin/python -m dental_ai.eval_prep_crown     --zip /home/zyt/zyt/dental_data/Bite2Text.zip     --seg-model ../models/segmentation/deep.pt     --gen-model ../models/generation/toothgen_open.pt     --patients 60 --only-pids "F2002,F2046,F2084,F4649,F4753,F4814,F4992,F5032,F5113,F5279,F5335" --workers 2     --labels-from ../runs/crown_quality/labels --prep-sim real     --out ../runs/prep_card_exp5_real > ../runs/prep_card_exp5_real.log 2>&1
)
.venv/bin/python scripts/gpu/prep_tools/pair_cmp.py prep_card_vol60 prep_card_exp5_real > runs/prep_card_exp5_real.cmp 2>&1
.venv/bin/python scripts/gpu/prep_tools/worst.py prep_card_exp5_real >> runs/prep_card_exp5_real.cmp 2>&1
echo "EXP_DONE:prep_card_exp5_real" >> runs/prep_card_exp5_real.cmp
