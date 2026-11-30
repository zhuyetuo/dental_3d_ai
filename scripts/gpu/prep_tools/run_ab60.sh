#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai

echo "=== [1/2] Starting Plan A (Exp 3c, 60 patients) at $(date) ==="
bash scripts/gpu/prep_tools/run_exp.sh prep_card_exp3c_60 60 \
  PREP_OUTER_MODEL=/home/zyt/zyt/dental_3d_ai/models/generation/radial_exp3_dmrf.pt \
  PREP_OUTER_REFINE=0.6 \
  RADIAL_NO_MARGIN=1

echo "=== [2/2] Starting Plan B (Exp 4, 60 patients) at $(date) ==="
bash scripts/gpu/prep_tools/run_exp.sh prep_card_exp4_60 60 \
  PREP_OUTER_MODEL=/home/zyt/zyt/dental_3d_ai/models/generation/radial_exp4_tech.pt \
  PREP_OUTER_REFINE=0.6 \
  RADIAL_NO_MARGIN=1

echo "=== Direct head-to-head A vs B (60 patients) ==="
.venv/bin/python scripts/gpu/prep_tools/pair_cmp.py prep_card_exp3c_60 prep_card_exp4_60 > runs/prep_card_ab60_h2h.cmp 2>&1
echo "AB60_ALL_DONE at $(date)" >> runs/prep_card_ab60_h2h.cmp
