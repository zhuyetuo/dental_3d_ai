#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
DATA=~/zyt/dental_data/crownfusion/CrownFusion

export PREP_OUTER=learned
export PREP_OUTER_STYLE=natural
export PREP_SHAPE_MODEL=$PWD/models/generation/toothgen_local.pt
export CONTEXT_LOCAL=1
export PREP_VOXEL_MODEL=$PWD/models/generation/voxel_crown.pt
export RADIAL_MODEL=$PWD/models/generation/radial_diffusion.pt
export RADIAL_MODEL_TERMINAL=$PWD/models/generation/radial_diffusion_terminal.pt
export RADIAL_STYLE=design
export RADIAL_STYLE_W=1
export PREP_REBUILD=vol

echo "=== 1. Baseline (live env: RADIAL_SMOOTH=0.8, LATERAL=2.0, CLIP_K=0.0) on 12 real CF cases ==="
RADIAL_SMOOTH=0.8 RADIAL_DETAIL_GAIN=1.0 REBUILD_CONTACT_LATERAL=2.0 REBUILD_CONTACT_CLIP_K=0.0 \
  PYTHONPATH=ml .venv/bin/python -m dental_ai.eval_real_crown gen \
  --data "$DATA" --split test --n 12 --out runs/real/ab_base

echo "=== 2. Candidate (RADIAL_SMOOTH=0.3, DETAIL_GAIN=1.2, LATERAL=3.2, CLIP_K=0.25) on same 12 real CF cases ==="
RADIAL_SMOOTH=0.3 RADIAL_DETAIL_GAIN=1.2 REBUILD_CONTACT_LATERAL=3.2 REBUILD_CONTACT_CLIP_K=0.25 \
  PYTHONPATH=ml .venv/bin/python -m dental_ai.eval_real_crown gen \
  --data "$DATA" --split test --n 12 --out runs/real/ab_polish

echo "=== 3. Score & compare ==="
PYTHONPATH=ml .venv/bin/python -m dental_ai.eval_real_crown score \
  --data "$DATA" --runs runs/real/ab_base runs/real/ab_polish --out runs/real/cmp_ab_polish
cat runs/real/cmp_ab_polish/summary.json 2>/dev/null || ls -la runs/real/cmp_ab_polish/
