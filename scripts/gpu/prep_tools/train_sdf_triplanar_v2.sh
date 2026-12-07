#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.sdf_crown train \
  --cache data/vox_cache/train \
  --val data/vox_cache/val \
  --init models/generation/sdf_crown_exp5.pt \
  --out models/generation/sdf_crown_triplanar_v2.pt \
  --epochs 4 --batch 4 --lr 1.2e-4 --f0 32 --max-train 4000 --w-tri 0.35 \
  | tee runs/train_sdf_triplanar_v2.log

echo "=== Running V2 eval on same 20 val cases ==="
PYTHONPATH=ml .venv/bin/python scripts/gpu/prep_tools/eval_sdf_triplanar.py \
  --ckpt models/generation/sdf_crown_triplanar_v2.pt \
  --val data/vox_cache/val \
  --n 20 --step 0.1 \
  --out runs/eval_sdf_v2.json
