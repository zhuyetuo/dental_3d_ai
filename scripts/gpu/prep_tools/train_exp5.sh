#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai/ml
../.venv/bin/python -m dental_ai.generation.sdf_crown train \
  --cache ../data/vox_cache/train \
  --val ../data/vox_cache/val \
  --out ../models/generation/sdf_crown_exp5.pt \
  --epochs 8 --batch 4 --lr 3e-4 --f0 32 --max-train 4000 \
  > ../runs/train_exp5.log 2>&1
echo "TRAIN_EXP5_DONE" >> ../runs/train_exp5.log
