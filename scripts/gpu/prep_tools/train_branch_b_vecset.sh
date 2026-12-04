#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
echo "=== Stage 1: CrownVecSetVAE ==="
PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.vecset_dit train-vae \
  --cache data/vox_cache/train data/vox_cache_bite/train \
  --exclude data/vox_lists/exclude_train.txt \
  --out models/generation/vecset_vae.pt \
  --epochs 12 --batch-size 8 --lr 3e-4 \
  | tee runs/train_branch_b_vae.log

echo "=== Stage 2: CrownCondDiT (Rectified Flow) ==="
PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.vecset_dit train-dit \
  --cache data/vox_cache/train data/vox_cache_bite/train \
  --vae models/generation/vecset_vae.pt \
  --exclude data/vox_lists/exclude_train.txt \
  --out models/generation/vecset_dit.pt \
  --epochs 20 --batch-size 8 --lr 2e-4 \
  | tee runs/train_branch_b_dit.log
