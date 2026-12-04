#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.voxel_crown_v2 train \
  --cache data/vox_cache/train data/vox_cache_bite/train \
  --val data/vox_cache_bite/val \
  --exclude data/vox_lists/exclude_train.txt \
  --out models/generation/voxel_crown_v2.pt \
  --epochs 8 --batch-size 4 --lr 2e-4 --f0 32 --occl-w 2.0 --workers 4 --max-val 100 \
  | tee runs/train_branch_a_voxv2.log
