#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.voxel_crown train \
  --cache data/vox_cache/train data/vox_cache_bite/train \
  --val data/vox_cache_bite/val \
  --init models/generation/voxel_crown.pt \
  --exclude data/vox_lists/exclude_train.txt \
  --out models/generation/voxel_crown_multi.pt \
  --epochs 4 --batch-size 4 --lr 1.5e-4 --f0 32 --refine-from 0 --occl-w 2.0 --workers 4 --max-val 100 \
  | tee runs/train_voxel_multi.log
