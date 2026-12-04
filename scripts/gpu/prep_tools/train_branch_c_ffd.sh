#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.neural_ffd train \
  --cache data/vox_cache/train data/vox_cache_bite/train \
  --exclude data/vox_lists/exclude_train.txt \
  --out models/generation/neural_ffd.pt \
  --epochs 15 --batch-size 8 --lr 3e-4 \
  | tee runs/train_branch_c_ffd.log
