#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai/ml
../.venv/bin/python -m dental_ai.generation.radial_diffusion train \
  --data ../data/radial/bite ../data/radial/train \
  --val ../data/radial/bite_val \
  --out ../models/generation/radial_exp3_dmrf.pt \
  --with-d --residual --margin --flow --hf-weight 0.5 \
  --epochs 25 --batch 32 --lr 2e-4 \
  > ../runs/train_exp3.log 2>&1
echo "TRAIN_EXP3_DONE" >> ../runs/train_exp3.log
