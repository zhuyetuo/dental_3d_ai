#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai/ml
../.venv/bin/python -m dental_ai.generation.radial_diffusion train \
  --data ../data/radial/cf_train ../data/radial/bite \
  --val ../data/radial/bite_val \
  --init ../models/generation/radial_exp3_dmrf.pt \
  --out ../models/generation/radial_exp4_tech.pt \
  --with-d --residual --margin --flow --hf-weight 0.5 \
  --epochs 6 --batch 32 --lr 8e-5 \
  > ../runs/train_exp4.log 2>&1
echo "TRAIN_EXP4_DONE" >> ../runs/train_exp4.log
