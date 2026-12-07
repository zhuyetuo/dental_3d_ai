#!/bin/bash
set -e
cd ~/zyt/dental_3d_ai
PYTHONPATH=ml .venv/bin/python -m dental_ai.generation.sdf_crown train \
  --cache data/vox_cache/train \
  --extra-cache data/vox_cache_bite/train \
  --val data/vox_cache/val \
  --init models/generation/sdf_crown_triplanar_v2.pt \
  --out models/generation/sdf_crown_128_multi.pt \
  --grid 128 --epochs 4 --batch 2 --lr 1.5e-4 --f0 32 --max-train 3500 --w-tri 0.35 \
  | tee runs/train_sdf_128_multi.log

echo "=== Eval 1: 128^3 multi-tooth on same 20 CrownFusion val cases ==="
PYTHONPATH=ml .venv/bin/python scripts/gpu/prep_tools/eval_sdf_triplanar.py \
  --ckpt models/generation/sdf_crown_128_multi.pt \
  --val data/vox_cache/val \
  --n 20 --step 0.1 \
  --out runs/eval_sdf_128_cf.json

echo "=== Eval 2: 128^3 multi-tooth on 20 Bite2Text multi-tooth val cases ==="
PYTHONPATH=ml .venv/bin/python scripts/gpu/prep_tools/eval_sdf_triplanar.py \
  --ckpt models/generation/sdf_crown_128_multi.pt \
  --val data/vox_cache_bite/val \
  --n 20 --step 0.1 \
  --out runs/eval_sdf_128_bite.json
