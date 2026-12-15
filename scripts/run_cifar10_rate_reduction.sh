#!/bin/bash
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs outputs eval_results

TAG="cifar10_rate_reduction_100_seed42"
CONFIG="configs/cifar10_rate_reduction_100.yaml"

echo "[rate-reduction] start: $(date)"

echo "[rate-reduction] train"
python train.py \
  --config "${CONFIG}" \
  --output_dir "outputs/${TAG}" \
  --no_wandb \
  > "logs/${TAG}_train.log" 2>&1

echo "[rate-reduction] eval"
python eval_model.py \
  --ckpt "outputs/${TAG}/checkpoint_final.pt" \
  --config "${CONFIG}" \
  --tag "${TAG}" \
  --num_fid 10000 \
  --skip_grid \
  > "logs/${TAG}_eval.log" 2>&1

echo "[rate-reduction] done: $(date)"
