#!/bin/bash
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs outputs eval_results

echo "[phase1] start: $(date)"

echo "[phase1] baseline train"
python train.py \
  --config configs/cifar10_baseline_100.yaml \
  --output_dir outputs/cifar10_baseline_100_seed42 \
  --no_wandb \
  > logs/cifar10_baseline_100_seed42_train.log 2>&1

echo "[phase1] baseline eval"
python eval_model.py \
  --ckpt outputs/cifar10_baseline_100_seed42/checkpoint_final.pt \
  --config configs/cifar10_baseline_100.yaml \
  --tag cifar10_baseline_100_seed42 \
  --num_fid 10000 \
  --skip_grid \
  > logs/cifar10_baseline_100_seed42_eval.log 2>&1

echo "[phase1] mcr2_noema train"
python train.py \
  --config configs/cifar10_mcr2_noema_adaptive_100.yaml \
  --output_dir outputs/cifar10_mcr2_noema_adaptive_100_seed42 \
  --no_wandb \
  > logs/cifar10_mcr2_noema_adaptive_100_seed42_train.log 2>&1

echo "[phase1] mcr2_noema eval"
python eval_model.py \
  --ckpt outputs/cifar10_mcr2_noema_adaptive_100_seed42/checkpoint_final.pt \
  --config configs/cifar10_mcr2_noema_adaptive_100.yaml \
  --tag cifar10_mcr2_noema_adaptive_100_seed42 \
  --num_fid 10000 \
  --skip_grid \
  > logs/cifar10_mcr2_noema_adaptive_100_seed42_eval.log 2>&1

echo "[phase1] done: $(date)"