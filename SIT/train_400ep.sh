#!/bin/bash
# Baseline + MCR² NoEMA 400 epoch 串行训练
# SiT-S/2, ImageNet 256×256

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p SIT/logs SIT/outputs/sit_s2_baseline_400 SIT/outputs/mcr2_noema_400

echo "========================================"
echo "  [1/2] Baseline 400 epoch  $(date)"
echo "========================================"
python train.py \
    --config SIT/configs/sit_s2_baseline.yaml \
    --output_dir SIT/outputs/sit_s2_baseline_400 \
    --no_wandb

echo ""
echo "========================================"
echo "  [2/2] MCR² NoEMA 400 epoch  $(date)"
echo "========================================"
python train.py \
    --config SIT/configs/sit_s2_mcr2_noema.yaml \
    --output_dir SIT/outputs/mcr2_noema_400 \
    --no_wandb

echo ""
echo "========================================"
echo "  全部完成!  $(date)"
echo "========================================"
