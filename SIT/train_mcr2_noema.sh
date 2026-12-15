#!/bin/bash
# MCR² NoEMA (直接累积 Gram) 训练脚本
# SiT-S/2, ImageNet 256×256, 100 epochs

cd /path/to/mcr2diff_project

source activate mcr2diff

mkdir -p SIT/logs SIT/outputs/mcr2_noema

python train.py \
    --config SIT/configs/sit_s2_mcr2_noema.yaml \
    --output_dir SIT/outputs/mcr2_noema \
    --no_wandb
