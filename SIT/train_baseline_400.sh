#!/bin/bash
# Baseline 400 epoch
cd /path/to/mcr2diff_project
source activate mcr2diff
mkdir -p SIT/outputs/sit_s2_baseline_400
python train.py \
    --config SIT/configs/sit_s2_baseline.yaml \
    --output_dir SIT/outputs/sit_s2_baseline_400 \
    --no_wandb
