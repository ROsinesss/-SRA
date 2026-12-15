#!/bin/bash
# MCR² NoEMA 400 epoch
cd /path/to/mcr2diff_project
source activate mcr2diff
mkdir -p SIT/outputs/mcr2_noema_400
python train.py \
    --config SIT/configs/sit_s2_mcr2_noema.yaml \
    --output_dir SIT/outputs/mcr2_noema_400 \
    --no_wandb
