#!/bin/bash
# ============================================================================
# SiT-S/2 Baseline + MCR² 续训到 400 epochs
# ============================================================================
set -e
cd /path/to/mcr2diff_project
source activate mcr2diff 2>/dev/null || conda activate mcr2diff 2>/dev/null || true

echo "================================================================"
echo "  SiT-S/2 续训 100→400 epochs  $(date)"
echo "================================================================"

# ---- 1. Baseline 续训 ----
echo ""
echo "[1/2] Baseline 续训 (epoch 100→400) ..."
echo "  开始时间: $(date)"
python train.py \
    --config SIT/configs/sit_s2_baseline.yaml \
    --output_dir SIT/outputs/sit_s2_baseline \
    --resume SIT/outputs/sit_s2_baseline/checkpoint_final.pt
echo "[1/2] Baseline 续训完成！ $(date)"

# ---- 2. MCR² 续训 ----
echo ""
echo "[2/2] MCR² 续训 (epoch 100→400) ..."
echo "  开始时间: $(date)"
python train.py \
    --config SIT/configs/sit_s2_mcr2.yaml \
    --output_dir SIT/outputs/sit_s2_mcr2 \
    --resume SIT/outputs/sit_s2_mcr2/checkpoint_final.pt
echo "[2/2] MCR² 续训完成！ $(date)"

echo ""
echo "================================================================"
echo "  全部续训完成！ $(date)"
echo "================================================================"
