#!/bin/bash
# ============================================================================
# SiT-S/2 Baseline + MCR² 续训到 400 epochs (恒定 lr 修复版)
# 修复: CosineAnnealingLR → 恒定 lr=1e-4 (与原论文一致)
# Baseline 从 epoch 199 恢复 (epoch 218+ 已发散)
# MCR² 从 epoch 99 恢复
# ============================================================================
set -e
cd /path/to/mcr2diff_project
source activate mcr2diff 2>/dev/null || conda activate mcr2diff 2>/dev/null || true

echo "================================================================"
echo "  SiT-S/2 续训 (恒定 lr 修复版)  $(date)"
echo "================================================================"

# ---- 1. Baseline 续训 (从 epoch 199 恢复) ----
echo ""
echo "[1/2] Baseline 续训 (epoch 199→400, 恒定 lr=1e-4) ..."
echo "  开始时间: $(date)"
python train.py \
    --config SIT/configs/sit_s2_baseline.yaml \
    --output_dir SIT/outputs/sit_s2_baseline \
    --resume SIT/outputs/sit_s2_baseline/checkpoint_epoch0199.pt
echo "[1/2] Baseline 续训完成！ $(date)"

# ---- 2. MCR² 续训 (从 epoch 99 恢复) ----
echo ""
echo "[2/2] MCR² 续训 (epoch 99→400, 恒定 lr=1e-4) ..."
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
