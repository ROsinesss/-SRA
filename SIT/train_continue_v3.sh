#!/bin/bash
# ============================================================================
# SiT-S/2 Baseline + MCR² 续训到 400 epochs
# 新 scheduler: resume_lr=1e-5, CosineAnnealingLR(T_max=300)
# 不加载旧 optimizer/scheduler 状态，全新构建
# ============================================================================
set -e
cd /path/to/mcr2diff_project
source activate mcr2diff 2>/dev/null || conda activate mcr2diff 2>/dev/null || true

echo "================================================================"
echo "  SiT-S/2 续训 v3 (resume_lr=1e-5, 新cosine)  $(date)"
echo "================================================================"

# ---- 1. Baseline 续训 (从 epoch 99 恢复) ----
echo ""
echo "[1/2] Baseline (epoch 99→400, lr=1e-5→1e-7) ..."
echo "  开始时间: $(date)"
python train.py \
    --config SIT/configs/sit_s2_baseline.yaml \
    --output_dir SIT/outputs/sit_s2_baseline \
    --resume SIT/outputs/sit_s2_baseline/checkpoint_epoch0099.pt
echo "[1/2] Baseline 完成！ $(date)"

# ---- 2. MCR² 续训 (从 epoch 99 恢复) ----
echo ""
echo "[2/2] MCR² (epoch 99→400, lr=1e-5→1e-7) ..."
echo "  开始时间: $(date)"
python train.py \
    --config SIT/configs/sit_s2_mcr2.yaml \
    --output_dir SIT/outputs/sit_s2_mcr2 \
    --resume SIT/outputs/sit_s2_mcr2/checkpoint_epoch0099.pt
echo "[2/2] MCR² 完成！ $(date)"

echo ""
echo "================================================================"
echo "  全部续训完成！ $(date)"
echo "================================================================"
