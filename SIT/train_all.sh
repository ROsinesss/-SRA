#!/bin/bash
# ============================================================================
# SiT-S/2 三模型串行训练脚本
# Baseline → MCR² → D&D (InfoNCE)
# 用法: nohup bash SIT/train_all.sh > SIT/logs/train_all.log 2>&1 &
# ============================================================================

set -e
cd /path/to/mcr2diff_project
source activate mcr2diff

echo "================================================================"
echo "[$(date)] SiT-S/2 训练开始"
echo "================================================================"

# ---------- 1. Baseline ----------
echo ""
echo "[$(date)] [1/3] 启动 SiT-S/2 Baseline 训练..."
python train.py \
    --config SIT/configs/sit_s2_baseline.yaml \
    --output_dir SIT/outputs/sit_s2_baseline \
    --no_wandb \
    2>&1 | tee SIT/logs/train_baseline.log
echo "[$(date)] [1/3] Baseline 训练完成！"

# ---------- 2. D&D (InfoNCE / Dispersion) → 先验证 D&D 效果 ----------
echo ""
echo "[$(date)] [2/3] 启动 SiT-S/2 D&D (Dispersion) 训练..."
python train.py \
    --config SIT/configs/sit_s2_infonce.yaml \
    --output_dir SIT/outputs/sit_s2_infonce \
    --no_wandb \
    2>&1 | tee SIT/logs/train_infonce.log
echo "[$(date)] [2/3] D&D 训练完成！"

# ---------- 3. MCR² ----------
echo ""
echo "[$(date)] [3/3] 启动 SiT-S/2 MCR² 训练..."
python train.py \
    --config SIT/configs/sit_s2_mcr2.yaml \
    --output_dir SIT/outputs/sit_s2_mcr2 \
    --no_wandb \
    2>&1 | tee SIT/logs/train_mcr2.log
echo "[$(date)] [3/3] MCR² 训练完成！"

echo ""
echo "================================================================"
echo "[$(date)] 全部三模型训练完成！"
echo "================================================================"
