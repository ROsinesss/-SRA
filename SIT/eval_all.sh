#!/bin/bash
# ============================================================================
# SiT-S/2 三模型全面评估
# ============================================================================
set -e
cd /path/to/mcr2diff_project

REAL_DIR="/path/to/home/datasets/imagenet1k/img_train"
NUM_SAMPLES=10000
BATCH_SIZE=32

echo "================================================================"
echo "  SiT-S/2 全模型评估  $(date)"
echo "================================================================"

# ---- 1. MCR² (需要生成样本) ----
echo ""
echo "[1/3] 评估 MCR² ..."
python eval_imagenet.py \
    --config SIT/configs/sit_s2_mcr2.yaml \
    --checkpoint SIT/outputs/sit_s2_mcr2/checkpoint_final.pt \
    --output_dir result/SIT-S2/mcr2 \
    --tag sit_s2_mcr2 \
    --num_samples $NUM_SAMPLES \
    --batch_size $BATCH_SIZE \
    --real_dir "$REAL_DIR" \
    --skip_sfid --skip_pr
echo "[1/3] MCR² 评估完成！ $(date)"

# ---- 2. Baseline (已有样本，重算FID) ----
echo ""
echo "[2/3] 重算 Baseline FID ..."
python eval_imagenet.py \
    --config SIT/configs/sit_s2_baseline.yaml \
    --checkpoint SIT/outputs/sit_s2_baseline/checkpoint_final.pt \
    --output_dir result/SIT-S2/baseline \
    --tag sit_s2_baseline \
    --num_samples $NUM_SAMPLES \
    --batch_size $BATCH_SIZE \
    --real_dir "$REAL_DIR" \
    --skip_generation \
    --skip_sfid --skip_pr
echo "[2/3] Baseline 重算完成！ $(date)"

# ---- 3. D&D/InfoNCE (已有样本，重算FID) ----
echo ""
echo "[3/3] 重算 D&D FID ..."
python eval_imagenet.py \
    --config SIT/configs/sit_s2_infonce.yaml \
    --checkpoint SIT/outputs/sit_s2_infonce/checkpoint_final.pt \
    --output_dir result/SIT-S2/infonce \
    --tag sit_s2_infonce \
    --num_samples $NUM_SAMPLES \
    --batch_size $BATCH_SIZE \
    --real_dir "$REAL_DIR" \
    --skip_generation \
    --skip_sfid --skip_pr
echo "[3/3] D&D 重算完成！ $(date)"

# ---- 汇总结果 ----
echo ""
echo "================================================================"
echo "  所有评估完成  $(date)"
echo "================================================================"
echo ""
echo "结果文件:"
for f in result/SIT-S2/*/result_sit_s2_*.json; do
    echo "  $f"
    cat "$f"
    echo ""
done
