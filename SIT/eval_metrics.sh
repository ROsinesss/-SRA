#!/bin/bash
# ============================================================================
# 重算所有模型的 FID + IS（跳过样本生成）
# ============================================================================
set -e
cd /path/to/mcr2diff_project

REAL_DIR="/path/to/home/datasets/imagenet1k/img_train"
NUM_SAMPLES=10000
BATCH_SIZE=32

echo "================================================================"
echo "  SiT-S/2 指标重算（跳过生成）  $(date)"
echo "================================================================"

# ---- 1. MCR² ----
echo ""
echo "[1/3] MCR² 指标计算 ..."
python eval_imagenet.py \
    --config SIT/configs/sit_s2_mcr2.yaml \
    --checkpoint SIT/outputs/sit_s2_mcr2/checkpoint_final.pt \
    --output_dir result/SIT-S2/mcr2 \
    --tag sit_s2_mcr2 \
    --num_samples $NUM_SAMPLES \
    --batch_size $BATCH_SIZE \
    --real_dir "$REAL_DIR" \
    --skip_generation \
    --skip_sfid --skip_pr
echo "[1/3] MCR² 完成！ $(date)"

# ---- 2. Baseline ----
echo ""
echo "[2/3] Baseline 指标计算 ..."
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
echo "[2/3] Baseline 完成！ $(date)"

# ---- 3. D&D ----
echo ""
echo "[3/3] D&D 指标计算 ..."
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
echo "[3/3] D&D 完成！ $(date)"

# ---- 汇总 ----
echo ""
echo "================================================================"
echo "  全部完成！  $(date)"
echo "================================================================"
for f in result/SIT-S2/*/result_sit_s2_*.json; do
    echo ""
    echo "--- $(basename $f) ---"
    cat "$f"
done
