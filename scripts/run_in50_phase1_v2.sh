#!/bin/bash
# ============================================================================
# ImageNet-50 Phase 1 v2: 优化版 (torch.compile + workers=0)
# Baseline + MCR² λ∈{0.003, 0.01, 0.05}, layer=7
# 每个实验 200 epochs, 训练完后评估 FID-10K
# ============================================================================
set -uo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

REAL_DIR="data/imagenet50_real"
mkdir -p logs outputs eval_results

echo "======================================================"
echo "  ImageNet-50 Phase 1 v2 (optimized) — $(date)"
echo "  torch.compile + workers=0"
echo "  Baseline + MCR² λ={0.003, 0.01, 0.05}, layer=7"
echo "  200 epochs, FID-10K"
echo "======================================================"

# 实验列表: TAG CONFIG
EXPERIMENTS=(
    "in50_s2_baseline_v2        configs/in50_s2_baseline.yaml"
    "in50_s2_mcr2_lam0003_v2    configs/in50_s2_mcr2_lam0003.yaml"
    "in50_s2_mcr2_lam001_v2     configs/in50_s2_mcr2_lam001.yaml"
    "in50_s2_mcr2_lam005_v2     configs/in50_s2_mcr2_lam005.yaml"
)

for ENTRY in "${EXPERIMENTS[@]}"; do
    TAG=$(echo "$ENTRY" | awk '{print $1}')
    CONFIG=$(echo "$ENTRY" | awk '{print $2}')
    OUTDIR="outputs/${TAG}"

    # ---- 训练 ----
    if [ -f "${OUTDIR}/checkpoint_final.pt" ]; then
        echo ""
        echo "[${TAG}] 训练已完成，跳过"
    else
        echo ""
        echo "======================================================"
        echo "[${TAG}] 训练开始 — $(date)"
        echo "======================================================"
        python train.py \
            --config "${CONFIG}" \
            --output_dir "${OUTDIR}" \
            --no_wandb \
            2>&1 | tee "logs/train_${TAG}.log"
        echo "[${TAG}] 训练完成 — $(date)"
    fi

    # ---- 评估 FID-10K ----
    CKPT=""
    if [ -f "${OUTDIR}/checkpoint_final.pt" ]; then
        CKPT="${OUTDIR}/checkpoint_final.pt"
    fi

    if [ -z "$CKPT" ]; then
        echo "[${TAG}] 找不到 checkpoint，跳过评估"
        continue
    fi

    EVAL_DIR="eval_results/${TAG}"
    if [ -f "${EVAL_DIR}/result_${TAG}.json" ]; then
        echo "[${TAG}] FID 结果已有，跳过评估"
        continue
    fi

    echo "[${TAG}] 评估 FID-10K — $(date)"
    python eval_imagenet.py \
        --config "${CONFIG}" \
        --checkpoint "${CKPT}" \
        --output_dir "${EVAL_DIR}" \
        --num_samples 10000 \
        --batch_size 64 \
        --real_dir "${REAL_DIR}" \
        --skip_pr \
        --skip_sfid \
        --tag "${TAG}" \
        2>&1 | tee "logs/eval_${TAG}.log"
    echo "[${TAG}] 评估完成 — $(date)"
done

# ---- 汇总结果 ----
echo ""
echo "======================================================"
echo "  Phase 1 v2 结果汇总 — $(date)"
echo "======================================================"
echo ""
printf "%-35s %10s %10s\n" "实验" "FID-10K" "IS"
printf "%-35s %10s %10s\n" "-----------------------------------" "----------" "----------"

for ENTRY in "${EXPERIMENTS[@]}"; do
    TAG=$(echo "$ENTRY" | awk '{print $1}')
    RESULT="eval_results/${TAG}/result_${TAG}.json"
    if [ -f "$RESULT" ]; then
        FID=$(python3 -c "import json; d=json.load(open('${RESULT}')); print(f\"{d.get('FID', 'N/A'):.2f}\" if d.get('FID') else 'N/A')" 2>/dev/null || echo "N/A")
        IS=$(python3 -c "import json; d=json.load(open('${RESULT}')); print(f\"{d.get('IS', 'N/A'):.2f}\" if d.get('IS') else 'N/A')" 2>/dev/null || echo "N/A")
        printf "%-35s %10s %10s\n" "$TAG" "$FID" "$IS"
    else
        printf "%-35s %10s %10s\n" "$TAG" "pending" "pending"
    fi
done

echo ""
echo "Phase 1 v2 完成! — $(date)"
