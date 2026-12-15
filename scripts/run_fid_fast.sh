#!/bin/bash
# ============================================================================
# 快速补跑剩余 MCR² FID/sFID (跳过 Precision & Recall)
# ============================================================================
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

REAL_DIR="/path/to/home/datasets/imagenet1k/img_train"

echo "======================================================"
echo "  快速补跑 FID (skip P&R) — $(date)"
echo "======================================================"

for TAG in \
    imagenet_s2_mcr2_layer7_ep20 \
    imagenet_s2_mcr2_layer7_ep40 \
    imagenet_s2_mcr2_layer7_ep60 \
    imagenet_s2_mcr2_layer7_ep80 \
    imagenet_s2_mcr2_layer7_ep100 \
; do
    OUTDIR="eval_results/${TAG}"
    RESULT="${OUTDIR}/result_${TAG}.json"

    # 跳过已有FID结果的
    if [ -f "$RESULT" ]; then
        HAS_FID=$(python3 -c "import json; d=json.load(open('$RESULT')); print('yes' if d.get('FID') and d['FID'] is not None else 'no')" 2>/dev/null)
        if [ "$HAS_FID" = "yes" ]; then
            echo "[${TAG}] 已有 FID，跳过"
            continue
        fi
    fi

    CONFIG=$(python3 -c "import json; print(json.load(open('$RESULT'))['config'])" 2>/dev/null || echo "")
    CKPT=$(python3 -c "import json; print(json.load(open('$RESULT'))['checkpoint'])" 2>/dev/null || echo "")

    if [ -n "$CONFIG" ] && [ -n "$CKPT" ]; then
        echo ""
        echo "[${TAG}] 补跑 FID/sFID — $(date)"
        python eval_imagenet.py \
            --config "$CONFIG" \
            --checkpoint "$CKPT" \
            --output_dir "$OUTDIR" \
            --num_samples 50000 \
            --batch_size 64 \
            --real_dir "$REAL_DIR" \
            --skip_generation \
            --skip_pr \
            --tag "${TAG}" \
            2>&1 | tee "logs/eval_fid_fast_${TAG}.log"
    fi
done

echo ""
echo "======================================================"
echo "  全部完成 — $(date)"
echo "======================================================"
echo ""
printf "%-40s %8s %8s %8s\n" "Experiment" "FID" "sFID" "IS"
echo "--------------------------------------------------------------"
for TAG in \
    imagenet_s2_baseline_ep20 \
    imagenet_s2_baseline_ep40 \
    imagenet_s2_baseline_ep60 \
    imagenet_s2_baseline_ep80 \
    imagenet_s2_baseline_ep100 \
    imagenet_s2_mcr2_layer7_ep20 \
    imagenet_s2_mcr2_layer7_ep40 \
    imagenet_s2_mcr2_layer7_ep60 \
    imagenet_s2_mcr2_layer7_ep80 \
    imagenet_s2_mcr2_layer7_ep100 \
; do
    f="eval_results/${TAG}/result_${TAG}.json"
    [ -f "$f" ] && python3 -c "
import json; d=json.load(open('$f'))
fid=d.get('FID')
sfid=d.get('sFID')
is_m=d.get('IS_mean')
fid_s=f'{fid:.2f}' if isinstance(fid,(int,float)) and fid is not None else 'N/A'
sfid_s=f'{sfid:.2f}' if isinstance(sfid,(int,float)) and sfid is not None else 'N/A'
is_s=f'{is_m:.2f}' if is_m else 'N/A'
print(f'$TAG  {fid_s:>8} {sfid_s:>8} {is_s:>8}')
" 2>/dev/null
done
echo "=============================================================="
