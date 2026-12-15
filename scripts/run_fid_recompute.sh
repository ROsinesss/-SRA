#!/bin/bash
# ============================================================================
# 补跑 FID/sFID — 已有生成样本，只需提供 real_dir
# ============================================================================
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

REAL_DIR="/path/to/home/datasets/imagenet1k/img_train"

echo "======================================================"
echo "  补跑 FID/sFID — $(date)"
echo "======================================================"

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
    OUTDIR="eval_results/${TAG}"
    if [ -d "$OUTDIR" ]; then
        # 从已有json中获取config和checkpoint信息
        CONFIG=$(python3 -c "import json; print(json.load(open('${OUTDIR}/result_${TAG}.json'))['config'])" 2>/dev/null || echo "")
        CKPT=$(python3 -c "import json; print(json.load(open('${OUTDIR}/result_${TAG}.json'))['checkpoint'])" 2>/dev/null || echo "")
        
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
                --tag "${TAG}" \
                2>&1 | tee "logs/eval_fid_${TAG}.log"
        fi
    else
        echo "[${TAG}] 跳过 (目录不存在)"
    fi
done

echo ""
echo "======================================================"
echo "  FID 补跑完成 — $(date)"
echo "======================================================"
echo ""
echo "结果汇总:"
echo "------------------------------------------------------"
printf "%-35s %8s %8s %8s\n" "Experiment" "FID" "sFID" "IS"
echo "------------------------------------------------------"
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
fid=d.get('FID') or 'N/A'
sfid=d.get('sFID') or 'N/A'
is_m=d.get('IS_mean')
is_s=d.get('IS_std')
is_str=f'{is_m:.2f}±{is_s:.2f}' if is_m else 'N/A'
fid_str=f'{fid:.2f}' if isinstance(fid,float) else fid
sfid_str=f'{sfid:.2f}' if isinstance(sfid,float) else sfid
print(f'${TAG:35s} {fid_str:>8} {sfid_str:>8} {is_str:>8}')
" 2>/dev/null
done
echo "======================================================"
