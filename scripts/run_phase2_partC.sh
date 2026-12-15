#!/bin/bash
# ============================================================================
# Part C: EMA Gram layer=7 λ 消融实验 (100ep × 5 个 λ 值)
# 在 Part A + Part B 完成后运行
# ============================================================================
set -e

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs eval_results

echo "========================================"
echo " Part C: EMA layer=7 λ 消融 (100ep)"
echo " 开始时间: $(date)"
echo "========================================"

# λ 值列表: 0.01, 0.05, 0.1, 0.5, 1.0
LAMBDAS=("001" "005" "01" "05" "10")
LAMBDA_VALS=("0.01" "0.05" "0.1" "0.5" "1.0")

for i in "${!LAMBDAS[@]}"; do
    lam="${LAMBDAS[$i]}"
    lam_val="${LAMBDA_VALS[$i]}"
    config="configs/cifar10_mcr2_ema_layer7_lam${lam}_100.yaml"
    outdir="outputs/cifar10_mcr2_ema_layer7_lam${lam}_100"
    tag="ema_layer7_lam${lam}_100ep"

    echo ""
    echo "[C-$((i+1))] EMA layer7 λ=${lam_val} 训练开始 $(date)"
    python train.py \
        --config "${config}" \
        --output_dir "${outdir}" \
        --no_wandb \
        > "logs/train_ema_layer7_lam${lam}_100.log" 2>&1
    echo "[C-$((i+1))] EMA layer7 λ=${lam_val} 训练完成, 开始评估 $(date)"

    python eval_model.py \
        --ckpt "${outdir}/checkpoint_final.pt" \
        --config "${config}" \
        --tag "${tag}" \
        --skip_grid \
        > "logs/eval_ema_layer7_lam${lam}_100.log" 2>&1
    echo "[C-$((i+1))] EMA layer7 λ=${lam_val} 评估完成 $(date)"
done

# ---- λ 消融结果汇总 ----
echo ""
echo "========================================"
echo " Part C λ 消融结果汇总"
echo "========================================"
BEST_FID=999
BEST_LAM=""
BEST_CKPT=""
BEST_CFG=""

for lam in "${LAMBDAS[@]}"; do
    f="eval_results/result_ema_layer7_lam${lam}_100ep.txt"
    if [ -f "$f" ]; then
        fid=$(grep "^fid:" "$f" | awk '{print $2}')
        tag=$(grep "^tag:" "$f" | awk '{print $2}')
        echo "  ${fid}  ${tag}"
        if [ "$(echo "$fid < $BEST_FID" | bc -l)" -eq 1 ]; then
            BEST_FID=$fid
            BEST_LAM=$lam
            BEST_CKPT="outputs/cifar10_mcr2_ema_layer7_lam${lam}_100/checkpoint_final.pt"
            BEST_CFG="configs/cifar10_mcr2_ema_layer7_lam${lam}_100.yaml"
        fi
    fi
done

echo ""
echo "最佳 λ: lam=${BEST_LAM} (FID=${BEST_FID})"

# ---- 对最佳 λ 做 CFG sweep ----
if [ -n "$BEST_CKPT" ] && [ -f "$BEST_CKPT" ]; then
    echo ""
    echo "[CFG] 对最佳 EMA layer7 (lam=${BEST_LAM}) 做 CFG 扫描..."
    for cfg in 1.5 2.0 3.0; do
        tag="best_ema_layer7_lam${BEST_LAM}_cfg${cfg}"
        echo "[CFG] cfg=${cfg} 开始 $(date)"
        python eval_model.py \
            --ckpt "$BEST_CKPT" \
            --config "$BEST_CFG" \
            --tag "$tag" \
            --cfg_scale ${cfg} \
            --skip_grid \
            > "logs/eval_${tag}.log" 2>&1
        echo "[CFG] cfg=${cfg} 完成 $(date)"
    done
fi

# ---- 最终汇总 ----
echo ""
echo "========================================"
echo " Part C 完成! $(date)"
echo "========================================"
echo ""
echo "=== EMA layer7 λ 消融 ==="
for lam in "${LAMBDAS[@]}"; do
    f="eval_results/result_ema_layer7_lam${lam}_100ep.txt"
    [ -f "$f" ] && echo "  $(grep '^fid:' "$f" | awk '{print $2}')  lam=${lam}"
done | sort -n

echo ""
echo "=== 最佳 λ + CFG ==="
for f in eval_results/result_best_ema_layer7_*.txt; do
    [ -f "$f" ] && echo "  $(grep '^fid:' "$f" | awk '{print $2}')  $(grep '^tag:' "$f" | awk '{print $2}')"
done | sort -n

echo ""
echo "=== 历史对比 ==="
echo "  EMA layer2 ep99 (旧):  $(grep '^fid:' eval_results/result_ema_gram_ep99.txt 2>/dev/null | awk '{print $2}')"
echo "  EMA layer2 ep299 (旧): $(grep '^fid:' eval_results/result_ema_gram_ep299.txt 2>/dev/null | awk '{print $2}')"
echo "  NoEMA layer7 100ep:    52.15"
echo "  Baseline 100ep:        54.93"
echo "  Baseline 300ep:        $(grep '^fid:' eval_results/result_baseline_300ep_seed42.txt 2>/dev/null | awk '{print $2}')"
