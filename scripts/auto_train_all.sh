#!/bin/bash
# ============================================================================
# 自动等待 VAE 编码完成后启动全部 ImageNet 训练
# 使用 nohup + disown 分离终端，关机安全
#
# 使用方式:
#   nohup bash scripts/auto_train_all.sh > logs/auto_train.log 2>&1 &
#   disown
# ============================================================================
set -e

source activate mcr2diff
cd /path/to/mcr2diff_project
mkdir -p logs

echo "======================================================"
echo "  MCR²-Diffusion ImageNet 自动训练管线"
echo "  启动时间: $(date)"
echo "======================================================"

# ---- Step 0: 等待 VAE 编码完成 ----
LATENT_FILE="data/imagenet_latents/latents.npy"
if [ -f "${LATENT_FILE}" ]; then
    echo "[跳过] VAE 编码已完成: $(ls -lh ${LATENT_FILE} | awk '{print $5}')"
else
    echo "[等待] VAE 编码完成中..."
    while [ ! -f "${LATENT_FILE}" ]; do
        sleep 60
        # 检查编码进程是否还活着
        if ! pgrep -f "encode_imagenet" > /dev/null 2>&1; then
            # 进程退出后再等10秒，给文件系统刷新时间
            sleep 10
            if [ ! -f "${LATENT_FILE}" ]; then
                echo "[错误] VAE 编码进程已退出但 latents.npy 不存在!"
                echo "  请检查 logs/encode_vae.log"
                exit 1
            fi
        fi
        # 显示进度
        PROGRESS=$(cat logs/encode_vae.log 2>/dev/null | tr '\r' '\n' | grep "编码进度" | tail -1)
        echo "  $(date '+%H:%M:%S') ${PROGRESS}"
    done
    echo "[完成] VAE 编码已完成 $(date)"
    echo "  $(ls -lh ${LATENT_FILE})"
fi

# ---- 训练函数 ----
run_train() {
    local exp_name="$1"
    local config="$2"
    local output_dir="$3"

    echo ""
    echo "======================================================"
    echo "  [${exp_name}] 开始训练 $(date)"
    echo "  配置: ${config}"
    echo "  输出: ${output_dir}"
    echo "======================================================"

    python train.py \
        --config "${config}" \
        --output_dir "${output_dir}" \
        2>&1 | tee "logs/train_${exp_name}.log"

    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "[错误] ${exp_name} 训练失败 (exit code: ${EXIT_CODE})"
        echo "  继续下一个实验..."
    else
        echo "[完成] ${exp_name} 训练完成 $(date)"
    fi
}

# ---- 评估函数 ----
run_eval() {
    local exp_name="$1"
    local config="$2"
    local ckpt="$3"

    if [ ! -f "${ckpt}" ]; then
        echo "  [跳过] ${ckpt} 不存在"
        return
    fi

    echo "  [评估] ${exp_name} ..."
    python eval_imagenet.py \
        --config "${config}" \
        --checkpoint "${ckpt}" \
        --output_dir "eval_results" \
        --num_samples 50000 \
        --batch_size 64 \
        --tag "${exp_name}" \
        2>&1 | tee "logs/eval_${exp_name}.log"
}

# ===========================================================================
# DiT (DDPM, epsilon) × 3
# ===========================================================================
echo ""
echo "########################################################"
echo "  === Phase 1: DiT (DDPM) 实验 ==="
echo "########################################################"

run_train "dit_baseline" \
    "configs/imagenet_dit_baseline.yaml" \
    "outputs/imagenet_dit_baseline"

run_train "dit_infonce" \
    "configs/imagenet_dit_infonce.yaml" \
    "outputs/imagenet_dit_infonce"

run_train "dit_mcr2" \
    "configs/imagenet_dit_mcr2.yaml" \
    "outputs/imagenet_dit_mcr2"

# ===========================================================================
# SiT (Flow Matching, velocity) × 3
# ===========================================================================
echo ""
echo "########################################################"
echo "  === Phase 2: SiT (Flow Matching) 实验 ==="
echo "########################################################"

run_train "sit_baseline" \
    "configs/imagenet_sit_baseline.yaml" \
    "outputs/imagenet_sit_baseline"

run_train "sit_infonce" \
    "configs/imagenet_sit_infonce.yaml" \
    "outputs/imagenet_sit_infonce"

run_train "sit_mcr2" \
    "configs/imagenet_sit_mcr2.yaml" \
    "outputs/imagenet_sit_mcr2"

# ===========================================================================
# 全部评估
# ===========================================================================
echo ""
echo "########################################################"
echo "  === Phase 3: 评估所有最终检查点 ==="
echo "########################################################"

for paradigm in dit sit; do
    for loss in baseline infonce mcr2; do
        exp="${paradigm}_${loss}"
        run_eval "${exp}_final" \
            "configs/imagenet_${exp}.yaml" \
            "outputs/imagenet_${exp}/checkpoint_final.pt"
    done
done

# ===========================================================================
# 汇总
# ===========================================================================
echo ""
echo "============================================================"
echo "  全部实验完成!"
echo "  结束时间: $(date)"
echo ""
echo "  训练日志: logs/train_*.log"
echo "  评估日志: logs/eval_*.log"
echo ""

if [ -d "eval_results" ]; then
    echo "  评估结果:"
    echo "------------------------------------------------------------"
    for f in eval_results/result_*.json; do
        if [ -f "$f" ]; then
            TAG=$(python -c "import json; d=json.load(open('$f')); print(d.get('tag','?'))")
            FID=$(python -c "import json; d=json.load(open('$f')); print(d.get('FID','N/A'))")
            IS=$(python -c "import json; d=json.load(open('$f')); print(f\"{d.get('IS_mean','?')} ± {d.get('IS_std','?')}\")")
            echo "  ${TAG}: FID=${FID}, IS=${IS}"
        fi
    done
fi
echo "============================================================"
