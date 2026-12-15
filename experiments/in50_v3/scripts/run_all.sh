#!/bin/bash
# ============================================================================
# IN50 v3 — 全量训练脚本
# 修正: beta2=0.999, constant LR, fused AdamW, max-autotune
# 4 实验串行: baseline → MCR² λ=0.01 → λ=0.05 → λ=0.1
# 每 50 epoch 保存 checkpoint, 每 200 epoch 做 FID 评估
# 预计: ~22s/epoch × 1000ep × 4 = ~24h
# ============================================================================

set -o pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_DIR="${PROJECT_ROOT}/experiments/in50_v3"
PYTHON="${HOME}/miniconda3/envs/mcr2diff/bin/python"
REAL_DIR="${PROJECT_ROOT}/data/imagenet50_real"

cd "${PROJECT_ROOT}" || exit 1

# 时间戳
timestamp() { date "+%Y-%m-%d %H:%M:%S"; }

echo "============================================================"
echo "  IN50 v3 训练开始 — $(timestamp)"
echo "  Python: python"
echo "  Project: ${PROJECT_ROOT}"
echo "============================================================"

# --- 实验列表 ---
declare -a NAMES=("baseline" "mcr2_lam001" "mcr2_lam005" "mcr2_lam01")
declare -a CONFIGS=(
    "${EXP_DIR}/configs/baseline.yaml"
    "${EXP_DIR}/configs/mcr2_lam001.yaml"
    "${EXP_DIR}/configs/mcr2_lam005.yaml"
    "${EXP_DIR}/configs/mcr2_lam01.yaml"
)

for i in "${!NAMES[@]}"; do
    name="${NAMES[$i]}"
    config="${CONFIGS[$i]}"
    output_dir="${EXP_DIR}/outputs/${name}"
    log_file="${EXP_DIR}/logs/${name}_train.log"

    echo ""
    echo "============================================================"
    echo "  [${i}/${#NAMES[@]}] 训练: ${name} — $(timestamp)"
    echo "  Config: ${config}"
    echo "  Output: ${output_dir}"
    echo "  Log: ${log_file}"
    echo "============================================================"

    PYTHONPATH="${PROJECT_ROOT}" python train.py \
        --config "${config}" \
        --output_dir "${output_dir}" \
        --no_wandb \
        2>&1 | tee "${log_file}"

    train_exit=$?
    if [ ${train_exit} -ne 0 ]; then
        echo "[ERROR] ${name} 训练失败 (exit=${train_exit}) — $(timestamp)"
        continue
    fi
    echo "[OK] ${name} 训练完成 — $(timestamp)"

    # --- FID 评估 (final checkpoint + 多 cfg_scale) ---
    echo "[EVAL] 开始评估 ${name} ..."
    for cfg in 1.5 3.0 4.0 6.0; do
        eval_dir="${EXP_DIR}/eval_results/${name}_cfg${cfg}"
        eval_log="${EXP_DIR}/logs/${name}_eval_cfg${cfg}.log"

        if [ -f "${eval_dir}/metrics.json" ]; then
            echo "  [SKIP] cfg=${cfg} 已存在: ${eval_dir}/metrics.json"
            continue
        fi

        echo "  [EVAL] cfg=${cfg} → ${eval_dir}"
        PYTHONPATH="${PROJECT_ROOT}" python eval_imagenet.py \
            --config "${config}" \
            --checkpoint "${output_dir}/checkpoint_final.pt" \
            --output_dir "${eval_dir}" \
            --num_samples 10000 \
            --batch_size 64 \
            --cfg_scale "${cfg}" \
            --real_dir "${REAL_DIR}" \
            --skip_sfid \
            2>&1 | tee "${eval_log}"
    done
    echo "[DONE] ${name} 评估完成 — $(timestamp)"
done

echo ""
echo "============================================================"
echo "  所有实验完成 — $(timestamp)"
echo "============================================================"

# --- 汇总结果 ---
echo ""
echo "=== FID 结果汇总 ==="
for name in "${NAMES[@]}"; do
    for cfg in 1.5 3.0 4.0 6.0; do
        metrics="${EXP_DIR}/eval_results/${name}_cfg${cfg}/metrics.json"
        if [ -f "${metrics}" ]; then
            fid=$(python -c "import json; d=json.load(open('${metrics}')); print(f'{d.get(\"fid\", \"N/A\")}')")
            echo "  ${name} cfg=${cfg}: FID=${fid}"
        fi
    done
done
