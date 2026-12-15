#!/bin/bash
# ============================================================================
# IN50 v3 — 修复 VAE 后重新评估
# baseline (1000ep final) + mcr2_lam001 (1000ep final)
# 每个用 cfg_scale = 1.5, 3.0, 4.0, 6.0 评估 FID-10K
# ============================================================================

set -eo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_DIR="${PROJECT_ROOT}/experiments/in50_v3"
PYTHON="${HOME}/miniconda3/envs/mcr2diff/bin/python"
REAL_DIR="${PROJECT_ROOT}/data/imagenet50_real"

cd "${PROJECT_ROOT}" || exit 1

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }

echo "============================================================"
echo "  VAE 修复后重新评估 — $(timestamp)"
echo "============================================================"

declare -a NAMES=("baseline" "mcr2_lam001")
declare -a CONFIGS=(
    "${EXP_DIR}/configs/baseline.yaml"
    "${EXP_DIR}/configs/mcr2_lam001.yaml"
)

for i in "${!NAMES[@]}"; do
    name="${NAMES[$i]}"
    config="${CONFIGS[$i]}"
    checkpoint="${EXP_DIR}/outputs/${name}/checkpoint_final.pt"

    if [ ! -f "${checkpoint}" ]; then
        echo "[SKIP] ${name}: checkpoint_final.pt 不存在"
        continue
    fi

    echo ""
    echo "============================================================"
    echo "  评估: ${name} — $(timestamp)"
    echo "============================================================"

    for cfg in 1.5 3.0 4.0 6.0; do
        eval_dir="${EXP_DIR}/eval_results/${name}_cfg${cfg}"
        eval_log="${EXP_DIR}/logs/${name}_reeval_vae_cfg${cfg}.log"

        echo "  [EVAL] cfg=${cfg} → ${eval_dir}  — $(timestamp)"
        PYTHONPATH="${PROJECT_ROOT}" python eval_imagenet.py \
            --config "${config}" \
            --checkpoint "${checkpoint}" \
            --output_dir "${eval_dir}" \
            --num_samples 10000 \
            --batch_size 64 \
            --cfg_scale "${cfg}" \
            --real_dir "${REAL_DIR}" \
            --skip_sfid \
            2>&1 | tee "${eval_log}"

        echo "  [DONE] cfg=${cfg} 完成 — $(timestamp)"
    done
done

echo ""
echo "============================================================"
echo "  所有评估完成 — $(timestamp)"
echo "============================================================"

# --- 汇总 ---
echo ""
echo "=== FID 结果汇总 ==="
for name in "${NAMES[@]}"; do
    for cfg in 1.5 3.0 4.0 6.0; do
        result_file=$(find "${EXP_DIR}/eval_results/${name}_cfg${cfg}/" -name "result_*.json" 2>/dev/null | head -1)
        if [ -n "${result_file}" ]; then
            fid=$(python -c "import json; d=json.load(open('${result_file}')); print(d.get('FID', 'N/A'))")
            is_mean=$(python -c "import json; d=json.load(open('${result_file}')); print(d.get('IS_mean', 'N/A'))")
            echo "  ${name} cfg=${cfg}: FID=${fid}, IS=${is_mean}"
        else
            echo "  ${name} cfg=${cfg}: [missing]"
        fi
    done
done
