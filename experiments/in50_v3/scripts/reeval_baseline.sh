#!/bin/bash
# 补跑 baseline FID (之前缺少 --real_dir)
set -o pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_DIR="${PROJECT_ROOT}/experiments/in50_v3"
PYTHON="${HOME}/miniconda3/envs/mcr2diff/bin/python"
REAL_DIR="${PROJECT_ROOT}/data/imagenet50_real"
CONFIG="${EXP_DIR}/configs/baseline.yaml"
CKPT="${EXP_DIR}/outputs/baseline/checkpoint_final.pt"

cd "${PROJECT_ROOT}" || exit 1

echo "=== 补跑 baseline FID (with --real_dir) ==="

for cfg in 1.5 3.0 4.0 6.0; do
    eval_dir="${EXP_DIR}/eval_results/baseline_cfg${cfg}"
    eval_log="${EXP_DIR}/logs/baseline_eval_cfg${cfg}_rerun.log"

    # 删除旧的 null 结果
    rm -f "${eval_dir}"/result_*.json

    echo "[EVAL] baseline cfg=${cfg} → ${eval_dir}"
    PYTHONPATH="${PROJECT_ROOT}" python eval_imagenet.py \
        --config "${CONFIG}" \
        --checkpoint "${CKPT}" \
        --output_dir "${eval_dir}" \
        --num_samples 10000 \
        --batch_size 64 \
        --cfg_scale "${cfg}" \
        --real_dir "${REAL_DIR}" \
        --skip_sfid \
        --skip_generation \
        2>&1 | tee "${eval_log}"
done

echo ""
echo "=== Baseline FID 结果 ==="
for cfg in 1.5 3.0 4.0 6.0; do
    f="${EXP_DIR}/eval_results/baseline_cfg${cfg}/result_baseline_checkpoint_final.json"
    if [ -f "$f" ]; then
        grep -oP '"FID":\s*[\d.]+' "$f" | head -1
        echo "  cfg=$cfg: $(grep -oP '"FID":\s*[\d.]+|"IS_mean":\s*[\d.]+' "$f" | tr '\n' ' ')"
    fi
done
