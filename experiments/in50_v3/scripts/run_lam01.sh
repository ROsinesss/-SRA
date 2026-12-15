#!/bin/bash
# mcr2_lam01 训练 + 全部待评估实验
set -eo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_DIR="${PROJECT_ROOT}/experiments/in50_v3"
PYTHON="${HOME}/miniconda3/envs/mcr2diff/bin/python"
REAL_DIR="${PROJECT_ROOT}/data/imagenet50_real"
cd "${PROJECT_ROOT}" || exit 1

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }

# ============================================================
# 1. 先快速评估 mcr2_lam005 epoch599 (cfg=4.0)
# ============================================================
echo "============================================================"
echo "  快速评估 mcr2_lam005 @epoch599 cfg=4.0 — $(timestamp)"
echo "============================================================"

PYTHONPATH="${PROJECT_ROOT}" python eval_imagenet.py \
    --config "${EXP_DIR}/configs/mcr2_lam005.yaml" \
    --checkpoint "${EXP_DIR}/outputs/mcr2_lam005/checkpoint_epoch0599.pt" \
    --output_dir "${EXP_DIR}/eval_results/mcr2_lam005_ep599_cfg4.0" \
    --num_samples 10000 \
    --batch_size 64 \
    --cfg_scale 4.0 \
    --real_dir "${REAL_DIR}" \
    --skip_sfid \
    2>&1 | tee "${EXP_DIR}/logs/mcr2_lam005_ep599_eval_cfg4.0.log"

echo "[DONE] mcr2_lam005 ep599 eval — $(timestamp)"

# ============================================================
# 2. 训练 mcr2_lam01 (1000 epochs)
# ============================================================
echo ""
echo "============================================================"
echo "  训练 mcr2_lam01 (λ=0.1) — $(timestamp)"
echo "============================================================"

PYTHONPATH="${PROJECT_ROOT}" python train.py \
    --config "${EXP_DIR}/configs/mcr2_lam01.yaml" \
    --output_dir "${EXP_DIR}/outputs/mcr2_lam01" \
    --no_wandb \
    2>&1 | tee "${EXP_DIR}/logs/mcr2_lam01_train.log"

echo "[OK] mcr2_lam01 训练完成 — $(timestamp)"

# ============================================================
# 3. 评估 mcr2_lam01 final (cfg=1.5,3.0,4.0,6.0)
# ============================================================
echo ""
echo "============================================================"
echo "  评估 mcr2_lam01 — $(timestamp)"
echo "============================================================"

for cfg in 1.5 3.0 4.0 6.0; do
    eval_dir="${EXP_DIR}/eval_results/mcr2_lam01_cfg${cfg}"
    eval_log="${EXP_DIR}/logs/mcr2_lam01_eval_cfg${cfg}.log"

    echo "  [EVAL] cfg=${cfg} — $(timestamp)"
    PYTHONPATH="${PROJECT_ROOT}" python eval_imagenet.py \
        --config "${EXP_DIR}/configs/mcr2_lam01.yaml" \
        --checkpoint "${EXP_DIR}/outputs/mcr2_lam01/checkpoint_final.pt" \
        --output_dir "${eval_dir}" \
        --num_samples 10000 \
        --batch_size 64 \
        --cfg_scale "${cfg}" \
        --real_dir "${REAL_DIR}" \
        --skip_sfid \
        2>&1 | tee "${eval_log}"
done

# ============================================================
# 4. 汇总
# ============================================================
echo ""
echo "=== FID 结果汇总 ==="
for name in mcr2_lam005_ep599 mcr2_lam01; do
    for cfg in 4.0; do
        result_file=$(find "${EXP_DIR}/eval_results/${name}_cfg${cfg}/" -name "result_*.json" 2>/dev/null | head -1)
        if [ -n "${result_file}" ]; then
            fid=$(python -c "import json; d=json.load(open('${result_file}')); print(d.get('FID', 'N/A'))")
            is_mean=$(python -c "import json; d=json.load(open('${result_file}')); print(d.get('IS_mean', 'N/A'))")
            echo "  ${name} cfg=${cfg}: FID=${fid}, IS=${is_mean}"
        fi
    done
done
for cfg in 1.5 3.0 4.0 6.0; do
    result_file=$(find "${EXP_DIR}/eval_results/mcr2_lam01_cfg${cfg}/" -name "result_*.json" 2>/dev/null | head -1)
    if [ -n "${result_file}" ]; then
        fid=$(python -c "import json; d=json.load(open('${result_file}')); print(d.get('FID', 'N/A'))")
        is_mean=$(python -c "import json; d=json.load(open('${result_file}')); print(d.get('IS_mean', 'N/A'))")
        echo "  mcr2_lam01 cfg=${cfg}: FID=${fid}, IS=${is_mean}"
    fi
done

echo ""
echo "全部完成 — $(timestamp)"
