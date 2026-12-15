#!/bin/bash
# ============================================================================
# IN50 v3 — 中间 checkpoint 评估
# baseline vs mcr2_lam001, cfg=4.0, 多个 epoch 节点
# 验证 MCR² 是否在早期训练阶段有优势（加速器假说）
# ============================================================================

set -e

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_DIR="${PROJECT_ROOT}/experiments/in50_v3"
PYTHON="${HOME}/miniconda3/envs/mcr2diff/bin/python"
REAL_DIR="${PROJECT_ROOT}/data/imagenet50_real"
CFG=4.0

cd "${PROJECT_ROOT}" || exit 1

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }

# 选取代表性 epoch: 早期(99,199,299), 中期(499), 后期(699,999)
EPOCHS=(99 199 299 499 699 999)
NAMES=("baseline" "mcr2_lam001")
CONFIGS=(
    "${EXP_DIR}/configs/baseline.yaml"
    "${EXP_DIR}/configs/mcr2_lam001.yaml"
)

echo "============================================================"
echo "  中间 checkpoint FID 评估 — $(timestamp)"
echo "  cfg=${CFG}, epochs: ${EPOCHS[*]}"
echo "============================================================"

for i in "${!NAMES[@]}"; do
    name="${NAMES[$i]}"
    config="${CONFIGS[$i]}"

    echo ""
    echo "============================================================"
    echo "  实验: ${name} — $(timestamp)"
    echo "============================================================"

    for ep in "${EPOCHS[@]}"; do
        ckpt_file="${EXP_DIR}/outputs/${name}/checkpoint_epoch$(printf '%04d' ${ep}).pt"

        if [ ! -f "${ckpt_file}" ]; then
            echo "  [SKIP] ${name} ep${ep}: 不存在 ${ckpt_file}"
            continue
        fi

        eval_dir="${EXP_DIR}/eval_results/${name}_ep${ep}_cfg${CFG}"

        # 如果已评估过则跳过
        if [ -d "${eval_dir}" ]; then
            existing_result=$(find "${eval_dir}/" -name "result_*.json" 2>/dev/null | head -1)
            if [ -n "${existing_result}" ]; then
                fid=$(python -c "import json; d=json.load(open('${existing_result}')); print(d.get('FID', 'N/A'))")
                echo "  [CACHED] ${name} ep${ep}: FID=${fid}"
                continue
            fi
        fi

        echo "  [EVAL] ${name} ep${ep} → ${eval_dir}  — $(timestamp)"
        PYTHONPATH="${PROJECT_ROOT}" python eval_imagenet.py \
            --config "${config}" \
            --checkpoint "${ckpt_file}" \
            --output_dir "${eval_dir}" \
            --num_samples 10000 \
            --batch_size 64 \
            --cfg_scale "${CFG}" \
            --real_dir "${REAL_DIR}" \
            --skip_sfid \
            2>&1 | tee "${EXP_DIR}/logs/${name}_ep${ep}_eval.log"

        echo "  [DONE] ${name} ep${ep} — $(timestamp)"
    done
done

# --- 汇总 ---
echo ""
echo "============================================================"
echo "  FID 结果汇总 (cfg=${CFG})"
echo "============================================================"
printf "%-20s" "Epoch"
for name in "${NAMES[@]}"; do
    printf "%-25s" "${name}"
done
echo ""
printf "%-20s" "----"
for name in "${NAMES[@]}"; do
    printf "%-25s" "------------------------"
done
echo ""

for ep in "${EPOCHS[@]}"; do
    printf "%-20s" "ep${ep}"
    for name in "${NAMES[@]}"; do
        eval_dir="${EXP_DIR}/eval_results/${name}_ep${ep}_cfg${CFG}"
        if [ -d "${eval_dir}" ]; then
            result_file=$(find "${eval_dir}/" -name "result_*.json" 2>/dev/null | head -1)
        else
            result_file=""
        fi
        if [ -n "${result_file}" ]; then
            fid=$(python -c "import json; d=json.load(open('${result_file}')); print(f\"{d.get('FID', 'N/A'):.2f}\")")
            is_mean=$(python -c "import json; d=json.load(open('${result_file}')); print(f\"{d.get('IS_mean', 'N/A'):.2f}\")")
            printf "%-25s" "FID=${fid} IS=${is_mean}"
        else
            printf "%-25s" "[missing]"
        fi
    done
    echo ""
done

echo ""
echo "  评估完成 — $(timestamp)"
