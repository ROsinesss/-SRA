#!/bin/bash
# ============================================================================
# CFG Scale Sweep — 所有 pixel-space 实验
# 测试 cfg ∈ {1.0, 1.5, 2.0, 3.0, 4.0} 对 baseline vs MCR² 的影响
# 使用各数据集的 final checkpoint，无需重新训练
# ============================================================================

set -e

PROJECT_ROOT="/path/to/mcr2diff_project"
PYTHON="${HOME}/miniconda3/envs/mcr2diff/bin/python"
cd "${PROJECT_ROOT}" || exit 1

LOG_DIR="${PROJECT_ROOT}/scripts/cfg_sweep_results"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/cfg_sweep.log"

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }

log() {
    echo "$1" | tee -a "${LOG_FILE}"
}

# CFG scales to test
CFG_SCALES=(1.0 1.5 2.0 3.0 4.0)
NUM_SAMPLES=10000
BATCH_SIZE=64

log "============================================================"
log "  CFG Scale Sweep — $(timestamp)"
log "  CFG scales: ${CFG_SCALES[*]}"
log "  Samples per eval: ${NUM_SAMPLES}"
log "============================================================"

# ============================================================================
# 1. CIFAR-10: baseline (500ep) vs MCR² L5 λ=0.003 (300ep)
#    Uses eval_model.py (CIFAR-specific, loads CIFAR-10 as real data)
# ============================================================================
log ""
log "============================================================"
log "  [CIFAR-10] baseline_500 vs mcr2_L5_lam0003_300"
log "============================================================"

CIFAR_RUNS=(
    "cifar10_baseline_500|outputs/cifar10_baseline_500/checkpoint_final.pt|configs/cifar10.yaml"
    "cifar10_mcr2_L5|outputs/cifar10_mcr2_ema_layer5_lam0003_300/checkpoint_final.pt|configs/cifar10.yaml"
)

for run_info in "${CIFAR_RUNS[@]}"; do
    IFS='|' read -r name ckpt config <<< "${run_info}"

    if [ ! -f "${ckpt}" ]; then
        log "  [SKIP] ${name}: checkpoint not found: ${ckpt}"
        continue
    fi

    for cfg in "${CFG_SCALES[@]}"; do
        tag="${name}_cfg${cfg}"
        eval_dir="eval_results/fid_samples_${tag}"

        # Check if already evaluated
        if [ -f "${LOG_DIR}/${tag}.fid" ]; then
            fid=$(cat "${LOG_DIR}/${tag}.fid")
            log "  [CACHED] ${tag}: FID=${fid}"
            continue
        fi

        log "  [EVAL] ${tag} — $(timestamp)"
        PYTHONPATH="${PROJECT_ROOT}" python eval_model.py \
            --ckpt "${ckpt}" \
            --config "${config}" \
            --tag "${tag}" \
            --num_fid ${NUM_SAMPLES} \
            --skip_grid \
            --cfg_scale "${cfg}" \
            2>&1 | tee -a "${LOG_DIR}/${tag}.log"

        # Extract FID from output
        fid=$(grep -oP 'FID\s*[=:]\s*\K[0-9.]+' "${LOG_DIR}/${tag}.log" | tail -1)
        if [ -n "${fid}" ]; then
            echo "${fid}" > "${LOG_DIR}/${tag}.fid"
            log "  [DONE] ${tag}: FID=${fid}"
        else
            log "  [WARN] ${tag}: FID not parsed"
        fi
    done
done

# ============================================================================
# 2. IN-10, IN-50, Places365: baseline vs MCR² λ=0.003
#    Uses eval_imagenet.py (generic, needs --real_dir)
# ============================================================================

PIXEL_RUNS=(
    # name|checkpoint|config|real_dir
    "in10_baseline|experiments/in10_pixel/outputs/baseline/checkpoint_final.pt|experiments/in10_pixel/configs/baseline.yaml|data/imagenet10_real_32"
    "in10_mcr2|experiments/in10_pixel/outputs/mcr2_lam0003/checkpoint_final.pt|experiments/in10_pixel/configs/mcr2_lam0003.yaml|data/imagenet10_real_32"
    "in50_baseline|experiments/in50_pixel/outputs/baseline/checkpoint_final.pt|experiments/in50_pixel/configs/baseline.yaml|data/imagenet50_real_32"
    "in50_mcr2|experiments/in50_pixel/outputs/mcr2_lam0003/checkpoint_final.pt|experiments/in50_pixel/configs/mcr2_lam0003.yaml|data/imagenet50_real_32"
    "p365_baseline|experiments/places50_pixel/outputs/baseline/checkpoint_final.pt|experiments/places50_pixel/configs/baseline.yaml|data/places50_real_32"
    "p365_mcr2|experiments/places50_pixel/outputs/mcr2_lam0003/checkpoint_final.pt|experiments/places50_pixel/configs/mcr2_lam0003.yaml|data/places50_real_32"
)

for run_info in "${PIXEL_RUNS[@]}"; do
    IFS='|' read -r name ckpt config real_dir <<< "${run_info}"

    if [ ! -f "${ckpt}" ]; then
        log "  [SKIP] ${name}: checkpoint not found: ${ckpt}"
        continue
    fi

    log ""
    log "  --- ${name} ---"

    for cfg in "${CFG_SCALES[@]}"; do
        tag="${name}_cfg${cfg}"
        eval_dir="${LOG_DIR}/eval_${tag}"

        # Check if already evaluated
        if [ -f "${LOG_DIR}/${tag}.fid" ]; then
            fid=$(cat "${LOG_DIR}/${tag}.fid")
            log "  [CACHED] ${tag}: FID=${fid}"
            continue
        fi

        log "  [EVAL] ${tag} — $(timestamp)"
        PYTHONPATH="${PROJECT_ROOT}" python eval_imagenet.py \
            --config "${config}" \
            --checkpoint "${ckpt}" \
            --output_dir "${eval_dir}" \
            --num_samples ${NUM_SAMPLES} \
            --batch_size ${BATCH_SIZE} \
            --cfg_scale "${cfg}" \
            --real_dir "${real_dir}" \
            --skip_sfid \
            2>&1 | tee -a "${LOG_DIR}/${tag}.log"

        # Extract FID from eval_imagenet.py output (looks for result JSON or stdout)
        if [ -d "${eval_dir}" ]; then
            result_file=$(find "${eval_dir}/" -name "result_*.json" 2>/dev/null | head -1)
            if [ -n "${result_file}" ]; then
                fid=$(python -c "import json; d=json.load(open('${result_file}')); print(d.get('FID', 'N/A'))")
            fi
        fi
        if [ -z "${fid}" ] || [ "${fid}" = "N/A" ]; then
            fid=$(grep -oP 'FID\s*[=:]\s*\K[0-9.]+' "${LOG_DIR}/${tag}.log" | tail -1)
        fi

        if [ -n "${fid}" ] && [ "${fid}" != "N/A" ]; then
            echo "${fid}" > "${LOG_DIR}/${tag}.fid"
            log "  [DONE] ${tag}: FID=${fid}"
        else
            log "  [WARN] ${tag}: FID not parsed"
        fi
    done
done

# ============================================================================
# 3. 汇总结果
# ============================================================================
log ""
log "============================================================"
log "  CFG Sweep 结果汇总 — $(timestamp)"
log "============================================================"

printf "%-25s" "Experiment" | tee -a "${LOG_FILE}"
for cfg in "${CFG_SCALES[@]}"; do
    printf "%-12s" "cfg=${cfg}" | tee -a "${LOG_FILE}"
done
echo "" | tee -a "${LOG_FILE}"

printf "%-25s" "========================" | tee -a "${LOG_FILE}"
for cfg in "${CFG_SCALES[@]}"; do
    printf "%-12s" "===========" | tee -a "${LOG_FILE}"
done
echo "" | tee -a "${LOG_FILE}"

ALL_NAMES=(
    "cifar10_baseline_500"
    "cifar10_mcr2_L5"
    "in10_baseline"
    "in10_mcr2"
    "in50_baseline"
    "in50_mcr2"
    "p365_baseline"
    "p365_mcr2"
)

for name in "${ALL_NAMES[@]}"; do
    printf "%-25s" "${name}" | tee -a "${LOG_FILE}"
    for cfg in "${CFG_SCALES[@]}"; do
        tag="${name}_cfg${cfg}"
        if [ -f "${LOG_DIR}/${tag}.fid" ]; then
            fid=$(cat "${LOG_DIR}/${tag}.fid")
            printf "%-12s" "${fid}" | tee -a "${LOG_FILE}"
        else
            printf "%-12s" "-" | tee -a "${LOG_FILE}"
        fi
    done
    echo "" | tee -a "${LOG_FILE}"
done

log ""
log "  CFG Sweep 完成 — $(timestamp)"
