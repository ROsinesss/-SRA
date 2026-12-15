#!/bin/bash
#SBATCH --job-name=pl365_eval50k_1gpu
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
CONFIG="${CONFIG:-${PROJECT_ROOT}/scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml}"
REF_NPZ="${REF_NPZ:-${PROJECT_ROOT}/data/adm/places365_val256_adm_reference.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
FID_BATCH_SIZE="${FID_BATCH_SIZE:-1}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/places365_eval50k_singlejob}"

[ -f "${CONFIG}" ] || fail "sampling config not found: ${CONFIG}"
[ -f "${REF_NPZ}" ] || fail "Places365 ADM reference not found: ${REF_NPZ}"
[ -f "${INCEPTION_GRAPH}" ] || fail "Inception graph not found: ${INCEPTION_GRAPH}"

source activate mcr2diff
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SAMPLE_SEED}"
mkdir -p "${LOG_ROOT}"

run_one() {
  local task_id="$1"
  local train_seed
  local run_key

  case "${task_id}" in
    0) train_seed=1; run_key="places365_main_baseline_seed1" ;;
    1) train_seed=2; run_key="places365_main_baseline_seed2" ;;
    2) train_seed=1; run_key="places365_main_mcrr_lam001_seed1" ;;
    3) train_seed=2; run_key="places365_main_mcrr_lam001_seed2" ;;
    4) train_seed=1; run_key="places365_main_mcrr_lam003_seed1" ;;
    5) train_seed=2; run_key="places365_main_mcrr_lam003_seed2" ;;
    *) fail "task ID must be in 0..5; got '${task_id}'" ;;
  esac

  local exp_dir="${PROJECT_ROOT}/results/${run_key}"
  local ckpt="${exp_dir}/checkpoint_final.pt"
  local out_root="${PROJECT_ROOT}/results/eval_${run_key}"
  local tag="${run_key}_cfg15_50k_sampseed${SAMPLE_SEED}"
  local sample_npz="${out_root}/samples_${tag}.npz"
  local out_json="${sample_npz%.npz}.places365_val_adm_metrics.json"

  [ -f "${ckpt}" ] || fail "final checkpoint not found: ${ckpt}"

  echo "[eval] key=${run_key} train_seed=${train_seed} sample_seed=${SAMPLE_SEED}"
  echo "[eval] checkpoint=${ckpt}"

  if [ -f "${sample_npz}" ]; then
    echo "[skip] final 50K sample already exists: ${sample_npz}"
  else
    python -u scripts/disploss_official_sit/sample_official_sit_npz.py \
      --config "${CONFIG}" \
      --ckpt "${ckpt}" \
      --out_root "${out_root}" \
      --tag "${tag}" \
      --num_samples "${NUM_SAMPLES}" \
      --batch_size "${BATCH_SIZE}" \
      --vae_batch_size "${VAE_BATCH_SIZE}" \
      --vae_dtype "${VAE_DTYPE}" \
      --seed "${SAMPLE_SEED}" \
      --cfg_scale 1.5 \
      --num_steps 250 \
      --label_mode random \
      --official_time \
      --forward_time \
      --cfg_channels 3 \
      --skip_fid \
      --adm_eval_hint
  fi

  [ -f "${sample_npz}" ] || fail "sampling completed without expected NPZ: ${sample_npz}"

  if [ -f "${out_json}" ]; then
    echo "[skip] ADM metrics already exist: ${out_json}"
  else
    python -u scripts/disploss_official_sit/eval_adm_fid_official.py \
      --sample_npz "${sample_npz}" \
      --ref_npz "${REF_NPZ}" \
      --inception_graph "${INCEPTION_GRAPH}" \
      --out_json "${out_json}" \
      --batch_size "${FID_BATCH_SIZE}"
  fi

  echo "[done] final 50K metrics: ${out_json}"
  cat "${out_json}"
}

# Finish the paired seed-1 triplet first, then evaluate the seed-2 triplet.
TASK_ORDER=(0 2 4 1 3 5)
echo "[job] job=${SLURM_JOB_ID:-unknown} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "[job] sequential task order: ${TASK_ORDER[*]}"

for task_id in "${TASK_ORDER[@]}"; do
  run_log="${LOG_ROOT}/task${task_id}_job${SLURM_JOB_ID:-manual}.log"
  echo "[job] starting task=${task_id}; log=${run_log}"
  run_one "${task_id}" 2>&1 | tee -a "${run_log}"
done

echo "[done] all six final-50K evaluations completed"
