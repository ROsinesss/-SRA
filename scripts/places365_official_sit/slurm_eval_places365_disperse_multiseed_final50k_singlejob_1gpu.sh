#!/bin/bash
#SBATCH --job-name=pl365_disp_eval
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
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/places365_disperse_multiseed_eval50k}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

[ -f "${CONFIG}" ] || fail "sampling config not found: ${CONFIG}"
[ -f "${REF_NPZ}" ] || fail "Places365 ADM reference not found: ${REF_NPZ}"
[ -f "${INCEPTION_GRAPH}" ] || fail "Inception graph not found: ${INCEPTION_GRAPH}"

for train_seed in 1 2; do
  run_key="places365_main_disperse_lam025_seed${train_seed}"
  checkpoint="${PROJECT_ROOT}/results/${run_key}/checkpoint_final.pt"
  [ -s "${checkpoint}" ] || fail "final checkpoint not found: ${checkpoint}"
  echo "[ok] ${run_key} $(stat -c '%s' "${checkpoint}") bytes"
done

if [ "${PRECHECK_ONLY}" = "1" ]; then
  echo "[done] PRECHECK_ONLY=1; no sampling started"
  exit 0
fi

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
  local train_seed="$1"
  local run_key="places365_main_disperse_lam025_seed${train_seed}"
  local checkpoint="${PROJECT_ROOT}/results/${run_key}/checkpoint_final.pt"
  local out_root="${PROJECT_ROOT}/results/eval_${run_key}"
  local tag="${run_key}_cfg15_50k_sampseed${SAMPLE_SEED}"
  local sample_npz="${out_root}/samples_${tag}.npz"
  local out_json="${sample_npz%.npz}.places365_val_adm_metrics.json"

  echo "[eval] key=${run_key} train_seed=${train_seed} sample_seed=${SAMPLE_SEED}"

  if [ -s "${sample_npz}" ]; then
    echo "[skip] final 50K sample already exists: ${sample_npz}"
  else
    python -u scripts/disploss_official_sit/sample_official_sit_npz.py \
      --config "${CONFIG}" \
      --ckpt "${checkpoint}" \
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

  [ -s "${sample_npz}" ] || fail "sampling completed without expected NPZ: ${sample_npz}"

  if [ -s "${out_json}" ]; then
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

echo "[job] job=${SLURM_JOB_ID:-manual} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
for train_seed in 1 2; do
  run_log="${LOG_ROOT}/seed${train_seed}_job${SLURM_JOB_ID:-manual}.log"
  echo "[job] starting train_seed=${train_seed}; log=${run_log}"
  run_one "${train_seed}" 2>&1 | tee -a "${run_log}"
done

echo "[done] both D&D final-50K evaluations completed"

