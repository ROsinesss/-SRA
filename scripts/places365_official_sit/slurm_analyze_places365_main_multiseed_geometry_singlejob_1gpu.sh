#!/bin/bash
#SBATCH --job-name=pl365_geom_ms_1gpu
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
ANALYZE_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/slurm_analyze_places365_seeded_geometry.sh"
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/places365_geometry_multiseed_singlejob}"

# Submission-critical pass: final checkpoint and the regularized layer only.
# A later depth pass can set LAYERS=5,11 and OUT_SUFFIX=geometry_final_depth.
STEPS="${STEPS:-70440}"
LAYERS="${LAYERS:-2}"
OUT_SUFFIX="${OUT_SUFFIX:-geometry_final_layer2}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-16}"
SUBSPACE_K="${SUBSPACE_K:-30}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"
BATCH_SIZE="${BATCH_SIZE:-128}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

[ -f "${ANALYZE_SCRIPT}" ] || fail "analysis script not found: ${ANALYZE_SCRIPT}"
mkdir -p "${LOG_ROOT}"

run_one() {
  local task_id="$1"
  local run_key

  case "${task_id}" in
    0) run_key="places365_main_baseline_seed1" ;;
    1) run_key="places365_main_baseline_seed2" ;;
    2) run_key="places365_main_mcrr_lam001_seed1" ;;
    3) run_key="places365_main_mcrr_lam001_seed2" ;;
    4) run_key="places365_main_mcrr_lam003_seed1" ;;
    5) run_key="places365_main_mcrr_lam003_seed2" ;;
    *) fail "task ID must be in 0..5; got '${task_id}'" ;;
  esac

  local exp_dir="${PROJECT_ROOT}/results/${run_key}"
  local checkpoint="${exp_dir}/checkpoint_final.pt"
  local out_dir="${PROJECT_ROOT}/results/${run_key}_${OUT_SUFFIX}"

  [ -f "${checkpoint}" ] || fail "final checkpoint not found: ${checkpoint}"

  if [ -s "${out_dir}/results.json" ] && [ -s "${out_dir}/summary.csv" ]; then
    echo "[skip] completed geometry result exists: ${out_dir}/results.json"
    return
  fi
  if [ -e "${out_dir}/results.json" ] || [ -e "${out_dir}/summary.csv" ]; then
    echo "[resume] incomplete geometry output will be regenerated: ${out_dir}"
  fi

  echo "[geometry] key=${run_key} checkpoint=${checkpoint}"
  echo "[geometry] steps=${STEPS} layers=${LAYERS} out_dir=${out_dir}"

  PROJECT_ROOT="${PROJECT_ROOT}" \
  RUN_KEY="${run_key}" \
  EXP_DIR="${exp_dir}" \
  OUT_DIR="${out_dir}" \
  STEPS="${STEPS}" \
  LAYERS="${LAYERS}" \
  SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS}" \
  SUBSPACE_K="${SUBSPACE_K}" \
  SELECT_SEED="${SELECT_SEED}" \
  NOISE_SEED="${NOISE_SEED}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  AMP_DTYPE="${AMP_DTYPE}" \
    bash "${ANALYZE_SCRIPT}"

  [ -s "${out_dir}/results.json" ] || \
    fail "analysis completed without expected results.json: ${out_dir}"
  [ -s "${out_dir}/summary.csv" ] || \
    fail "analysis completed without expected summary.csv: ${out_dir}"

  echo "[done] geometry result: ${out_dir}/results.json"
}

# Finish the paired seed-1 triplet first, then the seed-2 triplet.
TASK_ORDER=(0 2 4 1 3 5)
echo "[job] job=${SLURM_JOB_ID:-unknown} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "[job] sequential task order: ${TASK_ORDER[*]}"
echo "[job] steps=${STEPS} layers=${LAYERS} samples_per_class=${SAMPLES_PER_CLASS} k=${SUBSPACE_K}"

for task_id in "${TASK_ORDER[@]}"; do
  run_log="${LOG_ROOT}/task${task_id}_job${SLURM_JOB_ID:-manual}.log"
  echo "[job] starting task=${task_id}; log=${run_log}"
  run_one "${task_id}" 2>&1 | tee -a "${run_log}"
done

echo "[done] all six final-checkpoint geometry analyses completed"
