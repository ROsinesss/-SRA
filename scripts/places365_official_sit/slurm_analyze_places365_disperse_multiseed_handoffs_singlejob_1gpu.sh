#!/bin/bash
#SBATCH --job-name=pl365_disp_audit
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=12:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/places365_disperse_multiseed_handoffs}"
ARCHIVE="${ARCHIVE:-${PROJECT_ROOT}/results/places365_disperse_multiseed_handoffs.tar.gz}"

THEORY_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/analyze_places365_theory_diagnostics.py"
CLASSIFICATION_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/analyze_places365_unconditional_classification.py"
PERMUTATION_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/analyze_places365_coding_rate_permutation.py"

LAYER="${LAYER:-2}"
POSITIVE_TIMESTEPS="${POSITIVE_TIMESTEPS:-0.25,0.5,0.75,0.999}"
ALL_TIMESTEPS="${ALL_TIMESTEPS:-0,0.25,0.5,0.75,0.999}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-32}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"
ZERO_NOISE_SEED="${ZERO_NOISE_SEED:-4321}"
CONTROL_NOISE_SEED="${CONTROL_NOISE_SEED:-4321}"
PAIR_SEED="${PAIR_SEED:-2027}"
PAIR_SAMPLE_COUNT="${PAIR_SAMPLE_COUNT:-128}"
PERMUTATION_SEED="${PERMUTATION_SEED:-2028}"
NUM_PERMUTATIONS="${NUM_PERMUTATIONS:-20}"
PERMUTATION_BATCH_SIZE="${PERMUTATION_BATCH_SIZE:-4}"
CODING_EPS="${CODING_EPS:-0.5}"
RIDGE_ALPHAS="${RIDGE_ALPHAS:-0.001,0.01,0.1}"
PRIMARY_RIDGE_ALPHA="${PRIMARY_RIDGE_ALPHA:-0.01}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

# Replicate labels intentionally match across methods so paired_deltas.csv
# compares each D&D training run with the baseline trained under the same seed.
CHECKPOINT_SPECS=(
  "baseline_original=${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt"
  "disperse_original=${PROJECT_ROOT}/results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip/checkpoint_final.pt"
  "baseline_seed1=${PROJECT_ROOT}/results/places365_main_baseline_seed1/checkpoint_final.pt"
  "disperse_seed1=${PROJECT_ROOT}/results/places365_main_disperse_lam025_seed1/checkpoint_final.pt"
  "baseline_seed2=${PROJECT_ROOT}/results/places365_main_baseline_seed2/checkpoint_final.pt"
  "disperse_seed2=${PROJECT_ROOT}/results/places365_main_disperse_lam025_seed2/checkpoint_final.pt"
)

for script in "${THEORY_SCRIPT}" "${CLASSIFICATION_SCRIPT}" "${PERMUTATION_SCRIPT}"; do
  [ -f "${script}" ] || fail "analysis script not found: ${script}"
done
[ -s "${LATENT_DIR}/latents.npy" ] || fail "latent array not found: ${LATENT_DIR}/latents.npy"
[ -s "${LATENT_DIR}/labels.npy" ] || fail "label array not found: ${LATENT_DIR}/labels.npy"

echo "[precheck] project_root=${PROJECT_ROOT}"
echo "[precheck] latent_dir=${LATENT_DIR}"
echo "[precheck] out_root=${OUT_ROOT}"
echo "[precheck] checkpoints=${#CHECKPOINT_SPECS[@]} layer=${LAYER}"
for spec in "${CHECKPOINT_SPECS[@]}"; do
  label="${spec%%=*}"
  checkpoint="${spec#*=}"
  [ -s "${checkpoint}" ] || fail "missing checkpoint for ${label}: ${checkpoint}"
  echo "[ok] ${label} $(stat -c '%s' "${checkpoint}") bytes"
done

if [ "${PRECHECK_ONLY}" = "1" ]; then
  echo "[done] PRECHECK_ONLY=1; no GPU analysis started"
  exit 0
fi

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SELECT_SEED}"
mkdir -p "${OUT_ROOT}"

complete_output() {
  local out_dir="$1"
  shift
  local required
  for required in "$@"; do
    [ -s "${out_dir}/${required}" ] || return 1
  done
}

run_theory() {
  local out_dir="${OUT_ROOT}/theory"
  local -a args=(
    --latent_dir "${LATENT_DIR}"
    --out_dir "${out_dir}"
    --layer "${LAYER}"
    --timesteps "${POSITIVE_TIMESTEPS}"
    --samples_per_class "${SAMPLES_PER_CLASS}"
    --batch_size "${BATCH_SIZE}"
    --seed "${SELECT_SEED}"
    --noise_seed "${NOISE_SEED}"
    --pair_seed "${PAIR_SEED}"
    --pair_sample_count "${PAIR_SAMPLE_COUNT}"
    --coding_eps "${CODING_EPS}"
    --amp_dtype "${AMP_DTYPE}"
  )
  local spec
  for spec in "${CHECKPOINT_SPECS[@]}"; do
    args+=(--checkpoint "${spec}")
  done

  if complete_output "${out_dir}" results.json summary.csv aggregate.csv paired_deltas.csv DONE.txt; then
    echo "[skip] completed stage=theory"
    return
  fi
  echo "[stage] theory: radial/angular geometry, coding rate, and velocity"
  python -u "${THEORY_SCRIPT}" "${args[@]}"
  complete_output "${out_dir}" results.json summary.csv aggregate.csv paired_deltas.csv DONE.txt || \
    fail "theory stage did not produce its complete output contract"
}

run_classification_stage() {
  local stage="$1"
  local timesteps="$2"
  local noise_seed="$3"
  local out_dir="${OUT_ROOT}/${stage}"
  local -a args=(
    --latent_dir "${LATENT_DIR}"
    --out_dir "${out_dir}"
    --layer "${LAYER}"
    --timesteps "${timesteps}"
    --samples_per_class "${SAMPLES_PER_CLASS}"
    --batch_size "${BATCH_SIZE}"
    --seed "${SELECT_SEED}"
    --noise_seed "${noise_seed}"
    --amp_dtype "${AMP_DTYPE}"
    --ridge_alphas "${RIDGE_ALPHAS}"
    --primary_ridge_alpha "${PRIMARY_RIDGE_ALPHA}"
  )
  local spec
  for spec in "${CHECKPOINT_SPECS[@]}"; do
    args+=(--checkpoint "${spec}")
  done

  if complete_output "${out_dir}" results.json summary.csv aggregate.csv paired_deltas.csv; then
    echo "[skip] completed stage=${stage}"
    return
  fi
  echo "[stage] ${stage}: timesteps=${timesteps} noise_seed=${noise_seed}"
  python -u "${CLASSIFICATION_SCRIPT}" "${args[@]}"
  complete_output "${out_dir}" results.json summary.csv aggregate.csv paired_deltas.csv || \
    fail "classification stage=${stage} did not produce its complete output contract"
}

run_permutation() {
  local out_dir="${OUT_ROOT}/permutation"
  local -a args=(
    --latent_dir "${LATENT_DIR}"
    --out_dir "${out_dir}"
    --layer "${LAYER}"
    --timesteps "${ALL_TIMESTEPS}"
    --samples_per_class "${SAMPLES_PER_CLASS}"
    --batch_size "${BATCH_SIZE}"
    --seed "${SELECT_SEED}"
    --noise_seed "${NOISE_SEED}"
    --zero_noise_seed "${ZERO_NOISE_SEED}"
    --permutation_seed "${PERMUTATION_SEED}"
    --num_permutations "${NUM_PERMUTATIONS}"
    --permutation_batch_size "${PERMUTATION_BATCH_SIZE}"
    --coding_eps "${CODING_EPS}"
    --amp_dtype "${AMP_DTYPE}"
  )
  local spec
  for spec in "${CHECKPOINT_SPECS[@]}"; do
    args+=(--checkpoint "${spec}")
  done

  if complete_output "${out_dir}" results.json summary.csv aggregate.csv paired_deltas.csv permutation_draws.csv DONE.txt; then
    echo "[skip] completed stage=permutation"
    return
  fi
  echo "[stage] permutation: balanced-label coding-rate audit"
  python -u "${PERMUTATION_SCRIPT}" "${args[@]}"
  complete_output "${out_dir}" results.json summary.csv aggregate.csv paired_deltas.csv permutation_draws.csv DONE.txt || \
    fail "permutation stage did not produce its complete output contract"
}

echo "[job] job_id=${SLURM_JOB_ID:-manual} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
run_theory
run_classification_stage "classification_common4" "${POSITIVE_TIMESTEPS}" "${NOISE_SEED}"
run_classification_stage "classification_t0_noise${NOISE_SEED}" "0" "${NOISE_SEED}"
run_classification_stage "classification_t0_noise${CONTROL_NOISE_SEED}" "0" "${CONTROL_NOISE_SEED}"
run_permutation

MANIFEST="${OUT_ROOT}/MANIFEST.txt"
{
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "job_id=${SLURM_JOB_ID:-manual}"
  echo "evidence_level=baseline_and_disperse_three_training_runs"
  echo "layer=${LAYER}"
  echo "positive_timesteps=${POSITIVE_TIMESTEPS}"
  echo "all_timesteps=${ALL_TIMESTEPS}"
  echo "samples_per_class=${SAMPLES_PER_CLASS}"
  echo "selection_seed=${SELECT_SEED}"
  echo "noise_seed=${NOISE_SEED}"
  echo "zero_noise_seed=${ZERO_NOISE_SEED}"
  echo "control_noise_seed=${CONTROL_NOISE_SEED}"
  echo "pair_seed=${PAIR_SEED}"
  echo "permutation_seed=${PERMUTATION_SEED}"
  echo "num_permutations=${NUM_PERMUTATIONS}"
  echo "feature_conditioning=unconditional_null"
  echo "velocity_conditioning=ground_truth_class_and_unconditional_null"
  printf 'checkpoint=%s\n' "${CHECKPOINT_SPECS[@]}"
} > "${MANIFEST}"

archive_tmp="${ARCHIVE}.tmp"
tar -czf "${archive_tmp}" -C "$(dirname "${OUT_ROOT}")" "$(basename "${OUT_ROOT}")"
mv -f "${archive_tmp}" "${ARCHIVE}"
sha256sum "${ARCHIVE}" > "${ARCHIVE}.sha256"

echo "[done] result_root=${OUT_ROOT}"
echo "[done] archive=${ARCHIVE}"
echo "[done] checksum=${ARCHIVE}.sha256"
