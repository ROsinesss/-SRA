#!/bin/bash
#SBATCH --job-name=pl365_rateperm
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=02:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/analyze_places365_coding_rate_permutation.py"
THEORY_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/analyze_places365_theory_diagnostics.py"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/places365_block2_coding_rate_permutation_p0_complete}"
ARCHIVE="${ARCHIVE:-${PROJECT_ROOT}/results/places365_block2_coding_rate_permutation_p0_complete.tar.gz}"

LAYER="${LAYER:-2}"
TIMESTEPS="${TIMESTEPS:-0,0.25,0.5,0.75,0.999}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-32}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"
ZERO_NOISE_SEED="${ZERO_NOISE_SEED:-4321}"
PERMUTATION_SEED="${PERMUTATION_SEED:-2028}"
NUM_PERMUTATIONS="${NUM_PERMUTATIONS:-20}"
PERMUTATION_BATCH_SIZE="${PERMUTATION_BATCH_SIZE:-4}"
CODING_EPS="${CODING_EPS:-0.5}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

# The first four checkpoints provide the matched cross-objective comparison.
# The remaining six complete the three-run baseline/MCRR evidence.
CHECKPOINT_SPECS=(
  "baseline_original=${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt"
  "disperse_original=${PROJECT_ROOT}/results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip/checkpoint_final.pt"
  "mcrr001_original=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoint_final.pt"
  "mcrr003_original=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoint_final.pt"
  "baseline_seed1=${PROJECT_ROOT}/results/places365_main_baseline_seed1/checkpoint_final.pt"
  "mcrr001_seed1=${PROJECT_ROOT}/results/places365_main_mcrr_lam001_seed1/checkpoint_final.pt"
  "mcrr003_seed1=${PROJECT_ROOT}/results/places365_main_mcrr_lam003_seed1/checkpoint_final.pt"
  "baseline_seed2=${PROJECT_ROOT}/results/places365_main_baseline_seed2/checkpoint_final.pt"
  "mcrr001_seed2=${PROJECT_ROOT}/results/places365_main_mcrr_lam001_seed2/checkpoint_final.pt"
  "mcrr003_seed2=${PROJECT_ROOT}/results/places365_main_mcrr_lam003_seed2/checkpoint_final.pt"
)

[ -f "${PYTHON_SCRIPT}" ] || fail "analysis script not found: ${PYTHON_SCRIPT}"
[ -f "${THEORY_SCRIPT}" ] || fail "required theory helper not found: ${THEORY_SCRIPT}"
[ -s "${LATENT_DIR}/latents.npy" ] || fail "latent array not found: ${LATENT_DIR}/latents.npy"
[ -s "${LATENT_DIR}/labels.npy" ] || fail "label array not found: ${LATENT_DIR}/labels.npy"

echo "[precheck] project_root=${PROJECT_ROOT}"
echo "[precheck] python_script=${PYTHON_SCRIPT}"
echo "[precheck] latent_dir=${LATENT_DIR}"
echo "[precheck] out_root=${OUT_ROOT}"
echo "[precheck] layer=${LAYER} timesteps=${TIMESTEPS}"
echo "[precheck] samples_per_class=${SAMPLES_PER_CLASS} batch_size=${BATCH_SIZE}"
echo "[precheck] selection_seed=${SELECT_SEED} positive_noise_seed_base=${NOISE_SEED}"
echo "[precheck] zero_noise_seed=${ZERO_NOISE_SEED}"
echo "[precheck] permutation_seed=${PERMUTATION_SEED} permutations=${NUM_PERMUTATIONS}"
echo "[precheck] permutation_batch_size=${PERMUTATION_BATCH_SIZE} coding_eps=${CODING_EPS}"
for spec in "${CHECKPOINT_SPECS[@]}"; do
  label="${spec%%=*}"
  checkpoint="${spec#*=}"
  [ -s "${checkpoint}" ] || fail "missing checkpoint for ${label}: ${checkpoint}"
  echo "[ok] ${label} $(stat -c '%s' "${checkpoint}") bytes ${checkpoint}"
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

args=(
  --latent_dir "${LATENT_DIR}"
  --out_dir "${OUT_ROOT}"
  --layer "${LAYER}"
  --timesteps "${TIMESTEPS}"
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
for spec in "${CHECKPOINT_SPECS[@]}"; do
  args+=(--checkpoint "${spec}")
done

echo "[job] job_id=${SLURM_JOB_ID:-manual} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "[run] starting balanced-label coding-rate permutation audit"
echo "[run] partial results are saved after every model/time pair"
python -u "${PYTHON_SCRIPT}" "${args[@]}"

for required in results.json summary.csv aggregate.csv paired_deltas.csv permutation_draws.csv DONE.txt; do
  [ -s "${OUT_ROOT}/${required}" ] || \
    fail "missing expected output: ${OUT_ROOT}/${required}"
done

MANIFEST="${OUT_ROOT}/MANIFEST.txt"
{
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "job_id=${SLURM_JOB_ID:-manual}"
  echo "evidence_level=mcrr_three_training_runs_plus_disperse_single_run"
  echo "analysis=balanced_label_permutation_coding_rate"
  echo "layer=${LAYER}"
  echo "timesteps=${TIMESTEPS}"
  echo "samples_per_class=${SAMPLES_PER_CLASS}"
  echo "batch_size=${BATCH_SIZE}"
  echo "selection_seed=${SELECT_SEED}"
  echo "positive_time_noise_seed_base=${NOISE_SEED}"
  echo "zero_noise_seed=${ZERO_NOISE_SEED}"
  echo "permutation_seed=${PERMUTATION_SEED}"
  echo "num_permutations=${NUM_PERMUTATIONS}"
  echo "permutation_batch_size=${PERMUTATION_BATCH_SIZE}"
  echo "coding_eps=${CODING_EPS}"
  echo "feature_conditioning=unconditional_null"
  echo "ground_truth_labels_passed_to_feature_forward=false"
  echo "permutation_preserves_class_counts=true"
  printf 'checkpoint=%s\n' "${CHECKPOINT_SPECS[@]}"
} > "${MANIFEST}"

archive_tmp="${ARCHIVE}.tmp"
tar -czf "${archive_tmp}" -C "$(dirname "${OUT_ROOT}")" "$(basename "${OUT_ROOT}")"
mv -f "${archive_tmp}" "${ARCHIVE}"
sha256sum "${ARCHIVE}" > "${ARCHIVE}.sha256"

echo "[done] result_root=${OUT_ROOT}"
echo "[done] archive=${ARCHIVE}"
echo "[done] checksum=${ARCHIVE}.sha256"
