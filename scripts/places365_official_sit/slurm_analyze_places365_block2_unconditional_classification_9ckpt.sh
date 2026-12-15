#!/bin/bash
#SBATCH --job-name=pl365_ucls_b2_9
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
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/analyze_places365_unconditional_classification.py"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/places365_block2_unconditional_classification_9ckpt}"

LAYER="${LAYER:-2}"
TIMESTEPS="${TIMESTEPS:-0.25,0.5,0.75,0.999}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-32}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
RIDGE_ALPHAS="${RIDGE_ALPHAS:-0.001,0.01,0.1}"
PRIMARY_RIDGE_ALPHA="${PRIMARY_RIDGE_ALPHA:-0.01}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
PILOT_ONLY="${PILOT_ONLY:-0}"

CHECKPOINT_SPECS=(
  "baseline_original=${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt"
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
[ -s "${LATENT_DIR}/latents.npy" ] || fail "latent array not found: ${LATENT_DIR}/latents.npy"
[ -s "${LATENT_DIR}/labels.npy" ] || fail "label array not found: ${LATENT_DIR}/labels.npy"

if [ "${PILOT_ONLY}" = "1" ]; then
  CHECKPOINT_SPECS=("${CHECKPOINT_SPECS[@]:0:3}")
  OUT_DIR="${OUT_DIR}_pilot"
fi

ARGS=(
  --latent_dir "${LATENT_DIR}"
  --out_dir "${OUT_DIR}"
  --layer "${LAYER}"
  --timesteps "${TIMESTEPS}"
  --samples_per_class "${SAMPLES_PER_CLASS}"
  --batch_size "${BATCH_SIZE}"
  --seed "${SELECT_SEED}"
  --noise_seed "${NOISE_SEED}"
  --amp_dtype "${AMP_DTYPE}"
  --ridge_alphas "${RIDGE_ALPHAS}"
  --primary_ridge_alpha "${PRIMARY_RIDGE_ALPHA}"
)

echo "[precheck] project_root=${PROJECT_ROOT}"
echo "[precheck] latent_dir=${LATENT_DIR}"
echo "[precheck] out_dir=${OUT_DIR}"
echo "[precheck] models=${#CHECKPOINT_SPECS[@]} layer=${LAYER} timesteps=${TIMESTEPS}"
echo "[precheck] samples_per_class=${SAMPLES_PER_CLASS} batch_size=${BATCH_SIZE}"
for spec in "${CHECKPOINT_SPECS[@]}"; do
  label="${spec%%=*}"
  checkpoint="${spec#*=}"
  [ -s "${checkpoint}" ] || fail "missing checkpoint for ${label}: ${checkpoint}"
  ARGS+=(--checkpoint "${spec}")
  size_bytes="$(stat -c '%s' "${checkpoint}")"
  echo "[ok] ${label} ${size_bytes} bytes ${checkpoint}"
done

if [ "${PRECHECK_ONLY}" = "1" ]; then
  echo "[done] PRECHECK_ONLY=1; no GPU analysis started"
  exit 0
fi

if [ -s "${OUT_DIR}/results.json" ] && \
   [ -s "${OUT_DIR}/summary.csv" ] && \
   [ -s "${OUT_DIR}/aggregate.csv" ] && \
   [ -s "${OUT_DIR}/paired_deltas.csv" ]; then
  echo "[skip] complete output already exists: ${OUT_DIR}"
  exit 0
fi

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SELECT_SEED}"

echo "[job] job_id=${SLURM_JOB_ID:-manual} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
printf '[cmd] python -u %q' "${PYTHON_SCRIPT}"
printf ' %q' "${ARGS[@]}"
printf '\n'

python -u "${PYTHON_SCRIPT}" "${ARGS[@]}"

for required in results.json summary.csv aggregate.csv paired_deltas.csv; do
  [ -s "${OUT_DIR}/${required}" ] || fail "missing expected output: ${OUT_DIR}/${required}"
done

DONE_FILE="${OUT_DIR}/DONE.txt"
{
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "job_id=${SLURM_JOB_ID:-manual}"
  echo "models=${#CHECKPOINT_SPECS[@]}"
  echo "layer=${LAYER}"
  echo "timesteps=${TIMESTEPS}"
  echo "samples_per_class=${SAMPLES_PER_CLASS}"
  echo "conditioning=unconditional_null"
  printf 'checkpoint=%s\n' "${CHECKPOINT_SPECS[@]}"
} > "${DONE_FILE}"

echo "[done] unconditional classification audit: ${OUT_DIR}"
echo "[done] manifest: ${DONE_FILE}"
