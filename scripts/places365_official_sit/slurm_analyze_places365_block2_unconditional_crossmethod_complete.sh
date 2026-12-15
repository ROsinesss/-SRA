#!/bin/bash
#SBATCH --job-name=pl365_ucls_all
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
PYTHON_SCRIPT="${PROJECT_ROOT}/scripts/places365_official_sit/analyze_places365_unconditional_classification.py"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/places365_block2_unconditional_crossmethod_complete}"
ARCHIVE="${ARCHIVE:-${PROJECT_ROOT}/results/places365_block2_unconditional_crossmethod_complete.tar.gz}"

LAYER="${LAYER:-2}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-32}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SELECT_SEED="${SELECT_SEED:-42}"
PRIMARY_NOISE_SEED="${PRIMARY_NOISE_SEED:-1234}"
CONTROL_NOISE_SEED="${CONTROL_NOISE_SEED:-4321}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
RIDGE_ALPHAS="${RIDGE_ALPHAS:-0.001,0.01,0.1}"
PRIMARY_RIDGE_ALPHA="${PRIMARY_RIDGE_ALPHA:-0.01}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

CHECKPOINT_SPECS=(
  "baseline_original=${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt"
  "disperse_original=${PROJECT_ROOT}/results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip/checkpoint_final.pt"
  "mcrr001_original=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoint_final.pt"
  "mcrr003_original=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoint_final.pt"
)

[ -f "${PYTHON_SCRIPT}" ] || fail "analysis script not found: ${PYTHON_SCRIPT}"
[ -s "${LATENT_DIR}/latents.npy" ] || fail "latent array not found: ${LATENT_DIR}/latents.npy"
[ -s "${LATENT_DIR}/labels.npy" ] || fail "label array not found: ${LATENT_DIR}/labels.npy"

echo "[precheck] project_root=${PROJECT_ROOT}"
echo "[precheck] latent_dir=${LATENT_DIR}"
echo "[precheck] out_root=${OUT_ROOT}"
echo "[precheck] layer=${LAYER} samples_per_class=${SAMPLES_PER_CLASS}"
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

run_stage() {
  local stage="$1"
  local timesteps="$2"
  local noise_seed="$3"
  local out_dir="${OUT_ROOT}/${stage}"
  local -a args

  if [ -s "${out_dir}/results.json" ] && \
     [ -s "${out_dir}/summary.csv" ] && \
     [ -s "${out_dir}/aggregate.csv" ] && \
     [ -s "${out_dir}/paired_deltas.csv" ]; then
    echo "[skip] completed stage=${stage} out_dir=${out_dir}"
    return
  fi

  args=(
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
  for spec in "${CHECKPOINT_SPECS[@]}"; do
    args+=(--checkpoint "${spec}")
  done

  echo "[stage] name=${stage} timesteps=${timesteps} noise_seed=${noise_seed}"
  python -u "${PYTHON_SCRIPT}" "${args[@]}"

  for required in results.json summary.csv aggregate.csv paired_deltas.csv; do
    [ -s "${out_dir}/${required}" ] || \
      fail "stage=${stage} missing expected output: ${out_dir}/${required}"
  done
  echo "[stage-done] ${stage}"
}

echo "[job] job_id=${SLURM_JOB_ID:-manual} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"

# Exact match to the completed nine-checkpoint audit: t_index 0..3 therefore
# uses noise seeds 1234..1237 for t=0.25,0.5,0.75,0.999.
run_stage "common4_noise${PRIMARY_NOISE_SEED}" \
  "0.25,0.5,0.75,0.999" "${PRIMARY_NOISE_SEED}"

# Two independent pure-noise controls. At t=0, image labels cannot be inferred
# from x_t unless there is leakage or an unlikely finite-sample fluctuation.
run_stage "t0_noise${PRIMARY_NOISE_SEED}" "0" "${PRIMARY_NOISE_SEED}"
run_stage "t0_noise${CONTROL_NOISE_SEED}" "0" "${CONTROL_NOISE_SEED}"

MANIFEST="${OUT_ROOT}/MANIFEST.txt"
{
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "job_id=${SLURM_JOB_ID:-manual}"
  echo "evidence_level=single_training_run_crossmethod_plus_t0_controls"
  echo "layer=${LAYER}"
  echo "samples_per_class=${SAMPLES_PER_CLASS}"
  echo "selection_seed=${SELECT_SEED}"
  echo "primary_noise_seed=${PRIMARY_NOISE_SEED}"
  echo "control_noise_seed=${CONTROL_NOISE_SEED}"
  echo "conditioning=unconditional_null"
  echo "stage=common4_noise${PRIMARY_NOISE_SEED}:0.25,0.5,0.75,0.999"
  echo "stage=t0_noise${PRIMARY_NOISE_SEED}:0"
  echo "stage=t0_noise${CONTROL_NOISE_SEED}:0"
  printf 'checkpoint=%s\n' "${CHECKPOINT_SPECS[@]}"
} > "${MANIFEST}"

archive_tmp="${ARCHIVE}.tmp"
tar -czf "${archive_tmp}" -C "$(dirname "${OUT_ROOT}")" "$(basename "${OUT_ROOT}")"
mv -f "${archive_tmp}" "${ARCHIVE}"
sha256sum "${ARCHIVE}" > "${ARCHIVE}.sha256"

echo "[done] result_root=${OUT_ROOT}"
echo "[done] archive=${ARCHIVE}"
echo "[done] checksum=${ARCHIVE}.sha256"
