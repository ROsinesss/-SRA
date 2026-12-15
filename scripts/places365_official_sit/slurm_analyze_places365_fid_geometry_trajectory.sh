#!/bin/bash
#SBATCH --job-name=pl365_trajgeo
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=08:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/places365_fid_geometry_trajectory_layer2}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"
LAYERS="${LAYERS:-2}"
TIMESTEPS="${TIMESTEPS:-0,0.05,0.1,0.25,0.5,0.75,0.999}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-16}"
MAX_CLASSES="${MAX_CLASSES:-}"
BATCH_SIZE="${BATCH_SIZE:-128}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
SUBSPACE_K="${SUBSPACE_K:-30}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"
METHODS="${METHODS:-baseline,disperse,mcrr001,mcrr003}"
STEPS="${STEPS:-10000,20000,30000,40000,50000,60000,70000,70440}"
INCLUDE_BUDGET_10K="${INCLUDE_BUDGET_10K:-1}"
WRITE_PLOTS="${WRITE_PLOTS:-1}"

INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
FID_CURVE_MAIN="${FID_CURVE_MAIN:-${PROJECT_ROOT}/results/places365_fid_curve_adm/fid_curve.csv}"
FID_CURVE_MCRR003="${FID_CURVE_MCRR003:-${PROJECT_ROOT}/results/places365_fid_curve_mcrr_lam003_adm/fid_curve.csv}"
FID_CURVE_BUDGET_SMALL="${FID_CURVE_BUDGET_SMALL:-${PROJECT_ROOT}/results/places365_fid_curve_budget_mcrr_smallrho_adm/fid_curve.csv}"
FID_CURVE_BUDGET_RHO025="${FID_CURVE_BUDGET_RHO025:-${PROJECT_ROOT}/results/places365_fid_curve_budget_mcrr_adm/fid_curve.csv}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

method_dir() {
  case "$1" in
    baseline) echo "${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip" ;;
    disperse) echo "${PROJECT_ROOT}/results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip" ;;
    mcrr001) echo "${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip" ;;
    mcrr003) echo "${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip" ;;
    *) echo "unknown method: $1" >&2; exit 2 ;;
  esac
}

checkpoint_for_step() {
  local exp_dir="$1"
  local step="$2"
  local step7
  printf -v step7 "%07d" "${step}"
  if [ "${step}" = "70440" ]; then
    echo "${exp_dir}/checkpoint_final.pt"
  else
    echo "${exp_dir}/checkpoints/${step7}.pt"
  fi
}

ARGS=(
  --latent_dir "${LATENT_DIR}"
  --out_dir "${OUT_DIR}"
  --model_name "${MODEL_NAME}"
  --layers "${LAYERS}"
  --timesteps "${TIMESTEPS}"
  --samples_per_class "${SAMPLES_PER_CLASS}"
  --batch_size "${BATCH_SIZE}"
  --subspace_k "${SUBSPACE_K}"
  --seed "${SELECT_SEED}"
  --noise_seed "${NOISE_SEED}"
  --amp_dtype "${AMP_DTYPE}"
  --no_plots
  --checkpoint "init_disploss_imagenet=${INIT_CKPT}"
)

IFS=',' read -r -a METHOD_LIST <<< "${METHODS}"
IFS=',' read -r -a STEP_LIST <<< "${STEPS}"

for method in "${METHOD_LIST[@]}"; do
  exp_dir="$(method_dir "${method}")"
  for step in "${STEP_LIST[@]}"; do
    printf -v step7 "%07d" "${step}"
    ARGS+=(--checkpoint "${method}_s${step7}=$(checkpoint_for_step "${exp_dir}" "${step}")")
  done
done

if [ "${INCLUDE_BUDGET_10K}" = "1" ]; then
  ARGS+=(--checkpoint "rho005_s010000=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_budget_rho005_lmax003_layer2_10k_cached_hflip/checkpoint_final.pt")
  ARGS+=(--checkpoint "rho010_s010000=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_budget_rho010_lmax003_layer2_10k_cached_hflip/checkpoint_final.pt")
  ARGS+=(--checkpoint "rho025_s010000=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_budget_rho025_lmax003_layer2_10k_cached_hflip/checkpoint_final.pt")
fi

if [ -n "${MAX_CLASSES}" ]; then
  ARGS+=(--max_classes "${MAX_CLASSES}")
fi

echo "[geometry] out_dir=${OUT_DIR}"
python -u scripts/places365_official_sit/analyze_places365_core_geometry.py "${ARGS[@]}"

SUMMARY_ARGS=(
  --geometry_json "${OUT_DIR}/results.json"
  --out_dir "${OUT_DIR}/trajectory_summary"
  --layer "${LAYERS%%,*}"
  --fid_csv "${FID_CURVE_MAIN}"
  --fid_csv "${FID_CURVE_MCRR003}"
  --fid_csv "${FID_CURVE_BUDGET_SMALL}"
  --fid_csv "${FID_CURVE_BUDGET_RHO025}"
)

if [ "${WRITE_PLOTS}" = "1" ]; then
  SUMMARY_ARGS+=(--write_plots)
fi

python -u scripts/places365_official_sit/summarize_places365_fid_geometry_trajectory.py "${SUMMARY_ARGS[@]}"

echo "[done] trajectory analysis complete: ${OUT_DIR}"
