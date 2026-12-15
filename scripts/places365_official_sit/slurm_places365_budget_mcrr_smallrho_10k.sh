#!/bin/bash
#SBATCH --job-name=pl365_bcsr10
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"

TASK="${TASK:-all}"              # all, train, eval, geometry
RHOS="${RHOS:-005,010}"          # comma-separated tokens: 005,010
MAX_STEPS="${MAX_STEPS:-10000}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-32}"
LR="${LR:-2e-5}"
FEATURE_LAYER="${FEATURE_LAYER:-2}"
LAMBDA_MAX="${LAMBDA_MAX:-0.03}"
TRAIN_AMP_DTYPE="${TRAIN_AMP_DTYPE:-none}"
FORCE_TRAIN="${FORCE_TRAIN:-0}"

FID_OUT_ROOT="${FID_OUT_ROOT:-${PROJECT_ROOT}/results/places365_fid_curve_budget_mcrr_smallrho_adm}"
NUM_SAMPLES="${NUM_SAMPLES:-10000}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
FID_BATCH_SIZE="${FID_BATCH_SIZE:-1}"
SEED="${SEED:-42}"
CFG_SCALE="${CFG_SCALE:-1.5}"
NUM_STEPS="${NUM_STEPS:-250}"
FORCE_SAMPLE="${FORCE_SAMPLE:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

GEOM_OUT_DIR="${GEOM_OUT_DIR:-${PROJECT_ROOT}/results/places365_budget_mcrr_smallrho_10k_geometry}"
GEOM_LAYERS="${GEOM_LAYERS:-2}"
GEOM_TIMESTEPS="${GEOM_TIMESTEPS:-0,0.05,0.1,0.25,0.5,0.75,0.999}"
GEOM_SAMPLES_PER_CLASS="${GEOM_SAMPLES_PER_CLASS:-16}"
GEOM_MAX_CLASSES="${GEOM_MAX_CLASSES:-}"
GEOM_BATCH_SIZE="${GEOM_BATCH_SIZE:-128}"
GEOM_AMP_DTYPE="${GEOM_AMP_DTYPE:-bf16}"
INCLUDE_RHO025_GEOM="${INCLUDE_RHO025_GEOM:-1}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
  fi
fi

IFS=',' read -r -a RHO_LIST <<< "${RHOS}"

rho_ratio() {
  case "$1" in
    005) echo "0.05" ;;
    010) echo "0.10" ;;
    025) echo "0.25" ;;
    *) echo "$1" ;;
  esac
}

rho_method() {
  echo "mcrr_budget_rho$1"
}

rho_out_dir() {
  echo "${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_budget_rho$1_lmax003_layer2_10k_cached_hflip"
}

train_one() {
  local rho="$1"
  local ratio
  local out_dir
  ratio="$(rho_ratio "${rho}")"
  out_dir="$(rho_out_dir "${rho}")"

  if [ "${FORCE_TRAIN}" != "1" ] && [ -f "${out_dir}/checkpoints/0010000.pt" ]; then
    echo "[skip train] rho=${ratio} checkpoint exists: ${out_dir}/checkpoints/0010000.pt"
    return
  fi

  echo "[train] rho=${ratio} out_dir=${out_dir}"
  python -u scripts/places365_official_sit/train_places365_finetune_cached_latents.py \
    --latent_dir "${LATENT_DIR}" \
    --out_dir "${out_dir}" \
    --init_ckpt "${INIT_CKPT}" \
    --model_name "${MODEL_NAME}" \
    --max_steps "${MAX_STEPS}" \
    --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
    --lr "${LR}" \
    --weight_decay 0 \
    --ema_decay 0.9999 \
    --log_every 100 \
    --ckpt_every 10000 \
    --seed 0 \
    --amp_dtype "${TRAIN_AMP_DTYPE}" \
    --loss_type mcrr \
    --reg_lambda 0.0 \
    --feature_layer "${FEATURE_LAYER}" \
    --pool_mode avg \
    --mcrr_eps 0.5 \
    --mcrr_ema_beta 0.99 \
    --mcrr_budget_mode loss_ratio \
    --mcrr_budget_ratio "${ratio}" \
    --mcrr_lambda_max "${LAMBDA_MAX}"
}

methods_csv() {
  local methods=()
  local rho
  for rho in "${RHO_LIST[@]}"; do
    methods+=("$(rho_method "${rho}")")
  done
  local IFS=','
  echo "${methods[*]}"
}

run_eval() {
  local methods
  methods="$(methods_csv)"
  echo "[eval] methods=${methods} steps=${MAX_STEPS} out_root=${FID_OUT_ROOT}"

  local args=(
    --project_root "${PROJECT_ROOT}"
    --out_root "${FID_OUT_ROOT}"
    --methods "${methods}"
    --steps "${MAX_STEPS}"
    --num_samples "${NUM_SAMPLES}"
    --batch_size "${SAMPLE_BATCH_SIZE}"
    --vae_batch_size "${VAE_BATCH_SIZE}"
    --vae_dtype "${VAE_DTYPE}"
    --fid_batch_size "${FID_BATCH_SIZE}"
    --seed "${SEED}"
    --cfg_scale "${CFG_SCALE}"
    --num_steps "${NUM_STEPS}"
  )

  if [ "${FORCE_SAMPLE}" = "1" ]; then
    args+=(--force_sample)
  fi
  if [ "${FORCE_EVAL}" = "1" ]; then
    args+=(--force_eval)
  fi

  python -u scripts/places365_official_sit/evaluate_places365_fid_curve.py "${args[@]}"
}

run_geometry() {
  echo "[geometry] out_dir=${GEOM_OUT_DIR}"

  local args=(
    --latent_dir "${LATENT_DIR}"
    --out_dir "${GEOM_OUT_DIR}"
    --model_name "${MODEL_NAME}"
    --layers "${GEOM_LAYERS}"
    --timesteps "${GEOM_TIMESTEPS}"
    --samples_per_class "${GEOM_SAMPLES_PER_CLASS}"
    --batch_size "${GEOM_BATCH_SIZE}"
    --amp_dtype "${GEOM_AMP_DTYPE}"
    --checkpoint "init_disploss_imagenet=${INIT_CKPT}"
    --checkpoint "baseline_10k=${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0010000.pt"
    --checkpoint "fixed_mcrr001_10k=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoints/0010000.pt"
    --checkpoint "fixed_mcrr003_10k=${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoints/0010000.pt"
  )

  local rho
  for rho in "${RHO_LIST[@]}"; do
    args+=(--checkpoint "budget_mcrr_rho${rho}_10k=$(rho_out_dir "${rho}")/checkpoint_final.pt")
  done

  if [ "${INCLUDE_RHO025_GEOM}" = "1" ]; then
    local rho025_ckpt="${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_budget_rho025_lmax003_layer2_10k_cached_hflip/checkpoint_final.pt"
    if [ -f "${rho025_ckpt}" ]; then
      args+=(--checkpoint "budget_mcrr_rho025_10k=${rho025_ckpt}")
    else
      echo "[warn] INCLUDE_RHO025_GEOM=1 but missing: ${rho025_ckpt}"
    fi
  fi

  if [ -n "${GEOM_MAX_CLASSES}" ]; then
    args+=(--max_classes "${GEOM_MAX_CLASSES}")
  fi

  python -u scripts/places365_official_sit/analyze_places365_core_geometry.py "${args[@]}"
}

case "${TASK}" in
  train)
    for rho in "${RHO_LIST[@]}"; do
      train_one "${rho}"
    done
    ;;
  eval)
    run_eval
    ;;
  geometry)
    run_geometry
    ;;
  all)
    for rho in "${RHO_LIST[@]}"; do
      train_one "${rho}"
    done
    run_eval
    run_geometry
    ;;
  *)
    echo "Unknown TASK=${TASK}. Use one of: all, train, eval, geometry" >&2
    exit 2
    ;;
esac

echo "[done] TASK=${TASK} RHOS=${RHOS}"
