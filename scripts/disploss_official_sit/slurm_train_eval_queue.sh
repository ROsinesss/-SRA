#!/bin/bash
#SBATCH --job-name=sit_ofc_q
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=168:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_ROOT="${PROJECT_ROOT}/scripts/disploss_official_sit"
RESULT_ROOT="${PROJECT_ROOT}/results/disploss_official_sit"
EVAL_ROOT="${PROJECT_ROOT}/results/eval_disploss_official_sit"
VAE_PATH="${PROJECT_ROOT}/pretrained/sd-vae-ft-ema"
REF_DIR="${PROJECT_ROOT}/data/imagenet50_real"
LATENT_DIR="${PROJECT_ROOT}/data/imagenet_latents_50"

RUN_LIST="${RUN_LIST:-baseline_official400 disploss_lam025_official400}"
NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-10000}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "${RESULT_ROOT}" "${EVAL_ROOT}" "${PROJECT_ROOT}/results/logs"

test -d "${REF_DIR}"
test -f "${LATENT_DIR}/latents.npy"
test -f "${LATENT_DIR}/labels.npy"
test -d "${VAE_PATH}"
python -u scripts/preflight_bnu_runtime.py --vae_model "${VAE_PATH}"

run_one() {
  local run_name="$1"
  local config=""
  local tag=""

  case "${run_name}" in
    baseline_official400)
      config="${EXP_ROOT}/configs/in50_sitB2_baseline_official400.yaml"
      tag="in50_sitB2_baseline_official400"
      ;;
    disploss_lam025_official400)
      config="${EXP_ROOT}/configs/in50_sitB2_disploss_lam025_official400.yaml"
      tag="in50_sitB2_disploss_lam025_official400"
      ;;
    *)
      echo "[error] unknown run: ${run_name}"
      exit 2
      ;;
  esac

  local output_dir="${RESULT_ROOT}/${run_name}"
  mkdir -p "${output_dir}"
  echo "[run] ${run_name}"
  echo "[run] config=${config}"
  echo "[run] output_dir=${output_dir}"

  if [ -f "${output_dir}/checkpoint_final.pt" ]; then
    echo "[train] checkpoint_final.pt exists, skip: ${output_dir}"
  else
    python -u scripts/disploss_official_sit/train_official_sit_cached_latents.py \
      --config "${config}" \
      --output_dir "${output_dir}"
  fi

  python -u scripts/disploss_official_sit/sample_official_sit_npz.py \
    --config "${config}" \
    --ckpt "${output_dir}/checkpoint_final.pt" \
    --out_root "${EVAL_ROOT}" \
    --tag "${tag}" \
    --ref_dir "${REF_DIR}" \
    --num_samples "${NUM_EVAL_SAMPLES}" \
    --batch_size 128 \
    --vae_batch_size 8 \
    --official_time \
    --label_mode random \
    --adm_eval_hint
}

for run_name in ${RUN_LIST}; do
  run_one "${run_name}"
done
