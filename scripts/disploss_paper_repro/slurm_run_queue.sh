#!/bin/bash
#SBATCH --job-name=disp_queue
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=168:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_ROOT="${PROJECT_ROOT}/scripts/disploss_paper_repro"
RESULT_ROOT="${PROJECT_ROOT}/results/disploss_paper_repro"
EVAL_ROOT="${PROJECT_ROOT}/results/eval_disploss_paper_repro"
VAE_PATH="${PROJECT_ROOT}/pretrained/sd-vae-ft-ema"
REF_DIR="${PROJECT_ROOT}/data/imagenet50_real"
LATENT_DIR="${PROJECT_ROOT}/data/imagenet_latents_50"

RUN_LIST="${RUN_LIST:-baseline_long disploss_lam025_long}"
NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-10000}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "${RESULT_ROOT}" "${EVAL_ROOT}" "${PROJECT_ROOT}/results/logs"

echo "[queue] RUN_LIST=${RUN_LIST}"
echo "[queue] NUM_EVAL_SAMPLES=${NUM_EVAL_SAMPLES}"
echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] LATENT_DIR=${LATENT_DIR}"
echo "[path] REF_DIR=${REF_DIR}"
echo "[path] VAE_PATH=${VAE_PATH}"
echo "[path] EVAL_ROOT=${EVAL_ROOT}"

test -f "${LATENT_DIR}/latents.npy"
test -f "${LATENT_DIR}/labels.npy"
test -d "${REF_DIR}"
test -d "${VAE_PATH}"
python -u scripts/preflight_bnu_runtime.py --vae_model "${VAE_PATH}"

run_one() {
  local run_name="$1"
  local config=""
  local tag=""

  case "${run_name}" in
    baseline)
      config="${EXP_ROOT}/configs/in50_latent_sitB2_baseline_80.yaml"
      tag="in50_sitB2_baseline_80"
      ;;
    disploss_lam025)
      config="${EXP_ROOT}/configs/in50_latent_sitB2_disploss_flatten_l2_lam025_80.yaml"
      tag="in50_sitB2_disploss_flatten_l2_lam025_80"
      ;;
    baseline_long)
      config="${EXP_ROOT}/configs/in50_latent_sitB2_baseline_400.yaml"
      tag="in50_sitB2_baseline_400"
      ;;
    disploss_lam025_long)
      config="${EXP_ROOT}/configs/in50_latent_sitB2_disploss_flatten_l2_lam025_400.yaml"
      tag="in50_sitB2_disploss_flatten_l2_lam025_400"
      ;;
    disploss_lam05)
      config="${EXP_ROOT}/configs/in50_latent_sitB2_disploss_flatten_l2_lam05_80.yaml"
      tag="in50_sitB2_disploss_flatten_l2_lam05_80"
      ;;
    *)
      echo "[error] unknown run: ${run_name}"
      exit 2
      ;;
  esac

  local output_dir="${RESULT_ROOT}/${run_name}"
  mkdir -p "${output_dir}"

  echo
  echo "============================================================"
  echo "[run] ${run_name}"
  echo "[run] config=${config}"
  echo "[run] output_dir=${output_dir}"
  echo "[run] tag=${tag}"
  echo "============================================================"

  test -f "${config}"

  if [ -f "${output_dir}/checkpoint_final.pt" ]; then
    echo "[train] checkpoint_final.pt exists, skip training: ${output_dir}"
  else
    python -u train.py \
      --config "${config}" \
      --output_dir "${output_dir}" \
      --no_wandb
  fi

  python -u scripts/disploss_paper_repro/sample_adm_npz.py \
    --config "${config}" \
    --ckpt "${output_dir}/checkpoint_final.pt" \
    --out_root "${EVAL_ROOT}" \
    --tag "${tag}" \
    --ref_dir "${REF_DIR}" \
    --num_samples "${NUM_EVAL_SAMPLES}" \
    --batch_size 128 \
    --vae_batch_size 8 \
    --label_mode random \
    --adm_eval_hint
}

for run_name in ${RUN_LIST}; do
  run_one "${run_name}"
done

python -u scripts/disploss_paper_repro/summarize_results.py
