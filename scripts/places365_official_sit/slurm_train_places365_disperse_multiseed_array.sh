#!/bin/bash
#SBATCH --job-name=pl365_disp_seeds
#SBATCH -p dgx
#SBATCH -o slurm-%A_%a.out
#SBATCH -e slurm-%A_%a.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00
#SBATCH --array=0-1%1

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
TRAIN_WRAPPER="${PROJECT_ROOT}/scripts/places365_official_sit/slurm_train_places365_seeded_10ep.sh"
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID_OVERRIDE:-}}"
REG_LAMBDA="0.25"
FEATURE_LAYER="2"
DRY_RUN="${DRY_RUN:-0}"

case "${TASK_ID}" in
  0) SEED=1 ;;
  1) SEED=2 ;;
  *) fail "SLURM_ARRAY_TASK_ID must be 0 or 1; got '${TASK_ID}'" ;;
esac

RUN_KEY="places365_main_disperse_lam025_seed${SEED}"
OUT_DIR="${PROJECT_ROOT}/results/${RUN_KEY}"
FINAL_CKPT="${OUT_DIR}/checkpoint_final.pt"
RESUME=""

[ -f "${TRAIN_WRAPPER}" ] || fail "training wrapper not found: ${TRAIN_WRAPPER}"

if [ "${DRY_RUN}" != "1" ]; then
  if [ -s "${FINAL_CKPT}" ]; then
    echo "[skip] completed training exists: ${FINAL_CKPT}"
    exit 0
  fi

  if [ -d "${OUT_DIR}" ] && [ -n "$(find "${OUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
    if [ -d "${OUT_DIR}/checkpoints" ]; then
      RESUME="$(find "${OUT_DIR}/checkpoints" -maxdepth 1 -type f -name '*.pt' | sort | tail -n 1)"
    fi
    [ -n "${RESUME}" ] || \
      fail "non-empty output has no resumable checkpoint: ${OUT_DIR}"
    echo "[resume] key=${RUN_KEY} checkpoint=${RESUME}"
  fi
fi

echo "[array] job=${SLURM_ARRAY_JOB_ID:-manual} task=${TASK_ID}"
echo "[run] key=${RUN_KEY} method=disperse train_seed=${SEED} lambda=${REG_LAMBDA}"
echo "[run] out_dir=${OUT_DIR} feature_layer=${FEATURE_LAYER}"

PROJECT_ROOT="${PROJECT_ROOT}" \
METHOD="disperse" \
SEED="${SEED}" \
REG_LAMBDA="${REG_LAMBDA}" \
FEATURE_LAYER="${FEATURE_LAYER}" \
OUT_DIR="${OUT_DIR}" \
RESUME="${RESUME}" \
DRY_RUN="${DRY_RUN}" \
  bash "${TRAIN_WRAPPER}"
