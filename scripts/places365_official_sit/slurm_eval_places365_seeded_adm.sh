#!/bin/bash
#SBATCH --job-name=pl365_seeded_adm
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
SAMPLE_NPZ="${SAMPLE_NPZ:-}"
REF_NPZ="${REF_NPZ:-${PROJECT_ROOT}/data/adm/places365_val256_adm_reference.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
OUT_JSON="${OUT_JSON:-}"
BATCH_SIZE="${BATCH_SIZE:-1}"
DRY_RUN="${DRY_RUN:-0}"

[ -n "${SAMPLE_NPZ}" ] || fail "SAMPLE_NPZ is required"
OUT_JSON="${OUT_JSON:-${SAMPLE_NPZ%.npz}.places365_val_adm_metrics.json}"

ARGS=(
  --sample_npz "${SAMPLE_NPZ}"
  --ref_npz "${REF_NPZ}"
  --inception_graph "${INCEPTION_GRAPH}"
  --out_json "${OUT_JSON}"
  --batch_size "${BATCH_SIZE}"
)

printf '[cmd] python -u scripts/disploss_official_sit/eval_adm_fid_official.py'
printf ' %q' "${ARGS[@]}"
printf '\n'

if [ "${DRY_RUN}" = "1" ]; then
  exit 0
fi

[ -f "${SAMPLE_NPZ}" ] || fail "sample npz not found: ${SAMPLE_NPZ}"
[ -f "${REF_NPZ}" ] || fail "Places365 ADM reference not found: ${REF_NPZ}"
[ -f "${INCEPTION_GRAPH}" ] || fail "Inception graph not found: ${INCEPTION_GRAPH}"

source activate mcr2diff
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/disploss_official_sit/eval_adm_fid_official.py "${ARGS[@]}"
cat "${OUT_JSON}"
