#!/bin/bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
HASH_CKPTS="${HASH_CKPTS:-all}"
HASH_SAMPLES="${HASH_SAMPLES:-sha256}"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

if command -v conda >/dev/null 2>&1; then
  source activate mcr2diff
fi

echo "[collect] project_root=${PROJECT_ROOT}"
echo "[collect] hash_ckpts=${HASH_CKPTS}"
echo "[collect] hash_samples=${HASH_SAMPLES}"

python -u scripts/places365_official_sit/collect_places365_final_submission_evidence.py \
  --project-root "${PROJECT_ROOT}" \
  --hash-ckpts "${HASH_CKPTS}" \
  --hash-samples "${HASH_SAMPLES}"

echo "[collect] local downloader reads:"
echo "${PROJECT_ROOT}/results/places365_final_submission_evidence_LATEST.json"
