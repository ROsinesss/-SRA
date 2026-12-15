#!/bin/bash
set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
PACK_NAME="places365_evidence_pack_hashall_$(date +%F)"
OUT_DIR="${PROJECT_ROOT}/results/${PACK_NAME}"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[pack] project_root=${PROJECT_ROOT}"
echo "[pack] out_dir=${OUT_DIR}"
echo "[pack] hash_ckpts=all"

python -u scripts/places365_official_sit/collect_places365_evidence_pack.py \
  --project_root "${PROJECT_ROOT}" \
  --out_dir "${OUT_DIR}" \
  --hash_ckpts all

echo "[done] download this file:"
echo "${OUT_DIR}.tar.gz"
