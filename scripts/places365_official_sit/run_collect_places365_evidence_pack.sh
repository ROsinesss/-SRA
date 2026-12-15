#!/bin/bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/places365_evidence_pack_$(date +%F)}"
HASH_CKPTS="${HASH_CKPTS:-key}"  # none, key, all

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/places365_official_sit/collect_places365_evidence_pack.py \
  --project_root "${PROJECT_ROOT}" \
  --out_dir "${OUT_DIR}" \
  --hash_ckpts "${HASH_CKPTS}"
