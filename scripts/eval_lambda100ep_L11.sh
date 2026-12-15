#!/usr/bin/env bash
# Evaluate FID for the L11 100ep ablation runs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/mcr2diff/bin/python}"
NUM_FID="${NUM_FID:-5000}"
CFG_SCALE="${CFG_SCALE:-1.0}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/cifar10.yaml}"
RUN_ID="${RUN_ID:-lambda100ep_20260422_045534}"

STAMP="$(date +%Y%m%d_%H%M%S)"
EVAL_LOG_DIR="logs/eval_${RUN_ID}_${STAMP}"
mkdir -p "$EVAL_LOG_DIR"
SUMMARY="${EVAL_LOG_DIR}/fid_summary.csv"
echo "tag,layer,lambda,checkpoint,fid,num_samples,cfg_scale" > "$SUMMARY"

# tag | layer | lambda | ckpt
RUNS=(
  "L11_lam0005_e100 11 0.005  outputs/${RUN_ID}/dit_cifar10_mcr2_L11_lam0005_e100/checkpoint_final.pt"
  "L11_lam0003_e100 11 0.003  outputs/${RUN_ID}/dit_cifar10_mcr2_L11_lam0003_e100/checkpoint_final.pt"
  "L11_lam0001_e100 11 0.001  outputs/${RUN_ID}/dit_cifar10_mcr2_L11_lam0001_e100/checkpoint_final.pt"
  "L11_lam00003_e100 11 0.0003 outputs/${RUN_ID}/dit_cifar10_mcr2_L11_lam00003_e100/checkpoint_final.pt"
)

for row in "${RUNS[@]}"; do
  read -r TAG LAYER LAM CKPT <<< "$row"
  LOG="${EVAL_LOG_DIR}/eval_${TAG}.log"
  echo "[EVAL] tag=${TAG} ckpt=${CKPT}"

  if [[ ! -f "$CKPT" ]]; then
    echo "[EVAL] WARN: ckpt not found, skip"
    echo "${TAG},${LAYER},${LAM},${CKPT},MISSING,${NUM_FID},${CFG_SCALE}" >> "$SUMMARY"
    continue
  fi

  # Wipe any stale cached samples for this tag to avoid reusing samples from a
  # previous evaluation of a different checkpoint (eval_model.py keys cache only
  # by --tag, not by --ckpt).
  rm -rf "eval_results/fid_samples_${TAG}"

  set +e
  PYTHONUNBUFFERED=1 env PYTHONPATH=. "$PYTHON_BIN" eval_model.py \
    --ckpt "$CKPT" \
    --tag "$TAG" \
    --config "$EVAL_CONFIG" \
    --num_fid "$NUM_FID" \
    --cfg_scale "$CFG_SCALE" \
    --skip_grid > "$LOG" 2>&1
  RC=$?
  set -e

  FID="NA"
  if [[ "$RC" -eq 0 ]]; then
    FID=$(grep -E "^\s*FID:" "$LOG" | tail -1 | awk '{print $2}')
    [[ -z "$FID" ]] && FID="NA"
  fi
  echo "${TAG},${LAYER},${LAM},${CKPT},${FID},${NUM_FID},${CFG_SCALE}" >> "$SUMMARY"
  echo "[EVAL] tag=${TAG} fid=${FID} rc=${RC}"
done

echo
echo "=== FID Summary ==="
column -ts, "$SUMMARY"
echo "Saved: $SUMMARY"
