#!/usr/bin/env bash
# Phase 0 training queue: waits for current GPU job to free, then trains
# SiT L7 → SiT L11 sequentially.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/mcr2diff/bin/python}"
LOG_DIR="logs/phase0_queue_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
QUEUE_LOG="$LOG_DIR/queue.log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$QUEUE_LOG"; }

wait_for_gpu_free() {
  log "Waiting for GPU to be free (no train.py / eval_model.py running)..."
  while pgrep -af "python.*train\.py|python.*eval_model\.py" >/dev/null 2>&1; do
    sleep 60
  done
  log "GPU is free."
  sleep 10  # let CUDA release
}

run_one() {
  local tag="$1"
  local cfg="$2"
  local outdir="$3"
  local trainlog="$LOG_DIR/train_${tag}.log"

  wait_for_gpu_free

  log "START $tag  cfg=$cfg  out=$outdir"
  PYTHONUNBUFFERED=1 env PYTHONPATH=. "$PYTHON_BIN" train.py \
      --config "$cfg" \
      --output_dir "$outdir" \
      --no_wandb > "$trainlog" 2>&1
  local rc=$?
  log "DONE  $tag  exit=$rc  log=$trainlog"
  return $rc
}

# Job list:  TAG | CONFIG | OUTPUT_DIR
JOBS=(
  "sit_L7_lam0003_300|configs/cifar10_sit_mcr2_L7_lam0003_300.yaml|outputs/cifar10_sit_mcr2_L7_lam0003_300"
  "sit_L11_lam0003_300|configs/cifar10_sit_mcr2_L11_lam0003_300.yaml|outputs/cifar10_sit_mcr2_L11_lam0003_300"
)

log "Queue log dir: $LOG_DIR"
log "Jobs: ${#JOBS[@]}"

for entry in "${JOBS[@]}"; do
  IFS='|' read -r tag cfg out <<< "$entry"
  run_one "$tag" "$cfg" "$out" || log "WARN $tag failed (continuing)"
done

log "ALL DONE"
