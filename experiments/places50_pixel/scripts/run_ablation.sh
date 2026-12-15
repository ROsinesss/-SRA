#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

EXPERIMENTS="mcr2_lam001 mcr2_lam003 mcr2_lam01"
REAL_DIR="data/places50_real_32"
NUM_SAMPLES=10000
BATCH_SIZE=64
EPOCHS="24 49 74 99"

echo "=========================================="
echo "  Places365-50 Lambda Ablation"
echo "  λ = 0.01, 0.03, 0.1  ×  100ep"
echo "=========================================="
echo "Start: $(date)"

# --- Training ---
for exp in ${EXPERIMENTS}; do
  echo ""
  echo "[TRAIN] ${exp} — $(date)"
  PYTHONPATH="." python train.py \
    --config "experiments/places50_pixel/configs/${exp}.yaml" \
    --output_dir "experiments/places50_pixel/outputs/${exp}"
  echo "[TRAIN DONE] ${exp} — $(date)"
done

# --- Evaluation ---
echo ""
echo "=========================================="
echo "  Evaluation"
echo "=========================================="

for exp in ${EXPERIMENTS}; do
  for ep in ${EPOCHS}; do
    ckpt="experiments/places50_pixel/outputs/${exp}/checkpoint_epoch$(printf '%04d' ${ep}).pt"
    if [ ! -f "${ckpt}" ]; then
      echo "[SKIP] ${exp} ep${ep}: checkpoint not found"
      continue
    fi

    eval_dir="experiments/places50_pixel/eval_results/${exp}_ep${ep}_cfg1.0"

    if ls "${eval_dir}"/result_*.json 1>/dev/null 2>&1; then
      echo "[CACHED] ${exp} ep${ep}"
      continue
    fi

    echo "[EVAL] ${exp} ep${ep} — $(date)"
    PYTHONPATH="." python eval_imagenet.py \
      --config "experiments/places50_pixel/configs/${exp}.yaml" \
      --checkpoint "${ckpt}" \
      --output_dir "${eval_dir}" \
      --num_samples ${NUM_SAMPLES} \
      --batch_size ${BATCH_SIZE} \
      --cfg_scale 1.0 \
      --real_dir "${REAL_DIR}" \
      --skip_sfid
    echo "[DONE] ${exp} ep${ep} — $(date)"
  done
done

echo ""
echo "=========================================="
echo "  All ablation complete: $(date)"
echo "=========================================="
