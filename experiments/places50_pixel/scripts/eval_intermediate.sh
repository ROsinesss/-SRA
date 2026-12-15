#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

REAL_DIR="data/places50_real_32"
NUM_SAMPLES=10000
BATCH_SIZE=64
EPOCHS="49 99 149 199"
EXPERIMENTS="baseline mcr2_lam0003"

echo "=========================================="
echo "  Places365-50 Pixel Intermediate Evaluation"
echo "  Experiments: ${EXPERIMENTS}"
echo "  Epochs: ${EPOCHS}"
echo "=========================================="
echo "Start: $(date)"

for exp in ${EXPERIMENTS}; do
  for ep in ${EPOCHS}; do
    ckpt="experiments/places50_pixel/outputs/${exp}/checkpoint_epoch$(printf '%04d' ${ep}).pt"
    if [ ! -f "${ckpt}" ]; then
      echo "[SKIP] ${exp} ep${ep}: checkpoint not found"
      continue
    fi

    eval_dir="experiments/places50_pixel/eval_results/${exp}_ep${ep}_cfg1.0"

    # Skip if already done
    if [ -f "${eval_dir}/result_*.json" ] 2>/dev/null; then
      echo "[CACHED] ${exp} ep${ep}"
      continue
    fi

    echo ""
    echo "[EVAL] ${exp} ep${ep} → ${eval_dir}  — $(date)"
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
echo "  All evaluations complete: $(date)"
echo "=========================================="
