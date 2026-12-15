#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

echo "=========================================="
echo "  Places365-50 Pixel Space Training"
echo "  baseline (200ep) → mcr2_lam0003 (200ep)"
echo "=========================================="
echo "Start: $(date)"

# --- 1. Baseline ---
echo ""
echo "[1/2] Training baseline..."
PYTHONPATH="." python train.py \
    --config experiments/places50_pixel/configs/baseline.yaml \
    --output_dir experiments/places50_pixel/outputs/baseline

echo "[1/2] Baseline done: $(date)"

# --- 2. MCR² λ=0.003 ---
echo ""
echo "[2/2] Training mcr2_lam0003..."
PYTHONPATH="." python train.py \
    --config experiments/places50_pixel/configs/mcr2_lam0003.yaml \
    --output_dir experiments/places50_pixel/outputs/mcr2_lam0003

echo "[2/2] MCR² λ=0.003 done: $(date)"

echo ""
echo "=========================================="
echo "  All training complete: $(date)"
echo "=========================================="
