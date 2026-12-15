#!/bin/bash
# Train DiT-S/2 + MCR² L=11 λ=0.5 (300ep) and SiT-S/2 + MCR² L=11 λ=0.5 (300ep)
# from scratch, then sweep 5 cfg values for each. Companion to L7 λ=0.5 study.
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

export MAX_JOBS=2
export NVCC_THREADS=1
export CUDA_CACHE_PATH=/path/to/home/.cache_nv
export CUDA_CACHE_MAXSIZE=4294967296
export TORCHINDUCTOR_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR=/path/to/home/.cache_triton
mkdir -p "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

RPT=reports/2026-05-06_lam05_l11
mkdir -p ${RPT}/logs

# ============================================================
# PART A: DiT-S/2 + MCR² L=11 λ=0.5 (300ep) from scratch
# ============================================================
A_TAG=cifar10_mcr2_ema_layer11_lam05_300_seed42
A_CFG=configs/cifar10_mcr2_ema_layer11_lam05_300.yaml
A_OUT=outputs/${A_TAG}

echo "============================================================"
echo "[A] DiT L11 λ=0.5 train: $(date)"
echo "============================================================"
python -u train.py \
  --config ${A_CFG} \
  --output_dir ${A_OUT} \
  --no_wandb \
  > ${RPT}/logs/${A_TAG}_train.log 2>&1

for CFG in 1.0 1.5 2.0 3.0 4.0; do
  echo "[A] DiT L11 λ=0.5 eval cfg=${CFG}: $(date)"
  python -u eval_model.py \
    --ckpt ${A_OUT}/checkpoint_final.pt \
    --config ${A_CFG} \
    --tag ${A_TAG}_cfg${CFG} \
    --num_fid 10000 --skip_grid --cfg_scale ${CFG} --force \
    > ${RPT}/logs/${A_TAG}_eval_cfg${CFG}.log 2>&1 || echo "[warn] cfg=${CFG} eval failed"
done
{ echo "DiT-L11 MCR² λ=0.5 FID-10k:"
  for CFG in 1.0 1.5 2.0 3.0 4.0; do
    F=$(grep -aE "FID(_score)?\s*[:=]" ${RPT}/logs/${A_TAG}_eval_cfg${CFG}.log 2>/dev/null | tail -1 || echo "N/A")
    printf "  cfg=%-4s -> %s\n" "${CFG}" "${F}"
  done
} | tee ${RPT}/logs/${A_TAG}_cfg_sweep_summary.txt

# ============================================================
# PART B: SiT-S/2 + MCR² L=11 λ=0.5 (300ep) from scratch
# ============================================================
B_TAG=cifar10_sit_mcr2_L11_lam05_300_seed42
B_CFG=configs/cifar10_sit_mcr2_L11_lam05_300.yaml
B_OUT=outputs/${B_TAG}

echo "============================================================"
echo "[B] SiT L11 λ=0.5 train: $(date)"
echo "============================================================"
python -u train.py \
  --config ${B_CFG} \
  --output_dir ${B_OUT} \
  --no_wandb \
  > ${RPT}/logs/${B_TAG}_train.log 2>&1

for CFG in 1.0 1.5 2.0 3.0 4.0; do
  echo "[B] SiT L11 λ=0.5 eval cfg=${CFG}: $(date)"
  python -u eval_model.py \
    --ckpt ${B_OUT}/checkpoint_final.pt \
    --config ${B_CFG} \
    --tag ${B_TAG}_cfg${CFG} \
    --num_fid 10000 --skip_grid --cfg_scale ${CFG} --force \
    > ${RPT}/logs/${B_TAG}_eval_cfg${CFG}.log 2>&1 || echo "[warn] cfg=${CFG} eval failed"
done
{ echo "SiT-L11 MCR² λ=0.5 FID-10k:"
  for CFG in 1.0 1.5 2.0 3.0 4.0; do
    F=$(grep -aE "FID(_score)?\s*[:=]" ${RPT}/logs/${B_TAG}_eval_cfg${CFG}.log 2>/dev/null | tail -1 || echo "N/A")
    printf "  cfg=%-4s -> %s\n" "${CFG}" "${F}"
  done
} | tee ${RPT}/logs/${B_TAG}_cfg_sweep_summary.txt

echo "============================================================"
echo "ALL DONE: $(date)"
echo "============================================================"
