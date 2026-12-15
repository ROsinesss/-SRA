#!/bin/bash
# E2: SiT-S/2 + MCR² (L7, λ=0.003, 300ep) WITH fixed class-label permutation.
# Tests whether MCR²'s benefit on SiT depends on TRUE class identity (H1)
# or only on 10-cluster geometric structure (H0).
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs outputs eval_results
mkdir -p reports/2026-05-03_e2_label_shuffle/logs

TAG=cifar10_sit_mcr2_L7_lam0003_300_labelperm
CONFIG=configs/cifar10_sit_mcr2_L7_lam0003_300_labelperm.yaml
OUTDIR=outputs/${TAG}
RPT=reports/2026-05-03_e2_label_shuffle/logs

echo "[E2] start: $(date)"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader | head -1

# ---- train ----
echo "[E2] train"
python -u train.py \
  --config ${CONFIG} \
  --output_dir ${OUTDIR} \
  --no_wandb \
  > ${RPT}/${TAG}_train.log 2>&1

# ---- CFG sweep: FID-10k @ cfg ∈ {1.0, 1.5, 2.0, 3.0, 4.0} ----
for CFG in 1.0 1.5 2.0 3.0 4.0; do
  echo "[E2] eval cfg=${CFG}: $(date)"
  python -u eval_model.py \
    --ckpt ${OUTDIR}/checkpoint_final.pt \
    --config ${CONFIG} \
    --tag ${TAG}_cfg${CFG} \
    --num_fid 10000 \
    --skip_grid \
    --cfg_scale ${CFG} \
    --force \
    > ${RPT}/${TAG}_eval_cfg${CFG}.log 2>&1 || echo "[warn] cfg=${CFG} eval failed"
done

# ---- summary ----
echo "[E2] CFG sweep summary:"
for CFG in 1.0 1.5 2.0 3.0 4.0; do
  FID=$(grep -aE "FID(_score)?\s*[:=]" ${RPT}/${TAG}_eval_cfg${CFG}.log 2>/dev/null | tail -1 || echo "N/A")
  printf "  cfg=%-4s -> %s\n" "${CFG}" "${FID}"
done | tee ${RPT}/${TAG}_cfg_sweep_summary.txt

echo "[E2] done: $(date)"
