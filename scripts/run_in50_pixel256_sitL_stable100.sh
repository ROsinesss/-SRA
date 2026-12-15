#!/usr/bin/env bash
# ============================================================
# IN50 Pixel-Level SiT-L/16 no-CFG stable baseline, lr=5e-5, 100 epochs
# ============================================================

set -e
set -u
set -o pipefail

PROJ=/path/to/mcr2diff_project
cd "$PROJ"

source activate mcr2diff
export PYTHONPATH="${PROJ}:${PYTHONPATH:-}"

export PYTORCH_ALLOC_CONF=expandable_segments:True

TAG=in50_pixel256_sitL_stable100_lr5e5_p16
CONFIG=configs/in50_pixel256_sitL_stable_100.yaml
OUT_DIR=outputs/${TAG}
RPT=reports/$(date +%F)_${TAG}
IMAGENET_DIR=${IMAGENET_DIR:-/path/to/home/datasets/imagenet/data}
REF_DIR=data/imagenet50_real
EVAL_ROOT=eval_results/in50_sitL_stable100_lr5e5_p16
mkdir -p ${RPT}/logs ${OUT_DIR} ${EVAL_ROOT}

log() { echo "[$(date '+%F %T')] $*" | tee -a ${RPT}/logs/master.log; }

if [[ ! -d ${REF_DIR} ]]; then
  log "[Step 1] Build ImageNet-50 subset -> ${REF_DIR}"
  if compgen -G "${IMAGENET_DIR}/*.parquet" > /dev/null; then
    python -u scripts/prepare_imagenet50_from_parquet.py \
      --parquet_dir "${IMAGENET_DIR}" \
      --output_dir "${REF_DIR}" \
      --seed 42 \
      --num_classes 50 \
      > ${RPT}/logs/prep_in50_subset.log 2>&1
  else
    python -u scripts/prepare_imagenet50_from_folder.py \
      --imagenet_dir "${IMAGENET_DIR}" \
      --output_dir "${REF_DIR}" \
      --mode symlink \
      --seed 42 \
      --num_classes 50 \
      > ${RPT}/logs/prep_in50_subset.log 2>&1
  fi
  log "[Step 1] Done: ${REF_DIR}"
else
  log "[Step 1] Skip, existing ${REF_DIR}"
fi

if [[ ! -f ${OUT_DIR}/checkpoint_final.pt ]]; then
  log "[Step 2] Train SiT-L/16: lr=5e-5, warmup=10ep, clip=1.0, 100 epochs"
  python -u train.py \
    --config ${CONFIG} \
    --output_dir ${OUT_DIR} \
    --no_wandb \
    > ${RPT}/logs/train.log 2>&1
  log "[Step 2] Training done"
else
  log "[Step 2] Skip, existing ${OUT_DIR}/checkpoint_final.pt"
fi

log "[Step 3] Final FID-10k eval (cfg=1.0, Heun-100)"
python -u eval_in50_sitL.py \
  --config ${CONFIG} \
  --ckpt ${OUT_DIR}/checkpoint_final.pt \
  --ref_dir ${REF_DIR} \
  --num_samples 10000 --batch_size 64 \
  --num_steps 100 --cfg_scale 1.0 \
  --tag ${TAG}_cfg1.0_heun100 \
  --out_root ${EVAL_ROOT} \
  --force \
  > ${RPT}/logs/eval_cfg1.0_heun100.log 2>&1

FID=$(grep -aE "FID =" ${RPT}/logs/eval_cfg1.0_heun100.log | tail -1 || echo "N/A")
log "[Step 3] Eval done: ${FID}"

log "ALL DONE."
