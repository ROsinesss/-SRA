#!/usr/bin/env bash
# Legacy runner kept for the SiT MCR² sanity run only.
# UNet training has been removed from the active migration path.
set -e
cd /path/to/mcr2diff_project
source activate mcr2diff
PY=python
mkdir -p logs

echo "[$(date '+%F %T')] >>> SiT-S/2 + MCR² λ=0.003 L5 300ep" | tee -a logs/univ_mcr2_runner.log
$PY -u train.py \
  --config configs/cifar10_sit_mcr2_lam0003_300.yaml \
  --output_dir outputs/cifar10_sit_mcr2_lam0003_300 \
  > logs/sit_mcr2_train.log 2>&1
echo "[$(date '+%F %T')] <<< SiT done" | tee -a logs/univ_mcr2_runner.log

echo "[$(date '+%F %T')] ALL DONE" | tee -a logs/univ_mcr2_runner.log
