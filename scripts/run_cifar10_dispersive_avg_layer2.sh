#!/bin/bash
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs outputs eval_results

TAG=cifar10_dispersive_avg_layer2_300_seed42
CONFIG=configs/cifar10_dispersive_avg_layer2_300.yaml
OUTDIR=outputs/${TAG}

echo "[D&D-avg] start: $(date)"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader | head -1

# ---- 训练 ----
echo "[D&D-avg] train"
python -u train.py \
  --config ${CONFIG} \
  --output_dir ${OUTDIR} \
  --no_wandb \
  > logs/${TAG}_train.log 2>&1

# ---- CFG 扫: 对最终 ckpt 在多个 cfg_scale 下做 FID-10k ----
for CFG in 1.0 1.5 2.0 3.0 4.0; do
  echo "[D&D-avg] eval cfg=${CFG}: $(date)"
  python -u eval_model.py \
    --ckpt ${OUTDIR}/checkpoint_final.pt \
    --config ${CONFIG} \
    --tag ${TAG}_cfg${CFG} \
    --num_fid 10000 \
    --skip_grid \
    --cfg_scale ${CFG} \
    --force \
    > logs/${TAG}_eval_cfg${CFG}.log 2>&1 || echo "[warn] cfg=${CFG} eval failed"
done

# ---- 汇总 CFG 扫结果 ----
echo "[D&D-avg] CFG sweep summary:"
for CFG in 1.0 1.5 2.0 3.0 4.0; do
  FID=$(grep -aE "FID(_score)?\s*[:=]" logs/${TAG}_eval_cfg${CFG}.log 2>/dev/null | tail -1 || echo "N/A")
  printf "  cfg=%-4s -> %s\n" "${CFG}" "${FID}"
done | tee logs/${TAG}_cfg_sweep_summary.txt

echo "[D&D-avg] done: $(date)"
#!/bin/bash
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs outputs eval_results

TAG=cifar10_dispersive_avg_layer2_300_seed42
CONFIG=configs/cifar10_dispersive_avg_layer2_300.yaml
OUTDIR=outputs/${TAG}

echo "[D&D-avg] start: $(date)"

echo "[D&D-avg] train"
python train.py \
  --config ${CONFIG} \
  --output_dir ${OUTDIR} \
  --no_wandb \
  > logs/${TAG}_train.log 2>&1

echo "[D&D-avg] eval (FID 10k)"
python eval_model.py \
  --ckpt ${OUTDIR}/checkpoint_final.pt \
  --config ${CONFIG} \
  --tag ${TAG} \
  --num_fid 10000 \
  --skip_grid \
  > logs/${TAG}_eval.log 2>&1

echo "[D&D-avg] done: $(date)"
