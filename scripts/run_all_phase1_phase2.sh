#!/bin/bash
set -euo pipefail

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs outputs eval_results

echo "=============================================="
echo "  MCR2-Diffusion 全量实验 (Phase 1 + Phase 2)"
echo "  11个实验串行执行"
echo "  开始时间: $(date)"
echo "=============================================="

BASE_CONFIG="configs/cifar10_mcr2_noema_scaled_semantic_100.yaml"

# ======================================================================
# Phase 1: Multi-Seed (A2-A5)
# ======================================================================

for seed in 123 456 789 2024; do
  TAG="cifar10_mcr2_noema_scaled_semantic_100_seed${seed}"
  echo ""
  echo "[A] seed=${seed} train start: $(date)"
  python train.py \
    --config ${BASE_CONFIG} \
    --output_dir outputs/${TAG} \
    --seed ${seed} \
    --no_wandb \
    > logs/${TAG}_train.log 2>&1
  echo "[A] seed=${seed} train done: $(date)"

  echo "[A] seed=${seed} eval start: $(date)"
  python eval_model.py \
    --ckpt outputs/${TAG}/checkpoint_final.pt \
    --config ${BASE_CONFIG} \
    --tag ${TAG} \
    --num_fid 10000 \
    --skip_grid \
    > logs/${TAG}_eval.log 2>&1
  echo "[A] seed=${seed} eval done: $(date)"
done

# ======================================================================
# Phase 1: Layer Ablation (B1-B3) — layers 6, 9, 10
# ======================================================================

for layer in 6 9 10; do
  TAG="cifar10_mcr2_noema_layer${layer}_100_seed42"
  CFG="configs/cifar10_mcr2_noema_layer${layer}_100.yaml"
  echo ""
  echo "[B] layer=${layer} train start: $(date)"
  python train.py \
    --config ${CFG} \
    --output_dir outputs/${TAG} \
    --no_wandb \
    > logs/${TAG}_train.log 2>&1
  echo "[B] layer=${layer} train done: $(date)"

  echo "[B] layer=${layer} eval start: $(date)"
  python eval_model.py \
    --ckpt outputs/${TAG}/checkpoint_final.pt \
    --config ${CFG} \
    --tag ${TAG} \
    --num_fid 10000 \
    --skip_grid \
    > logs/${TAG}_eval.log 2>&1
  echo "[B] layer=${layer} eval done: $(date)"
done

# ======================================================================
# Phase 1: Timestep Weighting (C1) — linear w(t) = t/T
# ======================================================================

TAG="cifar10_mcr2_noema_tweighted_linear_100_seed42"
CFG="configs/cifar10_mcr2_noema_tweighted_linear_100.yaml"
echo ""
echo "[C1] linear timestep weighting train start: $(date)"
python train.py \
  --config ${CFG} \
  --output_dir outputs/${TAG} \
  --no_wandb \
  > logs/${TAG}_train.log 2>&1
echo "[C1] linear timestep weighting train done: $(date)"

echo "[C1] linear timestep weighting eval start: $(date)"
python eval_model.py \
  --ckpt outputs/${TAG}/checkpoint_final.pt \
  --config ${CFG} \
  --tag ${TAG} \
  --num_fid 10000 \
  --skip_grid \
  > logs/${TAG}_eval.log 2>&1
echo "[C1] linear timestep weighting eval done: $(date)"

# ======================================================================
# Phase 2: Layer Ablation extension (B4-B5) — layers 5, 7
# ======================================================================

for layer in 5 7; do
  TAG="cifar10_mcr2_noema_layer${layer}_100_seed42"
  CFG="configs/cifar10_mcr2_noema_layer${layer}_100.yaml"
  echo ""
  echo "[B-ext] layer=${layer} train start: $(date)"
  python train.py \
    --config ${CFG} \
    --output_dir outputs/${TAG} \
    --no_wandb \
    > logs/${TAG}_train.log 2>&1
  echo "[B-ext] layer=${layer} train done: $(date)"

  echo "[B-ext] layer=${layer} eval start: $(date)"
  python eval_model.py \
    --ckpt outputs/${TAG}/checkpoint_final.pt \
    --config ${CFG} \
    --tag ${TAG} \
    --num_fid 10000 \
    --skip_grid \
    > logs/${TAG}_eval.log 2>&1
  echo "[B-ext] layer=${layer} eval done: $(date)"
done

# ======================================================================
# Phase 2: Timestep Weighting (C2) — quadratic w(t) = (t/T)^2
# ======================================================================

TAG="cifar10_mcr2_noema_tweighted_quadratic_100_seed42"
CFG="configs/cifar10_mcr2_noema_tweighted_quadratic_100.yaml"
echo ""
echo "[C2] quadratic timestep weighting train start: $(date)"
python train.py \
  --config ${CFG} \
  --output_dir outputs/${TAG} \
  --no_wandb \
  > logs/${TAG}_train.log 2>&1
echo "[C2] quadratic timestep weighting train done: $(date)"

echo "[C2] quadratic timestep weighting eval start: $(date)"
python eval_model.py \
  --ckpt outputs/${TAG}/checkpoint_final.pt \
  --config ${CFG} \
  --tag ${TAG} \
  --num_fid 10000 \
  --skip_grid \
  > logs/${TAG}_eval.log 2>&1
echo "[C2] quadratic timestep weighting eval done: $(date)"

# ======================================================================
# 汇总结果
# ======================================================================

echo ""
echo "=============================================="
echo "  全部实验完成! $(date)"
echo "=============================================="
echo ""
echo "--- FID 结果汇总 ---"
echo ""

echo "== 已有实验 =="
for f in eval_results/cifar10_baseline_100_seed42* eval_results/cifar10_mcr2_noema_scaled_semantic_100_seed42*; do
  [ -f "$f" ] && echo "$f:" && grep -i "fid" "$f" 2>/dev/null || true
done

echo ""
echo "== Multi-Seed (A2-A5) =="
for seed in 123 456 789 2024; do
  f="eval_results/cifar10_mcr2_noema_scaled_semantic_100_seed${seed}"
  for ff in ${f}*; do
    [ -f "$ff" ] && echo "$ff:" && grep -i "fid" "$ff" 2>/dev/null || true
  done
done

echo ""
echo "== Layer Ablation (B) =="
for layer in 5 6 7 8 9 10; do
  f="eval_results/cifar10_mcr2_noema_layer${layer}_100_seed42"
  for ff in ${f}*; do
    [ -f "$ff" ] && echo "$ff:" && grep -i "fid" "$ff" 2>/dev/null || true
  done
done

echo ""
echo "== Timestep Weighting (C) =="
for mode in linear quadratic; do
  f="eval_results/cifar10_mcr2_noema_tweighted_${mode}_100_seed42"
  for ff in ${f}*; do
    [ -f "$ff" ] && echo "$ff:" && grep -i "fid" "$ff" 2>/dev/null || true
  done
done

echo ""
echo "全部完成!"
