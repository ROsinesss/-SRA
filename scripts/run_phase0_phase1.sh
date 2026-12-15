#!/bin/bash
# ============================================================================
# Phase 0 + Phase 1 实验总脚本
# Phase 0: CFG sweep (零训练成本, 仅评估)
# Phase 1: Fixed λ 诊断 + Baseline 多seed
# ============================================================================
set -e
cd /path/to/mcr2diff_project

source activate mcr2diff
mkdir -p logs outputs eval_results

echo "========================================"
echo " Phase 0 + Phase 1 实验开始"
echo " 开始时间: $(date)"
echo "========================================"

# ============================================================================
# Phase 0: CFG Sweep (零训练成本)
# 对已有 checkpoint 用不同 cfg_scale 做 FID 评估
# ============================================================================

echo ""
echo "========================================"
echo " Phase 0: CFG Sweep"
echo "========================================"

# --- P0-1: layer7 (best MCR²) cfg=1.5 ---
echo "[P0-1] layer7 cfg=1.5 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_layer7_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_mcr2_noema_layer7_100.yaml \
    --tag noema_layer7_cfg1.5 \
    --cfg_scale 1.5 \
    --skip_grid \
    > logs/eval_noema_layer7_cfg1.5.log 2>&1
echo "[P0-1] layer7 cfg=1.5 完成 $(date)"

# --- P0-2: layer7 (best MCR²) cfg=2.0 ---
echo "[P0-2] layer7 cfg=2.0 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_layer7_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_mcr2_noema_layer7_100.yaml \
    --tag noema_layer7_cfg2.0 \
    --cfg_scale 2.0 \
    --skip_grid \
    > logs/eval_noema_layer7_cfg2.0.log 2>&1
echo "[P0-2] layer7 cfg=2.0 完成 $(date)"

# --- P0-3: layer7 (best MCR²) cfg=3.0 ---
echo "[P0-3] layer7 cfg=3.0 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_layer7_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_mcr2_noema_layer7_100.yaml \
    --tag noema_layer7_cfg3.0 \
    --cfg_scale 3.0 \
    --skip_grid \
    > logs/eval_noema_layer7_cfg3.0.log 2>&1
echo "[P0-3] layer7 cfg=3.0 完成 $(date)"

# --- P0-4: seed123 (best multi-seed MCR²) cfg=1.5 ---
echo "[P0-4] seed123 cfg=1.5 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_scaled_semantic_100_seed123/checkpoint_epoch0099.pt \
    --config configs/cifar10_mcr2_noema_scaled_semantic_100.yaml \
    --tag noema_seed123_cfg1.5 \
    --cfg_scale 1.5 \
    --skip_grid \
    > logs/eval_noema_seed123_cfg1.5.log 2>&1
echo "[P0-4] seed123 cfg=1.5 完成 $(date)"

# --- P0-5: seed123 cfg=2.0 ---
echo "[P0-5] seed123 cfg=2.0 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_scaled_semantic_100_seed123/checkpoint_epoch0099.pt \
    --config configs/cifar10_mcr2_noema_scaled_semantic_100.yaml \
    --tag noema_seed123_cfg2.0 \
    --cfg_scale 2.0 \
    --skip_grid \
    > logs/eval_noema_seed123_cfg2.0.log 2>&1
echo "[P0-5] seed123 cfg=2.0 完成 $(date)"

# --- P0-6: baseline cfg=1.5 ---
echo "[P0-6] baseline cfg=1.5 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_baseline_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_baseline_100.yaml \
    --tag baseline_seed42_cfg1.5 \
    --cfg_scale 1.5 \
    --skip_grid \
    > logs/eval_baseline_cfg1.5.log 2>&1
echo "[P0-6] baseline cfg=1.5 完成 $(date)"

# --- P0-7: baseline cfg=2.0 ---
echo "[P0-7] baseline cfg=2.0 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_baseline_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_baseline_100.yaml \
    --tag baseline_seed42_cfg2.0 \
    --cfg_scale 2.0 \
    --skip_grid \
    > logs/eval_baseline_cfg2.0.log 2>&1
echo "[P0-7] baseline cfg=2.0 完成 $(date)"

# --- P0-8: baseline cfg=3.0 ---
echo "[P0-8] baseline cfg=3.0 开始 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_baseline_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_baseline_100.yaml \
    --tag baseline_seed42_cfg3.0 \
    --cfg_scale 3.0 \
    --skip_grid \
    > logs/eval_baseline_cfg3.0.log 2>&1
echo "[P0-8] baseline cfg=3.0 完成 $(date)"

echo ""
echo "========================================"
echo " Phase 0 CFG Sweep 结果汇总:"
echo "========================================"
for f in eval_results/result_*cfg*.txt; do
    tag=$(grep "tag:" "$f" | awk '{print $2}')
    fid=$(grep "fid:" "$f" | awk '{print $2}')
    echo "  $fid  $tag"
done | sort -n

# ============================================================================
# Phase 1: Fixed λ 诊断 + Baseline 多seed
# ============================================================================

echo ""
echo "========================================"
echo " Phase 1: Fixed λ + Baseline 多seed"
echo "========================================"

# --- P1-1: Fixed λ=0.001, layer7, seed42 ---
echo "[P1-1] Fixed λ=0.001 训练开始 $(date)"
python train.py \
    --config configs/cifar10_mcr2_noema_fixedlam001_100.yaml \
    --output_dir outputs/cifar10_mcr2_noema_fixedlam001_100_seed42 \
    --no_wandb \
    > logs/cifar10_mcr2_noema_fixedlam001_100_seed42_train.log 2>&1
echo "[P1-1] Fixed λ=0.001 训练完成, 开始评估 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_fixedlam001_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_mcr2_noema_fixedlam001_100.yaml \
    --tag noema_fixedlam001_layer7 \
    --skip_grid \
    > logs/cifar10_mcr2_noema_fixedlam001_100_seed42_eval.log 2>&1
echo "[P1-1] Fixed λ=0.001 评估完成 $(date)"

# --- P1-2: Fixed λ=0.01, layer7, seed42 ---
echo "[P1-2] Fixed λ=0.01 训练开始 $(date)"
python train.py \
    --config configs/cifar10_mcr2_noema_fixedlam01_100.yaml \
    --output_dir outputs/cifar10_mcr2_noema_fixedlam01_100_seed42 \
    --no_wandb \
    > logs/cifar10_mcr2_noema_fixedlam01_100_seed42_train.log 2>&1
echo "[P1-2] Fixed λ=0.01 训练完成, 开始评估 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_fixedlam01_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_mcr2_noema_fixedlam01_100.yaml \
    --tag noema_fixedlam01_layer7 \
    --skip_grid \
    > logs/cifar10_mcr2_noema_fixedlam01_100_seed42_eval.log 2>&1
echo "[P1-2] Fixed λ=0.01 评估完成 $(date)"

# --- P1-3: Fixed λ=0.05, layer7, seed42 ---
echo "[P1-3] Fixed λ=0.05 训练开始 $(date)"
python train.py \
    --config configs/cifar10_mcr2_noema_fixedlam05_100.yaml \
    --output_dir outputs/cifar10_mcr2_noema_fixedlam05_100_seed42 \
    --no_wandb \
    > logs/cifar10_mcr2_noema_fixedlam05_100_seed42_train.log 2>&1
echo "[P1-3] Fixed λ=0.05 训练完成, 开始评估 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_mcr2_noema_fixedlam05_100_seed42/checkpoint_final.pt \
    --config configs/cifar10_mcr2_noema_fixedlam05_100.yaml \
    --tag noema_fixedlam05_layer7 \
    --skip_grid \
    > logs/cifar10_mcr2_noema_fixedlam05_100_seed42_eval.log 2>&1
echo "[P1-3] Fixed λ=0.05 评估完成 $(date)"

# --- P1-4: Baseline seed=123 ---
echo "[P1-4] Baseline seed123 训练开始 $(date)"
python train.py \
    --config configs/cifar10_baseline_100_seed123.yaml \
    --output_dir outputs/cifar10_baseline_100_seed123 \
    --no_wandb \
    > logs/cifar10_baseline_100_seed123_train.log 2>&1
echo "[P1-4] Baseline seed123 训练完成, 开始评估 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_baseline_100_seed123/checkpoint_final.pt \
    --config configs/cifar10_baseline_100_seed123.yaml \
    --tag baseline_seed123 \
    --skip_grid \
    > logs/cifar10_baseline_100_seed123_eval.log 2>&1
echo "[P1-4] Baseline seed123 评估完成 $(date)"

# --- P1-5: Baseline seed=456 ---
echo "[P1-5] Baseline seed456 训练开始 $(date)"
python train.py \
    --config configs/cifar10_baseline_100_seed456.yaml \
    --output_dir outputs/cifar10_baseline_100_seed456 \
    --no_wandb \
    > logs/cifar10_baseline_100_seed456_train.log 2>&1
echo "[P1-5] Baseline seed456 训练完成, 开始评估 $(date)"
python eval_model.py \
    --ckpt outputs/cifar10_baseline_100_seed456/checkpoint_final.pt \
    --config configs/cifar10_baseline_100_seed456.yaml \
    --tag baseline_seed456 \
    --skip_grid \
    > logs/cifar10_baseline_100_seed456_eval.log 2>&1
echo "[P1-5] Baseline seed456 评估完成 $(date)"

# ============================================================================
# 全部完成, 汇总结果
# ============================================================================
echo ""
echo "========================================"
echo " 全部实验完成! $(date)"
echo "========================================"

echo ""
echo "=== Phase 0: CFG Sweep 结果 ==="
for f in eval_results/result_*cfg*.txt; do
    tag=$(grep "tag:" "$f" | awk '{print $2}')
    fid=$(grep "fid:" "$f" | awk '{print $2}')
    echo "  $fid  $tag"
done | sort -n

echo ""
echo "=== Phase 1: Fixed λ 结果 ==="
for tag in noema_fixedlam001_layer7 noema_fixedlam01_layer7 noema_fixedlam05_layer7; do
    f="eval_results/result_${tag}.txt"
    if [ -f "$f" ]; then
        fid=$(grep "fid:" "$f" | awk '{print $2}')
        echo "  $fid  $tag"
    fi
done | sort -n

echo ""
echo "=== Phase 1: Baseline 多seed 结果 ==="
for tag in baseline_seed42 baseline_seed123 baseline_seed456; do
    f="eval_results/result_${tag}.txt"
    if [ -f "$f" ]; then
        fid=$(grep "fid:" "$f" | awk '{print $2}')
        echo "  $fid  $tag"
    fi
done | sort -n

echo ""
echo "=== 历史最佳对比 ==="
echo "  52.15  noema_layer7 (adaptive λ, 100ep)"
echo "  54.93  baseline_seed42 (100ep)"
echo "  28.70  mcr2_ep299 (EMA Gram, 300ep)"
