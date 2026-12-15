#!/bin/bash
# ============================================================================
# 补训 dit_infonce（因 BFloat16 eigvalsh 崩溃而失败）
# 等待 auto_train_all.sh 管线结束后自动启动
# ============================================================================
set -e
source activate mcr2diff
cd /path/to/mcr2diff_project
mkdir -p logs

echo "======================================================"
echo "  InfoNCE 补训脚本"
echo "  启动时间: $(date)"
echo "======================================================"

# 等待主管线结束
echo "[等待] auto_train_all.sh 完成..."
while pgrep -f "auto_train_all" > /dev/null 2>&1; do
    sleep 120
    echo "  $(date '+%m/%d %H:%M') 主管线仍在运行..."
done
echo "[就绪] 主管线已结束 $(date)"

# 训练 dit_infonce
echo ""
echo "======================================================"
echo "  [dit_infonce] 开始训练 $(date)"
echo "======================================================"

python train.py \
    --config configs/imagenet_dit_infonce.yaml \
    --output_dir outputs/imagenet_dit_infonce \
    2>&1 | tee logs/train_dit_infonce.log

echo "[完成] dit_infonce 训练完成 $(date)"

# 评估
echo "[评估] dit_infonce final ..."
python eval_imagenet.py \
    --config configs/imagenet_dit_infonce.yaml \
    --checkpoint outputs/imagenet_dit_infonce/checkpoint_final.pt \
    --output_dir eval_results \
    --num_samples 50000 \
    --batch_size 64 \
    --tag dit_infonce_final \
    2>&1 | tee logs/eval_dit_infonce_final.log

echo "======================================================"
echo "  全部完成! $(date)"
echo "======================================================"
