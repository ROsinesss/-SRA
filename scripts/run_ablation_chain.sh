#!/bin/bash
# 等待 Stage 1 完成后自动启动 Stage 2
set -euo pipefail
cd /path/to/mcr2diff_project

# 等待 Stage 1 进程结束
STAGE1_PID=36503
echo "等待 Stage 1 (PID=${STAGE1_PID}) 完成..."
while kill -0 $STAGE1_PID 2>/dev/null; do
    sleep 60
done
echo "Stage 1 已完成 — $(date)"
echo ""

# 启动 Stage 2
bash scripts/run_ablation_stage2.sh
