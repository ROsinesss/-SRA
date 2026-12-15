#!/bin/bash
#SBATCH --job-name=mcr2_cleanup
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00

# CPU only. Uses the active Python environment; Pillow must be installed.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
cd "${PROJECT_ROOT}"
ACTION="${ACTION:-clean}"
args=("${ACTION}" --root "${PROJECT_ROOT}")
if [[ -n "${BACKUP_DIR:-}" ]]; then
  args+=(--backup "${BACKUP_DIR}")
fi
if [[ -n "${REPORT:-}" ]]; then
  args+=(--report "${REPORT}")
fi
if [[ -n "${CONFIRM:-}" ]]; then
  args+=(--confirm "${CONFIRM}")
fi
python -u scripts/cleanup_storage_verified.py "${args[@]}"

# Re-inventory only after successful cleanup. Original audit is never overwritten.
python -u scripts/audit_server_storage.py --root "${PROJECT_ROOT}"
echo "[done] ${ACTION} + new audit complete. See report.json for backup retention status."
