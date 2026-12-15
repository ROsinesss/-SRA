#!/bin/bash
#SBATCH --job-name=p365_final_evidence
#SBATCH -p dgx
#SBATCH -o p365-final-evidence-%j.out
#SBATCH -e p365-final-evidence-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"

cd "${PROJECT_ROOT}"

# This job intentionally requests no GPU. It only validates, hashes, and packs
# existing artifacts after all training and evaluation jobs have completed.
HASH_CKPTS="${HASH_CKPTS:-all}" \
HASH_SAMPLES="${HASH_SAMPLES:-sha256}" \
bash scripts/places365_official_sit/run_collect_places365_final_submission_evidence.sh
