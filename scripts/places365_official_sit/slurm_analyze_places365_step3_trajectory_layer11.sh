#!/bin/bash
#SBATCH --job-name=pl365_traj_l11
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=08:00:00

set -euo pipefail

export PROJECT_ROOT="/path/to/mcr2diff_project"
export LAYERS="11"
export OUT_DIR="${PROJECT_ROOT}/results/places365_fid_geometry_trajectory_layer11"
export SAMPLES_PER_CLASS="16"
export SUBSPACE_K="30"
export SELECT_SEED="42"
export NOISE_SEED="1234"

cd "${PROJECT_ROOT}"
bash scripts/places365_official_sit/slurm_analyze_places365_fid_geometry_trajectory.sh
