#!/bin/bash
#SBATCH --job-name=prep_in1k_train_smoke
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=08:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"

export PARQUET_DIR="/path/to/home/datasets/imagenet/data"
export LATENT_DIR="${PROJECT_ROOT}/data/imagenet1k_train_latents_official_hflip_smoke"
export SPLIT="train"
export VAE="${PROJECT_ROOT}/pretrained/sd-vae-ft-ema"
export MAX_IMAGES="10000"
export BATCH_SIZE="32"
export PARQUET_BATCH_SIZE="512"
export VAE_DTYPE="fp16"
export VAE_SAMPLE_MODE="sample"
export INCLUDE_HFLIP="1"
export FORCE="1"

cd "${PROJECT_ROOT}"
bash scripts/disploss_official_sit/slurm_prepare_imagenet1k_official_latents.sh
