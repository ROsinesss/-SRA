#!/bin/bash
# Submit ONCE from the login node; dependency order never uses two GPUs at once.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
RUN_KEY="${RUN_KEY:-places365_sra_top64_cosine_5k_v1}"
cd "${PROJECT_ROOT}"
if ! [[ "${RUN_KEY}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$ ]]; then
    echo '[error] unsafe RUN_KEY' >&2
    exit 2
fi
case "${RUN_KEY}" in places365_sra_residual_ablation_1k_v1|places365_sra_continue_5k_v1|places365_sra_fast_ema_1k_v1|places365_sra_residual_target_1k_v1)
    echo '[error] new run cannot overwrite immutable controls' >&2; exit 2 ;; esac
file='results/places365_sra_residual_ablation_1k_v1/top64/train/sra/latest.pt'
if [ ! -s "${file}" ]; then
    echo "[error] missing Top64 full1000-step resume: ${file}; final weights cannot replace Adam/RNG/sampler/statistics" >&2
    exit 2
fi
export PROJECT_ROOT RUN_KEY
script='scripts/places365_official_sit/slurm_sra_top64_cosine_5k.sh'
first="$(sbatch --parsable --job-name=top64_cos_3k --export=ALL,MILESTONE=3000,STAGE=all "${script}")"
first="${first%%;*}"
if ! [[ "${first}" =~ ^[0-9]+$ ]]; then
    echo "[error] unknown submission response: ${first}; check squeue before submitting again" >&2
    exit 2
fi
echo "[submitted] global3000 job=${first}"
if ! second="$(sbatch --parsable --job-name=top64_cos_5k --dependency="afterok:${first}" \
    --export=ALL,MILESTONE=5000,STAGE=all "${script}")"; then
    echo "[error] 3000 job ${first} was submitted, but5000 submission failed. Do NOT blindly resubmit both." >&2
    echo "[recovery] sbatch --dependency=afterok:${first} --export=ALL,MILESTONE=5000,STAGE=all ${script}" >&2
    exit 1
fi
second="${second%%;*}"
if ! [[ "${second}" =~ ^[0-9]+$ ]]; then
    echo "[error] unknown second submission response: ${second}; check squeue before submitting again" >&2
    exit 2
fi
echo "[submitted] global5000 job=${second} afterok:${first}"
echo '[notice] Two24h-limit jobs, oneGPU at a time.5000 starts only after3000 training AND both evaluations succeed.'
echo '[notice] Baseline/SRA3K5K metrics are reused, not retrained. Submit ONCE; inspect failure logs before milestone-specific recovery.'
