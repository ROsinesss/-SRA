#!/bin/bash
# Submit once from the login node. Two stages share one GPU in dependency order.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
REFERENCE_KEY="${REFERENCE_KEY:-places365_sra_fast_ema_1k_v1}"
RUN_KEY="${RUN_KEY:-places365_sra_continue_5k_v1}"
cd "${PROJECT_ROOT}"
for key in "${REFERENCE_KEY}" "${RUN_KEY}"; do
    if ! [[ "${key}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$ ]]; then
        echo '[error] unsafe RUN_KEY or REFERENCE_KEY' >&2
        exit 2
    fi
done
if [ "${RUN_KEY}" = "${REFERENCE_KEY}" ]; then
    echo '[error] new run cannot overwrite the original controls' >&2
    exit 2
fi
for arm in baseline sra; do
    file="results/${REFERENCE_KEY}/train/${arm}/latest.pt"
    if [ ! -s "${file}" ]; then
        echo "[error] missing full1000-step resume: ${file}; final weights cannot replace Adam/RNG/sampler state" >&2
        exit 2
    fi
done
export PROJECT_ROOT REFERENCE_KEY RUN_KEY
script='scripts/places365_official_sit/slurm_sra_continue_5k.sh'
first="$(sbatch --parsable --job-name=sra_cont_3k --export=ALL,MILESTONE=3000,STAGE=all "${script}")"
first="${first%%;*}"
if ! [[ "${first}" =~ ^[0-9]+$ ]]; then
    echo "[error] unknown submission response: ${first}; check squeue before submitting again" >&2
    exit 2
fi
echo "[submitted] global3000 job=${first}"
if ! second="$(sbatch --parsable --job-name=sra_cont_5k --dependency="afterok:${first}" \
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
echo '[notice] Two24h-limit jobs, oneGPU at a time.5000 starts only after3000 training AND all4 evaluations succeed.'
echo '[notice] Submit this wrapper ONCE. If a job fails/timeouts, inspect its logs and resume that milestone; old results are never overwritten.'
