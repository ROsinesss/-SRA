#!/bin/bash
# One submission command; six afterok stages share at most one GPU.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
RUN_KEY="${RUN_KEY:-cifar10_sra_scratch20k_v1}"
cd "${PROJECT_ROOT}"
if ! [[ "${RUN_KEY}" =~ ^cifar10_sra_scratch20k_v1(_[A-Za-z0-9_-]+)?$ ]] || [ "${#RUN_KEY}" -gt 96 ]; then
    echo '[error] use the CIFAR scratch run key or a safe _suffix' >&2; exit 2
fi
export PROJECT_ROOT MCR2DIFF_ENV RUN_KEY
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0
if [ ! -x "${MCR2DIFF_ENV}/bin/python" ]; then
    echo "[error] missing existing conda Python: ${MCR2DIFF_ENV}/bin/python" >&2; exit 2
fi
# This CPU-only step checks/reuses existing CIFAR data or gives the exact
# offline upload destination. It never downloads and submits nothing on error.
"${MCR2DIFF_ENV}/bin/python" experiments/cifar10_sra_scratch20k/run.py --phase precheck --run-key "${RUN_KEY}"
script='scripts/cifar10_sra_scratch20k/slurm_cifar10_sra_scratch20k.sh'
previous=''
for stage in 'train:5000' 'eval:5000' 'train:10000' 'eval:10000' 'train:20000' 'eval:20000'; do
    phase="${stage%%:*}"
    step="${stage##*:}"
    args=(--parsable --job-name="cf_${phase}_${step}" --export="ALL,PHASE=${phase},STEP=${step}")
    if [ -n "${previous}" ]; then args+=(--dependency="afterok:${previous}"); fi
    if ! response="$(sbatch "${args[@]}" "${script}")"; then
        echo "[error] submission stopped at ${stage}; prior jobs retained, last job=${previous:-none}." >&2
        echo '[recovery] Inspect squeue/sacct. Do not blindly resubmit the entire chain.' >&2
        exit 1
    fi
    job="${response%%;*}"
    if ! [[ "${job}" =~ ^[0-9]+$ ]]; then
        echo "[error] unrecognized sbatch response: ${response}; inspect queue before retry" >&2; exit 2
    fi
    echo "[submitted] ${stage} job=${job} afterok=${previous:-none}"
    previous="${job}"
done
echo '[done] Submitted six dependent stages: train5K -> eval5K -> train10K -> eval10K -> train20K -> eval20K.'
echo '[notice] Each stage has a24h scheduling cap, not a runtime prediction. At most oneA10040G.'
echo '[evaluation]5K/10K:three EMA10K pairs each;20K:all six raw/EMA10K pairs. No cleanup.'
