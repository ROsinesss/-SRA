#!/bin/bash
# Submit ONCE: matched three-arm training, then six serialized evaluations.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
RUN_KEY="${RUN_KEY:-places365_sra_warm50k_1k_v1}"
cd "${PROJECT_ROOT}"
if ! [[ "${RUN_KEY}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$ ]]; then
    echo '[error] unsafe RUN_KEY' >&2; exit 2
fi
if [ "${RUN_KEY}" = 'places365_sitB2_ft_from_disploss_10ep_cached_hflip' ]; then
    echo '[error] new output cannot overwrite the source baseline' >&2; exit 2
fi
source='results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt'
if [ ! -s "${source}" ]; then
    echo "[error] required mature baseline is absent: ${source}; no fallback to ImageNet or another step" >&2
    exit 2
fi
if [ ! -s 'data/places365_train_latents_official_hflip/latents.npy' ]; then
    echo '[error] full Places365 train cache missing; subset cache is not a substitute' >&2; exit 2
fi
export PROJECT_ROOT RUN_KEY
script='scripts/places365_official_sit/slurm_sra_warm50k_1k.sh'
first="$(sbatch --parsable --job-name=warm50k_train --export=ALL,PHASE=train "${script}")"
first="${first%%;*}"
if ! [[ "${first}" =~ ^[0-9]+$ ]]; then
    echo "[error] unknown submission response: ${first}; inspect squeue before retry" >&2; exit 2
fi
echo "[submitted] three matched1000-update training forks job=${first}"
if ! second="$(sbatch --parsable --job-name=warm50k_eval --dependency="afterok:${first}" \
    --export=ALL,PHASE=eval "${script}")"; then
    echo "[error] training job ${first} submitted, evaluation submission failed. Do NOT resubmit both." >&2
    echo "[recovery] sbatch --dependency=afterok:${first} --export=ALL,PHASE=eval ${script}" >&2
    exit 1
fi
second="${second%%;*}"
if ! [[ "${second}" =~ ^[0-9]+$ ]]; then
    echo "[error] unknown eval response: ${second}; inspect squeue before retry" >&2; exit 2
fi
echo "[submitted] six raw/EMA10K evaluations job=${second} afterok:${first}"
echo '[notice] Two dependent24h-limit tasks; oneA100 at a time. Submit once.'
echo '[notice] No source/new weights or samples are removed. Download only the final COMPLETE evidence pair.'
