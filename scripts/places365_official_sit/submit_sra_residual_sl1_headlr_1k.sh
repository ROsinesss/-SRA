#!/bin/bash
# Submit once: one training fork, then two serial raw/EMA evaluations.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
RUN_KEY="${RUN_KEY:-places365_sra_residual_sl1_headlr_1k_v1}"
cd "${PROJECT_ROOT}"
if ! [[ "${RUN_KEY}" =~ ^places365_sra_residual_sl1_headlr_1k_v1(_[A-Za-z0-9_-]+)?$ ]] || [ "${#RUN_KEY}" -gt 96 ]; then
    echo '[error] use the new residual Smooth-L1 run key or a safe _suffix' >&2; exit 2
fi
for required in \
    'results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt' \
    'data/places365_train_latents_official_hflip/latents.npy' \
    'results/places365_sra_warm50k_1k_v2/PROTOCOL.json' \
    'results/places365_sra_warm50k_1k_v2/SUMMARY.json' \
    'results/places365_sra_cosine_teacher_1k_v1/PROTOCOL.json' \
    'results/places365_sra_cosine_teacher_1k_v1/SUMMARY.json' \
    'results/places365_sra_cosine_ablation_1k_v1/PROTOCOL.json' \
    'results/places365_sra_cosine_ablation_1k_v1/SUMMARY.json' \
    'results/places365_sra_cosine_combo_1k_v1/PROTOCOL.json' \
    'results/places365_sra_cosine_combo_1k_v1/SUMMARY.json' \
    'results/places365_sra_cosine_targets_1k_v1/PROTOCOL.json' \
    'results/places365_sra_cosine_targets_1k_v1/SUMMARY.json' \
    'results/places365_sra_backbone_lr_1k_sl1_v1/PROTOCOL.json' \
    'results/places365_sra_backbone_lr_1k_sl1_v1/SUMMARY.json' \
    'experiments/sra_residual_sl1_headlr_1k/PROJECT_SOURCES.json' \
    'experiments/sra_residual_sl1_headlr_1k/REFERENCE_EXPECTED.json'; do
    if [ ! -s "${required}" ]; then
        echo "[error] required existing source/control evidence missing: ${required}" >&2; exit 2
    fi
done
export PROJECT_ROOT RUN_KEY
script='scripts/places365_official_sit/slurm_sra_residual_sl1_headlr_1k.sh'
first="$(sbatch --parsable --job-name=res_sl1_train --export=ALL,PHASE=train "${script}")"
first="${first%%;*}"
if ! [[ "${first}" =~ ^[0-9]+$ ]]; then
    echo "[error] unknown training response: ${first}; inspect squeue before retry" >&2; exit 2
fi
echo "[submitted] one1000-update residual Smooth-L1 training fork job=${first}"
if ! second="$(sbatch --parsable --job-name=res_sl1_eval --dependency="afterok:${first}" \
    --export=ALL,PHASE=eval "${script}")"; then
    echo "[error] training ${first} submitted, evaluation submission failed. Do NOT resubmit both." >&2
    echo "[recovery] sbatch --dependency=afterok:${first} --export=ALL,PHASE=eval ${script}" >&2
    exit 1
fi
second="${second%%;*}"
if ! [[ "${second}" =~ ^[0-9]+$ ]]; then
    echo "[error] unknown evaluation response: ${second}; inspect squeue before retry" >&2; exit 2
fi
echo "[submitted] two serial raw/EMA10K evaluations job=${second} afterok:${first}"
echo '[notice] Two dependent24h-limit jobs; only oneA100 at a time. Submit once.'
echo '[notice] All old sources/results and new states/samples retained; no cleanup or network installation.'






