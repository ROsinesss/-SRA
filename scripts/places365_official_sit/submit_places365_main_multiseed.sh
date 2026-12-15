#!/bin/bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
SCRIPT_ROOT="${PROJECT_ROOT}/scripts/places365_official_sit"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs/places365}"
DRY_RUN="${DRY_RUN:-1}"
SUBMIT_TRAIN="${SUBMIT_TRAIN:-1}"
POSTPROCESS="${POSTPROCESS:-0}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"

mkdir -p "${LOG_DIR}"

submit_job() {
  local label="$1"
  shift
  printf '[submit:%s]' "${label}" >&2
  printf ' %q' "$@" >&2
  printf '\n' >&2
  if [ "${DRY_RUN}" = "1" ]; then
    echo "dryrun-${label}"
  else
    local submitted
    submitted="$("$@")"
    echo "${submitted%%;*}"
  fi
}

submit_run() {
  local method="$1"
  local reg_lambda="$2"
  local seed="$3"
  local short_name="$4"
  local run_key
  if [ "${method}" = "baseline" ]; then
    run_key="places365_main_baseline_seed${seed}"
  else
    local lambda_tag="${reg_lambda/./}"
    run_key="places365_main_mcrr_lam${lambda_tag}_seed${seed}"
  fi

  local exp_dir="${PROJECT_ROOT}/results/${run_key}"
  local train_job=""
  if [ "${SUBMIT_TRAIN}" = "1" ]; then
    train_job="$(submit_job "${short_name}-train" sbatch --parsable \
      --job-name="${short_name}_train" \
      --output="${LOG_DIR}/${run_key}_train_%j.out" \
      --error="${LOG_DIR}/${run_key}_train_%j.err" \
      --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},METHOD=${method},SEED=${seed},REG_LAMBDA=${reg_lambda},OUT_DIR=${exp_dir}" \
      "${SCRIPT_ROOT}/slurm_train_places365_seeded_10ep.sh")"
    printf '%s\t%s\t%s\t%s\n' "${run_key}" "train" "${train_job}" "${exp_dir}"
  fi

  if [ "${POSTPROCESS}" != "1" ]; then
    return
  fi

  local dependency_args=()
  if [ -n "${train_job}" ]; then
    dependency_args=(--dependency="afterok:${train_job}")
  elif [ ! -f "${exp_dir}/checkpoint_final.pt" ] && [ "${DRY_RUN}" != "1" ]; then
    echo "[error] final checkpoint missing for post-only submission: ${exp_dir}/checkpoint_final.pt" >&2
    exit 2
  fi

  local geometry_job trajectory_job sample_job eval_job
  geometry_job="$(submit_job "${short_name}-geometry" sbatch --parsable \
    "${dependency_args[@]}" \
    --job-name="${short_name}_geom" \
    --output="${LOG_DIR}/${run_key}_geometry_%j.out" \
    --error="${LOG_DIR}/${run_key}_geometry_%j.err" \
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},RUN_KEY=${run_key},EXP_DIR=${exp_dir},SELECT_SEED=${SELECT_SEED},NOISE_SEED=${NOISE_SEED}" \
    "${SCRIPT_ROOT}/slurm_analyze_places365_seeded_geometry.sh")"
  printf '%s\t%s\t%s\t%s\n' "${run_key}" "geometry" "${geometry_job}" "${PROJECT_ROOT}/results/${run_key}_geometry"

  trajectory_job="$(submit_job "${short_name}-trajectory" sbatch --parsable \
    "${dependency_args[@]}" \
    --job-name="${short_name}_curve" \
    --output="${LOG_DIR}/${run_key}_trajectory_%j.out" \
    --error="${LOG_DIR}/${run_key}_trajectory_%j.err" \
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},RUN_KEY=${run_key},EXP_DIR=${exp_dir},SAMPLE_SEED=${SAMPLE_SEED}" \
    "${SCRIPT_ROOT}/slurm_eval_places365_seeded_trajectory.sh")"
  printf '%s\t%s\t%s\t%s\n' "${run_key}" "trajectory" "${trajectory_job}" "${PROJECT_ROOT}/results/${run_key}_fid_curve_adm"

  local eval_root="${PROJECT_ROOT}/results/eval_${run_key}"
  local tag="${run_key}_cfg15_50k_sampseed${SAMPLE_SEED}"
  local sample_npz="${eval_root}/samples_${tag}.npz"
  sample_job="$(submit_job "${short_name}-sample50k" sbatch --parsable \
    "${dependency_args[@]}" \
    --job-name="${short_name}_s50k" \
    --output="${LOG_DIR}/${run_key}_sample50k_%j.out" \
    --error="${LOG_DIR}/${run_key}_sample50k_%j.err" \
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},RUN_KEY=${run_key},TRAIN_SEED=${seed},SAMPLE_SEED=${SAMPLE_SEED},EXP_DIR=${exp_dir},OUT_ROOT=${eval_root},TAG=${tag}" \
    "${SCRIPT_ROOT}/slurm_sample_places365_seeded_50k.sh")"
  printf '%s\t%s\t%s\t%s\n' "${run_key}" "sample50k" "${sample_job}" "${sample_npz}"

  eval_job="$(submit_job "${short_name}-adm" sbatch --parsable \
    --dependency="afterok:${sample_job}" \
    --job-name="${short_name}_adm" \
    --output="${LOG_DIR}/${run_key}_adm_%j.out" \
    --error="${LOG_DIR}/${run_key}_adm_%j.err" \
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},SAMPLE_NPZ=${sample_npz}" \
    "${SCRIPT_ROOT}/slurm_eval_places365_seeded_adm.sh")"
  printf '%s\t%s\t%s\t%s\n' "${run_key}" "adm" "${eval_job}" "${sample_npz%.npz}.places365_val_adm_metrics.json"
}

echo -e "run_key\tstage\tjob_id\tartifact"
submit_run baseline 0 1 p365_b_s1
submit_run baseline 0 2 p365_b_s2
submit_run mcrr 0.01 1 p365_m1_s1
submit_run mcrr 0.01 2 p365_m1_s2
submit_run mcrr 0.03 1 p365_m3_s1
submit_run mcrr 0.03 2 p365_m3_s2

if [ "${SUBMIT_TRAIN}" != "1" ] && [ "${POSTPROCESS}" != "1" ]; then
  echo "[error] nothing selected: set SUBMIT_TRAIN=1 and/or POSTPROCESS=1" >&2
  exit 2
elif [ "${DRY_RUN}" = "1" ]; then
  echo "[dry-run] no jobs submitted. Set DRY_RUN=0 after reviewing the commands." >&2
elif [ "${SUBMIT_TRAIN}" = "1" ] && [ "${POSTPROCESS}" != "1" ]; then
  echo "[submitted] training jobs only. Re-run with POSTPROCESS=1 to queue dependent analyses." >&2
elif [ "${SUBMIT_TRAIN}" != "1" ]; then
  echo "[submitted] post-processing jobs queued for existing completed runs." >&2
else
  echo "[submitted] training and dependent post-processing jobs queued." >&2
fi
