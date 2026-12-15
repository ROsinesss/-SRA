#!/bin/bash
#SBATCH --job-name=pl365_geom_ext_1gpu
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
SCRIPT_ROOT="${PROJECT_ROOT}/scripts/places365_official_sit"
MULTISEED_GEOMETRY_SCRIPT="${SCRIPT_ROOT}/slurm_analyze_places365_main_multiseed_geometry_singlejob_1gpu.sh"
SEEDED_GEOMETRY_SCRIPT="${SCRIPT_ROOT}/slurm_analyze_places365_seeded_geometry.sh"
SEEDED_FID_SCRIPT="${SCRIPT_ROOT}/slurm_eval_places365_seeded_trajectory.sh"
SUMMARIZE_SCRIPT="${SCRIPT_ROOT}/summarize_places365_fid_geometry_trajectory.py"
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/places365_extended_multiseed_singlejob}"

# Default submission runs only P1 (final layers 5/11) and P2 (the two missing
# layer-2 minigrid settings). Trajectories are opt-in because they require
# intermediate checkpoints and substantially more sampling/evaluation work.
# Set PRECHECK_ONLY=1 and run with bash on the login node before submission.
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
RUN_DEPTH="${RUN_DEPTH:-1}"
RUN_MINIGRID="${RUN_MINIGRID:-1}"
RUN_GEOMETRY_TRAJECTORY="${RUN_GEOMETRY_TRAJECTORY:-0}"
RUN_FID_TRAJECTORY="${RUN_FID_TRAJECTORY:-0}"

FINAL_STEP="${FINAL_STEP:-70440}"
TRAJECTORY_STEPS="${TRAJECTORY_STEPS:-10000,30000,50000,70440}"
FID_TRAJECTORY_STEPS="${FID_TRAJECTORY_STEPS:-10000,30000,50000,final}"
TRAJECTORY_NUM_SAMPLES="${TRAJECTORY_NUM_SAMPLES:-10000}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-128}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

RUN_KEYS=(
  places365_main_baseline_seed1
  places365_main_mcrr_lam001_seed1
  places365_main_mcrr_lam003_seed1
  places365_main_baseline_seed2
  places365_main_mcrr_lam001_seed2
  places365_main_mcrr_lam003_seed2
)

for required_script in "${MULTISEED_GEOMETRY_SCRIPT}" "${SEEDED_GEOMETRY_SCRIPT}"; do
  [ -f "${required_script}" ] || fail "required script not found: ${required_script}"
done
if [ "${RUN_FID_TRAJECTORY}" = "1" ]; then
  for required_script in "${SEEDED_FID_SCRIPT}" "${SUMMARIZE_SCRIPT}"; do
    [ -f "${required_script}" ] || fail "required trajectory script not found: ${required_script}"
  done
fi

checkpoint_for_step() {
  local exp_dir="$1"
  local step="$2"
  local step7
  printf -v step7 "%07d" "${step}"
  if [ "${step}" = "${FINAL_STEP}" ]; then
    echo "${exp_dir}/checkpoint_final.pt"
  else
    echo "${exp_dir}/checkpoints/${step7}.pt"
  fi
}

show_checkpoint_candidates() {
  local exp_dir="$1"
  if [ ! -d "${exp_dir}" ]; then
    return
  fi
  echo "[precheck] checkpoint candidates under ${exp_dir}:" >&2
  find "${exp_dir}" -maxdepth 2 -type f -name '*.pt' -print 2>/dev/null \
    | sort \
    | sed -n '1,40p' >&2
}

precheck_checkpoints() {
  local missing=0
  local run_key exp_dir step ckpt run_missing
  local required_steps="${FINAL_STEP}"
  local -a step_list

  if [ "${RUN_GEOMETRY_TRAJECTORY}" = "1" ] || [ "${RUN_FID_TRAJECTORY}" = "1" ]; then
    required_steps="${TRAJECTORY_STEPS}"
  fi
  IFS=',' read -r -a step_list <<< "${required_steps}"

  echo "[precheck] project_root=${PROJECT_ROOT}"
  echo "[precheck] required_steps=${required_steps} final_step=${FINAL_STEP}"
  for run_key in "${RUN_KEYS[@]}"; do
    run_missing=0
    exp_dir="${PROJECT_ROOT}/results/${run_key}"
    echo "[precheck] run=${run_key}"
    if [ ! -d "${exp_dir}" ]; then
      echo "[missing] experiment directory: ${exp_dir}" >&2
      missing=1
      continue
    fi
    for step in "${step_list[@]}"; do
      [[ "${step}" =~ ^[0-9]+$ ]] || fail "invalid trajectory step: ${step}"
      ckpt="$(checkpoint_for_step "${exp_dir}" "${step}")"
      if [ -s "${ckpt}" ]; then
        echo "[ok] step=${step} checkpoint=${ckpt}"
      else
        echo "[missing] step=${step} checkpoint=${ckpt}" >&2
        missing=1
        run_missing=1
      fi
    done
    if [ "${run_missing}" != "0" ]; then
      show_checkpoint_candidates "${exp_dir}"
    fi
  done

  if [ "${missing}" != "0" ]; then
    fail "checkpoint precheck failed; do not replace a missing final checkpoint with step 70000"
  fi
  echo "[precheck] all six runs contain every checkpoint required by the selected stages"
}

run_multiseed_final_geometry() {
  local label="$1"
  local layers="$2"
  local samples_per_class="$3"
  local subspace_k="$4"
  local out_suffix="$5"
  local stage_log_root="${LOG_ROOT}/${label}"

  echo "[stage:${label}] layers=${layers} samples_per_class=${samples_per_class} k=${subspace_k}"
  PROJECT_ROOT="${PROJECT_ROOT}" \
  LOG_ROOT="${stage_log_root}" \
  STEPS="${FINAL_STEP}" \
  LAYERS="${layers}" \
  OUT_SUFFIX="${out_suffix}" \
  SAMPLES_PER_CLASS="${samples_per_class}" \
  SUBSPACE_K="${subspace_k}" \
  SELECT_SEED="${SELECT_SEED}" \
  NOISE_SEED="${NOISE_SEED}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  AMP_DTYPE="${AMP_DTYPE}" \
    bash "${MULTISEED_GEOMETRY_SCRIPT}"
  echo "[stage:${label}] complete"
}

run_geometry_trajectory() {
  local run_key="$1"
  local exp_dir="${PROJECT_ROOT}/results/${run_key}"
  local out_dir="${PROJECT_ROOT}/results/${run_key}_geometry_trajectory_layer2"
  local run_log="${LOG_ROOT}/geometry_trajectory/${run_key}.log"

  mkdir -p "$(dirname "${run_log}")"
  if [ -s "${out_dir}/results.json" ] && [ -s "${out_dir}/summary.csv" ]; then
    echo "[skip] completed geometry trajectory: ${out_dir}"
    return
  fi

  echo "[geometry-trajectory] run=${run_key} steps=${TRAJECTORY_STEPS}"
  PROJECT_ROOT="${PROJECT_ROOT}" \
  RUN_KEY="${run_key}" \
  EXP_DIR="${exp_dir}" \
  OUT_DIR="${out_dir}" \
  STEPS="${TRAJECTORY_STEPS}" \
  FINAL_STEP="${FINAL_STEP}" \
  LAYERS="2" \
  SAMPLES_PER_CLASS="16" \
  SUBSPACE_K="30" \
  SELECT_SEED="${SELECT_SEED}" \
  NOISE_SEED="${NOISE_SEED}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  AMP_DTYPE="${AMP_DTYPE}" \
    bash "${SEEDED_GEOMETRY_SCRIPT}" 2>&1 | tee -a "${run_log}"

  [ -s "${out_dir}/results.json" ] || fail "missing geometry trajectory results: ${out_dir}/results.json"
  [ -s "${out_dir}/summary.csv" ] || fail "missing geometry trajectory summary: ${out_dir}/summary.csv"
}

run_fid_trajectory() {
  local run_key="$1"
  local exp_dir="${PROJECT_ROOT}/results/${run_key}"
  local out_root="${PROJECT_ROOT}/results/${run_key}_fid_curve_adm"
  local run_log="${LOG_ROOT}/fid_trajectory/${run_key}.log"

  mkdir -p "$(dirname "${run_log}")"
  echo "[fid-trajectory] run=${run_key} steps=${FID_TRAJECTORY_STEPS} samples=${TRAJECTORY_NUM_SAMPLES}"
  PROJECT_ROOT="${PROJECT_ROOT}" \
  RUN_KEY="${run_key}" \
  DISPLAY_NAME="${run_key}" \
  EXP_DIR="${exp_dir}" \
  OUT_ROOT="${out_root}" \
  STEPS="${FID_TRAJECTORY_STEPS}" \
  FINAL_STEP="${FINAL_STEP}" \
  NUM_SAMPLES="${TRAJECTORY_NUM_SAMPLES}" \
  SAMPLE_SEED="${SAMPLE_SEED}" \
    bash "${SEEDED_FID_SCRIPT}" 2>&1 | tee -a "${run_log}"

  [ -s "${out_root}/fid_curve.csv" ] || fail "missing FID trajectory CSV: ${out_root}/fid_curve.csv"
  [ -s "${out_root}/fid_curve.json" ] || fail "missing FID trajectory JSON: ${out_root}/fid_curve.json"
}

summarize_trajectory() {
  local run_key="$1"
  local geometry_json="${PROJECT_ROOT}/results/${run_key}_geometry_trajectory_layer2/results.json"
  local fid_csv="${PROJECT_ROOT}/results/${run_key}_fid_curve_adm/fid_curve.csv"
  local out_dir="${PROJECT_ROOT}/results/${run_key}_fid_geometry_trajectory_summary"

  [ -s "${geometry_json}" ] || fail "missing geometry JSON for combined summary: ${geometry_json}"
  [ -s "${fid_csv}" ] || fail "missing FID CSV for combined summary: ${fid_csv}"
  python -u "${SUMMARIZE_SCRIPT}" \
    --geometry_json "${geometry_json}" \
    --fid_csv "${fid_csv}" \
    --layer 2 \
    --out_dir "${out_dir}" \
    --write_plots
}

if [ "${RUN_DEPTH}" != "1" ] && \
   [ "${RUN_MINIGRID}" != "1" ] && \
   [ "${RUN_GEOMETRY_TRAJECTORY}" != "1" ] && \
   [ "${RUN_FID_TRAJECTORY}" != "1" ]; then
  fail "no analysis stage selected"
fi

precheck_checkpoints
if [ "${PRECHECK_ONLY}" = "1" ]; then
  echo "[precheck] PRECHECK_ONLY=1; no GPU analysis was started"
  exit 0
fi

mkdir -p "${LOG_ROOT}"
echo "[job] job=${SLURM_JOB_ID:-manual} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "[job] one GPU, sequential stages, resumable output checks enabled"

if [ "${RUN_DEPTH}" = "1" ]; then
  run_multiseed_final_geometry \
    final_depth "5,11" 16 30 "geometry_final_depth"
fi

if [ "${RUN_MINIGRID}" = "1" ]; then
  # The 16-samples/k=30 point is the completed main layer-2 analysis.
  run_multiseed_final_geometry \
    minigrid_spc8_k10 "2" 8 10 "geometry_final_layer2_spc8_k10"
  run_multiseed_final_geometry \
    minigrid_spc32_k50 "2" 32 50 "geometry_final_layer2_spc32_k50"
fi

if [ "${RUN_GEOMETRY_TRAJECTORY}" = "1" ]; then
  for run_key in "${RUN_KEYS[@]}"; do
    run_geometry_trajectory "${run_key}"
  done
fi

if [ "${RUN_FID_TRAJECTORY}" = "1" ]; then
  for run_key in "${RUN_KEYS[@]}"; do
    run_fid_trajectory "${run_key}"
  done

  source activate mcr2diff
  cd "${PROJECT_ROOT}"
  export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  for run_key in "${RUN_KEYS[@]}"; do
    summarize_trajectory "${run_key}"
  done
fi

DONE_FILE="${PROJECT_ROOT}/results/places365_main_multiseed_extended_analysis_DONE.txt"
{
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "job_id=${SLURM_JOB_ID:-manual}"
  echo "depth=${RUN_DEPTH}"
  echo "minigrid=${RUN_MINIGRID}"
  echo "geometry_trajectory=${RUN_GEOMETRY_TRAJECTORY}"
  echo "fid_trajectory=${RUN_FID_TRAJECTORY}"
  echo "trajectory_steps=${TRAJECTORY_STEPS}"
  echo "trajectory_num_samples=${TRAJECTORY_NUM_SAMPLES}"
  printf 'run=%s\n' "${RUN_KEYS[@]}"
} > "${DONE_FILE}"

echo "[done] all requested multi-seed extended analyses completed"
echo "[done] manifest=${DONE_FILE}"
