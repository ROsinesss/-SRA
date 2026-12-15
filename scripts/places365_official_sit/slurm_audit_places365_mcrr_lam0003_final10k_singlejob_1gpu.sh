#!/bin/bash
#SBATCH --job-name=p365_lam0003_audit
#SBATCH -p dgx
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
CONFIG="${CONFIG:-scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml}"
if [[ "${CONFIG}" = /* ]]; then
  CONFIG_PATH="${CONFIG}"
else
  CONFIG_PATH="${PROJECT_ROOT}/${CONFIG}"
fi
INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
LAM0003_CKPT="${LAM0003_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam0003_layer2_10ep_cached_hflip/checkpoint_final.pt}"
LAM001_CKPT="${LAM001_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoint_final.pt}"
LAM003_CKPT="${LAM003_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoint_final.pt}"

RUN_DIR="${RUN_DIR:-${PROJECT_ROOT}/results/places365_mcrr_lam0003_final10k_audit}"
SAMPLE_DIR="${RUN_DIR}/eval"
GEOMETRY_DIR="${RUN_DIR}/geometry_layer2_spc16_k30"
TAG="${TAG:-places365_mcrr_lam0003_seed0_final_cfg15_10k_sampseed42}"
SAMPLE_NPZ="${SAMPLE_DIR}/samples_${TAG}.npz"
METRIC_JSON="${SAMPLE_DIR}/samples_${TAG}.places365_val_adm_metrics.json"
SAMPLE_SUMMARY="${SAMPLE_DIR}/summary_${TAG}.json"
LOSS_RATIO_JSON="${RUN_DIR}/posthoc_loss_ratio.json"
CALIBRATION_CSV="${RUN_DIR}/strength_calibration.csv"
CALIBRATION_JSON="${RUN_DIR}/strength_calibration.json"
RUN_MANIFEST="${RUN_DIR}/run_manifest.txt"
EVIDENCE_TAR="${RUN_DIR}/places365_mcrr_lam0003_final10k_evidence.tar.gz"
EVIDENCE_SHA256="${EVIDENCE_TAR}.sha256"

REF_NPZ="${REF_NPZ:-${PROJECT_ROOT}/data/adm/places365_val256_adm_reference.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
NUM_SAMPLES="${NUM_SAMPLES:-10000}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
ADM_BATCH_SIZE="${ADM_BATCH_SIZE:-2}"
LOSS_AUDIT_BATCHES="${LOSS_AUDIT_BATCHES:-32}"
LOSS_AUDIT_BATCH_SIZE="${LOSS_AUDIT_BATCH_SIZE:-8}"
FORCE="${FORCE:-0}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

EXISTING_FID_CSV="${EXISTING_FID_CSV:-${PROJECT_ROOT}/results/places365_fid_curve_adm/fid_curve.csv}"
EXISTING_LAM003_FID_CSV="${EXISTING_LAM003_FID_CSV:-${PROJECT_ROOT}/results/places365_fid_curve_mcrr_lam003_adm/fid_curve.csv}"
EXISTING_GEOMETRY_JSON="${EXISTING_GEOMETRY_JSON:-${PROJECT_ROOT}/results/places365_core_geometry_analysis/results.json}"

[ "${NUM_SAMPLES}" = "10000" ] || fail "NUM_SAMPLES must remain 10000 for the matched calibration"
[[ "${FORCE}" =~ ^[01]$ ]] || fail "FORCE must be 0 or 1"
[[ "${PRECHECK_ONLY}" =~ ^[01]$ ]] || fail "PRECHECK_ONLY must be 0 or 1"
[ -f "${LAM0003_CKPT}" ] || fail "lambda=0.003 checkpoint not found: ${LAM0003_CKPT}"
[ -f "${LAM001_CKPT}" ] || fail "lambda=0.01 checkpoint not found: ${LAM001_CKPT}"
[ -f "${LAM003_CKPT}" ] || fail "lambda=0.03 checkpoint not found: ${LAM003_CKPT}"
[ -f "${INIT_CKPT}" ] || fail "initial checkpoint not found: ${INIT_CKPT}"
[ -f "${REF_NPZ}" ] || fail "ADM reference not found: ${REF_NPZ}"
[ -f "${INCEPTION_GRAPH}" ] || fail "Inception graph not found: ${INCEPTION_GRAPH}"
[ -f "${EXISTING_FID_CSV}" ] || fail "existing baseline/.01 trajectory CSV not found: ${EXISTING_FID_CSV}"
[ -f "${EXISTING_LAM003_FID_CSV}" ] || fail "existing .03 trajectory CSV not found: ${EXISTING_LAM003_FID_CSV}"
[ -f "${EXISTING_GEOMETRY_JSON}" ] || fail "existing core geometry JSON not found: ${EXISTING_GEOMETRY_JSON}"
[ -f "${LATENT_DIR}/latents.npy" ] || fail "cached latents not found: ${LATENT_DIR}/latents.npy"
[ -f "${LATENT_DIR}/labels.npy" ] || fail "cached labels not found: ${LATENT_DIR}/labels.npy"
[ -f "${CONFIG_PATH}" ] || fail "evaluation config not found: ${CONFIG_PATH}"

REQUIRED_SCRIPTS=(
  scripts/places365_official_sit/audit_places365_mcrr_loss_ratio.py
  scripts/places365_official_sit/build_places365_mcrr_strength_calibration.py
  scripts/places365_official_sit/analyze_places365_core_geometry.py
  scripts/disploss_official_sit/sample_official_sit_npz.py
  scripts/disploss_official_sit/eval_adm_fid_official.py
)
for required_script in "${REQUIRED_SCRIPTS[@]}"; do
  [ -f "${PROJECT_ROOT}/${required_script}" ] || fail "required script not found: ${PROJECT_ROOT}/${required_script}"
done

echo "[precheck] all checkpoints, data, historical evidence, config, and scripts are present"
if [ "${PRECHECK_ONLY}" = "1" ]; then
  echo "[precheck] PRECHECK_ONLY=1; no GPU work was started"
  exit 0
fi

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
mkdir -p "${SAMPLE_DIR}" "${GEOMETRY_DIR}"

echo "[job] project_root=${PROJECT_ROOT}"
echo "[job] run_dir=${RUN_DIR}"
echo "[job] checkpoint_lam0003=${LAM0003_CKPT}"
echo "[job] force=${FORCE}"
echo "[job] one A100, six sequential and resumable stages"

if [ "${FORCE}" = "1" ] || [ ! -f "${LOSS_RATIO_JSON}" ]; then
  echo "[stage 1/6] auditing checkpoint metadata and fixed-batch loss ratios"
  python -u scripts/places365_official_sit/audit_places365_mcrr_loss_ratio.py \
    --latent_dir "${LATENT_DIR}" \
    --out_json "${LOSS_RATIO_JSON}" \
    --expected_step 70440 \
    --expected_seed 0 \
    --num_batches "${LOSS_AUDIT_BATCHES}" \
    --batch_size "${LOSS_AUDIT_BATCH_SIZE}" \
    --audit_seed 42 \
    --checkpoint "lambda_0p003=${LAM0003_CKPT}" \
    --checkpoint "lambda_0p01=${LAM001_CKPT}" \
    --checkpoint "lambda_0p03=${LAM003_CKPT}"
else
  echo "[stage 1/6] reusing ${LOSS_RATIO_JSON}"
fi

if [ "${FORCE}" = "1" ] || [ ! -f "${SAMPLE_NPZ}" ]; then
  echo "[stage 2/6] sampling lambda=0.003 final checkpoint (10K, seed 42)"
  SAMPLE_ARGS=(
    --config "${CONFIG_PATH}"
    --ckpt "${LAM0003_CKPT}"
    --out_root "${SAMPLE_DIR}"
    --tag "${TAG}"
    --num_samples "${NUM_SAMPLES}"
    --batch_size "${SAMPLE_BATCH_SIZE}"
    --vae_batch_size "${VAE_BATCH_SIZE}"
    --vae_dtype fp16
    --seed 42
    --cfg_scale 1.5
    --num_steps 250
    --label_mode random
    --official_time
    --forward_time
    --cfg_channels 3
    --skip_fid
    --adm_eval_hint
  )
  if [ "${FORCE}" = "1" ]; then
    SAMPLE_ARGS+=(--force)
  fi
  python -u scripts/disploss_official_sit/sample_official_sit_npz.py "${SAMPLE_ARGS[@]}"
else
  echo "[stage 2/6] reusing ${SAMPLE_NPZ}"
fi
[ -f "${SAMPLE_NPZ}" ] || fail "sampling did not produce ${SAMPLE_NPZ}"
[ -f "${SAMPLE_SUMMARY}" ] || fail "sampling did not produce ${SAMPLE_SUMMARY}"

if [ "${FORCE}" = "1" ] || [ ! -f "${METRIC_JSON}" ]; then
  echo "[stage 3/6] evaluating ADM FID/sFID/IS"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
  fi
  python -u scripts/disploss_official_sit/eval_adm_fid_official.py \
    --sample_npz "${SAMPLE_NPZ}" \
    --ref_npz "${REF_NPZ}" \
    --inception_graph "${INCEPTION_GRAPH}" \
    --out_json "${METRIC_JSON}" \
    --batch_size "${ADM_BATCH_SIZE}"
else
  echo "[stage 3/6] reusing ${METRIC_JSON}"
fi
[ -f "${METRIC_JSON}" ] || fail "ADM evaluation did not produce ${METRIC_JSON}"

if [ "${FORCE}" = "1" ] || [ ! -f "${GEOMETRY_DIR}/results.json" ]; then
  echo "[stage 4/6] analyzing lambda=0.003 final layer-2 geometry"
  python -u scripts/places365_official_sit/analyze_places365_core_geometry.py \
    --latent_dir "${LATENT_DIR}" \
    --out_dir "${GEOMETRY_DIR}" \
    --model_name "SiT-B/2" \
    --layers "2" \
    --timesteps "0,0.05,0.1,0.25,0.5,0.75,0.999" \
    --samples_per_class 16 \
    --batch_size 128 \
    --subspace_k 30 \
    --seed 42 \
    --noise_seed 1234 \
    --amp_dtype bf16 \
    --no_skip_missing \
    --checkpoint "init_disploss_imagenet=${INIT_CKPT}" \
    --checkpoint "places_mcrr_lam0003_seed0=${LAM0003_CKPT}"
else
  echo "[stage 4/6] reusing ${GEOMETRY_DIR}/results.json"
fi
[ -f "${GEOMETRY_DIR}/results.json" ] || fail "geometry analysis did not produce results.json"

echo "[stage 5/6] building matched four-strength calibration table"
python -u scripts/places365_official_sit/build_places365_mcrr_strength_calibration.py \
  --lam0003_metric_json "${METRIC_JSON}" \
  --lam0003_geometry_json "${GEOMETRY_DIR}/results.json" \
  --loss_ratio_json "${LOSS_RATIO_JSON}" \
  --existing_fid_csv "${EXISTING_FID_CSV}" \
  --existing_lam003_fid_csv "${EXISTING_LAM003_FID_CSV}" \
  --existing_geometry_json "${EXISTING_GEOMETRY_JSON}" \
  --out_csv "${CALIBRATION_CSV}" \
  --out_json "${CALIBRATION_JSON}"

echo "[stage 6/6] packaging lightweight evidence (samples excluded)"
{
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "slurm_job_id=${SLURM_JOB_ID:-manual}"
  echo "checkpoint_lam0003=${LAM0003_CKPT}"
  echo "step=70440"
  echo "training_seed=0"
  echo "num_samples=${NUM_SAMPLES}"
  echo "sampling_seed=42"
  echo "sampler=heun"
  echo "sampling_steps=250"
  echo "cfg_scale=1.5"
  echo "geometry_layer=2"
  echo "geometry_samples_per_class=16"
  echo "geometry_subspace_k=30"
  echo "loss_ratio_type=posthoc_fixed_batch_checkpoint_loss_ratio"
} > "${RUN_MANIFEST}"

EVIDENCE_FILES=(
  run_manifest.txt
  posthoc_loss_ratio.json
  strength_calibration.csv
  strength_calibration.json
  "eval/summary_${TAG}.json"
  "eval/samples_${TAG}.places365_val_adm_metrics.json"
  eval/results.json
  geometry_layer2_spc16_k30/results.json
  geometry_layer2_spc16_k30/summary.csv
)
for evidence_file in "${EVIDENCE_FILES[@]}"; do
  [ -f "${RUN_DIR}/${evidence_file}" ] || fail "evidence file not found: ${RUN_DIR}/${evidence_file}"
done
tar -czf "${EVIDENCE_TAR}" -C "${RUN_DIR}" "${EVIDENCE_FILES[@]}"
(
  cd "${RUN_DIR}"
  sha256sum "$(basename "${EVIDENCE_TAR}")" > "$(basename "${EVIDENCE_SHA256}")"
)

echo "[done] metric_json=${METRIC_JSON}"
echo "[done] geometry_json=${GEOMETRY_DIR}/results.json"
echo "[done] loss_ratio_json=${LOSS_RATIO_JSON}"
echo "[done] calibration_csv=${CALIBRATION_CSV}"
echo "[done] calibration_json=${CALIBRATION_JSON}"
echo "[done] download=${EVIDENCE_TAR}"
echo "[done] checksum=${EVIDENCE_SHA256}"
cat "${CALIBRATION_CSV}"
