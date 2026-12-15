#!/bin/bash
# Interactive, metadata-based cleanup only; no GPU or experiment execution.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
PYTHON="${MCR2DIFF_ENV}/bin/python"
if [ ! -x "${PYTHON}" ]; then
    echo "[error] Missing existing Python: ${PYTHON}" >&2
    exit 2
fi
cd "${PROJECT_ROOT}"
echo '[policy] Delete only verified completed short-eval artifacts and approved smoke weights.'
echo '[keep] Original training weights, core50K samples, all data and the entire CIFAR run.'
"${PYTHON}" scripts/cleanup_completed_eval_storage.py plan --root "${PROJECT_ROOT}"
PLAN_PATH="$("${PYTHON}" -c 'import json; from pathlib import Path; print(json.loads(Path("storage_cleanup_reports/targeted_eval_LATEST.json").read_bytes())["plan"])')"
echo "[plan] ${PLAN_PATH}"
echo '[notice] This is permanent deletion, not a recycle bin or a large-file backup.'
echo '[notice] Read the plan summary above. Type CLEAN_COMPLETED_EVAL_ARTIFACTS to confirm.'
if ! read -r CONFIRM; then
    echo '[stop] No interactive confirmation; nothing deleted.'
    exit 2
fi
if [ "${CONFIRM}" != CLEAN_COMPLETED_EVAL_ARTIFACTS ]; then
    echo '[stop] Confirmation did not match; nothing deleted.'
    exit 2
fi
"${PYTHON}" scripts/cleanup_completed_eval_storage.py apply --root "${PROJECT_ROOT}" \
    --plan "${PLAN_PATH}" --confirm "${CONFIRM}"
"${PYTHON}" scripts/cleanup_completed_eval_storage.py verify --root "${PROJECT_ROOT}" \
    --plan "${PLAN_PATH}"
"${PYTHON}" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]).parent/"report.json"; r=json.loads(p.read_bytes()); print("[report]",p); print("[summary] status=%s deleted_files=%s logical_GiB=%.3f"%(r["status"],r["deleted_count"],r["deleted_logical_bytes"]/1024**3))' "${PLAN_PATH}"
echo '[quota] Recheck actual user quota; a successful cleanup is NOT proof that the soft limit is resolved.'
if [ -x /usr/lpp/mmfs/bin/mmlsquota ]; then
    /usr/lpp/mmfs/bin/mmlsquota -u "${USER}" c1ess35kfs
else
    echo '[quota] GPFS query tool unavailable; check the storage platform or administrator.'
fi
echo '[done] No training was submitted. Keep the report and quota output for review.'
