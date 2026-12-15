#!/bin/bash
# ============================================================================
# Full-grid runner: train 7 missing models + 5-cfg sweep eval all 14 models
# matrix = (DiT/SiT) x layer{2,7,11} x method{MCRR, D&D-avg}
# ----------------------------------------------------------------------------
# 串行执行；中途可 ctrl-C，重启时已有 checkpoint_final.pt / 已有 FID 日志会被跳过
# ============================================================================

set -uo pipefail   # 不用 -e: 单个失败不应中断整盘

cd /path/to/mcr2diff_project
source activate mcr2diff

mkdir -p logs outputs eval_results scripts/full_grid_results
RUNLOG=logs/full_grid_runner.log
echo "============================== $(date) START ==============================" | tee -a "$RUNLOG"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader | head -1 | tee -a "$RUNLOG"

CFGS=(1.0 1.5 2.0 3.0 4.0)

# ------------------------------------------------------------------
# helper: train if no checkpoint_final.pt
# ------------------------------------------------------------------
train_one() {
  local TAG=$1
  local CONFIG=$2
  local OUTDIR=outputs/${TAG}
  if [[ -f "${OUTDIR}/checkpoint_final.pt" ]]; then
    echo "[skip-train] ${TAG} (checkpoint_final.pt exists)" | tee -a "$RUNLOG"
    return 0
  fi
  echo "[train] ${TAG}: $(date)" | tee -a "$RUNLOG"
  python -u train.py \
    --config "${CONFIG}" \
    --output_dir "${OUTDIR}" \
    --no_wandb \
    > "logs/${TAG}_train.log" 2>&1
  local RC=$?
  if [[ $RC -ne 0 ]]; then
    echo "[FAIL train] ${TAG} rc=$RC, see logs/${TAG}_train.log" | tee -a "$RUNLOG"
    return $RC
  fi
  echo "[done train] ${TAG}: $(date)" | tee -a "$RUNLOG"
}

# ------------------------------------------------------------------
# helper: 5-cfg sweep on a (TAG, CONFIG, CKPT) triple
# ------------------------------------------------------------------
sweep_one() {
  local TAG=$1
  local CONFIG=$2
  local CKPT=$3
  if [[ ! -f "${CKPT}" ]]; then
    echo "[skip-eval] ${TAG} (no ckpt ${CKPT})" | tee -a "$RUNLOG"
    return 0
  fi
  for CFG in "${CFGS[@]}"; do
    local LOG="logs/${TAG}_eval_cfg${CFG}.log"
    if [[ -f "${LOG}" ]] && grep -qaE "FID(_score)?\s*[:=]" "${LOG}"; then
      echo "[skip-eval] ${TAG} cfg=${CFG} already done" | tee -a "$RUNLOG"
      continue
    fi
    echo "[eval] ${TAG} cfg=${CFG}: $(date)" | tee -a "$RUNLOG"
    python -u eval_model.py \
      --ckpt "${CKPT}" \
      --config "${CONFIG}" \
      --tag "${TAG}_cfg${CFG}" \
      --num_fid 10000 \
      --skip_grid \
      --cfg_scale "${CFG}" \
      --force \
      > "${LOG}" 2>&1 \
      || echo "[warn-eval] ${TAG} cfg=${CFG} failed (see ${LOG})" | tee -a "$RUNLOG"
  done
}

# ============================================================================
# PHASE 1: 训练 7 个缺口模型 (顺序执行)
# 每个训完立刻做 5-cfg sweep
# ============================================================================

# (TAG, CONFIG)  最后用 checkpoint_final.pt 做 sweep
TRAIN_LIST=(
  "cifar10_dispersive_avg_layer7_300_seed42|configs/cifar10_dispersive_avg_layer7_300.yaml"
  "cifar10_dispersive_avg_layer11_300_seed42|configs/cifar10_dispersive_avg_layer11_300.yaml"
  "cifar10_mcr2_ema_layer11_lam0003_300_seed42|configs/cifar10_mcr2_ema_layer11_lam0003_300.yaml"
  "cifar10_mcr2_ema_layer2_lam05_300_seed42|configs/cifar10_mcr2_ema_layer2_lam05_300.yaml"
  "cifar10_sit_dispersive_avg_layer2_300_seed42|configs/cifar10_sit_dispersive_avg_layer2_300.yaml"
  "cifar10_sit_dispersive_avg_layer7_300_seed42|configs/cifar10_sit_dispersive_avg_layer7_300.yaml"
  "cifar10_sit_dispersive_avg_layer11_300_seed42|configs/cifar10_sit_dispersive_avg_layer11_300.yaml"
)

for entry in "${TRAIN_LIST[@]}"; do
  TAG=${entry%%|*}
  CONFIG=${entry##*|}
  train_one "${TAG}" "${CONFIG}"
  sweep_one "${TAG}" "${CONFIG}" "outputs/${TAG}/checkpoint_final.pt"
done

# ============================================================================
# PHASE 2: 对已存在的 ckpt 做 5-cfg sweep (没 train 任务)
# 用 ckpt_ep299 以与其他 300ep 模型严格对齐
# ============================================================================

EVAL_LIST=(
  # tag|config|ckpt
  "cifar10_sit_baseline_300_seed42|configs/cifar10_sit_300.yaml|outputs/cifar10_sit_300/checkpoint_epoch0299.pt"
  "cifar10_sit_mcr2_L2_lam05_300_seed42|configs/cifar10_sit_mcr2_L2_lam05_300.yaml|outputs/cifar10_sit_mcr2_L2_lam05_300/checkpoint_epoch0299.pt"
  "cifar10_sit_mcr2_L7_lam0003_300_seed42|configs/cifar10_sit_mcr2_L7_lam0003_300.yaml|outputs/cifar10_sit_mcr2_L7_lam0003_300/checkpoint_epoch0299.pt"
  "cifar10_sit_mcr2_L11_lam0003_300_seed42|configs/cifar10_sit_mcr2_L11_lam0003_300.yaml|outputs/cifar10_sit_mcr2_L11_lam0003_300/checkpoint_epoch0299.pt"
)

for entry in "${EVAL_LIST[@]}"; do
  IFS='|' read -r TAG CONFIG CKPT <<< "${entry}"
  sweep_one "${TAG}" "${CONFIG}" "${CKPT}"
done

# ============================================================================
# PHASE 3: 汇总到一张大表 (results.json + results.md)
# ============================================================================
echo "[summary] $(date)" | tee -a "$RUNLOG"
python - <<'PY' | tee scripts/full_grid_results/results.md
import os, re, json, glob
ROOT = "/path/to/mcr2diff_project"
LOGS = os.path.join(ROOT, "logs")
OUT  = os.path.join(ROOT, "scripts/full_grid_results/results.json")

# 所有需要展示的 tag
SHOW = [
    # DiT
    ("DiT-baseline (mcr2_500/ep299)", "cifar10_baseline_500_seed42_ep299", None),  # placeholder, 已有 v3
    ("DiT-MCRR L=2 λ=0.5 (retrain)",  "cifar10_mcr2_ema_layer2_lam05_300_seed42", None),
    ("DiT-MCRR L=7 λ=0.003",          "cifar10_mcr2_ema_layer7_lam0003_300_seed42", None),
    ("DiT-MCRR L=11 λ=0.003",         "cifar10_mcr2_ema_layer11_lam0003_300_seed42", None),
    ("DiT-D&D L=2 λ=0.5",             "cifar10_dispersive_avg_layer2_300_seed42", None),
    ("DiT-D&D L=7 λ=0.5",             "cifar10_dispersive_avg_layer7_300_seed42", None),
    ("DiT-D&D L=11 λ=0.5",            "cifar10_dispersive_avg_layer11_300_seed42", None),
    # SiT
    ("SiT-baseline",                  "cifar10_sit_baseline_300_seed42", None),
    ("SiT-MCRR L=2 λ=0.5",            "cifar10_sit_mcr2_L2_lam05_300_seed42", None),
    ("SiT-MCRR L=7 λ=0.003",          "cifar10_sit_mcr2_L7_lam0003_300_seed42", None),
    ("SiT-MCRR L=11 λ=0.003",         "cifar10_sit_mcr2_L11_lam0003_300_seed42", None),
    ("SiT-D&D L=2 λ=0.5",             "cifar10_sit_dispersive_avg_layer2_300_seed42", None),
    ("SiT-D&D L=7 λ=0.5",             "cifar10_sit_dispersive_avg_layer7_300_seed42", None),
    ("SiT-D&D L=11 λ=0.5",            "cifar10_sit_dispersive_avg_layer11_300_seed42", None),
]
CFGS = ["1.0","1.5","2.0","3.0","4.0"]

results = {}
def parse_fid(path):
    if not os.path.isfile(path): return None
    with open(path,'rb') as f: txt = f.read().decode('utf-8','ignore')
    m = re.findall(r"FID(?:_score)?\s*[:=]\s*([0-9]+\.[0-9]+)", txt)
    return float(m[-1]) if m else None

# 主网格
for label, tag, _ in SHOW:
    row = {}
    for c in CFGS:
        row[c] = parse_fid(os.path.join(LOGS, f"{tag}_eval_cfg{c}.log"))
    results[tag] = {"label": label, **{f"cfg{c}": row[c] for c in CFGS}}

# 把 DiT-baseline 从 v3 拉过来 (已有数据)
v3 = os.path.join(ROOT, "scripts/cfg_sweep_results_v3/results.json")
if os.path.isfile(v3):
    d = json.load(open(v3))
    for c in CFGS:
        k = f"cifar10_base_e299_cfg{c}"
        if k in d:
            results["cifar10_baseline_500_seed42_ep299"][f"cfg{c}"] = d[k]

with open(OUT,"w") as f: json.dump(results, f, indent=2)

# Markdown 表
print("\n## Full Grid CIFAR-10 (300ep, FID-10k, EMA, seed=42)\n")
print("| Model | cfg=1.0 | cfg=1.5 | cfg=2.0 | cfg=3.0 | cfg=4.0 | best |")
print("|---|---|---|---|---|---|---|")
for label, tag, _ in SHOW:
    r = results[tag]
    cells = []
    vals = []
    for c in CFGS:
        v = r[f"cfg{c}"]
        if v is None:
            cells.append("—")
        else:
            cells.append(f"{v:.2f}")
            vals.append(v)
    best = f"**{min(vals):.2f}**" if vals else "—"
    print(f"| {label} | " + " | ".join(cells) + f" | {best} |")
print(f"\nResults JSON: `{OUT}`")
PY

echo "============================== $(date) END ==============================" | tee -a "$RUNLOG"
