# DispLoss Paper Reproduction Experiments

This folder keeps all code/configs for the paper-faithful DispLoss reproduction
attempts. Future DispLoss experiments should also live here.

## Goal

Reproduce the core method from `raywang4/DispLoss` as closely as possible under a
single A100 40GB constraint:

- latent-space SiT training, matching the paper's ImageNet latent setup more
  closely than CIFAR pixel experiments
- 80 training epochs, matching the paper table's ImageNet 256 setting
- constant `lr=1e-4`, following the local project notes for the paper-style
  latent runs rather than the earlier cosine-IN50 probe configs
- `feature_layer: 2`, the 0-indexed third transformer block for a 12-block model
- `pool_mode: "flatten"`, so `(B, N, C)` features become `(B, N*C)`
- L2 dispersive loss from `losses/disploss.py`
- Heun sampling with 250 steps for evaluation
- ADM/SiT-style evaluation export: decoded PNGs plus an `.npz` containing
  `arr_0` with NHWC uint8 images

This is still an ImageNet-50 proxy, not the full ImageNet-1K paper protocol.
The short 80-epoch configs use effective batch 256 as a paper-protocol anchor.
The recommended 400-epoch configs use `batch_size=64` and no gradient
accumulation, so the number of optimizer steps is much closer to full ImageNet
80-epoch training under batch 256.

## Experiment Matrix

Paper-protocol anchor:

| run | config | purpose |
|---|---|---|
| `baseline` | `configs/in50_latent_sitB2_baseline_80.yaml` | fair local baseline |
| `disploss_lam025` | `configs/in50_latent_sitB2_disploss_flatten_l2_lam025_80.yaml` | closest to official PyTorch reproduction weight |

Recommended convergence pass on IN50:

| run | config | purpose |
|---|---|---|
| `baseline_long` | `configs/in50_latent_sitB2_baseline_400.yaml` | local convergence baseline |
| `disploss_lam025_long` | `configs/in50_latent_sitB2_disploss_flatten_l2_lam025_400.yaml` | local convergence DispLoss run |

Optional stress/ablation run:

| run | config | purpose |
|---|---|---|
| `disploss_lam05` | `configs/in50_latent_sitB2_disploss_flatten_l2_lam05_80.yaml` | closer to the paper/JAX lambda, higher risk |

## Submit On BNU

From project root:

```bash
cd /path/to/mcr2diff_project
sbatch scripts/disploss_paper_repro/slurm_run_queue.sh
```

By default the queue now runs `baseline_long disploss_lam025_long`. To run only
one:

```bash
sbatch --export=ALL,RUN_LIST=disploss_lam025_long scripts/disploss_paper_repro/slurm_run_queue.sh
```

The queue is sequential: it trains and evaluates one run, then moves to the next
run. If you check `results/eval_disploss_paper_repro/results.json` while the job
is still running, it may temporarily contain only the baseline result.

To include the lambda 0.5 stress run:

```bash
sbatch --export=ALL,RUN_LIST="baseline disploss_lam025 disploss_lam05" scripts/disploss_paper_repro/slurm_run_queue.sh
```

To prioritize convergence on the IN50 proxy:

```bash
sbatch --export=ALL,RUN_LIST="baseline_long disploss_lam025_long" scripts/disploss_paper_repro/slurm_run_queue.sh
```

For faster smoke evaluation:

```bash
sbatch --export=ALL,NUM_EVAL_SAMPLES=10000 scripts/disploss_paper_repro/slurm_run_queue.sh
```

For final comparison, prefer:

```bash
sbatch --export=ALL,NUM_EVAL_SAMPLES=50000 scripts/disploss_paper_repro/slurm_run_queue.sh
```

## Outputs

Training:

```bash
results/disploss_paper_repro/<run_name>/
```

Evaluation:

```bash
results/eval_disploss_paper_repro/
```

Each evaluation writes both:

```bash
samples_<tag>/
samples_<tag>.npz
summary_<tag>.json
results.json
```

The `.npz` file is the handoff artifact for ADM TensorFlow evaluation.

Summarize:

```bash
python scripts/disploss_paper_repro/summarize_results.py
```

## External Official Checkpoint

After downloading the official DispLoss SiT-B/2 checkpoint, first try a smoke
sample with the ImageNet-1K config:

```bash
python -u scripts/disploss_paper_repro/sample_adm_npz.py \
  --config scripts/disploss_paper_repro/configs/imagenet256_sitB2_official_eval.yaml \
  --ckpt pretrained/disploss_checkpoints/sit_b2_disploss.pt \
  --out_root results/eval_disploss_official_b2 \
  --tag official_sit_b2_smoke \
  --num_samples 1000 \
  --batch_size 64 \
  --vae_batch_size 8 \
  --official_time \
  --adm_eval_hint
```

Use `--official_time` for checkpoints trained by official SiT code, where the
model time input is continuous in `[0, 1]`. For checkpoints trained by this
repository, omit it; local SiT checkpoints use time tokens scaled to `[0, 999]`.

## Notes

- The server is offline. Do not add download steps.
- The 80-epoch configs match the paper's epoch count, but not the paper's total
  optimizer steps when using IN50. Full ImageNet has roughly 20x more images
  than IN50, so an 80-epoch IN50 proxy is much shorter in step count.
- The 400-epoch configs are the practical single-card convergence pass. With
  `batch_size=64`, their optimizer-step count is close to full ImageNet 80 epochs
  with batch 256, while keeping the run feasible on one A100 40GB.
- Keep BNU SLURM GPU resource as `gpu:a100-sxm4-40gb:1`.
- Keep `PYTHONPATH` pointed at the project root so `sitecustomize.py`, `utils`,
  and model modules import correctly.
- `tau` and `normalize` fields are intentionally omitted from the DispLoss
  configs because the current local `InfoNCEDiffusionLoss` compatibility class
  ignores them. The active method knob is `lambda_`, `feature_layer`, and
  `pool_mode`.
