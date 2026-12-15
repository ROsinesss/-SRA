# Official-Style SiT / DispLoss Pipeline

This is the maintained pipeline for future DispLoss experiments:

- training reads fixed VAE latents from `latents.npy`
- sampling/evaluation exports official SiT/ADM-style PNGs plus `.npz`

## What Is Matched

Compared with the previous local scripts, this version standardizes:

- Data input: fixed cached VAE latents
- Time input: continuous `t in [0, 1]`, not integer-scaled `[0, 999]`
- Objective: linear interpolant velocity target `eps - x`
- Sampling output: PNG folder plus ADM-compatible `.npz` with `arr_0`

The intended remaining difference from official ImageNet-1K experiments is the
dataset subset: `IN50` instead of full ImageNet-1K. Training uses cached latents
for speed and controlled baseline-vs-DispLoss comparison.

## Folder Layout

```text
scripts/disploss_official_sit/
  configs/
  third_party/official_sit/
  train_official_sit_cached_latents.py
  sample_official_sit_npz.py
  check_adm_reference_batch.py
  prepare_imagenet1k_official_latents.py
  train_imagenet1k_baseline_cached_latents.py
  slurm_prepare_in50_imagefolder_from_parquet.sh
  slurm_prepare_imagenet1k_official_latents.sh
  slurm_prepare_imagenet1k_train_latents_smoke.sh
  slurm_prepare_imagenet1k_train_latents_full.sh
  slurm_train_imagenet1k_baseline_sitb2_smoke.sh
  slurm_train_imagenet1k_baseline_sitb2_80ep.sh
  slurm_sample_imagenet1k_baseline_sitb2_50k.sh
  slurm_eval_imagenet1k_baseline_sitb2_fid.sh
  slurm_check_adm_reference.sh
  slurm_sample_official_disploss_b2.sh
  slurm_sample_official_disploss_b2_50k.sh
  slurm_eval_adm_fid.sh
  slurm_train_eval_queue.sh
  summarize_results.py
```

`third_party/official_sit/` is reserved for the unmodified upstream SiT source
snapshot. The current runnable scripts are written locally but keep official SiT
semantics where possible. If you later upload or vendor the full official SiT
repo, put it under that folder and keep local adapters outside it.

## Recommended First Run

Use the existing prepared IN50 data by default:

```text
data/imagenet50_real
data/imagenet_latents_50
```

If `data/imagenet_latents_50/latents.npy` already exists, do not re-encode it.
Only run the encoding helper if the cached latents are missing:

```bash
cd /path/to/mcr2diff_project
sbatch scripts/disploss_official_sit/slurm_encode_in50_official_latents.sh
```

The parquet extraction helper is kept only for future full ImageNet or dataset
rebuilds; it is not part of the normal IN50 run.

## ImageNet-1K Latent Cache

Official SiT/DispLoss training reads ImageNet images online, applies ADM center
crop to 256, random horizontal flip, normalization to `[-1, 1]`, and SD-VAE
encoding. For the offline single-GPU workflow, prepare a fixed latent cache
first. The closest fixed-cache substitute stores both no-flip and hflip
latents:

```bash
cd /path/to/mcr2diff_project
sbatch scripts/disploss_official_sit/slurm_prepare_imagenet1k_train_latents_smoke.sh
```

If the smoke cache succeeds, prepare the full cache:

```bash
sbatch scripts/disploss_official_sit/slurm_prepare_imagenet1k_train_latents_full.sh
```

Default output:

```text
data/imagenet1k_train_latents_official_hflip/latents.npy
data/imagenet1k_train_latents_official_hflip/labels.npy
data/imagenet1k_train_latents_official_hflip/metadata.json
```

With hflip enabled, the cache has about twice as many rows as ImageNet train.
Train by step count/effective batch size when comparing to official epochs.

## ImageNet-1K Baseline

The cached-latent baseline uses the official training hyperparameters where
they apply:

```text
model: SiT-B/2
objective: Linear transport velocity
optimizer: AdamW, lr=1e-4, weight_decay=0
EMA: 0.9999
effective global batch size: 256
class dropout: 0.1
official ImageNet train steps per epoch: floor(1431167 / 256) = 5590
official 80 epoch steps: 447200
```

Run a smoke train first:

```bash
sbatch scripts/disploss_official_sit/slurm_train_imagenet1k_baseline_sitb2_smoke.sh
```

If the smoke loss is finite and checkpoints save, run the 80-epoch-equivalent
baseline:

```bash
sbatch scripts/disploss_official_sit/slurm_train_imagenet1k_baseline_sitb2_80ep.sh
```

The default single-A100 setting is micro batch 8 with gradient accumulation 32,
so the effective batch is 256. If fp32 OOMs, use:

```bash
sbatch --export=ALL,AMP_DTYPE=bf16 scripts/disploss_official_sit/slurm_train_imagenet1k_baseline_sitb2_80ep.sh
```

After training, sample and evaluate with the same cfg=1.5 forward-time ADM
chain used for the official DispLoss checkpoint:

```bash
sbatch scripts/disploss_official_sit/slurm_sample_imagenet1k_baseline_sitb2_50k.sh
sbatch scripts/disploss_official_sit/slurm_eval_imagenet1k_baseline_sitb2_fid.sh
```

Then train and evaluate baseline plus DispLoss lambda 0.25:

```bash
sbatch scripts/disploss_official_sit/slurm_train_eval_queue.sh
```

Default queue:

```text
baseline_official400 disploss_lam025_official400
```

Outputs:

```text
results/disploss_official_sit/<run_name>/
results/eval_disploss_official_sit/samples_<tag>/
results/eval_disploss_official_sit/samples_<tag>.npz
results/eval_disploss_official_sit/results.json
```

## Official Checkpoint Evaluation

For strict paper-style ImageNet-256 FID, use the ADM/guided-diffusion
reference batch rather than recomputing a local reference from latents. Download
the official file outside the offline server:

```text
https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
```

Upload it to:

```text
data/adm/VIRTUAL_imagenet256_labeled.npz
```

Then verify the uploaded file:

```bash
cd /path/to/mcr2diff_project
sbatch scripts/disploss_official_sit/slurm_check_adm_reference.sh
```

If the file lives elsewhere:

```bash
sbatch --export=ALL,ADM_REF_NPZ=/path/to/VIRTUAL_imagenet256_labeled.npz \
  scripts/disploss_official_sit/slurm_check_adm_reference.sh
```

The local ImageNet-1K PNG cache below is a sanity/backup path for
torch-fidelity or custom checks. It is not a replacement for the official ADM
reference batch when reporting paper-comparable FID:

```bash
sbatch scripts/disploss_official_sit/slurm_prepare_imagenet1k_reference.sh
```

For a quick smoke reference cache, use:

```bash
sbatch --export=ALL,MAX_IMAGES=10000 scripts/disploss_official_sit/slurm_prepare_imagenet1k_reference.sh
```

For an official DispLoss SiT-B/2 checkpoint, use:

```bash
sbatch scripts/disploss_official_sit/slurm_sample_official_disploss_b2.sh
```

On one A100 40GB, start with a tiny smoke test if memory is tight:

```bash
sbatch --export=ALL,NUM_SAMPLES=64,TAG=official_sit_b2_tiny64,BATCH_SIZE=4,VAE_BATCH_SIZE=1,VAE_DTYPE=fp16,FORCE=1 \
  scripts/disploss_official_sit/slurm_sample_official_disploss_b2.sh
```

If the state dict is incompatible, run with `--strict` omitted first so the
script prints missing/unexpected keys.

After the 1K smoke test passes, generate the full 50K sample batch:

```bash
sbatch scripts/disploss_official_sit/slurm_sample_official_disploss_b2_50k.sh
```

Then compute ADM-style FID/IS/sFID using the official reference statistics:

```bash
sbatch scripts/disploss_official_sit/slurm_eval_adm_fid_official.sh
```

For a 1K smoke metric:

```bash
sbatch --export=ALL,SAMPLE_NPZ=${PWD}/results/eval_disploss_official_sit_b2/samples_official_sit_b2_smoke_1k.npz \
  scripts/disploss_official_sit/slurm_eval_adm_fid.sh
```

Metric output:

```text
results/eval_disploss_official_sit_b2/samples_official_sit_b2_50k.adm_metrics.json
```

## Notes

- The BNU cluster is offline. Do not add runtime downloads.
- Full official FID still requires the ADM TensorFlow evaluation suite and the
  correct ImageNet-256 reference statistics/input.
- The `.npz` files produced here are the handoff artifact for ADM evaluation.
