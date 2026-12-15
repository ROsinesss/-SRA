# Places365 Official-Style SiT Data Preparation

This folder isolates the Places365 latent-space fine-tuning workflow from the
ImageNet official SiT/DispLoss scripts.

## Data Root

Local repo convention:

```text
data/places365
```

BNU server convention:

```text
/path/to/mcr2diff_project/data/places365
```

## Current Local Data

The local data now contains Hugging Face-style train parquet shards:

```text
data/places365/PLACES365/train-00000-of-00039.parquet
...
data/places365/PLACES365/train-00038-of-00039.parquet
```

Local check on 2026-06-04:

```text
count = 39
missing shards = none
total size = 24,690,721,884 bytes
```

This is enough to prepare the train latent cache if the server-side parquet
schema check confirms `image` and `label` columns with labels in `0..364`.

## Optional Official Tar Download

The small variant uses 256x256 images. The download script follows
`torchvision.datasets.Places365` metadata and md5 checksums.

```bash
sbatch scripts/places365_official_sit/slurm_download_places365_small.sh
```

Default download:

```text
filelist_places365-standard.tar
categories_places365.txt
train_256_places365standard.tar
```

Expected extracted train directory:

```text
data/places365/data_256_standard
```

To also download validation images:

```bash
sbatch --export=ALL,SPLITS="train-standard val" \
  scripts/places365_official_sit/slurm_download_places365_small.sh
```

## Encode Latents

Smoke:

```bash
sbatch scripts/places365_official_sit/slurm_prepare_places365_train_latents_smoke.sh
```

Full train cache:

```bash
sbatch scripts/places365_official_sit/slurm_prepare_places365_train_latents_full.sh
```

Outputs:

```text
data/places365_train_latents_official_hflip/latents.npy
data/places365_train_latents_official_hflip/labels.npy
data/places365_train_latents_official_hflip/metadata.json
```

Preprocessing:

```text
ADM center crop 256
Normalize([-1, 1])
frozen sd-vae-ft-ema encode
vae_scale = 0.18215
fp16 latent cache
optional no-flip + hflip rows
labels = 0..364
```

## Parquet Route

First check the parquet shards on the server:

```bash
sbatch scripts/places365_official_sit/slurm_check_places365_parquet.sh
```

Smoke latent cache from parquet:

```bash
sbatch scripts/places365_official_sit/slurm_prepare_places365_parquet_latents_smoke.sh
```

Full train latent cache from parquet:

```bash
sbatch scripts/places365_official_sit/slurm_prepare_places365_parquet_latents_full.sh
```

Default parquet input:

```text
data/places365/PLACES365
```

## Fine-Tune From Official DispLoss SiT-B/2

After the full latent cache is ready:

```text
data/places365_train_latents_official_hflip/latents.npy
data/places365_train_latents_official_hflip/labels.npy
data/places365_train_latents_official_hflip/metadata.json
```

run a smoke fine-tune first:

```bash
sbatch scripts/places365_official_sit/slurm_train_places365_sitb2_ft_smoke.sh
```

This initializes a 365-class SiT-B/2 from:

```text
pretrained/disploss_checkpoints/sit_b2_disploss.pt
```

Matched ImageNet/DispLoss tensors are loaded. The Places365 class embedding
table is freshly initialized because the label space changes from 1000 classes
to 365 classes; the unconditional embedding row is copied from the source
checkpoint by default.

If the smoke loss is finite and checkpoints save, run the 10-epoch-equivalent
fine-tune:

```bash
sbatch scripts/places365_official_sit/slurm_train_places365_sitb2_ft_10ep.sh
```

Default output:

```text
results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/
```

The default full run uses:

```text
max_steps = 70440
effective batch = 256
lr = 2e-5
weight_decay = 0
ema = 0.9999
learn_sigma = true
```

Resume the same Places365 run with:

```bash
sbatch --export=ALL,RESUME=/path/to/checkpoints/00xxxxx.pt \
  scripts/places365_official_sit/slurm_train_places365_sitb2_ft_10ep.sh
```

## Sample Fine-Tuned Model

After fine-tuning, first run a 512-image preview:

```bash
sbatch scripts/places365_official_sit/slurm_sample_places365_sitb2_ft_smoke_512.sh
```

Preview outputs:

```text
results/eval_places365_sitB2_ft_from_disploss_10ep_smoke/
  samples_places365_ft10ep_smoke_512/
  samples_places365_ft10ep_smoke_512.npz
  grid_places365_ft10ep_smoke_512.png
```

Then run 50K sampling:

```bash
sbatch scripts/places365_official_sit/slurm_sample_places365_sitb2_ft_50k.sh
```

Default sampling keeps the official SiT chain:

```text
forward-time ODE
250 Heun steps
cfg_scale = 1.5
cfg_channels = 3
num_classes = 365
learn_sigma = true
```

## Places365 Evaluation

Do not evaluate Places365 samples against the ImageNet ADM reference. Build a
Places365 validation reference once:

```bash
sbatch scripts/places365_official_sit/slurm_prepare_places365_val_adm_reference.sh
```

Default input and output:

```text
data/places365/val_256.tar
data/adm/places365_val256_adm_reference.npz
```

After the 50K sample npz exists, run:

```bash
sbatch scripts/places365_official_sit/slurm_eval_places365_sitb2_ft_fid.sh
```

Default evaluated sample:

```text
results/eval_places365_sitB2_ft_from_disploss_10ep/samples_places365_sitB2_ft_from_disploss_10ep_cfg15_50k.npz
```

Metrics are written next to the sample npz:

```text
samples_places365_sitB2_ft_from_disploss_10ep_cfg15_50k.places365_val_adm_metrics.json
```

## Regularized Fine-Tuning Branches

The baseline result uses the same data, initialization, optimizer, batch size,
steps, sampler, and Places365-val ADM reference. The following branches change
only the training loss by adding one regularizer.

Shared defaults:

```text
init_ckpt = pretrained/disploss_checkpoints/sit_b2_disploss.pt
latent_dir = data/places365_train_latents_official_hflip
max_steps = 70440
effective batch = 256
lr = 2e-5
feature_layer = 2
disperse reg_lambda = 0.25
mcrr reg_lambda = 0.003
```

Disperse / D&D:

```text
loss = MSE + 0.25 * L_disp
feature_layer = 2
pool_mode = flatten
```

MCRR:

```text
loss = MSE - 0.003 * R(Z)
feature_layer = 2
pool_mode = avg
eps = 0.5
ema_beta = 0.99
normalize = true
```

MCRR uses `reg_lambda=0.003`. Short smoke tests underestimate its eventual
effect because the EMA coding-rate term starts cold; in long runs the rate can
grow to roughly tens of units. `reg_lambda=0.03` was too strong in a long run
and made the coding-rate objective dominate the diffusion loss. MCRR keeps
`feature_layer=2` to match Disperse, but uses `pool_mode=avg`; flattened
SiT-B/2 features would be 256 * 768 dimensions and require an infeasible Gram
matrix.

Smoke first:

```bash
sbatch scripts/places365_official_sit/slurm_train_places365_sitb2_disperse_smoke.sh
sbatch scripts/places365_official_sit/slurm_train_places365_sitb2_mcrr_smoke.sh
```

If both smokes are finite, run the 10-epoch-equivalent branches:

```bash
sbatch scripts/places365_official_sit/slurm_train_places365_sitb2_disperse_10ep.sh
sbatch scripts/places365_official_sit/slurm_train_places365_sitb2_mcrr_10ep.sh
```

Sample and evaluate:

```bash
sbatch scripts/places365_official_sit/slurm_sample_places365_sitb2_disperse_50k.sh
sbatch scripts/places365_official_sit/slurm_eval_places365_sitb2_disperse_fid.sh

sbatch scripts/places365_official_sit/slurm_sample_places365_sitb2_mcrr_50k.sh
sbatch scripts/places365_official_sit/slurm_eval_places365_sitb2_mcrr_fid.sh
```
