# Places365 SiT Fine-Tuning Experiment Summary

Date: 2026-07-07

This note records the current Places365 fine-tuning results for the official
SiT/DispLoss checkpoint. All experiments fine-tune the latent diffusion model
only. The SD VAE is frozen and unchanged.

## Setup

- Project root on server: `/path/to/mcr2diff_project`
- Local scripts: `scripts/places365_official_sit/`
- Dataset: Places365 train, cached as SD-VAE latents with random horizontal
  flip behavior approximated by the hflip latent cache.
- Training initialization:
  `/path/to/mcr2diff_project/pretrained/disploss_checkpoints/sit_b2_disploss.pt`
- Model: `SiT-B/2`, latent input `4 x 32 x 32`, 365 classes.
- Fine-tuning length: `70440` optimizer steps, corresponding to 10 official
  random-hflip epochs in expectation.
- Effective batch size: `256` (`micro_batch_size=8`, `grad_accum_steps=32`).
- Learning rate: `2e-5`.
- EMA decay: `0.9999`.
- Evaluation reference:
  `/path/to/mcr2diff_project/data/adm/places365_val256_adm_reference.npz`
- Sampling/evaluation:
  - `50000` samples for main metrics.
  - CFG scale `1.5`.
  - Heun sampler, `250` steps.
  - Forward-time ODE / official-time setting.
  - `cfg_channels=3`.
  - ADM TensorFlow Inception graph:
    `/path/to/mcr2diff_project/data/adm/classify_image_graph_def.pb`

Important: Places365 samples must be evaluated against the Places365 validation
ADM reference, not ImageNet ADM statistics.

## Losses

### Baseline

```text
L = MSE(v_pred, v_target)
```

### Disperse / D&D

Current Places365 branch uses:

```text
lambda = 0.25
feature_layer = 2
pool_mode = flatten
```

Loss:

```text
L = MSE + lambda * L_disp
L_disp = log mean_ij exp(-||z_i - z_j||^2 / d)
```

Since `L_disp` is negative during training, this term encourages feature
dispersion.

### MCRR

Current MCRR implementation uses pooled hidden features:

```text
feature_layer = 2
pool_mode = avg
eps = 0.5
ema_beta = 0.99
normalize = true
```

Loss:

```text
L = MSE - lambda * R(Z)
```

where `R(Z)` is the EMA coding-rate estimate from the MCRR loss implementation.
`pool_mode=avg` is used because flattened SiT-B/2 features would require an
infeasible `196608 x 196608` Gram matrix.

## Main 50K Results

All rows below use 50K generated samples and the Places365 validation ADM
reference.

| Method | Lambda | FID ↓ | sFID ↓ | IS ↑ | Notes |
|---|---:|---:|---:|---:|---|
| Baseline | - | 8.4262 | 10.2057 | 14.3185 | Main no-regularizer baseline |
| Disperse | 0.25 | 8.5815 | 10.2535 | 14.2128 | Worse than baseline under current hyperparameters |
| MCRR | 0.01 | **8.4094** | **10.0947** | 14.2914 | Best FID/sFID among current 50K runs, but margin is small |

Relative to baseline:

| Method | Delta FID ↓ | Delta sFID ↓ | Delta IS ↑ | Interpretation |
|---|---:|---:|---:|---|
| Disperse 0.25 | +0.1553 | +0.0478 | -0.1057 | Degrades quality |
| MCRR 0.01 | -0.0168 | -0.1110 | -0.0271 | Roughly tied with baseline, slightly better FID/sFID |

Main conclusion:

```text
On Places365 latent fine-tuning, MCRR with lambda=0.01 preserves sample quality
and slightly improves FID/sFID over the baseline, while Disperse with
lambda=0.25 does not improve quality under the current setup.
```

The MCRR improvement is small. It should be described as "slightly better" or
"roughly tied but not harmful", not as a large or clearly significant gain.

## MCRR Lambda Sweep Observations

### Lambda 0.003

Training completed stably, but the regularizer was too weak.

Final training log near 70400 steps:

```text
loss ~= 0.795
diff ~= 0.810
disp ~= -4.936
rate ~= 4.936
lambda * disp ~= -0.0148
```

Interpretation:

```text
The MCRR contribution is only about 1.8% of the diffusion loss, so this setting
is too weak to serve as the main MCRR comparison.
```

### Lambda 0.01

This is the best current MCRR setting.

Observed during training:

```text
30K-step check: rate grew from about 3 to about 14
full run: final rate around 47
```

At `rate ~= 47`, the regularizer contribution is approximately:

```text
0.01 * (-47) = -0.47
```

This is strong enough to affect training, but the final 50K FID remains slightly
better than baseline.

### Lambda 0.03

This is an over-regularization setting.

Training behavior already looked risky:

```text
Around step 44000:
diff ~= 0.812
disp ~= -63.9
rate ~= 63.9
lambda * disp ~= -1.92
loss became negative
```

The regularizer dominated the diffusion objective.

10K-sample FID curve for `lambda=0.03`:

| Step | FID ↓ | sFID ↓ | IS ↑ |
|---:|---:|---:|---:|
| 10000 | 50.2638 | 34.4565 | 10.5514 |
| 20000 | 24.3645 | 26.3285 | 10.9568 |
| 30000 | 16.4806 | 25.1807 | 11.8571 |
| 40000 | 13.4780 | 24.6482 | 12.8040 |
| 50000 | 12.3986 | 24.5658 | 13.3901 |
| 60000 | 11.8169 | 24.5409 | 13.7435 |
| 70000 | 11.4321 | 24.5166 | 14.0440 |
| 70440 final | 11.4326 | 24.5151 | 14.0690 |

Interpretation:

```text
Although FID improves over training within the lambda=0.03 run, the final FID
and especially sFID are much worse than the baseline/MCRR-0.01 runs. This
confirms that lambda=0.03 is too strong and should be treated as an
over-regularization ablation.
```

### Lambda 0.05

Scripts were prepared for this setting, but based on `lambda=0.03`, this is
expected to be even more aggressive. It should only be used as a failure-boundary
probe, not as a likely main result.

## Current Interpretation

1. Baseline fine-tuning is already strong on Places365:

```text
FID 8.4262, sFID 10.2057, IS 14.3185
```

2. Disperse with the current `lambda=0.25, feature_layer=2, pool_mode=flatten`
   worsens all three metrics relative to baseline.

3. MCRR has a narrow useful range:

```text
lambda=0.003: stable but too weak
lambda=0.01: best current tradeoff
lambda=0.03: too strong, over-regularizes
```

4. The best MCRR result is small but consistent in FID/sFID:

```text
MCRR 0.01: FID 8.4094 vs baseline 8.4262
MCRR 0.01: sFID 10.0947 vs baseline 10.2057
```

5. MCRR rate is not directly comparable across early smoke tests and long runs.
   Short runs underestimate its eventual strength because the coding-rate term
   can grow substantially later in training.

## Recommended Wording

Suggested concise result statement:

```text
On Places365 latent fine-tuning from the official SiT/DispLoss checkpoint,
MCRR regularization with lambda=0.01 slightly improves FID/sFID over the
no-regularizer baseline while preserving image quality. Disperse with the
current lambda=0.25 setting degrades FID. Stronger MCRR regularization
(lambda=0.03) over-regularizes the model, producing much worse FID/sFID despite
continued improvement over training steps.
```

Suggested cautious wording for the MCRR improvement:

```text
The MCRR gain is modest and should be interpreted as a small improvement or
quality-preserving regularization effect rather than a large performance jump.
```

## Server Artifacts To Download

Please download the following artifacts from the server to keep a local,
auditable record.

### Main 50K metric JSONs

```text
/path/to/mcr2diff_project/results/eval_places365_sitB2_ft_from_disploss_10ep/samples_places365_sitB2_ft_from_disploss_10ep_cfg15_50k.places365_val_adm_metrics.json

/path/to/mcr2diff_project/results/eval_places365_sitB2_ft_disperse_lam025_layer2_10ep/samples_places365_sitB2_ft_disperse_lam025_layer2_10ep_cfg15_50k.places365_val_adm_metrics.json

/path/to/mcr2diff_project/results/eval_places365_sitB2_ft_mcrr_lam001_layer2_10ep/samples_places365_sitB2_ft_mcrr_lam001_layer2_10ep_cfg15_50k.places365_val_adm_metrics.json
```

### MCRR lambda=0.03 FID curve files

```text
/path/to/mcr2diff_project/results/places365_fid_curve_mcrr_lam003_adm/fid_curve.csv
/path/to/mcr2diff_project/results/places365_fid_curve_mcrr_lam003_adm/fid_curve.json
/path/to/mcr2diff_project/results/places365_fid_curve_mcrr_lam003_adm/fid_curve.png
/path/to/mcr2diff_project/results/places365_fid_curve_mcrr_lam003_adm/fid_curve.svg
```

If the earlier baseline/disperse/MCRR-0.01 FID curve job was also run, download:

```text
/path/to/mcr2diff_project/results/places365_fid_curve_adm/fid_curve.csv
/path/to/mcr2diff_project/results/places365_fid_curve_adm/fid_curve.json
/path/to/mcr2diff_project/results/places365_fid_curve_adm/fid_curve.png
/path/to/mcr2diff_project/results/places365_fid_curve_adm/fid_curve.svg
```

### Training logs

Download the Slurm `.out` logs for these runs:

```text
baseline 10ep
disperse lambda=0.25 10ep
mcrr lambda=0.003 10ep
mcrr lambda=0.01 30k check
mcrr lambda=0.01 10ep
mcrr lambda=0.03 10ep
```

The exact filenames are Slurm job IDs such as `<jobid>.out`. On the server,
they can be located with commands like:

```bash
cd /path/to/mcr2diff_project
grep -l "places365_sitB2_ft_from_disploss_10ep_cached_hflip" *.out
grep -l "places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip" *.out
grep -l "places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip" *.out
grep -l "places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip" *.out
```

These logs are useful for recording final `diff`, `disp`, `rate`, and whether
the regularizer dominated the objective.

### Optional qualitative evidence

If disk transfer is manageable, download small sample grids rather than all
50K samples. Useful grids:

```text
baseline final samples
disperse lambda=0.25 final samples
mcrr lambda=0.01 final samples
mcrr lambda=0.03 final samples
```

The full sample directories are large; keeping metric JSONs plus a few grids is
usually enough for documentation.

## Open Follow-Ups

- Run a second 50K sampling seed for baseline and MCRR `lambda=0.01` if stronger
  statistical confidence is needed. The current FID difference is small.
- If Disperse remains important, tune its lambda instead of using only `0.25`.
- If MCRR is developed further, consider a schedule or cap for the coding-rate
  contribution to prevent the `lambda=0.03` failure mode.
