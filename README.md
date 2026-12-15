# Hidden Geometry, Representation Alignment, and Self-Distillation in Flow Matching (SiT / DiT)

An empirical and mechanistic research codebase investigating **when and why auxiliary representation losses help Flow Matching image generation**, tracing a four-stage progression across Places365 (`SiT-B/2`) and CIFAR-10 (`SiT-S/2`):

> **Research Lineage**: This repository inherits from and extends our earlier exploration in [`ROsinesss/MCRR-AND-D-D-IN-DIT-SIT`](https://github.com/ROsinesss/MCRR-AND-D-D-IN-DIT-SIT) (initial MCR² and Dispersive Loss / D&D experiments on DiT & SiT), consolidating the codebase and expanding it through external DINOv2 alignment (REPA), ZCA feature whitening, and teacher-free self-distillation (SRA vs Top-64 Ridge Residual Soft Whitening).

1. **Stage 1 — Dispersive Loss (D&D) & Information-Theoretic MCR²**: Increasing intermediate feature dispersion / effective rank (`2-3x`) changes hidden geometry strongly, yet statistical dispersion losses alone do not improve—and can degrade—FID.
2. **Stage 2 — External Teacher Alignment (REPA / DINOv2)**: Aligning intermediate SiT features to a frozen visual encoder consistently reduces FID across multiple training seeds (`-0.848` mean ΔFID on Places365).
3. **Stage 3 — Feature Centering & ZCA Whitening**: Applying full centering and regularized ZCA whitening to DINOv2 teacher features further improves FID, sFID, and IS over raw REPA.
4. **Stage 4 — Teacher-Free Self-Distillation (SRA vs Top-64 Ridge Residual Soft Whitening)**: Removing external teachers via self-distillation, introducing Top-64 ridge-residual soft ZCA whitening (`OnlineResidual`) that stabilizes `Smooth-L1` self-distillation and matches cosine SRA closely on EMA weights, while transparently reporting raw-weight vs EMA comparisons.

---

## Research Progression & Key Findings

### Stage 1: Dispersive Regularization (MCR² & D&D) Changes Geometry Without Improving Quality

Starting from an ImageNet-pretrained `SiT-B/2` fine-tuned on Places365 (`70,440` steps, `3` training seeds, `50K` generated samples via Heun-250, CFG `1.5`):

| Condition | Seeds | FID ↓ | sFID ↓ | IS ↑ | Block-2 Eff. Rank |
| --- | :---: | ---: | ---: | ---: | ---: |
| `baseline` (Flow Matching only) | 3 | **8.399** | 10.205 | **14.303** | 164.7 |
| `MCR²` (`λ = 0.01`, coding-rate loss) | 3 | 8.450 | **10.109** | 14.253 | 342.2 |
| `MCR²` (`λ = 0.03`, strong) | 3 | 9.020 | 10.327 | 13.917 | 517.3 |
| `D&D` (`λ = 0.25`, pairwise dispersion) | 3 | 8.547 | 10.233 | 14.208 | 0.74x base (dist `3.91x`) |

- **Negative / Diagnostic Result**: Even though MCR² raises effective rank **2–3x** (`164.7 → 517.3`) and D&D pushes feature distances **3.91x**, neither improves generative quality.
- **Null-Hypothesis Audit**: Under label permutation on pure noise inputs, raw coding-rate gaps appeared large (`82.801`) but collapsed to **`-0.008`** after subtracting the permutation baseline; meanwhile, conditional velocity MSE shifted by **`< 0.2%`**. Optimizing statistical feature dispersion without directional supervision fails to benefit the downstream velocity field.

---

### Stage 2 & Stage 3: External Teacher (REPA / DINOv2) & Feature ZCA Whitening

- **REPA Positive Control (`Places365` paired subset, `1K` updates, `10K` samples, 3 seeds)**:
  Aligning noisy student `SiT` intermediate tokens to clean frozen **DINOv2 ViT-B/14** patch features lowered FID across all 3 seeds (`-0.946`, `-0.706`, `-0.890`; mean **ΔFID = `-0.848`**).
- **Centering + ZCA Whitening on Teacher Features (`scripts/places365_official_sit/whiten_full.py`)**:
  In the matched `h8` serial comparison (`baseline FID = 25.365`, `sFID = 26.146`):

| Teacher Target (`h8`) | FID ↓ | sFID ↓ | IS ↑ |
| --- | ---: | ---: | ---: |
| `REPA` (Raw DINOv2) | 22.626 | 27.742 | 9.937 |
| **`REPA + Full 768-dim Centering & ZCA Whitening`** | **21.909** | **27.008** | **9.995** |

---

### Stage 4: Self-Distillation — SRA vs Top-64 Ridge Residual Soft Whitening

To eliminate the external DINOv2 encoder, the student layer (`h2`) learns from an EMA self-teacher seeing a lower-noise version of the same image (`σ_t = clamp(σ_s - 0.2 U, 0, 1)`). We formulate a detached **Top-64 Ridge Residual Soft-ZCA target** ([`experiments/sra_residual_target/moments.py`](experiments/sra_residual_target/moments.py)):

1. Spatial-mean center shallow teacher features $C_s$ (`h2`) and deep teacher features $C_d$ (`h10`), maintaining global EMA second moments $\Sigma_{ss}, \Sigma_{sd}$.
2. Fit a ridge linear predictor $A = (\Sigma_{ss} + \lambda_{\mathrm{ridge}} I)^{-1}\Sigma_{sd}$ and extract the unexplained deep residual $R = C_d - C_s A$.
3. Apply symmetric **Top-64 soft ZCA whitening** and project back to full channels:
   $$W_{64} = V_{64}(\Lambda_{64} + \epsilon I)^{-1/2} V_{64}^{\top}, \qquad T = R W_{64}$$

#### Result A: Stabilizing `Smooth-L1` on `Places365` (`50K → 51K` fork, `10K` samples)
- Under naive `Smooth-L1` (`backbone/head LR = 2e-5`), raw `h7` SRA was unstable (**`14.025` raw FID**), whereas Top-64 residual soft whitening reduced raw FID to **`12.353`** (though both stayed behind `baseline 11.987`).
- With tuned projector LR (`head LR = 1e-4`, `backbone LR = 2e-5`, `λ = 0.2`):
  - `baseline`: `raw FID 11.987` / `EMA FID 11.395` (`IS 14.418 / 14.330`)
  - `Residual Top-64 + Smooth-L1`: `raw FID 11.957` / `EMA FID 11.367` (**`IS 14.424 / 14.372`**)
  - `SRA (raw h7 + cosine)`: **`raw FID 11.659` / `EMA FID 11.248`** (`IS 14.364 / 14.168`)

#### Result B: From-Scratch Training on `CIFAR-10` (`SiT-S/2`, 32×32 RGB, `20K` updates, `10K` samples)

| Weights | Method | Loss | FID ↓ | sFID ↓ | IS ↑ |
| --- | --- | --- | ---: | ---: | ---: |
| `raw` | `baseline` | FM only | 34.644 | 15.458 | 7.019 |
| `raw` | `Residual Top-64` | Smooth-L1 (`β=0.05`) | 34.453 (`-0.55%`) | 15.338 | 7.079 |
| `raw` | **`SRA` (self-teacher `h7`)** | **Cosine** | **32.828 (`-5.24%`)** | **15.202** | **7.228** |
| `EMA` | `baseline` | FM only | 29.812 | 13.931 | 7.244 |
| `EMA` | `Residual Top-64` | Smooth-L1 (`β=0.05`) | 28.881 (`-3.12%`) | 13.837 | **7.304** |
| `EMA` | **`SRA` (self-teacher `h7`)** | **Cosine** | **28.721 (`-3.66%`)** | **13.761** | 7.291 |

**Key Takeaway**: Residual soft ZCA whitening resolves `Smooth-L1` instability and matches cosine SRA closely under EMA evaluation (`28.881` vs `28.721`, with highest IS `7.304`), while cosine alignment to raw self-teacher features (`SRA`) achieves a stronger raw-weight FID (`32.828` vs `34.453`).

---

## Repository Structure

```text
.
├── losses/
│   ├── mcr2.py                        # MCR² (Maximal Coding Rate Reduction) auxiliary loss
│   ├── rate_reduction.py              # Coding-rate matrix computations & regularization
│   └── disploss.py                    # Dispersive Loss (D&D) implementation
├── models/
│   ├── dit.py                         # Diffusion Transformer / SiT architecture
│   └── unet.py                        # UNet baseline backbone
├── experiments/
│   ├── cifar10_sra_scratch20k/        # Final 20K CIFAR-10 scratch benchmark (baseline / SRA / Top-64)
│   ├── sra_residual_target/           # OnlineResidual (ridge residual + Top-64 soft ZCA) & clocks
│   ├── sra_residual_sl1_headlr_1k/    # Places365 51K Smooth-L1 + head LR ablation
│   └── ...                            # Mechanistic & diagnostic experiment suites
├── scripts/
│   ├── places365_official_sit/        # Places365 SiT-B/2, MCR², REPA/DINOv2, ZCA & permutation audits
│   └── cifar10_sra_scratch20k/        # CIFAR-10 data prep & training submission scripts
├── configs/                           # CIFAR-10, ImageNet, DiT/SiT YAML experiment configs
├── utils/                             # Metrics (effective rank, coding rate), logging, setup
├── tests/                             # Unit & isolation tests
├── docs/RESEARCH_SUMMARY_ZH.md        # Detailed chronological Chinese research synthesis
├── train.py / eval.py / eval_imagenet.py
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Train SiT with MCR² / Dispersive Loss on CIFAR-10 or ImageNet configs
python train.py --config configs/cifar10_sit_mcr2_L7_lam0003_300.yaml

# 2. Run CIFAR-10 from-scratch 20K comparison (baseline / sra / residual_top64)
python experiments/cifar10_sra_scratch20k/run.py --help
```

For full chronological experimental notes, mechanism audits, and negative-control tables, see [`docs/RESEARCH_SUMMARY_ZH.md`](docs/RESEARCH_SUMMARY_ZH.md).
