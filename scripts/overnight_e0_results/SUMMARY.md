# Overnight Experiments Summary  (2026-04-19 18:12)

## Phase 0.4 + 0.5  FID sanity & SiT CFG ablation (CIFAR-10, 10000 samples)

| Model | epoch | sampler | cfg | FID | IS |
|---|---|---|---|---|---|
| DiT-base | 0499 | ddim-50 | 1.0 | 19.62 | 7.61±0.21 |
| DiT-base-ep299 | 0299 | ddim-50 | 1.0 | 22.39 | 7.38±0.18 |
| DiT-mcr2 | 0299 | ddim-50 | 1.0 | 28.02 | 7.01±0.20 |
| SiT-base | 0299 | heun-100 | 1.0 | 19.25 | 7.50±0.13 |
| SiT-mcr2 | 0299 | heun-100 | 1.0 | 19.80 | 7.51±0.17 |
| SiT-base-cfg2 | 0299 | heun-100 | 2.0 | 11.45 | 8.85±0.24 |
| SiT-mcr2-cfg2 | 0299 | heun-100 | 2.0 | 11.78 | 8.70±0.23 |
| SiT-base-cfg4 | 0299 | heun-100 | 4.0 | 22.35 | 8.93±0.23 |
| SiT-mcr2-cfg4 | 0299 | heun-100 | 4.0 | 22.77 | 8.91±0.21 |
| UNet-base | 0299 | ddim-50 | 1.0 | 11.72 | 8.36±0.21 |
| UNet-mcr2 | 0299 | ddim-50 | 1.0 | 16.12 | 7.86±0.25 |

**Fair DiT comparison @ epoch 299**: base = 22.39, mcr² = 28.02, ΔFID = **+5.63**

### SiT CFG sweep (cfg=1, 2, 4)
| cfg | SiT-base FID | SiT-mcr² FID | ΔFID |
|---|---|---|---|
| 1.0 | 19.25 | 19.80 | +0.55 |
| 2.0 | 11.45 | 11.78 | +0.32 |
| 4.0 | 22.35 | 22.77 | +0.42 |

## E0.1  Cross-timestep subspace overlap (off-diagonal mean)
Lower = more superposition (different timesteps use different subspaces).

| Arch | Setting | mean overlap | min |
|---|---|---|---|
| DiT | baseline | 0.649 | 0.305 |
| DiT | mcr2 | 0.072 | 0.003 |
| SiT | baseline | 0.618 | 0.284 |
| SiT | mcr2 | 0.150 | 0.022 |
| UNet | baseline | 0.617 | 0.385 |
| UNet | mcr2 | 0.173 | 0.042 |

## E0.2  erank vs N (plateau ⇒ real signal, not noise floor)

erank @ t=500, varying sample size:

| Arch | Setting | N=256 | N=512 | N=1024 | N=2048 | N=4096 |
|---|---|---|---|---|---|---|
| DiT | baseline | 50.8±0.5 | 57.1±0.6 | 59.3±0.3 | 60.9±0.2 | 61.3±0.0 |
| DiT | mcr2 | 161.4±0.4 | 194.2±0.3 | 204.9±0.2 | 209.5±0.1 | 211.8±0.0 |
| SiT | baseline | 47.1±0.5 | 54.5±0.3 | 57.5±0.2 | 58.6±0.2 | 59.3±0.0 |
| SiT | mcr2 | 171.0±0.5 | 211.1±0.3 | 224.1±0.2 | 229.8±0.2 | 232.4±0.0 |
| UNet | baseline | 31.6±0.6 | 33.6±0.3 | 34.6±0.2 | 34.9±0.1 | 35.1±0.0 |
| UNet | mcr2 | 135.7±0.3 | 150.7±0.2 | 156.6±0.2 | 159.3±0.1 | 160.6±0.0 |

## E0.3  base ↔ mcr² principal angles + sigma-gap

Median principal angle (deg) between top-30 SVD subspaces of base vs mcr².
**Large angle (>30°) ⇒ genuine basis migration.**
**Small angle + low sigma-gap@K ⇒ ill-conditioning artifact.**

| Arch | t=0 | t=50 | t=100 | t=250 | t=500 | t=750 | t=999 |
|---|---|---|---|---|---|---|---|
| DiT | 68.3° | 76.2° | 76.1° | 78.4° | 78.3° | 79.0° | 81.7° |
| SiT | 64.5° | 71.4° | 73.7° | 72.8° | 73.3° | 79.3° | 79.0° |
| UNet | 73.5° | 73.3° | 72.7° | 73.0° | 73.1° | 73.0° | 73.0° |

sigma-gap σ_K/σ_{K+1} at K=30 (small ⇒ rank-30 cutoff is ill-defined):

| Arch | Setting | t=50 | t=500 | t=999 |
|---|---|---|---|---|
| DiT | baseline | 1.018 | 1.025 | 1.069 |
| DiT | mcr2 | 1.019 | 1.012 | 1.005 |
| SiT | baseline | 1.059 | 1.107 | 1.038 |
| SiT | mcr2 | 1.017 | 1.015 | 1.027 |
| UNet | baseline | 1.015 | 1.059 | 1.037 |
| UNet | mcr2 | 1.017 | 1.011 | 1.009 |

---
**Figures:**
- 
- 
- 

**Raw JSON:** ,  
