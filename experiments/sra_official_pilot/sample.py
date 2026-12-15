"""Sample native four-channel official SRA models with the existing ODE/VAE path.

The trained backbone uses project noise-to-data time r. Only the training loss
sees sigma=1-r; sampling therefore uses r directly and never negates velocity.
No upstream sampler/evaluator file is modified.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def build_model(config, device):
    """Keep native official parameter names, including ap_head, for strict load."""
    from experiments.sra_official_pilot.core import make_model

    model = config['model']
    expected = dict(input_size=32, in_channels=4, patch_size=2, hidden_size=768,
                    depth=12, num_heads=12, num_classes=365, class_dropout_prob=.1)
    for name, value in expected.items():
        if model.get(name, value) != value:
            raise ValueError('Unexpected sampling model setting: '+name)
    if model.get('name') != 'SiT-B/2':
        raise ValueError('This entrypoint only samples the fixed official SiT-B/2')
    # The historical YAML says learn_sigma=true. It describes the old 8-channel
    # project model; this explicit constructor always makes native output4.
    return make_model(device, hidden=768, size=32, classes=365, heads=12, depth=12)


@torch.no_grad()
def model_velocity(model, x, t_float, labels, num_classes, cfg_scale,
                   time_scale, time_max, cfg_channels):
    """Same first-N-channel guidance as the legacy sampler, native official API."""
    if time_scale != 1. or time_max is not None:
        raise ValueError('Official pilot sampling requires unit, unclamped r time')
    if torch.is_tensor(t_float):
        t = t_float.to(device=x.device, dtype=torch.float32).expand(len(x))
    else:
        t = torch.full((len(x),), float(t_float), device=x.device, dtype=torch.float32)

    def predict(xx, tt, yy):
        result = model(xx, tt, yy, ad=3)[0]
        if result.shape != xx.shape:
            raise ValueError('Official velocity output must have four latent channels')
        return result

    if cfg_scale == 1.:
        return predict(x, t, labels)
    uncond = torch.full_like(labels, num_classes)
    pred = predict(torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, uncond]))
    cond, null = pred.chunk(2)
    if cfg_channels is not None and 0 < cfg_channels < cond.shape[1]:
        guided = cond.clone()
        guided[:, :cfg_channels] = (null[:, :cfg_channels]
            + cfg_scale*(cond[:, :cfg_channels]-null[:, :cfg_channels]))
        return guided
    return null+cfg_scale*(cond-null)


def main():
    from scripts.disploss_paper_repro import sample_adm_npz as legacy

    if not any(arg in ('--help', '-h') for arg in sys.argv[1:]):
        required = ('--official_time', '--forward_time', '--strict')
        if any(arg not in sys.argv[1:] for arg in required):
            raise ValueError('Pass --official_time --forward_time --strict explicitly')
        if '--force' in sys.argv[1:]:
            raise ValueError('Use a fresh attempt directory; this pilot never deletes samples')
    legacy.build_model = build_model
    legacy.model_velocity = model_velocity
    legacy.main()


if __name__ == '__main__':
    main()
