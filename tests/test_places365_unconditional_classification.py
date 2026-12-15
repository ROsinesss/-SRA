import types
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.places365_official_sit.analyze_places365_unconditional_classification import (
    compute_metrics,
    extract_unconditional_features,
    make_probe_split,
    model_identity,
)


class _RecordingLabelEmbedder(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.seen = []

    def forward(self, labels: torch.Tensor, train: bool):
        self.seen.append(labels.detach().cpu())
        return torch.zeros((labels.shape[0], self.hidden_size), device=labels.device)


class _TinyInputEmbedder(nn.Module):
    def forward(self, x: torch.Tensor):
        return x.flatten(2).transpose(1, 2)


class _TinyTimeEmbedder(nn.Module):
    def forward(self, t: torch.Tensor):
        return torch.zeros((t.shape[0], 1), device=t.device)


class _IdentityBlock(nn.Module):
    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        return x + condition[:, None, :]


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth = 1
        self.x_embedder = _TinyInputEmbedder()
        self.t_embedder = _TinyTimeEmbedder()
        self.y_embedder = _RecordingLabelEmbedder(hidden_size=1)
        self.blocks = nn.ModuleList([_IdentityBlock()])
        self.register_buffer("pos_embed", torch.zeros(1, 4, 1))


class Places365UnconditionalClassificationTests(unittest.TestCase):
    def test_checkpoint_identity_parser(self):
        self.assertEqual(model_identity("baseline_original"), ("baseline", "original"))
        self.assertEqual(
            model_identity("disperse_original"), ("disperse_lambda_0.25", "original")
        )
        self.assertEqual(
            model_identity("mcrr001_seed1"), ("mcrr_lambda_0.01", "seed1")
        )
        self.assertEqual(
            model_identity("mcrr003_seed2"), ("mcrr_lambda_0.03", "seed2")
        )
        with self.assertRaises(ValueError):
            model_identity("unknown_seed1")

    def test_feature_extraction_only_uses_null_label(self):
        model = _TinyModel().eval()
        args = types.SimpleNamespace(
            layer=0,
            noise_seed=123,
            batch_size=2,
            num_classes=3,
            amp_dtype="none",
        )
        x1 = torch.randn(5, 1, 2, 2)
        features = extract_unconditional_features(
            model, x1, t_value=0.5, t_index=0, args=args, device=torch.device("cpu")
        )
        self.assertEqual(tuple(features.shape), (5, 1))
        supplied_labels = torch.cat(model.y_embedder.seen)
        self.assertTrue(torch.equal(supplied_labels, torch.full((5,), 3)))

    def test_scatter_decomposition_and_probe(self):
        rng = np.random.default_rng(7)
        num_classes = 4
        samples_per_class = 20
        feature_dim = 8
        labels = np.repeat(np.arange(num_classes), samples_per_class).astype(np.int64)
        means = np.zeros((num_classes, feature_dim), dtype=np.float32)
        means[:, :num_classes] = np.eye(num_classes, dtype=np.float32) * 5.0
        features = means[labels] + rng.normal(
            0.0, 0.15, size=(len(labels), feature_dim)
        ).astype(np.float32)
        train_idx, test_idx = make_probe_split(labels, train_frac=0.75, seed=42)

        metrics = compute_metrics(
            torch.from_numpy(features),
            labels,
            train_idx,
            test_idx,
            alphas=[0.01],
            primary_alpha=0.01,
            num_classes=num_classes,
            device=torch.device("cpu"),
        )
        self.assertLess(metrics["scatter_decomposition_relative_error"], 1e-5)
        self.assertGreater(metrics["ridge_top1"], 0.95)
        self.assertGreater(metrics["ncc_top1"], 0.95)
        self.assertGreater(metrics["between_over_within"], 1.0)

    def test_crossmethod_wrapper_covers_matched_and_control_stages(self):
        root = Path(__file__).resolve().parents[1]
        script = (
            root
            / "scripts"
            / "places365_official_sit"
            / "slurm_analyze_places365_block2_unconditional_crossmethod_complete.sh"
        ).read_text(encoding="utf-8")
        for label in (
            "baseline_original",
            "disperse_original",
            "mcrr001_original",
            "mcrr003_original",
        ):
            self.assertEqual(script.count(f'"{label}='), 1)
        self.assertIn('"0.25,0.5,0.75,0.999" "${PRIMARY_NOISE_SEED}"', script)
        self.assertEqual(script.count('run_stage "t0_noise'), 2)
        self.assertIn('sha256sum "${ARCHIVE}"', script)


if __name__ == "__main__":
    unittest.main()
