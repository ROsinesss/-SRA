from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from scripts.places365_official_sit.analyze_places365_theory_diagnostics import (
    VelocityAccumulator,
    coding_rate_decomposition,
    compute_feature_metrics,
    evaluate_velocity,
    extract_unconditional_features_and_radial_stats,
    finalize_flat_moments,
    make_matched_noise,
    model_identity,
    sampled_flat_uniformity,
)


class _TinyInputEmbedder(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(2).transpose(1, 2)


class _TinyTimeEmbedder(nn.Module):
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros((t.shape[0], 1), device=t.device)


class _TinyLabelEmbedder(nn.Module):
    def forward(self, labels: torch.Tensor, train: bool) -> torch.Tensor:
        return torch.zeros((labels.shape[0], 1), device=labels.device)


class _TinyBlock(nn.Module):
    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return x + condition[:, None, :]


class _TinyTheoryModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 1
        self.x_embedder = _TinyInputEmbedder()
        self.t_embedder = _TinyTimeEmbedder()
        self.y_embedder = _TinyLabelEmbedder()
        self.blocks = nn.ModuleList([_TinyBlock()])
        self.register_buffer("pos_embed", torch.zeros(1, 4, 1))

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        return_features: bool = False,
    ) -> tuple[torch.Tensor, None]:
        del t, y, return_features
        return x, None


class Places365TheoryDiagnosticsTests(unittest.TestCase):
    def test_model_identity_preserves_training_repeat(self) -> None:
        self.assertEqual(model_identity("baseline_original"), ("baseline", "original"))
        self.assertEqual(
            model_identity("disperse_original"),
            ("disperse_lambda_0.25", "original"),
        )
        self.assertEqual(
            model_identity("mcrr001_seed1"),
            ("mcrr_lambda_0.01", "seed1"),
        )
        self.assertEqual(
            model_identity("mcrr003_seed2"),
            ("mcrr_lambda_0.03", "seed2"),
        )

    def test_coding_rate_is_scale_invariant_after_row_normalization(self) -> None:
        generator = torch.Generator().manual_seed(7)
        features = torch.randn(24, 8, generator=generator)
        labels = torch.arange(4).repeat_interleave(6)
        base = coding_rate_decomposition(features, labels, eps=0.5, num_classes=4)
        scaled = coding_rate_decomposition(
            features * 11.0, labels, eps=0.5, num_classes=4
        )
        for key in (
            "coding_rate_total",
            "coding_rate_conditional",
            "coding_rate_reduction",
            "coding_rate_reduction_fraction",
        ):
            self.assertAlmostEqual(base[key], scaled[key], places=5, msg=key)

    def test_feature_metrics_separate_raw_scale_from_normalized_geometry(self) -> None:
        generator = torch.Generator().manual_seed(11)
        features = torch.randn(40, 10, generator=generator)
        labels = np.repeat(np.arange(4), 10).astype(np.int64)
        base = compute_feature_metrics(
            features, labels, eps=0.5, num_classes=4, device=torch.device("cpu")
        )
        scaled = compute_feature_metrics(
            features * 3.0,
            labels,
            eps=0.5,
            num_classes=4,
            device=torch.device("cpu"),
        )
        self.assertAlmostEqual(scaled["total_scatter"] / base["total_scatter"], 9.0, places=4)
        self.assertAlmostEqual(base["raw_erank"], scaled["raw_erank"], places=4)
        self.assertAlmostEqual(
            base["normalized_erank"], scaled["normalized_erank"], places=4
        )
        self.assertAlmostEqual(
            base["coding_rate_total"], scaled["coding_rate_total"], places=4
        )

    def test_flat_moment_pairwise_distance_matches_direct_computation(self) -> None:
        generator = torch.Generator().manual_seed(19)
        tokens = torch.randn(7, 3, 5, generator=generator)
        flat = tokens.flatten(start_dim=1).double()
        moments = finalize_flat_moments(
            n=flat.shape[0],
            flat_dim=flat.shape[1],
            flat_sum=flat.sum(dim=0),
            squared_norm_sum=float(flat.square().sum().item()),
            norm_sum=float(flat.norm(dim=1).sum().item()),
        )
        direct = torch.pdist(flat).square().mean().item()
        self.assertAlmostEqual(moments["flatten_pairwise_sqdist"], direct, places=10)
        self.assertAlmostEqual(
            moments["flatten_pairwise_sqdist_per_dim"], direct / flat.shape[1], places=10
        )

    def test_sampled_dd_uniformity_responds_to_raw_scale(self) -> None:
        generator = torch.Generator().manual_seed(23)
        tokens = torch.randn(12, 4, 6, generator=generator)
        base = sampled_flat_uniformity(tokens, torch.device("cpu"))
        scaled = sampled_flat_uniformity(tokens * 2.0, torch.device("cpu"))
        self.assertLess(
            scaled["flatten_uniformity_sample"], base["flatten_uniformity_sample"]
        )
        self.assertAlmostEqual(
            scaled["flatten_sample_pairwise_sqdist_per_dim_mean"]
            / base["flatten_sample_pairwise_sqdist_per_dim_mean"],
            4.0,
            places=5,
        )

    def test_velocity_accumulator_exact_match(self) -> None:
        target = torch.tensor([[[[1.0, -2.0]]], [[[3.0, 4.0]]]])
        accumulator = VelocityAccumulator()
        accumulator.update(target.clone(), target)
        metrics = accumulator.finalize()
        self.assertEqual(metrics["num_samples"], 2)
        self.assertEqual(metrics["mse"], 0.0)
        self.assertEqual(metrics["normalized_mse"], 0.0)
        self.assertAlmostEqual(metrics["global_cosine"], 1.0, places=7)
        self.assertAlmostEqual(metrics["sample_cosine_mean"], 1.0, places=7)

    def test_tiny_end_to_end_feature_and_velocity_path(self) -> None:
        model = _TinyTheoryModel().eval()
        args = SimpleNamespace(
            layer=0,
            batch_size=2,
            num_classes=3,
            amp_dtype="none",
        )
        x1 = torch.arange(20, dtype=torch.float32).reshape(5, 1, 2, 2) / 10.0
        x0 = make_matched_noise(x1, batch_size=2, seed=31, device=torch.device("cpu"))
        features, radial = extract_unconditional_features_and_radial_stats(
            model=model,
            x1_cpu=x1,
            x0_cpu=x0,
            t_value=0.5,
            pair_indices=np.asarray([0, 3], dtype=np.int64),
            args=args,
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(features.shape), (5, 1))
        self.assertEqual(radial["flatten_uniformity_sample_size"], 2)
        self.assertGreaterEqual(radial["flatten_pairwise_sqdist_per_dim"], 0.0)

        labels = np.asarray([0, 1, 2, 0, 1], dtype=np.int64)
        velocity = evaluate_velocity(
            model=model,
            x1_cpu=x1,
            x0_cpu=x0,
            labels_np=labels,
            test_indices=np.asarray([1, 4], dtype=np.int64),
            t_value=0.5,
            args=args,
            device=torch.device("cpu"),
        )
        self.assertEqual(velocity["conditional"]["num_samples"], 2)
        self.assertEqual(velocity["unconditional"]["num_samples"], 2)
        self.assertTrue(math.isfinite(velocity["conditional"]["normalized_mse"]))

    def test_single_gpu_wrapper_covers_all_required_checkpoints(self) -> None:
        root = Path(__file__).resolve().parents[1]
        script = (
            root
            / "scripts"
            / "places365_official_sit"
            / "slurm_analyze_places365_theory_diagnostics_singlejob_1gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:a100-sxm4-40gb:1", script)
        self.assertNotIn("#SBATCH --array", script)
        self.assertIn('PRECHECK_ONLY="${PRECHECK_ONLY:-0}"', script)
        self.assertIn('TIMESTEPS="${TIMESTEPS:-0.25,0.5,0.75,0.999}"', script)
        self.assertIn('sha256sum "${ARCHIVE}"', script)
        expected = [
            "baseline_original",
            "disperse_original",
            "mcrr001_original",
            "mcrr003_original",
            "baseline_seed1",
            "mcrr001_seed1",
            "mcrr003_seed1",
            "baseline_seed2",
            "mcrr001_seed2",
            "mcrr003_seed2",
        ]
        for label in expected:
            self.assertEqual(script.count(f'"{label}='), 1, label)


if __name__ == "__main__":
    unittest.main()
