from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.places365_official_sit.analyze_places365_coding_rate_permutation import (
    balanced_conditional_rates,
    balanced_true_groups,
    coding_rate_permutation_audit,
    make_balanced_permutation_groups,
    noise_seed_map,
)
from scripts.places365_official_sit.analyze_places365_theory_diagnostics import (
    coding_rate_decomposition,
)


class Places365CodingRatePermutationTests(unittest.TestCase):
    def test_noise_seed_map_preserves_the_previous_positive_time_sequence(self) -> None:
        mapping = noise_seed_map([0.0, 0.25, 0.5, 0.75, 0.999], 1234, 4321)
        self.assertEqual(
            dict(mapping),
            {
                "0": 4321,
                "0.25": 1234,
                "0.5": 1235,
                "0.75": 1236,
                "0.999": 1237,
            },
        )

    def test_balanced_groups_preserve_every_sample_and_group_size(self) -> None:
        labels = np.asarray([2, 0, 1, 2, 1, 0, 0, 2, 1, 1, 0, 2])
        class_ids, true_groups = balanced_true_groups(labels)
        self.assertEqual(class_ids.tolist(), [0, 1, 2])
        self.assertEqual(true_groups.shape, (3, 4))
        for class_index, class_id in enumerate(class_ids):
            self.assertTrue(np.all(labels[true_groups[class_index]] == class_id))

        permutations = make_balanced_permutation_groups(12, 3, 4, 7, seed=19)
        self.assertEqual(permutations.shape, (7, 3, 4))
        for partition in permutations:
            self.assertEqual(np.sort(partition.reshape(-1)).tolist(), list(range(12)))

        repeated = make_balanced_permutation_groups(12, 3, 4, 7, seed=19)
        self.assertTrue(np.array_equal(permutations, repeated))

    def test_vectorized_true_conditional_rate_matches_reference(self) -> None:
        generator = torch.Generator().manual_seed(23)
        features = torch.randn(24, 8, generator=generator)
        labels = np.repeat(np.arange(4), 6).astype(np.int64)
        _, true_groups = balanced_true_groups(labels)
        normalized = F.normalize(features, p=2, dim=1)
        conditional = balanced_conditional_rates(
            normalized, true_groups, eps=0.5, permutation_batch_size=2
        )[0]
        reference = coding_rate_decomposition(
            features,
            torch.from_numpy(labels),
            eps=0.5,
            num_classes=4,
        )
        self.assertAlmostEqual(
            conditional, reference["coding_rate_conditional"], places=5
        )

    def test_clustered_true_labels_exceed_balanced_permutation_baseline(self) -> None:
        generator = torch.Generator().manual_seed(29)
        num_classes = 4
        samples_per_class = 12
        feature_dim = 10
        centers = torch.eye(feature_dim)[:num_classes] * 4.0
        features = torch.cat(
            [
                centers[class_id].repeat(samples_per_class, 1)
                + 0.05
                * torch.randn(samples_per_class, feature_dim, generator=generator)
                for class_id in range(num_classes)
            ],
            dim=0,
        )
        labels = np.repeat(np.arange(num_classes), samples_per_class).astype(np.int64)
        _, true_groups = balanced_true_groups(labels)
        permutations = make_balanced_permutation_groups(
            len(labels), num_classes, samples_per_class, 20, seed=31
        )
        audit = coding_rate_permutation_audit(
            features,
            true_groups,
            permutations,
            eps=0.5,
            permutation_batch_size=4,
            device=torch.device("cpu"),
        )
        self.assertGreater(audit["excess_rate_reduction"], 0.0)
        self.assertLess(
            audit["true_conditional_rate"],
            audit["permuted_conditional_rate_mean"],
        )
        self.assertEqual(audit["num_permutations"], 20)
        self.assertGreaterEqual(audit["empirical_upper_tail_p"], 1.0 / 21.0)

    def test_audit_is_invariant_to_global_feature_scale(self) -> None:
        generator = torch.Generator().manual_seed(37)
        features = torch.randn(30, 7, generator=generator)
        labels = np.repeat(np.arange(5), 6).astype(np.int64)
        _, true_groups = balanced_true_groups(labels)
        permutations = make_balanced_permutation_groups(30, 5, 6, 6, seed=41)
        base = coding_rate_permutation_audit(
            features,
            true_groups,
            permutations,
            eps=0.5,
            permutation_batch_size=3,
            device=torch.device("cpu"),
        )
        scaled = coding_rate_permutation_audit(
            features * 13.0,
            true_groups,
            permutations,
            eps=0.5,
            permutation_batch_size=3,
            device=torch.device("cpu"),
        )
        for metric in (
            "coding_rate_total",
            "true_conditional_rate",
            "true_rate_reduction",
            "permuted_rate_reduction_mean",
            "excess_rate_reduction",
        ):
            self.assertAlmostEqual(base[metric], scaled[metric], places=5, msg=metric)

    def test_slurm_wrapper_is_single_gpu_resumable_and_complete(self) -> None:
        root = Path(__file__).resolve().parents[1]
        script = (
            root
            / "scripts"
            / "places365_official_sit"
            / "slurm_analyze_places365_coding_rate_permutation_p0_singlejob_1gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:a100-sxm4-40gb:1", script)
        self.assertNotIn("#SBATCH --array", script)
        self.assertIn('TIMESTEPS="${TIMESTEPS:-0,0.25,0.5,0.75,0.999}"', script)
        self.assertIn('NUM_PERMUTATIONS="${NUM_PERMUTATIONS:-20}"', script)
        self.assertIn('PRECHECK_ONLY="${PRECHECK_ONLY:-0}"', script)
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
