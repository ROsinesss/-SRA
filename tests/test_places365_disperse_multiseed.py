from __future__ import annotations

import hashlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.places365_official_sit.collect_places365_disperse_multiseed_evidence import (
    RUN_KEYS,
    collect,
    validate_metadata,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts" / "places365_official_sit"


class Places365DisperseMultiseedTests(unittest.TestCase):
    def test_generic_seeded_trainer_supports_disperse(self) -> None:
        text = (SCRIPT_DIR / "slurm_train_places365_seeded_10ep.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('  disperse)', text)
        self.assertIn('RUN_KEY="places365_main_disperse_lam${lambda_tag}_seed${SEED}"', text)
        self.assertIn('--loss_type disperse', text)
        self.assertIn('--pool_mode flatten', text)
        self.assertNotIn('fail "METHOD must be baseline or mcrr"', text)

    def test_training_array_serializes_two_resumable_runs(self) -> None:
        text = (
            SCRIPT_DIR / "slurm_train_places365_disperse_multiseed_array.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --array=0-1%1", text)
        self.assertIn('0) SEED=1', text)
        self.assertIn('1) SEED=2', text)
        self.assertIn('METHOD="disperse"', text)
        self.assertIn('REG_LAMBDA="${REG_LAMBDA}"', text)
        self.assertIn('RESUME="$(find', text)
        self.assertIn('checkpoint_final.pt', text)

    def test_final50k_wrapper_uses_fixed_noise_and_both_runs(self) -> None:
        text = (
            SCRIPT_DIR
            / "slurm_eval_places365_disperse_multiseed_final50k_singlejob_1gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertNotIn("#SBATCH --array", text)
        self.assertIn('SAMPLE_SEED="${SAMPLE_SEED:-42}"', text)
        self.assertIn('NUM_SAMPLES="${NUM_SAMPLES:-50000}"', text)
        self.assertIn('for train_seed in 1 2', text)
        self.assertIn('places365_main_disperse_lam025_seed${train_seed}', text)
        self.assertIn('places365_val_adm_metrics.json', text)

    def test_handoff_wrapper_pairs_three_baseline_and_disperse_runs(self) -> None:
        text = (
            SCRIPT_DIR
            / "slurm_analyze_places365_disperse_multiseed_handoffs_singlejob_1gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertNotIn("#SBATCH --array", text)
        for label in (
            "baseline_original",
            "disperse_original",
            "baseline_seed1",
            "disperse_seed1",
            "baseline_seed2",
            "disperse_seed2",
        ):
            self.assertEqual(text.count(f'"{label}='), 1, label)
        for script in (
            "analyze_places365_theory_diagnostics.py",
            "analyze_places365_unconditional_classification.py",
            "analyze_places365_coding_rate_permutation.py",
        ):
            self.assertIn(script, text)
        self.assertNotIn("local -n", text)
        self.assertEqual(text.count('args+=(--checkpoint "${spec}")'), 3)
        self.assertIn('sha256sum "${ARCHIVE}"', text)

    def test_metadata_contract_rejects_wrong_training_seed(self) -> None:
        metadata = {
            "args": {
                "seed": 2,
                "max_steps": 70_440,
                "loss_type": "disperse",
                "reg_lambda": 0.25,
                "feature_layer": 2,
                "pool_mode": "flatten",
            }
        }
        with self.assertRaises(ValueError):
            validate_metadata(metadata, seed=1, path=Path("run_metadata.json"))

    def test_collector_builds_small_verified_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            results_root = project_root / "results"
            results_root.mkdir()

            for seed, run_key in enumerate(RUN_KEYS, start=1):
                exp_dir = results_root / run_key
                eval_dir = results_root / f"eval_{run_key}"
                exp_dir.mkdir()
                eval_dir.mkdir()
                metadata = {
                    "args": {
                        "seed": seed,
                        "max_steps": 70_440,
                        "loss_type": "disperse",
                        "reg_lambda": 0.25,
                        "feature_layer": 2,
                        "pool_mode": "flatten",
                    }
                }
                (exp_dir / "run_metadata.json").write_text(
                    json.dumps(metadata), encoding="utf-8"
                )
                (exp_dir / "checkpoint_final.pt").write_bytes(
                    f"checkpoint-{seed}".encode("ascii")
                )

                tag = f"{run_key}_cfg15_50k_sampseed42"
                (eval_dir / f"samples_{tag}.npz").write_bytes(b"sample")
                metrics = {
                    "num_samples": 50_000,
                    "fid": 8.5 + seed / 100,
                    "sfid": 10.2,
                    "inception_score": 14.1,
                }
                (eval_dir / f"samples_{tag}.places365_val_adm_metrics.json").write_text(
                    json.dumps(metrics), encoding="utf-8"
                )

            handoff = results_root / "places365_disperse_multiseed_handoffs.tar.gz"
            handoff.write_bytes(b"handoff archive fixture")
            handoff_hash = hashlib.sha256(handoff.read_bytes()).hexdigest()
            Path(f"{handoff}.sha256").write_text(
                f"{handoff_hash}  {handoff.name}\n", encoding="ascii"
            )

            args = SimpleNamespace(
                project_root=project_root,
                output_root=results_root,
                hash_checkpoints="sha256",
                hash_samples="none",
                allow_missing_samples=False,
            )
            archive_path, checksum_path, latest_path = collect(args)

            self.assertTrue(archive_path.is_file())
            self.assertTrue(checksum_path.is_file())
            self.assertTrue(latest_path.is_file())
            expected_hash = checksum_path.read_text(encoding="ascii").split()[0]
            self.assertEqual(
                expected_hash,
                hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            )
            with tarfile.open(archive_path, "r:gz") as archive:
                names = archive.getnames()
            self.assertTrue(any(name.endswith("/evidence.json") for name in names))
            self.assertFalse(any(name.endswith("checkpoint_final.pt") for name in names))
            self.assertFalse(any(name.endswith(".npz") for name in names))


if __name__ == "__main__":
    unittest.main()
