from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts" / "places365_official_sit"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Places365SeededPlumbingTest(unittest.TestCase):
    def test_custom_experiment_checkpoint_discovery(self) -> None:
        module = load_module(
            "places365_fid_curve_test_module",
            SCRIPT_DIR / "evaluate_places365_fid_curve.py",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            exp_dir = project_root / "results" / "custom_seed1"
            ckpt_dir = exp_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            for step in (10000, 30000, 50000):
                (ckpt_dir / f"{step:07d}.pt").touch()
            (exp_dir / "checkpoint_final.pt").touch()

            assignments = module.parse_assignments(
                [f"custom_seed1={exp_dir}"],
                "--experiment",
            )
            points = module.discover_points(
                project_root=project_root,
                methods=["custom_seed1"],
                steps_arg="10000,30000,50000,final",
                final_step=70440,
                experiment_dirs=assignments,
            )

        self.assertEqual([point.step for point in points], [10000, 30000, 50000, 70440])
        self.assertTrue(points[-1].is_final)

    def test_seeded_shell_wrappers_expose_dry_run_and_seeds(self) -> None:
        expected = {
            "slurm_train_places365_seeded_10ep.sh": ('--seed "${SEED}"', "PYTHONHASHSEED"),
            "slurm_sample_places365_seeded_50k.sh": ('--seed "${SAMPLE_SEED}"', "TRAIN_SEED"),
            "slurm_eval_places365_seeded_trajectory.sh": ('--seed "${SAMPLE_SEED}"', "--experiment"),
            "slurm_analyze_places365_seeded_geometry.sh": ('--seed "${SELECT_SEED}"', "--noise_seed"),
            "slurm_eval_places365_seeded_adm.sh": ("SAMPLE_NPZ", "OUT_JSON"),
        }
        for filename, fragments in expected.items():
            text = (SCRIPT_DIR / filename).read_text(encoding="utf-8")
            self.assertTrue(text.startswith("#!/bin/bash"), filename)
            self.assertIn("set -euo pipefail", text, filename)
            self.assertIn("DRY_RUN", text, filename)
            for fragment in fragments:
                self.assertIn(fragment, text, filename)

        train_text = (SCRIPT_DIR / "slurm_train_places365_seeded_10ep.sh").read_text(encoding="utf-8")
        self.assertNotIn("--seed 0", train_text)

    def test_training_checkpoint_captures_resume_state(self) -> None:
        text = (SCRIPT_DIR / "train_places365_finetune_cached_latents.py").read_text(encoding="utf-8")
        for fragment in (
            "seed=args.seed",
            '"rng_state": capture_rng_state()',
            'checkpoint["sampler_state"] = sampler.state_dict()',
            "restore_rng_state(rng_state)",
            "sampler.load_state_dict(sampler_state)",
        ):
            self.assertIn(fragment, text)

    def test_collector_knows_all_six_new_runs(self) -> None:
        module = load_module(
            "places365_evidence_collector_test_module",
            SCRIPT_DIR / "collect_places365_evidence_pack.py",
        )
        run_ids = {run["run_id"] for run in module.SEEDED_RUNS}
        expected = {
            f"places365_main_{condition}_seed{seed}"
            for condition in ("baseline", "mcrr_lam001", "mcrr_lam003")
            for seed in (1, 2)
        }
        self.assertEqual(run_ids, expected)

    def test_final_submission_collector_validates_complete_metric_matrix(self) -> None:
        module = load_module(
            "places365_final_evidence_collector_test_module",
            SCRIPT_DIR / "collect_places365_final_submission_evidence.py",
        )
        self.assertEqual(len(module.RUNS), 10)
        self.assertEqual(
            sum(spec.role == "main" for spec in module.RUNS),
            9,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            pack_dir = project_root / "pack"
            for spec in module.RUNS:
                exp_dir = project_root / spec.exp_dir
                eval_dir = project_root / spec.eval_dir
                (exp_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                eval_dir.mkdir(parents=True, exist_ok=True)
                (exp_dir / "run_metadata.json").write_text("{}", encoding="utf-8")
                (exp_dir / "checkpoint_final.pt").touch()
                for step in module.KEY_STEPS[:-1]:
                    (exp_dir / "checkpoints" / f"{step:07d}.pt").touch()

                sample_path = eval_dir / spec.sample_name
                sample_path.touch()
                metric = {
                    "sample_npz": str(sample_path),
                    "ref_npz": str(
                        project_root / "data" / "adm" / module.EXPECTED_REF_NAME
                    ),
                    "inception_graph": str(
                        project_root / "data" / "adm" / module.EXPECTED_GRAPH_NAME
                    ),
                    "num_samples": module.EXPECTED_NUM_SAMPLES,
                    "fid": 8.5,
                    "sfid": 10.2,
                    "inception_score": 14.0,
                }
                (eval_dir / spec.metric_name).write_text(
                    json.dumps(metric), encoding="utf-8"
                )

            for shared_path in (
                project_root / "pretrained" / "disploss_checkpoints" / "sit_b2_disploss.pt",
                project_root / "data" / "adm" / module.EXPECTED_REF_NAME,
                project_root / "data" / "adm" / module.EXPECTED_GRAPH_NAME,
            ):
                shared_path.parent.mkdir(parents=True, exist_ok=True)
                shared_path.touch()
            cache_metadata = (
                project_root
                / "data"
                / "places365_train_latents_official_hflip"
                / "metadata.json"
            )
            cache_metadata.parent.mkdir(parents=True, exist_ok=True)
            cache_metadata.write_text("{}", encoding="utf-8")

            args = SimpleNamespace(
                project_root=project_root,
                hash_samples="none",
                allow_missing_samples=False,
            )
            metrics, artifacts, errors, warnings = module.collect_final_records(
                args, pack_dir
            )

        self.assertEqual(len(metrics), 10)
        self.assertFalse(errors)
        self.assertFalse(warnings)
        self.assertEqual(
            sum(row["role"] == "final_50k_sample_npz" for row in artifacts),
            10,
        )

    def test_submission_matrix_contains_six_training_calls(self) -> None:
        text = (SCRIPT_DIR / "submit_places365_main_multiseed.sh").read_text(encoding="utf-8")
        calls = [line for line in text.splitlines() if line.startswith("submit_run ")]
        self.assertEqual(len(calls), 6)
        self.assertIn('DRY_RUN="${DRY_RUN:-1}"', text)
        self.assertIn('SUBMIT_TRAIN="${SUBMIT_TRAIN:-1}"', text)
        self.assertIn('dependency_args=(--dependency="afterok:${train_job}")', text)
        self.assertIn('echo "${submitted%%;*}"', text)

    def test_web_form_array_script_maps_six_unique_runs(self) -> None:
        text = (SCRIPT_DIR / "slurm_train_places365_main_multiseed_array.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("#SBATCH --array=0-5%2", text)
        self.assertIn('TASK_ID="${SLURM_ARRAY_TASK_ID:-}"', text)
        for task_id in range(6):
            self.assertIn(f"  {task_id}) METHOD=", text)
        for condition in ("baseline", "mcrr_lam001", "mcrr_lam003"):
            for seed in (1, 2):
                self.assertIn(f"places365_main_{condition}_seed{seed}", text)
        self.assertIn('--seed "${SEED}"', text)
        self.assertIn('refusing to overwrite: ${OUT_DIR}', text)

    def test_final50k_eval_array_maps_six_runs_and_fixed_sampling_seed(self) -> None:
        text = (
            SCRIPT_DIR / "slurm_eval_places365_main_multiseed_final50k_array.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --array=0-5%2", text)
        self.assertIn('SAMPLE_SEED="${SAMPLE_SEED:-42}"', text)
        self.assertIn('NUM_SAMPLES="${NUM_SAMPLES:-50000}"', text)
        for task_id in range(6):
            self.assertIn(f"  {task_id}) TRAIN_SEED=", text)
        for condition in ("baseline", "mcrr_lam001", "mcrr_lam003"):
            for seed in (1, 2):
                self.assertIn(f"places365_main_{condition}_seed{seed}", text)
        self.assertIn("sample_official_sit_npz.py", text)
        self.assertIn("eval_adm_fid_official.py", text)
        self.assertIn('if [ -f "${SAMPLE_NPZ}" ]', text)
        self.assertIn('if [ -f "${OUT_JSON}" ]', text)

    def test_final50k_eval_single_job_serializes_six_runs_on_one_gpu(self) -> None:
        text = (
            SCRIPT_DIR
            / "slurm_eval_places365_main_multiseed_final50k_singlejob_1gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:a100-sxm4-40gb:1", text)
        self.assertNotIn("#SBATCH --array", text)
        self.assertIn("TASK_ORDER=(0 2 4 1 3 5)", text)
        self.assertIn('SAMPLE_SEED="${SAMPLE_SEED:-42}"', text)
        for condition in ("baseline", "mcrr_lam001", "mcrr_lam003"):
            for seed in (1, 2):
                self.assertEqual(
                    text.count(f'run_key="places365_main_{condition}_seed{seed}"'),
                    1,
                )
        self.assertIn("sample_official_sit_npz.py", text)
        self.assertIn("eval_adm_fid_official.py", text)
        self.assertIn('if [ -f "${sample_npz}" ]', text)
        self.assertIn('if [ -f "${out_json}" ]', text)
        self.assertIn('2>&1 | tee -a "${run_log}"', text)

    def test_extended_analysis_single_job_is_prechecked_and_resumable(self) -> None:
        text = (
            SCRIPT_DIR
            / "slurm_analyze_places365_main_multiseed_extended_singlejob_1gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:a100-sxm4-40gb:1", text)
        self.assertNotIn("#SBATCH --array", text)
        self.assertIn('PRECHECK_ONLY="${PRECHECK_ONLY:-0}"', text)
        self.assertIn('RUN_DEPTH="${RUN_DEPTH:-1}"', text)
        self.assertIn('RUN_MINIGRID="${RUN_MINIGRID:-1}"', text)
        self.assertIn('RUN_GEOMETRY_TRAJECTORY="${RUN_GEOMETRY_TRAJECTORY:-0}"', text)
        self.assertIn('RUN_FID_TRAJECTORY="${RUN_FID_TRAJECTORY:-0}"', text)
        self.assertIn('TRAJECTORY_STEPS="${TRAJECTORY_STEPS:-10000,30000,50000,70440}"', text)
        self.assertIn('FID_TRAJECTORY_STEPS="${FID_TRAJECTORY_STEPS:-10000,30000,50000,final}"', text)
        self.assertIn('local required_steps="${FINAL_STEP}"', text)
        self.assertIn('required_steps="${TRAJECTORY_STEPS}"', text)
        self.assertIn('if [ "${RUN_FID_TRAJECTORY}" = "1" ]; then', text)
        self.assertIn("required trajectory script not found", text)
        self.assertIn('do not replace a missing final checkpoint with step 70000', text)
        self.assertIn('final_depth "5,11" 16 30 "geometry_final_depth"', text)
        self.assertIn('minigrid_spc8_k10 "2" 8 10', text)
        self.assertIn('minigrid_spc32_k50 "2" 32 50', text)
        self.assertIn('run_geometry_trajectory "${run_key}"', text)
        self.assertIn('run_fid_trajectory "${run_key}"', text)
        self.assertIn("summarize_trajectory", text)
        for condition in ("baseline", "mcrr_lam001", "mcrr_lam003"):
            for seed in (1, 2):
                self.assertEqual(
                    text.count(f"places365_main_{condition}_seed{seed}"),
                    1,
                )

        geometry_text = (
            SCRIPT_DIR
            / "slurm_analyze_places365_main_multiseed_geometry_singlejob_1gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            '[ -s "${out_dir}/results.json" ] && [ -s "${out_dir}/summary.csv" ]',
            geometry_text,
        )
        self.assertIn("incomplete geometry output will be regenerated", geometry_text)


if __name__ == "__main__":
    unittest.main()
