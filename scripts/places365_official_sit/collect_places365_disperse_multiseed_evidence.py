#!/usr/bin/env python3
"""Validate and package the two added Places365 D&D training repeats."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_NUM_SAMPLES = 50_000
RUN_KEYS = (
    "places365_main_disperse_lam025_seed1",
    "places365_main_disperse_lam025_seed2",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--hash-checkpoints", choices=("none", "sha256"), default="sha256"
    )
    parser.add_argument(
        "--hash-samples", choices=("none", "sha256"), default="none"
    )
    parser.add_argument("--allow-missing-samples", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def validate_metadata(metadata: dict, seed: int, path: Path) -> None:
    args = metadata.get("args")
    if not isinstance(args, dict):
        raise ValueError(f"missing args object: {path}")
    expected = {
        "seed": seed,
        "max_steps": 70_440,
        "loss_type": "disperse",
        "reg_lambda": 0.25,
        "feature_layer": 2,
        "pool_mode": "flatten",
    }
    for key, expected_value in expected.items():
        actual = args.get(key)
        if isinstance(expected_value, float):
            valid = isinstance(actual, (int, float)) and math.isclose(
                float(actual), expected_value, rel_tol=0.0, abs_tol=1e-12
            )
        else:
            valid = actual == expected_value
        if not valid:
            raise ValueError(
                f"metadata mismatch in {path}: {key}={actual!r}, "
                f"expected {expected_value!r}"
            )


def validate_metrics(metrics: dict, path: Path) -> None:
    if metrics.get("num_samples") != EXPECTED_NUM_SAMPLES:
        raise ValueError(
            f"metric sample count mismatch in {path}: "
            f"{metrics.get('num_samples')!r}"
        )
    for key in ("fid", "sfid", "inception_score"):
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"invalid {key} in {path}: {value!r}")


def artifact_record(path: Path, project_root: Path, hash_mode: str) -> dict:
    record = {
        "path": path.relative_to(project_root).as_posix(),
        "size_bytes": path.stat().st_size,
    }
    if hash_mode == "sha256":
        record["sha256"] = sha256_file(path)
    return record


def collect(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    project_root = args.project_root.resolve()
    output_root = (args.output_root or (project_root / "results")).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    base_name = f"places365_disperse_multiseed_evidence_{timestamp}"
    archive_path = output_root / f"{base_name}.tar.gz"
    checksum_path = output_root / f"{base_name}.tar.gz.sha256"
    latest_path = output_root / "places365_disperse_multiseed_evidence_LATEST.json"

    handoff_archive = project_root / "results/places365_disperse_multiseed_handoffs.tar.gz"
    handoff_checksum = Path(f"{handoff_archive}.sha256")
    for required in (handoff_archive, handoff_checksum):
        if not required.is_file():
            raise FileNotFoundError(f"missing handoff artifact: {required}")

    expected_handoff_hash = handoff_checksum.read_text(encoding="utf-8").split()[0]
    actual_handoff_hash = sha256_file(handoff_archive)
    if actual_handoff_hash != expected_handoff_hash:
        raise ValueError("handoff archive checksum mismatch")

    records = []
    with tempfile.TemporaryDirectory(prefix=f".{base_name}-", dir=output_root) as temp:
        staging = Path(temp) / base_name
        staging.mkdir()

        for seed, run_key in enumerate(RUN_KEYS, start=1):
            exp_dir = project_root / "results" / run_key
            eval_dir = project_root / "results" / f"eval_{run_key}"
            metadata_path = exp_dir / "run_metadata.json"
            checkpoint_path = exp_dir / "checkpoint_final.pt"
            tag = f"{run_key}_cfg15_50k_sampseed42"
            sample_path = eval_dir / f"samples_{tag}.npz"
            metric_path = eval_dir / f"samples_{tag}.places365_val_adm_metrics.json"

            for required in (metadata_path, checkpoint_path, metric_path):
                if not required.is_file():
                    raise FileNotFoundError(f"missing required artifact: {required}")
            if not sample_path.is_file() and not args.allow_missing_samples:
                raise FileNotFoundError(f"missing final sample array: {sample_path}")

            metadata = load_json(metadata_path)
            metrics = load_json(metric_path)
            validate_metadata(metadata, seed, metadata_path)
            validate_metrics(metrics, metric_path)

            run_staging = staging / run_key
            run_staging.mkdir()
            shutil.copy2(metadata_path, run_staging / "run_metadata.json")
            shutil.copy2(metric_path, run_staging / "adm_metrics.json")

            run_record = {
                "run_key": run_key,
                "training_seed": seed,
                "checkpoint": artifact_record(
                    checkpoint_path, project_root, args.hash_checkpoints
                ),
                "metrics": metrics,
                "metric_file": artifact_record(metric_path, project_root, "sha256"),
                "sample": None,
            }
            if sample_path.is_file():
                run_record["sample"] = artifact_record(
                    sample_path, project_root, args.hash_samples
                )
            records.append(run_record)

        shutil.copy2(handoff_archive, staging / handoff_archive.name)
        shutil.copy2(handoff_checksum, staging / handoff_checksum.name)
        evidence = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Places365 D&D lambda=0.25 training seeds 1 and 2",
            "sampling_seed": 42,
            "num_samples_per_run": EXPECTED_NUM_SAMPLES,
            "runs": records,
            "handoff_archive": artifact_record(
                handoff_archive, project_root, "sha256"
            ),
            "omissions": [
                "checkpoint payloads are hashed but not copied",
                "50K sample arrays are recorded but not copied",
            ],
        }
        (staging / "evidence.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )

        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(staging, arcname=base_name)

    archive_hash = sha256_file(archive_path)
    checksum_path.write_text(
        f"{archive_hash}  {archive_path.name}\n", encoding="ascii"
    )
    latest = {
        "archive": str(archive_path),
        "sha256_file": str(checksum_path),
        "sha256": archive_hash,
        "size_bytes": archive_path.stat().st_size,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    latest_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    return archive_path, checksum_path, latest_path


def main() -> None:
    args = parse_args()
    archive_path, checksum_path, latest_path = collect(args)
    print(f"[done] archive={archive_path}")
    print(f"[done] checksum={checksum_path}")
    print(f"[done] latest={latest_path}")


if __name__ == "__main__":
    main()

