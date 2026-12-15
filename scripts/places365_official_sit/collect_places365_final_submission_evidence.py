#!/usr/bin/env python3
"""Build a strict, lightweight Places365 final-submission evidence archive.

The archive copies paper-facing metrics, metadata, logs, scripts, configs, and
geometry/trajectory outputs. Large checkpoints and sample NPZ files remain on
the server; this script records their paths, sizes, and optional SHA256 hashes.

Unlike the general evidence collector, this script fails unless every expected
final 50K metric JSON is present and internally consistent.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_PROJECT_ROOT = Path("/path/to/mcr2diff_project")
EXPECTED_NUM_SAMPLES = 50_000
EXPECTED_REF_NAME = "places365_val256_adm_reference.npz"
EXPECTED_GRAPH_NAME = "classify_image_graph_def.pb"
KEY_STEPS = (10_000, 30_000, 50_000, 70_440)


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    method: str
    strength: str
    training_seed: int
    exp_dir: str
    eval_dir: str
    sample_name: str
    metric_name: str
    role: str = "main"


def seeded_spec(method_tag: str, method: str, strength: str, seed: int) -> RunSpec:
    run_id = f"places365_main_{method_tag}_seed{seed}"
    tag = f"{run_id}_cfg15_50k_sampseed42"
    return RunSpec(
        run_id=run_id,
        method=method,
        strength=strength,
        training_seed=seed,
        exp_dir=f"results/{run_id}",
        eval_dir=f"results/eval_{run_id}",
        sample_name=f"samples_{tag}.npz",
        metric_name=f"samples_{tag}.places365_val_adm_metrics.json",
    )


RUNS = [
    RunSpec(
        run_id="places365_baseline_seed0",
        method="baseline",
        strength="none",
        training_seed=0,
        exp_dir="results/places365_sitB2_ft_from_disploss_10ep_cached_hflip",
        eval_dir="results/eval_places365_sitB2_ft_from_disploss_10ep",
        sample_name="samples_places365_sitB2_ft_from_disploss_10ep_cfg15_50k.npz",
        metric_name=(
            "samples_places365_sitB2_ft_from_disploss_10ep_cfg15_50k"
            ".places365_val_adm_metrics.json"
        ),
    ),
    RunSpec(
        run_id="places365_mcrr_lam001_seed0",
        method="mcrr",
        strength="lambda=0.01",
        training_seed=0,
        exp_dir="results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip",
        eval_dir="results/eval_places365_sitB2_ft_mcrr_lam001_layer2_10ep",
        sample_name=(
            "samples_places365_sitB2_ft_mcrr_lam001_layer2_10ep_cfg15_50k.npz"
        ),
        metric_name=(
            "samples_places365_sitB2_ft_mcrr_lam001_layer2_10ep_cfg15_50k"
            ".places365_val_adm_metrics.json"
        ),
    ),
    RunSpec(
        run_id="places365_mcrr_lam003_seed0",
        method="mcrr",
        strength="lambda=0.03",
        training_seed=0,
        exp_dir="results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip",
        eval_dir="results/eval_places365_sitB2_ft_mcrr_lam003_layer2_10ep",
        sample_name=(
            "samples_places365_sitB2_ft_mcrr_lam003_layer2_10ep_cfg15_50k.npz"
        ),
        metric_name=(
            "samples_places365_sitB2_ft_mcrr_lam003_layer2_10ep_cfg15_50k"
            ".places365_val_adm_metrics.json"
        ),
    ),
    RunSpec(
        run_id="places365_disperse_lam025_seed0",
        method="disperse",
        strength="lambda=0.25",
        training_seed=0,
        exp_dir="results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip",
        eval_dir="results/eval_places365_sitB2_ft_disperse_lam025_layer2_10ep",
        sample_name=(
            "samples_places365_sitB2_ft_disperse_lam025_layer2_10ep_cfg15_50k.npz"
        ),
        metric_name=(
            "samples_places365_sitB2_ft_disperse_lam025_layer2_10ep_cfg15_50k"
            ".places365_val_adm_metrics.json"
        ),
        role="secondary_control",
    ),
]

for _method_tag, _method, _strength in (
    ("baseline", "baseline", "none"),
    ("mcrr_lam001", "mcrr", "lambda=0.01"),
    ("mcrr_lam003", "mcrr", "lambda=0.03"),
):
    for _seed in (1, 2):
        RUNS.append(seeded_spec(_method_tag, _method, _strength, _seed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--hash-ckpts",
        choices=("none", "key", "all"),
        default="all",
        help="Passed to the general evidence collector.",
    )
    parser.add_argument(
        "--hash-samples",
        choices=("none", "sha256"),
        default="sha256",
        help="Hash large 50K sample NPZ files without copying them.",
    )
    parser.add_argument(
        "--allow-missing-samples",
        action="store_true",
        help="Allow metrics to be archived if their large sample NPZ was deleted.",
    )
    parser.add_argument(
        "--skip-base-collector",
        action="store_true",
        help="Skip the general collector; intended only for tests.",
    )
    parser.add_argument("--no-tar", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not fields:
            return
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def copy_small(src: Path, dst: Path, max_bytes: int = 64 * 1024 * 1024) -> bool:
    if not src.is_file() or src.stat().st_size > max_bytes:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def run_base_collector(args: argparse.Namespace, pack_dir: Path) -> None:
    collector = (
        args.project_root
        / "scripts"
        / "places365_official_sit"
        / "collect_places365_evidence_pack.py"
    )
    if not collector.is_file():
        raise RuntimeError(f"general evidence collector not found: {collector}")
    command = [
        sys.executable,
        str(collector),
        "--project_root",
        str(args.project_root),
        "--out_dir",
        str(pack_dir),
        "--hash_ckpts",
        args.hash_ckpts,
        "--no_tar",
    ]
    print("[base] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=args.project_root, check=True)


def finite_metric(data: dict[str, Any], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} is not numeric: {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key} is not finite: {value!r}")
    return value


def validate_metric(spec: RunSpec, path: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, [f"cannot parse metric JSON: {exc}"]
    if not isinstance(data, dict):
        return {}, ["metric JSON root is not an object"]

    values: dict[str, Any] = {}
    for key in ("fid", "sfid", "inception_score"):
        try:
            values[key] = finite_metric(data, key)
        except ValueError as exc:
            errors.append(str(exc))

    num_samples = data.get("num_samples")
    if num_samples != EXPECTED_NUM_SAMPLES:
        errors.append(
            f"num_samples={num_samples!r}, expected {EXPECTED_NUM_SAMPLES}"
        )
    values["num_samples"] = num_samples

    expected_basenames = {
        "sample_npz": spec.sample_name,
        "ref_npz": EXPECTED_REF_NAME,
        "inception_graph": EXPECTED_GRAPH_NAME,
    }
    for key, expected in expected_basenames.items():
        actual = data.get(key)
        if not isinstance(actual, str) or Path(actual).name != expected:
            errors.append(f"{key} basename={actual!r}, expected {expected!r}")
        values[key] = actual

    return values, errors


def checkpoint_path(project_root: Path, spec: RunSpec, step: int) -> Path:
    exp_dir = project_root / spec.exp_dir
    if step == 70_440:
        return exp_dir / "checkpoint_final.pt"
    return exp_dir / "checkpoints" / f"{step:07d}.pt"


def collect_final_records(
    args: argparse.Namespace,
    pack_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    metrics: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    final_root = pack_dir / "final_submission"

    for spec in RUNS:
        eval_dir = args.project_root / spec.eval_dir
        metric_path = eval_dir / spec.metric_name
        sample_path = eval_dir / spec.sample_name
        metadata_path = args.project_root / spec.exp_dir / "run_metadata.json"
        final_ckpt = checkpoint_path(args.project_root, spec, 70_440)

        if not metric_path.is_file():
            errors.append(f"{spec.run_id}: missing final metric JSON: {metric_path}")
        else:
            values, metric_errors = validate_metric(spec, metric_path)
            errors.extend(f"{spec.run_id}: {error}" for error in metric_errors)
            row = {
                **asdict(spec),
                **values,
                "metric_path": str(metric_path),
                "metric_size_bytes": metric_path.stat().st_size,
                "metric_sha256": sha256_file(metric_path),
            }
            metrics.append(row)
            copy_small(
                metric_path,
                final_root / "metrics" / spec.run_id / metric_path.name,
            )

        for supplemental in sorted(eval_dir.glob("*.json")) if eval_dir.is_dir() else []:
            copy_small(
                supplemental,
                final_root / "metrics" / spec.run_id / supplemental.name,
            )

        metadata_required = spec.training_seed in (1, 2)
        if not metadata_path.is_file():
            message = f"{spec.run_id}: missing training metadata: {metadata_path}"
            (errors if metadata_required else warnings).append(message)
        else:
            copy_small(
                metadata_path,
                final_root / "training_metadata" / spec.run_id / metadata_path.name,
            )

        if not final_ckpt.is_file():
            errors.append(f"{spec.run_id}: missing final checkpoint: {final_ckpt}")

        sample_exists = sample_path.is_file()
        if not sample_exists and not args.allow_missing_samples:
            errors.append(f"{spec.run_id}: missing 50K sample NPZ: {sample_path}")
        elif not sample_exists:
            warnings.append(f"{spec.run_id}: sample NPZ unavailable: {sample_path}")

        sample_hash = ""
        if sample_exists and args.hash_samples == "sha256":
            print(f"[hash] sample {spec.run_id}: {sample_path}", flush=True)
            sample_hash = sha256_file(sample_path)

        artifacts.append(
            {
                "run_id": spec.run_id,
                "role": "final_50k_sample_npz",
                "path": str(sample_path),
                "exists": sample_exists,
                "size_bytes": sample_path.stat().st_size if sample_exists else None,
                "sha256": sample_hash,
                "copied": False,
                "retention": "keep on server; do not download by default",
            }
        )

        for step in KEY_STEPS:
            path = checkpoint_path(args.project_root, spec, step)
            artifacts.append(
                {
                    "run_id": spec.run_id,
                    "role": "checkpoint_final" if step == 70_440 else "checkpoint_key_step",
                    "step": step,
                    "path": str(path),
                    "exists": path.is_file(),
                    "size_bytes": path.stat().st_size if path.is_file() else None,
                    "sha256": "see manifests/run_manifest.csv",
                    "copied": False,
                    "retention": "keep on server; do not download by default",
                }
            )

    shared = [
        ("initial_checkpoint", args.project_root / "pretrained/disploss_checkpoints/sit_b2_disploss.pt"),
        ("places365_adm_reference", args.project_root / "data/adm" / EXPECTED_REF_NAME),
        ("tensorflow_inception_graph", args.project_root / "data/adm" / EXPECTED_GRAPH_NAME),
    ]
    for role, path in shared:
        exists = path.is_file()
        if not exists:
            errors.append(f"missing shared asset: {path}")
        artifacts.append(
            {
                "run_id": "shared",
                "role": role,
                "path": str(path),
                "exists": exists,
                "size_bytes": path.stat().st_size if exists else None,
                "sha256": sha256_file(path) if exists else "",
                "copied": False,
                "retention": "keep on server; hash recorded",
            }
        )

    cache_metadata = (
        args.project_root
        / "data"
        / "places365_train_latents_official_hflip"
        / "metadata.json"
    )
    if cache_metadata.is_file():
        copy_small(cache_metadata, final_root / "dataset" / "latent_cache_metadata.json")
    else:
        warnings.append(f"latent cache metadata not found: {cache_metadata}")

    return metrics, artifacts, errors, warnings


def capture_command(
    output: Path,
    command: list[str],
    cwd: Path,
    timeout: int = 120,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        text = f"$ {' '.join(command)}\nexit_code={result.returncode}\n\n{result.stdout}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        text = f"$ {' '.join(command)}\nerror={exc}\n"
    output.write_text(text, encoding="utf-8")


def collect_environment(project_root: Path, pack_dir: Path) -> None:
    env_dir = pack_dir / "final_submission" / "environment"
    runtime: dict[str, Any] = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "cwd": str(project_root),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
    }
    for module_name in ("numpy", "torch"):
        try:
            module = __import__(module_name)
            runtime[f"{module_name}_version"] = getattr(module, "__version__", "unknown")
            if module_name == "torch":
                runtime["torch_cuda_version"] = module.version.cuda
                runtime["torch_cuda_available"] = module.cuda.is_available()
        except Exception as exc:  # environment evidence should not abort the pack
            runtime[f"{module_name}_error"] = repr(exc)
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    capture_command(env_dir / "git_head.txt", ["git", "rev-parse", "HEAD"], project_root)
    capture_command(
        env_dir / "git_status_short.txt", ["git", "status", "--short"], project_root
    )
    capture_command(
        env_dir / "pip_freeze.txt", [sys.executable, "-m", "pip", "freeze"], project_root
    )
    capture_command(env_dir / "nvidia_smi.txt", ["nvidia-smi"], project_root)


def write_audit(
    pack_dir: Path,
    metrics: list[dict[str, Any]],
    artifacts: list[dict[str, Any]],
    errors: list[str],
    warnings: list[str],
) -> None:
    final_root = pack_dir / "final_submission"
    final_root.mkdir(parents=True, exist_ok=True)
    write_csv(final_root / "final_metrics_summary.csv", metrics)
    (final_root / "final_metrics_summary.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_csv(final_root / "large_artifact_manifest.csv", artifacts)
    (final_root / "large_artifact_manifest.json").write_text(
        json.dumps(artifacts, indent=2), encoding="utf-8"
    )
    audit = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "expected_final_metric_files": len(RUNS),
        "validated_final_metric_files": len(metrics),
        "errors": errors,
        "warnings": warnings,
    }
    (final_root / "FINAL_EVIDENCE_AUDIT.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    lines = [
        "# Final Evidence Audit",
        "",
        f"- Expected final metric files: {len(RUNS)}",
        f"- Validated final metric files: {len(metrics)}",
        f"- Errors: {len(errors)}",
        f"- Warnings: {len(warnings)}",
        "",
        "The expected set is nine main runs (baseline/MCRR 0.01/MCRR 0.03",
        "for training seeds 0/1/2) plus the seed-0 D&D secondary control.",
        "",
        "## Errors",
        "",
    ]
    lines.extend(f"- {item}" for item in errors)
    if not errors:
        lines.append("- None.")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {item}" for item in warnings)
    if not warnings:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Retention Boundary",
            "",
            "Checkpoints and 50K sample NPZ files were not copied into this archive.",
            "Their server paths, sizes, and hashes are recorded in the manifests.",
            "",
        ]
    )
    (final_root / "FINAL_EVIDENCE_AUDIT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def make_tarball(pack_dir: Path) -> tuple[Path, str]:
    archive = pack_dir.with_suffix(".tar.gz")
    archive.unlink(missing_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(pack_dir, arcname=pack_dir.name)
    digest = sha256_file(archive)
    archive.with_suffix(archive.suffix + ".sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii"
    )
    return archive, digest


def main() -> int:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    pack_dir = (
        args.out_dir.resolve()
        if args.out_dir
        else args.project_root / "results" / f"places365_final_submission_evidence_{stamp}"
    )

    print(f"[pack] project_root={args.project_root}", flush=True)
    print(f"[pack] out_dir={pack_dir}", flush=True)
    print(f"[pack] expected_final_metrics={len(RUNS)}", flush=True)
    print(f"[pack] hash_ckpts={args.hash_ckpts}", flush=True)
    print(f"[pack] hash_samples={args.hash_samples}", flush=True)

    if args.skip_base_collector:
        if pack_dir.exists():
            shutil.rmtree(pack_dir)
        pack_dir.mkdir(parents=True)
    else:
        run_base_collector(args, pack_dir)

    metrics, artifacts, errors, warnings = collect_final_records(args, pack_dir)
    collect_environment(args.project_root, pack_dir)
    write_audit(pack_dir, metrics, artifacts, errors, warnings)

    if errors:
        print("[error] strict evidence audit failed:", file=sys.stderr)
        for item in errors:
            print(f"  - {item}", file=sys.stderr)
        print(f"[diagnostic] partial evidence directory: {pack_dir}", file=sys.stderr)
        return 2

    if args.no_tar:
        print(f"[done] evidence directory: {pack_dir}", flush=True)
        return 0

    archive, digest = make_tarball(pack_dir)
    pointer = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "project_root": str(args.project_root),
        "pack_dir": str(pack_dir),
        "archive": str(archive),
        "sha256": digest,
        "metric_files": len(metrics),
        "warnings": warnings,
    }
    pointer_path = args.project_root / "results" / "places365_final_submission_evidence_LATEST.json"
    pointer_path.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    print(f"[done] evidence directory: {pack_dir}", flush=True)
    print(f"[done] archive: {archive}", flush=True)
    print(f"[done] sha256: {digest}", flush=True)
    print(f"[done] latest pointer: {pointer_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
