#!/usr/bin/env python3
"""Collect a lightweight, auditable Places365 evidence pack.

The pack intentionally does not copy large checkpoints, sample npz files,
latent caches, or generated images. Checkpoints are recorded by path, size, and
optional SHA256 hash so the large files can remain on the server.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import tarfile
from pathlib import Path


DEFAULT_PROJECT_ROOT = Path("/path/to/mcr2diff_project")
FULL_STEPS = [10000, 20000, 30000, 40000, 50000, 60000, 70000, 70440]
KEY_STEPS = [10000, 30000, 50000, 70440]

RUNS = [
    {
        "run_id": "places365_baseline",
        "method": "baseline",
        "strength": "none",
        "seed": 0,
        "exp_dir": "results/places365_sitB2_ft_from_disploss_10ep_cached_hflip",
        "steps": FULL_STEPS,
    },
    {
        "run_id": "places365_disperse_lam025",
        "method": "disperse",
        "strength": "lambda=0.25",
        "seed": 0,
        "exp_dir": "results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip",
        "steps": FULL_STEPS,
    },
    {
        "run_id": "places365_mcrr_lam001",
        "method": "mcrr",
        "strength": "lambda=0.01",
        "seed": 0,
        "exp_dir": "results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip",
        "steps": FULL_STEPS,
    },
    {
        "run_id": "places365_mcrr_lam003",
        "method": "mcrr",
        "strength": "lambda=0.03",
        "seed": 0,
        "exp_dir": "results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip",
        "steps": FULL_STEPS,
    },
    {
        "run_id": "places365_budget_rho005",
        "method": "budget_mcrr",
        "strength": "rho=0.05,lambda_max=0.03",
        "seed": 0,
        "exp_dir": "results/places365_sitB2_ft_mcrr_budget_rho005_lmax003_layer2_10k_cached_hflip",
        "steps": [10000],
    },
    {
        "run_id": "places365_budget_rho010",
        "method": "budget_mcrr",
        "strength": "rho=0.10,lambda_max=0.03",
        "seed": 0,
        "exp_dir": "results/places365_sitB2_ft_mcrr_budget_rho010_lmax003_layer2_10k_cached_hflip",
        "steps": [10000],
    },
    {
        "run_id": "places365_budget_rho025",
        "method": "budget_mcrr",
        "strength": "rho=0.25,lambda_max=0.03",
        "seed": 0,
        "exp_dir": "results/places365_sitB2_ft_mcrr_budget_rho025_lmax003_layer2_10k_cached_hflip",
        "steps": [10000],
    },
]

SEEDED_RUNS = [
    {
        "run_id": f"places365_main_baseline_seed{seed}",
        "method": "baseline",
        "strength": "none",
        "seed": seed,
        "exp_dir": f"results/places365_main_baseline_seed{seed}",
        "steps": KEY_STEPS,
    }
    for seed in (1, 2)
] + [
    {
        "run_id": f"places365_main_mcrr_lam{lambda_tag}_seed{seed}",
        "method": "mcrr",
        "strength": f"lambda={lambda_value}",
        "seed": seed,
        "exp_dir": f"results/places365_main_mcrr_lam{lambda_tag}_seed{seed}",
        "steps": KEY_STEPS,
    }
    for lambda_tag, lambda_value in (("001", "0.01"), ("003", "0.03"))
    for seed in (1, 2)
]

RESULT_ROOTS = [
    "results/eval_places365_sitB2_ft_from_disploss_10ep",
    "results/eval_places365_sitB2_ft_disperse_lam025_layer2_10ep",
    "results/eval_places365_sitB2_ft_mcrr_lam001_layer2_10ep",
    "results/eval_places365_sitB2_ft_mcrr_lam003_layer2_10ep",
    "results/places365_fid_curve_adm",
    "results/places365_fid_curve_mcrr_lam003_adm",
    "results/places365_fid_curve_budget_mcrr_adm",
    "results/places365_fid_curve_budget_mcrr_smallrho_adm",
    "results/places365_core_geometry_analysis",
    "results/places365_budget_mcrr_10k_geometry",
    "results/places365_budget_mcrr_smallrho_10k_geometry",
    "results/places365_fid_geometry_trajectory_layer2",
    "results/places365_fid_geometry_trajectory_layer5",
    "results/places365_fid_geometry_trajectory_layer11",
    "results/places365_core_geometry_spc8_k10",
    "results/places365_core_geometry_spc16_k30",
    "results/places365_core_geometry_spc32_k50",
]

SEEDED_RESULT_ROOTS = [
    root
    for run in SEEDED_RUNS
    for root in (
        f"results/eval_{run['run_id']}",
        f"results/{run['run_id']}_fid_curve_adm",
        f"results/{run['run_id']}_geometry",
    )
]

CONFIG_FILES = [
    "losses/mcr2.py",
    "scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml",
]

CONFIG_GLOBS = [
    "scripts/places365_official_sit/*.py",
    "scripts/places365_official_sit/*.sh",
    "scripts/places365_official_sit/configs/*",
    "reports/steps_for_exp/*PLACES365*.md",
    "paper-workspace/research/confirmatory-experiment-plan.md",
]

ALLOWED_RESULT_SUFFIXES = {
    ".json",
    ".csv",
    ".md",
    ".txt",
    ".log",
    ".out",
    ".err",
    ".svg",
    ".pdf",
}

ALLOWED_FIGURE_NAMES = {
    "fid_curve.png",
    "fid_curve.svg",
    "fig_erank_layer2.png",
    "fig_erank_layer5.png",
    "fig_erank_layer11.png",
    "fig_cka_to_init_layer2.png",
    "fig_cka_to_init_layer5.png",
    "fig_cka_to_init_layer11.png",
    "fig_cross_t_overlap_layer2.png",
    "fig_cross_t_overlap_layer5.png",
    "fig_cross_t_overlap_layer11.png",
    "fig_fid_vs_geometry.png",
    "fig_step_trajectories.png",
}

FORBIDDEN_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".npz",
    ".npy",
    ".pt2",
    ".safetensors",
}

FORBIDDEN_PATH_PARTS = {
    "samples",
    "sample_images",
    "images",
    "generated",
    "generation",
    "vis_samples",
}

LOG_PATTERNS = [
    re.compile(r"\[train\]"),
    re.compile(r"\[ckpt\]"),
    re.compile(r"\[done\]"),
    re.compile(r"\[point\]"),
    re.compile(r"\[geometry\]"),
    re.compile(r"FID=", re.IGNORECASE),
    re.compile(r"sFID", re.IGNORECASE),
    re.compile(r"inception", re.IGNORECASE),
    re.compile(r"rate=", re.IGNORECASE),
    re.compile(r"lam_eff=", re.IGNORECASE),
    re.compile(r"reg_ratio=", re.IGNORECASE),
    re.compile(r"Traceback"),
    re.compile(r"error", re.IGNORECASE),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Evidence directory. Default: results/places365_evidence_pack_<date>",
    )
    parser.add_argument(
        "--hash_ckpts",
        choices=["none", "key", "all"],
        default=os.environ.get("HASH_CKPTS", "key"),
        help="'key' hashes final and selected trajectory checkpoints; 'all' hashes all manifest checkpoints.",
    )
    parser.add_argument("--max_copy_mb", type=float, default=64.0)
    parser.add_argument("--max_full_log_mb", type=float, default=5.0)
    parser.add_argument("--summary_tail_lines", type=int, default=250)
    parser.add_argument("--no_tar", action="store_true")
    return parser.parse_args()


def rel_to_root(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return Path(path.name)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def should_hash(step: int, hash_mode: str) -> bool:
    if hash_mode == "none":
        return False
    if hash_mode == "all":
        return True
    return step in set(KEY_STEPS)


def ckpt_path(exp_dir: Path, step: int) -> tuple[Path, str]:
    if step == 70440:
        return exp_dir / "checkpoint_final.pt", "final"
    return exp_dir / "checkpoints" / f"{step:07d}.pt", "step"


def copy_small_file(src: Path, dst_root: Path, project_root: Path, prefix: str, max_bytes: int) -> bool:
    if not src.exists() or not src.is_file():
        return False
    if src.suffix.lower() in FORBIDDEN_SUFFIXES:
        return False
    size = file_size(src)
    if size is None or size > max_bytes:
        return False
    rel = rel_to_root(src, project_root)
    dst = dst_root / prefix / rel
    ensure_parent(dst)
    shutil.copy2(src, dst)
    return True


def should_copy_result_path(path: Path) -> tuple[bool, str]:
    suffix = path.suffix.lower()
    name = path.name
    lower_parts = {part.lower() for part in path.parts}

    if suffix in FORBIDDEN_SUFFIXES:
        return False, "large artifact suffix"

    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        if name in ALLOWED_FIGURE_NAMES:
            return True, ""
        return False, "sample/image file skipped"

    if lower_parts & FORBIDDEN_PATH_PARTS:
        if name not in ALLOWED_FIGURE_NAMES and suffix not in {".json", ".csv", ".md", ".txt", ".svg"}:
            return False, "sample-like directory skipped"

    if suffix in ALLOWED_RESULT_SUFFIXES:
        return True, ""

    return False, "suffix not allowlisted"


def collect_result_files(args: argparse.Namespace, pack_dir: Path) -> list[dict[str, object]]:
    rows = []
    max_bytes = int(args.max_copy_mb * 1024 * 1024)
    result_roots = list(RESULT_ROOTS)
    result_roots.extend(
        root_text for root_text in SEEDED_RESULT_ROOTS if (args.project_root / root_text).exists()
    )
    for root_text in result_roots:
        root = args.project_root / root_text
        if not root.exists():
            rows.append({"path": str(root), "exists": False, "copied": False, "reason": "missing root"})
            continue
        skipped_counts: dict[str, int] = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            should_copy, reason = should_copy_result_path(path)
            if not should_copy:
                if reason in {"sample/image file skipped", "sample-like directory skipped"}:
                    skipped_counts[reason] = skipped_counts.get(reason, 0) + 1
                elif reason != "suffix not allowlisted":
                    rows.append({"path": str(path), "exists": True, "copied": False, "reason": reason})
                continue
            size = file_size(path)
            copied = copy_small_file(path, pack_dir, args.project_root, "metrics_geometry", max_bytes)
            rows.append({
                "path": str(path),
                "exists": True,
                "size_bytes": size,
                "copied": copied,
                "reason": "" if copied else "too large or unavailable",
            })
        for reason, count in sorted(skipped_counts.items()):
            rows.append({
                "path": str(root),
                "exists": True,
                "copied": False,
                "reason": f"{reason} (aggregate)",
                "count": count,
            })
    return rows


def collect_configs(args: argparse.Namespace, pack_dir: Path) -> list[dict[str, object]]:
    rows = []
    max_bytes = int(args.max_copy_mb * 1024 * 1024)
    candidates: set[Path] = set()
    for file_text in CONFIG_FILES:
        candidates.add(args.project_root / file_text)
    for glob_text in CONFIG_GLOBS:
        candidates.update(args.project_root.glob(glob_text))

    for path in sorted(candidates):
        copied = copy_small_file(path, pack_dir, args.project_root, "configs_reports", max_bytes)
        rows.append({
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": file_size(path) if path.exists() else None,
            "copied": copied,
        })
    return rows


def text_summary(path: Path, tail_lines: int) -> str:
    matched = []
    tail = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if any(p.search(line) for p in LOG_PATTERNS):
                    matched.append(line.rstrip("\n"))
                tail.append(line.rstrip("\n"))
                if len(tail) > tail_lines:
                    tail.pop(0)
    except OSError as exc:
        return f"[error] cannot read {path}: {exc}\n"

    parts = [f"# Summary for {path}", "", "## Matched Key Lines"]
    parts.extend(matched[-2000:] if matched else ["<none>"])
    parts.extend(["", f"## Last {tail_lines} Lines"])
    parts.extend(tail)
    return "\n".join(parts) + "\n"


def collect_logs(args: argparse.Namespace, pack_dir: Path) -> list[dict[str, object]]:
    rows = []
    log_candidates = []
    for pattern in ("*.out", "*.err", "*.log"):
        log_candidates.extend(args.project_root.glob(pattern))
        log_candidates.extend((args.project_root / "logs").rglob(pattern) if (args.project_root / "logs").exists() else [])

    max_full_bytes = int(args.max_full_log_mb * 1024 * 1024)
    for path in sorted(set(log_candidates)):
        size = file_size(path)
        summary_rel = Path("logs") / "summaries" / f"{path.name}.summary.txt"
        summary_path = pack_dir / summary_rel
        ensure_parent(summary_path)
        summary_path.write_text(text_summary(path, args.summary_tail_lines), encoding="utf-8")

        copied_full = False
        if size is not None and size <= max_full_bytes:
            rel = rel_to_root(path, args.project_root)
            dst = pack_dir / "logs" / "full" / rel
            ensure_parent(dst)
            shutil.copy2(path, dst)
            copied_full = True

        rows.append({
            "path": str(path),
            "size_bytes": size,
            "summary": str(summary_rel),
            "copied_full_log": copied_full,
        })
    return rows


def build_manifest(args: argparse.Namespace, pack_dir: Path) -> list[dict[str, object]]:
    rows = []
    init_ckpt = args.project_root / "pretrained/disploss_checkpoints/sit_b2_disploss.pt"
    init_size = file_size(init_ckpt)
    rows.append({
        "run_id": "init_disploss_imagenet",
        "method": "init",
        "strength": "ImageNet DispLoss checkpoint",
        "seed": "",
        "step": "",
        "ckpt_role": "init",
        "ckpt_path": str(init_ckpt),
        "exists": init_ckpt.exists(),
        "size_bytes": init_size,
        "sha256": sha256_file(init_ckpt) if init_ckpt.exists() and args.hash_ckpts != "none" else "",
        "exp_dir": "",
    })

    runs = list(RUNS)
    runs.extend(
        run for run in SEEDED_RUNS if (args.project_root / str(run["exp_dir"])).exists()
    )
    for run in runs:
        exp_dir = args.project_root / str(run["exp_dir"])
        for step in run["steps"]:
            path, role = ckpt_path(exp_dir, int(step))
            size = file_size(path)
            do_hash = path.exists() and should_hash(int(step), args.hash_ckpts)
            rows.append({
                "run_id": run["run_id"],
                "method": run["method"],
                "strength": run["strength"],
                "seed": run["seed"],
                "step": step,
                "ckpt_role": role,
                "ckpt_path": str(path),
                "exists": path.exists(),
                "size_bytes": size,
                "sha256": sha256_file(path) if do_hash else "",
                "exp_dir": str(exp_dir),
            })

        if run["steps"] == [10000]:
            final_path = exp_dir / "checkpoint_final.pt"
            size = file_size(final_path)
            rows.append({
                "run_id": run["run_id"],
                "method": run["method"],
                "strength": run["strength"],
                "seed": run["seed"],
                "step": 10000,
                "ckpt_role": "final_10k",
                "ckpt_path": str(final_path),
                "exists": final_path.exists(),
                "size_bytes": size,
                "sha256": sha256_file(final_path) if final_path.exists() and args.hash_ckpts != "none" else "",
                "exp_dir": str(exp_dir),
            })

    manifest_dir = pack_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    write_csv(manifest_dir / "run_manifest.csv", rows)
    (manifest_dir / "run_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    ensure_parent(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_pack_readme(args: argparse.Namespace, pack_dir: Path, stats: dict[str, object]) -> None:
    readme = f"""# Places365 Evidence Pack

Created: {dt.datetime.now().isoformat(timespec="seconds")}

Project root:

```text
{args.project_root}
```

This pack is intentionally lightweight. It does not copy checkpoint files,
sample `.npz` files, latent caches, or generated image dumps.

Contents:

```text
manifests/run_manifest.csv
manifests/run_manifest.json
manifests/copied_result_files.csv
manifests/copied_config_files.csv
manifests/log_index.csv
metrics_geometry/
configs_reports/
logs/summaries/
logs/full/   # only for small logs
```

Checkpoint audit:

```text
hash_ckpts = {args.hash_ckpts}
```

Collection stats:

```json
{json.dumps(stats, indent=2)}
```

Suggested usage:

1. Share this tarball with the local analysis assistant.
2. Keep large checkpoints on the server.
3. If a table value is questioned, use `run_manifest.csv` to locate the exact
   checkpoint and raw metric file path on the server.
"""
    (pack_dir / "README.md").write_text(readme, encoding="utf-8")


def make_tarball(pack_dir: Path) -> Path:
    tar_path = pack_dir.with_suffix(".tar.gz")
    if tar_path.exists():
        tar_path.unlink()
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(pack_dir, arcname=pack_dir.name)
    return tar_path


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    args.project_root = project_root

    if args.out_dir is None:
        stamp = dt.date.today().isoformat()
        args.out_dir = project_root / "results" / f"places365_evidence_pack_{stamp}"
    pack_dir = args.out_dir.resolve()
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    print(f"[pack] project_root={project_root}", flush=True)
    print(f"[pack] out_dir={pack_dir}", flush=True)
    print(f"[pack] hash_ckpts={args.hash_ckpts}", flush=True)

    manifest_rows = build_manifest(args, pack_dir)
    result_rows = collect_result_files(args, pack_dir)
    config_rows = collect_configs(args, pack_dir)
    log_rows = collect_logs(args, pack_dir)

    manifest_dir = pack_dir / "manifests"
    write_csv(manifest_dir / "copied_result_files.csv", result_rows)
    write_csv(manifest_dir / "copied_config_files.csv", config_rows)
    write_csv(manifest_dir / "log_index.csv", log_rows)

    stats = {
        "manifest_rows": len(manifest_rows),
        "result_file_rows": len(result_rows),
        "result_files_copied": sum(1 for row in result_rows if row.get("copied")),
        "config_file_rows": len(config_rows),
        "config_files_copied": sum(1 for row in config_rows if row.get("copied")),
        "log_rows": len(log_rows),
        "full_logs_copied": sum(1 for row in log_rows if row.get("copied_full_log")),
    }
    write_pack_readme(args, pack_dir, stats)

    if args.no_tar:
        print(f"[done] evidence directory: {pack_dir}", flush=True)
        return

    tar_path = make_tarball(pack_dir)
    print(f"[done] evidence directory: {pack_dir}", flush=True)
    print(f"[done] tarball: {tar_path}", flush=True)


if __name__ == "__main__":
    main()
