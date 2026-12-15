"""Evaluate Places365 ADM FID over saved training checkpoints.

This script reuses the already validated official-style sampler and ADM
TensorFlow evaluator. It is intentionally resumable: existing sample npz files
and metric json files are skipped unless --force_sample or --force_eval is set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


DEFAULT_PROJECT_ROOT = Path("/path/to/mcr2diff_project")
DEFAULT_CONFIG = Path("scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml")
DEFAULT_REF_NPZ = Path("data/adm/places365_val256_adm_reference.npz")
DEFAULT_INCEPTION_GRAPH = Path("data/adm/classify_image_graph_def.pb")
DEFAULT_OUT_ROOT = Path("results/places365_fid_curve_adm")
DEFAULT_FINAL_STEP = 70440

EXPERIMENT_DIRS = {
    "baseline": "results/places365_sitB2_ft_from_disploss_10ep_cached_hflip",
    "disperse": "results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip",
    "mcrr": "results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip",
    "mcrr_lam003": "results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip",
    "mcrr_budget_rho005": "results/places365_sitB2_ft_mcrr_budget_rho005_lmax003_layer2_10k_cached_hflip",
    "mcrr_budget_rho010": "results/places365_sitB2_ft_mcrr_budget_rho010_lmax003_layer2_10k_cached_hflip",
    "mcrr_budget_rho025": "results/places365_sitB2_ft_mcrr_budget_rho025_lmax003_layer2_10k_cached_hflip",
    "mcrr_budget_rho050": "results/places365_sitB2_ft_mcrr_budget_rho050_lmax003_layer2_10k_cached_hflip",
}

DISPLAY_NAMES = {
    "baseline": "Baseline",
    "disperse": "Disperse",
    "mcrr": "MCRR",
    "mcrr_lam003": "MCRR lambda=0.03",
    "mcrr_budget_rho005": "Budget-MCRR rho=0.05",
    "mcrr_budget_rho010": "Budget-MCRR rho=0.10",
    "mcrr_budget_rho025": "Budget-MCRR rho=0.25",
    "mcrr_budget_rho050": "Budget-MCRR rho=0.50",
}

COLORS = {
    "baseline": "#2f5d9f",
    "disperse": "#c05a28",
    "mcrr": "#23805a",
    "mcrr_lam003": "#7a3c9a",
    "mcrr_budget_rho005": "#2f8f83",
    "mcrr_budget_rho010": "#6aa84f",
    "mcrr_budget_rho025": "#1f9bb4",
    "mcrr_budget_rho050": "#d18f00",
}


@dataclass(frozen=True)
class CkptPoint:
    method: str
    step: int
    ckpt: Path
    is_final: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--methods", default="baseline,disperse,mcrr")
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        metavar="METHOD=PATH",
        help="Add or override an experiment directory. Repeat for multiple methods.",
    )
    parser.add_argument(
        "--display_name",
        action="append",
        default=[],
        metavar="METHOD=LABEL",
        help="Add or override a display label. Repeat for multiple methods.",
    )
    parser.add_argument(
        "--steps",
        default="auto",
        help="Comma-separated steps such as 10000,30000,50000,70000,final, or auto.",
    )
    parser.add_argument("--final_step", type=int, default=DEFAULT_FINAL_STEP)
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--vae_batch_size", type=int, default=1)
    parser.add_argument("--vae_dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg_scale", type=float, default=1.5)
    parser.add_argument("--num_steps", type=int, default=250)
    parser.add_argument("--label_mode", choices=["random", "cycle"], default="random")
    parser.add_argument("--fid_batch_size", type=int, default=1)
    parser.add_argument("--ref_npz", type=Path, default=DEFAULT_REF_NPZ)
    parser.add_argument("--inception_graph", type=Path, default=DEFAULT_INCEPTION_GRAPH)
    parser.add_argument("--force_sample", action="store_true")
    parser.add_argument("--force_eval", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_assignments(values: list[str], option: str) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} requires METHOD=VALUE, got: {value!r}")
        key, assigned = value.split("=", 1)
        key = key.strip()
        assigned = assigned.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
            raise ValueError(f"Invalid method key for {option}: {key!r}")
        if not assigned:
            raise ValueError(f"Empty value for {option} method {key!r}")
        assignments[key] = assigned
    return assignments


def resolve_under_root(project_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def sample_count_tag(num_samples: int) -> str:
    return f"{num_samples // 1000}k" if num_samples % 1000 == 0 else str(num_samples)


def cfg_tag(cfg_scale: float) -> str:
    return str(cfg_scale).replace(".", "")


def metric_json_for_npz(npz_path: Path) -> Path:
    path_text = str(npz_path)
    if path_text.endswith(".npz"):
        return Path(path_text[:-4] + ".places365_val_adm_metrics.json")
    return npz_path.with_suffix(".places365_val_adm_metrics.json")


def parse_step_tokens(steps_arg: str) -> list[str] | None:
    if steps_arg.strip().lower() == "auto":
        return None
    return split_csv(steps_arg)


def discover_points(
    project_root: Path,
    methods: list[str],
    steps_arg: str,
    final_step: int,
    experiment_dirs: dict[str, str] | None = None,
) -> list[CkptPoint]:
    experiment_dirs = experiment_dirs or EXPERIMENT_DIRS
    step_tokens = parse_step_tokens(steps_arg)
    points: list[CkptPoint] = []

    for method in methods:
        if method not in experiment_dirs:
            raise ValueError(f"Unknown method '{method}'. Known: {', '.join(experiment_dirs)}")
        exp_dir = resolve_under_root(project_root, Path(experiment_dirs[method]))
        ckpt_dir = exp_dir / "checkpoints"
        final_ckpt = exp_dir / "checkpoint_final.pt"

        numeric: dict[int, Path] = {}
        if ckpt_dir.exists():
            for path in sorted(ckpt_dir.glob("*.pt")):
                match = re.fullmatch(r"(\d+)\.pt", path.name)
                if match:
                    numeric[int(match.group(1))] = path

        if step_tokens is None:
            for step in sorted(numeric):
                points.append(CkptPoint(method=method, step=step, ckpt=numeric[step]))
            if final_ckpt.exists():
                points.append(CkptPoint(method=method, step=final_step, ckpt=final_ckpt, is_final=True))
            continue

        for token in step_tokens:
            if token.lower() == "final":
                if not final_ckpt.exists():
                    raise FileNotFoundError(f"Missing final checkpoint for {method}: {final_ckpt}")
                points.append(CkptPoint(method=method, step=final_step, ckpt=final_ckpt, is_final=True))
                continue
            step = int(token)
            ckpt = numeric.get(step)
            if ckpt is None:
                ckpt = ckpt_dir / f"{step:07d}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint for {method} step {step}: {ckpt}")
            points.append(CkptPoint(method=method, step=step, ckpt=ckpt))

    if not points:
        raise RuntimeError("No checkpoints found. Check methods, steps, and experiment directories.")
    return points


def run_command(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print("[cmd] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def eval_env() -> dict[str, str]:
    env = os.environ.copy()
    conda_prefix = env.get("CONDA_PREFIX")
    if not conda_prefix:
        return env

    conda_lib = str(Path(conda_prefix) / "lib")
    old_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = conda_lib if not old_ld else f"{conda_lib}:{old_ld}"

    libstdcpp = Path(conda_prefix) / "lib" / "libstdc++.so.6"
    if libstdcpp.exists():
        old_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = str(libstdcpp) if not old_preload else f"{libstdcpp}:{old_preload}"
    return env


def point_paths(out_root: Path, point: CkptPoint, num_samples: int, cfg_scale: float) -> tuple[Path, str, Path, Path]:
    step_dir = out_root / point.method / f"step_{point.step:07d}"
    tag = (
        f"places365_fidcurve_{point.method}_step{point.step:07d}_"
        f"cfg{cfg_tag(cfg_scale)}_{sample_count_tag(num_samples)}"
    )
    sample_npz = step_dir / f"samples_{tag}.npz"
    metric_json = metric_json_for_npz(sample_npz)
    return step_dir, tag, sample_npz, metric_json


def run_point(
    args: argparse.Namespace,
    point: CkptPoint,
    display_names: dict[str, str] | None = None,
) -> dict[str, object]:
    project_root = args.project_root
    out_root = resolve_under_root(project_root, args.out_root)
    config = resolve_under_root(project_root, args.config)
    ref_npz = resolve_under_root(project_root, args.ref_npz)
    inception_graph = resolve_under_root(project_root, args.inception_graph)

    step_dir, tag, sample_npz, metric_json = point_paths(
        out_root=out_root,
        point=point,
        num_samples=args.num_samples,
        cfg_scale=args.cfg_scale,
    )
    point_summary = step_dir / "point_summary.json"

    if not sample_npz.exists() or args.force_sample:
        sample_cmd = [
            sys.executable,
            "-u",
            "scripts/disploss_official_sit/sample_official_sit_npz.py",
            "--config",
            str(config),
            "--ckpt",
            str(point.ckpt),
            "--out_root",
            str(step_dir),
            "--tag",
            tag,
            "--num_samples",
            str(args.num_samples),
            "--batch_size",
            str(args.batch_size),
            "--vae_batch_size",
            str(args.vae_batch_size),
            "--vae_dtype",
            args.vae_dtype,
            "--seed",
            str(args.seed),
            "--cfg_scale",
            str(args.cfg_scale),
            "--num_steps",
            str(args.num_steps),
            "--label_mode",
            args.label_mode,
            "--official_time",
            "--forward_time",
            "--cfg_channels",
            "3",
            "--skip_fid",
            "--adm_eval_hint",
        ]
        if args.force_sample:
            sample_cmd.append("--force")
        run_command(sample_cmd, cwd=project_root)
    else:
        print(f"[skip] sample exists: {sample_npz}", flush=True)

    if not metric_json.exists() or args.force_eval:
        eval_cmd = [
            sys.executable,
            "-u",
            "scripts/disploss_official_sit/eval_adm_fid_official.py",
            "--sample_npz",
            str(sample_npz),
            "--ref_npz",
            str(ref_npz),
            "--inception_graph",
            str(inception_graph),
            "--out_json",
            str(metric_json),
            "--batch_size",
            str(args.fid_batch_size),
        ]
        run_command(eval_cmd, cwd=project_root, env=eval_env())
    else:
        print(f"[skip] metrics exist: {metric_json}", flush=True)

    metrics = json.loads(metric_json.read_text())
    row: dict[str, object] = {
        "method": point.method,
        "display_name": (display_names or DISPLAY_NAMES).get(point.method, point.method),
        "step": point.step,
        "is_final": point.is_final,
        "ckpt": str(point.ckpt),
        "num_samples": int(metrics.get("num_samples", args.num_samples)),
        "fid": float(metrics["fid"]),
        "sfid": float(metrics["sfid"]),
        "inception_score": float(metrics["inception_score"]),
        "sample_npz": str(sample_npz),
        "metric_json": str(metric_json),
    }
    point_summary.write_text(json.dumps(row, indent=2))
    print(
        f"[point] {point.method} step={point.step} "
        f"FID={row['fid']:.4f} sFID={row['sfid']:.4f} IS={row['inception_score']:.4f}",
        flush=True,
    )
    return row


def collect_existing_rows(out_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(out_root.glob("*/step_*/point_summary.json")):
        try:
            rows.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[warn] cannot read {path}: {exc}", flush=True)
    rows.sort(key=lambda row: (str(row["method"]), int(row["step"])))
    return rows


def write_tables(out_root: Path, rows: list[dict[str, object]]) -> tuple[Path, Path]:
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "fid_curve.csv"
    json_path = out_root / "fid_curve.json"
    fields = [
        "method",
        "display_name",
        "step",
        "is_final",
        "num_samples",
        "fid",
        "sfid",
        "inception_score",
        "ckpt",
        "sample_npz",
        "metric_json",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    json_path.write_text(json.dumps(rows, indent=2))
    print(f"[table] wrote {csv_path}", flush=True)
    print(f"[table] wrote {json_path}", flush=True)
    return csv_path, json_path


def rows_by_method(rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["method"]), []).append(row)
    for method_rows in grouped.values():
        method_rows.sort(key=lambda row: int(row["step"]))
    return grouped


def ordered_methods(grouped: dict[str, list[dict[str, object]]]) -> list[str]:
    preferred = ["baseline", "disperse", "mcrr", "mcrr_lam003"]
    return [method for method in preferred if method in grouped] + sorted(set(grouped) - set(preferred))


def row_display_names(rows: list[dict[str, object]]) -> dict[str, str]:
    return {str(row["method"]): str(row.get("display_name") or row["method"]) for row in rows}


def plot_with_matplotlib(out_root: Path, rows: list[dict[str, object]]) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on server env
        print(f"[plot] matplotlib unavailable, using SVG fallback: {exc}", flush=True)
        return None

    grouped = rows_by_method(rows)
    display_names = row_display_names(rows)
    png_path = out_root / "fid_curve.png"
    plt.figure(figsize=(8.5, 5.2))
    for method in ordered_methods(grouped):
        method_rows = grouped.get(method)
        if not method_rows:
            continue
        x = [int(row["step"]) for row in method_rows]
        y = [float(row["fid"]) for row in method_rows]
        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            label=display_names.get(method, method),
            color=COLORS.get(method),
        )
    plt.xlabel("Training step")
    plt.ylabel("FID lower is better")
    plt.title("Places365 ADM FID During Fine-Tuning")
    plt.grid(True, alpha=0.28)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=220)
    plt.close()
    print(f"[plot] wrote {png_path}", flush=True)
    return png_path


def svg_text(x: float, y: float, text: str, size: int = 12, anchor: str = "middle") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
        f'font-family="Arial, sans-serif" text-anchor="{anchor}">{text}</text>'
    )


def plot_svg(out_root: Path, rows: list[dict[str, object]]) -> Path:
    svg_path = out_root / "fid_curve.svg"
    grouped = rows_by_method(rows)
    display_names = row_display_names(rows)
    all_steps = [int(row["step"]) for row in rows]
    all_fids = [float(row["fid"]) for row in rows]
    width, height = 960, 600
    left, right, top, bottom = 86, 28, 52, 82
    plot_w = width - left - right
    plot_h = height - top - bottom
    min_x, max_x = min(all_steps), max(all_steps)
    min_y, max_y = min(all_fids), max(all_fids)
    y_pad = max((max_y - min_y) * 0.12, 0.02)
    min_y -= y_pad
    max_y += y_pad

    def sx(step: int) -> float:
        if max_x == min_x:
            return left + plot_w / 2
        return left + (step - min_x) / (max_x - min_x) * plot_w

    def sy(fid: float) -> float:
        if max_y == min_y:
            return top + plot_h / 2
        return top + (max_y - fid) / (max_y - min_y) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 28, "Places365 ADM FID During Fine-Tuning", 20),
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
    ]

    for i in range(6):
        value = min_y + (max_y - min_y) * i / 5
        y = sy(value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(svg_text(left - 10, y + 4, f"{value:.2f}", 11, "end"))

    x_ticks = sorted(set(all_steps))
    if len(x_ticks) > 8:
        stride = max(1, len(x_ticks) // 7)
        x_ticks = x_ticks[::stride]
        if max(all_steps) not in x_ticks:
            x_ticks.append(max(all_steps))
    for step in x_ticks:
        x = sx(step)
        parts.append(f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 5}" stroke="#333"/>')
        parts.append(svg_text(x, top + plot_h + 24, str(step), 11))

    parts.append(svg_text(width / 2, height - 26, "Training step", 13))
    parts.append(
        f'<text x="22" y="{top + plot_h / 2:.1f}" font-size="13" font-family="Arial, sans-serif" '
        'text-anchor="middle" transform="rotate(-90 22 '
        f'{top + plot_h / 2:.1f})">FID lower is better</text>'
    )

    legend_x = left + plot_w - 150
    legend_y = top + 18
    for idx, method in enumerate(ordered_methods(grouped)):
        method_rows = grouped.get(method)
        if not method_rows:
            continue
        color = COLORS.get(method, "#333")
        points = " ".join(f"{sx(int(row['step'])):.1f},{sy(float(row['fid'])):.1f}" for row in method_rows)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for row in method_rows:
            parts.append(
                f'<circle cx="{sx(int(row["step"])):.1f}" cy="{sy(float(row["fid"])):.1f}" '
                f'r="4.2" fill="{color}"/>'
            )
        y = legend_y + idx * 24
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 24}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        parts.append(svg_text(legend_x + 32, y + 4, display_names.get(method, method), 12, "start"))

    parts.append("</svg>")
    svg_path.write_text("\n".join(parts))
    print(f"[plot] wrote {svg_path}", flush=True)
    return svg_path


def plot(out_root: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        print("[plot] no rows, skip", flush=True)
        return
    plot_with_matplotlib(out_root, rows)
    plot_svg(out_root, rows)


def main() -> None:
    args = parse_args()
    project_root = args.project_root
    out_root = resolve_under_root(project_root, args.out_root)
    experiment_dirs = dict(EXPERIMENT_DIRS)
    experiment_dirs.update(parse_assignments(args.experiment, "--experiment"))
    display_names = dict(DISPLAY_NAMES)
    display_names.update(parse_assignments(args.display_name, "--display_name"))

    if args.plot_only:
        rows = collect_existing_rows(out_root)
        write_tables(out_root, rows)
        plot(out_root, rows)
        return

    methods = split_csv(args.methods)
    points = discover_points(
        project_root,
        methods,
        args.steps,
        args.final_step,
        experiment_dirs=experiment_dirs,
    )
    print("[points]", flush=True)
    for point in points:
        print(f"  {point.method:8s} step={point.step:07d} ckpt={point.ckpt}", flush=True)

    rows: list[dict[str, object]] = []
    for point in points:
        rows.append(run_point(args, point, display_names=display_names))
        all_rows = collect_existing_rows(out_root)
        write_tables(out_root, all_rows)
        plot(out_root, all_rows)

    rows = collect_existing_rows(out_root)
    write_tables(out_root, rows)
    plot(out_root, rows)
    print("[done] FID curve evaluation complete", flush=True)


if __name__ == "__main__":
    main()
