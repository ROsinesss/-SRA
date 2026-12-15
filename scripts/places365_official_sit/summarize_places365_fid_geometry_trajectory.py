#!/usr/bin/env python3
"""Merge Places365 geometry trajectories with ADM FID curves."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


METHOD_ALIASES = {
    "baseline": ("baseline", "Baseline"),
    "disperse": ("disperse", "Disperse"),
    "mcrr001": ("mcrr", "MCRR lambda=0.01"),
    "mcrr010": ("mcrr", "MCRR lambda=0.01"),
    "mcrr": ("mcrr", "MCRR lambda=0.01"),
    "mcrr003": ("mcrr_lam003", "MCRR lambda=0.03"),
    "mcrr_lam003": ("mcrr_lam003", "MCRR lambda=0.03"),
    "rho005": ("mcrr_budget_rho005", "Budget MCRR rho=0.05"),
    "rho010": ("mcrr_budget_rho010", "Budget MCRR rho=0.10"),
    "rho025": ("mcrr_budget_rho025", "Budget MCRR rho=0.25"),
}

COLORS = {
    "baseline": "#2f5d9f",
    "disperse": "#c05a28",
    "mcrr": "#23805a",
    "mcrr_lam003": "#7a3c9a",
    "mcrr_budget_rho005": "#2f8f83",
    "mcrr_budget_rho010": "#6aa84f",
    "mcrr_budget_rho025": "#1f9bb4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry_json", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--layer", default="2")
    parser.add_argument("--fid_csv", type=Path, action="append", default=[])
    parser.add_argument("--fid_json", type=Path, action="append", default=[])
    parser.add_argument("--write_plots", action="store_true")
    return parser.parse_args()


def parse_label(label: str) -> tuple[str, str, int] | None:
    if label == "init_disploss_imagenet":
        return None
    match = re.fullmatch(r"(?P<tag>.+?)_(?:s|step)(?P<step>\d+)", label)
    if not match:
        return None
    tag = match.group("tag")
    step = int(match.group("step"))
    method, display = METHOD_ALIASES.get(tag, (tag, tag))
    return method, display, step


def read_fid_rows(args: argparse.Namespace) -> dict[tuple[str, int], dict[str, object]]:
    by_key: dict[tuple[str, int], dict[str, object]] = {}

    for path in args.fid_csv:
        if not path.exists():
            print(f"[warn] missing fid_csv: {path}", flush=True)
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                method = str(row.get("method", ""))
                step_text = str(row.get("step", ""))
                if not method or not step_text:
                    continue
                by_key[(method, int(float(step_text)))] = row
        print(f"[fid] loaded CSV {path}", flush=True)

    for path in args.fid_json:
        if not path.exists():
            print(f"[warn] missing fid_json: {path}", flush=True)
            continue
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = [rows]
        for row in rows:
            method = str(row.get("method", ""))
            step = row.get("step")
            if method and step is not None:
                by_key[(method, int(step))] = row
        print(f"[fid] loaded JSON {path}", flush=True)

    return by_key


def mean_timestep_metric(timesteps: dict, key: str) -> float:
    values = []
    for row in timesteps.values():
        value = row.get(key)
        if value is not None:
            values.append(float(value))
    return float(np.mean(values)) if values else float("nan")


def timestep_value(timesteps: dict, t_key: str, key: str) -> float:
    if t_key not in timesteps:
        return float("nan")
    value = timesteps[t_key].get(key)
    return float(value) if value is not None else float("nan")


def build_rows(geometry: dict, fid_by_key: dict[tuple[str, int], dict[str, object]], layer: str) -> list[dict[str, object]]:
    rows = []
    for label, model_info in geometry["models"].items():
        parsed = parse_label(label)
        if parsed is None:
            continue
        method, display, step = parsed
        layer_info = model_info.get("layers", {}).get(str(layer))
        if not layer_info:
            continue

        timesteps = layer_info.get("timesteps", {})
        fid = fid_by_key.get((method, step), {})
        row = {
            "label": label,
            "method": method,
            "display_name": display,
            "step": step,
            "fid": fid.get("fid", ""),
            "sfid": fid.get("sfid", ""),
            "inception_score": fid.get("inception_score", ""),
            "mean_erank": mean_timestep_metric(timesteps, "erank"),
            "mean_energy_top30": mean_timestep_metric(timesteps, "energy_top30"),
            "mean_cka_to_init": mean_timestep_metric(timesteps, "cka_to_init"),
            "mean_topV_overlap_to_init": mean_timestep_metric(timesteps, "topV_overlap_to_init"),
            "cross_t_overlap": float(layer_info.get("cross_t_overlap_offdiag_mean", float("nan"))),
            "cross_t_overlap_min": float(layer_info.get("cross_t_overlap_offdiag_min", float("nan"))),
            "cross_t_overlap_max": float(layer_info.get("cross_t_overlap_offdiag_max", float("nan"))),
            "erank_t0": timestep_value(timesteps, "0.0", "erank"),
            "erank_t005": timestep_value(timesteps, "0.05", "erank"),
            "erank_t01": timestep_value(timesteps, "0.1", "erank"),
            "erank_t025": timestep_value(timesteps, "0.25", "erank"),
            "erank_t05": timestep_value(timesteps, "0.5", "erank"),
            "energy_top30_t005": timestep_value(timesteps, "0.05", "energy_top30"),
            "cka_to_init_t005": timestep_value(timesteps, "0.05", "cka_to_init"),
        }
        rows.append(row)

    rows.sort(key=lambda row: (str(row["method"]), int(row["step"])))
    return rows


def as_float(row: dict[str, object], key: str) -> float:
    value = row.get(key, "")
    if value == "" or value is None:
        return float("nan")
    return float(value)


def pearson(xs: list[float], ys: list[float]) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    x = x[mask]
    y = y[mask]
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom <= 0:
        return float("nan")
    return float((x @ y) / denom)


def ranks(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr)
    out = np.empty_like(arr)
    out[order] = np.arange(len(arr), dtype=np.float64)
    return out.tolist()


def spearman(xs: list[float], ys: list[float]) -> float:
    mask = [math.isfinite(x) and math.isfinite(y) for x, y in zip(xs, ys)]
    x = [x for x, keep in zip(xs, mask) if keep]
    y = [y for y, keep in zip(ys, mask) if keep]
    if len(x) < 3:
        return float("nan")
    return pearson(ranks(x), ranks(y))


def write_rows(out_dir: Path, rows: list[dict[str, object]]) -> Path:
    path = out_dir / "fid_geometry_trajectory.csv"
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "fid_geometry_trajectory.json").write_text(json.dumps(rows, indent=2))
    print(f"[table] wrote {path}", flush=True)
    return path


def format_value(value: float, digits: int = 4) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}"


def write_markdown(out_dir: Path, rows: list[dict[str, object]]) -> Path:
    metrics = ["mean_erank", "mean_energy_top30", "cross_t_overlap", "mean_cka_to_init"]
    lines = [
        "# Places365 FID-Geometry Trajectory Summary",
        "",
        "This file is generated from ADM FID curves and layer-wise geometry analysis.",
        "",
        "## Correlations",
        "",
        "| metric | Pearson with FID | Spearman with FID |",
        "|---|---:|---:|",
    ]

    fids = [as_float(row, "fid") for row in rows]
    for metric in metrics:
        xs = [as_float(row, metric) for row in rows]
        lines.append(
            f"| {metric} | {format_value(pearson(xs, fids))} | {format_value(spearman(xs, fids))} |"
        )

    lines.extend(["", "## Method Trajectories", ""])
    by_method: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_method.setdefault(str(row["method"]), []).append(row)

    for method, method_rows in sorted(by_method.items()):
        method_rows = sorted(method_rows, key=lambda row: int(row["step"]))
        name = str(method_rows[0]["display_name"])
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| step | FID | sFID | mean erank | E_top30 | cross-t | CKA init |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for row in method_rows:
            lines.append(
                "| "
                f"{int(row['step'])} | "
                f"{format_value(as_float(row, 'fid'))} | "
                f"{format_value(as_float(row, 'sfid'))} | "
                f"{format_value(as_float(row, 'mean_erank'), 2)} | "
                f"{format_value(as_float(row, 'mean_energy_top30'), 3)} | "
                f"{format_value(as_float(row, 'cross_t_overlap'), 3)} | "
                f"{format_value(as_float(row, 'mean_cka_to_init'), 3)} |"
            )
        lines.append("")

    path = out_dir / "trajectory_summary.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"[summary] wrote {path}", flush=True)
    return path


def plot_rows(out_dir: Path, rows: list[dict[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] matplotlib unavailable: {exc}", flush=True)
        return

    def grouped() -> dict[str, list[dict[str, object]]]:
        groups: dict[str, list[dict[str, object]]] = {}
        for row in rows:
            if not math.isfinite(as_float(row, "fid")):
                continue
            groups.setdefault(str(row["method"]), []).append(row)
        for group_rows in groups.values():
            group_rows.sort(key=lambda row: int(row["step"]))
        return groups

    groups = grouped()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    scatter_specs = [
        ("mean_erank", "Mean effective rank"),
        ("cross_t_overlap", "Cross-timestep overlap"),
        ("mean_cka_to_init", "Mean CKA to init"),
    ]
    for ax, (key, xlabel) in zip(axes, scatter_specs):
        for method, group_rows in groups.items():
            x = [as_float(row, key) for row in group_rows]
            y = [as_float(row, "fid") for row in group_rows]
            ax.scatter(x, y, s=32, label=str(group_rows[0]["display_name"]), color=COLORS.get(method))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("FID")
        ax.grid(True, alpha=0.28)
    axes[0].legend(fontsize=8)
    fig.suptitle("Places365 FID vs Representation Geometry")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_fid_vs_geometry.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    series_specs = [
        ("fid", "FID"),
        ("mean_erank", "Mean effective rank"),
        ("cross_t_overlap", "Cross-timestep overlap"),
    ]
    for ax, (key, ylabel) in zip(axes, series_specs):
        for method, group_rows in groups.items():
            x = [int(row["step"]) for row in group_rows]
            y = [as_float(row, key) for row in group_rows]
            ax.plot(x, y, marker="o", linewidth=1.8, label=str(group_rows[0]["display_name"]), color=COLORS.get(method))
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.28)
    axes[0].legend(fontsize=8)
    fig.suptitle("Places365 Training Trajectories")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_step_trajectories.png", dpi=180)
    plt.close(fig)

    print(f"[plot] wrote {out_dir / 'fig_fid_vs_geometry.png'}", flush=True)
    print(f"[plot] wrote {out_dir / 'fig_step_trajectories.png'}", flush=True)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    geometry = json.loads(args.geometry_json.read_text())
    fid_by_key = read_fid_rows(args)
    rows = build_rows(geometry, fid_by_key, layer=str(args.layer))
    if not rows:
        raise RuntimeError("No trajectory rows were built. Check labels and geometry_json.")
    write_rows(args.out_dir, rows)
    write_markdown(args.out_dir, rows)
    if args.write_plots:
        plot_rows(args.out_dir, rows)
    print(f"[done] rows={len(rows)} out_dir={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
