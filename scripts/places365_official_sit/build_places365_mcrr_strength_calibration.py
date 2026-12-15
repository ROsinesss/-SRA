#!/usr/bin/env python3
"""Combine the matched seed-0 final-10K MCRR strength calibration evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


EXPECTED_STEP = 70440
EXPECTED_NUM_SAMPLES = 10000
EXPECTED_TIMESTEPS = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.999]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam0003_metric_json", required=True)
    parser.add_argument("--lam0003_geometry_json", required=True)
    parser.add_argument("--loss_ratio_json", required=True)
    parser.add_argument("--existing_fid_csv", required=True)
    parser.add_argument("--existing_lam003_fid_csv", required=True)
    parser.add_argument("--existing_geometry_json", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    return parser.parse_args()


def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text())


def final_fid_row(path: str, method: str) -> dict:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    matched = [
        row
        for row in rows
        if row.get("method") == method and row.get("is_final", "").lower() == "true"
    ]
    if len(matched) != 1:
        raise RuntimeError(f"expected one final row for method={method} in {path}, got {len(matched)}")
    row = matched[0]
    if int(row["step"]) != EXPECTED_STEP or int(row["num_samples"]) != EXPECTED_NUM_SAMPLES:
        raise RuntimeError(f"unmatched final-10K row in {path}: {row}")
    result = {
        "step": int(row["step"]),
        "num_samples": int(row["num_samples"]),
        "fid": float(row["fid"]),
        "sfid": float(row["sfid"]),
        "inception_score": float(row["inception_score"]),
    }
    if not all(np.isfinite(result[key]) for key in ("fid", "sfid", "inception_score")):
        raise RuntimeError(f"non-finite metric for method={method} in {path}: {result}")
    return result


def geometry_row(payload: dict, model_label: str) -> dict:
    config = payload.get("config", {})
    checks = {
        "samples_per_class": 16,
        "subspace_k": 30,
        "seed": 42,
        "noise_seed": 1234,
    }
    mismatches = [
        f"{key}={config.get(key)!r} expected={expected!r}"
        for key, expected in checks.items()
        if config.get(key) != expected
    ]
    layers = [int(layer) for layer in config.get("layers", [])]
    if 2 not in layers:
        mismatches.append(f"layers={layers!r} does not contain layer 2")
    timesteps = [float(value) for value in config.get("timesteps", [])]
    if timesteps != EXPECTED_TIMESTEPS:
        mismatches.append(f"timesteps={timesteps!r} expected={EXPECTED_TIMESTEPS!r}")
    if mismatches:
        raise RuntimeError(
            f"unmatched geometry protocol for {model_label}: " + "; ".join(mismatches)
        )
    try:
        layer = payload["models"][model_label]["layers"]["2"]
    except KeyError as exc:
        raise KeyError(f"missing model/layer geometry for {model_label}") from exc
    timestep_rows = list(layer["timesteps"].values())
    if len(timestep_rows) != 7:
        raise RuntimeError(f"expected seven timesteps for {model_label}, got {len(timestep_rows)}")
    return {
        "mean_erank": float(np.mean([row["erank"] for row in timestep_rows])),
        "mean_energy_top30": float(np.mean([row["energy_top30"] for row in timestep_rows])),
        "mean_cka_to_init": float(np.mean([row["cka_to_init"] for row in timestep_rows])),
        "cross_t_overlap": float(layer["cross_t_overlap_offdiag_mean"]),
    }


def ratio_row(payload: dict, label: str, expected_lambda: float) -> dict:
    try:
        result = payload["results"][label]
    except KeyError as exc:
        raise KeyError(f"missing loss-ratio result for {label}") from exc
    metadata = result.get("metadata", {})
    mismatches = []
    if int(metadata.get("step", -1)) != EXPECTED_STEP:
        mismatches.append(f"step={metadata.get('step')!r}")
    recorded_seed = metadata.get("seed")
    if recorded_seed is None:
        if metadata.get("expected_seed") != 0:
            mismatches.append(f"expected_seed={metadata.get('expected_seed')!r}")
        if metadata.get("seed_status") != "missing_assumed_from_run_provenance":
            mismatches.append(f"seed_status={metadata.get('seed_status')!r}")
    elif int(recorded_seed) != 0:
        mismatches.append(f"seed={recorded_seed!r}")
    observed_lambda = float(metadata.get("lambda", float("nan")))
    if not np.isclose(observed_lambda, expected_lambda, rtol=0.0, atol=1e-12):
        mismatches.append(f"lambda={observed_lambda!r} expected={expected_lambda!r}")
    if mismatches:
        raise RuntimeError(f"unmatched loss-ratio metadata for {label}: " + "; ".join(mismatches))
    values = {
        "posthoc_reg_to_diff_mean": float(result["summary"]["reg_to_diff_mean"]),
        "posthoc_reg_to_diff_ratio_of_means": float(
            result["summary"]["ratio_of_mean_regularizer_to_mean_diff"]
        ),
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise RuntimeError(f"non-finite loss ratio for {label}: {values}")
    return values


def main() -> None:
    args = parse_args()
    metric_0003 = load_json(args.lam0003_metric_json)
    if int(metric_0003["num_samples"]) != EXPECTED_NUM_SAMPLES:
        raise RuntimeError("lambda=0.003 metric JSON is not a 10K evaluation")
    for key in ("fid", "sfid", "inception_score"):
        if not np.isfinite(float(metric_0003[key])):
            raise RuntimeError(f"lambda=0.003 metric {key} is not finite: {metric_0003[key]!r}")

    existing_fid = {
        "0": final_fid_row(args.existing_fid_csv, "baseline"),
        "0.01": final_fid_row(args.existing_fid_csv, "mcrr"),
        "0.03": final_fid_row(args.existing_lam003_fid_csv, "mcrr_lam003"),
    }
    existing_geometry = load_json(args.existing_geometry_json)
    new_geometry = load_json(args.lam0003_geometry_json)
    loss_ratios = load_json(args.loss_ratio_json)
    if loss_ratios.get("audit_type") != "posthoc_fixed_batch_checkpoint_loss_ratio":
        raise RuntimeError("unexpected loss-ratio audit type")
    if loss_ratios.get("training_log_reconstruction") is not False:
        raise RuntimeError("loss-ratio evidence must be explicitly marked as post-hoc")

    rows = []
    definitions = [
        ("0", "baseline", None, existing_geometry, "places_baseline"),
        ("0.003", "mcrr", "lambda_0p003", new_geometry, "places_mcrr_lam0003_seed0"),
        ("0.01", "mcrr", "lambda_0p01", existing_geometry, "places_mcrr_lam001"),
        ("0.03", "mcrr", "lambda_0p03", existing_geometry, "places_mcrr_lam003_overreg"),
    ]
    for lambda_text, method, ratio_label, geometry_payload, geometry_label in definitions:
        if lambda_text == "0.003":
            fid = {
                "step": 70440,
                "num_samples": int(metric_0003["num_samples"]),
                "fid": float(metric_0003["fid"]),
                "sfid": float(metric_0003["sfid"]),
                "inception_score": float(metric_0003["inception_score"]),
            }
        else:
            fid = existing_fid[lambda_text]
        geometry = geometry_row(geometry_payload, geometry_label)
        ratio = (
            {
                "posthoc_reg_to_diff_mean": 0.0,
                "posthoc_reg_to_diff_ratio_of_means": 0.0,
            }
            if ratio_label is None
            else ratio_row(loss_ratios, ratio_label, float(lambda_text))
        )
        rows.append(
            {
                "method": method,
                "lambda": lambda_text,
                "training_seed": 0,
                "step": fid["step"],
                "num_samples": fid["num_samples"],
                "sampling_seed": 42,
                "fid": fid["fid"],
                "sfid": fid["sfid"],
                "inception_score": fid["inception_score"],
                **geometry,
                **ratio,
            }
        )

    baseline_fid = rows[0]["fid"]
    for row in rows:
        row["fid_delta_vs_baseline"] = row["fid"] - baseline_fid

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "table_role": "seed0_exploratory_final_checkpoint_strength_calibration",
                "matched_protocol": {
                    "training_seed": 0,
                    "step": 70440,
                    "num_samples": 10000,
                    "sampling_seed": 42,
                    "geometry_layer": 2,
                    "geometry_timesteps": [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.999],
                    "geometry_samples_per_class": 16,
                    "geometry_subspace_k": 30,
                },
                "loss_ratio_note": loss_ratios.get("note"),
                "sources": vars(args),
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"[done] wrote {out_csv}")
    print(f"[done] wrote {out_json}")
    for row in rows:
        print(
            f"[row] lambda={row['lambda']:>5} FID={row['fid']:.4f} "
            f"eRank={row['mean_erank']:.2f} cross_t={row['cross_t_overlap']:.3f} "
            f"posthoc_reg_ratio={row['posthoc_reg_to_diff_ratio_of_means']:.3f}"
        )


if __name__ == "__main__":
    main()
