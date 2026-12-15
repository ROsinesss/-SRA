"""Summarize DispLoss paper reproduction eval outputs."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = PROJECT_ROOT / "results" / "eval_disploss_paper_repro"
RESULT_JSON = EVAL_ROOT / "results.json"


def main() -> None:
    if not RESULT_JSON.exists():
        raise SystemExit(f"Missing result file: {RESULT_JSON}")

    data = json.loads(RESULT_JSON.read_text())
    rows = []
    for tag, item in sorted(data.items()):
        rows.append(
            {
                "tag": tag,
                "fid": item.get("fid"),
                "is_mean": item.get("is_mean"),
                "is_std": item.get("is_std"),
                "num_samples": item.get("num_samples"),
                "cfg_scale": item.get("cfg_scale"),
                "num_steps": item.get("num_steps"),
                "epoch": item.get("epoch"),
                "ckpt": item.get("ckpt"),
            }
        )

    print("\nDispLoss paper reproduction summary")
    print("=" * 96)
    print(f"{'tag':48s} {'FID':>9s} {'IS':>12s} {'N':>8s} {'steps':>7s} {'cfg':>5s}")
    print("-" * 96)
    for row in rows:
        fid = row["fid"]
        is_mean = row["is_mean"]
        is_std = row["is_std"]
        is_text = "n/a" if is_mean is None else f"{is_mean:.3f}+/-{is_std:.3f}"
        fid_text = "n/a" if fid is None else f"{fid:.4f}"
        print(
            f"{row['tag'][:48]:48s} {fid_text:>9s} {is_text:>12s} "
            f"{str(row['num_samples']):>8s} {str(row['num_steps']):>7s} {str(row['cfg_scale']):>5s}"
        )
    print("=" * 96)
    print(f"Source: {RESULT_JSON}")


if __name__ == "__main__":
    main()
