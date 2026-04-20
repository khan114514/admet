#!/usr/bin/env python3
"""Aggregate replay-fraction sensitivity runs into mean/std tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate replay-fraction sensitivity results.")
    parser.add_argument(
        "--suite-manifest",
        default=str(PROJECT_ROOT / "results" / "manifests" / "replay_fraction_sensitivity_runs.json"),
        help="Manifest created by run_replay_fraction_sensitivity.py.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "replay_fraction_sensitivity"),
        help="Output directory.",
    )
    return parser.parse_args()


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.suite_manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_json(manifest_path)
    endpoint_rows = []
    step_rows = []
    for item in records:
        run_dir = Path(item["run_dir"])
        endpoint_id = Path(item["config_name"]).stem
        aggregate_path = run_dir / "aggregate_metrics.tsv"
        step_path = run_dir / "step_metrics.tsv"
        drift_path = run_dir / "drift_metrics.tsv"

        aggregate_frame = pd.read_csv(aggregate_path, sep="\t")
        aggregate_frame.insert(0, "endpoint_id", endpoint_id)
        aggregate_frame.insert(1, "fraction", float(item["fraction"]))
        aggregate_frame.insert(2, "fraction_label", int(item["fraction_label"]))
        aggregate_frame.insert(3, "seed", int(item["seed"]))
        endpoint_rows.append(aggregate_frame)

        step_frame = pd.read_csv(step_path, sep="\t")
        step_frame.insert(0, "endpoint_id", endpoint_id)
        step_frame.insert(1, "fraction", float(item["fraction"]))
        step_frame.insert(2, "fraction_label", int(item["fraction_label"]))
        step_frame.insert(3, "seed", int(item["seed"]))
        if drift_path.exists():
            drift_frame = pd.read_csv(drift_path, sep="\t")
            step_frame = step_frame.merge(drift_frame, on=["window_index", "window_id"], how="left")
        step_rows.append(step_frame)

    endpoint_frame = pd.concat(endpoint_rows, ignore_index=True)
    step_frame = pd.concat(step_rows, ignore_index=True)
    endpoint_frame.to_csv(output_dir / "seed_endpoint_strategy_summary.tsv", sep="\t", index=False)
    step_frame.to_csv(output_dir / "seed_endpoint_step_summary.tsv", sep="\t", index=False)

    summary = (
        endpoint_frame.groupby(["fraction_label", "strategy"], dropna=False)
        .agg(
            seeds=("seed", "nunique"),
            endpoints=("endpoint_id", "nunique"),
            mean_fp_roc_auc=("mean_fp_roc_auc", "mean"),
            std_fp_roc_auc=("mean_fp_roc_auc", "std"),
            mean_bp_roc_auc=("mean_bp_roc_auc", "mean"),
            std_bp_roc_auc=("mean_bp_roc_auc", "std"),
            mean_ood_roc_auc=("mean_ood_roc_auc", "mean"),
            std_ood_roc_auc=("mean_ood_roc_auc", "std"),
            mean_time_relative_to_full_retrain=("time_relative_to_full_retrain", "mean"),
            std_time_relative_to_full_retrain=("time_relative_to_full_retrain", "std"),
        )
        .reset_index()
        .sort_values(["fraction_label", "mean_fp_roc_auc"], ascending=[True, False])
    )
    summary.to_csv(output_dir / "fraction_strategy_overview.tsv", sep="\t", index=False)

    pivot_rows = []
    for fraction_label, frac_frame in summary.groupby("fraction_label"):
        sub = frac_frame.set_index("strategy")
        chemotype_name = f"chemotype_coverage_replay_{fraction_label}"
        random_name = f"random_replay_{fraction_label}"
        scaffold_name = f"scaffold_replay_{fraction_label}"
        if chemotype_name not in sub.index:
            continue
        row = {
            "fraction_label": int(fraction_label),
            "chemotype_fp": float(sub.loc[chemotype_name, "mean_fp_roc_auc"]),
            "random_fp": float(sub.loc[random_name, "mean_fp_roc_auc"]) if random_name in sub.index else float("nan"),
            "scaffold_fp": float(sub.loc[scaffold_name, "mean_fp_roc_auc"]) if scaffold_name in sub.index else float("nan"),
        }
        row["chemotype_minus_random_fp"] = row["chemotype_fp"] - row["random_fp"]
        row["chemotype_minus_scaffold_fp"] = row["chemotype_fp"] - row["scaffold_fp"]
        pivot_rows.append(row)
    pd.DataFrame.from_records(pivot_rows).to_csv(output_dir / "fraction_pairwise_deltas.tsv", sep="\t", index=False)

    print("Wrote replay-fraction aggregate outputs under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
