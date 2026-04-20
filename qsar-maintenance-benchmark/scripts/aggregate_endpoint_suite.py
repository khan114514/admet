#!/usr/bin/env python3
"""Aggregate per-endpoint benchmark outputs into cross-endpoint summary tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate the generated endpoint suite results.")
    parser.add_argument(
        "--suite-manifest",
        default=str(PROJECT_ROOT / "results" / "manifests" / "latest_endpoint_suite_runs.json"),
        help="JSON manifest created by run_generated_endpoint_suite.py.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "chembl36_suite"),
        help="Directory for aggregate outputs.",
    )
    return parser.parse_args()


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    suite_manifest = Path(args.suite_manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_json(suite_manifest)
    endpoint_rows = []
    step_rows = []
    for item in records:
        run_dir = Path(item["run_dir"])
        endpoint_name = Path(item["config_name"]).stem
        aggregate_path = run_dir / "aggregate_metrics.tsv"
        step_path = run_dir / "step_metrics.tsv"
        drift_path = run_dir / "drift_metrics.tsv"
        aggregate_frame = pd.read_csv(aggregate_path, sep="\t")
        aggregate_frame.insert(0, "endpoint_id", endpoint_name)
        aggregate_frame.insert(1, "run_dir", str(run_dir))
        endpoint_rows.append(aggregate_frame)

        step_frame = pd.read_csv(step_path, sep="\t")
        step_frame.insert(0, "endpoint_id", endpoint_name)
        if drift_path.exists():
            drift_frame = pd.read_csv(drift_path, sep="\t")
            step_frame = step_frame.merge(drift_frame, on=["window_index", "window_id"], how="left")
        step_rows.append(step_frame)

    endpoint_frame = pd.concat(endpoint_rows, ignore_index=True)
    step_frame = pd.concat(step_rows, ignore_index=True)

    endpoint_frame.to_csv(output_dir / "endpoint_strategy_summary.tsv", sep="\t", index=False)
    step_frame.to_csv(output_dir / "endpoint_step_summary.tsv", sep="\t", index=False)

    overview = (
        endpoint_frame.groupby("strategy", dropna=False)
        .agg(
            endpoints=("endpoint_id", "nunique"),
            mean_fp_roc_auc=("mean_fp_roc_auc", "mean"),
            mean_bp_roc_auc=("mean_bp_roc_auc", "mean"),
            mean_ood_roc_auc=("mean_ood_roc_auc", "mean"),
            mean_time_relative_to_full_retrain=("time_relative_to_full_retrain", "mean"),
            mean_storage_relative_to_full_retrain=("storage_relative_to_full_retrain", "mean"),
        )
        .reset_index()
        .sort_values("mean_fp_roc_auc", ascending=False)
    )
    overview.to_csv(output_dir / "strategy_overview.tsv", sep="\t", index=False)

    # Best strategy by endpoint on forward performance and OOD.
    fp_best = endpoint_frame.sort_values(["endpoint_id", "mean_fp_roc_auc"], ascending=[True, False]).groupby("endpoint_id").head(1)
    ood_best = endpoint_frame.sort_values(["endpoint_id", "mean_ood_roc_auc"], ascending=[True, False]).groupby("endpoint_id").head(1)
    fp_best.to_csv(output_dir / "best_by_endpoint_fp.tsv", sep="\t", index=False)
    ood_best.to_csv(output_dir / "best_by_endpoint_ood.tsv", sep="\t", index=False)

    # Relationship between drift and gap to full retrain at each step.
    full_retrain_steps = (
        step_frame[step_frame["strategy_type"] == "full_retrain"][["endpoint_id", "window_index", "fp_roc_auc", "ood_roc_auc"]]
        .rename(columns={"fp_roc_auc": "full_retrain_fp_roc_auc", "ood_roc_auc": "full_retrain_ood_roc_auc"})
    )
    gap_frame = step_frame.merge(full_retrain_steps, on=["endpoint_id", "window_index"], how="left")
    gap_frame["fp_gap_to_full_retrain"] = gap_frame["fp_roc_auc"] - gap_frame["full_retrain_fp_roc_auc"]
    gap_frame["ood_gap_to_full_retrain"] = gap_frame["ood_roc_auc"] - gap_frame["full_retrain_ood_roc_auc"]
    gap_frame.to_csv(output_dir / "step_gap_vs_drift.tsv", sep="\t", index=False)

    summary = {
        "suite_manifest": str(suite_manifest),
        "output_dir": str(output_dir),
        "num_endpoints": int(endpoint_frame["endpoint_id"].nunique()),
        "num_rows_endpoint_strategy_summary": int(len(endpoint_frame)),
        "num_rows_endpoint_step_summary": int(len(step_frame)),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    markdown_lines = [
        "# ChEMBL 36 Endpoint Suite Overview",
        "",
        "| strategy | endpoints | mean_fp_roc_auc | mean_bp_roc_auc | mean_ood_roc_auc | mean_time_relative_to_full_retrain | mean_storage_relative_to_full_retrain |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in overview.iterrows():
        markdown_lines.append(
            "| %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f |"
            % (
                row["strategy"],
                int(row["endpoints"]),
                float(row["mean_fp_roc_auc"]),
                float(row["mean_bp_roc_auc"]),
                float(row["mean_ood_roc_auc"]),
                float(row["mean_time_relative_to_full_retrain"]),
                float(row["mean_storage_relative_to_full_retrain"]),
            )
        )
    (output_dir / "overview.md").write_text("\n".join(markdown_lines), encoding="utf-8")
    print("Wrote aggregate outputs under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
