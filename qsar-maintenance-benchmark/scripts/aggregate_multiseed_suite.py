#!/usr/bin/env python3
"""Aggregate multi-seed benchmark suite outputs into mean/std summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

STRATEGY_OVERVIEW_METRICS = [
    "mean_fp_roc_auc",
    "mean_bp_roc_auc",
    "mean_ood_roc_auc",
    "mean_time_relative_to_full_retrain",
    "mean_storage_relative_to_full_retrain",
]

STEP_METRICS = [
    "window_train_rows",
    "historical_train_rows",
    "training_seconds",
    "storage_bytes",
    "fp_accuracy",
    "fp_balanced_accuracy",
    "fp_mcc",
    "fp_roc_auc",
    "bp_accuracy",
    "bp_balanced_accuracy",
    "bp_mcc",
    "bp_roc_auc",
    "ood_accuracy",
    "ood_balanced_accuracy",
    "ood_mcc",
    "ood_roc_auc",
]

DRIFT_COLUMNS = [
    "current_train_rows",
    "historical_train_rows_y",
    "scaffold_novelty_rate",
    "nn_tanimoto_distance_mean",
    "mw_kl",
    "logp_kl",
    "tpsa_kl",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate a multi-seed endpoint suite manifest.")
    parser.add_argument(
        "--suite-manifest",
        default=str(PROJECT_ROOT / "results" / "manifests" / "latest_endpoint_suite_multiseed_runs.json"),
        help="JSON manifest created by run_multiseed_endpoint_suite.py.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "chembl36_suite_multiseed"),
        help="Directory for aggregate outputs.",
    )
    return parser.parse_args()


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [
        "_".join([str(part) for part in column if str(part)]) if isinstance(column, tuple) else str(column)
        for column in frame.columns
    ]
    return frame


def _build_gap_frame(step_frame: pd.DataFrame) -> pd.DataFrame:
    full_retrain_steps = (
        step_frame[step_frame["strategy_type"] == "full_retrain"][["endpoint_id", "window_index", "seed", "fp_roc_auc", "ood_roc_auc"]]
        .rename(columns={"fp_roc_auc": "full_retrain_fp_roc_auc", "ood_roc_auc": "full_retrain_ood_roc_auc"})
    )
    gap_frame = step_frame.merge(full_retrain_steps, on=["endpoint_id", "window_index", "seed"], how="left")
    gap_frame["fp_gap_to_full_retrain"] = gap_frame["fp_roc_auc"] - gap_frame["full_retrain_fp_roc_auc"]
    gap_frame["ood_gap_to_full_retrain"] = gap_frame["ood_roc_auc"] - gap_frame["full_retrain_ood_roc_auc"]
    return gap_frame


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
        seed = int(item["seed"])
        aggregate_path = run_dir / "aggregate_metrics.tsv"
        step_path = run_dir / "step_metrics.tsv"
        drift_path = run_dir / "drift_metrics.tsv"

        aggregate_frame = pd.read_csv(aggregate_path, sep="\t")
        aggregate_frame.insert(0, "endpoint_id", endpoint_name)
        aggregate_frame.insert(1, "seed", seed)
        aggregate_frame.insert(2, "run_dir", str(run_dir))
        endpoint_rows.append(aggregate_frame)

        step_frame = pd.read_csv(step_path, sep="\t")
        step_frame.insert(0, "endpoint_id", endpoint_name)
        step_frame.insert(1, "seed", seed)
        if drift_path.exists():
            drift_frame = pd.read_csv(drift_path, sep="\t")
            step_frame = step_frame.merge(drift_frame, on=["window_index", "window_id"], how="left")
        step_rows.append(step_frame)

    endpoint_frame = pd.concat(endpoint_rows, ignore_index=True)
    step_frame = pd.concat(step_rows, ignore_index=True)
    endpoint_frame.to_csv(output_dir / "seed_endpoint_strategy_summary.tsv", sep="\t", index=False)
    step_frame.to_csv(output_dir / "seed_endpoint_step_summary.tsv", sep="\t", index=False)

    strategy_overview_by_seed = (
        endpoint_frame.groupby(["seed", "strategy"], dropna=False)
        .agg(
            endpoints=("endpoint_id", "nunique"),
            mean_fp_roc_auc=("mean_fp_roc_auc", "mean"),
            mean_bp_roc_auc=("mean_bp_roc_auc", "mean"),
            mean_ood_roc_auc=("mean_ood_roc_auc", "mean"),
            mean_time_relative_to_full_retrain=("time_relative_to_full_retrain", "mean"),
            mean_storage_relative_to_full_retrain=("storage_relative_to_full_retrain", "mean"),
        )
        .reset_index()
        .sort_values(["seed", "mean_fp_roc_auc"], ascending=[True, False])
    )
    strategy_overview_by_seed.to_csv(output_dir / "strategy_overview_by_seed.tsv", sep="\t", index=False)

    overview_summary = (
        strategy_overview_by_seed.groupby("strategy", dropna=False)[STRATEGY_OVERVIEW_METRICS]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    overview_summary = _flatten_columns(overview_summary)
    overview_summary = overview_summary.rename(
        columns={
            "mean_fp_roc_auc_mean": "mean_fp_roc_auc",
            "mean_fp_roc_auc_std": "std_fp_roc_auc",
            "mean_bp_roc_auc_mean": "mean_bp_roc_auc",
            "mean_bp_roc_auc_std": "std_bp_roc_auc",
            "mean_ood_roc_auc_mean": "mean_ood_roc_auc",
            "mean_ood_roc_auc_std": "std_ood_roc_auc",
            "mean_time_relative_to_full_retrain_mean": "mean_time_relative_to_full_retrain",
            "mean_time_relative_to_full_retrain_std": "std_time_relative_to_full_retrain",
            "mean_storage_relative_to_full_retrain_mean": "mean_storage_relative_to_full_retrain",
            "mean_storage_relative_to_full_retrain_std": "std_storage_relative_to_full_retrain",
        }
    )
    overview_summary.to_csv(output_dir / "strategy_overview_mean_std.tsv", sep="\t", index=False)

    endpoint_summary = (
        endpoint_frame.groupby(["endpoint_id", "strategy"], dropna=False)
        .agg(
            seeds=("seed", "nunique"),
            mean_fp_roc_auc=("mean_fp_roc_auc", "mean"),
            std_fp_roc_auc=("mean_fp_roc_auc", "std"),
            mean_bp_roc_auc=("mean_bp_roc_auc", "mean"),
            std_bp_roc_auc=("mean_bp_roc_auc", "std"),
            mean_ood_roc_auc=("mean_ood_roc_auc", "mean"),
            std_ood_roc_auc=("mean_ood_roc_auc", "std"),
            mean_time_relative_to_full_retrain=("time_relative_to_full_retrain", "mean"),
            std_time_relative_to_full_retrain=("time_relative_to_full_retrain", "std"),
            mean_storage_relative_to_full_retrain=("storage_relative_to_full_retrain", "mean"),
            std_storage_relative_to_full_retrain=("storage_relative_to_full_retrain", "std"),
        )
        .reset_index()
    )
    endpoint_summary.to_csv(output_dir / "endpoint_strategy_mean_std.tsv", sep="\t", index=False)

    step_group_columns = ["endpoint_id", "window_index", "window_id", "strategy", "strategy_type"]
    step_metric_columns = [column for column in STEP_METRICS if column in step_frame.columns]
    drift_columns = [column for column in DRIFT_COLUMNS if column in step_frame.columns]

    step_mean_std = (
        step_frame.groupby(step_group_columns, dropna=False)[step_metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    step_mean_std = _flatten_columns(step_mean_std)
    if drift_columns:
        drift_mean = step_frame[step_group_columns + drift_columns].groupby(step_group_columns, dropna=False).mean().reset_index()
        step_mean_std = step_mean_std.merge(drift_mean, on=step_group_columns, how="left")
    step_mean_std.to_csv(output_dir / "endpoint_step_mean_std.tsv", sep="\t", index=False)

    step_mean_frame = (
        step_frame.groupby(step_group_columns, dropna=False)[step_metric_columns]
        .mean()
        .reset_index()
    )
    if drift_columns:
        drift_mean = step_frame[step_group_columns + drift_columns].groupby(step_group_columns, dropna=False).mean().reset_index()
        step_mean_frame = step_mean_frame.merge(drift_mean, on=step_group_columns, how="left")
    step_mean_frame.to_csv(output_dir / "endpoint_step_mean.tsv", sep="\t", index=False)

    gap_frame_by_seed = _build_gap_frame(step_frame)
    gap_frame_by_seed.to_csv(output_dir / "step_gap_vs_drift_by_seed.tsv", sep="\t", index=False)

    gap_frame_mean = _build_gap_frame(step_mean_frame.assign(seed=-1)).drop(columns=["seed"])
    gap_frame_mean.to_csv(output_dir / "step_gap_vs_drift_mean.tsv", sep="\t", index=False)

    summary = {
        "suite_manifest": str(suite_manifest),
        "output_dir": str(output_dir),
        "num_runs": int(len(records)),
        "num_seeds": int(endpoint_frame["seed"].nunique()),
        "num_endpoints": int(endpoint_frame["endpoint_id"].nunique()),
        "num_rows_seed_endpoint_strategy_summary": int(len(endpoint_frame)),
        "num_rows_seed_endpoint_step_summary": int(len(step_frame)),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    markdown_lines = [
        "# Multi-seed ChEMBL 36 Suite Overview",
        "",
        "| strategy | mean_fp_roc_auc | std_fp_roc_auc | mean_ood_roc_auc | std_ood_roc_auc | mean_time_rel | std_time_rel |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in overview_summary.iterrows():
        markdown_lines.append(
            "| %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |"
            % (
                row["strategy"],
                float(row["mean_fp_roc_auc"]),
                float(row.get("std_fp_roc_auc", float("nan"))),
                float(row["mean_ood_roc_auc"]),
                float(row.get("std_ood_roc_auc", float("nan"))),
                float(row["mean_time_relative_to_full_retrain"]),
                float(row.get("std_time_relative_to_full_retrain", float("nan"))),
            )
        )
    (output_dir / "overview.md").write_text("\n".join(markdown_lines), encoding="utf-8")
    print("Wrote multiseed aggregate outputs under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
