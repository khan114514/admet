#!/usr/bin/env python3
"""Train an interpretable maintenance controller from suite outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.tree import DecisionTreeClassifier, export_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a drift-conditioned maintenance controller.")
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "results" / "analysis" / "chembl36_suite" / "step_gap_vs_drift.tsv"),
        help="Step-level suite table with drift metrics.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "maintenance_controller"),
        help="Directory for controller artifacts.",
    )
    parser.add_argument("--max-depth", type=int, default=3, help="Decision-tree max depth.")
    parser.add_argument("--min-samples-leaf", type=int, default=4, help="Decision-tree min samples per leaf.")
    parser.add_argument("--fp-weight", type=float, default=0.50, help="Forward-performance utility weight.")
    parser.add_argument("--ood-weight", type=float, default=0.30, help="OOD utility weight.")
    parser.add_argument("--bp-weight", type=float, default=0.20, help="Backward-performance utility weight.")
    parser.add_argument("--time-weight", type=float, default=0.15, help="Relative-time penalty weight.")
    parser.add_argument("--storage-weight", type=float, default=0.05, help="Relative-storage penalty weight.")
    return parser.parse_args()


def _relative_costs(frame: pd.DataFrame) -> pd.DataFrame:
    full_retrain = (
        frame[frame["strategy_type"] == "full_retrain"][["endpoint_id", "window_index", "training_seconds", "storage_bytes"]]
        .rename(columns={"training_seconds": "full_retrain_training_seconds", "storage_bytes": "full_retrain_storage_bytes"})
    )
    merged = frame.merge(full_retrain, on=["endpoint_id", "window_index"], how="left")
    merged["time_relative_to_full_retrain_step"] = merged["training_seconds"] / np.clip(merged["full_retrain_training_seconds"], 1e-12, None)
    merged["storage_relative_to_full_retrain_step"] = merged["storage_bytes"] / np.clip(merged["full_retrain_storage_bytes"], 1e-12, None)
    return merged


def _compute_utility(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    scored = frame.copy()
    scored["utility"] = (
        (args.fp_weight * scored["fp_roc_auc"].fillna(0.0))
        + (args.ood_weight * scored["ood_roc_auc"].fillna(0.0))
        + (args.bp_weight * scored["bp_roc_auc"].fillna(0.0))
        - (args.time_weight * scored["time_relative_to_full_retrain_step"].fillna(0.0))
        - (args.storage_weight * scored["storage_relative_to_full_retrain_step"].fillna(0.0))
    )
    return scored


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(input_path, sep="\t")
    frame = _relative_costs(frame)
    frame = _compute_utility(frame, args)

    # Skip t0 because there is no maintenance decision yet.
    frame = frame[frame["window_index"] > 0].copy()
    oracle = (
        frame.sort_values(["endpoint_id", "window_index", "utility"], ascending=[True, True, False])
        .groupby(["endpoint_id", "window_index"], as_index=False)
        .head(1)
        .copy()
    )

    feature_columns = [
        "scaffold_novelty_rate",
        "nn_tanimoto_distance_mean",
        "mw_kl",
        "logp_kl",
        "tpsa_kl",
        "historical_train_rows_y",
        "current_train_rows",
    ]
    model_frame = oracle[["endpoint_id", "window_index", "strategy", "utility"] + feature_columns].dropna().copy()
    model_frame = model_frame.rename(columns={"historical_train_rows_y": "historical_train_rows"})
    feature_columns = [
        "scaffold_novelty_rate",
        "nn_tanimoto_distance_mean",
        "mw_kl",
        "logp_kl",
        "tpsa_kl",
        "historical_train_rows",
        "current_train_rows",
    ]
    x_values = model_frame[feature_columns].to_numpy(dtype=np.float32)
    y_values = model_frame["strategy"].astype(str).to_numpy()
    groups = model_frame["endpoint_id"].astype(str).to_numpy()

    controller = DecisionTreeClassifier(
        max_depth=int(args.max_depth),
        min_samples_leaf=int(args.min_samples_leaf),
        random_state=11,
    )
    controller.fit(x_values, y_values)

    logo = LeaveOneGroupOut()
    fold_records = []
    predicted_labels = np.empty(shape=(len(model_frame),), dtype=object)
    for fold_index, (train_idx, test_idx) in enumerate(logo.split(x_values, y_values, groups=groups), start=1):
        fold_model = DecisionTreeClassifier(
            max_depth=int(args.max_depth),
            min_samples_leaf=int(args.min_samples_leaf),
            random_state=11,
        )
        fold_model.fit(x_values[train_idx], y_values[train_idx])
        predictions = fold_model.predict(x_values[test_idx])
        predicted_labels[test_idx] = predictions
        fold_records.append(
            {
                "fold_index": fold_index,
                "held_out_endpoint": str(groups[test_idx][0]),
                "num_windows": int(len(test_idx)),
                "accuracy": float(accuracy_score(y_values[test_idx], predictions)),
            }
        )

    evaluation_frame = model_frame.copy()
    evaluation_frame["predicted_strategy"] = predicted_labels
    utility_lookup = (
        frame[["endpoint_id", "window_index", "strategy", "utility"]]
        .drop_duplicates()
        .rename(columns={"strategy": "predicted_strategy", "utility": "predicted_utility"})
    )
    evaluation_frame = evaluation_frame.merge(utility_lookup, on=["endpoint_id", "window_index", "predicted_strategy"], how="left")
    evaluation_frame["utility_regret"] = evaluation_frame["utility"] - evaluation_frame["predicted_utility"]

    training_accuracy = float(accuracy_score(y_values, controller.predict(x_values)))
    logo_accuracy = float(accuracy_score(evaluation_frame["strategy"], evaluation_frame["predicted_strategy"]))
    mean_regret = float(evaluation_frame["utility_regret"].mean())

    model_path = output_dir / "maintenance_controller.joblib"
    joblib.dump(
        {
            "model": controller,
            "feature_columns": feature_columns,
            "label_column": "strategy",
            "training_params": vars(args),
        },
        model_path,
    )

    evaluation_frame.to_csv(output_dir / "controller_predictions.tsv", sep="\t", index=False)
    pd.DataFrame.from_records(fold_records).to_csv(output_dir / "controller_cv.tsv", sep="\t", index=False)

    tree_rules = export_text(controller, feature_names=feature_columns)
    (output_dir / "controller_tree.txt").write_text(tree_rules, encoding="utf-8")

    summary = {
        "input_path": str(input_path),
        "model_path": str(model_path),
        "num_training_windows": int(len(model_frame)),
        "num_endpoints": int(model_frame["endpoint_id"].nunique()),
        "training_accuracy": training_accuracy,
        "leave_one_endpoint_out_accuracy": logo_accuracy,
        "mean_utility_regret": mean_regret,
        "strategy_counts": model_frame["strategy"].value_counts().to_dict(),
        "training_params": vars(args),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Maintenance Controller Summary",
        "",
        "- training windows: `%d`" % len(model_frame),
        "- endpoints: `%d`" % model_frame["endpoint_id"].nunique(),
        "- training accuracy: `%.4f`" % training_accuracy,
        "- leave-one-endpoint-out accuracy: `%.4f`" % logo_accuracy,
        "- mean utility regret: `%.4f`" % mean_regret,
        "",
        "## Oracle Strategy Counts",
        "",
    ]
    for strategy_name, count in model_frame["strategy"].value_counts().items():
        lines.append("- `%s`: `%d`" % (strategy_name, int(count)))
    lines.extend(
        [
            "",
            "## Tree Rules",
            "",
            "```text",
            tree_rules.rstrip(),
            "```",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote controller artifacts under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
