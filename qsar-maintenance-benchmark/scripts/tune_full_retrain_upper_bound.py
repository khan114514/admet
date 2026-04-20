#!/usr/bin/env python3
"""Tune endpoint-specific full-retrain upper bounds on the T0 training split."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.experiment import run_benchmark  # noqa: E402


SEARCH_PRESETS = {
    "conservative": {
        "grid": {
            "hidden_layer_sizes": [
                [128, 64],
                [256, 128],
            ],
            "alpha": [1e-4, 1e-3],
            "learning_rate_init": [1e-3, 3e-4],
            "max_iter": [150, 300],
        },
        "early_stopping": True,
        "validation_fraction": 0.15,
        "n_iter_no_change": 15,
    },
    "high_capacity": {
        "grid": {
            "hidden_layer_sizes": [
                [256, 128],
                [512, 256],
                [256, 256, 128],
            ],
            "alpha": [1e-5, 1e-4],
            "learning_rate_init": [1e-3, 5e-4],
            "max_iter": [300, 500],
        },
        "early_stopping": False,
        "validation_fraction": 0.15,
        "n_iter_no_change": 20,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune endpoint-specific full-retrain upper bounds.")
    parser.add_argument(
        "--config-dir",
        default=str(PROJECT_ROOT / "configs" / "generated"),
        help="Directory containing endpoint benchmark configs.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "tuned_full_retrain"),
        help="Directory for tuning summaries and tuned benchmark outputs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of endpoints.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of stratified folds for T0-train tuning.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(SEARCH_PRESETS.keys()),
        default="conservative",
        help="Hyperparameter search preset.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_t0_train(frame: pd.DataFrame, window_index_column: str, subset_column: str, feature_prefix: str) -> tuple[np.ndarray, np.ndarray]:
    active_windows = (
        frame.loc[frame[subset_column] != "holdout", [window_index_column]]
        .drop_duplicates()
        .sort_values(window_index_column)
    )
    t0_index = int(active_windows.iloc[0][window_index_column])
    t0_train = frame[(frame[window_index_column] == t0_index) & (frame[subset_column] == "train")].copy()
    feature_columns = [column for column in frame.columns if column.startswith(feature_prefix)]
    x = t0_train[feature_columns].to_numpy(dtype=np.float32)
    y = t0_train["label"].to_numpy()
    return x, y


def _iter_candidates(search_space: dict) -> list[dict]:
    keys = list(search_space.keys())
    candidates = []
    for values in product(*[search_space[key] for key in keys]):
        candidate = dict(zip(keys, values))
        candidates.append(candidate)
    return candidates


def _score_candidate(
    x: np.ndarray,
    y: np.ndarray,
    candidate: dict,
    seed: int,
    folds: int,
    preset_config: dict,
) -> tuple[float, list[float]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_scores: list[float] = []
    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(x, y)):
        model = MLPClassifier(
            hidden_layer_sizes=tuple(candidate["hidden_layer_sizes"]),
            alpha=float(candidate["alpha"]),
            learning_rate_init=float(candidate["learning_rate_init"]),
            max_iter=int(candidate["max_iter"]),
            random_state=seed + fold_id,
            warm_start=False,
            early_stopping=bool(preset_config.get("early_stopping", False)),
            validation_fraction=float(preset_config.get("validation_fraction", 0.15)),
            n_iter_no_change=int(preset_config.get("n_iter_no_change", 20)),
        )
        model.fit(x[train_idx], y[train_idx])
        probabilities = model.predict_proba(x[valid_idx])[:, 1]
        fold_scores.append(float(roc_auc_score(y[valid_idx], probabilities)))
    return float(np.mean(fold_scores)), fold_scores


def main() -> int:
    args = parse_args()
    config_dir = Path(args.config_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    tuned_config_dir = output_dir / "configs"
    tuned_run_dir = output_dir / "runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    tuned_config_dir.mkdir(parents=True, exist_ok=True)
    tuned_run_dir.mkdir(parents=True, exist_ok=True)

    config_paths = sorted(config_dir.glob("*.json"))
    if args.limit > 0:
        config_paths = config_paths[: args.limit]

    preset_config = SEARCH_PRESETS[str(args.preset)]
    candidate_grid = _iter_candidates(preset_config["grid"])
    tuning_records: list[dict] = []
    benchmark_records: list[dict] = []

    for config_path in config_paths:
        config = _load_json(config_path)
        data_cfg = config["data"]
        frame = pd.read_csv(Path(data_cfg["input_path"]), sep="\t")
        seed = int(config.get("random_seed", 11))
        x, y = _collect_t0_train(
            frame=frame,
            window_index_column=str(data_cfg.get("window_index_column", "window_index")),
            subset_column=str(data_cfg.get("subset_column", "subset")),
            feature_prefix=str(data_cfg.get("feature_prefix", "feature_")),
        )

        endpoint_name = str(config.get("experiment_name", config_path.stem))
        print("Tuning full retrain upper bound for %s" % endpoint_name)

        best_candidate: dict | None = None
        best_score = float("-inf")
        best_fold_scores: list[float] = []
        endpoint_candidate_records: list[dict] = []

        for candidate in candidate_grid:
            mean_score, fold_scores = _score_candidate(
                x=x,
                y=y,
                candidate=candidate,
                seed=seed,
                folds=args.folds,
                preset_config=preset_config,
            )
            record = {
                "endpoint": endpoint_name,
                "preset": str(args.preset),
                "mean_cv_roc_auc": mean_score,
                "fold_scores": fold_scores,
                **candidate,
            }
            endpoint_candidate_records.append(record)
            if mean_score > best_score:
                best_score = mean_score
                best_candidate = candidate
                best_fold_scores = fold_scores

        endpoint_tuning_frame = pd.DataFrame.from_records(endpoint_candidate_records).sort_values(
            ["mean_cv_roc_auc", "max_iter", "learning_rate_init"],
            ascending=[False, True, False],
        )
        endpoint_tuning_frame.to_csv(output_dir / f"{endpoint_name}_t0_cv.tsv", sep="\t", index=False)

        if best_candidate is None:
            raise RuntimeError("No candidate selected for %s" % endpoint_name)

        tuned_config = deepcopy(config)
        tuned_config["model"] = {
            "family": "mlp",
            "hidden_layer_sizes": list(best_candidate["hidden_layer_sizes"]),
            "alpha": float(best_candidate["alpha"]),
            "learning_rate_init": float(best_candidate["learning_rate_init"]),
            "max_iter": int(best_candidate["max_iter"]),
        }
        tuned_config["strategies"] = [{"name": "tuned_full_retrain", "type": "full_retrain"}]
        tuned_config["output"] = {"root_dir": str(tuned_run_dir)}

        tuned_config_path = tuned_config_dir / f"{endpoint_name}.json"
        tuned_config_path.write_text(json.dumps(tuned_config, indent=2), encoding="utf-8")

        run_dir = run_benchmark(config_path=tuned_config_path, tag="tuned-full-retrain", update_latest=False)
        summary_path = run_dir / "aggregate_metrics.tsv"
        summary_frame = pd.read_csv(summary_path, sep="\t")
        tuned_summary = summary_frame.iloc[0].to_dict()

        tuning_records.append(
            {
                "endpoint": endpoint_name,
                "preset": str(args.preset),
                "best_t0_cv_roc_auc": best_score,
                "best_fold_scores": json.dumps(best_fold_scores),
                **best_candidate,
                "tuned_config_path": str(tuned_config_path),
                "run_dir": str(run_dir),
            }
        )
        benchmark_records.append(
            {
                "endpoint": endpoint_name,
                **tuned_summary,
                "run_dir": str(run_dir),
            }
        )

    tuning_frame = pd.DataFrame.from_records(tuning_records).sort_values("endpoint")
    benchmark_frame = pd.DataFrame.from_records(benchmark_records).sort_values("endpoint")
    tuning_frame.to_csv(output_dir / "tuning_summary.tsv", sep="\t", index=False)
    benchmark_frame.to_csv(output_dir / "tuned_full_retrain_summary.tsv", sep="\t", index=False)

    print("Wrote tuning summary to %s" % (output_dir / "tuning_summary.tsv"))
    print("Wrote tuned benchmark summary to %s" % (output_dir / "tuned_full_retrain_summary.tsv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
