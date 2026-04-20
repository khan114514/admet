#!/usr/bin/env python3
"""Tune endpoint-specific random-forest backbones on T0 train and run the full suite."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.experiment import run_benchmark  # noqa: E402


RF_GRID = {
    "n_estimators": [300, 500],
    "max_depth": [None, 24],
    "min_samples_leaf": [1, 3],
    "class_weight": [None, "balanced"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune endpoint-specific RF backbones and run the full suite.")
    parser.add_argument(
        "--config-dir",
        default=str(PROJECT_ROOT / "configs" / "generated"),
        help="Directory containing original endpoint configs.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "rf_backbone"),
        help="Directory for tuning outputs.",
    )
    parser.add_argument(
        "--generated-config-dir",
        default=str(PROJECT_ROOT / "configs" / "rf_backbone"),
        help="Directory to write RF suite configs.",
    )
    parser.add_argument(
        "--manifest-path",
        default=str(PROJECT_ROOT / "results" / "manifests" / "rf_backbone_suite_runs.json"),
        help="Manifest for RF suite runs.",
    )
    parser.add_argument(
        "--run-output-root",
        default=str(PROJECT_ROOT / "results" / "runs_rf_backbone"),
        help="Root directory for RF benchmark runs.",
    )
    parser.add_argument(
        "--aggregate-output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "chembl36_suite_rf_backbone"),
        help="Aggregate output directory for RF suite.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=3,
        help="Number of CV folds on T0 train.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional endpoint limit.",
    )
    parser.add_argument(
        "--tag",
        default="chembl36-suite-rf-backbone",
        help="Tag appended to each RF run directory.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_candidates() -> list[dict]:
    keys = list(RF_GRID.keys())
    candidates = []
    for values in product(*[RF_GRID[key] for key in keys]):
        candidates.append(dict(zip(keys, values)))
    return candidates


def _t0_train_split(frame: pd.DataFrame, feature_prefix: str, subset_column: str, window_index_column: str) -> tuple[np.ndarray, np.ndarray]:
    active_windows = (
        frame.loc[frame[subset_column] != "holdout", [window_index_column]]
        .drop_duplicates()
        .sort_values(window_index_column)
    )
    t0_index = int(active_windows.iloc[0][window_index_column])
    t0_train = frame[(frame[window_index_column] == t0_index) & (frame[subset_column] == "train")].copy()
    feature_columns = [column for column in frame.columns if column.startswith(feature_prefix)]
    return (
        t0_train[feature_columns].to_numpy(dtype=np.float32),
        t0_train["label"].to_numpy(),
    )


def _score_candidate(x: np.ndarray, y: np.ndarray, candidate: dict, seed: int, folds: int) -> tuple[float, list[float]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores: list[float] = []
    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(x, y)):
        model = RandomForestClassifier(
            n_estimators=int(candidate["n_estimators"]),
            max_depth=candidate["max_depth"],
            min_samples_leaf=int(candidate["min_samples_leaf"]),
            class_weight=candidate["class_weight"],
            n_jobs=-1,
            random_state=seed + fold_id,
        )
        model.fit(x[train_idx], y[train_idx])
        prob = model.predict_proba(x[valid_idx])[:, 1]
        scores.append(float(roc_auc_score(y[valid_idx], prob)))
    return float(np.mean(scores)), scores


def main() -> int:
    args = parse_args()
    config_dir = Path(args.config_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    generated_config_dir = Path(args.generated_config_dir).resolve()
    manifest_path = Path(args.manifest_path).resolve()
    run_output_root = Path(args.run_output_root).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_config_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    run_output_root.mkdir(parents=True, exist_ok=True)

    config_paths = sorted(config_dir.glob("*.json"))
    if args.limit > 0:
        config_paths = config_paths[: args.limit]

    candidates = _iter_candidates()
    tuning_records: list[dict] = []
    manifest_records: list[dict] = []

    for config_path in config_paths:
        config = _load_json(config_path)
        endpoint_name = str(config.get("experiment_name", config_path.stem))
        frame = pd.read_csv(Path(config["data"]["input_path"]), sep="\t")
        seed = int(config.get("random_seed", 11))
        x, y = _t0_train_split(
            frame=frame,
            feature_prefix=str(config["data"].get("feature_prefix", "feature_")),
            subset_column=str(config["data"].get("subset_column", "subset")),
            window_index_column=str(config["data"].get("window_index_column", "window_index")),
        )

        best_candidate: dict | None = None
        best_score = float("-inf")
        endpoint_records: list[dict] = []
        for candidate in candidates:
            mean_score, fold_scores = _score_candidate(x=x, y=y, candidate=candidate, seed=seed, folds=args.folds)
            record = {
                "endpoint": endpoint_name,
                "mean_cv_roc_auc": mean_score,
                "fold_scores": json.dumps(fold_scores),
                **candidate,
            }
            endpoint_records.append(record)
            if mean_score > best_score:
                best_score = mean_score
                best_candidate = candidate

        endpoint_frame = pd.DataFrame.from_records(endpoint_records).sort_values(
            ["mean_cv_roc_auc", "n_estimators", "min_samples_leaf"],
            ascending=[False, True, True],
        )
        endpoint_frame.to_csv(output_dir / f"{endpoint_name}_rf_t0_cv.tsv", sep="\t", index=False)

        if best_candidate is None:
            raise RuntimeError("No RF candidate selected for %s" % endpoint_name)

        tuned_config = deepcopy(config)
        tuned_config["model"] = {
            "family": "random_forest",
            "n_estimators": int(best_candidate["n_estimators"]),
            "max_depth": best_candidate["max_depth"],
            "min_samples_leaf": int(best_candidate["min_samples_leaf"]),
            "class_weight": best_candidate["class_weight"],
            "n_jobs": -1,
        }
        tuned_config["strategies"] = [
            {"name": "full_retrain", "type": "full_retrain"},
            {"name": "random_replay_30", "type": "random_replay", "history_fraction": 0.3},
            {"name": "scaffold_replay_30", "type": "scaffold_replay", "history_fraction": 0.3},
            {
                "name": "chemotype_coverage_replay_30",
                "type": "chemotype_coverage_replay",
                "history_fraction": 0.3,
                "coverage_weights": {
                    "scaffold_overlap": 0.40,
                    "centroid_similarity": 0.25,
                    "label_alignment": 0.20,
                    "rarity": 0.10,
                    "minority_balance": 0.05,
                },
            },
            {"name": "ensemble", "type": "ensemble"},
        ]
        tuned_config["output"] = {"root_dir": str(run_output_root)}

        tuned_config_path = generated_config_dir / config_path.name
        tuned_config_path.write_text(json.dumps(tuned_config, indent=2), encoding="utf-8")
        run_dir = run_benchmark(config_path=tuned_config_path, tag=args.tag, update_latest=False)

        manifest_records.append(
            {
                "config_path": str(tuned_config_path),
                "config_name": tuned_config_path.name,
                "run_dir": str(run_dir),
            }
        )
        tuning_records.append(
            {
                "endpoint": endpoint_name,
                "best_cv_roc_auc": best_score,
                **best_candidate,
                "tuned_config_path": str(tuned_config_path),
                "run_dir": str(run_dir),
            }
        )

    manifest_path.write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")
    pd.DataFrame.from_records(tuning_records).sort_values("endpoint").to_csv(
        output_dir / "rf_tuning_summary.tsv",
        sep="\t",
        index=False,
    )
    print("Wrote RF tuning summary to %s" % (output_dir / "rf_tuning_summary.tsv"))
    print("Wrote RF run manifest to %s" % manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
