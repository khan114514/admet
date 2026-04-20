"""Maintenance baseline runner for single-endpoint temporal QSAR benchmarks."""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor

from qsar_maintenance_benchmark.drift import compute_drift_table


@dataclass
class StrategyRuntime:
    name: str
    strategy_type: str
    config: dict
    model: object | None = None
    ensemble_members: List[object] = field(default_factory=list)
    total_training_seconds: float = 0.0


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _allocate_run_dir(output_root: Path, base_name: str) -> Path:
    candidate = output_root / base_name
    if not candidate.exists():
        _ensure_dir(candidate)
        return candidate
    suffix = 1
    while True:
        candidate = output_root / ("%s-r%d" % (base_name, suffix))
        if not candidate.exists():
            _ensure_dir(candidate)
            return candidate
        suffix += 1


def _load_config(config_path: Path) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


def _resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (project_root / path).resolve()


def _infer_feature_columns(frame: pd.DataFrame, prefix: str) -> List[str]:
    columns = [column for column in frame.columns if column.startswith(prefix)]
    if not columns:
        raise ValueError("No feature columns found with prefix %s" % prefix)
    return columns


def _build_estimator(model_config: dict, target_type: str, seed: int, incremental: bool = False):
    family = str(model_config.get("family", "mlp")).lower()
    if family == "mlp":
        common = {
            "hidden_layer_sizes": tuple(model_config.get("hidden_layer_sizes", [128, 64])),
            "alpha": float(model_config.get("alpha", 1e-4)),
            "learning_rate_init": float(model_config.get("learning_rate_init", 1e-3)),
            "max_iter": int(model_config.get("max_iter", 200)),
            "random_state": seed,
            "warm_start": bool(incremental),
        }
        return MLPClassifier(**common) if target_type == "classification" else MLPRegressor(**common)
    if family == "sgd":
        common = {
            "max_iter": int(model_config.get("max_iter", 500)),
            "tol": float(model_config.get("tol", 1e-3)),
            "random_state": seed,
            "warm_start": bool(incremental),
        }
        return SGDClassifier(loss="log_loss", **common) if target_type == "classification" else SGDRegressor(**common)
    if family == "random_forest":
        if incremental:
            raise ValueError("random_forest does not support warm-start maintenance in this scaffold.")
        common = {
            "n_estimators": int(model_config.get("n_estimators", 300)),
            "max_depth": model_config.get("max_depth"),
            "min_samples_leaf": int(model_config.get("min_samples_leaf", 1)),
            "class_weight": model_config.get("class_weight"),
            "random_state": seed,
            "n_jobs": int(model_config.get("n_jobs", -1)),
        }
        return RandomForestClassifier(**common) if target_type == "classification" else RandomForestRegressor(**common)
    raise ValueError("Unsupported model family %s" % family)


def _supports_incremental_updates(model_config: dict) -> bool:
    family = str(model_config.get("family", "mlp")).lower()
    return family in {"mlp", "sgd"}


def _fit_model(model, x_train: np.ndarray, y_train: np.ndarray) -> object:
    if len(x_train) == 0:
        raise ValueError("Cannot fit on an empty training set.")
    model.fit(x_train, y_train)
    return model


def _predict_classification_probabilities(model, x_eval: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_eval)
    else:
        decision = np.asarray(model.decision_function(x_eval))
        if decision.ndim == 1:
            positive = 1.0 / (1.0 + np.exp(-decision))
            probabilities = np.column_stack([1.0 - positive, positive])
        else:
            shifted = decision - np.max(decision, axis=1, keepdims=True)
            exp_values = np.exp(shifted)
            probabilities = exp_values / np.clip(exp_values.sum(axis=1, keepdims=True), 1e-12, None)
    return np.asarray(probabilities, dtype=np.float32)


def _predict(model, x_eval: np.ndarray, target_type: str) -> tuple[np.ndarray, np.ndarray | None]:
    if target_type == "classification":
        probabilities = _predict_classification_probabilities(model, x_eval)
        if probabilities.shape[1] == 2:
            score_values = probabilities[:, 1]
            predicted = (score_values >= 0.5).astype(int)
        else:
            score_values = probabilities
            predicted = np.argmax(probabilities, axis=1)
        return predicted, score_values
    return np.asarray(model.predict(x_eval)), None


def _predict_from_strategy(runtime: StrategyRuntime, x_eval: np.ndarray, target_type: str) -> tuple[np.ndarray, np.ndarray | None]:
    if runtime.strategy_type == "ensemble":
        if not runtime.ensemble_members:
            raise ValueError("Ensemble strategy has no trained members.")
        if target_type == "classification":
            probabilities = np.mean(
                [_predict_classification_probabilities(member, x_eval) for member in runtime.ensemble_members],
                axis=0,
            )
            if probabilities.shape[1] == 2:
                score_values = probabilities[:, 1]
                predicted = (score_values >= 0.5).astype(int)
            else:
                score_values = probabilities
                predicted = np.argmax(probabilities, axis=1)
            return predicted, score_values
        predictions = np.mean([member.predict(x_eval) for member in runtime.ensemble_members], axis=0)
        return np.asarray(predictions), None
    if runtime.model is None:
        raise ValueError("Strategy %s has no trained model." % runtime.name)
    return _predict(runtime.model, x_eval, target_type=target_type)


def _evaluate_predictions(y_true: np.ndarray, predicted: np.ndarray, score_values: np.ndarray | None, target_type: str) -> dict:
    if len(y_true) == 0:
        return {}
    if target_type == "classification":
        metrics = {
            "accuracy": float(accuracy_score(y_true, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
            "mcc": float(matthews_corrcoef(y_true, predicted)),
            "roc_auc": float("nan"),
        }
        if score_values is not None and len(np.unique(y_true)) == 2 and np.asarray(score_values).ndim == 1:
            metrics["roc_auc"] = float(roc_auc_score(y_true, score_values))
        return metrics
    predicted = np.asarray(predicted, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    spearman_value = spearmanr(y_true, predicted).statistic if len(y_true) > 1 else float("nan")
    return {
        "rmse": float(mean_squared_error(y_true, predicted, squared=False)),
        "mae": float(mean_absolute_error(y_true, predicted)),
        "r2": float(r2_score(y_true, predicted)),
        "spearman": float(spearman_value) if spearman_value == spearman_value else float("nan"),
    }


def _estimate_storage_bytes(runtime: StrategyRuntime) -> int:
    if runtime.strategy_type == "ensemble":
        return int(sum(len(pickle.dumps(member)) for member in runtime.ensemble_members))
    return int(len(pickle.dumps(runtime.model))) if runtime.model is not None else 0


def _sample_random_replay(history_frame: pd.DataFrame, budget: int, rng: np.random.RandomState) -> pd.DataFrame:
    if budget <= 0 or history_frame.empty:
        return history_frame.iloc[0:0].copy()
    chosen = rng.choice(history_frame.index.to_numpy(), size=min(budget, len(history_frame)), replace=False)
    return history_frame.loc[chosen].copy()


def _sample_scaffold_replay(history_frame: pd.DataFrame, budget: int, scaffold_column: str, rng: np.random.RandomState) -> pd.DataFrame:
    if budget <= 0 or history_frame.empty:
        return history_frame.iloc[0:0].copy()
    grouped = {
        scaffold: group.index.to_list()
        for scaffold, group in history_frame.groupby(history_frame[scaffold_column].fillna("").astype(str))
    }
    scaffold_keys = list(grouped.keys())
    rng.shuffle(scaffold_keys)
    for indices in grouped.values():
        rng.shuffle(indices)
    chosen: List[int] = []
    cursor = 0
    while len(chosen) < budget and scaffold_keys:
        scaffold = scaffold_keys[cursor % len(scaffold_keys)]
        if grouped[scaffold]:
            chosen.append(grouped[scaffold].pop())
        if not grouped[scaffold]:
            scaffold_keys.remove(scaffold)
            cursor = 0
            continue
        cursor += 1
    return history_frame.loc[chosen].copy()


def _safe_cosine_similarity(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    if matrix.size == 0 or vector.size == 0:
        return np.zeros((matrix.shape[0],), dtype=np.float32)
    vector_norm = float(np.linalg.norm(vector))
    if vector_norm <= 1e-12:
        return np.zeros((matrix.shape[0],), dtype=np.float32)
    matrix_norm = np.linalg.norm(matrix, axis=1)
    denominator = np.clip(matrix_norm * vector_norm, 1e-12, None)
    return np.asarray((matrix @ vector) / denominator, dtype=np.float32)


def _sample_chemotype_coverage_replay(
    history_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    budget: int,
    scaffold_column: str,
    feature_columns: List[str],
    target_type: str,
    rng: np.random.RandomState,
    config: dict,
) -> pd.DataFrame:
    if budget <= 0 or history_frame.empty:
        return history_frame.iloc[0:0].copy()

    history = history_frame.copy()
    history_features = history[feature_columns].to_numpy(dtype=np.float32)
    current_features = current_frame[feature_columns].to_numpy(dtype=np.float32)
    current_scaffolds = set(current_frame[scaffold_column].fillna("").astype(str))
    global_current_centroid = current_features.mean(axis=0) if len(current_features) else np.zeros((len(feature_columns),), dtype=np.float32)
    centroid_similarity = _safe_cosine_similarity(history_features, global_current_centroid)

    history_scaffold = history[scaffold_column].fillna("").astype(str)
    scaffold_counts = history_scaffold.value_counts().to_dict()
    history["scaffold_overlap_score"] = history_scaffold.map(lambda value: 1.0 if value and value in current_scaffolds else 0.0).astype(float)
    history["centroid_similarity_score"] = ((centroid_similarity + 1.0) / 2.0).astype(float)
    history["rarity_score"] = history_scaffold.map(lambda value: 1.0 / max(np.sqrt(scaffold_counts.get(value, 1)), 1.0)).astype(float)

    if target_type == "classification":
        label_counts = history["label"].value_counts().to_dict()
        history["minority_balance_score"] = history["label"].map(lambda value: 1.0 / max(np.sqrt(label_counts.get(value, 1)), 1.0)).astype(float)
        label_alignment = np.zeros((len(history),), dtype=np.float32)
        current_label_centroids: Dict[object, np.ndarray] = {}
        for label_value in sorted(current_frame["label"].dropna().unique().tolist()):
            label_frame = current_frame[current_frame["label"] == label_value]
            if len(label_frame) > 0:
                current_label_centroids[label_value] = label_frame[feature_columns].to_numpy(dtype=np.float32).mean(axis=0)
        for row_index, label_value in enumerate(history["label"].tolist()):
            centroid = current_label_centroids.get(label_value)
            if centroid is None:
                label_alignment[row_index] = history["centroid_similarity_score"].iloc[row_index]
            else:
                label_alignment[row_index] = float((_safe_cosine_similarity(history_features[row_index : row_index + 1], centroid)[0] + 1.0) / 2.0)
        history["label_alignment_score"] = label_alignment.astype(float)
    else:
        history["minority_balance_score"] = 0.0
        history["label_alignment_score"] = history["centroid_similarity_score"]

    coverage_weights = config.get("coverage_weights", {})
    overlap_weight = float(coverage_weights.get("scaffold_overlap", 0.40))
    centroid_weight = float(coverage_weights.get("centroid_similarity", 0.25))
    label_weight = float(coverage_weights.get("label_alignment", 0.20))
    rarity_weight = float(coverage_weights.get("rarity", 0.10))
    minority_weight = float(coverage_weights.get("minority_balance", 0.05))
    history["selection_score"] = (
        (overlap_weight * history["scaffold_overlap_score"])
        + (centroid_weight * history["centroid_similarity_score"])
        + (label_weight * history["label_alignment_score"])
        + (rarity_weight * history["rarity_score"])
        + (minority_weight * history["minority_balance_score"])
    )

    grouped = {
        scaffold: group.sort_values("selection_score", ascending=False).index.to_list()
        for scaffold, group in history.groupby(history_scaffold)
    }
    scaffold_rank = (
        history.groupby(history_scaffold)["selection_score"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    chosen: List[int] = []
    chosen_per_scaffold: Dict[str, int] = {}
    for scaffold in scaffold_rank:
        if len(chosen) >= budget:
            break
        candidates = grouped.get(scaffold, [])
        if not candidates:
            continue
        chosen.append(candidates.pop(0))
        chosen_per_scaffold[scaffold] = 1

    residual_candidates = []
    for scaffold, indices in grouped.items():
        for rank, idx in enumerate(indices):
            row_score = float(history.loc[idx, "selection_score"])
            penalty = float(1.0 + chosen_per_scaffold.get(scaffold, 0) + rank)
            jitter = float(rng.uniform(0.0, 1e-6))
            residual_candidates.append(((row_score / penalty) + jitter, idx, scaffold))
    residual_candidates.sort(key=lambda item: item[0], reverse=True)
    for _, idx, scaffold in residual_candidates:
        if len(chosen) >= budget:
            break
        if idx in chosen:
            continue
        chosen.append(idx)
        chosen_per_scaffold[scaffold] = chosen_per_scaffold.get(scaffold, 0) + 1

    return history.loc[chosen[: min(budget, len(chosen))]].copy()


def _train_strategy(
    runtime: StrategyRuntime,
    strategy_seed: int,
    model_config: dict,
    target_type: str,
    feature_columns: List[str],
    window_train: pd.DataFrame,
    historical_train: pd.DataFrame,
    accumulated_train: pd.DataFrame,
    scaffold_column: str,
) -> tuple[StrategyRuntime, float]:
    start = time.perf_counter()
    x_window = window_train[feature_columns].to_numpy(dtype=np.float32)
    y_window = window_train["label"].to_numpy()
    x_accumulated = accumulated_train[feature_columns].to_numpy(dtype=np.float32)
    y_accumulated = accumulated_train["label"].to_numpy()
    strategy_type = runtime.strategy_type
    replay_rng = np.random.RandomState(strategy_seed)

    if strategy_type == "full_retrain":
        runtime.model = _fit_model(_build_estimator(model_config, target_type, strategy_seed, incremental=False), x_accumulated, y_accumulated)
    elif strategy_type == "warm_start":
        if not _supports_incremental_updates(model_config):
            raise ValueError("Strategy warm_start is unsupported for model family %s." % str(model_config.get("family", "mlp")))
        if runtime.model is None:
            runtime.model = _build_estimator(model_config, target_type, strategy_seed, incremental=True)
        runtime.model = _fit_model(runtime.model, x_window, y_window)
    elif strategy_type in {"random_replay", "scaffold_replay", "chemotype_coverage_replay"}:
        incremental_supported = _supports_incremental_updates(model_config)
        if runtime.model is None and incremental_supported:
            runtime.model = _build_estimator(model_config, target_type, strategy_seed, incremental=True)
            runtime.model = _fit_model(runtime.model, x_window, y_window)
        else:
            budget = int(round(float(runtime.config.get("history_fraction", 0.3)) * len(historical_train)))
            if strategy_type == "random_replay":
                replay_frame = _sample_random_replay(historical_train, budget=budget, rng=replay_rng)
            elif strategy_type == "scaffold_replay":
                replay_frame = _sample_scaffold_replay(historical_train, budget=budget, scaffold_column=scaffold_column, rng=replay_rng)
            else:
                replay_frame = _sample_chemotype_coverage_replay(
                    historical_train,
                    current_frame=window_train,
                    budget=budget,
                    scaffold_column=scaffold_column,
                    feature_columns=feature_columns,
                    target_type=target_type,
                    rng=replay_rng,
                    config=runtime.config,
                )
            combined = pd.concat([window_train, replay_frame], ignore_index=False)
            if incremental_supported:
                runtime.model = _fit_model(runtime.model, combined[feature_columns].to_numpy(dtype=np.float32), combined["label"].to_numpy())
            else:
                runtime.model = _fit_model(
                    _build_estimator(model_config, target_type, strategy_seed, incremental=False),
                    combined[feature_columns].to_numpy(dtype=np.float32),
                    combined["label"].to_numpy(),
                )
    elif strategy_type == "ensemble":
        runtime.ensemble_members.append(
            _fit_model(_build_estimator(model_config, target_type, strategy_seed, incremental=False), x_window, y_window)
        )
    else:
        raise ValueError("Unsupported strategy type %s" % strategy_type)

    elapsed = time.perf_counter() - start
    runtime.total_training_seconds += float(elapsed)
    return runtime, float(elapsed)


def run_benchmark(config_path: Path, tag: str = "", update_latest: bool = True) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    config = _load_config(config_path)
    data_config = config["data"]
    model_config = config["model"]
    output_root = _resolve_path(project_root, config.get("output", {}).get("root_dir", "results/runs"))
    _ensure_dir(output_root)

    input_path = _resolve_path(project_root, data_config["input_path"])
    frame = pd.read_csv(input_path, sep="\t")
    feature_columns = _infer_feature_columns(frame, prefix=str(data_config.get("feature_prefix", "feature_")))
    target_type = str(data_config.get("target_type", "classification"))
    primary_metric = str(config.get("evaluation", {}).get("primary_metric", "roc_auc" if target_type == "classification" else "rmse"))
    scaffold_column = str(data_config.get("scaffold_column", "murcko_scaffold"))
    subset_column = str(data_config.get("subset_column", "subset"))
    window_index_column = str(data_config.get("window_index_column", "window_index"))
    window_id_column = str(data_config.get("window_id_column", "window_id"))
    random_seed = int(config.get("random_seed", 11))

    base_name = "%s-%s" % (datetime.now().strftime("%Y%m%d-%H%M%S"), config.get("experiment_name", "temporal-maintenance"))
    if tag:
        base_name = "%s-%s" % (base_name, tag)
    run_dir = _allocate_run_dir(output_root, base_name)

    drift_frame = compute_drift_table(
        frame,
        subset_column=subset_column,
        window_index_column=window_index_column,
        window_id_column=window_id_column,
        smiles_column=str(data_config.get("smiles_column", "canonical_smiles")),
        scaffold_column=scaffold_column,
    )
    drift_frame.to_csv(run_dir / "drift_metrics.tsv", sep="\t", index=False)

    active_windows = (
        frame.loc[frame[subset_column] != "holdout", [window_index_column, window_id_column]]
        .drop_duplicates()
        .sort_values(window_index_column)
    )
    holdout_frame = frame[frame[subset_column] == "holdout"].copy()
    t0_index = int(active_windows.iloc[0][window_index_column])
    t0_test = frame[(frame[window_index_column] == t0_index) & (frame[subset_column] == "test")].copy()
    runtimes = [StrategyRuntime(name=str(item["name"]), strategy_type=str(item["type"]), config=item) for item in config.get("strategies", [])]
    if not runtimes:
        raise ValueError("No strategies configured.")

    records = []
    for _, active_window in active_windows.iterrows():
        window_index = int(active_window[window_index_column])
        window_id = str(active_window[window_id_column])
        window_train = frame[(frame[window_index_column] == window_index) & (frame[subset_column] == "train")].copy()
        window_test = frame[(frame[window_index_column] == window_index) & (frame[subset_column] == "test")].copy()
        historical_train = frame[(frame[window_index_column] < window_index) & (frame[subset_column] == "train")].copy()
        accumulated_train = frame[(frame[window_index_column] <= window_index) & (frame[subset_column] == "train")].copy()

        for strategy_offset, runtime in enumerate(runtimes):
            strategy_seed = random_seed + (100 * strategy_offset) + window_index
            runtime, elapsed = _train_strategy(
                runtime=runtime,
                strategy_seed=strategy_seed,
                model_config=model_config,
                target_type=target_type,
                feature_columns=feature_columns,
                window_train=window_train,
                historical_train=historical_train,
                accumulated_train=accumulated_train,
                scaffold_column=scaffold_column,
            )
            fp_predicted, fp_scores = _predict_from_strategy(runtime, window_test[feature_columns].to_numpy(dtype=np.float32), target_type)
            bp_predicted, bp_scores = _predict_from_strategy(runtime, t0_test[feature_columns].to_numpy(dtype=np.float32), target_type)
            fp_metrics = _evaluate_predictions(window_test["label"].to_numpy(), fp_predicted, fp_scores, target_type)
            bp_metrics = _evaluate_predictions(t0_test["label"].to_numpy(), bp_predicted, bp_scores, target_type)
            ood_metrics = {}
            if not holdout_frame.empty:
                ood_predicted, ood_scores = _predict_from_strategy(runtime, holdout_frame[feature_columns].to_numpy(dtype=np.float32), target_type)
                ood_metrics = _evaluate_predictions(holdout_frame["label"].to_numpy(), ood_predicted, ood_scores, target_type)

            record = {
                "strategy": runtime.name,
                "strategy_type": runtime.strategy_type,
                "window_index": window_index,
                "window_id": window_id,
                "window_train_rows": int(len(window_train)),
                "historical_train_rows": int(len(historical_train)),
                "training_seconds": float(elapsed),
                "storage_bytes": int(_estimate_storage_bytes(runtime)),
            }
            for metric_name, metric_value in fp_metrics.items():
                record["fp_%s" % metric_name] = metric_value
            for metric_name, metric_value in bp_metrics.items():
                record["bp_%s" % metric_name] = metric_value
            for metric_name, metric_value in ood_metrics.items():
                record["ood_%s" % metric_name] = metric_value
            records.append(record)

    metrics_frame = pd.DataFrame.from_records(records)
    metrics_frame.to_csv(run_dir / "step_metrics.tsv", sep="\t", index=False)

    full_retrain_frame = metrics_frame[metrics_frame["strategy_type"] == "full_retrain"]
    full_retrain_time = float(full_retrain_frame["training_seconds"].sum()) if not full_retrain_frame.empty else float("nan")
    full_retrain_storage = float(full_retrain_frame["storage_bytes"].max()) if not full_retrain_frame.empty else float("nan")
    aggregate_records = []
    for runtime in runtimes:
        strategy_frame = metrics_frame[metrics_frame["strategy"] == runtime.name].copy()
        aggregate = {
            "strategy": runtime.name,
            "strategy_type": runtime.strategy_type,
            "steps": int(len(strategy_frame)),
            "total_training_seconds": float(strategy_frame["training_seconds"].sum()),
            "max_storage_bytes": int(strategy_frame["storage_bytes"].max()) if not strategy_frame.empty else 0,
            "time_relative_to_full_retrain": float(strategy_frame["training_seconds"].sum() / full_retrain_time) if full_retrain_time and full_retrain_time == full_retrain_time else float("nan"),
            "storage_relative_to_full_retrain": float(strategy_frame["storage_bytes"].max() / full_retrain_storage) if full_retrain_storage and full_retrain_storage == full_retrain_storage else float("nan"),
        }
        for column in [item for item in strategy_frame.columns if item.startswith(("fp_", "bp_", "ood_"))]:
            aggregate["mean_%s" % column] = float(strategy_frame[column].mean())
        aggregate_records.append(aggregate)

    aggregate_frame = pd.DataFrame.from_records(aggregate_records).sort_values("strategy")
    aggregate_frame.to_csv(run_dir / "aggregate_metrics.tsv", sep="\t", index=False)

    summary = {
        "config_path": str(config_path.resolve()),
        "input_path": str(input_path),
        "run_dir": str(run_dir),
        "target_type": target_type,
        "primary_metric": primary_metric,
        "strategies": aggregate_records,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "resolved_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    lines = [
        "# Maintenance Benchmark Summary",
        "",
        "- experiment: `%s`" % config.get("experiment_name", "temporal-maintenance"),
        "- input: `%s`" % input_path,
        "- target_type: `%s`" % target_type,
        "- primary_metric: `%s`" % primary_metric,
        "",
        "| strategy | steps | mean_fp_%s | mean_bp_%s | mean_ood_%s | total_training_seconds | time_relative_to_full_retrain | storage_relative_to_full_retrain |" % (primary_metric, primary_metric, primary_metric),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in aggregate_frame.iterrows():
        lines.append(
            "| %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |"
            % (
                row["strategy"],
                int(row["steps"]),
                float(row.get("mean_fp_%s" % primary_metric, float("nan"))),
                float(row.get("mean_bp_%s" % primary_metric, float("nan"))),
                float(row.get("mean_ood_%s" % primary_metric, float("nan"))),
                float(row["total_training_seconds"]),
                float(row["time_relative_to_full_retrain"]),
                float(row["storage_relative_to_full_retrain"]),
            )
        )
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    if update_latest:
        (project_root / "results" / "latest_run.txt").write_text(str(run_dir), encoding="utf-8")
    return run_dir
