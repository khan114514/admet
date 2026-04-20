"""PyTorch sidecar runner for matched-backbone maintenance pilots."""

from __future__ import annotations

import io
import json
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from qsar_maintenance_benchmark.drift import compute_drift_table
from qsar_maintenance_benchmark.experiment import (
    _allocate_run_dir,
    _ensure_dir,
    _evaluate_predictions,
    _infer_feature_columns,
    _load_config,
    _resolve_path,
    _sample_chemotype_coverage_replay,
    _sample_random_replay,
    _sample_scaffold_replay,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch is required for torch_pilot.py. Use the pytorch-new conda environment."
    ) from exc


@dataclass
class TorchStrategyRuntime:
    name: str
    strategy_type: str
    config: dict
    model: nn.Module | None = None
    total_training_seconds: float = 0.0


class BinaryMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: List[int], dropout: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        previous_dim = int(input_dim)
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(previous_dim, int(hidden_dim)))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            previous_dim = int(hidden_dim)
        layers.append(nn.Linear(previous_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _select_device(config: dict) -> str:
    requested = str(config.get("device", "auto")).lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def _build_model(input_dim: int, model_config: dict, device: str) -> BinaryMLP:
    hidden_sizes = [int(value) for value in model_config.get("hidden_layer_sizes", [128, 64])]
    dropout = float(model_config.get("dropout", 0.0))
    model = BinaryMLP(input_dim=input_dim, hidden_sizes=hidden_sizes, dropout=dropout)
    return model.to(device)


def _frame_to_tensors(frame: pd.DataFrame, feature_columns: List[str], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    x_tensor = torch.as_tensor(frame[feature_columns].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(frame["label"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    return x_tensor, y_tensor


def _binary_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled_student = student_logits / temperature
    scaled_teacher = teacher_logits / temperature
    teacher_prob = torch.sigmoid(scaled_teacher).clamp(1e-6, 1.0 - 1e-6)
    student_prob = torch.sigmoid(scaled_student).clamp(1e-6, 1.0 - 1e-6)
    teacher_prob_2 = torch.stack([1.0 - teacher_prob, teacher_prob], dim=1)
    student_log_prob_2 = torch.stack(
        [torch.log1p(-student_prob), torch.log(student_prob)],
        dim=1,
    )
    return F.kl_div(student_log_prob_2, teacher_prob_2, reduction="batchmean") * (temperature**2)


def _train_binary_model(
    model: BinaryMLP,
    train_frame: pd.DataFrame,
    feature_columns: List[str],
    training_config: dict,
    device: str,
    seed: int,
    teacher_model: BinaryMLP | None = None,
    distillation_config: dict | None = None,
) -> BinaryMLP:
    if train_frame.empty:
        raise ValueError("Cannot train on an empty frame.")

    _set_random_seed(seed)
    model.train()
    x_tensor, y_tensor = _frame_to_tensors(train_frame, feature_columns=feature_columns, device=device)

    batch_size = int(training_config.get("batch_size", 256))
    epochs = int(training_config.get("epochs", 30))
    learning_rate = float(training_config.get("learning_rate", 1e-3))
    weight_decay = float(training_config.get("weight_decay", 1e-4))
    grad_clip = float(training_config.get("grad_clip", 5.0))
    use_pos_weight = bool(training_config.get("use_pos_weight", False))

    if use_pos_weight:
        positives = float(y_tensor.sum().item())
        negatives = float(len(y_tensor) - positives)
        if positives > 0.0 and negatives > 0.0:
            pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)
            ce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            ce_loss = nn.BCEWithLogitsLoss()
    else:
        ce_loss = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    teacher = None
    temperature = 1.0
    distill_weight = 0.0
    ce_weight = 1.0
    if teacher_model is not None and distillation_config is not None:
        teacher = deepcopy(teacher_model).to(device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        temperature = float(distillation_config.get("temperature", 2.0))
        distill_weight = float(distillation_config.get("distill_weight", 1.0))
        ce_weight = float(distillation_config.get("ce_weight", 1.0))

    num_rows = len(train_frame)
    indices = np.arange(num_rows)
    for epoch in range(epochs):
        epoch_rng = np.random.RandomState(seed + epoch)
        epoch_rng.shuffle(indices)
        for start in range(0, num_rows, batch_size):
            batch_indices = indices[start : start + batch_size]
            x_batch = x_tensor[batch_indices]
            y_batch = y_tensor[batch_indices]

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = ce_weight * ce_loss(logits, y_batch)
            if teacher is not None and distill_weight > 0.0:
                with torch.no_grad():
                    teacher_logits = teacher(x_batch)
                loss = loss + (distill_weight * _binary_kl(logits, teacher_logits, temperature=temperature))
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

    return model


def _predict_binary(model: BinaryMLP, frame: pd.DataFrame, feature_columns: List[str], device: str) -> tuple[np.ndarray, np.ndarray]:
    if frame.empty:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.float32)
    model.eval()
    with torch.no_grad():
        x_tensor = torch.as_tensor(frame[feature_columns].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
        score_values = torch.sigmoid(model(x_tensor)).detach().cpu().numpy().astype(np.float32)
    predicted = (score_values >= 0.5).astype(np.int64)
    return predicted, score_values


def _estimate_model_bytes(model: BinaryMLP | None) -> int:
    if model is None:
        return 0
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return int(buffer.getbuffer().nbytes)


def _train_strategy(
    runtime: TorchStrategyRuntime,
    strategy_seed: int,
    model_config: dict,
    feature_columns: List[str],
    window_train: pd.DataFrame,
    historical_train: pd.DataFrame,
    accumulated_train: pd.DataFrame,
    scaffold_column: str,
    device: str,
) -> tuple[TorchStrategyRuntime, float]:
    start = time.perf_counter()
    input_dim = len(feature_columns)
    strategy_type = runtime.strategy_type
    training_config = model_config.get("training", {})
    replay_rng = np.random.RandomState(strategy_seed)

    if strategy_type == "full_retrain":
        runtime.model = _build_model(input_dim=input_dim, model_config=model_config, device=device)
        runtime.model = _train_binary_model(
            model=runtime.model,
            train_frame=accumulated_train,
            feature_columns=feature_columns,
            training_config=training_config,
            device=device,
            seed=strategy_seed,
        )
    elif strategy_type == "warm_start":
        if runtime.model is None:
            runtime.model = _build_model(input_dim=input_dim, model_config=model_config, device=device)
        runtime.model = _train_binary_model(
            model=runtime.model,
            train_frame=window_train,
            feature_columns=feature_columns,
            training_config=training_config,
            device=device,
            seed=strategy_seed,
        )
    elif strategy_type in {"random_replay", "scaffold_replay", "chemotype_coverage_replay"}:
        if runtime.model is None:
            runtime.model = _build_model(input_dim=input_dim, model_config=model_config, device=device)
            runtime.model = _train_binary_model(
                model=runtime.model,
                train_frame=window_train,
                feature_columns=feature_columns,
                training_config=training_config,
                device=device,
                seed=strategy_seed,
            )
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
                    target_type="classification",
                    rng=replay_rng,
                    config=runtime.config,
                )
            combined_frame = pd.concat([window_train, replay_frame], ignore_index=False)
            runtime.model = _train_binary_model(
                model=runtime.model,
                train_frame=combined_frame,
                feature_columns=feature_columns,
                training_config=training_config,
                device=device,
                seed=strategy_seed,
            )
    elif strategy_type == "lwf":
        if runtime.model is None:
            runtime.model = _build_model(input_dim=input_dim, model_config=model_config, device=device)
            runtime.model = _train_binary_model(
                model=runtime.model,
                train_frame=window_train,
                feature_columns=feature_columns,
                training_config=training_config,
                device=device,
                seed=strategy_seed,
            )
        else:
            runtime.model = _train_binary_model(
                model=runtime.model,
                train_frame=window_train,
                feature_columns=feature_columns,
                training_config=training_config,
                device=device,
                seed=strategy_seed,
                teacher_model=runtime.model,
                distillation_config=runtime.config,
            )
    else:
        raise ValueError("Unsupported torch pilot strategy type %s" % strategy_type)

    elapsed = time.perf_counter() - start
    runtime.total_training_seconds += float(elapsed)
    return runtime, float(elapsed)


def run_pytorch_pilot(config_path: Path, tag: str = "", update_latest: bool = True) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    config = _load_config(config_path)
    data_config = config["data"]
    model_config = config["model"]
    output_root = _resolve_path(project_root, config.get("output", {}).get("root_dir", "results/runs_torch_pilot"))
    _ensure_dir(output_root)

    input_path = _resolve_path(project_root, data_config["input_path"])
    frame = pd.read_csv(input_path, sep="\t")
    feature_columns = _infer_feature_columns(frame, prefix=str(data_config.get("feature_prefix", "feature_")))
    target_type = str(data_config.get("target_type", "classification"))
    if target_type != "classification":
        raise ValueError("The PyTorch pilot currently supports classification only.")

    device = _select_device(model_config)
    scaffold_column = str(data_config.get("scaffold_column", "murcko_scaffold"))
    subset_column = str(data_config.get("subset_column", "subset"))
    window_index_column = str(data_config.get("window_index_column", "window_index"))
    window_id_column = str(data_config.get("window_id_column", "window_id"))
    random_seed = int(config.get("random_seed", 11))

    base_name = "%s-%s" % (datetime.now().strftime("%Y%m%d-%H%M%S"), config.get("experiment_name", "torch-maintenance-pilot"))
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
    runtimes = [TorchStrategyRuntime(name=str(item["name"]), strategy_type=str(item["type"]), config=item) for item in config.get("strategies", [])]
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
                feature_columns=feature_columns,
                window_train=window_train,
                historical_train=historical_train,
                accumulated_train=accumulated_train,
                scaffold_column=scaffold_column,
                device=device,
            )
            fp_predicted, fp_scores = _predict_binary(runtime.model, window_test, feature_columns=feature_columns, device=device)
            bp_predicted, bp_scores = _predict_binary(runtime.model, t0_test, feature_columns=feature_columns, device=device)
            fp_metrics = _evaluate_predictions(window_test["label"].to_numpy(), fp_predicted, fp_scores, target_type)
            bp_metrics = _evaluate_predictions(t0_test["label"].to_numpy(), bp_predicted, bp_scores, target_type)
            ood_metrics = {}
            if not holdout_frame.empty:
                ood_predicted, ood_scores = _predict_binary(runtime.model, holdout_frame, feature_columns=feature_columns, device=device)
                ood_metrics = _evaluate_predictions(holdout_frame["label"].to_numpy(), ood_predicted, ood_scores, target_type)

            record = {
                "strategy": runtime.name,
                "strategy_type": runtime.strategy_type,
                "window_index": window_index,
                "window_id": window_id,
                "window_train_rows": int(len(window_train)),
                "historical_train_rows": int(len(historical_train)),
                "training_seconds": float(elapsed),
                "storage_bytes": int(_estimate_model_bytes(runtime.model)),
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
            "device": device,
        }
        for column in [item for item in strategy_frame.columns if item.startswith(("fp_", "bp_", "ood_"))]:
            aggregate["mean_%s" % column] = float(strategy_frame[column].mean())
        aggregate_records.append(aggregate)

    aggregate_frame = pd.DataFrame.from_records(aggregate_records).sort_values("strategy")
    aggregate_frame.to_csv(run_dir / "aggregate_metrics.tsv", sep="\t", index=False)

    summary = {
        "config_path": str(config_path),
        "run_dir": str(run_dir),
        "device": device,
        "random_seed": int(random_seed),
        "num_active_windows": int(len(active_windows)),
        "num_holdout_rows": int(len(holdout_frame)),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if update_latest:
        latest_pointer = output_root / "LATEST.txt"
        latest_pointer.write_text(str(run_dir), encoding="utf-8")

    return run_dir
