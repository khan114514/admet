"""Drift metrics for temporal QSAR maintenance windows."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd

from qsar_maintenance_benchmark.chemistry import ecfp_bit_matrix


def _safe_histogram(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(values, bins=bins, density=False)
    hist = hist.astype(np.float64) + 1e-8
    hist /= np.clip(hist.sum(), 1e-12, None)
    return hist


def _symmetric_kl_divergence(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float64)
    right = right.astype(np.float64)
    return float(0.5 * np.sum(left * np.log(left / right)) + 0.5 * np.sum(right * np.log(right / left)))


def _property_drift(train_values: np.ndarray, current_values: np.ndarray, bins: int = 12) -> float:
    train_values = train_values[np.isfinite(train_values)]
    current_values = current_values[np.isfinite(current_values)]
    if len(train_values) == 0 or len(current_values) == 0:
        return float("nan")

    lo = float(min(train_values.min(), current_values.min()))
    hi = float(max(train_values.max(), current_values.max()))
    if np.isclose(lo, hi):
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    return _symmetric_kl_divergence(_safe_histogram(train_values, edges), _safe_histogram(current_values, edges))


def _nearest_neighbor_tanimoto_distances(query_smiles: Iterable[str], reference_smiles: Iterable[str], n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    query_bits = ecfp_bit_matrix(query_smiles, n_bits=n_bits, radius=radius)
    reference_bits = ecfp_bit_matrix(reference_smiles, n_bits=n_bits, radius=radius)
    if len(query_bits) == 0 or len(reference_bits) == 0:
        return np.array([], dtype=np.float32)

    reference_sums = reference_bits.sum(axis=1)
    distances: List[float] = []
    for query in query_bits:
        query_sum = float(query.sum())
        intersections = reference_bits @ query
        unions = np.clip(reference_sums + query_sum - intersections, 1e-8, None)
        similarities = intersections / unions
        distances.append(float(1.0 - np.max(similarities)))
    return np.asarray(distances, dtype=np.float32)


def compute_step_drift(
    historical_train: pd.DataFrame,
    current_train: pd.DataFrame,
    smiles_column: str = "canonical_smiles",
    scaffold_column: str = "murcko_scaffold",
) -> dict:
    if historical_train.empty or current_train.empty:
        return {
            "scaffold_novelty_rate": float("nan"),
            "nn_tanimoto_distance_mean": float("nan"),
            "nn_tanimoto_distance_median": float("nan"),
            "mw_kl": float("nan"),
            "logp_kl": float("nan"),
            "tpsa_kl": float("nan"),
        }

    historical_scaffolds = set(historical_train[scaffold_column].fillna("").astype(str))
    current_scaffolds = current_train[scaffold_column].fillna("").astype(str).tolist()
    current_nonempty_scaffolds = [scaffold for scaffold in current_scaffolds if scaffold]
    scaffold_novelty = float(
        np.mean([1.0 if scaffold not in historical_scaffolds else 0.0 for scaffold in current_nonempty_scaffolds])
    ) if current_nonempty_scaffolds else float("nan")

    nn_distances = _nearest_neighbor_tanimoto_distances(
        current_train[smiles_column].astype(str),
        historical_train[smiles_column].astype(str),
    )
    return {
        "scaffold_novelty_rate": scaffold_novelty,
        "nn_tanimoto_distance_mean": float(np.mean(nn_distances)) if len(nn_distances) else float("nan"),
        "nn_tanimoto_distance_median": float(np.median(nn_distances)) if len(nn_distances) else float("nan"),
        "mw_kl": _property_drift(historical_train["mw"].to_numpy(dtype=np.float64), current_train["mw"].to_numpy(dtype=np.float64)),
        "logp_kl": _property_drift(historical_train["logp"].to_numpy(dtype=np.float64), current_train["logp"].to_numpy(dtype=np.float64)),
        "tpsa_kl": _property_drift(historical_train["tpsa"].to_numpy(dtype=np.float64), current_train["tpsa"].to_numpy(dtype=np.float64)),
    }


def compute_drift_table(
    frame: pd.DataFrame,
    subset_column: str = "subset",
    window_index_column: str = "window_index",
    window_id_column: str = "window_id",
    smiles_column: str = "canonical_smiles",
    scaffold_column: str = "murcko_scaffold",
) -> pd.DataFrame:
    active_windows = (
        frame.loc[frame[subset_column] != "holdout", [window_index_column, window_id_column]]
        .drop_duplicates()
        .sort_values(window_index_column)
    )

    records = []
    for _, row in active_windows.iterrows():
        window_index = int(row[window_index_column])
        window_id = str(row[window_id_column])
        if window_index == 0:
            continue

        historical_train = frame[(frame[window_index_column] < window_index) & (frame[subset_column] == "train")].copy()
        current_train = frame[(frame[window_index_column] == window_index) & (frame[subset_column] == "train")].copy()
        metrics = compute_step_drift(
            historical_train=historical_train,
            current_train=current_train,
            smiles_column=smiles_column,
            scaffold_column=scaffold_column,
        )
        metrics.update(
            {
                "window_index": window_index,
                "window_id": window_id,
                "historical_train_rows": int(len(historical_train)),
                "current_train_rows": int(len(current_train)),
            }
        )
        records.append(metrics)
    return pd.DataFrame.from_records(records)
