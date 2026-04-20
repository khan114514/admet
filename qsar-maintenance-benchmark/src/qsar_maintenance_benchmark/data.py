"""Temporal dataset preparation for single-endpoint QSAR maintenance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from qsar_maintenance_benchmark.chemistry import attach_chemistry_columns
from qsar_maintenance_benchmark.features import build_feature_frame


@dataclass
class WindowDefinition:
    window_id: str
    window_index: int
    years: List[int]


def infer_sep(path: Path) -> str:
    return "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","


def _split_frame(frame: pd.DataFrame, target_type: str, label_column: str, test_fraction: float, random_seed: int) -> pd.DataFrame:
    frame = frame.copy()
    if len(frame) < 4 or test_fraction <= 0.0:
        frame["subset"] = "train"
        return frame

    indices = np.arange(len(frame))
    stratify = None
    if target_type == "classification":
        label_counts = frame[label_column].value_counts()
        if len(label_counts) >= 2 and int(label_counts.min()) >= 2:
            stratify = frame[label_column]

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=random_seed,
        shuffle=True,
        stratify=stratify,
    )
    frame["subset"] = "train"
    frame.iloc[test_idx, frame.columns.get_loc("subset")] = "test"
    return frame


def _build_window_definitions(year_counts: Dict[int, int], holdout_years: int, window_span_years: int, min_t0_rows: int, min_update_rows: int) -> tuple[List[WindowDefinition], List[int]]:
    sorted_years = sorted(int(year) for year in year_counts.keys())
    if len(sorted_years) <= holdout_years:
        raise ValueError("Not enough distinct years to reserve holdout years.")

    holdout = sorted_years[-holdout_years:]
    active_years = sorted_years[:-holdout_years]
    windows: List[WindowDefinition] = []

    cursor = 0
    initial_years: List[int] = []
    initial_rows = 0
    while cursor < len(active_years) and (initial_rows < min_t0_rows or len(initial_years) < window_span_years):
        current_year = active_years[cursor]
        initial_years.append(current_year)
        initial_rows += int(year_counts[current_year])
        cursor += 1
    windows.append(WindowDefinition(window_id="t0", window_index=0, years=initial_years))

    update_index = 1
    while cursor < len(active_years):
        bucket_years = active_years[cursor : cursor + window_span_years]
        bucket_rows = sum(int(year_counts[year]) for year in bucket_years)
        cursor += len(bucket_years)

        while cursor < len(active_years) and bucket_rows < min_update_rows:
            bucket_years.append(active_years[cursor])
            bucket_rows += int(year_counts[active_years[cursor]])
            cursor += 1

        windows.append(WindowDefinition(window_id="t%d" % update_index, window_index=update_index, years=bucket_years))
        update_index += 1

    if len(windows) < 2:
        raise ValueError("Need at least one update window in addition to t0.")

    return windows, holdout


def prepare_temporal_dataset(
    input_path: Path,
    output_path: Path,
    summary_path: Path,
    smiles_column: str = "smiles",
    label_column: str = "label",
    year_column: str = "publication_year",
    sample_id_column: str = "sample_id",
    endpoint_column: str = "endpoint",
    endpoint_value: str = "",
    target_type: str = "classification",
    feature_method: str = "ecfp",
    num_features: int = 256,
    ecfp_radius: int = 2,
    holdout_years: int = 1,
    window_span_years: int = 2,
    min_t0_rows: int = 8,
    min_update_rows: int = 4,
    test_fraction: float = 0.25,
    random_seed: int = 11,
) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(input_path, sep=infer_sep(input_path))
    if endpoint_value:
        if endpoint_column not in frame.columns:
            raise ValueError("Endpoint column %s is missing." % endpoint_column)
        frame = frame[frame[endpoint_column].astype(str) == str(endpoint_value)].copy()

    required = [smiles_column, label_column, year_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: %s" % ", ".join(missing))

    if sample_id_column not in frame.columns:
        frame[sample_id_column] = ["sample_%06d" % idx for idx in range(len(frame))]
    if endpoint_column not in frame.columns:
        frame[endpoint_column] = endpoint_value or "endpoint"

    frame = attach_chemistry_columns(frame, smiles_column=smiles_column)
    frame = frame[frame["canonical_smiles"] != ""].copy()
    frame[year_column] = frame[year_column].astype(int)
    frame = frame.drop_duplicates(subset=[endpoint_column, "canonical_smiles", year_column, label_column]).reset_index(drop=True)

    year_counts = frame[year_column].value_counts().sort_index().to_dict()
    windows, holdout_year_values = _build_window_definitions(
        year_counts=year_counts,
        holdout_years=holdout_years,
        window_span_years=window_span_years,
        min_t0_rows=min_t0_rows,
        min_update_rows=min_update_rows,
    )

    window_map = {}
    for window in windows:
        for year in window.years:
            window_map[int(year)] = window

    prepared_frames = []
    for window in windows:
        window_frame = frame[frame[year_column].isin(window.years)].copy().reset_index(drop=True)
        window_frame = _split_frame(
            window_frame,
            target_type=target_type,
            label_column=label_column,
            test_fraction=test_fraction,
            random_seed=random_seed + window.window_index,
        )
        window_frame["window_id"] = window.window_id
        window_frame["window_index"] = window.window_index
        prepared_frames.append(window_frame)

    holdout_frame = frame[frame[year_column].isin(holdout_year_values)].copy()
    holdout_frame["subset"] = "holdout"
    holdout_frame["window_id"] = "holdout"
    holdout_frame["window_index"] = max(window.window_index for window in windows) + 1
    prepared_frames.append(holdout_frame)

    prepared = pd.concat(prepared_frames, ignore_index=True)
    feature_frame = build_feature_frame(
        prepared["canonical_smiles"],
        feature_method=feature_method,
        num_features=num_features,
        ecfp_radius=ecfp_radius,
    )
    feature_frame.index = prepared.index

    output_frame = pd.DataFrame(
        {
            "sample_id": prepared[sample_id_column].astype(str),
            "endpoint": prepared[endpoint_column].astype(str),
            "original_smiles": prepared[smiles_column].astype(str),
            "canonical_smiles": prepared["canonical_smiles"].astype(str),
            "label": prepared[label_column],
            "publication_year": prepared[year_column].astype(int),
            "window_id": prepared["window_id"].astype(str),
            "window_index": prepared["window_index"].astype(int),
            "subset": prepared["subset"].astype(str),
            "murcko_scaffold": prepared["murcko_scaffold"].astype(str),
            "mw": prepared["mw"].astype(float),
            "logp": prepared["logp"].astype(float),
            "tpsa": prepared["tpsa"].astype(float),
        }
    )
    output_frame = pd.concat([output_frame, feature_frame], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output_path, sep="\t", index=False)

    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "num_rows": int(len(output_frame)),
        "endpoint": str(output_frame["endpoint"].iloc[0]) if len(output_frame) else endpoint_value,
        "target_type": target_type,
        "feature_method": feature_method,
        "num_features": int(feature_frame.shape[1]),
        "window_summary": [
            {
                "window_id": window.window_id,
                "window_index": int(window.window_index),
                "years": window.years,
                "num_rows": int(len(output_frame[output_frame["window_id"] == window.window_id])),
                "num_train_rows": int(len(output_frame[(output_frame["window_id"] == window.window_id) & (output_frame["subset"] == "train")])),
                "num_test_rows": int(len(output_frame[(output_frame["window_id"] == window.window_id) & (output_frame["subset"] == "test")])),
            }
            for window in windows
        ],
        "holdout_years": holdout_year_values,
        "holdout_rows": int(len(output_frame[output_frame["subset"] == "holdout"])),
        "label_distribution": output_frame["label"].value_counts().to_dict(),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_frame, summary
