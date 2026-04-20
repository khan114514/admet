#!/usr/bin/env python3
"""Extract, clean, and prepare ChEMBL 36 ADMET endpoint datasets for the benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.chembl import extract_and_clean_all_endpoints, load_endpoint_spec  # noqa: E402
from qsar_maintenance_benchmark.data import prepare_temporal_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cleaned ChEMBL 36 ADMET endpoint data for the benchmark.")
    parser.add_argument(
        "--spec",
        default=str(PROJECT_ROOT / "configs" / "chembl36_admet_endpoints.json"),
        help="Endpoint specification JSON.",
    )
    parser.add_argument(
        "--sqlite-path",
        default="",
        help="Optional ChEMBL SQLite path override.",
    )
    parser.add_argument(
        "--raw-output-dir",
        default=str(PROJECT_ROOT / "data" / "raw" / "chembl36" / "endpoints"),
        help="Directory for cleaned raw per-endpoint CSV files.",
    )
    parser.add_argument(
        "--prepared-output-dir",
        default=str(PROJECT_ROOT / "data" / "prepared" / "chembl36"),
        help="Directory for prepared temporal per-endpoint TSV files.",
    )
    parser.add_argument(
        "--manifest-output",
        default=str(PROJECT_ROOT / "results" / "manifests" / "chembl36_endpoint_manifest.json"),
        help="Endpoint manifest JSON output.",
    )
    parser.add_argument("--feature-method", choices=["hashed_smiles", "ecfp"], default="ecfp", help="Prepared feature method.")
    parser.add_argument("--num-features", type=int, default=2048, help="Prepared feature dimension.")
    parser.add_argument("--ecfp-radius", type=int, default=2, help="Morgan fingerprint radius.")
    parser.add_argument("--holdout-years", type=int, default=2, help="Years reserved for holdout.")
    parser.add_argument("--window-span-years", type=int, default=2, help="Target years per update window.")
    parser.add_argument("--min-t0-rows", type=int, default=400, help="Minimum rows for t0.")
    parser.add_argument("--min-update-rows", type=int, default=150, help="Minimum rows for update windows.")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Per-window test fraction.")
    parser.add_argument("--random-seed", type=int, default=11, help="Random seed.")
    return parser.parse_args()


def _write_endpoint_config(config_path: Path, prepared_path: Path, experiment_name: str) -> None:
    payload = {
        "experiment_name": experiment_name,
        "data": {
            "input_path": str(prepared_path),
            "feature_prefix": "feature_",
            "sample_id_column": "sample_id",
            "smiles_column": "canonical_smiles",
            "label_column": "label",
            "target_type": "classification",
            "window_index_column": "window_index",
            "window_id_column": "window_id",
            "subset_column": "subset",
            "scaffold_column": "murcko_scaffold",
        },
        "model": {
            "family": "mlp",
            "hidden_layer_sizes": [128, 64],
            "alpha": 0.0001,
            "learning_rate_init": 0.001,
            "max_iter": 200,
        },
        "strategies": [
            {"name": "full_retrain", "type": "full_retrain"},
            {"name": "warm_start", "type": "warm_start"},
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
                    "minority_balance": 0.05
                }
            },
            {"name": "ensemble", "type": "ensemble"},
        ],
        "evaluation": {
            "primary_metric": "roc_auc"
        },
        "output": {
            "root_dir": "results/runs"
        },
        "random_seed": 11,
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def main() -> int:
    args = parse_args()
    spec_path = Path(args.spec).resolve()
    spec = load_endpoint_spec(spec_path)
    sqlite_path = Path(args.sqlite_path).resolve() if args.sqlite_path else (PROJECT_ROOT / spec["source"]["sqlite_path"]).resolve()
    raw_output_dir = Path(args.raw_output_dir).resolve()
    prepared_output_dir = Path(args.prepared_output_dir).resolve()
    manifest_output = Path(args.manifest_output).resolve()
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    prepared_output_dir.mkdir(parents=True, exist_ok=True)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)

    cleaned_frames, manifest_frame = extract_and_clean_all_endpoints(sqlite_path=sqlite_path, spec=spec)

    manifest_records = []
    for cleaned_frame in cleaned_frames:
        if cleaned_frame.empty:
            continue
        endpoint_id = str(cleaned_frame["endpoint"].iloc[0])
        endpoint_manifest = manifest_frame[manifest_frame["endpoint_id"] == endpoint_id]
        if endpoint_manifest.empty:
            continue
        endpoint_summary = endpoint_manifest.iloc[0].to_dict()
        minimum_rows = int(spec["global_filters"]["minimum_rows_after_cleaning"])
        raw_csv_path = raw_output_dir / ("%s.csv" % endpoint_id)
        cleaned_frame.to_csv(raw_csv_path, index=False)

        endpoint_summary["raw_csv_path"] = str(raw_csv_path)
        endpoint_summary["status"] = "raw_only"

        if int(endpoint_summary["rows_after_deduplication"]) >= minimum_rows:
            prepared_path = prepared_output_dir / ("%s.temporal.tsv" % endpoint_id)
            prepared_summary_path = prepared_output_dir / ("%s.temporal.summary.json" % endpoint_id)
            _, temporal_summary = prepare_temporal_dataset(
                input_path=raw_csv_path,
                output_path=prepared_path,
                summary_path=prepared_summary_path,
                smiles_column="canonical_smiles",
                label_column="label",
                year_column="publication_year",
                sample_id_column="sample_id",
                endpoint_column="endpoint",
                endpoint_value=endpoint_id,
                target_type="classification",
                feature_method=args.feature_method,
                num_features=args.num_features,
                ecfp_radius=args.ecfp_radius,
                holdout_years=args.holdout_years,
                window_span_years=args.window_span_years,
                min_t0_rows=args.min_t0_rows,
                min_update_rows=args.min_update_rows,
                test_fraction=args.test_fraction,
                random_seed=args.random_seed,
            )
            config_path = PROJECT_ROOT / "configs" / "generated" / ("%s.json" % endpoint_id)
            _write_endpoint_config(config_path=config_path, prepared_path=prepared_path, experiment_name=endpoint_id)

            endpoint_summary["status"] = "prepared"
            endpoint_summary["prepared_tsv_path"] = str(prepared_path)
            endpoint_summary["prepared_summary_path"] = str(prepared_summary_path)
            endpoint_summary["config_path"] = str(config_path)
            endpoint_summary["temporal_summary"] = temporal_summary

        manifest_records.append(endpoint_summary)

    manifest_output.write_text(json.dumps(_json_safe(manifest_records), indent=2), encoding="utf-8")
    print("Wrote endpoint manifest: %s" % manifest_output)
    prepared_count = sum(1 for item in manifest_records if item.get("status") == "prepared")
    print("Prepared endpoints: %d" % prepared_count)
    print("Total extracted endpoints: %d" % len(manifest_records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
