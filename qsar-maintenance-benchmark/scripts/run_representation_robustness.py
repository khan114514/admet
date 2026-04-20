#!/usr/bin/env python3
"""Run representation/base-learner robustness checks on representative endpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.data import prepare_temporal_dataset  # noqa: E402
from qsar_maintenance_benchmark.experiment import run_benchmark  # noqa: E402


REPRESENTATIVE_ENDPOINTS = [
    "herg_kcnh2_inhibition",
    "cyp3a4_inhibition",
    "abcb11_bsep_inhibition",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run representation/base-learner robustness experiments.")
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "results" / "manifests" / "chembl36_endpoint_manifest.json"),
        help="Endpoint manifest JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "robustness"),
        help="Directory for robustness outputs.",
    )
    parser.add_argument(
        "--tag",
        default="robustness",
        help="Run tag appended to each robustness benchmark run.",
    )
    return parser.parse_args()


def _load_manifest(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _make_config(prepared_path: Path, endpoint_id: str, feature_method: str, learner_family: str) -> dict:
    model = {
        "mlp": {"family": "mlp", "hidden_layer_sizes": [128, 64], "alpha": 0.0001, "learning_rate_init": 0.001, "max_iter": 200},
        "random_forest": {"family": "random_forest", "n_estimators": 300, "max_depth": None, "n_jobs": -1},
    }[learner_family]
    strategies = [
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
    if learner_family != "random_forest":
        strategies.insert(1, {"name": "warm_start", "type": "warm_start"})

    return {
        "experiment_name": f"{endpoint_id}_{feature_method}_{learner_family}",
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
        "model": model,
        "strategies": strategies,
        "evaluation": {"primary_metric": "roc_auc"},
        "output": {"root_dir": "results/runs"},
        "random_seed": 11,
    }


def main() -> int:
    args = parse_args()
    manifest = _load_manifest(Path(args.manifest).resolve())
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dir = output_dir / "configs"
    prepared_dir = output_dir / "prepared"
    config_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    prepared_lookup = {item["endpoint_id"]: item for item in manifest if item.get("status") == "prepared"}

    # Build RDKit descriptor prepared tables once per endpoint; reuse existing ECFP prepared tables.
    endpoint_feature_paths = {}
    for endpoint_id in REPRESENTATIVE_ENDPOINTS:
        manifest_item = prepared_lookup[endpoint_id]
        endpoint_feature_paths[(endpoint_id, "ecfp")] = Path(manifest_item["prepared_tsv_path"]).resolve()
        raw_csv_path = Path(manifest_item["raw_csv_path"]).resolve()
        rdkit_prepared_path = prepared_dir / f"{endpoint_id}.rdkit_descriptors.temporal.tsv"
        rdkit_summary_path = prepared_dir / f"{endpoint_id}.rdkit_descriptors.temporal.summary.json"
        if not rdkit_prepared_path.exists():
            prepare_temporal_dataset(
                input_path=raw_csv_path,
                output_path=rdkit_prepared_path,
                summary_path=rdkit_summary_path,
                smiles_column="canonical_smiles",
                label_column="label",
                year_column="publication_year",
                sample_id_column="sample_id",
                endpoint_column="endpoint",
                endpoint_value=endpoint_id,
                target_type="classification",
                feature_method="rdkit_descriptors",
                num_features=20,
                ecfp_radius=2,
                holdout_years=2,
                window_span_years=2,
                min_t0_rows=400,
                min_update_rows=150,
                test_fraction=0.2,
                random_seed=11,
            )
        endpoint_feature_paths[(endpoint_id, "rdkit_descriptors")] = rdkit_prepared_path

    combinations = [
        ("ecfp", "mlp"),
        ("ecfp", "random_forest"),
        ("rdkit_descriptors", "mlp"),
        ("rdkit_descriptors", "random_forest"),
    ]

    run_records = []
    for endpoint_id in REPRESENTATIVE_ENDPOINTS:
        for feature_method, learner_family in combinations:
            if feature_method == "ecfp" and learner_family == "mlp":
                # Main benchmark already covers this condition; reuse the latest suite-v2 run for this endpoint.
                continue
            config = _make_config(
                prepared_path=endpoint_feature_paths[(endpoint_id, feature_method)],
                endpoint_id=endpoint_id,
                feature_method=feature_method,
                learner_family=learner_family,
            )
            config_path = config_dir / f"{endpoint_id}.{feature_method}.{learner_family}.json"
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            run_dir = run_benchmark(config_path=config_path, tag=args.tag, update_latest=False)
            run_records.append(
                {
                    "endpoint_id": endpoint_id,
                    "feature_method": feature_method,
                    "learner_family": learner_family,
                    "config_path": str(config_path),
                    "run_dir": str(run_dir),
                }
            )

    # Also record the main-suite ECFP+MLP reference rows for the same endpoints.
    suite_summary = pd.read_csv(PROJECT_ROOT / "results" / "analysis" / "chembl36_suite" / "endpoint_strategy_summary.tsv", sep="\t")
    baseline_rows = suite_summary[suite_summary["endpoint_id"].isin(REPRESENTATIVE_ENDPOINTS)].copy()
    baseline_rows["feature_method"] = "ecfp"
    baseline_rows["learner_family"] = "mlp"

    new_rows = []
    for item in run_records:
        aggregate = pd.read_csv(Path(item["run_dir"]) / "aggregate_metrics.tsv", sep="\t")
        aggregate["endpoint_id"] = item["endpoint_id"]
        aggregate["feature_method"] = item["feature_method"]
        aggregate["learner_family"] = item["learner_family"]
        aggregate["run_dir"] = item["run_dir"]
        new_rows.append(aggregate)

    robustness_frame = pd.concat([baseline_rows] + new_rows, ignore_index=True, sort=False)
    robustness_frame.to_csv(output_dir / "robustness_summary.tsv", sep="\t", index=False)

    # Relative-to-full-retrain FP gap within each endpoint/feature/learner condition.
    full_rows = (
        robustness_frame[robustness_frame["strategy_type"] == "full_retrain"][
            ["endpoint_id", "feature_method", "learner_family", "mean_fp_roc_auc"]
        ]
        .rename(columns={"mean_fp_roc_auc": "full_retrain_mean_fp_roc_auc"})
    )
    deltas = robustness_frame.merge(full_rows, on=["endpoint_id", "feature_method", "learner_family"], how="left")
    deltas["delta_fp_vs_full_retrain"] = deltas["mean_fp_roc_auc"] - deltas["full_retrain_mean_fp_roc_auc"]
    deltas.to_csv(output_dir / "robustness_deltas.tsv", sep="\t", index=False)

    overview = (
        deltas.groupby(["feature_method", "learner_family", "strategy"], dropna=False)
        .agg(
            endpoints=("endpoint_id", "nunique"),
            mean_fp_roc_auc=("mean_fp_roc_auc", "mean"),
            mean_ood_roc_auc=("mean_ood_roc_auc", "mean"),
            mean_delta_fp_vs_full_retrain=("delta_fp_vs_full_retrain", "mean"),
        )
        .reset_index()
        .sort_values(["feature_method", "learner_family", "mean_fp_roc_auc"], ascending=[True, True, False])
    )
    overview.to_csv(output_dir / "robustness_overview.tsv", sep="\t", index=False)

    (output_dir / "run_manifest.json").write_text(json.dumps(run_records, indent=2), encoding="utf-8")
    print("Wrote robustness outputs under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
