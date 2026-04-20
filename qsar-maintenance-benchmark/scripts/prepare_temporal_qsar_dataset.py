#!/usr/bin/env python3
"""Prepare a temporal single-endpoint QSAR dataset from a raw CSV or TSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.data import prepare_temporal_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a temporal QSAR maintenance dataset.")
    parser.add_argument("--input", required=True, help="Path to the raw CSV or TSV.")
    parser.add_argument("--output", required=True, help="Path to the prepared TSV output.")
    parser.add_argument("--summary-output", default="", help="Optional summary JSON output path.")
    parser.add_argument("--smiles-column", default="smiles", help="Input SMILES column.")
    parser.add_argument("--label-column", default="label", help="Input label column.")
    parser.add_argument("--year-column", default="publication_year", help="Input publication-year column.")
    parser.add_argument("--sample-id-column", default="sample_id", help="Input sample id column.")
    parser.add_argument("--endpoint-column", default="endpoint", help="Input endpoint column.")
    parser.add_argument("--endpoint-value", default="", help="Optional endpoint value filter.")
    parser.add_argument("--target-type", choices=["classification", "regression"], default="classification", help="Prediction target type.")
    parser.add_argument("--feature-method", choices=["hashed_smiles", "ecfp"], default="ecfp", help="Feature builder.")
    parser.add_argument("--num-features", type=int, default=256, help="Feature dimension.")
    parser.add_argument("--ecfp-radius", type=int, default=2, help="Morgan fingerprint radius.")
    parser.add_argument("--holdout-years", type=int, default=1, help="Number of most recent years reserved for holdout.")
    parser.add_argument("--window-span-years", type=int, default=2, help="Target number of years per update window.")
    parser.add_argument("--min-t0-rows", type=int, default=8, help="Minimum number of rows for the initial window.")
    parser.add_argument("--min-update-rows", type=int, default=4, help="Minimum number of rows per update window.")
    parser.add_argument("--test-fraction", type=float, default=0.25, help="Per-window test fraction.")
    parser.add_argument("--random-seed", type=int, default=11, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = Path(args.output).resolve()
    summary_path = Path(args.summary_output).resolve() if args.summary_output else output_path.with_suffix(".summary.json")
    _, summary = prepare_temporal_dataset(
        input_path=Path(args.input).resolve(),
        output_path=output_path,
        summary_path=summary_path,
        smiles_column=args.smiles_column,
        label_column=args.label_column,
        year_column=args.year_column,
        sample_id_column=args.sample_id_column,
        endpoint_column=args.endpoint_column,
        endpoint_value=args.endpoint_value,
        target_type=args.target_type,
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
    print("Prepared temporal dataset: %s" % output_path)
    print("Summary written to: %s" % summary_path)
    print("Windows: %d" % len(summary["window_summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
