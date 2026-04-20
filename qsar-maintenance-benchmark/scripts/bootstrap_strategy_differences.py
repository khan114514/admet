#!/usr/bin/env python3
"""Bootstrap endpoint-level confidence intervals for key strategy differences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap key strategy differences from the endpoint suite.")
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "results" / "analysis" / "chembl36_suite" / "endpoint_strategy_summary.tsv"),
        help="Endpoint strategy summary TSV.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "bootstrap_stats"),
        help="Directory for bootstrap outputs.",
    )
    parser.add_argument("--num-bootstrap", type=int, default=5000, help="Number of endpoint bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=11, help="Random seed.")
    return parser.parse_args()


def _pairwise_difference(frame: pd.DataFrame, left: str, right: str, metric: str) -> np.ndarray:
    pivot = frame.pivot_table(index="endpoint_id", columns="strategy", values=metric)
    valid = pivot[[left, right]].dropna()
    return (valid[left] - valid[right]).to_numpy(dtype=np.float64)


def _bootstrap_mean_ci(values: np.ndarray, num_bootstrap: int, rng: np.random.RandomState) -> dict:
    if len(values) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    means = []
    for _ in range(num_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(float(np.mean(sample)))
    means = np.asarray(means, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(Path(args.input).resolve(), sep="\t")
    rng = np.random.RandomState(args.seed)

    comparisons = [
        ("chemotype_coverage_replay_30", "scaffold_replay_30", "mean_fp_roc_auc"),
        ("chemotype_coverage_replay_30", "random_replay_30", "mean_fp_roc_auc"),
        ("chemotype_coverage_replay_30", "scaffold_replay_30", "mean_ood_roc_auc"),
        ("ensemble", "full_retrain", "mean_ood_roc_auc"),
    ]

    records = []
    for left, right, metric in comparisons:
        values = _pairwise_difference(frame, left=left, right=right, metric=metric)
        summary = _bootstrap_mean_ci(values, num_bootstrap=args.num_bootstrap, rng=rng)
        summary.update({"left_strategy": left, "right_strategy": right, "metric": metric, "num_endpoints": int(len(values))})
        records.append(summary)

    result_frame = pd.DataFrame.from_records(records)
    result_frame.to_csv(output_dir / "strategy_difference_bootstrap.tsv", sep="\t", index=False)
    (output_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Wrote bootstrap outputs under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
