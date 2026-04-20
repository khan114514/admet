#!/usr/bin/env python3
"""Compare multiple suite-level strategy overviews side by side."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_VARIANTS = {
    "base": PROJECT_ROOT / "results" / "analysis" / "chembl36_suite" / "strategy_overview.tsv",
    "tuned_backbone": PROJECT_ROOT / "results" / "analysis" / "chembl36_suite_tuned_backbone" / "strategy_overview.tsv",
    "highcap_tuned_backbone": PROJECT_ROOT / "results" / "analysis" / "chembl36_suite_tuned_backbone_highcap" / "strategy_overview.tsv",
    "rf_backbone": PROJECT_ROOT / "results" / "analysis" / "chembl36_suite_rf_backbone" / "strategy_overview.tsv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare multiple suite overviews side by side.")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "suite_variant_comparison"),
        help="Directory for comparison outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for variant_name, path in DEFAULT_VARIANTS.items():
        if not path.exists():
            continue
        frame = pd.read_csv(path, sep="\t").copy()
        frame["variant"] = variant_name
        frames.append(frame)

    if not frames:
        raise FileNotFoundError("No suite overview files found to compare.")

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(output_dir / "combined_strategy_overviews.tsv", sep="\t", index=False)

    pivot_fp = combined.pivot_table(index="strategy", columns="variant", values="mean_fp_roc_auc")
    pivot_ood = combined.pivot_table(index="strategy", columns="variant", values="mean_ood_roc_auc")
    pivot_time = combined.pivot_table(index="strategy", columns="variant", values="mean_time_relative_to_full_retrain")

    delta_frames = []
    if "base" in combined["variant"].unique():
        base = combined[combined["variant"] == "base"][["strategy", "mean_fp_roc_auc", "mean_ood_roc_auc"]].rename(
            columns={
                "mean_fp_roc_auc": "base_fp",
                "mean_ood_roc_auc": "base_ood",
            }
        )
        for variant_name in sorted(set(combined["variant"]) - {"base"}):
            variant = combined[combined["variant"] == variant_name][["strategy", "mean_fp_roc_auc", "mean_ood_roc_auc"]].copy()
            merged = variant.merge(base, on="strategy", how="left")
            merged["variant"] = variant_name
            merged["delta_fp_vs_base"] = merged["mean_fp_roc_auc"] - merged["base_fp"]
            merged["delta_ood_vs_base"] = merged["mean_ood_roc_auc"] - merged["base_ood"]
            delta_frames.append(
                merged[["strategy", "variant", "mean_fp_roc_auc", "mean_ood_roc_auc", "delta_fp_vs_base", "delta_ood_vs_base"]]
            )
    if delta_frames:
        pd.concat(delta_frames, ignore_index=True).to_csv(output_dir / "delta_vs_base.tsv", sep="\t", index=False)

    markdown_lines = [
        "# Suite Variant Comparison",
        "",
        "## Mean FP ROC-AUC",
        pivot_fp.to_markdown(),
        "",
        "## Mean OOD ROC-AUC",
        pivot_ood.to_markdown(),
        "",
        "## Relative Time",
        pivot_time.to_markdown(),
    ]
    (output_dir / "comparison.md").write_text("\n".join(markdown_lines), encoding="utf-8")
    print("Wrote suite comparison outputs under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
