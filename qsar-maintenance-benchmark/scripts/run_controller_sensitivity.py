#!/usr/bin/env python3
"""Run controller stability and utility-sensitivity analyses."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train_maintenance_controller.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controller sensitivity sweeps.")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "maintenance_controller_sensitivity"),
        help="Directory for sweep outputs.",
    )
    return parser.parse_args()


def _run_variant(name: str, extra_args: list[str], output_dir: Path) -> dict:
    variant_dir = output_dir / name
    variant_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(TRAIN_SCRIPT), "--output-dir", str(variant_dir)] + extra_args
    subprocess.run(command, check=True)
    summary = json.loads((variant_dir / "summary.json").read_text(encoding="utf-8"))
    summary["variant"] = name
    return summary


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        ("default", []),
        ("depth2", ["--max-depth", "2"]),
        ("depth4", ["--max-depth", "4"]),
        ("leaf2", ["--min-samples-leaf", "2"]),
        ("leaf6", ["--min-samples-leaf", "6"]),
        ("ood_heavy", ["--fp-weight", "0.35", "--ood-weight", "0.45", "--bp-weight", "0.20"]),
        ("fp_heavy", ["--fp-weight", "0.60", "--ood-weight", "0.20", "--bp-weight", "0.20"]),
        ("cost_heavy", ["--time-weight", "0.25", "--storage-weight", "0.10"]),
    ]

    records = []
    for name, extra_args in variants:
        print("Running controller variant: %s" % name)
        records.append(_run_variant(name=name, extra_args=extra_args, output_dir=output_dir))

    frame = pd.DataFrame.from_records(records)
    frame.to_csv(output_dir / "controller_sensitivity.tsv", sep="\t", index=False)

    lines = [
        "# Controller Sensitivity Summary",
        "",
        "| variant | training_accuracy | leave_one_endpoint_out_accuracy | mean_utility_regret |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in frame.iterrows():
        lines.append(
            "| %s | %.4f | %.4f | %.4f |"
            % (
                row["variant"],
                float(row["training_accuracy"]),
                float(row["leave_one_endpoint_out_accuracy"]),
                float(row["mean_utility_regret"]),
            )
        )
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote controller sensitivity outputs under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
