#!/usr/bin/env python3
"""Run the maintenance benchmark across all generated endpoint configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.experiment import run_benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all generated ChEMBL endpoint configs.")
    parser.add_argument(
        "--config-dir",
        default=str(PROJECT_ROOT / "configs" / "generated"),
        help="Directory containing per-endpoint config JSON files.",
    )
    parser.add_argument(
        "--output-manifest",
        default=str(PROJECT_ROOT / "results" / "manifests" / "latest_endpoint_suite_runs.json"),
        help="Output manifest recording config to run-dir mapping.",
    )
    parser.add_argument(
        "--tag",
        default="chembl36-suite",
        help="Run tag appended to each endpoint benchmark directory.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on the number of configs to run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_dir = Path(args.config_dir).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    config_paths = sorted(config_dir.glob("*.json"))
    if args.limit > 0:
        config_paths = config_paths[: args.limit]

    records = []
    for config_path in config_paths:
        print("Running config: %s" % config_path.name)
        run_dir = run_benchmark(config_path=config_path, tag=args.tag, update_latest=False)
        records.append(
            {
                "config_path": str(config_path),
                "config_name": config_path.name,
                "run_dir": str(run_dir),
            }
        )

    output_manifest.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Wrote suite manifest: %s" % output_manifest)
    print("Completed runs: %d" % len(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
