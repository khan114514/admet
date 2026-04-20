#!/usr/bin/env python3
"""Run a temporal QSAR maintenance benchmark from a JSON config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.experiment import run_benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the temporal QSAR maintenance benchmark.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "toy_temporal_benchmark.json"),
        help="Path to the benchmark config JSON.",
    )
    parser.add_argument("--tag", default="", help="Optional run tag.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = run_benchmark(config_path=Path(args.config).resolve(), tag=args.tag, update_latest=True)
    print("Run completed: %s" % run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
