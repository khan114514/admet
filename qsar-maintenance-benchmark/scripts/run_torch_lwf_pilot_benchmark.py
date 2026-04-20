#!/usr/bin/env python3
"""Run the PyTorch matched-backbone LwF pilot for one endpoint config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.torch_pilot import run_pytorch_pilot  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a PyTorch LwF maintenance pilot config.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the endpoint config JSON.",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Optional run tag appended to the allocated run directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    run_dir = run_pytorch_pilot(config_path=config_path, tag=args.tag, update_latest=True)
    print("PyTorch pilot run directory: %s" % run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
