#!/usr/bin/env python3
"""Run the PyTorch matched-backbone LwF pilot across configs and seeds."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.torch_pilot import run_pytorch_pilot  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PyTorch LwF pilot suite across multiple random seeds.")
    parser.add_argument(
        "--config-dir",
        default=str(PROJECT_ROOT / "configs" / "torch_lwf_pilot"),
        help="Directory containing pilot endpoint config JSON files.",
    )
    parser.add_argument(
        "--generated-config-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "torch_lwf_pilot" / "generated_configs"),
        help="Directory to write seed-adjusted config JSON files.",
    )
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "results" / "runs_torch_lwf_pilot"),
        help="Root directory for pilot run directories.",
    )
    parser.add_argument(
        "--output-manifest",
        default=str(PROJECT_ROOT / "results" / "manifests" / "latest_torch_lwf_pilot_runs.json"),
        help="Output manifest recording seed/config to run-dir mapping.",
    )
    parser.add_argument(
        "--tag",
        default="torch-lwf-pilot",
        help="Base run tag appended to each endpoint pilot run directory.",
    )
    parser.add_argument(
        "--seeds",
        default="11,17,23",
        help="Comma-separated list of integer random seeds.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on the number of configs to run.",
    )
    return parser.parse_args()


def _parse_seeds(raw_value: str) -> list[int]:
    seeds = []
    for token in str(raw_value).split(","):
        token = token.strip()
        if not token:
            continue
        seeds.append(int(token))
    if not seeds:
        raise ValueError("At least one seed must be provided.")
    return seeds


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_seeded_config(config: dict, source_path: Path, seed: int, generated_config_dir: Path, output_root: Path) -> Path:
    seeded_config = deepcopy(config)
    seeded_config["random_seed"] = int(seed)
    output_config = deepcopy(seeded_config.get("output", {}))
    output_config["root_dir"] = str(output_root)
    seeded_config["output"] = output_config

    seed_dir = generated_config_dir / ("seed_%d" % seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    output_path = seed_dir / source_path.name
    output_path.write_text(json.dumps(seeded_config, indent=2), encoding="utf-8")
    return output_path


def main() -> int:
    args = parse_args()
    config_dir = Path(args.config_dir).resolve()
    generated_config_dir = Path(args.generated_config_dir).resolve()
    output_root = Path(args.output_root).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    seeds = _parse_seeds(args.seeds)

    generated_config_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    config_paths = sorted(config_dir.glob("*.json"))
    if args.limit > 0:
        config_paths = config_paths[: args.limit]

    records = []
    for seed in seeds:
        for config_path in config_paths:
            config = _load_json(config_path)
            seeded_config_path = _write_seeded_config(
                config=config,
                source_path=config_path,
                seed=seed,
                generated_config_dir=generated_config_dir,
                output_root=output_root,
            )
            run_tag = "%s-seed%d" % (args.tag, seed)
            print("Running torch pilot seed %d config: %s" % (seed, config_path.name))
            run_dir = run_pytorch_pilot(config_path=seeded_config_path, tag=run_tag, update_latest=False)
            records.append(
                {
                    "seed": int(seed),
                    "config_path": str(config_path),
                    "seeded_config_path": str(seeded_config_path),
                    "config_name": config_path.name,
                    "run_dir": str(run_dir),
                }
            )

    output_manifest.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Wrote torch pilot suite manifest: %s" % output_manifest)
    print("Completed runs: %d" % len(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
