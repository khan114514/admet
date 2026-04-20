#!/usr/bin/env python3
"""Run multi-seed replay-fraction sensitivity sweeps for replay-family strategies."""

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

from qsar_maintenance_benchmark.experiment import run_benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run replay-fraction sensitivity sweeps.")
    parser.add_argument(
        "--config-dir",
        default=str(PROJECT_ROOT / "configs" / "generated"),
        help="Directory containing per-endpoint config JSON files.",
    )
    parser.add_argument(
        "--generated-config-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "replay_fraction_sensitivity" / "generated_configs"),
        help="Directory to write generated configs.",
    )
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "results" / "runs_replay_fraction_sensitivity"),
        help="Root directory for benchmark run outputs.",
    )
    parser.add_argument(
        "--output-manifest",
        default=str(PROJECT_ROOT / "results" / "manifests" / "replay_fraction_sensitivity_runs.json"),
        help="Output manifest path.",
    )
    parser.add_argument(
        "--fractions",
        default="0.1,0.3,0.5",
        help="Comma-separated replay fractions.",
    )
    parser.add_argument(
        "--seeds",
        default="11,17,23",
        help="Comma-separated random seeds.",
    )
    parser.add_argument(
        "--tag",
        default="replay-fraction-sensitivity",
        help="Run tag prefix.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on endpoint configs.",
    )
    return parser.parse_args()


def _parse_numeric_list(raw_value: str, cast):
    values = []
    for token in str(raw_value).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(cast(token))
    if not values:
        raise ValueError("At least one value must be provided.")
    return values


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_sensitivity_config(config: dict, replay_fraction: float, seed: int, output_root: Path) -> dict:
    updated = deepcopy(config)
    updated["random_seed"] = int(seed)
    updated["output"] = {"root_dir": str(output_root)}
    updated["strategies"] = [
        {"name": "full_retrain", "type": "full_retrain"},
        {"name": f"random_replay_{int(round(replay_fraction * 100))}", "type": "random_replay", "history_fraction": replay_fraction},
        {"name": f"scaffold_replay_{int(round(replay_fraction * 100))}", "type": "scaffold_replay", "history_fraction": replay_fraction},
        {
            "name": f"chemotype_coverage_replay_{int(round(replay_fraction * 100))}",
            "type": "chemotype_coverage_replay",
            "history_fraction": replay_fraction,
            "coverage_weights": {
                "scaffold_overlap": 0.4,
                "centroid_similarity": 0.25,
                "label_alignment": 0.2,
                "rarity": 0.1,
                "minority_balance": 0.05,
            },
        },
    ]
    return updated


def main() -> int:
    args = parse_args()
    config_dir = Path(args.config_dir).resolve()
    generated_config_dir = Path(args.generated_config_dir).resolve()
    output_root = Path(args.output_root).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    fractions = _parse_numeric_list(args.fractions, float)
    seeds = _parse_numeric_list(args.seeds, int)

    generated_config_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    config_paths = sorted(config_dir.glob("*.json"))
    if args.limit > 0:
        config_paths = config_paths[: args.limit]

    records = []
    for replay_fraction in fractions:
        fraction_label = int(round(replay_fraction * 100))
        for seed in seeds:
            for config_path in config_paths:
                config = _load_json(config_path)
                updated_config = _build_sensitivity_config(config=config, replay_fraction=replay_fraction, seed=seed, output_root=output_root)
                out_dir = generated_config_dir / f"fraction_{fraction_label}" / f"seed_{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                generated_path = out_dir / config_path.name
                generated_path.write_text(json.dumps(updated_config, indent=2), encoding="utf-8")
                tag = f"{args.tag}-f{fraction_label}-seed{seed}"
                print("Running fraction %s seed %d config: %s" % (fraction_label, seed, config_path.name))
                run_dir = run_benchmark(config_path=generated_path, tag=tag, update_latest=False)
                records.append(
                    {
                        "fraction": replay_fraction,
                        "fraction_label": fraction_label,
                        "seed": seed,
                        "config_path": str(config_path),
                        "config_name": config_path.name,
                        "generated_config_path": str(generated_path),
                        "run_dir": str(run_dir),
                    }
                )

    output_manifest.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Wrote replay-fraction manifest: %s" % output_manifest)
    print("Completed runs: %d" % len(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
