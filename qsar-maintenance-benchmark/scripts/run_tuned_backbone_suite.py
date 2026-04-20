#!/usr/bin/env python3
"""Run the full maintenance suite using endpoint-specific tuned backbone configs."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qsar_maintenance_benchmark.experiment import run_benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all strategies with endpoint-specific tuned backbone configs.")
    parser.add_argument(
        "--config-dir",
        default=str(PROJECT_ROOT / "configs" / "generated"),
        help="Directory containing original endpoint configs.",
    )
    parser.add_argument(
        "--tuning-dir",
        default=str(PROJECT_ROOT / "results" / "analysis" / "tuned_full_retrain"),
        help="Directory containing per-endpoint T0 CV tuning tables.",
    )
    parser.add_argument(
        "--generated-config-dir",
        default=str(PROJECT_ROOT / "configs" / "tuned_backbone"),
        help="Directory to write tuned suite configs.",
    )
    parser.add_argument(
        "--manifest-path",
        default=str(PROJECT_ROOT / "results" / "manifests" / "tuned_backbone_suite_runs.json"),
        help="Output manifest for tuned-backbone benchmark runs.",
    )
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "results" / "runs_tuned_backbone"),
        help="Root directory for tuned-backbone benchmark run directories.",
    )
    parser.add_argument(
        "--tag",
        default="chembl36-suite-tuned-backbone",
        help="Tag appended to each tuned-backbone run directory.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of endpoints.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_best_model_config(tuning_tsv: Path) -> dict:
    frame = pd.read_csv(tuning_tsv, sep="\t").sort_values("mean_cv_roc_auc", ascending=False)
    if frame.empty:
        raise ValueError("No tuning candidates found in %s" % tuning_tsv)
    best = frame.iloc[0]
    hidden = json.loads(str(best["hidden_layer_sizes"]))
    return {
        "family": "mlp",
        "hidden_layer_sizes": hidden,
        "alpha": float(best["alpha"]),
        "learning_rate_init": float(best["learning_rate_init"]),
        "max_iter": int(best["max_iter"]),
    }


def main() -> int:
    args = parse_args()
    config_dir = Path(args.config_dir).resolve()
    tuning_dir = Path(args.tuning_dir).resolve()
    generated_config_dir = Path(args.generated_config_dir).resolve()
    manifest_path = Path(args.manifest_path).resolve()
    output_root = Path(args.output_root).resolve()

    generated_config_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    config_paths = sorted(config_dir.glob("*.json"))
    if args.limit > 0:
        config_paths = config_paths[: args.limit]

    manifest_records = []
    for config_path in config_paths:
        config = _load_json(config_path)
        endpoint_name = str(config.get("experiment_name", config_path.stem))
        tuning_tsv = tuning_dir / f"{endpoint_name}_t0_cv.tsv"
        if not tuning_tsv.exists():
            raise FileNotFoundError("Missing tuning table for %s: %s" % (endpoint_name, tuning_tsv))

        tuned_model = _load_best_model_config(tuning_tsv)
        tuned_config = deepcopy(config)
        tuned_config["model"] = tuned_model
        tuned_config["output"] = {"root_dir": str(output_root)}

        tuned_config_path = generated_config_dir / config_path.name
        tuned_config_path.write_text(json.dumps(tuned_config, indent=2), encoding="utf-8")

        print("Running tuned-backbone suite config: %s" % tuned_config_path.name)
        run_dir = run_benchmark(config_path=tuned_config_path, tag=args.tag, update_latest=False)
        manifest_records.append(
            {
                "config_path": str(tuned_config_path),
                "config_name": tuned_config_path.name,
                "run_dir": str(run_dir),
            }
        )

    manifest_path.write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")
    print("Wrote tuned-backbone run manifest to %s" % manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
