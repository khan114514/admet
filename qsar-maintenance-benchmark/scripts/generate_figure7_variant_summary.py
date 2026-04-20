from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "figures"
OUTPUT_PDF = FIGURE_DIR / "figure7_variant_summary.pdf"
OUTPUT_PNG = FIGURE_DIR / "figure7_variant_summary.png"

BASE_PATH = ROOT / "qsar-maintenance-benchmark" / "results" / "analysis" / "chembl36_suite_multiseed_base" / "strategy_overview_mean_std.tsv"
HIGHCAP_PATH = ROOT / "qsar-maintenance-benchmark" / "results" / "analysis" / "chembl36_suite_multiseed_tuned_backbone_highcap" / "strategy_overview_mean_std.tsv"
RF_PATH = ROOT / "qsar-maintenance-benchmark" / "results" / "analysis" / "chembl36_suite_multiseed_rf_backbone" / "strategy_overview_mean_std.tsv"

STRATEGY_ORDER = [
    "full_retrain",
    "ensemble",
    "chemotype_coverage_replay_30",
    "scaffold_replay_30",
    "random_replay_30",
    "warm_start",
]

STRATEGY_LABELS = {
    "full_retrain": "Full retrain",
    "ensemble": "Ensemble",
    "chemotype_coverage_replay_30": "Chemotype replay",
    "scaffold_replay_30": "Scaffold replay",
    "random_replay_30": "Random replay",
    "warm_start": "Warm-start",
}

VARIANT_SPECS = [
    ("base", "Base MLP", "#e6eef8"),
    ("highcap", "High-cap. tuned MLP", "#f8e3bf"),
    ("rf", "RF backbone", "#cfe6d6"),
]


def _load_variant(path: Path, variant_key: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t").copy()
    frame["variant"] = variant_key
    return frame


def _build_plot_frame() -> pd.DataFrame:
    frames = [
        _load_variant(BASE_PATH, "base"),
        _load_variant(HIGHCAP_PATH, "highcap"),
        _load_variant(RF_PATH, "rf"),
    ]
    frame = pd.concat(frames, ignore_index=True)
    frame["strategy"] = pd.Categorical(frame["strategy"], categories=STRATEGY_ORDER, ordered=True)
    return frame.sort_values(["strategy", "variant"]).reset_index(drop=True)


def _bar_panel(ax: plt.Axes, frame: pd.DataFrame, metric: str, title: str, ylabel: str, ylim: tuple[float, float]) -> None:
    x = np.arange(len(STRATEGY_ORDER), dtype=float)
    width = 0.23
    std_metric = metric.replace("mean_", "std_", 1)

    for offset, (variant_key, label, color) in zip([-width, 0.0, width], VARIANT_SPECS):
        sub = frame[frame["variant"] == variant_key].set_index("strategy")
        values = []
        errors = []
        for strategy in STRATEGY_ORDER:
            if strategy in sub.index:
                values.append(float(sub.loc[strategy, metric]))
                errors.append(float(sub.loc[strategy, std_metric]) if std_metric in sub.columns else np.nan)
            else:
                values.append(np.nan)
                errors.append(np.nan)
        values = np.asarray(values, dtype=float)
        errors = np.asarray(errors, dtype=float)
        valid = ~np.isnan(values)
        ax.bar(
            (x + offset)[valid],
            values[valid],
            width=width,
            yerr=errors[valid],
            capsize=2.8,
            ecolor="#7a7a7a",
            color=color,
            edgecolor="#6a6a6a",
            linewidth=0.55,
            label=label,
            alpha=0.94,
        )

    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGY_LABELS[item] for item in STRATEGY_ORDER], rotation=28, ha="right")
    ax.set_ylim(*ylim)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", pad=4)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    frame = _build_plot_frame()

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times New Roman PS MT", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7), constrained_layout=False)
    _bar_panel(
        axes[0],
        frame,
        metric="mean_fp_roc_auc",
        title="A. Forward-prediction benchmark summary",
        ylabel="Mean FP ROC-AUC",
        ylim=(0.68, 0.94),
    )
    _bar_panel(
        axes[1],
        frame,
        metric="mean_ood_roc_auc",
        title="B. Temporal OOD benchmark summary",
        ylabel="Mean OOD ROC-AUC",
        ylim=(0.48, 0.78),
    )

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="#6a6a6a", linewidth=0.55)
        for _, _, color in VARIANT_SPECS
    ]
    labels = [label for _, label, _ in VARIANT_SPECS]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.28, wspace=0.20)

    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved {OUTPUT_PDF}")
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
