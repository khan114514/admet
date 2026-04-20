from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT / "qsar-maintenance-benchmark" / "results" / "analysis" / "chembl36_suite"
FIGURE_DIR = ROOT / "figures"
OUTPUT_PDF = FIGURE_DIR / "figure4_cost_performance.pdf"
OUTPUT_PNG = FIGURE_DIR / "figure4_cost_performance.png"

STRATEGY_ORDER = [
    "warm_start",
    "random_replay_30",
    "scaffold_replay_30",
    "chemotype_coverage_replay_30",
    "ensemble",
    "full_retrain",
]

STRATEGY_LABELS = {
    "warm_start": "Warm-start",
    "random_replay_30": "Random replay",
    "scaffold_replay_30": "Scaffold replay",
    "chemotype_coverage_replay_30": "Chemotype-coverage replay",
    "ensemble": "Ensemble",
    "full_retrain": "Full retrain",
}

STRATEGY_COLORS = {
    "warm_start": "#cfcfcf",
    "random_replay_30": "#f6c28b",
    "scaffold_replay_30": "#a8ddc8",
    "chemotype_coverage_replay_30": "#9ecae8",
    "ensemble": "#c7c2ec",
    "full_retrain": "#dccfc8",
}


def _storage_to_size(storage_ratio: float) -> float:
    # Use square-root scaling so the ensemble storage penalty is visible but not dominant.
    return 95.0 * math.sqrt(max(storage_ratio, 0.05))


def _format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _build_panel_a(ax: plt.Axes, strategy_df: pd.DataFrame) -> None:
    ax.set_title("A. Cost-performance frontier", loc="left", fontweight="bold")

    for strategy in STRATEGY_ORDER:
        row = strategy_df.loc[strategy_df["strategy"] == strategy].iloc[0]
        x = float(row["mean_time_relative_to_full_retrain"])
        y = float(row["mean_fp_roc_auc"])
        ax.scatter(
            x,
            y,
            s=_storage_to_size(row["mean_storage_relative_to_full_retrain"]),
            color=STRATEGY_COLORS[strategy],
            edgecolors="#5c5c5c",
            linewidths=0.7,
            alpha=0.95,
            zorder=3,
        )

    ax.set_xlabel("Relative training time")
    ax.set_ylabel("Mean FP ROC-AUC")
    ax.xaxis.set_label_coords(0.43, -0.085)
    ax.set_xscale("log")
    ax.set_xlim(0.09, 1.08)
    ax.set_xticks([0.1, 0.2, 0.5, 1.0])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylim(0.70, 0.89)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)

    ensemble_row = strategy_df.loc[strategy_df["strategy"] == "ensemble"].iloc[0]
    full_retrain_row = strategy_df.loc[strategy_df["strategy"] == "full_retrain"].iloc[0]

    ax.annotate(
        "",
        xy=(
            float(full_retrain_row["mean_time_relative_to_full_retrain"]),
            float(full_retrain_row["mean_fp_roc_auc"]),
        ),
        xytext=(
            float(ensemble_row["mean_time_relative_to_full_retrain"]),
            float(ensemble_row["mean_fp_roc_auc"]),
        ),
        arrowprops={
            "arrowstyle": "->",
            "color": "#8a8a8a",
            "linewidth": 1.0,
            "linestyle": "--",
            "shrinkA": 6,
            "shrinkB": 8,
            "connectionstyle": "arc3,rad=-0.08",
        },
        zorder=2,
    )
    ax.text(
        0.47,
        0.808,
        "Higher cost for\nincremental FP gains",
        fontsize=8.5,
        color="#6f6f6f",
        ha="center",
        va="center",
    )

def _build_panel_b(ax: plt.Axes, gap_df: pd.DataFrame) -> float:
    ax.set_title("B. Drift-dependent failure boundary", loc="left", fontweight="bold")

    plot_df = gap_df.loc[gap_df["strategy"] != "full_retrain"].copy()

    for strategy in STRATEGY_ORDER:
        if strategy == "full_retrain":
            continue
        sub = plot_df.loc[plot_df["strategy"] == strategy]
        if sub.empty:
            continue
        ax.scatter(
            sub["scaffold_novelty_rate"],
            sub["fp_gap_to_full_retrain"],
            s=26,
            color=STRATEGY_COLORS[strategy],
            alpha=0.68,
            edgecolors="#ffffff",
            linewidths=0.25,
            label=STRATEGY_LABELS[strategy],
        )

    fit_df = plot_df.dropna(subset=["scaffold_novelty_rate", "fp_gap_to_full_retrain"]).copy()
    x = fit_df["scaffold_novelty_rate"].to_numpy(dtype=float)
    y = fit_df["fp_gap_to_full_retrain"].to_numpy(dtype=float)
    coeffs = np.polyfit(x, y, deg=1)
    x_grid = np.linspace(max(0.0, float(np.nanmin(x))), min(1.0, float(np.nanmax(x))), 200)
    y_grid = coeffs[0] * x_grid + coeffs[1]
    corr = np.corrcoef(x, y)[0, 1]

    ax.plot(
        x_grid,
        y_grid,
        color="#6c6c6c",
        linewidth=1.6,
        linestyle="-",
        zorder=4,
        label="Trend line",
    )

    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle=":")
    ax.set_xlabel("Scaffold novelty rate")
    ax.set_ylabel("FP ROC-AUC gap vs. full retrain")
    ax.set_xlim(0.66, 1.01)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(-0.22, 0.04)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)

    return float(corr)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    strategy_df = pd.read_csv(ANALYSIS_DIR / "strategy_overview.tsv", sep="\t")
    gap_df = pd.read_csv(ANALYSIS_DIR / "step_gap_vs_drift.tsv", sep="\t")

    strategy_df["strategy"] = pd.Categorical(strategy_df["strategy"], categories=STRATEGY_ORDER, ordered=True)
    strategy_df = strategy_df.sort_values("strategy").reset_index(drop=True)

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman", "Times"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4), constrained_layout=False)
    _build_panel_a(axes[0], strategy_df)
    corr = _build_panel_b(axes[1], gap_df)
    fig.subplots_adjust(bottom=0.29, left=0.07, right=0.995, top=0.92, wspace=0.20)

    handles = []
    labels = []
    for strategy in STRATEGY_ORDER:
        if strategy == "full_retrain":
            continue
        handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=STRATEGY_COLORS[strategy],
                markeredgecolor="#5c5c5c",
                markeredgewidth=0.5,
                markersize=6,
            )
        )
        labels.append(STRATEGY_LABELS[strategy])
    handles.append(plt.Line2D([0], [0], color="#6c6c6c", linewidth=1.6))
    labels.append("Global linear fit")

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=2.6,
        handlelength=2.8,
        handletextpad=0.9,
        labelspacing=0.9,
    )

    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")

    print(f"Saved {OUTPUT_PDF}")
    print(f"Saved {OUTPUT_PNG}")
    print("Panel A summary:")
    for _, row in strategy_df.iterrows():
        print(
            f"  {STRATEGY_LABELS[str(row['strategy'])]}: "
            f"time={_format_pct(float(row['mean_time_relative_to_full_retrain']))}, "
            f"fp_roc_auc={float(row['mean_fp_roc_auc']):.4f}, "
            f"storage={float(row['mean_storage_relative_to_full_retrain']):.2f}x"
        )
    print(f"Panel B correlation (scaffold novelty vs fp gap): r={corr:.4f}")


if __name__ == "__main__":
    main()
