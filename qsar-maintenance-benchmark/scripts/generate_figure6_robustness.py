from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ROBUSTNESS_TSV = ROOT / "qsar-maintenance-benchmark" / "results" / "analysis" / "robustness" / "robustness_overview.tsv"
FIGURE_DIR = ROOT / "figures"
OUTPUT_PDF = FIGURE_DIR / "figure6_robustness_summary.pdf"
OUTPUT_PNG = FIGURE_DIR / "figure6_robustness_summary.png"

COMBO_ORDER = [
    ("ecfp", "mlp"),
    ("ecfp", "random_forest"),
    ("rdkit_descriptors", "mlp"),
    ("rdkit_descriptors", "random_forest"),
]

COMBO_LABELS = {
    ("ecfp", "mlp"): "ECFP + MLP",
    ("ecfp", "random_forest"): "ECFP + RF",
    ("rdkit_descriptors", "mlp"): "RDKit desc. + MLP",
    ("rdkit_descriptors", "random_forest"): "RDKit desc. + RF",
}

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


def _build_metric_matrix(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    records = []
    for combo in COMBO_ORDER:
        feature_method, learner_family = combo
        sub = df.loc[
            (df["feature_method"] == feature_method)
            & (df["learner_family"] == learner_family)
        ].copy()
        sub = sub.set_index("strategy")
        row = {"combo": COMBO_LABELS[combo]}
        for strategy in STRATEGY_ORDER:
            row[strategy] = float(sub.loc[strategy, metric]) if strategy in sub.index else np.nan
        records.append(row)
    return pd.DataFrame.from_records(records).set_index("combo")


def _build_rank_matrix(metric_matrix: pd.DataFrame) -> pd.DataFrame:
    rank_matrix = metric_matrix.copy()
    for row_label in rank_matrix.index:
        row = rank_matrix.loc[row_label]
        valid = row.dropna()
        ranks = valid.rank(ascending=False, method="min")
        rank_matrix.loc[row_label, valid.index] = ranks
    return rank_matrix


def _annotate_matrix(
    ax: plt.Axes,
    data: np.ndarray,
    formatter,
    dark_value_rule=None,
) -> None:
    for row_idx in range(data.shape[0]):
        for col_idx in range(data.shape[1]):
            value = data[row_idx, col_idx]
            if np.isnan(value):
                label = "\u2014"
                color = "#5f6368"
            else:
                label = formatter(value)
                color = "#16202a"
                if dark_value_rule is not None and dark_value_rule(value):
                    color = "#ffffff"
            ax.text(
                col_idx,
                row_idx,
                label,
                ha="center",
                va="center",
                fontsize=8.6,
                color=color,
                fontweight="semibold" if not np.isnan(value) else "normal",
            )


def _style_heatmap(ax: plt.Axes, matrix: pd.DataFrame, xlabel: str, show_y: bool) -> None:
    ax.set_xticks(range(len(STRATEGY_ORDER)))
    ax.set_xticklabels([STRATEGY_LABELS[strategy] for strategy in STRATEGY_ORDER])
    for label in ax.get_xticklabels():
        label.set_rotation(28)
        label.set_horizontalalignment("right")
        label.set_verticalalignment("top")
        label.set_rotation_mode("anchor")
        xpos, ypos = label.get_position()
        label.set_position((xpos + 0.035, ypos))
    ax.set_xlabel(xlabel)
    ax.set_yticks(range(len(matrix.index)))
    if show_y:
        ax.set_yticklabels(matrix.index)
        ax.set_ylabel("Representation / learner pair")
    else:
        ax.set_yticklabels([])

    ax.set_xticks(np.arange(-0.5, len(STRATEGY_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix.index), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", pad=6)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(ROBUSTNESS_TSV, sep="\t")
    fp_matrix = _build_metric_matrix(frame, "mean_fp_roc_auc")
    rank_matrix = _build_rank_matrix(fp_matrix)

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

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.4, 4.7),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
        constrained_layout=False,
    )

    fp_values = fp_matrix.to_numpy(dtype=float)
    fp_cmap = copy.copy(plt.cm.Blues)
    fp_cmap.set_bad("#ececec")
    im0 = axes[0].imshow(
        np.ma.masked_invalid(fp_values),
        cmap=fp_cmap,
        vmin=0.50,
        vmax=0.93,
        aspect="auto",
    )
    axes[0].set_title("A. Forward-performance robustness", loc="left", fontweight="bold")
    _style_heatmap(axes[0], fp_matrix, xlabel="Maintenance strategy", show_y=True)
    _annotate_matrix(
        axes[0],
        fp_values,
        formatter=lambda value: f"{value:.3f}",
        dark_value_rule=lambda value: value >= 0.82,
    )
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.050, pad=0.03)
    cbar0.set_label("Mean FP ROC-AUC")

    rank_values = rank_matrix.to_numpy(dtype=float)
    rank_cmap = copy.copy(plt.cm.YlGnBu_r)
    rank_cmap.set_bad("#ececec")
    im1 = axes[1].imshow(
        np.ma.masked_invalid(rank_values),
        cmap=rank_cmap,
        vmin=1.0,
        vmax=float(np.nanmax(rank_values)),
        aspect="auto",
    )
    axes[1].set_title("B. Within-pair forward rank", loc="left", fontweight="bold")
    _style_heatmap(axes[1], rank_matrix, xlabel="Maintenance strategy", show_y=False)
    _annotate_matrix(
        axes[1],
        rank_values,
        formatter=lambda value: f"{int(round(value))}",
        dark_value_rule=lambda value: value <= 2.0,
    )
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.060, pad=0.04)
    cbar1.set_label("Forward rank (1 = best)")

    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.27, wspace=0.22)
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")

    print(f"Saved {OUTPUT_PDF}")
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
