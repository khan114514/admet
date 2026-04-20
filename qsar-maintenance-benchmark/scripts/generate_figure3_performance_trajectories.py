from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT / "qsar-maintenance-benchmark" / "results" / "analysis" / "chembl36_suite"
FIGURE_DIR = ROOT / "figures"
OUTPUT_PDF = FIGURE_DIR / "figure3_performance_trajectories.pdf"
OUTPUT_PNG = FIGURE_DIR / "figure3_performance_trajectories.png"

ENDPOINT_ORDER = [
    "herg_kcnh2_inhibition",
    "cyp3a4_inhibition",
    "abcb11_bsep_inhibition",
]

ENDPOINT_LABELS = {
    "herg_kcnh2_inhibition": "A. hERG/KCNH2",
    "cyp3a4_inhibition": "B. CYP3A4 inhibition",
    "abcb11_bsep_inhibition": "C. ABCB11/BSEP",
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


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8.6,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _build_matrix(endpoint_df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    windows = sorted(endpoint_df["window_index"].unique().tolist())
    matrix = np.full((len(STRATEGY_ORDER), len(windows)), np.nan, dtype=float)
    for i, strategy in enumerate(STRATEGY_ORDER):
        sub = endpoint_df.loc[endpoint_df["strategy"] == strategy].sort_values("window_index")
        for _, row in sub.iterrows():
            j = windows.index(int(row["window_index"]))
            matrix[i, j] = float(row["fp_roc_auc"])
    return matrix, windows


def _draw_panel(
    ax: plt.Axes,
    endpoint_id: str,
    endpoint_df: pd.DataFrame,
    vmin: float,
    vmax: float,
) -> plt.AxesImage:
    matrix, windows = _build_matrix(endpoint_df)
    image = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_title(ENDPOINT_LABELS[endpoint_id], loc="left", fontweight="bold", pad=8)
    ax.set_xticks(np.arange(len(windows)))
    ax.set_xticklabels(windows)
    ax.set_xlabel("Window index")
    ax.set_yticks(np.arange(len(STRATEGY_ORDER)))
    ax.set_yticklabels([STRATEGY_LABELS[s] for s in STRATEGY_ORDER])

    # Outline the best strategy at each window to preserve the "winner over time" reading.
    for col_idx in range(matrix.shape[1]):
        col = matrix[:, col_idx]
        if np.all(np.isnan(col)):
            continue
        best_value = np.nanmax(col)
        best_rows = np.where(np.isclose(col, best_value, atol=1e-10))[0]
        for row_idx in best_rows:
            ax.add_patch(
                patches.Rectangle(
                    (col_idx - 0.5, row_idx - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#1b1b1b",
                    linewidth=1.15,
                )
            )

    return image


def main() -> None:
    _configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    step_df = pd.read_csv(ANALYSIS_DIR / "endpoint_step_summary.tsv", sep="\t")
    selected_step_df = step_df.loc[step_df["endpoint_id"].isin(ENDPOINT_ORDER)].copy()

    vmin = float(selected_step_df["fp_roc_auc"].min())
    vmax = float(selected_step_df["fp_roc_auc"].max())

    window_counts = [
        int(selected_step_df.loc[selected_step_df["endpoint_id"] == endpoint_id, "window_index"].nunique())
        for endpoint_id in ENDPOINT_ORDER
    ]

    fig, all_axes = plt.subplots(
        1,
        4,
        figsize=(8.6, 3.25),
        gridspec_kw={"width_ratios": window_counts + [0.7]},
    )
    axes = all_axes[:3]
    cax = all_axes[3]

    image = None
    for idx, (ax, endpoint_id) in enumerate(zip(axes, ENDPOINT_ORDER)):
        endpoint_df = selected_step_df.loc[selected_step_df["endpoint_id"] == endpoint_id]
        image = _draw_panel(ax=ax, endpoint_id=endpoint_id, endpoint_df=endpoint_df, vmin=vmin, vmax=vmax)
        if idx != 0:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

    axes[0].set_ylabel("Strategy")

    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("FP ROC-AUC")

    fig.subplots_adjust(left=0.12, right=0.96, top=0.84, bottom=0.10, wspace=0.34)
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")

    print(f"Saved {OUTPUT_PDF}")
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
