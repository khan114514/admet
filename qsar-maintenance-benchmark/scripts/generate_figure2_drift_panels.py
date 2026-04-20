from __future__ import annotations

import json
from copy import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.patches import Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
MANIFEST_PATH = PROJECT_ROOT / "results" / "manifests" / "latest_endpoint_suite_runs.json"
OUTPUT_DIR = WORKSPACE_ROOT / "figures"
OUTPUT_PDF = OUTPUT_DIR / "figure2_temporal_drift.pdf"
OUTPUT_PNG = OUTPUT_DIR / "figure2_temporal_drift.png"

ENDPOINT_LABELS = {
    "herg_kcnh2_inhibition": "hERG/KCNH2",
    "cyp3a4_inhibition": "CYP3A4",
    "cyp2d6_inhibition": "CYP2D6",
    "cyp2c9_inhibition": "CYP2C9",
    "cyp2c19_inhibition": "CYP2C19",
    "cyp1a2_inhibition": "CYP1A2",
    "abcb1_pgp_inhibition": "ABCB1/P-gp",
    "abcb11_bsep_inhibition": "ABCB11/BSEP",
}

ENDPOINT_ORDER = [
    "herg_kcnh2_inhibition",
    "cyp3a4_inhibition",
    "cyp2d6_inhibition",
    "cyp2c9_inhibition",
    "cyp2c19_inhibition",
    "cyp1a2_inhibition",
    "abcb1_pgp_inhibition",
    "abcb11_bsep_inhibition",
]

COLORS = {
    endpoint_id: color
    for endpoint_id, color in zip(
        ENDPOINT_ORDER,
        [
            "#6ab7a8",
            "#f2a65a",
            "#9b94d1",
            "#ee9bc6",
            "#9fcb74",
            "#f1d36b",
            "#c9a46b",
            "#9a9a9a",
        ],
    )
}


def load_drift_frame(manifest_path: Path) -> pd.DataFrame:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = []
    for item in manifest:
        endpoint_id = Path(item["config_name"]).stem
        run_dir = Path(item["run_dir"])
        drift_frame = pd.read_csv(run_dir / "drift_metrics.tsv", sep="\t")
        drift_frame["endpoint_id"] = endpoint_id
        frames.append(drift_frame)
    combined = pd.concat(frames, ignore_index=True)
    combined["endpoint_label"] = combined["endpoint_id"].map(ENDPOINT_LABELS)
    return combined


def add_panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.14,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=14,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def overlay_missing_cells(axis: plt.Axes, heatmap_frame: pd.DataFrame) -> None:
    values = heatmap_frame.to_numpy(dtype=float)
    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            if np.isnan(values[row_idx, col_idx]):
                axis.add_patch(
                    Rectangle(
                        (col_idx - 0.5, row_idx - 0.5),
                        1.0,
                        1.0,
                        facecolor="#f8e1e1",
                        edgecolor="#e7bcbc",
                        linewidth=0.45,
                        zorder=3,
                    )
                )
                axis.plot(
                    [col_idx - 0.42, col_idx + 0.42],
                    [row_idx - 0.42, row_idx + 0.42],
                    color="#dfb0b0",
                    linewidth=0.8,
                    zorder=4,
                    solid_capstyle="round",
                )


def draw_heatmap_panel(
    axis: plt.Axes,
    heatmap_frame: pd.DataFrame,
    title: str,
    colorbar_label: str,
    value_column: str,
    show_ylabel: bool = True,
    colorbar_fraction: float = 0.042,
    colorbar_pad: float = 0.03,
    colorbar_label_side: str = "right",
) -> None:
    heatmap_values = np.ma.masked_invalid(heatmap_frame.to_numpy(dtype=float))
    cmap = copy(plt.cm.get_cmap("YlOrRd"))
    cmap.set_bad(color="#ffffff")
    image = axis.imshow(
        heatmap_values,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=float(np.nanmin(heatmap_frame.to_numpy(dtype=float))),
        vmax=float(np.nanmax(heatmap_frame.to_numpy(dtype=float))),
    )
    axis.set_title(title, pad=10)
    axis.set_xlabel("Time Step")
    axis.set_ylabel("Endpoint" if show_ylabel else "")
    axis.set_xticks(np.arange(8))
    axis.set_xticklabels(np.arange(1, 9))
    axis.set_yticks(np.arange(len(heatmap_frame.index)))
    axis.set_yticklabels(list(heatmap_frame.index))
    for spine in axis.spines.values():
        spine.set_visible(False)
    overlay_missing_cells(axis, heatmap_frame)
    cbar = plt.colorbar(image, ax=axis, fraction=colorbar_fraction, pad=colorbar_pad)
    cbar.set_label(colorbar_label)
    if colorbar_label_side == "left":
        cbar.ax.yaxis.set_label_position("left")
        cbar.ax.yaxis.labelpad = 6


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    drift_frame = load_drift_frame(MANIFEST_PATH)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times New Roman PS MT",
                "Times",
                "Nimbus Roman",
                "DejaVu Serif",
            ],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(7.6, 8.2), constrained_layout=False)
    grid = gridspec.GridSpec(
        nrows=2,
        ncols=2,
        height_ratios=[1.0, 1.05],
        hspace=0.34,
        wspace=0.44,
        figure=fig,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])

    novelty_frame = (
        drift_frame.pivot(index="endpoint_id", columns="window_index", values="scaffold_novelty_rate")
        .reindex(ENDPOINT_ORDER)
        .rename(index=ENDPOINT_LABELS)
    )
    nn_frame = (
        drift_frame.pivot(index="endpoint_id", columns="window_index", values="nn_tanimoto_distance_mean")
        .reindex(ENDPOINT_ORDER)
        .rename(index=ENDPOINT_LABELS)
    )
    draw_heatmap_panel(
        ax_a,
        novelty_frame,
        "Scaffold Novelty by Endpoint and Time",
        "Scaffold Novelty Rate",
        "scaffold_novelty_rate",
        show_ylabel=True,
        colorbar_fraction=0.036,
        colorbar_pad=0.012,
        colorbar_label_side="left",
    )
    draw_heatmap_panel(
        ax_b,
        nn_frame,
        "Nearest-Neighbor Drift by Endpoint and Time",
        "Mean NN Tanimoto Distance",
        "nn_tanimoto_distance_mean",
        show_ylabel=False,
        colorbar_fraction=0.040,
        colorbar_pad=0.020,
        colorbar_label_side="right",
    )
    add_panel_label(ax_a, "A")
    add_panel_label(ax_b, "B")

    heatmap_frame = (
        drift_frame.pivot(index="endpoint_id", columns="window_index", values="logp_kl")
        .reindex(ENDPOINT_ORDER)
        .rename(index=ENDPOINT_LABELS)
    )
    draw_heatmap_panel(
        ax_c,
        heatmap_frame,
        "Descriptor Drift Heatmap (logP KL)",
        "logP KL",
        "logp_kl",
    )
    add_panel_label(ax_c, "C")
    fig.subplots_adjust(top=0.95, left=0.14, right=0.96, bottom=0.08)

    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {OUTPUT_PDF}")
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
