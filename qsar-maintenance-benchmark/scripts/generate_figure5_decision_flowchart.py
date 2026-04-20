#!/usr/bin/env python3
"""Generate Figure 5: decision-guideline flowchart from the learned controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the Figure 5 maintenance decision flowchart.")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "figures"), help="Output directory for figure assets.")
    parser.add_argument("--basename", default="figure5_decision_flowchart", help="Base filename without extension.")
    return parser.parse_args()


def add_box(ax, center_x, center_y, width, height, text, facecolor, edgecolor="#243447", fontsize=10.5):
    x0 = center_x - (width / 2.0)
    y0 = center_y - (height / 2.0)
    patch = FancyBboxPatch(
        (x0, y0),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
        mutation_aspect=1.0,
    )
    ax.add_patch(patch)
    ax.text(center_x, center_y, text, ha="center", va="center", fontsize=fontsize, color="#16202a", wrap=True)


def add_arrow(ax, x1, y1, x2, y2, label="", label_offset=(0.0, 0.0), color="#4a5568"):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.7,
        color=color,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            ((x1 + x2) / 2.0) + label_offset[0],
            ((y1 + y2) / 2.0) + label_offset[1],
            label,
            fontsize=10,
            color="#334155",
            ha="center",
            va="center",
            fontweight="bold",
        )


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{args.basename}.png"
    pdf_path = out_dir / f"{args.basename}.pdf"

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(11.8, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    decision_fill = "#e9f2ff"
    replay_fill = "#e9f7ef"
    method_fill = "#fff2d8"
    retrain_fill = "#fde8e8"
    warm_fill = "#f3ecff"
    edge = "#243447"

    ax.text(0.5, 0.975, "Drift-Conditioned Maintenance Guideline", ha="center", va="center", fontsize=16, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.94, "Seed-averaged decision rules learned from the ChEMBL 36 temporal maintenance benchmark", ha="center", va="center", fontsize=10.5, color="#475569")

    add_box(ax, 0.50, 0.79, 0.24, 0.10, "Scaffold novelty\nrate\n<= 0.93 ?", decision_fill, edge)
    add_box(ax, 0.28, 0.57, 0.22, 0.10, "tPSA drift\n(KL divergence)\n<= 0.58 ?", decision_fill, edge)
    add_box(ax, 0.76, 0.57, 0.22, 0.10, "tPSA drift\n(KL divergence)\n<= 0.23 ?", decision_fill, edge)
    add_box(ax, 0.28, 0.35, 0.20, 0.10, "MW drift\n(KL divergence)\n<= 0.08 ?", decision_fill, edge)
    add_box(ax, 0.08, 0.35, 0.19, 0.10, "Use\nrandom replay", method_fill, edge)
    add_box(ax, 0.60, 0.35, 0.19, 0.10, "Use\nrandom replay", method_fill, edge)
    add_box(ax, 0.18, 0.16, 0.22, 0.10, "Use\nscaffold-aware replay", replay_fill, edge)
    add_box(ax, 0.40, 0.16, 0.28, 0.10, "Use\nchemotype-coverage replay", method_fill, edge)
    add_box(ax, 0.88, 0.35, 0.18, 0.10, "Use\nfull retraining", retrain_fill, edge)

    add_arrow(ax, 0.43, 0.74, 0.31, 0.62, label="Yes", label_offset=(-0.015, 0.022))
    add_arrow(ax, 0.57, 0.74, 0.72, 0.62, label="No", label_offset=(0.018, 0.022))
    add_arrow(ax, 0.28, 0.52, 0.28, 0.40, label="Yes", label_offset=(-0.03, 0.0))
    add_arrow(ax, 0.19, 0.52, 0.11, 0.40, label="No", label_offset=(-0.02, 0.01))
    add_arrow(ax, 0.24, 0.30, 0.20, 0.21, label="Yes", label_offset=(-0.016, 0.012))
    add_arrow(ax, 0.32, 0.30, 0.38, 0.21, label="No", label_offset=(0.016, 0.012))
    add_arrow(ax, 0.76, 0.52, 0.64, 0.40, label="Yes", label_offset=(-0.02, 0.015))
    add_arrow(ax, 0.84, 0.52, 0.86, 0.40, label="No", label_offset=(0.015, 0.015))

    ax.text(
        0.5,
        0.05,
        "Moderate scaffold novelty with low tPSA drift favors scaffold-aware replay or chemotype-coverage replay depending on MW drift;\n"
        "higher tPSA drift often leads to random replay, while the highest-novelty and higher-tPSA-drift regime triggers full retraining.",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#334155",
    )

    fig.subplots_adjust(left=0.03, right=0.98, top=0.96, bottom=0.08)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("Wrote %s" % png_path)
    print("Wrote %s" % pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
