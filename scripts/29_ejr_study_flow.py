#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "ejr_revision" / "figures"


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    detail: str,
    *,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#172B3A",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=0.9,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.025 * width,
        y + 0.66 * height,
        title,
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + 0.025 * width,
        y + 0.30 * height,
        detail,
        ha="left",
        va="center",
        fontsize=6.5,
        color="#34495A",
        linespacing=1.2,
    )


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "-|>", "color": "#60717F", "lw": 1.0, "shrinkA": 2, "shrinkB": 2},
    )


def save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main() -> None:
    configure_matplotlib()
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    main_x, main_w, main_h = 0.12, 0.54, 0.105
    exclusion_x, exclusion_w = 0.71, 0.23

    box(
        ax,
        main_x,
        0.85,
        main_w,
        main_h,
        "Public RIDER-LUNG-CT source inventory",
        "375 readable DICOM SEG objects",
        facecolor="#E8F0F7",
        edgecolor="#6A8FA8",
    )
    box(
        ax,
        main_x,
        0.68,
        main_w,
        main_h,
        "Exact referenced-series matching",
        "374 exact CT-SEG pairs",
        facecolor="#E8F0F7",
        edgecolor="#6A8FA8",
    )
    box(
        ax,
        exclusion_x,
        0.68,
        exclusion_w,
        main_h,
        "Excluded",
        "1 ambiguous match",
        facecolor="#F8ECEA",
        edgecolor="#B86B61",
        title_color="#7B2F27",
    )
    box(
        ax,
        main_x,
        0.51,
        main_w,
        main_h,
        "Source geometry and conversion validation",
        "350 validated image-mask pairs from 32 patients",
        facecolor="#E7F2EE",
        edgecolor="#5D927E",
    )
    box(
        ax,
        exclusion_x,
        0.51,
        exclusion_w,
        main_h,
        "Excluded",
        "23 nonuniform-spacing series\n1 conversion failure",
        facecolor="#F8ECEA",
        edgecolor="#B86B61",
        title_color="#7B2F27",
    )
    box(
        ax,
        main_x,
        0.34,
        main_w,
        main_h,
        "Fixed Original PyRadiomics extraction",
        "107 features; 185 patient-setting median rows",
        facecolor="#E7F2EE",
        edgecolor="#5D927E",
    )

    arrow(ax, (main_x + main_w / 2, 0.85), (main_x + main_w / 2, 0.785))
    arrow(ax, (main_x + main_w, 0.732), (exclusion_x, 0.732))
    arrow(ax, (main_x + main_w / 2, 0.68), (main_x + main_w / 2, 0.615))
    arrow(ax, (main_x + main_w, 0.562), (exclusion_x, 0.562))
    arrow(ax, (main_x + main_w / 2, 0.51), (main_x + main_w / 2, 0.445))

    analysis_y, analysis_h = 0.095, 0.145
    analysis_w = 0.275
    gaps = [0.04, 0.3625, 0.685]
    titles = [
        "Feature-level effects",
        "Reconstruction fingerprint",
        "Patient-ranking sensitivity",
    ]
    details = [
        "29 complete patients x 6 settings\nFriedman tests and effect sizes",
        "185 rows; 32 patient groups\nLeave-one-patient-out models",
        "29 complete patients x 15 pairs\nRank and top-quartile changes",
    ]
    colors = [
        ("#EEF0F5", "#7785A0"),
        ("#F3EAF2", "#9A6A91"),
        ("#F7F1E3", "#A98A46"),
    ]
    for x, title, detail, (face, edge) in zip(gaps, titles, details, colors):
        box(ax, x, analysis_y, analysis_w, analysis_h, title, detail, facecolor=face, edgecolor=edge)

    branch_y = 0.29
    ax.plot([0.1775, 0.8225], [branch_y, branch_y], color="#60717F", lw=1.0)
    arrow(ax, (main_x + main_w / 2, 0.34), (main_x + main_w / 2, branch_y))
    for x in [0.1775, 0.50, 0.8225]:
        arrow(ax, (x, branch_y), (x, analysis_y + analysis_h))

    ax.text(
        0.5,
        0.025,
        "All analyses preserved patient grouping; reconstruction prediction was a technical negative-control task.",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#4B5C68",
    )

    save_figure(fig, OUT / "figure_ejr_study_flow")
    plt.close(fig)


if __name__ == "__main__":
    main()
