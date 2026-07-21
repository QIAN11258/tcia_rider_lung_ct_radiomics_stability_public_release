#!/usr/bin/env python3
"""Create the European Radiology Experimental study-flow figure.

The figure reads immutable counts from the analysis outputs and verifies that
every lesion passed the complete 3-algorithm × 3-run design gate before drawing.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES = PROJECT_ROOT / "outputs" / "algorithm_vs_repeat_variance" / "tables"
FIGURES = PROJECT_ROOT / "outputs" / "algorithm_vs_repeat_variance" / "figures"
MANIFEST = TABLES / "analysis_manifest.json"
DESIGN_AUDIT = TABLES / "lesion_design_audit.csv"

WIDTH_MM = 180
HEIGHT_MM = 132

CLINICAL = "#2F6B8A"
CLINICAL_LIGHT = "#E8F1F5"
PHANTOM = "#C8704E"
PHANTOM_LIGHT = "#F8ECE6"
NEUTRAL = "#4B5563"
NEUTRAL_LIGHT = "#F3F4F6"
INK = "#111827"


def load_verified_counts() -> dict[str, int]:
    """Load manifest counts and confirm that all lesion matrices passed audit."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with DESIGN_AUDIT.open(newline="", encoding="utf-8") as handle:
        audit = list(csv.DictReader(handle))

    expected = {
        "clinical": int(manifest["clinical_lesions"]),
        "phantom": int(manifest["phantom_lesions"]),
    }
    for cohort, expected_count in expected.items():
        rows = [row for row in audit if row["cohort"] == cohort]
        passed = [row for row in rows if row["status"] == "PASS"]
        if len(rows) != expected_count or len(passed) != expected_count:
            raise ValueError(
                f"{cohort}: expected {expected_count} complete lesions, "
                f"found {len(passed)} PASS rows among {len(rows)} audit rows"
            )
        if any(int(row["algorithm_run_combinations"]) != 9 for row in passed):
            raise ValueError(f"{cohort}: at least one lesion lacks all nine algorithm-run outputs")
        if any(int(row["feature_count_min"]) != int(manifest["original_features"]) for row in passed):
            raise ValueError(f"{cohort}: at least one mask has an unexpected feature count")

    return {
        "clinical_lesions": int(manifest["clinical_lesions"]),
        "clinical_masks": int(manifest["clinical_masks"]),
        "phantom_lesions": int(manifest["phantom_lesions"]),
        "phantom_masks": int(manifest["phantom_masks"]),
        "algorithms": len(manifest["algorithms"]),
        "runs": len(manifest["runs"]),
        "features": int(manifest["original_features"]),
        "bootstrap": int(manifest["bootstrap_resamples"]),
    }


def add_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 7.0,
    weight: str = "normal",
    linewidth: float = 1.0,
) -> None:
    """Draw a rounded, directly labeled workflow box in axes coordinates."""
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
        fontweight=weight,
        linespacing=1.25,
    )


def add_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = NEUTRAL,
    connectionstyle: str = "arc3,rad=0",
) -> None:
    """Draw a restrained workflow arrow in axes coordinates."""
    arrow = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=9,
        linewidth=0.9,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def build_figure(counts: dict[str, int], *, reliability_focus: bool = False):
    """Build the two-branch study-flow figure."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
        }
    )
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    ax = fig.add_axes([0.025, 0.025, 0.95, 0.94])
    ax.set_axis_off()

    ax.text(
        0.0,
        0.995,
        "Study flow and analysis hierarchy",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
        color=INK,
    )

    clinical_inference = (
        "Primary reliability screen\n"
        "Fixed-algorithm repeat ICC vs cross-algorithm ICC\n"
        "Threshold-discordant passes at ICC ≥ 0.75 and ≥ 0.90"
        if reliability_focus
        else
        "Primary inference\n"
        "Lesion-paired variance decomposition\n"
        f"{counts['clinical_lesions']} lesions as bootstrap units ({counts['bootstrap']:,} resamples)"
    )
    phantom_inference = (
        "Technical stress-test and transfer\n"
        "Identical reliability screen\n"
        "Clinical–phantom rank and threshold transfer"
        if reliability_focus
        else
        "Separate technical stress-test\n"
        "Identical variance decomposition\n"
        f"{counts['phantom_lesions']} lesions as bootstrap units ({counts['bootstrap']:,} resamples)"
    )
    add_box(
        ax,
        0.24,
        0.835,
        0.52,
        0.105,
        "Public QIN-LungCT-Seg resource\n"
        f"{counts['algorithms']} source-labeled algorithms × {counts['runs']} repeat runs per lesion",
        facecolor=NEUTRAL_LIGHT,
        edgecolor=NEUTRAL,
        fontsize=7.4,
        weight="bold",
    )

    add_arrow(ax, (0.38, 0.835), (0.145, 0.75), color=CLINICAL, connectionstyle="arc3,rad=0.06")
    add_arrow(ax, (0.46, 0.835), (0.355, 0.75), color=CLINICAL, connectionstyle="arc3,rad=0.04")
    add_arrow(ax, (0.62, 0.835), (0.75, 0.75), color=PHANTOM, connectionstyle="arc3,rad=-0.06")

    add_box(ax, 0.055, 0.665, 0.18, 0.085, "QIN LUNG CT\n10 lesions", facecolor=CLINICAL_LIGHT, edgecolor=CLINICAL, fontsize=7.1, weight="bold")
    add_box(ax, 0.265, 0.665, 0.18, 0.085, "LIDC-IDRI\n10 lesions", facecolor=CLINICAL_LIGHT, edgecolor=CLINICAL, fontsize=7.1, weight="bold")
    add_box(ax, 0.63, 0.665, 0.24, 0.085, "Lung Phantom\n12 lesions", facecolor=PHANTOM_LIGHT, edgecolor=PHANTOM, fontsize=7.1, weight="bold")

    add_arrow(ax, (0.145, 0.665), (0.225, 0.595), color=CLINICAL, connectionstyle="arc3,rad=-0.08")
    add_arrow(ax, (0.355, 0.665), (0.275, 0.595), color=CLINICAL, connectionstyle="arc3,rad=0.08")
    add_arrow(ax, (0.75, 0.665), (0.75, 0.595), color=PHANTOM)

    add_box(
        ax,
        0.08,
        0.505,
        0.34,
        0.09,
        "PRIMARY CLINICAL COHORT\n"
        f"{counts['clinical_lesions']} complete lesion matrices\n{counts['clinical_masks']} DICOM SEG masks",
        facecolor=CLINICAL_LIGHT,
        edgecolor=CLINICAL,
        fontsize=6.8,
        weight="bold",
    )
    add_box(
        ax,
        0.58,
        0.505,
        0.34,
        0.09,
        "TECHNICAL PHANTOM STRESS-TEST\n"
        f"{counts['phantom_lesions']} complete lesion matrices\n{counts['phantom_masks']} DICOM SEG masks",
        facecolor=PHANTOM_LIGHT,
        edgecolor=PHANTOM,
        fontsize=6.8,
        weight="bold",
    )

    add_arrow(ax, (0.25, 0.505), (0.25, 0.425), color=CLINICAL)
    add_arrow(ax, (0.75, 0.505), (0.75, 0.425), color=PHANTOM)

    add_box(
        ax,
        0.08,
        0.29,
        0.34,
        0.135,
        "CT–SEG matching and geometry checks\n"
        "NIfTI mask conversion and validation\n"
        f"{counts['features']} original radiomic features per mask",
        facecolor="white",
        edgecolor=CLINICAL,
        fontsize=6.8,
    )
    add_box(
        ax,
        0.58,
        0.29,
        0.34,
        0.135,
        "CT–SEG matching and geometry checks\n"
        "Independent decoding: Dice 1.000; XOR 0\n"
        f"{counts['features']} original radiomic features per mask",
        facecolor="white",
        edgecolor=PHANTOM,
        fontsize=6.8,
    )

    add_arrow(ax, (0.25, 0.29), (0.25, 0.205), color=CLINICAL)
    add_arrow(ax, (0.75, 0.29), (0.75, 0.205), color=PHANTOM)

    add_box(
        ax,
        0.08,
        0.085,
        0.34,
        0.12,
        clinical_inference,
        facecolor=CLINICAL_LIGHT,
        edgecolor=CLINICAL,
        fontsize=6.8,
        weight="bold",
    )
    add_box(
        ax,
        0.58,
        0.085,
        0.34,
        0.12,
        phantom_inference,
        facecolor=PHANTOM_LIGHT,
        edgecolor=PHANTOM,
        fontsize=6.8,
        weight="bold",
    )

    ax.text(
        0.5,
        0.022,
        (
            "Cohorts analyzed separately  |  lesions were bootstrap units  |  masks were never treated as independent samples"
            if reliability_focus
            else
            "Cohorts analyzed separately  |  between-lesion biological variation removed  |  masks never treated as independent samples"
        ),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.3,
        color=NEUTRAL,
        fontweight="bold",
    )
    return fig


def save_figure(fig) -> None:
    """Export vector masters and high-resolution raster deliverables."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    stem = FIGURES / "figure1_study_flow"
    common = {"facecolor": "white", "edgecolor": "none", "pad_inches": 0}
    fig.savefig(f"{stem}.svg", **common)
    fig.savefig(f"{stem}.pdf", **common)
    fig.savefig(f"{stem}.tiff", dpi=600, **common)
    fig.savefig(f"{stem}.png", dpi=600, **common)


def main() -> None:
    counts = load_verified_counts()
    fig = build_figure(counts)
    save_figure(fig)
    plt.close(fig)
    print("ERE_STUDY_FLOW_PASS")


if __name__ == "__main__":
    main()
