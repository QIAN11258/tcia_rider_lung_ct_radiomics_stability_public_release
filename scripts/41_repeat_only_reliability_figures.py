#!/usr/bin/env python3
"""Create publication figures for repeat-only radiomic reliability analysis."""

from __future__ import annotations

from pathlib import Path
import importlib.util

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES = PROJECT_ROOT / "outputs/repeat_only_reliability/tables"
VARIANCE = PROJECT_ROOT / "outputs/algorithm_vs_repeat_variance/tables/feature_variance_components.csv"
FIGURES = PROJECT_ROOT / "outputs/repeat_only_reliability/figures"

BLUE = "#2F6B8A"
TEAL = "#1B8A80"
ORANGE = "#D97706"
GRAY = "#A7ADB4"
DARK = "#263238"
LIGHT = "#E8ECEF"
FAMILY_COLORS = {
    "shape": "#4E79A7",
    "firstorder": "#F28E2B",
    "glcm": "#59A14F",
    "gldm": "#E15759",
    "glrlm": "#76B7B2",
    "glszm": "#B07AA1",
    "ngtdm": "#9C755F",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax, label: str) -> None:
    ax.text(-0.12, 1.06, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def export(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")


def figure_study_flow() -> None:
    module_path = PROJECT_ROOT / "scripts/35_ere_study_flow.py"
    spec = importlib.util.spec_from_file_location("study_flow", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load study-flow module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    counts = module.load_verified_counts()
    fig = module.build_figure(counts, reliability_focus=True)
    export(fig, FIGURES / "figure1_study_flow")
    plt.close(fig)


def figure_reliability(feature: pd.DataFrame, threshold: pd.DataFrame, algorithm: pd.DataFrame) -> None:
    clinical = feature.loc[feature["cohort"] == "clinical"].copy()
    clinical_threshold = threshold.loc[threshold["cohort"] == "clinical"].copy().sort_values("icc_threshold")
    clinical_algorithm = algorithm.loc[algorithm["cohort"] == "clinical"].copy()

    fig = plt.figure(figsize=(7.2, 5.25))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.39, wspace=0.34)
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])

    categories = np.full(len(clinical), "Below both", dtype=object)
    pass_repeat = clinical["repeat_only_icc_median"] >= 0.90
    pass_cross = clinical["cross_algorithm_icc"] >= 0.90
    categories[pass_repeat & pass_cross] = "Pass both"
    categories[pass_repeat & ~pass_cross] = "Repeat-only discordant pass"
    palette = {"Pass both": TEAL, "Repeat-only discordant pass": ORANGE, "Below both": GRAY}
    for category in ("Below both", "Pass both", "Repeat-only discordant pass"):
        select = categories == category
        ax_a.scatter(
            clinical.loc[select, "repeat_only_icc_median"],
            clinical.loc[select, "cross_algorithm_icc"],
            s=24 if category != "Below both" else 20,
            color=palette[category],
            edgecolor="white",
            linewidth=0.45,
            alpha=0.92,
            label=f"{category} (n={int(select.sum())})",
            zorder=3,
        )
    ax_a.plot([0.42, 1.01], [0.42, 1.01], linestyle="--", linewidth=0.9, color=DARK, zorder=1)
    ax_a.axvline(0.90, color="#777777", linewidth=0.75, linestyle=":")
    ax_a.axhline(0.90, color="#777777", linewidth=0.75, linestyle=":")
    ax_a.fill_between([0.90, 1.01], 0.42, 0.90, color=ORANGE, alpha=0.07, zorder=0)
    ax_a.set_xlim(0.79, 1.006)
    ax_a.set_ylim(0.42, 1.006)
    ax_a.set_xlabel("Repeat-only ICC: median across three fixed algorithms")
    ax_a.set_ylabel("Cross-algorithm ICC: agreement across algorithm means")
    ax_a.set_title("Clinical feature reliability", loc="left", fontweight="bold", pad=5)
    ax_a.legend(loc="upper left", ncol=3, handletextpad=0.45, columnspacing=1.0, borderaxespad=0.4)
    ax_a.text(
        0.797,
        0.455,
        "All 107 features fall below identity\nMedian ICC: 0.983 → 0.898",
        fontsize=6.4,
        color=DARK,
        va="bottom",
    )
    ax_a.text(0.995, 0.585, "Threshold-discordant region\nat ICC ≥ 0.90", color=ORANGE, fontsize=6.2, ha="right", va="top")
    panel_label(ax_a, "a")

    positions = np.arange(len(clinical_threshold))
    repeat_counts = clinical_threshold["repeat_only_pass_count"].to_numpy(dtype=float)
    cross_counts = clinical_threshold["cross_algorithm_pass_count"].to_numpy(dtype=float)
    false_counts = clinical_threshold["false_pass_count"].to_numpy(dtype=int)
    for y, repeat, cross, false in zip(positions, repeat_counts, cross_counts, false_counts):
        ax_b.plot([cross, repeat], [y, y], color=ORANGE, linewidth=4.8, alpha=0.35, solid_capstyle="round")
        ax_b.scatter(repeat, y, s=42, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        ax_b.scatter(cross, y, s=42, color=TEAL, edgecolor="white", linewidth=0.6, zorder=3)
        ax_b.text(repeat + 2.0, y, f"{int(repeat)}", color=BLUE, va="center", fontsize=6.6, fontweight="bold")
        ax_b.text(cross - 2.0, y, f"{int(cross)}", color=TEAL, va="center", ha="right", fontsize=6.6, fontweight="bold")
        ax_b.text((repeat + cross) / 2.0, y + 0.20, f"{false} discordant passes", color=ORANGE, ha="center", fontsize=6.2)
    ax_b.set_xlim(0, 114)
    ax_b.set_yticks(positions, ["ICC ≥ 0.75", "ICC ≥ 0.90"])
    ax_b.set_ylim(1.35, -0.35)
    ax_b.set_xlabel("Features meeting threshold (of 107)")
    ax_b.set_title("Threshold-based feature screening", loc="left", fontweight="bold", pad=5)
    ax_b.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", label="Repeat-only"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="white", label="Cross-algorithm"),
        ],
        loc="upper left",
        ncol=2,
        handletextpad=0.35,
        columnspacing=0.8,
    )
    panel_label(ax_b, "b")

    x = np.arange(3)
    offsets = {-1: -0.12, 1: 0.12}
    for direction, (threshold_value, color, marker) in zip(
        (-1, 1), [(0.75, BLUE, "o"), (0.90, ORANGE, "s")]
    ):
        values = (
            clinical_algorithm.loc[clinical_algorithm["icc_threshold"] == threshold_value]
            .set_index("algorithm")
            .reindex(["alg01", "alg02", "alg03"])["false_pass_percent_of_fixed_algorithm_passes"]
            .to_numpy(dtype=float)
        )
        ax_c.plot(x + offsets[direction], values, color=color, linewidth=1.0, alpha=0.65)
        ax_c.scatter(x + offsets[direction], values, s=38, color=color, marker=marker, edgecolor="white", linewidth=0.55, zorder=3, label=f"ICC ≥ {threshold_value:.2f}")
        for xx, value in zip(x + offsets[direction], values):
            ax_c.text(xx, value + 2.0, f"{value:.1f}%", ha="center", color=color, fontsize=5.9)
    ax_c.set_xticks(x, ["alg01", "alg02", "alg03"])
    ax_c.set_ylim(0, 55)
    ax_c.set_ylabel("Discordant passes among fixed-algorithm passes (%)")
    ax_c.set_title("Algorithm-specific sensitivity", loc="left", fontweight="bold", pad=5)
    ax_c.legend(loc="lower center", ncol=2, handletextpad=0.35, columnspacing=0.8)
    panel_label(ax_c, "c")

    export(fig, FIGURES / "figure2_repeat_only_reliability_overestimation")
    plt.close(fig)


def figure_phantom_transfer(variance: pd.DataFrame, screens: pd.DataFrame) -> None:
    wide = variance.pivot(index=["feature_name", "feature_class"], columns="cohort", values="algorithm_component_share").reset_index()
    rank = pd.read_csv(TABLES / "clinical_phantom_rank_correlations.csv")
    rank_row = rank.loc[rank["metric"] == "algorithm_component_share"].iloc[0]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.34})
    for family, group in wide.groupby("feature_class", sort=True):
        ax_a.scatter(
            group["clinical"], group["phantom"], s=22, alpha=0.83,
            color=FAMILY_COLORS.get(family, GRAY), edgecolor="white", linewidth=0.35,
            label=family,
        )
    ax_a.plot([0, 1], [0, 1], linestyle="--", linewidth=0.8, color=DARK)
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_xlabel("Clinical algorithm variance fraction")
    ax_a.set_ylabel("Phantom algorithm variance fraction")
    ax_a.set_title("Feature-level algorithm sensitivity", loc="left", fontweight="bold", pad=5)
    ax_a.text(
        0.04, 0.96,
        f"n=107 features\nSpearman r_s={rank_row.spearman_rho:.3f}\nP={rank_row.two_sided_p_value:.3f}",
        transform=ax_a.transAxes, va="top", fontsize=6.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": LIGHT, "alpha": 0.92},
    )
    ax_a.legend(loc="lower right", ncol=2, columnspacing=0.7, handletextpad=0.35, fontsize=5.6)
    panel_label(ax_a, "a")

    screen = screens.sort_values("icc_threshold")
    xpos = np.arange(len(screen))
    sensitivity = screen["phantom_screen_sensitivity_percent"].to_numpy(dtype=float)
    ppv = screen["phantom_screen_positive_predictive_value_percent"].to_numpy(dtype=float)
    width = 0.32
    bars1 = ax_b.bar(xpos - width / 2, sensitivity, width, color=ORANGE, label="Sensitivity")
    bars2 = ax_b.bar(xpos + width / 2, ppv, width, color=TEAL, label="Positive predictive value")
    for bars in (bars1, bars2):
        for bar in bars:
            ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f"{bar.get_height():.1f}%", ha="center", fontsize=6.2)
    ax_b.set_xticks(xpos, ["ICC ≥ 0.75", "ICC ≥ 0.90"])
    ax_b.set_ylim(0, 105)
    ax_b.set_ylabel("Clinical screening performance (%)")
    ax_b.set_title("Phantom as a clinical feature screen", loc="left", fontweight="bold", pad=5)
    ax_b.legend(loc="upper right", fontsize=5.8)
    for xx, row in zip(xpos, screen.itertuples(index=False)):
        ax_b.text(xx, 54, f"Cohen kappa={row.cohen_kappa:.2f}", ha="center", fontsize=6.2, color=DARK)
    panel_label(ax_b, "b")

    export(fig, FIGURES / "figure3_phantom_clinical_transfer")
    plt.close(fig)


def main() -> None:
    apply_style()
    feature = pd.read_csv(TABLES / "feature_reliability_classification.csv")
    threshold = pd.read_csv(TABLES / "threshold_screening_summary.csv")
    algorithm = pd.read_csv(TABLES / "algorithm_specific_threshold_sensitivity.csv")
    screens = pd.read_csv(TABLES / "phantom_to_clinical_screening_transfer.csv")
    variance = pd.read_csv(VARIANCE)
    figure_study_flow()
    figure_reliability(feature, threshold, algorithm)
    figure_phantom_transfer(variance, screens)
    print("REPEAT_ONLY_RELIABILITY_FIGURES_PASS")


if __name__ == "__main__":
    main()
