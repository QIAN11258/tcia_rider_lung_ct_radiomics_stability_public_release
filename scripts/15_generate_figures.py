#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from audit_utils import FIGURES, LOGS, TABLES, ensure_project_dirs, setup_file_logger
from step1_utils import MAIN_RECONSTRUCTION_SETTINGS, feature_class_from_name, original_feature_columns


def missing_modules() -> list[str]:
    return [module for module in ["pandas", "matplotlib"] if importlib.util.find_spec(module) is None]


def configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
        }
    )
    return plt


def save_pub_figure(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight", facecolor="white")


def placeholder_figure(plt, stem: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.axis("off")
    ax.text(0.02, 0.86, title, fontsize=10, fontweight="bold", transform=ax.transAxes)
    ax.text(0.02, 0.58, message, fontsize=8, transform=ax.transAxes, va="top")
    save_pub_figure(fig, stem)
    plt.close(fig)


def read_csv_or_empty(pd, path: Path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def short_feature_label(name: str, max_length: int = 42) -> str:
    label = str(name).replace("original_", "")
    if len(label) <= max_length:
        return label
    return label[: max_length - 1] + "..."


def round_half_up(value: float, digits: int = 1) -> float:
    factor = 10**digits
    return np.floor(value * factor + 0.5) / factor


def generate_flow_figure(plt, pd) -> None:
    match = read_csv_or_empty(pd, TABLES / "ct_seg_match_table.csv")
    conversion = read_csv_or_empty(pd, TABLES / "full_seg_conversion_status.csv")
    extraction = read_csv_or_empty(pd, TABLES / "full_pyradiomics_extraction_status.csv")
    wide = read_csv_or_empty(pd, TABLES / "radiomics_analysis_wide.csv")
    stable = read_csv_or_empty(pd, TABLES / "stable_feature_set.csv")
    overall = read_csv_or_empty(pd, TABLES / "feature_stability_overall.csv")

    exact = int((match["match_status"] == "MATCHED_EXACT_UID").sum()) if "match_status" in match.columns else 0
    ambiguous = int((match["match_status"] == "AMBIGUOUS").sum()) if "match_status" in match.columns else 0
    conversion_success = int((conversion["status"] == "SUCCESS").sum()) if "status" in conversion.columns else 0
    conversion_failed = int((conversion["status"] == "FAILED").sum()) if "status" in conversion.columns else 0
    extraction_success = int((extraction["status"] == "SUCCESS").sum()) if "status" in extraction.columns else 0
    extraction_failed = int((extraction["status"] == "FAILED").sum()) if "status" in extraction.columns else 0
    patient_count = int(wide["patient_id"].nunique()) if "patient_id" in wide.columns else 0
    pair_count = int(len(wide)) if not wide.empty else 0
    feature_count = len(original_feature_columns(list(wide.columns))) if not wide.empty else 0
    strict_stable_count = len(stable) if not stable.empty else 0
    if not overall.empty and "stability_category" in overall.columns:
        overall_stable_count = int(overall["stability_category"].isin(["stable", "highly stable"]).sum())
    else:
        overall_stable_count = 0

    conversion_failure_label = "conversion failure" if conversion_failed == 1 else "conversion failures"
    extraction_failure_label = "extraction failure" if extraction_failed == 1 else "extraction failures"
    boxes = [
        ("TCIA RIDER-LUNG-CT local archive", "81,482 DICOM files available"),
        ("CT-SEG matching", f"{exact} exact UID matches included\n{ambiguous} ambiguous pair excluded"),
        ("DICOM SEG conversion", f"{conversion_success} image-mask pairs converted\n{conversion_failed} {conversion_failure_label} recorded"),
        ("PyRadiomics extraction", f"{extraction_success} pairs extracted\n{extraction_failed} {extraction_failure_label} recorded"),
        (
            "Analysis dataset",
            f"{patient_count} patients, {pair_count} image-mask pairs\n"
            f"{feature_count} original features\n"
            f"{overall_stable_count} overall stable/highly stable features\n"
            f"{strict_stable_count} met strict all-six-setting criterion",
        ),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 7.8))
    ax.axis("off")
    y_positions = np.linspace(0.88, 0.11, len(boxes))
    for index, ((heading, body), y) in enumerate(zip(boxes, y_positions)):
        rect = plt.Rectangle((0.10, y - 0.067), 0.80, 0.134, fc="#F4F6F7", ec="#4B5563", lw=0.8)
        ax.add_patch(rect)
        ax.text(0.5, y + 0.032, heading, ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.text(0.5, y - 0.018, body, ha="center", va="center", fontsize=6.7, linespacing=1.18)
        if index < len(boxes) - 1:
            ax.annotate("", xy=(0.5, y_positions[index + 1] + 0.078), xytext=(0.5, y - 0.078), arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#374151"})
    ax.text(0.02, 0.98, "Figure 1", fontsize=10, fontweight="bold", transform=ax.transAxes, va="top")
    ax.text(0.18, 0.98, "Study flow", fontsize=10, transform=ax.transAxes, va="top")
    save_pub_figure(fig, FIGURES / "figure1_study_flow")
    plt.close(fig)


def generate_icc_cv_classification(plt, pd) -> None:
    df = read_csv_or_empty(pd, TABLES / "feature_stability_overall.csv")
    required = {"feature_class", "stability_category", "icc", "cv_percent"}
    if df.empty or not required.issubset(df.columns):
        placeholder_figure(plt, FIGURES / "figure2_feature_stability_icc_cv", "Figure 2  Feature stability classification by ICC and CV", "No evaluable ICC/CV table was available.")
        return
    df["icc"] = pd.to_numeric(df["icc"], errors="coerce")
    df["cv_percent"] = pd.to_numeric(df["cv_percent"], errors="coerce")
    df = df.dropna(subset=["icc", "cv_percent"])
    df = df[df["cv_percent"] > 0]
    if df.empty:
        placeholder_figure(plt, FIGURES / "figure2_feature_stability_icc_cv", "Figure 2  Feature stability classification by ICC and CV", "No feature had computable ICC/CV values.")
        return
    classes = sorted(df["feature_class"].dropna().unique())
    palette = {
        "firstorder": "#4C78A8",
        "glcm": "#72B7B2",
        "gldm": "#54A24B",
        "glrlm": "#F58518",
        "glszm": "#B279A2",
        "ngtdm": "#E45756",
        "shape": "#7F7F7F",
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_yscale("log")
    y_min = max(0.6, float(df["cv_percent"].min()) * 0.75)
    y_max = max(120.0, float(df["cv_percent"].max()) * 1.25)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.4, 1.03)
    ax.axvspan(0.75, 1.03, color="#2F7F73", alpha=0.045, lw=0)
    ax.axvspan(0.90, 1.03, color="#2F7F73", alpha=0.06, lw=0)
    ax.axhspan(y_min, 20, color="#2F7F73", alpha=0.035, lw=0)
    ax.axhspan(y_min, 10, color="#2F7F73", alpha=0.06, lw=0)
    for threshold, color in [(0.75, "#B45309"), (0.90, "#047857")]:
        ax.axvline(threshold, color=color, lw=0.8, ls="--", zorder=0)
    for threshold, color in [(20, "#B45309"), (10, "#047857")]:
        ax.axhline(threshold, color=color, lw=0.8, ls="--", zorder=0)

    for feature_class in classes:
        sub = df[df["feature_class"] == feature_class]
        ax.scatter(
            sub["icc"],
            sub["cv_percent"],
            s=30,
            color=palette.get(feature_class, "#6B7280"),
            alpha=0.78,
            edgecolors="white",
            linewidths=0.35,
            label=feature_class,
        )
    stable_mask = df["stability_category"].isin(["stable", "highly stable"])
    ax.scatter(
        df.loc[stable_mask, "icc"],
        df.loc[stable_mask, "cv_percent"],
        s=48,
        facecolors="none",
        edgecolors="#111827",
        linewidths=0.75,
        label="stable/highly stable",
    )
    ax.set_xlabel("Intraclass correlation coefficient")
    ax.set_ylabel("Coefficient of variation (%) [log scale]")
    ax.set_title("Feature stability classification by ICC and CV", fontsize=9)
    ax.text(
        0.02,
        0.93,
        f"{int(stable_mask.sum())} stable/highly stable; {int((~stable_mask).sum())} unstable",
        transform=ax.transAxes,
        fontsize=6.5,
        color="#374151",
    )
    ax.text(0.02, 0.86, "Y-axis is log scale; dashed lines: ICC 0.75/0.90 and CV 20%/10%", transform=ax.transAxes, fontsize=6.5, color="#374151")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0, fontsize=6.5)
    fig.subplots_adjust(right=0.77)
    save_pub_figure(fig, FIGURES / "figure2_feature_stability_icc_cv")
    plt.close(fig)


def generate_stability_heatmap(plt, pd) -> None:
    overall = read_csv_or_empty(pd, TABLES / "feature_stability_overall.csv")
    if overall.empty:
        placeholder_figure(plt, FIGURES / "figure3_feature_stability_heatmap", "Figure 3  Selected representative feature stability metrics", "No feature-level stability table was available.")
        return
    metric_cols = ["feature_name", "feature_class", "icc", "spearman_rho", "ccc", "cv_percent", "stability_category"]
    if not all(column in overall.columns for column in metric_cols):
        placeholder_figure(plt, FIGURES / "figure3_feature_stability_heatmap", "Figure 3  Selected representative feature stability metrics", "No complete feature-level stability metric table was available.")
        return
    heat_source = overall[metric_cols].copy()
    for column in ["icc", "spearman_rho", "ccc", "cv_percent"]:
        heat_source[column] = pd.to_numeric(heat_source[column], errors="coerce")
    heat_source = heat_source.dropna(subset=["feature_name"])

    stable = heat_source[heat_source["stability_category"].isin(["highly stable", "stable"])].sort_values("icc", ascending=False)
    low_icc_unstable = heat_source[heat_source["stability_category"] == "unstable"].sort_values("icc", ascending=True)
    high_cv_unstable = heat_source[heat_source["stability_category"] == "unstable"].sort_values("cv_percent", ascending=False)
    selected_names: list[str] = []
    group_breaks: list[int] = []
    for frame, limit in [(stable, 8), (low_icc_unstable, 6), (high_cv_unstable, 6)]:
        for feature in frame["feature_name"].head(limit):
            if feature not in selected_names:
                selected_names.append(feature)
        group_breaks.append(len(selected_names))
    selected = heat_source.set_index("feature_name").reindex(selected_names).dropna(how="all")
    if selected.empty:
        placeholder_figure(plt, FIGURES / "figure3_feature_stability_heatmap", "Figure 3  Selected representative feature stability metrics", "No feature-level stability values were computable.")
        return

    score = pd.DataFrame(index=selected.index)
    score["ICC"] = (selected["icc"] + 1.0) / 2.0
    score["Spearman"] = (selected["spearman_rho"] + 1.0) / 2.0
    score["CCC"] = (selected["ccc"] + 1.0) / 2.0
    score["CV score"] = 1.0 - np.clip(selected["cv_percent"] / 20.0, 0.0, 1.0)
    score = score.clip(0.0, 1.0)
    annotations = pd.DataFrame(index=selected.index)
    annotations["ICC"] = selected["icc"].map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
    annotations["Spearman"] = selected["spearman_rho"].map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
    annotations["CCC"] = selected["ccc"].map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
    annotations["CV score"] = selected["cv_percent"].map(lambda value: "" if pd.isna(value) else f"{value:.1f}%")

    fig_height = max(5.2, 0.27 * len(score) + 1.8)
    fig, ax = plt.subplots(figsize=(6.9, fig_height))
    im = ax.imshow(score.to_numpy(dtype=float), aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(score.columns)))
    ax.set_xticklabels(["ICC", "Spearman", "CCC", "CV (%)\n(reversed color)"], rotation=0)
    ax.set_yticks(np.arange(len(score)))
    ax.set_yticklabels([short_feature_label(name) for name in score.index], fontsize=5.8)
    ax.set_title("Selected representative feature stability metrics", fontsize=9, pad=10)
    for row_index in range(score.shape[0]):
        for col_index in range(score.shape[1]):
            value = score.iloc[row_index, col_index]
            text_color = "white" if value > 0.60 else "#111827"
            ax.text(col_index, row_index, annotations.iloc[row_index, col_index], ha="center", va="center", fontsize=5.5, color=text_color)
    for break_index in group_breaks[:-1]:
        if 0 < break_index < len(score):
            ax.axhline(break_index - 0.5, color="white", lw=1.2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Display score (higher is more stable; CV reversed)")
    save_pub_figure(fig, FIGURES / "figure3_feature_stability_heatmap")
    plt.close(fig)


def generate_stable_proportion(plt, pd) -> None:
    df = read_csv_or_empty(pd, TABLES / "feature_stability_by_class.csv")
    if df.empty or "feature_class" not in df.columns:
        placeholder_figure(plt, FIGURES / "figure4_stable_feature_proportion_by_class", "Figure 4  Stable feature proportion by class", "No feature-class stability summary was available.")
        return
    classes = df["feature_class"].astype(str).tolist()
    total = pd.to_numeric(df["feature_count"], errors="coerce").replace(0, np.nan)
    highly = pd.to_numeric(df.get("highly_stable_count", 0), errors="coerce") / total * 100.0
    stable = (pd.to_numeric(df.get("stable_or_highly_stable_count", 0), errors="coerce") - pd.to_numeric(df.get("highly_stable_count", 0), errors="coerce")) / total * 100.0
    unstable = pd.to_numeric(df.get("unstable_count", 0), errors="coerce") / total * 100.0
    not_eval = pd.to_numeric(df.get("not_evaluable_count", 0), errors="coerce") / total * 100.0
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    left = np.zeros(len(classes))
    for values, label, color in [
        (highly, "Highly stable", "#2F7F73"),
        (stable, "Stable", "#9BC2BA"),
        (unstable, "Unstable", "#C97B63"),
        (not_eval, "Not evaluable", "#C9CED6"),
    ]:
        ax.barh(y, values.fillna(0), left=left, label=label, color=color, height=0.72)
        left += values.fillna(0).to_numpy()
    ax.set_yticks(y)
    ax.set_yticklabels(classes)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Feature proportion (%)")
    ax.set_title("Stable and unstable feature proportions by feature class", fontsize=9)
    stable_total = (highly.fillna(0) + stable.fillna(0)).to_numpy()
    for row_index, percent in enumerate(stable_total):
        if percent > 0:
            x_position = min(percent + 1.2, 96)
            ax.text(x_position, y[row_index], f"{round_half_up(float(percent), 1):.1f}%", va="center", ha="left", fontsize=6.5, color="#111827")
        else:
            ax.text(1.2, y[row_index], "0.0%", va="center", ha="left", fontsize=6.5, color="#111827")
    ax.text(0.0, -0.18, "Labels show stable/highly stable proportion.", transform=ax.transAxes, fontsize=6.5, color="#374151")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=6.5)
    fig.subplots_adjust(bottom=0.28)
    save_pub_figure(fig, FIGURES / "figure4_stable_feature_proportion_by_class")
    plt.close(fig)


def paired_values_for_feature(pd, wide, feature: str):
    df = wide[wide["scan_label"].isin(["test", "retest"])].copy()
    df["subject_setting_id"] = df["patient_id"].astype(str) + "__" + df["reconstruction_setting_label"].astype(str)
    df[feature] = pd.to_numeric(df[feature], errors="coerce")
    grouped = df.groupby(["subject_setting_id", "scan_label"], dropna=False)[feature].mean().reset_index()
    pivot = grouped.pivot_table(index="subject_setting_id", columns="scan_label", values=feature, aggfunc="mean")
    if "test" not in pivot.columns or "retest" not in pivot.columns:
        return pd.DataFrame(columns=["test", "retest"])
    return pivot[["test", "retest"]].dropna()


def generate_bland_altman(plt, pd) -> None:
    wide = read_csv_or_empty(pd, TABLES / "radiomics_analysis_wide.csv")
    stability = read_csv_or_empty(pd, TABLES / "feature_stability_overall.csv")
    if wide.empty or stability.empty:
        placeholder_figure(plt, FIGURES / "supplementary_bland_altman_selected_features", "Supplementary Bland-Altman plots", "No analysis dataset or stability table was available.")
        return
    feature_cols = original_feature_columns(list(wide.columns))
    if not feature_cols:
        placeholder_figure(plt, FIGURES / "supplementary_bland_altman_selected_features", "Supplementary Bland-Altman plots", "No original feature columns were available.")
        return
    stability["icc_numeric"] = pd.to_numeric(stability.get("icc"), errors="coerce")
    stable = stability[stability["stability_category"].isin(["highly stable", "stable"])].sort_values("icc_numeric", ascending=False)
    unstable = stability[stability["stability_category"] == "unstable"].sort_values("icc_numeric", ascending=True)
    selected = list(stable["feature_name"].head(2)) + list(unstable["feature_name"].head(2))
    if not selected:
        selected = feature_cols[:4]
    selected = [feature for feature in selected if feature in wide.columns][:4]
    if not selected:
        placeholder_figure(plt, FIGURES / "supplementary_bland_altman_selected_features", "Supplementary Bland-Altman plots", "No selectable features were available.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    axes = axes.ravel()
    for ax, feature in zip(axes, selected):
        pivot = paired_values_for_feature(pd, wide, feature)
        if len(pivot) < 2:
            ax.axis("off")
            ax.text(0.05, 0.55, "Insufficient paired data", transform=ax.transAxes)
            ax.set_title(feature.replace("original_", ""), fontsize=7)
            continue
        average = (pivot["test"] + pivot["retest"]) / 2.0
        difference = pivot["retest"] - pivot["test"]
        mean_diff = float(difference.mean())
        sd_diff = float(difference.std(ddof=1))
        ax.scatter(average, difference, s=10, color="#3F6C8C", alpha=0.75, edgecolors="none")
        ax.axhline(mean_diff, color="#111827", lw=0.8)
        ax.axhline(mean_diff + 1.96 * sd_diff, color="#8A4F3D", lw=0.8, ls="--")
        ax.axhline(mean_diff - 1.96 * sd_diff, color="#8A4F3D", lw=0.8, ls="--")
        ax.set_title(f"{feature.replace('original_', '')}\n(n={len(pivot)} paired settings)", fontsize=7)
        ax.set_xlabel("Mean of test and retest")
        ax.set_ylabel("Retest - test")
    for ax in axes[len(selected) :]:
        ax.axis("off")
    fig.suptitle("Exploratory Bland-Altman plots in the limited reliably labeled test/retest subset", fontsize=9, y=0.995)
    fig.text(0.5, 0.01, "Limited subset only; not used for primary inference.", ha="center", fontsize=7, color="#374151")
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    save_pub_figure(fig, FIGURES / "supplementary_bland_altman_selected_features")
    plt.close(fig)


def generate_coverage_plot(plt, pd) -> None:
    summary = read_csv_or_empty(pd, TABLES / "reconstruction_setting_summary.csv")
    if summary.empty or "summary_type" not in summary.columns:
        placeholder_figure(plt, FIGURES / "supplementary_reconstruction_setting_coverage", "Supplementary reconstruction setting coverage and image-mask pair counts", "No reconstruction setting summary was available.")
        return
    patients = summary[summary["summary_type"] == "patient"].copy()
    if patients.empty:
        placeholder_figure(plt, FIGURES / "supplementary_reconstruction_setting_coverage", "Supplementary reconstruction setting coverage and image-mask pair counts", "No patient-level coverage rows were available.")
        return

    wide = read_csv_or_empty(pd, TABLES / "radiomics_analysis_wide.csv")
    settings = MAIN_RECONSTRUCTION_SETTINGS
    coverage_counts = []
    for setting in settings:
        column = f"has_{setting}"
        coverage_counts.append(int((patients[column] == "YES").sum()) if column in patients.columns else 0)
    patient_total = len(patients)

    if wide.empty or "reconstruction_setting_label" not in wide.columns or "patient_id" not in wide.columns:
        pair_totals = [0 for _ in settings]
        medians = [np.nan for _ in settings]
        mins = [np.nan for _ in settings]
        maxs = [np.nan for _ in settings]
    else:
        counts = (
            wide.groupby(["patient_id", "reconstruction_setting_label"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=patients["patient_id"], columns=settings, fill_value=0)
        )
        pair_totals = [int(counts[setting].sum()) for setting in settings]
        medians = [float(counts[setting].median()) for setting in settings]
        mins = [int(counts[setting].min()) for setting in settings]
        maxs = [int(counts[setting].max()) for setting in settings]

    y = np.arange(len(settings))
    fig, (ax_cov, ax_pairs) = plt.subplots(
        1,
        2,
        figsize=(7.2, 4.0),
        sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.45], "wspace": 0.08},
    )
    ax_cov.barh(y, coverage_counts, color="#3F6C8C", height=0.68)
    ax_cov.set_xlim(0, max(patient_total, 1) * 1.18)
    ax_cov.set_yticks(y)
    ax_cov.set_yticklabels(settings)
    ax_cov.invert_yaxis()
    ax_cov.set_xlabel("Patients with >=1 pair")
    ax_cov.set_title("Patient coverage", fontsize=8.5)
    for row_index, value in enumerate(coverage_counts):
        ax_cov.text(value + patient_total * 0.02, row_index, f"{value}/{patient_total}", va="center", ha="left", fontsize=6.5)

    ax_pairs.barh(y, pair_totals, color="#7FB3A8", height=0.68)
    ax_pairs.set_xlim(0, max(pair_totals + [1]) * 1.32)
    ax_pairs.set_xlabel("Image-mask pairs")
    ax_pairs.set_title("Pair counts and within-patient distribution", fontsize=8.5)
    ax_pairs.tick_params(axis="y", left=False, labelleft=False)
    for row_index, (total, median, min_value, max_value) in enumerate(zip(pair_totals, medians, mins, maxs)):
        summary_text = f"{total} total; median {median:.0f} ({min_value}-{max_value})"
        ax_pairs.text(total + max(pair_totals + [1]) * 0.02, row_index, summary_text, va="center", ha="left", fontsize=6.4)

    fig.suptitle("Reconstruction setting coverage and image-mask pair counts", fontsize=9, y=0.995)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    save_pub_figure(fig, FIGURES / "supplementary_reconstruction_setting_coverage")
    plt.close(fig)


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("generate_figures", LOGS / "generate_figures.txt")
    logger.info("# Generate Step 1 Figures")
    missing = missing_modules()
    if missing:
        reason = "Missing required modules for figure generation: " + ", ".join(missing)
        logger.info("BLOCKED: %s", reason)
        return 0
    import pandas as pd

    plt = configure_matplotlib()
    generate_flow_figure(plt, pd)
    generate_icc_cv_classification(plt, pd)
    generate_stability_heatmap(plt, pd)
    generate_stable_proportion(plt, pd)
    generate_bland_altman(plt, pd)
    generate_coverage_plot(plt, pd)
    logger.info("Figures written to %s", FIGURES)
    print(f"Wrote figures to {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
