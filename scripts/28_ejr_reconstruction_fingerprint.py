#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step1_utils import MAIN_RECONSTRUCTION_SETTINGS, benjamini_hochberg, feature_class_from_name, original_feature_columns


ROOT = Path(__file__).resolve().parents[1]
PRIVATE_INPUT = ROOT / "outputs" / "tables" / "radiomics_analysis_wide.csv"
PUBLIC_INPUT = ROOT / "outputs" / "tables" / "radiomics_analysis_wide_public.csv"
INPUT = PRIVATE_INPUT if PRIVATE_INPUT.exists() else PUBLIC_INPUT
OUT = ROOT / "outputs" / "ejr_revision"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
LOGS = OUT / "logs"
RANDOM_SEED = 20260713
N_BOOTSTRAP = 2_000
N_PERMUTATIONS = 500

FEATURE_CLASS_ORDER = ["firstorder", "glcm", "gldm", "glrlm", "glszm", "ngtdm", "shape"]
FEATURE_CLASS_COLORS = {
    "firstorder": "#4477AA",
    "glcm": "#228833",
    "gldm": "#66CCEE",
    "glrlm": "#AA3377",
    "glszm": "#CCBB44",
    "ngtdm": "#EE6677",
    "shape": "#999999",
}


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def aggregate_patient_setting(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    valid = df[df["reconstruction_setting_label"].isin(MAIN_RECONSTRUCTION_SETTINGS)].copy()
    return (
        valid.groupby(["patient_id", "reconstruction_setting_label"], as_index=False)[features]
        .median(numeric_only=True)
        .sort_values(["patient_id", "reconstruction_setting_label"])
        .reset_index(drop=True)
    )


def complete_patient_matrix(aggregated: pd.DataFrame, feature: str) -> pd.DataFrame:
    pivot = aggregated.pivot(index="patient_id", columns="reconstruction_setting_label", values=feature)
    for setting in MAIN_RECONSTRUCTION_SETTINGS:
        if setting not in pivot.columns:
            pivot[setting] = np.nan
    return pivot[MAIN_RECONSTRUCTION_SETTINGS].dropna()


def partial_eta_squared(matrix: np.ndarray) -> float:
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
        return math.nan
    grand = float(np.mean(matrix))
    subject_means = np.mean(matrix, axis=1)
    setting_means = np.mean(matrix, axis=0)
    ss_total = float(np.sum((matrix - grand) ** 2))
    ss_subject = float(matrix.shape[1] * np.sum((subject_means - grand) ** 2))
    ss_setting = float(matrix.shape[0] * np.sum((setting_means - grand) ** 2))
    ss_error = max(0.0, ss_total - ss_subject - ss_setting)
    denominator = ss_setting + ss_error
    return ss_setting / denominator if denominator > 0 else math.nan


def feature_effect_table(aggregated: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in features:
        pivot = complete_patient_matrix(aggregated, feature)
        values = pivot.to_numpy(dtype=float)
        if len(pivot) < 3:
            statistic = p_value = kendalls_w = eta2 = math.nan
        else:
            result = friedmanchisquare(*[values[:, idx] for idx in range(values.shape[1])])
            statistic = float(result.statistic)
            p_value = float(result.pvalue)
            kendalls_w = statistic / (len(pivot) * (len(MAIN_RECONSTRUCTION_SETTINGS) - 1))
            eta2 = partial_eta_squared(values)
        rows.append(
            {
                "feature_name": feature,
                "feature_class": feature_class_from_name(feature),
                "n_complete_patients": len(pivot),
                "friedman_chi_square": statistic,
                "p_value": p_value,
                "kendalls_w": kendalls_w,
                "partial_eta_squared_setting": eta2,
            }
        )
    table = pd.DataFrame(rows)
    table["p_value_fdr_bh"] = benjamini_hochberg(table["p_value"].tolist())
    table["significant_fdr_0_05"] = table["p_value_fdr_bh"] < 0.05
    return table.sort_values(["partial_eta_squared_setting", "feature_name"], ascending=[False, True]).reset_index(drop=True)


def ranking_stability_tables(aggregated: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    complete_patients = (
        aggregated.groupby("patient_id")["reconstruction_setting_label"]
        .nunique()
        .loc[lambda values: values == len(MAIN_RECONSTRUCTION_SETTINGS)]
        .index
    )
    complete = aggregated[aggregated["patient_id"].isin(complete_patients)].copy()
    pairwise_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for feature in features:
        pivot = complete.pivot(index="patient_id", columns="reconstruction_setting_label", values=feature)[
            MAIN_RECONSTRUCTION_SETTINGS
        ]
        feature_rows = []
        for setting_a, setting_b in combinations(MAIN_RECONSTRUCTION_SETTINGS, 2):
            thickness_a, kernel_a = setting_a.rsplit("_", 1)
            thickness_b, kernel_b = setting_b.rsplit("_", 1)
            contrast_type = "kernel_only" if thickness_a == thickness_b else ("thickness_only" if kernel_a == kernel_b else "both")
            rho = float(spearmanr(pivot[setting_a], pivot[setting_b]).statistic)
            high_a = pivot[setting_a] >= pivot[setting_a].quantile(0.75)
            high_b = pivot[setting_b] >= pivot[setting_b].quantile(0.75)
            reclassification = float((high_a != high_b).mean())
            union = int((high_a | high_b).sum())
            jaccard = float((high_a & high_b).sum() / union) if union else math.nan
            row = {
                "feature_name": feature,
                "feature_class": feature_class_from_name(feature),
                "setting_a": setting_a,
                "setting_b": setting_b,
                "contrast_type": contrast_type,
                "n_complete_patients": len(pivot),
                "spearman_rho": rho,
                "top_quartile_reclassification_rate": reclassification,
                "top_quartile_jaccard": jaccard,
            }
            feature_rows.append(row)
            pairwise_rows.append(row)
        feature_frame = pd.DataFrame(feature_rows)
        summary_rows.append(
            {
                "feature_name": feature,
                "feature_class": feature_class_from_name(feature),
                "n_complete_patients": len(pivot),
                "setting_pair_count": len(feature_frame),
                "minimum_pairwise_spearman_rho": float(feature_frame["spearman_rho"].min()),
                "median_pairwise_spearman_rho": float(feature_frame["spearman_rho"].median()),
                "maximum_top_quartile_reclassification_rate": float(feature_frame["top_quartile_reclassification_rate"].max()),
                "median_top_quartile_reclassification_rate": float(feature_frame["top_quartile_reclassification_rate"].median()),
                "minimum_top_quartile_jaccard": float(feature_frame["top_quartile_jaccard"].min()),
                "median_top_quartile_jaccard": float(feature_frame["top_quartile_jaccard"].median()),
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(pairwise_rows)


def model_pipeline() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=5_000, random_state=RANDOM_SEED),
    )


def bootstrap_metric_ci(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, metric, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    values = []
    for _ in range(N_BOOTSTRAP):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled])
        values.append(float(metric(y_true[indices], y_pred[indices])))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def grouped_five_fold_accuracy(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> float:
    pred = cross_val_predict(
        model_pipeline(),
        X,
        y,
        groups=groups,
        cv=GroupKFold(n_splits=5),
        n_jobs=1,
        method="predict",
    )
    return float(balanced_accuracy_score(y, pred))


def permute_labels_within_patient(y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shuffled = y.copy()
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        shuffled[indices] = rng.permutation(shuffled[indices])
    return shuffled


def grouped_permutation_test(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed_offset: int) -> tuple[float, float, float]:
    observed = grouped_five_fold_accuracy(X, y, groups)

    def one_permutation(index: int) -> float:
        shuffled = permute_labels_within_patient(y, groups, RANDOM_SEED + seed_offset + index)
        return grouped_five_fold_accuracy(X, shuffled, groups)

    null = np.asarray(
        Parallel(n_jobs=-1, verbose=0)(delayed(one_permutation)(index) for index in range(N_PERMUTATIONS)),
        dtype=float,
    )
    p_value = (1.0 + float(np.sum(null >= observed))) / (N_PERMUTATIONS + 1.0)
    return observed, p_value, float(np.quantile(null, 0.95))


def evaluate_model(
    aggregated: pd.DataFrame,
    feature_columns: list[str],
    target_name: str,
    target: pd.Series,
    run_permutation: bool,
    seed_offset: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    X = aggregated[feature_columns]
    y = target.astype(str).to_numpy()
    groups = aggregated["patient_id"].astype(str).to_numpy()
    labels = sorted(np.unique(y).tolist())
    pred = cross_val_predict(
        model_pipeline(),
        X,
        y,
        groups=groups,
        cv=LeaveOneGroupOut(),
        n_jobs=-1,
        method="predict",
    )
    balanced = float(balanced_accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    balanced_ci = bootstrap_metric_ci(y, pred, groups, balanced_accuracy_score, RANDOM_SEED + seed_offset)
    macro_f1_ci = bootstrap_metric_ci(
        y,
        pred,
        groups,
        lambda true, predicted: f1_score(true, predicted, average="macro"),
        RANDOM_SEED + 10_000 + seed_offset,
    )
    permutation_accuracy = permutation_p = null_95 = math.nan
    if run_permutation:
        permutation_accuracy, permutation_p, null_95 = grouped_permutation_test(X, y, groups, seed_offset * 1_000)
    result = {
        "model_name": target_name,
        "target_classes": len(labels),
        "feature_count": len(feature_columns),
        "patients": len(np.unique(groups)),
        "patient_setting_rows": len(aggregated),
        "cross_validation": "leave-one-patient-out",
        "balanced_accuracy": balanced,
        "balanced_accuracy_ci_low": balanced_ci[0],
        "balanced_accuracy_ci_high": balanced_ci[1],
        "macro_f1": macro_f1,
        "macro_f1_ci_low": macro_f1_ci[0],
        "macro_f1_ci_high": macro_f1_ci[1],
        "chance_balanced_accuracy": 1.0 / len(labels),
        "grouped_5fold_balanced_accuracy": permutation_accuracy,
        "within_patient_permutation_p_value": permutation_p,
        "permutation_null_95th_percentile": null_95,
    }
    prediction_table = pd.DataFrame(
        {
            "patient_id": groups,
            "true_label": y,
            "predicted_label": pred,
            "model_name": target_name,
        }
    )
    return result, prediction_table


def run_models(aggregated: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_specs: list[tuple[str, list[str], pd.Series, bool]] = [
        ("six_settings_all_features", features, aggregated["reconstruction_setting_label"], True),
        (
            "six_settings_nonshape_features",
            [feature for feature in features if "_shape_" not in feature],
            aggregated["reconstruction_setting_label"],
            True,
        ),
        (
            "kernel_all_features",
            features,
            aggregated["reconstruction_setting_label"].str.rsplit("_", n=1).str[-1],
            True,
        ),
        (
            "slice_thickness_all_features",
            features,
            aggregated["reconstruction_setting_label"].str.rsplit("_", n=1).str[0],
            True,
        ),
    ]
    for feature_class in FEATURE_CLASS_ORDER:
        class_features = [feature for feature in features if feature.startswith(f"original_{feature_class}_")]
        model_specs.append(
            (
                f"six_settings_{feature_class}_only",
                class_features,
                aggregated["reconstruction_setting_label"],
                False,
            )
        )

    results = []
    predictions = []
    for index, (name, columns, target, run_permutation) in enumerate(model_specs, start=1):
        result, prediction_table = evaluate_model(
            aggregated,
            columns,
            name,
            target,
            run_permutation,
            seed_offset=index,
        )
        results.append(result)
        predictions.append(prediction_table)
    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True)


def coefficient_table(aggregated: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = aggregated[features]
    y = aggregated["reconstruction_setting_label"].astype(str)
    pipeline = model_pipeline()
    pipeline.fit(X, y)
    classifier = pipeline.named_steps["logisticregression"]
    coefficients = np.asarray(classifier.coef_, dtype=float)
    rows = []
    for feature_index, feature in enumerate(features):
        per_class = np.abs(coefficients[:, feature_index])
        top_index = int(np.argmax(per_class))
        rows.append(
            {
                "feature_name": feature,
                "feature_class": feature_class_from_name(feature),
                "maximum_absolute_standardized_coefficient": float(per_class[top_index]),
                "associated_setting": str(classifier.classes_[top_index]),
            }
        )
    return pd.DataFrame(rows).sort_values("maximum_absolute_standardized_coefficient", ascending=False).reset_index(drop=True)


def plot_model_performance(model_results: pd.DataFrame) -> None:
    names = [
        "six_settings_all_features",
        "six_settings_nonshape_features",
        "slice_thickness_all_features",
        "kernel_all_features",
    ]
    labels = [
        "Six settings, all features",
        "Six settings, non-shape",
        "Slice thickness",
        "Kernel",
    ]
    sub = model_results.set_index("model_name").loc[names].reset_index()
    y = np.arange(len(sub))[::-1]
    values = sub["balanced_accuracy"].to_numpy()
    low = values - sub["balanced_accuracy_ci_low"].to_numpy()
    high = sub["balanced_accuracy_ci_high"].to_numpy() - values
    chances = sub["chance_balanced_accuracy"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    for row, (position, value, lo, hi, chance) in enumerate(zip(y, values, low, high, chances)):
        color = "#0072B2" if row < 2 else "#D55E00"
        ax.errorbar(value, position, xerr=[[lo], [hi]], fmt="o", color=color, ecolor=color, capsize=2.5, lw=1.2, ms=5)
        ax.plot([chance, chance], [position - 0.28, position + 0.28], color="#777777", lw=1.2, ls="--")
        p_value = sub.loc[row, "within_patient_permutation_p_value"]
        p_text = f"P={p_value:.3f}" if pd.notna(p_value) else ""
        ax.text(min(0.99, value + hi + 0.025), position, f"{value:.2f}  {p_text}", va="center", fontsize=7)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("Patient-independent balanced accuracy")
    ax.set_title("Radiomics features retain a patient-independent reconstruction fingerprint", loc="left", fontweight="bold", fontsize=9)
    ax.grid(axis="x", color="#E6E6E6", lw=0.6)
    ax.text(0.0, -0.29, "Dots: leave-one-patient-out estimates; bars: patient-bootstrap 95% CIs; dashes: class-balanced chance.", transform=ax.transAxes, fontsize=6.5)
    fig.subplots_adjust(left=0.28, right=0.96, top=0.84, bottom=0.25)
    save_figure(fig, FIGURES / "figure_ejr_model_performance")
    plt.close(fig)


def plot_six_setting_confusion(predictions: pd.DataFrame) -> None:
    sub = predictions[predictions["model_name"] == "six_settings_all_features"]
    labels = MAIN_RECONSTRUCTION_SETTINGS
    matrix = confusion_matrix(sub["true_label"], sub["predicted_label"], labels=labels, normalize="true")
    display_labels = [label.replace("mm_", " mm\n") for label in labels]
    fig, ax = plt.subplots(figsize=(5.9, 4.9))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="equal")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            ax.text(col, row, f"{value * 100:.0f}%", ha="center", va="center", color="white" if value > 0.55 else "#222222", fontsize=7)
    ax.set_xticks(range(len(labels)), display_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), display_labels)
    ax.set_xlabel("Predicted reconstruction setting")
    ax.set_ylabel("Observed reconstruction setting")
    ax.set_title("Six-setting classification errors mainly remain within kernel families", loc="left", fontweight="bold", fontsize=9)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Row-normalized proportion")
    fig.subplots_adjust(left=0.19, right=0.88, top=0.88, bottom=0.23)
    save_figure(fig, FIGURES / "figure_ejr_six_setting_confusion")
    plt.close(fig)


def plot_feature_effects(effect_table: pd.DataFrame) -> None:
    plot_data = effect_table.copy()
    plot_data["minus_log10_q"] = -np.log10(np.clip(plot_data["p_value_fdr_bh"].astype(float), 1e-300, 1.0))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for feature_class in FEATURE_CLASS_ORDER:
        group = plot_data[plot_data["feature_class"] == feature_class]
        ax.scatter(
            group["partial_eta_squared_setting"],
            group["minus_log10_q"],
            s=24,
            color=FEATURE_CLASS_COLORS[feature_class],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.35,
            label=feature_class.upper(),
        )
    ax.axhline(-math.log10(0.05), color="#777777", lw=1, ls="--")
    ax.set_xlabel("Reconstruction-setting partial $\eta^2$ after patient adjustment")
    ax.set_ylabel("$-\log_{10}$(FDR-adjusted P value)")
    ax.set_title("Reconstruction setting explains substantial within-patient feature variation", loc="left", fontweight="bold", fontsize=9)
    ax.grid(color="#E8E8E8", lw=0.55)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.25)
    save_figure(fig, FIGURES / "figure_ejr_feature_effects")
    plt.close(fig)


def plot_ranking_stability(ranking_table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for feature_class in FEATURE_CLASS_ORDER:
        group = ranking_table[ranking_table["feature_class"] == feature_class]
        ax.scatter(
            group["minimum_pairwise_spearman_rho"],
            group["maximum_top_quartile_reclassification_rate"] * 100.0,
            s=25,
            color=FEATURE_CLASS_COLORS[feature_class],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.35,
            label=feature_class.upper(),
        )
    ax.axvline(0.75, color="#777777", lw=1, ls="--")
    ax.axhline(20.0, color="#777777", lw=1, ls="--")
    ax.set_xlim(-0.38, 1.0)
    ax.set_ylim(0, 60)
    ax.set_xlabel(r"Minimum patient-ranking agreement across 15 setting pairs (Spearman $\rho$)")
    ax.set_ylabel("Maximum top-quartile reclassification rate (%)")
    ax.set_title("Reconstruction changes can reorder patients and alter feature-based strata", loc="left", fontweight="bold", fontsize=9)
    ax.grid(color="#E8E8E8", lw=0.55)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.25)
    save_figure(fig, FIGURES / "figure_ejr_ranking_stability")
    plt.close(fig)


def main() -> int:
    for directory in [TABLES, FIGURES, LOGS]:
        directory.mkdir(parents=True, exist_ok=True)
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing analysis matrix: {INPUT}")

    configure_matplotlib()
    df = pd.read_csv(INPUT)
    features = original_feature_columns(list(df.columns))
    if len(features) != 107:
        raise ValueError(f"Expected 107 original features, found {len(features)}")
    aggregated = aggregate_patient_setting(df, features)
    aggregated.to_csv(TABLES / "patient_setting_median_features.csv", index=False)

    effects = feature_effect_table(aggregated, features)
    effects.to_csv(TABLES / "feature_reconstruction_effects.csv", index=False)

    ranking_summary, ranking_pairwise = ranking_stability_tables(aggregated, features)
    ranking_summary.to_csv(TABLES / "feature_ranking_stability.csv", index=False)
    ranking_pairwise.to_csv(TABLES / "pairwise_feature_ranking_stability.csv", index=False)

    model_results, predictions = run_models(aggregated, features)
    model_results.to_csv(TABLES / "reconstruction_fingerprint_model_performance.csv", index=False)
    predictions.to_csv(TABLES / "reconstruction_fingerprint_predictions.csv", index=False)

    coefficients = coefficient_table(aggregated, features)
    coefficients.to_csv(TABLES / "reconstruction_fingerprint_feature_coefficients.csv", index=False)

    plot_model_performance(model_results)
    plot_six_setting_confusion(predictions)
    plot_feature_effects(effects)
    plot_ranking_stability(ranking_summary)

    complete_patient_count = int(
        aggregated.groupby("patient_id")["reconstruction_setting_label"].nunique().eq(len(MAIN_RECONSTRUCTION_SETTINGS)).sum()
    )
    summary = {
        "source_image_mask_pairs": int(len(df)),
        "patients": int(df["patient_id"].nunique()),
        "patient_setting_median_rows": int(len(aggregated)),
        "complete_six_setting_patients": complete_patient_count,
        "original_features": len(features),
        "features_significant_after_bh": int(effects["significant_fdr_0_05"].sum()),
        "median_partial_eta_squared_setting": float(effects["partial_eta_squared_setting"].median()),
        "features_with_minimum_pairwise_spearman_below_0_75": int(
            (ranking_summary["minimum_pairwise_spearman_rho"] < 0.75).sum()
        ),
        "features_with_maximum_top_quartile_reclassification_above_20_percent": int(
            (ranking_summary["maximum_top_quartile_reclassification_rate"] > 0.20).sum()
        ),
        "median_feature_maximum_top_quartile_reclassification_rate": float(
            ranking_summary["maximum_top_quartile_reclassification_rate"].median()
        ),
        "model_results": model_results.set_index("model_name").loc[
            [
                "six_settings_all_features",
                "six_settings_nonshape_features",
                "kernel_all_features",
                "slice_thickness_all_features",
            ],
            [
                "balanced_accuracy",
                "balanced_accuracy_ci_low",
                "balanced_accuracy_ci_high",
                "macro_f1",
                "within_patient_permutation_p_value",
            ],
        ].to_dict(orient="index"),
    }
    (LOGS / "ejr_reconstruction_fingerprint_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
