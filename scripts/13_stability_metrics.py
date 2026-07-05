#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np

from audit_utils import LOGS, TABLES, ensure_project_dirs, setup_file_logger
from step1_utils import (
    ICC_MODEL_LABEL,
    MAIN_RECONSTRUCTION_SETTINGS,
    classify_stability,
    coefficient_of_variation_percent,
    concordance_correlation_coefficient,
    feature_class_from_name,
    format_float,
    icc_two_way_mixed_absolute_agreement,
    median_absolute_percent_difference,
    original_feature_columns,
    spearman_correlation,
)


METRIC_FIELDS = [
    "feature_name",
    "feature_class",
    "group_type",
    "group_value",
    "n_paired_subjects",
    "icc",
    "icc_model",
    "icc_na_reason",
    "cv_percent",
    "cv_na_reason",
    "spearman_rho",
    "spearman_na_reason",
    "ccc",
    "ccc_na_reason",
    "median_absolute_percent_difference",
    "mapd_na_reason",
    "stability_category",
]


def require_pandas():
    if importlib.util.find_spec("pandas") is None:
        raise ImportError("pandas is required to compute stability metrics")
    import pandas as pd

    return pd


def paired_frame(pd, df, feature: str, subject_columns: list[str]):
    cols = subject_columns + ["scan_label", feature]
    sub = df.loc[df["scan_label"].isin(["test", "retest"]), cols].copy()
    sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
    sub = sub.dropna(subset=[feature])
    if sub.empty:
        return pd.DataFrame(columns=["test", "retest"])
    grouped = sub.groupby(subject_columns + ["scan_label"], dropna=False)[feature].mean().reset_index()
    pivot = grouped.pivot_table(index=subject_columns, columns="scan_label", values=feature, aggfunc="mean")
    if "test" not in pivot.columns or "retest" not in pivot.columns:
        return pd.DataFrame(columns=["test", "retest"])
    return pivot[["test", "retest"]].dropna()


def metric_row(pd, df, feature: str, group_type: str, group_value: str, subject_columns: list[str]) -> dict[str, str]:
    pivot = paired_frame(pd, df, feature, subject_columns)
    n_subjects = len(pivot)
    feature_class = feature_class_from_name(feature)
    if n_subjects < 2:
        return {
            "feature_name": feature,
            "feature_class": feature_class,
            "group_type": group_type,
            "group_value": group_value,
            "n_paired_subjects": str(n_subjects),
            "icc": "",
            "icc_model": ICC_MODEL_LABEL,
            "icc_na_reason": "INSUFFICIENT_PAIRED_SUBJECTS",
            "cv_percent": "",
            "cv_na_reason": "INSUFFICIENT_PAIRED_SUBJECTS",
            "spearman_rho": "",
            "spearman_na_reason": "INSUFFICIENT_PAIRED_SUBJECTS",
            "ccc": "",
            "ccc_na_reason": "INSUFFICIENT_PAIRED_SUBJECTS",
            "median_absolute_percent_difference": "",
            "mapd_na_reason": "INSUFFICIENT_PAIRED_SUBJECTS",
            "stability_category": "not evaluable",
        }
    matrix = pivot[["test", "retest"]].to_numpy(dtype=float)
    icc, icc_reason = icc_two_way_mixed_absolute_agreement(matrix)
    cv, cv_reason = coefficient_of_variation_percent(matrix.ravel())
    spearman, spearman_reason = spearman_correlation(pivot["test"], pivot["retest"])
    ccc, ccc_reason = concordance_correlation_coefficient(pivot["test"], pivot["retest"])
    mapd, mapd_reason = median_absolute_percent_difference(pivot["test"], pivot["retest"])
    return {
        "feature_name": feature,
        "feature_class": feature_class,
        "group_type": group_type,
        "group_value": group_value,
        "n_paired_subjects": str(n_subjects),
        "icc": format_float(icc),
        "icc_model": ICC_MODEL_LABEL,
        "icc_na_reason": icc_reason,
        "cv_percent": format_float(cv),
        "cv_na_reason": cv_reason,
        "spearman_rho": format_float(spearman),
        "spearman_na_reason": spearman_reason,
        "ccc": format_float(ccc),
        "ccc_na_reason": ccc_reason,
        "median_absolute_percent_difference": format_float(mapd),
        "mapd_na_reason": mapd_reason,
        "stability_category": classify_stability(icc, cv),
    }


def class_summary_rows(pd, overall) -> list[dict[str, Any]]:
    rows = []
    for feature_class, group in overall.groupby("feature_class", dropna=False):
        evaluable = group[group["stability_category"] != "not evaluable"].copy()
        stable_count = int(group["stability_category"].isin(["stable", "highly stable"]).sum())
        highly_count = int((group["stability_category"] == "highly stable").sum())
        unstable_count = int((group["stability_category"] == "unstable").sum())
        row = {
            "feature_class": feature_class,
            "feature_count": len(group),
            "evaluable_feature_count": len(evaluable),
            "highly_stable_count": highly_count,
            "stable_or_highly_stable_count": stable_count,
            "unstable_count": unstable_count,
            "not_evaluable_count": int((group["stability_category"] == "not evaluable").sum()),
            "stable_or_highly_stable_percent": stable_count / len(group) * 100.0 if len(group) else math.nan,
            "unstable_percent": unstable_count / len(group) * 100.0 if len(group) else math.nan,
            "median_icc": pd.to_numeric(evaluable["icc"], errors="coerce").median(),
            "q1_icc": pd.to_numeric(evaluable["icc"], errors="coerce").quantile(0.25),
            "q3_icc": pd.to_numeric(evaluable["icc"], errors="coerce").quantile(0.75),
            "median_cv_percent": pd.to_numeric(evaluable["cv_percent"], errors="coerce").median(),
        }
        rows.append(row)
    return rows


def stable_and_unstable_sets(pd, overall, by_setting):
    setting_counts = by_setting.loc[by_setting["group_value"].isin(MAIN_RECONSTRUCTION_SETTINGS)].copy()
    stable_rows = []
    unstable_rows = []
    for _, row in overall.iterrows():
        feature = row["feature_name"]
        feature_settings = setting_counts[setting_counts["feature_name"] == feature]
        stable_in_all_settings = (
            len(feature_settings) == len(MAIN_RECONSTRUCTION_SETTINGS)
            and feature_settings["stability_category"].isin(["stable", "highly stable"]).all()
        )
        any_unstable_setting = bool((feature_settings["stability_category"] == "unstable").any())
        base = row.to_dict()
        base["all_six_settings_evaluable"] = "YES" if len(feature_settings) == len(MAIN_RECONSTRUCTION_SETTINGS) else "NO"
        base["stable_in_all_six_settings"] = "YES" if stable_in_all_settings else "NO"
        if row["stability_category"] in {"stable", "highly stable"} and stable_in_all_settings:
            stable_rows.append(base)
        if row["stability_category"] == "unstable" or any_unstable_setting:
            unstable_rows.append(base)
    output_columns = list(overall.columns) + ["all_six_settings_evaluable", "stable_in_all_six_settings"]
    return pd.DataFrame(stable_rows, columns=output_columns), pd.DataFrame(unstable_rows, columns=output_columns)


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("stability_metrics", LOGS / "stability_metrics.txt")
    logger.info("# Radiomics Stability Metrics")
    try:
        pd = require_pandas()
    except ImportError as exc:
        logger.info("BLOCKED: %s", exc)
        return 0

    path = TABLES / "radiomics_analysis_wide.csv"
    if not path.exists():
        logger.info("BLOCKED: radiomics_analysis_wide.csv not found")
        empty = pd.DataFrame(columns=METRIC_FIELDS)
        empty.to_csv(TABLES / "feature_stability_overall.csv", index=False)
        empty.to_csv(TABLES / "feature_stability_by_setting.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "feature_stability_by_class.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "stable_feature_set.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "unstable_feature_set.csv", index=False)
        return 0

    df = pd.read_csv(path)
    feature_cols = original_feature_columns(list(df.columns))
    if df.empty or not feature_cols:
        logger.info("BLOCKED: no feature rows or original feature columns available")
        empty = pd.DataFrame(columns=METRIC_FIELDS)
        empty.to_csv(TABLES / "feature_stability_overall.csv", index=False)
        empty.to_csv(TABLES / "feature_stability_by_setting.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "feature_stability_by_class.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "stable_feature_set.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "unstable_feature_set.csv", index=False)
        return 0

    df["subject_setting_id"] = df["patient_id"].astype(str) + "__" + df["reconstruction_setting_label"].astype(str)
    overall_rows = [metric_row(pd, df, feature, "overall", "all_settings", ["subject_setting_id"]) for feature in feature_cols]
    overall = pd.DataFrame(overall_rows, columns=METRIC_FIELDS)
    overall.to_csv(TABLES / "feature_stability_overall.csv", index=False)

    setting_rows = []
    for setting in MAIN_RECONSTRUCTION_SETTINGS:
        setting_df = df[df["reconstruction_setting_label"] == setting].copy()
        for feature in feature_cols:
            setting_rows.append(metric_row(pd, setting_df, feature, "reconstruction_setting", setting, ["patient_id"]))
    by_setting = pd.DataFrame(setting_rows, columns=METRIC_FIELDS)
    by_setting.to_csv(TABLES / "feature_stability_by_setting.csv", index=False)

    class_summary = pd.DataFrame(class_summary_rows(pd, overall))
    class_summary.to_csv(TABLES / "feature_stability_by_class.csv", index=False)
    stable_set, unstable_set = stable_and_unstable_sets(pd, overall, by_setting)
    stable_set.to_csv(TABLES / "stable_feature_set.csv", index=False)
    unstable_set.to_csv(TABLES / "unstable_feature_set.csv", index=False)

    logger.info("Feature metrics computed: %s", len(overall))
    logger.info("Setting-level metrics computed: %s", len(by_setting))
    logger.info("Stable in all six settings: %s", len(stable_set))
    logger.info("Unstable features: %s", len(unstable_set))
    print(f"Wrote {TABLES / 'feature_stability_overall.csv'}")
    print(f"Wrote {TABLES / 'feature_stability_by_class.csv'}")
    print(f"Wrote {TABLES / 'feature_stability_by_setting.csv'}")
    print(f"Wrote {TABLES / 'stable_feature_set.csv'}")
    print(f"Wrote {TABLES / 'unstable_feature_set.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
