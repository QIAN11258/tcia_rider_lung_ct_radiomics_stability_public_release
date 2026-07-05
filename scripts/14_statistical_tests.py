#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import math

import numpy as np

from audit_utils import LOGS, TABLES, ensure_project_dirs, setup_file_logger
from step1_utils import MAIN_RECONSTRUCTION_SETTINGS, benjamini_hochberg, feature_class_from_name, format_float, original_feature_columns


SETTING_FIELDS = [
    "feature_name",
    "feature_class",
    "test_type",
    "comparison",
    "n_complete_subjects",
    "statistic",
    "p_value",
    "p_value_fdr_bh",
    "effect_summary",
    "na_reason",
]
SLICE_LABELS = ["1.25mm", "2.5mm", "5mm"]
KERNEL_LABELS = ["lung", "standard"]
PATIENT_SETTING_MEDIAN_COMPARISON = "patient_setting_median_all_6_reconstruction_settings"


def require_modules():
    missing = [module for module in ["pandas", "scipy"] if importlib.util.find_spec(module) is None]
    if missing:
        raise ImportError("Missing required modules: " + ", ".join(missing))
    import pandas as pd
    from scipy.stats import friedmanchisquare, wilcoxon

    return pd, friedmanchisquare, wilcoxon


def empty_outputs(pd, reason: str) -> None:
    frame = pd.DataFrame([{field: "" for field in SETTING_FIELDS} | {"na_reason": reason}])
    frame.to_csv(TABLES / "statistical_tests_setting_friedman.csv", index=False)
    frame.to_csv(TABLES / "statistical_tests_slice_thickness_friedman.csv", index=False)
    frame.to_csv(TABLES / "statistical_tests_kernel_wilcoxon.csv", index=False)
    frame.to_csv(TABLES / "statistical_tests_patient_setting_median_friedman.csv", index=False)


def add_fdr(pd, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    adjusted = benjamini_hochberg([row.get("p_value", "") for row in rows])
    for row, value in zip(rows, adjusted):
        row["p_value_fdr_bh"] = format_float(value)
    return rows


def complete_pivot(pd, df, feature: str, subject_cols: list[str], factor_col: str, factor_levels: list[str]):
    sub = df[subject_cols + [factor_col, feature]].copy()
    sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
    sub = sub.dropna(subset=[feature])
    grouped = sub.groupby(subject_cols + [factor_col], dropna=False)[feature].mean().reset_index()
    pivot = grouped.pivot_table(index=subject_cols, columns=factor_col, values=feature, aggfunc="mean")
    for level in factor_levels:
        if level not in pivot.columns:
            pivot[level] = np.nan
    return pivot[factor_levels].dropna()


def patient_setting_median_pivot(pd, df, feature: str):
    sub = df[["patient_id", "reconstruction_setting_label", feature]].copy()
    sub = sub[sub["reconstruction_setting_label"].isin(MAIN_RECONSTRUCTION_SETTINGS)]
    sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
    sub = sub.dropna(subset=[feature])
    grouped = sub.groupby(["patient_id", "reconstruction_setting_label"], dropna=False)[feature].median().reset_index()
    pivot = grouped.pivot_table(index=["patient_id"], columns="reconstruction_setting_label", values=feature, aggfunc="median")
    for level in MAIN_RECONSTRUCTION_SETTINGS:
        if level not in pivot.columns:
            pivot[level] = np.nan
    return pivot[MAIN_RECONSTRUCTION_SETTINGS].dropna()


def patient_setting_median_friedman_row(pd, friedmanchisquare, df, feature: str) -> dict[str, str]:
    pivot = patient_setting_median_pivot(pd, df, feature)
    base = {
        "feature_name": feature,
        "feature_class": feature_class_from_name(feature),
        "test_type": "Friedman sensitivity",
        "comparison": PATIENT_SETTING_MEDIAN_COMPARISON,
        "n_complete_subjects": str(len(pivot)),
        "statistic": "",
        "p_value": "",
        "p_value_fdr_bh": "",
        "effect_summary": "",
        "na_reason": "",
    }
    if len(pivot) < 3:
        base["na_reason"] = "INSUFFICIENT_COMPLETE_SUBJECTS"
        return base
    try:
        result = friedmanchisquare(*[pivot[level].to_numpy(dtype=float) for level in MAIN_RECONSTRUCTION_SETTINGS])
        medians = {level: float(np.median(pivot[level])) for level in MAIN_RECONSTRUCTION_SETTINGS}
        spread = max(medians.values()) - min(medians.values()) if medians else math.nan
        base.update(
            {
                "statistic": format_float(result.statistic),
                "p_value": format_float(result.pvalue),
                "effect_summary": f"median_range={format_float(spread)}",
            }
        )
    except Exception as exc:
        base["na_reason"] = f"{type(exc).__name__}: {exc}"
    return base


def friedman_row(pd, friedmanchisquare, df, feature: str, subject_cols: list[str], factor_col: str, factor_levels: list[str], comparison: str) -> dict[str, str]:
    pivot = complete_pivot(pd, df, feature, subject_cols, factor_col, factor_levels)
    base = {
        "feature_name": feature,
        "feature_class": feature_class_from_name(feature),
        "test_type": "Friedman",
        "comparison": comparison,
        "n_complete_subjects": str(len(pivot)),
        "statistic": "",
        "p_value": "",
        "p_value_fdr_bh": "",
        "effect_summary": "",
        "na_reason": "",
    }
    if len(pivot) < 3:
        base["na_reason"] = "INSUFFICIENT_COMPLETE_SUBJECTS"
        return base
    try:
        result = friedmanchisquare(*[pivot[level].to_numpy(dtype=float) for level in factor_levels])
        medians = {level: float(np.median(pivot[level])) for level in factor_levels}
        spread = max(medians.values()) - min(medians.values()) if medians else math.nan
        base.update(
            {
                "statistic": format_float(result.statistic),
                "p_value": format_float(result.pvalue),
                "effect_summary": f"median_range={format_float(spread)}",
            }
        )
    except Exception as exc:
        base["na_reason"] = f"{type(exc).__name__}: {exc}"
    return base


def wilcoxon_row(pd, wilcoxon, df, feature: str, subject_cols: list[str], factor_col: str, comparison: str) -> dict[str, str]:
    pivot = complete_pivot(pd, df, feature, subject_cols, factor_col, KERNEL_LABELS)
    base = {
        "feature_name": feature,
        "feature_class": feature_class_from_name(feature),
        "test_type": "Wilcoxon signed-rank",
        "comparison": comparison,
        "n_complete_subjects": str(len(pivot)),
        "statistic": "",
        "p_value": "",
        "p_value_fdr_bh": "",
        "effect_summary": "",
        "na_reason": "",
    }
    if len(pivot) < 3:
        base["na_reason"] = "INSUFFICIENT_COMPLETE_SUBJECTS"
        return base
    difference = pivot["lung"].to_numpy(dtype=float) - pivot["standard"].to_numpy(dtype=float)
    if np.allclose(difference, 0.0):
        base["na_reason"] = "ZERO_DIFFERENCES"
        return base
    try:
        result = wilcoxon(pivot["lung"], pivot["standard"], zero_method="wilcox", alternative="two-sided")
        base.update(
            {
                "statistic": format_float(result.statistic),
                "p_value": format_float(result.pvalue),
                "effect_summary": f"median_lung_minus_standard={format_float(np.median(difference))}",
            }
        )
    except Exception as exc:
        base["na_reason"] = f"{type(exc).__name__}: {exc}"
    return base


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("statistical_tests", LOGS / "statistical_tests.txt")
    logger.info("# Reconstruction Setting Statistical Tests")
    try:
        pd, friedmanchisquare, wilcoxon = require_modules()
    except ImportError as exc:
        logger.info("BLOCKED: %s", exc)
        try:
            import pandas as pd

            empty_outputs(pd, str(exc))
        except Exception:
            pass
        return 0

    path = TABLES / "radiomics_analysis_wide.csv"
    if not path.exists():
        reason = "radiomics_analysis_wide.csv not found"
        logger.info("BLOCKED: %s", reason)
        empty_outputs(pd, reason)
        return 0
    df = pd.read_csv(path)
    feature_cols = original_feature_columns(list(df.columns))
    if df.empty or not feature_cols:
        reason = "No feature rows available"
        logger.info("BLOCKED: %s", reason)
        empty_outputs(pd, reason)
        return 0

    sensitivity_rows = [
        patient_setting_median_friedman_row(pd, friedmanchisquare, df, feature)
        for feature in feature_cols
    ]
    sensitivity_rows = add_fdr(pd, sensitivity_rows)
    pd.DataFrame(sensitivity_rows, columns=SETTING_FIELDS).to_csv(
        TABLES / "statistical_tests_patient_setting_median_friedman.csv", index=False
    )

    reliable = df[df["scan_label"].isin(["test", "retest"])].copy()
    reliable["subject_scan_id"] = reliable["patient_id"].astype(str) + "__" + reliable["scan_label"].astype(str)
    if reliable.empty:
        reason = "No reliable test/retest feature rows available"
        logger.info("BLOCKED: %s", reason)
        frame = pd.DataFrame([{field: "" for field in SETTING_FIELDS} | {"na_reason": reason}])
        frame.to_csv(TABLES / "statistical_tests_setting_friedman.csv", index=False)
        frame.to_csv(TABLES / "statistical_tests_slice_thickness_friedman.csv", index=False)
        frame.to_csv(TABLES / "statistical_tests_kernel_wilcoxon.csv", index=False)
        return 0

    setting_rows = [
        friedman_row(
            pd,
            friedmanchisquare,
            reliable[reliable["reconstruction_setting_label"].isin(MAIN_RECONSTRUCTION_SETTINGS)],
            feature,
            ["subject_scan_id"],
            "reconstruction_setting_label",
            MAIN_RECONSTRUCTION_SETTINGS,
            "all_6_reconstruction_settings",
        )
        for feature in feature_cols
    ]
    setting_rows = add_fdr(pd, setting_rows)
    pd.DataFrame(setting_rows, columns=SETTING_FIELDS).to_csv(TABLES / "statistical_tests_setting_friedman.csv", index=False)

    slice_rows = []
    for kernel in KERNEL_LABELS:
        sub = reliable[reliable["kernel_label"] == kernel].copy()
        sub["subject_scan_kernel_id"] = sub["patient_id"].astype(str) + "__" + sub["scan_label"].astype(str) + "__" + kernel
        for feature in feature_cols:
            slice_rows.append(
                friedman_row(
                    pd,
                    friedmanchisquare,
                    sub[sub["slice_thickness_label"].isin(SLICE_LABELS)],
                    feature,
                    ["subject_scan_kernel_id"],
                    "slice_thickness_label",
                    SLICE_LABELS,
                    f"slice_thickness_within_{kernel}_kernel",
                )
            )
    slice_rows = add_fdr(pd, slice_rows)
    pd.DataFrame(slice_rows, columns=SETTING_FIELDS).to_csv(TABLES / "statistical_tests_slice_thickness_friedman.csv", index=False)

    kernel_rows = []
    for slice_label in SLICE_LABELS:
        sub = reliable[reliable["slice_thickness_label"] == slice_label].copy()
        sub["subject_scan_slice_id"] = sub["patient_id"].astype(str) + "__" + sub["scan_label"].astype(str) + "__" + slice_label
        for feature in feature_cols:
            kernel_rows.append(
                wilcoxon_row(
                    pd,
                    wilcoxon,
                    sub[sub["kernel_label"].isin(KERNEL_LABELS)],
                    feature,
                    ["subject_scan_slice_id"],
                    "kernel_label",
                    f"lung_vs_standard_within_{slice_label}",
                )
            )
    kernel_rows = add_fdr(pd, kernel_rows)
    pd.DataFrame(kernel_rows, columns=SETTING_FIELDS).to_csv(TABLES / "statistical_tests_kernel_wilcoxon.csv", index=False)

    logger.info("Setting Friedman tests: %s", len(setting_rows))
    logger.info("Slice-thickness Friedman tests: %s", len(slice_rows))
    logger.info("Kernel Wilcoxon tests: %s", len(kernel_rows))
    logger.info("Patient-setting median sensitivity Friedman tests: %s", len(sensitivity_rows))
    print(f"Wrote {TABLES / 'statistical_tests_setting_friedman.csv'}")
    print(f"Wrote {TABLES / 'statistical_tests_slice_thickness_friedman.csv'}")
    print(f"Wrote {TABLES / 'statistical_tests_kernel_wilcoxon.csv'}")
    print(f"Wrote {TABLES / 'statistical_tests_patient_setting_median_friedman.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
