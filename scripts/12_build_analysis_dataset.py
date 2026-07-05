#!/usr/bin/env python3
from __future__ import annotations

import importlib.util

from audit_utils import LOGS, TABLES, ensure_project_dirs, setup_file_logger
from step1_utils import (
    MAIN_RECONSTRUCTION_SETTINGS,
    feature_class_from_name,
    infer_scan_labels,
    original_feature_columns,
    reconstruction_setting_label,
    standardize_kernel,
    standardize_slice_thickness,
)


METADATA_FIELDS = [
    "pair_id",
    "patient_id",
    "study_uid",
    "ct_series_uid",
    "seg_series_uid",
    "slice_thickness",
    "slice_thickness_label",
    "kernel_raw",
    "kernel_label",
    "study_date",
    "scan_label",
    "scan_label_source",
    "scan_label_na_reason",
    "reconstruction_setting_label",
    "image_path",
    "mask_path",
]


def require_pandas():
    if importlib.util.find_spec("pandas") is None:
        raise ImportError("pandas is required to build the analysis dataset")
    import pandas as pd

    return pd


def write_empty_outputs(pd, reason: str) -> None:
    pd.DataFrame(columns=METADATA_FIELDS + ["feature_name", "feature_class", "feature_value"]).to_csv(
        TABLES / "radiomics_analysis_long.csv", index=False
    )
    pd.DataFrame(columns=METADATA_FIELDS).to_csv(TABLES / "radiomics_analysis_wide.csv", index=False)
    pd.DataFrame([{"summary_type": "blocked", "reason": reason}]).to_csv(
        TABLES / "reconstruction_setting_summary.csv", index=False
    )


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("build_analysis_dataset", LOGS / "build_analysis_dataset.txt")
    logger.info("# Build Radiomics Analysis Dataset")
    try:
        pd = require_pandas()
    except ImportError as exc:
        logger.info("BLOCKED: %s", exc)
        return 0

    features_path = TABLES / "full_pyradiomics_features.csv"
    if not features_path.exists():
        reason = "full_pyradiomics_features.csv not found"
        logger.info("BLOCKED: %s", reason)
        write_empty_outputs(pd, reason)
        return 0
    df = pd.read_csv(features_path)
    if df.empty:
        reason = "full_pyradiomics_features.csv contains no feature rows"
        logger.info("BLOCKED: %s", reason)
        write_empty_outputs(pd, reason)
        return 0

    for column in ["slice_thickness", "kernel_raw"]:
        if column not in df.columns:
            df[column] = ""
    df["slice_thickness_label"] = df["slice_thickness"].apply(standardize_slice_thickness)
    df["kernel_label"] = df["kernel_raw"].apply(standardize_kernel)
    df["reconstruction_setting_label"] = [
        reconstruction_setting_label(slice_label, kernel_label)
        for slice_label, kernel_label in zip(df["slice_thickness_label"], df["kernel_label"])
    ]
    scan_labeled = infer_scan_labels(df.to_dict("records"))
    df = pd.DataFrame(scan_labeled)
    feature_cols = original_feature_columns(list(df.columns))
    for column in feature_cols:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    metadata_cols = [column for column in METADATA_FIELDS if column in df.columns]
    wide = df[metadata_cols + feature_cols].copy()
    wide.to_csv(TABLES / "radiomics_analysis_wide.csv", index=False)

    long = wide.melt(
        id_vars=metadata_cols,
        value_vars=feature_cols,
        var_name="feature_name",
        value_name="feature_value",
    )
    long["feature_class"] = long["feature_name"].apply(feature_class_from_name)
    long = long[metadata_cols + ["feature_name", "feature_class", "feature_value"]]
    long.to_csv(TABLES / "radiomics_analysis_long.csv", index=False)

    patient_rows = []
    complete_count = 0
    for patient_id, patient_df in wide.groupby("patient_id", dropna=False):
        settings = sorted(
            {
                setting
                for setting in patient_df["reconstruction_setting_label"].dropna().astype(str)
                if setting in MAIN_RECONSTRUCTION_SETTINGS
            }
        )
        complete = all(setting in settings for setting in MAIN_RECONSTRUCTION_SETTINGS)
        complete_count += int(complete)
        row = {
            "summary_type": "patient",
            "patient_id": patient_id,
            "pair_count": len(patient_df),
            "covered_settings": ";".join(settings),
            "covered_setting_count": len(settings),
            "has_complete_6_setting_coverage": "YES" if complete else "NO",
            "study_dates": ";".join(sorted({str(value) for value in patient_df["study_date"].dropna() if str(value)})),
            "scan_labels": ";".join(sorted({str(value) for value in patient_df["scan_label"].dropna() if str(value)})),
            "complete_6_setting_patient_count": "",
        }
        for setting in MAIN_RECONSTRUCTION_SETTINGS:
            row[f"has_{setting}"] = "YES" if setting in settings else "NO"
        patient_rows.append(row)

    overall = {
        "summary_type": "overall",
        "patient_id": "ALL_PATIENTS",
        "pair_count": len(wide),
        "covered_settings": ";".join(MAIN_RECONSTRUCTION_SETTINGS),
        "covered_setting_count": len(MAIN_RECONSTRUCTION_SETTINGS),
        "has_complete_6_setting_coverage": "",
        "study_dates": "",
        "scan_labels": "",
        "complete_6_setting_patient_count": complete_count,
    }
    for setting in MAIN_RECONSTRUCTION_SETTINGS:
        overall[f"has_{setting}"] = str(wide.loc[wide["reconstruction_setting_label"] == setting, "patient_id"].nunique())
    pd.DataFrame(patient_rows + [overall]).to_csv(TABLES / "reconstruction_setting_summary.csv", index=False)

    logger.info("Wide rows: %s", len(wide))
    logger.info("Long rows: %s", len(long))
    logger.info("Original feature columns: %s", len(feature_cols))
    logger.info("Complete six-setting patients: %s", complete_count)
    print(f"Wrote {TABLES / 'radiomics_analysis_wide.csv'}")
    print(f"Wrote {TABLES / 'radiomics_analysis_long.csv'}")
    print(f"Wrote {TABLES / 'reconstruction_setting_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
