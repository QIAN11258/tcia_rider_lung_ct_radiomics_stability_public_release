#!/usr/bin/env python3
from __future__ import annotations

import importlib.util

from audit_utils import LOGS, TABLES, ensure_project_dirs, setup_file_logger
from step1_utils import original_feature_columns


def require_pandas():
    if importlib.util.find_spec("pandas") is None:
        raise ImportError("pandas is required to generate result tables")
    import pandas as pd

    return pd


def read_csv_or_empty(pd, path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def count_status(df, status: str) -> int:
    if df.empty or "status" not in df.columns:
        return 0
    return int((df["status"] == status).sum())


def table1(pd) -> None:
    match = read_csv_or_empty(pd, TABLES / "ct_seg_match_table.csv")
    conversion = read_csv_or_empty(pd, TABLES / "full_seg_conversion_status.csv")
    extraction = read_csv_or_empty(pd, TABLES / "full_pyradiomics_extraction_status.csv")
    wide = read_csv_or_empty(pd, TABLES / "radiomics_analysis_wide.csv")
    coverage = read_csv_or_empty(pd, TABLES / "reconstruction_setting_summary.csv")
    complete_coverage = ""
    if not coverage.empty and "summary_type" in coverage.columns:
        overall = coverage[coverage["summary_type"] == "overall"]
        if not overall.empty and "complete_6_setting_patient_count" in overall.columns:
            complete_coverage = overall["complete_6_setting_patient_count"].iloc[0]
    rows = [
        {"item": "Exact UID-matched CT-SEG pairs included", "value": int((match.get("match_status") == "MATCHED_EXACT_UID").sum()) if not match.empty and "match_status" in match.columns else 0},
        {"item": "Ambiguous CT-SEG pairs excluded", "value": int((match.get("match_status") == "AMBIGUOUS").sum()) if not match.empty and "match_status" in match.columns else 0},
        {"item": "Successful DICOM SEG conversions", "value": count_status(conversion, "SUCCESS")},
        {"item": "Failed DICOM SEG conversions", "value": count_status(conversion, "FAILED")},
        {"item": "Successful PyRadiomics extractions", "value": count_status(extraction, "SUCCESS")},
        {"item": "Failed PyRadiomics extractions", "value": count_status(extraction, "FAILED")},
        {"item": "Patients in analysis matrix", "value": int(wide["patient_id"].nunique()) if not wide.empty and "patient_id" in wide.columns else 0},
        {"item": "Image-mask pairs in analysis matrix", "value": len(wide)},
        {"item": "Original feature columns", "value": len(original_feature_columns(list(wide.columns))) if not wide.empty else 0},
        {"item": "Patients with complete six-setting coverage", "value": complete_coverage},
        {"item": "Rows with reliable test/retest labels", "value": int(wide["scan_label"].isin(["test", "retest"]).sum()) if not wide.empty and "scan_label" in wide.columns else 0},
        {"item": "Rows without reliable test/retest labels", "value": int((wide["scan_label"] == "SCAN_LABEL_NOT_RELIABLY_INFERRED").sum()) if not wide.empty and "scan_label" in wide.columns else 0},
    ]
    pd.DataFrame(rows).to_csv(TABLES / "table1_dataset_and_reconstruction_summary.csv", index=False)


def top_tables(pd) -> None:
    overall = read_csv_or_empty(pd, TABLES / "feature_stability_overall.csv")
    by_class = read_csv_or_empty(pd, TABLES / "feature_stability_by_class.csv")
    if not by_class.empty:
        by_class.to_csv(TABLES / "table2_feature_stability_by_class.csv", index=False)
    else:
        pd.DataFrame().to_csv(TABLES / "table2_feature_stability_by_class.csv", index=False)

    if overall.empty:
        pd.DataFrame().to_csv(TABLES / "table3_top_stable_features.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "table4_top_unstable_features.csv", index=False)
        pd.DataFrame().to_csv(TABLES / "supplementary_table_all_feature_stability.csv", index=False)
        return

    overall["icc_numeric"] = pd.to_numeric(overall.get("icc"), errors="coerce")
    overall["cv_numeric"] = pd.to_numeric(overall.get("cv_percent"), errors="coerce")
    stable = overall[overall["stability_category"].isin(["highly stable", "stable"])].copy()
    stable = stable.sort_values(["stability_category", "icc_numeric", "cv_numeric"], ascending=[True, False, True])
    unstable = overall[overall["stability_category"] == "unstable"].copy()
    unstable = unstable.sort_values(["icc_numeric", "cv_numeric"], ascending=[True, False])
    stable.drop(columns=["icc_numeric", "cv_numeric"], errors="ignore").head(30).to_csv(
        TABLES / "table3_top_stable_features.csv", index=False
    )
    unstable.drop(columns=["icc_numeric", "cv_numeric"], errors="ignore").head(30).to_csv(
        TABLES / "table4_top_unstable_features.csv", index=False
    )
    overall.drop(columns=["icc_numeric", "cv_numeric"], errors="ignore").to_csv(
        TABLES / "supplementary_table_all_feature_stability.csv", index=False
    )


def failure_table(pd) -> None:
    conversion = read_csv_or_empty(pd, TABLES / "full_seg_conversion_status.csv")
    extraction = read_csv_or_empty(pd, TABLES / "full_pyradiomics_extraction_status.csv")
    rows = []
    if not conversion.empty and "status" in conversion.columns:
        failures = conversion[conversion["status"].isin(["FAILED", "BLOCKED"])].copy()
        for _, row in failures.iterrows():
            rows.append(
                {
                    "stage": "DICOM_SEG_CONVERSION",
                    "pair_id": row.get("pair_id", ""),
                    "patient_id": row.get("patient_id", ""),
                    "ct_series_uid": row.get("ct_series_uid", ""),
                    "status": row.get("status", ""),
                    "error": row.get("error", ""),
                }
            )
    if not extraction.empty and "status" in extraction.columns:
        failures = extraction[extraction["status"].isin(["FAILED", "BLOCKED"])].copy()
        for _, row in failures.iterrows():
            rows.append(
                {
                    "stage": "PYRADIOMICS_EXTRACTION",
                    "pair_id": row.get("pair_id", ""),
                    "patient_id": row.get("patient_id", ""),
                    "ct_series_uid": "",
                    "status": row.get("status", ""),
                    "error": row.get("error", ""),
                }
            )
    pd.DataFrame(rows, columns=["stage", "pair_id", "patient_id", "ct_series_uid", "status", "error"]).to_csv(
        TABLES / "supplementary_table_extraction_failures.csv", index=False
    )


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("generate_result_tables", LOGS / "generate_result_tables.txt")
    logger.info("# Generate Step 1 Result Tables")
    try:
        pd = require_pandas()
    except ImportError as exc:
        logger.info("BLOCKED: %s", exc)
        return 0
    table1(pd)
    top_tables(pd)
    failure_table(pd)
    logger.info("Result tables written")
    print(f"Wrote {TABLES / 'table1_dataset_and_reconstruction_summary.csv'}")
    print(f"Wrote {TABLES / 'table2_feature_stability_by_class.csv'}")
    print(f"Wrote {TABLES / 'table3_top_stable_features.csv'}")
    print(f"Wrote {TABLES / 'table4_top_unstable_features.csv'}")
    print(f"Wrote {TABLES / 'supplementary_table_all_feature_stability.csv'}")
    print(f"Wrote {TABLES / 'supplementary_table_extraction_failures.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
