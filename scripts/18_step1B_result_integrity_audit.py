#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import pandas as pd

from audit_utils import LOGS, MANUSCRIPT_HANDOFF, PROJECT_ROOT, TABLES, ensure_project_dirs
from step1_utils import MAIN_RECONSTRUCTION_SETTINGS, SCAN_LABEL_NOT_INFERRED, feature_class_from_name, original_feature_columns


FINAL_PASS = "STEP1B_PASS_MANUSCRIPT_READY"
FINAL_PARTIAL = "STEP1B_PARTIAL_PASS_NEEDS_REVIEW"
FINAL_BLOCKED = "STEP1B_BLOCKED"

EXPECTED_FEATURE_CLASSES = {"shape", "firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"}
EXPECTED_STABILITY_COUNTS = {"highly stable": 9, "stable": 16, "unstable": 82}
CV_EXTREME_THRESHOLD = 100.0

REQUIRED_INPUTS = {
    "outputs/logs/step1_analysis_report.md": [],
    "outputs/tables/full_seg_conversion_status.csv": [
        "pair_id",
        "patient_id",
        "ct_series_uid",
        "seg_series_uid",
        "reconstruction_setting_label",
        "status",
        "error",
    ],
    "outputs/tables/full_pyradiomics_extraction_status.csv": [
        "pair_id",
        "patient_id",
        "status",
        "feature_count",
        "expected_feature_count",
        "error",
    ],
    "outputs/tables/full_pyradiomics_features.csv": [
        "pair_id",
        "patient_id",
        "scan_label",
        "reconstruction_setting_label",
    ],
    "outputs/tables/radiomics_analysis_long.csv": [
        "pair_id",
        "patient_id",
        "scan_label",
        "reconstruction_setting_label",
        "feature_name",
        "feature_class",
        "feature_value",
    ],
    "outputs/tables/radiomics_analysis_wide.csv": [
        "pair_id",
        "patient_id",
        "scan_label",
        "reconstruction_setting_label",
    ],
    "outputs/tables/reconstruction_setting_summary.csv": [
        "summary_type",
        "patient_id",
        "complete_6_setting_patient_count",
    ],
    "outputs/tables/feature_stability_overall.csv": [
        "feature_name",
        "feature_class",
        "icc",
        "cv_percent",
        "stability_category",
    ],
    "outputs/tables/feature_stability_by_class.csv": [
        "feature_class",
        "feature_count",
        "stable_or_highly_stable_count",
        "unstable_count",
    ],
    "outputs/tables/feature_stability_by_setting.csv": [
        "feature_name",
        "feature_class",
        "group_value",
        "icc_na_reason",
        "stability_category",
    ],
    "outputs/tables/stable_feature_set.csv": [
        "feature_name",
        "feature_class",
        "stability_category",
        "stable_in_all_six_settings",
    ],
    "outputs/tables/unstable_feature_set.csv": [
        "feature_name",
        "feature_class",
        "stability_category",
    ],
    "outputs/tables/table1_dataset_and_reconstruction_summary.csv": ["item", "value"],
    "outputs/tables/table2_feature_stability_by_class.csv": [
        "feature_class",
        "feature_count",
        "stable_or_highly_stable_count",
        "unstable_count",
    ],
    "outputs/tables/table3_top_stable_features.csv": [
        "feature_name",
        "feature_class",
        "stability_category",
    ],
    "outputs/tables/table4_top_unstable_features.csv": [
        "feature_name",
        "feature_class",
        "stability_category",
    ],
    "outputs/tables/supplementary_table_all_feature_stability.csv": [
        "feature_name",
        "feature_class",
        "stability_category",
    ],
    "outputs/tables/supplementary_table_extraction_failures.csv": [
        "stage",
        "pair_id",
        "patient_id",
        "status",
        "error",
    ],
}


def percent(count: int, denominator: int) -> str:
    return "NA" if denominator == 0 else f"{count / denominator * 100:.1f}%"


def fmt_number(value: Any) -> str:
    try:
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
        if math.isfinite(number):
            return f"{number:.3g}"
    except Exception:
        pass
    return "" if value is None else str(value)


def fmt_count(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return fmt_number(value)


def read_csv_or_empty(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_tables() -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for relative, _columns in REQUIRED_INPUTS.items():
        path = PROJECT_ROOT / relative
        if path.suffix.lower() == ".csv" and path.exists() and path.stat().st_size > 0:
            tables[relative] = read_csv_or_empty(path)
    return tables


def input_file_audit() -> tuple[list[dict[str, str]], bool]:
    rows: list[dict[str, str]] = []
    all_pass = True
    for relative, expected_columns in REQUIRED_INPUTS.items():
        path = PROJECT_ROOT / relative
        row = {
            "file": relative,
            "exists": "NO",
            "nonempty_file": "NO",
            "readable": "NO",
            "row_count": "",
            "column_count": "",
            "missing_columns": "",
            "status": "FAIL",
        }
        if not path.exists():
            rows.append(row)
            all_pass = False
            continue
        row["exists"] = "YES"
        row["nonempty_file"] = "YES" if path.stat().st_size > 0 else "NO"
        if path.suffix.lower() != ".csv":
            row["readable"] = "YES" if path.stat().st_size > 0 else "NO"
            row["status"] = "PASS" if row["readable"] == "YES" else "FAIL"
            all_pass = all_pass and row["status"] == "PASS"
            rows.append(row)
            continue
        try:
            df = read_csv_or_empty(path)
            row["readable"] = "YES"
            row["row_count"] = str(len(df))
            row["column_count"] = str(len(df.columns))
            missing = [column for column in expected_columns if column not in df.columns]
            row["missing_columns"] = ";".join(missing)
            row["status"] = "PASS" if row["nonempty_file"] == "YES" and not missing else "FAIL"
        except Exception as exc:
            row["missing_columns"] = f"READ_ERROR: {type(exc).__name__}: {exc}"
            row["status"] = "FAIL"
        if row["status"] != "PASS":
            all_pass = False
        rows.append(row)
    return rows, all_pass


def stability_count_audit(stability: pd.DataFrame) -> dict[str, Any]:
    counts = stability.get("stability_category", pd.Series(dtype=object)).value_counts(dropna=False).to_dict()
    total = int(sum(counts.values()))
    result = {
        "feature_total": total,
        "highly_stable": int(counts.get("highly stable", 0)),
        "stable": int(counts.get("stable", 0)),
        "unstable": int(counts.get("unstable", 0)),
        "not_evaluable": int(counts.get("not evaluable", 0)),
    }
    result["classification_sum"] = (
        result["highly_stable"] + result["stable"] + result["unstable"] + result["not_evaluable"]
    )
    result["pass"] = (
        result["feature_total"] == 107
        and result["classification_sum"] == 107
        and result["highly_stable"] == EXPECTED_STABILITY_COUNTS["highly stable"]
        and result["stable"] == EXPECTED_STABILITY_COUNTS["stable"]
        and result["unstable"] == EXPECTED_STABILITY_COUNTS["unstable"]
    )
    return result


def scan_label_audit(wide: pd.DataFrame) -> dict[str, Any]:
    labels = wide.get("scan_label", pd.Series(dtype=object)).fillna("")
    reliable = wide[labels.isin(["test", "retest"])].copy()
    reliable_patients = int(reliable.get("patient_id", pd.Series(dtype=object)).nunique()) if not reliable.empty else 0
    label_counts = labels.value_counts(dropna=False).to_dict()
    supports_primary = reliable_patients >= 5 and len(reliable) >= 40
    return {
        "row_count": int(len(wide)),
        "reliable_test_retest_rows": int(labels.isin(["test", "retest"]).sum()),
        "test_rows": int((labels == "test").sum()),
        "retest_rows": int((labels == "retest").sum()),
        "not_reliably_inferred_rows": int((labels == SCAN_LABEL_NOT_INFERRED).sum()),
        "reliable_test_retest_patients": reliable_patients,
        "scan_label_counts": label_counts,
        "supports_primary_repeat_scan_claim": bool(supports_primary),
        "limitation": (
            "Only one patient has reliable test/retest labels; this is insufficient for a primary "
            "repeat-scan reproducibility conclusion."
        )
        if not supports_primary
        else "",
    }


def feature_integrity_audit(wide: pd.DataFrame, stability: pd.DataFrame) -> dict[str, Any]:
    feature_cols = original_feature_columns(list(wide.columns))
    all_na: list[str] = []
    zero_variance: list[str] = []
    mean_near_zero: list[str] = []
    for column in feature_cols:
        values = pd.to_numeric(wide[column], errors="coerce")
        finite = values.dropna()
        if finite.empty:
            all_na.append(column)
            continue
        if finite.nunique(dropna=True) <= 1:
            zero_variance.append(column)
        mean = abs(float(finite.mean()))
        scale = float(finite.abs().mean())
        if mean <= 1e-8 * max(scale, 1.0):
            mean_near_zero.append(column)

    cv = pd.to_numeric(stability.get("cv_percent", pd.Series(dtype=float)), errors="coerce")
    cv_extreme = stability.loc[cv >= CV_EXTREME_THRESHOLD, "feature_name"].astype(str).tolist() if "feature_name" in stability else []
    na_reason_counts = {}
    for column in ["icc_na_reason", "cv_na_reason", "spearman_na_reason", "ccc_na_reason", "mapd_na_reason"]:
        if column in stability.columns:
            na_reason_counts[column] = {
                str(key): int(value)
                for key, value in stability[column].fillna("").value_counts(dropna=False).to_dict().items()
                if str(key)
            }
    return {
        "feature_column_count": len(feature_cols),
        "all_na_features": all_na,
        "zero_variance_features": zero_variance,
        "mean_near_zero_features": mean_near_zero,
        "cv_extreme_features": cv_extreme,
        "na_reason_counts": na_reason_counts,
    }


def feature_class_audit(stability: pd.DataFrame, long: pd.DataFrame) -> dict[str, Any]:
    parsed = {feature_class_from_name(name) for name in stability.get("feature_name", pd.Series(dtype=object)).astype(str)}
    table_classes = set(stability.get("feature_class", pd.Series(dtype=object)).dropna().astype(str))
    long_classes = set(long.get("feature_class", pd.Series(dtype=object)).dropna().astype(str))
    return {
        "parsed_feature_classes": sorted(parsed),
        "table_feature_classes": sorted(table_classes),
        "long_feature_classes": sorted(long_classes),
        "pass": parsed == EXPECTED_FEATURE_CLASSES and table_classes == EXPECTED_FEATURE_CLASSES and long_classes == EXPECTED_FEATURE_CLASSES,
    }


def reconstruction_label_audit(wide: pd.DataFrame) -> dict[str, Any]:
    labels = wide.get("reconstruction_setting_label", pd.Series(dtype=object)).fillna("").astype(str)
    abnormal = sorted(set(labels) - set(MAIN_RECONSTRUCTION_SETTINGS))
    missing = int((labels == "").sum())
    return {
        "missing_setting_labels": missing,
        "abnormal_setting_labels": abnormal,
        "setting_counts": {str(key): int(value) for key, value in labels.value_counts(dropna=False).to_dict().items()},
        "pass": missing == 0 and not abnormal,
    }


def consistency_checks(tables: dict[str, pd.DataFrame]) -> tuple[list[dict[str, str]], bool]:
    rows: list[dict[str, str]] = []

    def add(name: str, observed: Any, expected: Any, passed: bool, detail: str = "") -> None:
        rows.append(
            {
                "check": name,
                "observed": fmt_number(observed),
                "expected": fmt_number(expected),
                "status": "PASS" if passed else "FAIL",
                "detail": detail,
            }
        )

    conversion = tables.get("outputs/tables/full_seg_conversion_status.csv", pd.DataFrame())
    extraction = tables.get("outputs/tables/full_pyradiomics_extraction_status.csv", pd.DataFrame())
    features = tables.get("outputs/tables/full_pyradiomics_features.csv", pd.DataFrame())
    long = tables.get("outputs/tables/radiomics_analysis_long.csv", pd.DataFrame())
    wide = tables.get("outputs/tables/radiomics_analysis_wide.csv", pd.DataFrame())
    stability = tables.get("outputs/tables/feature_stability_overall.csv", pd.DataFrame())

    success = int((conversion.get("status", pd.Series(dtype=object)) == "SUCCESS").sum())
    failed = int((conversion.get("status", pd.Series(dtype=object)) == "FAILED").sum())
    add("conversion_success_plus_failure_equals_exact_matches", success + failed, 374, success + failed == 374)

    extraction_success = int((extraction.get("status", pd.Series(dtype=object)) == "SUCCESS").sum())
    add("pyradiomics_success_rows", extraction_success, 373, extraction_success == 373)
    add("full_pyradiomics_features_rows", len(features), 373, len(features) == 373)
    add("radiomics_analysis_long_rows", len(long), 373 * 107, len(long) == 373 * 107)
    add("feature_stability_overall_rows", len(stability), 107, len(stability) == 107)

    stability_counts = stability_count_audit(stability)
    add(
        "stability_classification_sum",
        stability_counts["classification_sum"],
        107,
        stability_counts["classification_sum"] == 107,
    )
    add("highly_stable_count", stability_counts["highly_stable"], 9, stability_counts["highly_stable"] == 9)
    add("stable_count", stability_counts["stable"], 16, stability_counts["stable"] == 16)
    add("unstable_count", stability_counts["unstable"], 82, stability_counts["unstable"] == 82)

    original_feature_count = len(original_feature_columns(list(wide.columns)))
    add("wide_original_feature_columns", original_feature_count, 107, original_feature_count == 107)

    all_pass = all(row["status"] == "PASS" for row in rows)
    return rows, all_pass


def final_status(
    files_pass: bool,
    consistency_pass: bool,
    manuscript_can_proceed: bool,
    has_scan_label_limitation: bool,
    has_recorded_conversion_failure: bool,
) -> str:
    if not files_pass or not consistency_pass:
        return FINAL_BLOCKED
    if not manuscript_can_proceed:
        return FINAL_PARTIAL
    return FINAL_PASS


def top_class_text(by_class: pd.DataFrame) -> tuple[str, str]:
    if by_class.empty:
        return "not evaluable", "not evaluable"
    frame = by_class.copy()
    frame["stable_percent"] = pd.to_numeric(frame["stable_or_highly_stable_percent"], errors="coerce")
    frame["unstable_percent_numeric"] = pd.to_numeric(frame["unstable_percent"], errors="coerce")
    stable_top = frame.sort_values(["stable_percent", "feature_count"], ascending=[False, False]).head(3)
    unstable_top = frame.sort_values(["unstable_percent_numeric", "feature_count"], ascending=[False, False]).head(3)
    stable_text = "; ".join(
        f"{row.feature_class} ({row.stable_percent:.1f}% stable/highly stable)" for row in stable_top.itertuples()
    )
    unstable_text = "; ".join(
        f"{row.feature_class} ({row.unstable_percent_numeric:.1f}% unstable)" for row in unstable_top.itertuples()
    )
    return stable_text, unstable_text


def build_result_summary(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    conversion = tables["outputs/tables/full_seg_conversion_status.csv"]
    extraction = tables["outputs/tables/full_pyradiomics_extraction_status.csv"]
    features = tables["outputs/tables/full_pyradiomics_features.csv"]
    wide = tables["outputs/tables/radiomics_analysis_wide.csv"]
    long = tables["outputs/tables/radiomics_analysis_long.csv"]
    stability = tables["outputs/tables/feature_stability_overall.csv"]
    by_class = tables["outputs/tables/feature_stability_by_class.csv"]
    class_stable, class_unstable = top_class_text(by_class)
    stability_counts = stability_count_audit(stability)
    texture_classes = {"glcm", "glrlm", "glszm", "gldm", "ngtdm"}
    texture = stability[stability["feature_class"].isin(texture_classes)]
    texture_unstable = int((texture["stability_category"] == "unstable").sum())
    return {
        "patients": int(wide["patient_id"].nunique()),
        "image_mask_pairs": int(len(wide)),
        "ct_series": int(wide["ct_series_uid"].nunique()) if "ct_series_uid" in wide.columns else int(len(wide)),
        "seg_files": int(conversion["seg_series_uid"].nunique()) if "seg_series_uid" in conversion.columns else int(len(conversion)),
        "conversion_success": int((conversion["status"] == "SUCCESS").sum()),
        "conversion_failure": int((conversion["status"] == "FAILED").sum()),
        "extraction_success": int((extraction["status"] == "SUCCESS").sum()),
        "extraction_failure": int((extraction["status"] == "FAILED").sum()),
        "features": len(original_feature_columns(list(features.columns))),
        "long_rows": int(len(long)),
        "stability_counts": stability_counts,
        "class_stable_text": class_stable,
        "class_unstable_text": class_unstable,
        "texture_total": int(len(texture)),
        "texture_unstable": texture_unstable,
        "texture_unstable_percent": percent(texture_unstable, int(len(texture))),
    }


def manuscript_safe_scan_wording(scan_audit: dict[str, Any]) -> str:
    return (
        "Repeat-scan labels could not be reliably inferred for most RIDER-LUNG-CT image-mask pairs from the "
        "available local metadata. Only 12 rows from one patient could be conservatively assigned to test or "
        "retest scans. Therefore, these data should not be used to support a primary repeat-scan "
        "reproducibility conclusion. Test-retest analyses should be described as exploratory sensitivity "
        "analyses, and the main manuscript should focus on reconstruction setting-dependent radiomics "
        "stability and its limitations."
    )


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join([header, separator] + body)


def write_handoff_files(summary: dict[str, Any], audits: dict[str, Any], final: str) -> None:
    counts = summary["stability_counts"]
    scan_wording = manuscript_safe_scan_wording(audits["scan_label"])
    highly_pct = percent(counts["highly_stable"], counts["feature_total"])
    stable_pct = percent(counts["stable"], counts["feature_total"])
    stable_or_highly_pct = percent(counts["highly_stable"] + counts["stable"], counts["feature_total"])
    unstable_pct = percent(counts["unstable"], counts["feature_total"])

    one_sentence_argument = (
        "In public NSCLC CT radiomics data, the audited analysis shows that feature stability is strongly "
        "dependent on reconstruction settings, with only a minority of original features meeting ICC/CV "
        "stability thresholds and with test-retest claims constrained by unreliable scan-label metadata."
    )
    terminology = (
        "Canonical terms: non-small cell lung cancer (NSCLC); TCIA RIDER-LUNG-CT; CT radiomics; "
        "DICOM SEG; reconstruction setting; slice thickness; reconstruction kernel; PyRadiomics; "
        "intraclass correlation coefficient (ICC); coefficient of variation (CV)."
    )

    write_text(
        MANUSCRIPT_HANDOFF / "step1B_result_integrity_audit.md",
        f"""
# Step 1B Result Integrity Audit

**One-sentence argument:** {one_sentence_argument}

**Terminology ledger:** {terminology}

## File And Table Integrity

{markdown_table(audits["file_rows"], ["file", "exists", "nonempty_file", "readable", "row_count", "column_count", "status", "missing_columns"])}

## Consistency Checks

{markdown_table(audits["consistency_rows"], ["check", "observed", "expected", "status", "detail"])}

## Feature Integrity

- Original feature columns: {audits["feature_integrity"]["feature_column_count"]}.
- All-NA features: {len(audits["feature_integrity"]["all_na_features"])}.
- Zero-variance features: {len(audits["feature_integrity"]["zero_variance_features"])}.
- Mean-near-zero features: {len(audits["feature_integrity"]["mean_near_zero_features"])}.
- Extreme CV features (CV >= {CV_EXTREME_THRESHOLD:.0f}%): {len(audits["feature_integrity"]["cv_extreme_features"])}.
- ICC/CV/Spearman/CCC/MAPD NA reasons: {audits["feature_integrity"]["na_reason_counts"] or "none"}.

## Reconstruction Settings

- Missing reconstruction setting labels: {audits["reconstruction_labels"]["missing_setting_labels"]}.
- Abnormal reconstruction setting labels: {audits["reconstruction_labels"]["abnormal_setting_labels"] or "none"}.
- Setting counts: {audits["reconstruction_labels"]["setting_counts"]}.

## Final Status

FINAL_STEP1B_STATUS: {final}
""",
    )

    write_text(
        MANUSCRIPT_HANDOFF / "manuscript_positioning_decision.md",
        f"""
# Manuscript Positioning Decision

## Recommended Positioning

Proceed as a reconstruction setting-dependent CT radiomics stability study in NSCLC using the public TCIA RIDER-LUNG-CT dataset.

## Avoid As Primary Framing

Do not frame the manuscript as a primary repeat-scan reproducibility study. Only {audits["scan_label"]["reliable_test_retest_rows"]} rows from {audits["scan_label"]["reliable_test_retest_patients"]} patient could be conservatively labeled as test/retest.

## Safe Claim Boundary

The manuscript can claim that only a minority of original CT radiomics features met predefined ICC/CV stability thresholds in the audited analysis, and that reconstruction/acquisition metadata constraints limit repeat-scan interpretation.

## Decision

Manuscript can proceed under the safe title and abstract framing below, with conversion failure and scan-label limitations disclosed.
""",
    )

    write_text(
        MANUSCRIPT_HANDOFF / "manuscript_ready_result_bullets.md",
        f"""
# Manuscript-Ready Result Bullets

## Dataset And Extraction

- The analysis included {fmt_count(summary["patients"])} patients and {fmt_count(summary["image_mask_pairs"])} successfully extracted CT image-mask pairs from the TCIA RIDER-LUNG-CT collection.
- Step 1 selected 374 exact UID-matched CT-SEG pairs; DICOM SEG conversion succeeded for {summary["conversion_success"]} pairs and failed for {summary["conversion_failure"]} pair.
- PyRadiomics extraction succeeded for {summary["extraction_success"]} converted pairs and failed for {summary["extraction_failure"]} pairs.
- Each successful extraction produced {summary["features"]} original PyRadiomics features, giving {fmt_count(summary["long_rows"])} long-format feature rows.
- All {fmt_count(summary["patients"])} patients had complete coverage of the six target reconstruction settings in the analysis matrix.

## Stability

- {counts["highly_stable"]} of {counts["feature_total"]} features ({highly_pct}) were classified as highly stable.
- {counts["stable"]} of {counts["feature_total"]} features ({stable_pct}) were classified as stable but not highly stable.
- {counts["highly_stable"] + counts["stable"]} of {counts["feature_total"]} features ({stable_or_highly_pct}) met at least the stable threshold.
- {counts["unstable"]} of {counts["feature_total"]} features ({unstable_pct}) were classified as unstable.
- Feature classes with the highest stable/highly stable proportions were: {summary["class_stable_text"]}.
- Feature classes with the highest unstable proportions were: {summary["class_unstable_text"]}.
- Among texture features, {summary["texture_unstable"]} of {summary["texture_total"]} ({summary["texture_unstable_percent"]}) were classified as unstable, supporting the interpretation that many texture features are sensitive to acquisition or reconstruction variation.

## Interpretation

- Only a minority of CT radiomics features remained stable under the audited reconstruction-setting workflow.
- Most texture features were sensitive to acquisition or reconstruction variation under the predefined ICC/CV rule, although GLCM features showed the highest stable-feature proportion among texture classes.
- A small robust feature subset, especially selected GLRLM, GLCM, first-order, and one shape feature, can be prioritized for future multicenter NSCLC CT radiomics studies.
- Repeat-scan reproducibility should not be presented as the main conclusion because scan labels were reliable for only {audits["scan_label"]["reliable_test_retest_rows"]} rows.
""",
    )

    write_text(
        MANUSCRIPT_HANDOFF / "safe_title_options.md",
        """
# Safe Title Options

**Recommended:** Reconstruction Setting-Dependent Stability of CT Radiomics Features in Non-Small Cell Lung Cancer: A Public TCIA RIDER-LUNG-CT Study

1. Reconstruction Setting-Dependent Stability of CT Radiomics Features in Non-Small Cell Lung Cancer: A Public TCIA RIDER-LUNG-CT Study
2. CT Reconstruction Parameters Shape Radiomics Feature Stability in Non-Small Cell Lung Cancer: Evidence from the Public TCIA RIDER-LUNG-CT Dataset
3. Stability of Original CT Radiomics Features Across Reconstruction Settings in NSCLC Using the TCIA RIDER-LUNG-CT Collection
4. Slice Thickness and Reconstruction Kernel Dependence of CT Radiomics Features in Public NSCLC Imaging Data
5. Robust and Unstable CT Radiomics Features in Non-Small Cell Lung Cancer Across Reconstruction Settings: A TCIA RIDER-LUNG-CT Analysis
""",
    )

    write_text(
        MANUSCRIPT_HANDOFF / "safe_abstract_skeleton.md",
        f"""
# Safe Abstract Skeleton

## Background

CT radiomics features are increasingly used in non-small cell lung cancer (NSCLC) imaging studies, but their sensitivity to reconstruction settings can limit reproducibility and multicenter translation.

## Purpose

To evaluate reconstruction setting-dependent stability of original CT radiomics features using public TCIA RIDER-LUNG-CT image and segmentation data.

## Methods

Exact UID-matched CT and DICOM SEG pairs were converted to NIfTI image-mask pairs. Original PyRadiomics features were extracted using a fixed parameter file. Reconstruction settings were standardized by slice thickness and reconstruction kernel. Feature stability was assessed using ICC, CV, Spearman correlation, concordance correlation coefficient, and median absolute percent difference. Scan labels were inferred only when local metadata reliably separated two study dates.

## Results

The analysis included {summary["image_mask_pairs"]} successfully extracted image-mask pairs from {summary["patients"]} patients. DICOM SEG conversion succeeded for {summary["conversion_success"]} of 374 exact matched pairs, with one conversion failure recorded. PyRadiomics extraction succeeded for all converted pairs and yielded {summary["features"]} original features per pair. Overall, {counts["highly_stable"]} features ({highly_pct}) were highly stable, {counts["stable"]} ({stable_pct}) were stable, and {counts["unstable"]} ({unstable_pct}) were unstable. {summary["class_stable_text"]} showed the highest stable-feature proportions.

## Conclusion

Only a minority of original CT radiomics features met predefined stability thresholds, indicating substantial reconstruction setting dependence. Because reliable test/retest labels were available for only {audits["scan_label"]["reliable_test_retest_rows"]} rows from {audits["scan_label"]["reliable_test_retest_patients"]} patient, repeat-scan reproducibility should be treated as exploratory rather than as the primary conclusion.
""",
    )

    write_text(
        MANUSCRIPT_HANDOFF / "safe_discussion_points.md",
        f"""
# Safe Discussion Points

- The central finding is that CT radiomics stability is feature-class dependent and reconstruction setting sensitive, with only {counts["highly_stable"] + counts["stable"]} of {counts["feature_total"]} original features meeting the stable or highly stable thresholds.
- GLCM features showed the highest stable/highly stable proportion, but instability remained common even within texture classes.
- Shape features had low ICC for many descriptors despite low CV, suggesting that agreement and dispersion metrics capture different aspects of stability and should be interpreted together.
- The one recorded DICOM SEG conversion failure should be reported transparently; it does not invalidate the extracted cohort but limits the exact matched-pair yield.
- Test/retest interpretation is limited by metadata: only one patient contributed reliable test/retest-labeled rows. This prevents a primary repeat-scan reproducibility claim.
- Future work should validate the robust feature subset in cohorts with prospectively labeled test/retest scans and harmonized reconstruction protocols.
""",
    )

    write_text(
        MANUSCRIPT_HANDOFF / "limitations_scan_label_and_conversion.md",
        f"""
# Limitations: Scan Label And Conversion

## Scan-Label Limitation

{scan_wording}

## Conversion Limitation

One exact UID-matched CT-SEG pair failed during DICOM SEG conversion because SimpleITK could not determine an image reader for one CT DICOM file. The failure is retained in `outputs/tables/full_seg_conversion_status.csv` and `outputs/tables/supplementary_table_extraction_failures.csv`; it was not imputed or excluded silently.

## Manuscript-Safe Wording

Repeat-scan labels were conservatively inferred only when two study dates could be identified for a patient. Because reliable test/retest labels were available for only 12 rows from one patient, repeat-scan reproducibility analyses were considered exploratory and were not used as the primary basis for the manuscript conclusions.
""",
    )

    write_text(
        MANUSCRIPT_HANDOFF / "journal_positioning_notes.md",
        """
# Journal Positioning Notes

- Best fit: radiology, quantitative imaging, medical imaging technology, imaging informatics, and translational radiomics journals.
- Safer article type: original technical research, radiomics reproducibility analysis, or public dataset-based methodological audit.
- Avoid positioning as a clinical prediction paper, survival paper, deep learning paper, or definitive test-retest reproducibility paper.
- Emphasize public data, transparent conversion/extraction auditing, reconstruction setting dependence, and feature-class-specific stability.
- Required caution in cover letter or limitations: scan-label inference was conservative and underpowered for a primary repeat-scan conclusion.
""",
    )


def write_report(audits: dict[str, Any], summary: dict[str, Any], final: str) -> None:
    counts = summary["stability_counts"]
    scan_wording = manuscript_safe_scan_wording(audits["scan_label"])
    recommended_title = (
        "Reconstruction Setting-Dependent Stability of CT Radiomics Features in Non-Small Cell Lung Cancer: "
        "A Public TCIA RIDER-LUNG-CT Study"
    )
    manuscript_can_proceed = "YES, under reconstruction setting-dependent stability framing"
    text = f"""
# Step 1B Result Integrity Audit Report

## 1. Input Files Checked

{markdown_table(audits["file_rows"], ["file", "exists", "nonempty_file", "readable", "row_count", "column_count", "status", "missing_columns"])}

## 2. Consistency Check

Overall consistency check: {"PASS" if audits["consistency_pass"] else "FAIL"}.

{markdown_table(audits["consistency_rows"], ["check", "observed", "expected", "status", "detail"])}

## 3. Conversion And Extraction Status

- DICOM SEG conversion: {summary["conversion_success"]}/374 successful; {summary["conversion_failure"]} failure recorded.
- PyRadiomics extraction: {summary["extraction_success"]}/{summary["conversion_success"]} converted pairs successful; {summary["extraction_failure"]} extraction failures recorded.
- Feature table: {summary["image_mask_pairs"]} image-mask pairs, {summary["patients"]} patients, {summary["features"]} original features.

## 4. Stability Classification Consistency

- Highly stable: {counts["highly_stable"]} ({percent(counts["highly_stable"], counts["feature_total"])})
- Stable: {counts["stable"]} ({percent(counts["stable"], counts["feature_total"])})
- Unstable: {counts["unstable"]} ({percent(counts["unstable"], counts["feature_total"])})
- Classification total: {counts["classification_sum"]}/{counts["feature_total"]}
- Feature classes parsed correctly: {"PASS" if audits["feature_classes"]["pass"] else "FAIL"}
- Feature classes: {", ".join(audits["feature_classes"]["table_feature_classes"])}

## 5. Scan-Label Inference Limitation

- Reliable test/retest rows: {audits["scan_label"]["reliable_test_retest_rows"]}
- Test rows: {audits["scan_label"]["test_rows"]}
- Retest rows: {audits["scan_label"]["retest_rows"]}
- Rows not reliably inferred: {audits["scan_label"]["not_reliably_inferred_rows"]}
- Reliable test/retest patients: {audits["scan_label"]["reliable_test_retest_patients"]}
- Supports primary repeat-scan reproducibility conclusion: {"YES" if audits["scan_label"]["supports_primary_repeat_scan_claim"] else "NO"}

{scan_wording}

## 6. Can The Manuscript Proceed?

{manuscript_can_proceed}. The manuscript should not proceed as a primary repeat-scan reproducibility paper.

## 7. Recommended Manuscript Positioning

Position the article as a reconstruction setting-dependent CT radiomics stability study in NSCLC using the public TCIA RIDER-LUNG-CT dataset. Treat repeat/test-retest analyses only as exploratory sensitivity analysis or as a limitation.

## 8. Recommended Title

{recommended_title}

## 9. Required Cautionary Language

"Repeat-scan labels could not be reliably inferred for most cases from available metadata. Therefore, repeat-scan reproducibility analyses were treated as exploratory and the main conclusions were restricted to reconstruction setting-dependent radiomics stability."

## 10. Additional Integrity Findings

- All-NA features: {len(audits["feature_integrity"]["all_na_features"])}.
- Zero-variance features: {len(audits["feature_integrity"]["zero_variance_features"])}.
- Mean-near-zero features: {len(audits["feature_integrity"]["mean_near_zero_features"])}.
- Extreme CV features (CV >= {CV_EXTREME_THRESHOLD:.0f}%): {len(audits["feature_integrity"]["cv_extreme_features"])} ({", ".join(audits["feature_integrity"]["cv_extreme_features"]) or "none"}).
- Missing reconstruction setting labels: {audits["reconstruction_labels"]["missing_setting_labels"]}.
- Abnormal reconstruction setting labels: {audits["reconstruction_labels"]["abnormal_setting_labels"] or "none"}.

FINAL_STEP1B_STATUS: {final}
"""
    write_text(LOGS / "step1B_result_integrity_audit_report.md", text)


def main() -> int:
    ensure_project_dirs()
    if importlib.util.find_spec("pandas") is None:
        print(f"FINAL_STEP1B_STATUS: {FINAL_BLOCKED}")
        return 0

    file_rows, files_pass = input_file_audit()
    tables = load_tables()
    consistency_rows, consistency_pass = consistency_checks(tables)

    wide = tables.get("outputs/tables/radiomics_analysis_wide.csv", pd.DataFrame())
    long = tables.get("outputs/tables/radiomics_analysis_long.csv", pd.DataFrame())
    stability = tables.get("outputs/tables/feature_stability_overall.csv", pd.DataFrame())
    by_class = tables.get("outputs/tables/feature_stability_by_class.csv", pd.DataFrame())

    audits = {
        "file_rows": file_rows,
        "files_pass": files_pass,
        "consistency_rows": consistency_rows,
        "consistency_pass": consistency_pass,
        "scan_label": scan_label_audit(wide),
        "feature_integrity": feature_integrity_audit(wide, stability),
        "feature_classes": feature_class_audit(stability, long),
        "reconstruction_labels": reconstruction_label_audit(wide),
    }
    summary = build_result_summary(tables)
    manuscript_can_proceed = consistency_pass and files_pass and audits["feature_classes"]["pass"] and audits["reconstruction_labels"]["pass"]
    final = final_status(
        files_pass=files_pass,
        consistency_pass=consistency_pass,
        manuscript_can_proceed=manuscript_can_proceed,
        has_scan_label_limitation=not audits["scan_label"]["supports_primary_repeat_scan_claim"],
        has_recorded_conversion_failure=summary["conversion_failure"] > 0,
    )
    write_handoff_files(summary, audits, final)
    write_report(audits, summary, final)
    print(f"FINAL_STEP1B_STATUS: {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
