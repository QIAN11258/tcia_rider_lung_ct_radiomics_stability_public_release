#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from audit_utils import LOGS, TABLES, ensure_project_dirs, read_csv, setup_file_logger, write_csv
from step1_utils import infer_scan_labels, original_feature_columns


EXPECTED_ORIGINAL_FEATURE_COUNT = 107
STATUS_FIELDS = [
    "pair_id",
    "patient_id",
    "image_path",
    "mask_path",
    "status",
    "feature_count",
    "expected_feature_count",
    "warning",
    "error",
]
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


def missing_modules() -> list[str]:
    return [module for module in ["radiomics", "SimpleITK"] if importlib.util.find_spec(module) is None]


def successful_conversions() -> list[dict[str, str]]:
    rows = read_csv(TABLES / "full_seg_conversion_status.csv")
    converted = [
        row
        for row in rows
        if row.get("status") == "SUCCESS" and row.get("image_path") and row.get("mask_path")
    ]
    return infer_scan_labels(converted)


def blocked_status_rows(reason: str, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if not rows:
        return [
            {
                "pair_id": "",
                "patient_id": "",
                "image_path": "",
                "mask_path": "",
                "status": "BLOCKED",
                "feature_count": "0",
                "expected_feature_count": str(EXPECTED_ORIGINAL_FEATURE_COUNT),
                "warning": "",
                "error": reason,
            }
        ]
    return [
        {
            "pair_id": row.get("pair_id", ""),
            "patient_id": row.get("patient_id", ""),
            "image_path": row.get("image_path", ""),
            "mask_path": row.get("mask_path", ""),
            "status": "BLOCKED",
            "feature_count": "0",
            "expected_feature_count": str(EXPECTED_ORIGINAL_FEATURE_COUNT),
            "warning": "",
            "error": reason,
        }
        for row in rows
    ]


def stringify_result_value(value: Any) -> str:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    return "" if value is None else str(value)


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("full_pyradiomics_extraction", LOGS / "full_pyradiomics_extraction.txt")
    logger.info("# Full PyRadiomics Extraction")
    pairs = successful_conversions()
    logger.info("Successful converted image-mask pairs selected: %s", len(pairs))
    missing = missing_modules()
    if missing:
        reason = "Missing required modules for PyRadiomics extraction: " + ", ".join(missing)
        logger.info("BLOCKED: %s", reason)
        write_csv(TABLES / "full_pyradiomics_extraction_status.csv", blocked_status_rows(reason, pairs), STATUS_FIELDS)
        write_csv(TABLES / "full_pyradiomics_features.csv", [], METADATA_FIELDS)
        write_csv(TABLES / "full_pyradiomics_diagnostics.csv", [], ["pair_id", "patient_id"])
        return 0
    if not pairs:
        reason = "No successful full converted image-mask pairs available"
        logger.info("BLOCKED: %s", reason)
        write_csv(TABLES / "full_pyradiomics_extraction_status.csv", blocked_status_rows(reason, pairs), STATUS_FIELDS)
        write_csv(TABLES / "full_pyradiomics_features.csv", [], METADATA_FIELDS)
        write_csv(TABLES / "full_pyradiomics_diagnostics.csv", [], ["pair_id", "patient_id"])
        return 0

    from radiomics import featureextractor

    params_path = Path(__file__).resolve().parent / "pyradiomics_params.yaml"
    extractor = featureextractor.RadiomicsFeatureExtractor(str(params_path))
    status_rows: list[dict[str, str]] = []
    feature_rows: list[dict[str, str]] = []
    diagnostic_rows: list[dict[str, str]] = []

    for index, pair in enumerate(pairs, start=1):
        pair_id = pair.get("pair_id", "")
        patient_id = pair.get("patient_id", "")
        image_path = pair.get("image_path", "")
        mask_path = pair.get("mask_path", "")
        try:
            result = extractor.execute(image_path, mask_path, label=1)
            original = {key: stringify_result_value(value) for key, value in result.items() if str(key).startswith("original_")}
            diagnostics = {key: stringify_result_value(value) for key, value in result.items() if not str(key).startswith("original_")}
            warning = ""
            if len(original) != EXPECTED_ORIGINAL_FEATURE_COUNT:
                warning = f"EXPECTED_{EXPECTED_ORIGINAL_FEATURE_COUNT}_ORIGINAL_FEATURES_GOT_{len(original)}"
            feature_rows.append({field: pair.get(field, "") for field in METADATA_FIELDS} | original)
            diagnostic_rows.append({"pair_id": pair_id, "patient_id": patient_id} | diagnostics)
            status_rows.append(
                {
                    "pair_id": pair_id,
                    "patient_id": patient_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "status": "SUCCESS",
                    "feature_count": str(len(original)),
                    "expected_feature_count": str(EXPECTED_ORIGINAL_FEATURE_COUNT),
                    "warning": warning,
                    "error": "",
                }
            )
            logger.info("SUCCESS %s features=%s", pair_id, len(original))
        except Exception as exc:
            status_rows.append(
                {
                    "pair_id": pair_id,
                    "patient_id": patient_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "status": "FAILED",
                    "feature_count": "0",
                    "expected_feature_count": str(EXPECTED_ORIGINAL_FEATURE_COUNT),
                    "warning": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            logger.info("FAILED %s: %s: %s", pair_id, type(exc).__name__, exc)
        if index % 10 == 0:
            feature_fields = METADATA_FIELDS + sorted({column for row in feature_rows for column in original_feature_columns(list(row))})
            diagnostic_fields = ["pair_id", "patient_id"] + sorted({column for row in diagnostic_rows for column in row if column not in {"pair_id", "patient_id"}})
            write_csv(TABLES / "full_pyradiomics_extraction_status.csv", status_rows, STATUS_FIELDS)
            write_csv(TABLES / "full_pyradiomics_features.csv", feature_rows, feature_fields)
            write_csv(TABLES / "full_pyradiomics_diagnostics.csv", diagnostic_rows, diagnostic_fields)

    feature_fields = METADATA_FIELDS + sorted({column for row in feature_rows for column in original_feature_columns(list(row))})
    diagnostic_fields = ["pair_id", "patient_id"] + sorted({column for row in diagnostic_rows for column in row if column not in {"pair_id", "patient_id"}})
    write_csv(TABLES / "full_pyradiomics_extraction_status.csv", status_rows, STATUS_FIELDS)
    write_csv(TABLES / "full_pyradiomics_features.csv", feature_rows, feature_fields)
    write_csv(TABLES / "full_pyradiomics_diagnostics.csv", diagnostic_rows, diagnostic_fields)
    logger.info("Extraction success: %s/%s", sum(row["status"] == "SUCCESS" for row in status_rows), len(status_rows))
    print(f"Wrote {TABLES / 'full_pyradiomics_features.csv'}")
    print(f"Wrote {TABLES / 'full_pyradiomics_extraction_status.csv'}")
    print(f"Wrote {TABLES / 'full_pyradiomics_diagnostics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
