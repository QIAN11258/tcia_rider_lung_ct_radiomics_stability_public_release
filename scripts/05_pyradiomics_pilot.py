#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path

from audit_utils import LOGS, TABLES, ensure_project_dirs, read_csv, setup_file_logger, write_csv


STATUS_FIELDS = ["pair_id", "PatientID", "image_path", "mask_path", "status", "feature_count", "error"]


def missing_modules() -> list[str]:
    required = ["radiomics", "SimpleITK"]
    return [module for module in required if importlib.util.find_spec(module) is None]


def converted_pairs() -> list[dict[str, str]]:
    rows = read_csv(TABLES / "seg_conversion_pilot_status.csv")
    return [row for row in rows if row.get("status") == "SUCCESS" and row.get("image_path") and row.get("mask_path")]


def blocked_status(reason: str) -> dict[str, str]:
    return {
        "pair_id": "",
        "PatientID": "",
        "image_path": "",
        "mask_path": "",
        "status": "BLOCKED",
        "feature_count": "0",
        "error": reason,
    }


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("pyradiomics_pilot", LOGS / "pyradiomics_pilot.txt")
    logger.info("# PyRadiomics Pilot")
    pairs = converted_pairs()
    missing = missing_modules()
    if missing:
        reason = "Missing required modules for PyRadiomics extraction: " + ", ".join(missing)
        logger.info("BLOCKED: %s", reason)
        status_rows = [blocked_status(reason)] if not pairs else []
        for pair in pairs:
            status_rows.append(
                {
                    "pair_id": pair.get("pair_id", ""),
                    "PatientID": pair.get("PatientID", ""),
                    "image_path": pair.get("image_path", ""),
                    "mask_path": pair.get("mask_path", ""),
                    "status": "BLOCKED",
                    "feature_count": "0",
                    "error": reason,
                }
            )
        write_csv(TABLES / "pyradiomics_pilot_status.csv", status_rows, STATUS_FIELDS)
        write_csv(TABLES / "pyradiomics_pilot_features.csv", [], ["pair_id", "PatientID"])
        return 0
    if not pairs:
        reason = "No successful converted pilot image-mask pairs available"
        logger.info("BLOCKED: %s", reason)
        write_csv(TABLES / "pyradiomics_pilot_status.csv", [blocked_status(reason)], STATUS_FIELDS)
        write_csv(TABLES / "pyradiomics_pilot_features.csv", [], ["pair_id", "PatientID"])
        return 0
    from radiomics import featureextractor

    params_path = Path(__file__).resolve().parent / "pyradiomics_params.yaml"
    extractor = featureextractor.RadiomicsFeatureExtractor(str(params_path))
    status_rows = []
    feature_rows = []
    for pair in pairs:
        pair_id = pair.get("pair_id", "")
        patient_id = pair.get("PatientID", "")
        image_path = pair.get("image_path", "")
        mask_path = pair.get("mask_path", "")
        try:
            result = extractor.execute(image_path, mask_path, label=1)
            original_features = {
                key: value
                for key, value in result.items()
                if str(key).startswith("original_")
            }
            feature_rows.append(
                {
                    "pair_id": pair_id,
                    "PatientID": patient_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    **{key: str(value) for key, value in original_features.items()},
                }
            )
            status_rows.append(
                {
                    "pair_id": pair_id,
                    "PatientID": patient_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "status": "SUCCESS",
                    "feature_count": str(len(original_features)),
                    "error": "",
                }
            )
            logger.info("SUCCESS %s features=%s", pair_id, len(original_features))
        except Exception as exc:
            status_rows.append(
                {
                    "pair_id": pair_id,
                    "PatientID": patient_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "status": "FAILED",
                    "feature_count": "0",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            logger.info("FAILED %s: %s: %s", pair_id, type(exc).__name__, exc)
    feature_fields = ["pair_id", "PatientID", "image_path", "mask_path"]
    for row in feature_rows:
        for key in sorted(row):
            if key not in feature_fields:
                feature_fields.append(key)
    write_csv(TABLES / "pyradiomics_pilot_status.csv", status_rows, STATUS_FIELDS)
    write_csv(TABLES / "pyradiomics_pilot_features.csv", feature_rows, feature_fields)
    print(f"Wrote {TABLES / 'pyradiomics_pilot_status.csv'}")
    print(f"Wrote {TABLES / 'pyradiomics_pilot_features.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
