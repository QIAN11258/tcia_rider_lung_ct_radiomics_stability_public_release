#!/usr/bin/env python3
"""Auditable external validation on the non-overlapping QIN-LungCT-Seg subset."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import logging
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

try:
    from .audit_utils import classify_dicom_dataset, dcmread_metadata, read_csv, safe_str, write_csv
    from .matching_utils import build_match_rows
except ImportError:
    from audit_utils import classify_dicom_dataset, dcmread_metadata, read_csv, safe_str, write_csv
    from matching_utils import build_match_rows


EXTERNAL_CLINICAL_COLLECTIONS = {"QIN LUNG CT", "LIDC-IDRI"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = (
    PROJECT_ROOT
    / "data_raw"
    / "RIDER-LUNG-CT"
    / "manifest-1545169187866"
)
DEFAULT_TCIA_MANIFEST = (
    Path.home() / "Downloads" / "QIN-Multi-site-Lung-CTs-and-SEG-minus-Stanford.tcia"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "external_validation" / "qin_lungct_seg"
PRIMARY_CT_TABLE = PROJECT_ROOT / "outputs" / "tables" / "ct_series_metadata.csv"
PYRADIOMICS_PARAMS = PROJECT_ROOT / "scripts" / "pyradiomics_params.yaml"
EXPECTED_ORIGINAL_FEATURE_COUNT = 107

SEG_SPACING_AUDIT_FIELDS = [
    "pair_id",
    "source_collection",
    "ct_series_uid",
    "seg_series_uid",
    "declared_seg_spacing_z_mm",
    "frame_position_spacing_median_mm",
    "ct_spacing_median_mm",
    "declared_vs_frame_spacing_consistent",
    "pydicom_seg_status",
    "pydicom_seg_error",
]

CONVERSION_FIELDS = [
    "pair_id",
    "patient_id",
    "source_collection",
    "validation_role",
    "study_uid",
    "ct_series_uid",
    "seg_series_uid",
    "seg_file",
    "conversion_backend",
    "ct_slice_position_count",
    "ct_median_spacing_mm",
    "ct_minimum_spacing_mm",
    "ct_maximum_spacing_mm",
    "ct_max_spacing_deviation_mm",
    "ct_slice_spacing_uniform",
    "image_path",
    "mask_path",
    "size_match",
    "spacing_match",
    "origin_match",
    "direction_match",
    "mask_voxel_count",
    "status",
    "error",
]

EXTRACTION_STATUS_FIELDS = [
    "pair_id",
    "patient_id",
    "source_collection",
    "image_path",
    "mask_path",
    "status",
    "feature_count",
    "expected_feature_count",
    "warning",
    "error",
]

FEATURE_METADATA_FIELDS = [
    "pair_id",
    "patient_id",
    "source_collection",
    "study_uid",
    "ct_series_uid",
    "seg_series_uid",
    "image_path",
    "mask_path",
]


def classify_validation_role(
    source_collection: str,
    ct_series_uid: str,
    primary_ct_series_uids: set[str],
) -> str:
    if ct_series_uid in primary_ct_series_uids:
        return "PRIMARY_UID_OVERLAP_EXCLUDED"
    if source_collection in EXTERNAL_CLINICAL_COLLECTIONS:
        return "EXTERNAL_CLINICAL"
    if source_collection == "Lung Phantom":
        return "PHANTOM_STRESS_TEST"
    return "NONEXTERNAL_SOURCE_EXCLUDED"


def select_external_clinical_pairs(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row.get("match_status") == "MATCHED_EXACT_UID"
        and row.get("matched_ct_series_uid")
        and row.get("validation_role") == "EXTERNAL_CLINICAL"
    ]


def compare_series_uid_sets(expected: set[str], actual: set[str]) -> dict[str, object]:
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    return {
        "expected_series": len(expected),
        "actual_series": len(actual),
        "missing_series": missing,
        "unexpected_series": unexpected,
        "status": "PASS" if not missing and not unexpected else "FAIL",
    }


def read_tcia_series_uids(path: Path) -> set[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    try:
        start = lines.index("ListOfSeriesToDownload=") + 1
    except ValueError as exc:
        raise ValueError(f"No ListOfSeriesToDownload block in {path}") from exc
    return {line for line in lines[start:] if line}


def annotate_match_rows(
    match_rows: Iterable[dict[str, str]],
    seg_rows: Iterable[dict[str, str]],
    primary_ct_series_uids: set[str],
) -> list[dict[str, str]]:
    seg_by_file = {row.get("seg_file", ""): row for row in seg_rows}
    output = []
    for row in match_rows:
        source_collection = seg_by_file.get(row.get("seg_file", ""), {}).get(
            "source_collection", ""
        )
        ct_series_uid = row.get("matched_ct_series_uid", "")
        output.append(
            row
            | {
                "source_collection": source_collection,
                "validation_role": classify_validation_role(
                    source_collection,
                    ct_series_uid,
                    primary_ct_series_uids,
                ),
            }
        )
    return output


def eligible_validated_rows(
    conversion_rows: Iterable[dict[str, str]],
    validation_rows: Iterable[dict[str, str]],
) -> list[dict[str, str]]:
    validation_by_pair = {row.get("pair_id", ""): row for row in validation_rows}
    return [
        row
        for row in conversion_rows
        if row.get("status") == "SUCCESS"
        and validation_by_pair.get(row.get("pair_id", ""), {}).get("status") == "PASS"
        and validation_by_pair.get(row.get("pair_id", ""), {}).get("exact_match") == "YES"
    ]


def spacing_consistency(
    declared_spacing: float,
    frame_position_spacing: float,
    tolerance: float = 0.01,
) -> str:
    return (
        "YES"
        if abs(float(declared_spacing) - float(frame_position_spacing)) <= tolerance
        else "NO"
    )


def _load_numbered_script(filename: str, module_name: str) -> Any:
    path = PROJECT_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    script_dir = str(path.parent)
    added_path = script_dir not in sys.path
    if added_path:
        sys.path.insert(0, script_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        if added_path:
            sys.path.remove(script_dir)
    return module


def _source_collection(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).parts[0]
    except (ValueError, IndexError):
        return ""


def _stable_token(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def _stringify(value: Any) -> str:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    return "" if value is None else str(value)


def inventory_dicom(data_root: Path) -> dict[str, Any]:
    metadata_module = _load_numbered_script(
        "02_dicom_metadata_audit.py", "qin_external_metadata_audit"
    )
    ct_items: list[tuple[Path, Any]] = []
    seg_items: list[tuple[Path, Any]] = []
    read_errors: list[dict[str, str]] = []
    actual_series_uids: set[str] = set()
    dicom_files = sorted(data_root.rglob("*.dcm"))
    for path in dicom_files:
        try:
            dataset = dcmread_metadata(path, stop_before_pixels=True)
            kind = classify_dicom_dataset(dataset)
            series_uid = safe_str(getattr(dataset, "SeriesInstanceUID", ""))
            if series_uid:
                actual_series_uids.add(series_uid)
            if kind == "CT":
                ct_items.append((path, dataset))
            elif kind == "SEG":
                seg_items.append((path, dataset))
        except Exception as exc:
            read_errors.append(
                {"file": str(path), "error": f"{type(exc).__name__}: {exc}"}
            )

    ct_rows = metadata_module.build_ct_rows(ct_items)
    for row in ct_rows:
        row["source_collection"] = _source_collection(
            Path(row.get("representative_file", "")), data_root
        )
    seg_rows = metadata_module.build_seg_rows(seg_items, {})
    for row in seg_rows:
        row["source_collection"] = _source_collection(
            Path(row.get("seg_file", "")), data_root
        )
    return {
        "dicom_files": dicom_files,
        "actual_series_uids": actual_series_uids,
        "ct_rows": ct_rows,
        "seg_rows": seg_rows,
        "read_errors": read_errors,
    }


def build_annotated_matches(
    ct_rows: list[dict[str, str]],
    seg_rows: list[dict[str, str]],
    primary_ct_series_uids: set[str],
) -> list[dict[str, str]]:
    matching_module = _load_numbered_script(
        "03_ct_seg_matching_audit.py", "qin_external_matching_audit"
    )
    collapsed = matching_module.collapse_seg_rows(seg_rows)
    matches = matching_module.add_segment_context(
        build_match_rows(ct_rows, collapsed), collapsed
    )
    return annotate_match_rows(matches, collapsed, primary_ct_series_uids)


def _conversion_base_row(index: int, pair: dict[str, str]) -> dict[str, str]:
    return {
        "pair_id": f"qin_external_{index:04d}",
        "patient_id": pair.get("seg_patient_id", ""),
        "source_collection": pair.get("source_collection", ""),
        "validation_role": pair.get("validation_role", ""),
        "study_uid": pair.get("matched_ct_study_uid", ""),
        "ct_series_uid": pair.get("matched_ct_series_uid", ""),
        "seg_series_uid": pair.get("seg_series_uid", ""),
        "seg_file": pair.get("seg_file", ""),
        "conversion_backend": "pydicom+SimpleITK",
        "ct_slice_position_count": "",
        "ct_median_spacing_mm": "",
        "ct_minimum_spacing_mm": "",
        "ct_maximum_spacing_mm": "",
        "ct_max_spacing_deviation_mm": "",
        "ct_slice_spacing_uniform": "",
        "image_path": "",
        "mask_path": "",
        "size_match": "",
        "spacing_match": "",
        "origin_match": "",
        "direction_match": "",
        "mask_voxel_count": "",
        "status": "",
        "error": "",
    }


def convert_external_pairs(
    pairs: list[dict[str, str]],
    ct_rows: list[dict[str, str]],
    output_root: Path,
) -> list[dict[str, str]]:
    import numpy as np
    import SimpleITK as sitk

    pilot = _load_numbered_script("04_seg_conversion_pilot.py", "qin_external_conversion")
    tables_dir = output_root / "tables"
    images_dir = output_root / "nifti" / "images"
    masks_dir = output_root / "nifti" / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    ct_by_uid = {row.get("SeriesInstanceUID", ""): row for row in ct_rows}
    ordered_pairs = sorted(
        pairs,
        key=lambda row: (
            row.get("source_collection", ""),
            row.get("seg_patient_id", ""),
            row.get("seg_series_uid", ""),
        ),
    )
    indexed = [
        (_conversion_base_row(index, pair), pair)
        for index, pair in enumerate(ordered_pairs, start=1)
    ]
    by_ct: dict[str, list[tuple[dict[str, str], dict[str, str]]]] = defaultdict(list)
    for row, pair in indexed:
        by_ct[row["ct_series_uid"]].append((row, pair))

    status_rows: list[dict[str, str]] = []
    for ct_uid in sorted(by_ct):
        group = by_ct[ct_uid]
        ct_meta = ct_by_uid.get(ct_uid, {})
        audit: dict[str, Any] = {}
        try:
            if not ct_meta:
                raise KeyError(f"No CT metadata found for {ct_uid}")
            ct_files = pilot.find_ct_files(ct_uid, ct_meta.get("series_dir", ""))
            if not ct_files:
                raise FileNotFoundError(f"No CT DICOM files found for {ct_uid}")
            audit = pilot.audit_ct_slice_spacing(ct_files)
            if audit.get("uniform") != "YES":
                for row, _ in group:
                    row.update(_spacing_fields(audit))
                    row["status"] = "EXCLUDED_NONUNIFORM_SLICE_SPACING"
                    row["error"] = safe_str(audit.get("reason", "NONUNIFORM_SLICE_SPACING"))
                    status_rows.append(row)
                continue

            ct_image = pilot.read_ct_image(ct_files)
            image_path = images_dir / f"ct_{_stable_token(ct_uid)}.nii.gz"
            sitk.WriteImage(ct_image, str(image_path))
            for row, _ in group:
                row.update(_spacing_fields(audit))
                row["image_path"] = str(image_path)
                try:
                    seg_file = Path(row["seg_file"])
                    if not seg_file.exists():
                        raise FileNotFoundError(f"SEG file not found: {seg_file}")
                    mask = pilot.decode_seg_mask(seg_file, ct_files, ct_image)
                    size_match = "YES" if ct_image.GetSize() == mask.GetSize() else "NO"
                    spacing_match = pilot.same_tuple(ct_image.GetSpacing(), mask.GetSpacing())
                    origin_match = pilot.same_tuple(ct_image.GetOrigin(), mask.GetOrigin())
                    direction_match = pilot.same_tuple(ct_image.GetDirection(), mask.GetDirection())
                    if "NO" in {size_match, spacing_match, origin_match, direction_match}:
                        raise ValueError(
                            "Image-mask geometry mismatch: "
                            f"size={size_match}, spacing={spacing_match}, "
                            f"origin={origin_match}, direction={direction_match}"
                        )
                    mask_voxels = int(np.count_nonzero(sitk.GetArrayViewFromImage(mask)))
                    if mask_voxels <= 0:
                        raise ValueError("Converted mask has zero non-zero voxels")
                    mask_path = masks_dir / f"{row['pair_id']}_mask.nii.gz"
                    sitk.WriteImage(mask, str(mask_path))
                    row.update(
                        {
                            "mask_path": str(mask_path),
                            "size_match": size_match,
                            "spacing_match": spacing_match,
                            "origin_match": origin_match,
                            "direction_match": direction_match,
                            "mask_voxel_count": str(mask_voxels),
                            "status": "SUCCESS",
                            "error": "",
                        }
                    )
                except Exception as exc:
                    row["status"] = "FAILED"
                    row["error"] = f"{type(exc).__name__}: {exc}"
                status_rows.append(row)
        except Exception as exc:
            for row, _ in group:
                row.update(_spacing_fields(audit))
                row["status"] = "FAILED"
                row["error"] = f"{type(exc).__name__}: {exc}"
                status_rows.append(row)
        write_csv(
            tables_dir / "external_seg_conversion_status.csv",
            sorted(status_rows, key=lambda row: row["pair_id"]),
            CONVERSION_FIELDS,
        )
    return sorted(status_rows, key=lambda row: row["pair_id"])


def _spacing_fields(audit: dict[str, Any]) -> dict[str, str]:
    return {
        "ct_slice_position_count": safe_str(audit.get("position_count", "")),
        "ct_median_spacing_mm": safe_str(audit.get("median_spacing_mm", "")),
        "ct_minimum_spacing_mm": safe_str(audit.get("minimum_spacing_mm", "")),
        "ct_maximum_spacing_mm": safe_str(audit.get("maximum_spacing_mm", "")),
        "ct_max_spacing_deviation_mm": safe_str(audit.get("max_deviation_mm", "")),
        "ct_slice_spacing_uniform": safe_str(audit.get("uniform", "")),
    }


def run_pydicom_seg_interoperability(output_root: Path) -> list[dict[str, Any]]:
    try:
        from . import seg_conversion_validation as validator
    except ImportError:
        import seg_conversion_validation as validator

    tables_dir = output_root / "tables"
    logging.getLogger("pydicom_seg").setLevel(logging.ERROR)
    conversions = read_csv(tables_dir / "external_seg_conversion_status.csv")
    successful = [row for row in conversions if row.get("status") == "SUCCESS"]
    results = [validator.validate_pair(row, backend="pydicom_seg") for row in successful]
    validator.write_csv(
        tables_dir / "external_pydicom_seg_interoperability.csv",
        results,
        validator.VALIDATION_FIELDS,
    )
    return results


def audit_external_seg_spacing(
    conversion_rows: list[dict[str, str]],
    interoperability_rows: list[dict[str, Any]],
    output_path: Path,
) -> list[dict[str, str]]:
    import numpy as np
    import pydicom
    from pydicom_seg import reader_utils

    interoperability_by_pair = {
        row.get("pair_id", ""): row for row in interoperability_rows
    }
    output: list[dict[str, str]] = []
    for row in conversion_rows:
        if row.get("status") != "SUCCESS":
            continue
        dataset = pydicom.dcmread(row["seg_file"], stop_before_pixels=True)
        declared_spacing = float(reader_utils.get_declared_image_spacing(dataset)[2])
        shared = list(getattr(dataset, "SharedFunctionalGroupsSequence", []) or [])
        orientation = None
        if shared:
            sequence = getattr(shared[0], "PlaneOrientationSequence", None)
            if sequence:
                orientation = [float(value) for value in sequence[0].ImageOrientationPatient]
        if orientation is None:
            first_frame = dataset.PerFrameFunctionalGroupsSequence[0]
            sequence = getattr(first_frame, "PlaneOrientationSequence", None)
            if sequence:
                orientation = [float(value) for value in sequence[0].ImageOrientationPatient]
        if orientation is None:
            raise ValueError(f"SEG has no plane orientation: {row['seg_file']}")
        normal = np.cross(
            np.asarray(orientation[:3], dtype=float),
            np.asarray(orientation[3:], dtype=float),
        )
        coordinates = []
        for frame in dataset.PerFrameFunctionalGroupsSequence:
            position = np.asarray(
                frame.PlanePositionSequence[0].ImagePositionPatient, dtype=float
            )
            coordinates.append(float(np.dot(position, normal)))
        unique_coordinates = sorted({round(value, 6) for value in coordinates})
        differences = [
            abs(right - left)
            for left, right in zip(unique_coordinates[:-1], unique_coordinates[1:])
            if abs(right - left) > 1e-6
        ]
        frame_spacing = float(statistics.median(differences)) if differences else 0.0
        interoperability = interoperability_by_pair.get(row.get("pair_id", ""), {})
        output.append(
            {
                "pair_id": row.get("pair_id", ""),
                "source_collection": row.get("source_collection", ""),
                "ct_series_uid": row.get("ct_series_uid", ""),
                "seg_series_uid": row.get("seg_series_uid", ""),
                "declared_seg_spacing_z_mm": f"{declared_spacing:.6g}",
                "frame_position_spacing_median_mm": f"{frame_spacing:.6g}",
                "ct_spacing_median_mm": row.get("ct_median_spacing_mm", ""),
                "declared_vs_frame_spacing_consistent": spacing_consistency(
                    declared_spacing, frame_spacing
                ),
                "pydicom_seg_status": safe_str(interoperability.get("status", "")),
                "pydicom_seg_error": safe_str(interoperability.get("error", "")),
            }
        )
    write_csv(output_path, output, SEG_SPACING_AUDIT_FIELDS)
    return output


def run_independent_validation(output_root: Path) -> int:
    try:
        from . import seg_conversion_validation as validator
    except ImportError:
        import seg_conversion_validation as validator

    tables_dir = output_root / "tables"
    public_dir = output_root / "public_tables"
    conversions = read_csv(tables_dir / "external_seg_conversion_status.csv")
    interoperability = run_pydicom_seg_interoperability(output_root)
    audit_external_seg_spacing(
        conversions,
        interoperability,
        tables_dir / "external_seg_spacing_interoperability_audit.csv",
    )
    return validator.run(
        conversion_table=tables_dir / "external_seg_conversion_status.csv",
        validation_table=tables_dir / "external_independent_seg_validation.csv",
        public_validation_table=public_dir / "external_independent_seg_validation_public.csv",
        overlay_table=tables_dir / "external_patient_overlay_audit.csv",
        public_overlay_table=public_dir / "external_patient_overlay_audit_public.csv",
        overlay_dir=output_root / "figures" / "patient_overlay_png",
        figure_stem=output_root / "figures" / "external_patient_overlay_audit",
        qa_report=output_root / "reports" / "external_patient_overlay_qa.md",
        backend="position_aware",
    )


def run_external_radiomics(output_root: Path) -> list[dict[str, str]]:
    from radiomics import featureextractor

    tables_dir = output_root / "tables"
    conversions = read_csv(tables_dir / "external_seg_conversion_status.csv")
    validations = read_csv(tables_dir / "external_independent_seg_validation.csv")
    eligible = eligible_validated_rows(conversions, validations)
    extractor = featureextractor.RadiomicsFeatureExtractor(str(PYRADIOMICS_PARAMS))
    status_rows: list[dict[str, str]] = []
    feature_rows: list[dict[str, str]] = []
    diagnostic_rows: list[dict[str, str]] = []
    long_rows: list[dict[str, str]] = []
    for pair in eligible:
        try:
            result = extractor.execute(pair["image_path"], pair["mask_path"], label=1)
            original = {
                key: _stringify(value)
                for key, value in result.items()
                if str(key).startswith("original_")
            }
            diagnostics = {
                key: _stringify(value)
                for key, value in result.items()
                if not str(key).startswith("original_")
            }
            warning = ""
            if len(original) != EXPECTED_ORIGINAL_FEATURE_COUNT:
                warning = (
                    f"EXPECTED_{EXPECTED_ORIGINAL_FEATURE_COUNT}_ORIGINAL_FEATURES_"
                    f"GOT_{len(original)}"
                )
            metadata = {field: pair.get(field, "") for field in FEATURE_METADATA_FIELDS}
            feature_rows.append(metadata | original)
            diagnostic_rows.append(
                {"pair_id": pair["pair_id"], "patient_id": pair["patient_id"]}
                | diagnostics
            )
            for feature_name, value in original.items():
                long_rows.append(
                    {
                        "pair_id": pair["pair_id"],
                        "patient_id": pair["patient_id"],
                        "source_collection": pair["source_collection"],
                        "feature_name": feature_name,
                        "feature_value": value,
                    }
                )
            status_rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "patient_id": pair["patient_id"],
                    "source_collection": pair["source_collection"],
                    "image_path": pair["image_path"],
                    "mask_path": pair["mask_path"],
                    "status": "SUCCESS",
                    "feature_count": str(len(original)),
                    "expected_feature_count": str(EXPECTED_ORIGINAL_FEATURE_COUNT),
                    "warning": warning,
                    "error": "",
                }
            )
        except Exception as exc:
            status_rows.append(
                {
                    "pair_id": pair.get("pair_id", ""),
                    "patient_id": pair.get("patient_id", ""),
                    "source_collection": pair.get("source_collection", ""),
                    "image_path": pair.get("image_path", ""),
                    "mask_path": pair.get("mask_path", ""),
                    "status": "FAILED",
                    "feature_count": "0",
                    "expected_feature_count": str(EXPECTED_ORIGINAL_FEATURE_COUNT),
                    "warning": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        if len(status_rows) % 10 == 0:
            _write_radiomics_tables(
                tables_dir, status_rows, feature_rows, diagnostic_rows, long_rows
            )
    _write_radiomics_tables(
        tables_dir, status_rows, feature_rows, diagnostic_rows, long_rows
    )
    return status_rows


def _write_radiomics_tables(
    tables_dir: Path,
    status_rows: list[dict[str, str]],
    feature_rows: list[dict[str, str]],
    diagnostic_rows: list[dict[str, str]],
    long_rows: list[dict[str, str]],
) -> None:
    feature_columns = sorted(
        {
            key
            for row in feature_rows
            for key in row
            if key not in FEATURE_METADATA_FIELDS
        }
    )
    diagnostic_columns = sorted(
        {
            key
            for row in diagnostic_rows
            for key in row
            if key not in {"pair_id", "patient_id"}
        }
    )
    write_csv(
        tables_dir / "external_pyradiomics_extraction_status.csv",
        status_rows,
        EXTRACTION_STATUS_FIELDS,
    )
    write_csv(
        tables_dir / "external_pyradiomics_features_wide.csv",
        feature_rows,
        FEATURE_METADATA_FIELDS + feature_columns,
    )
    write_csv(
        tables_dir / "external_pyradiomics_diagnostics.csv",
        diagnostic_rows,
        ["pair_id", "patient_id"] + diagnostic_columns,
    )
    write_csv(
        tables_dir / "external_pyradiomics_features_long.csv",
        long_rows,
        [
            "pair_id",
            "patient_id",
            "source_collection",
            "feature_name",
            "feature_value",
        ],
    )


def build_summary(
    manifest_comparison: dict[str, object],
    inventory: dict[str, Any],
    match_rows: list[dict[str, str]],
    conversion_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    extraction_rows: list[dict[str, str]],
    interoperability_rows: list[dict[str, str]] | None = None,
    spacing_audit_rows: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    roles = Counter(row.get("validation_role", "") for row in match_rows)
    match_statuses = Counter(row.get("match_status", "") for row in match_rows)
    conversions = Counter(row.get("status", "") for row in conversion_rows)
    validations = Counter(row.get("status", "") for row in validation_rows)
    extractions = Counter(row.get("status", "") for row in extraction_rows)
    interoperability = Counter(
        row.get("status", "") for row in (interoperability_rows or [])
    )
    inconsistent_seg_spacing = sum(
        row.get("declared_vs_frame_spacing_consistent") == "NO"
        for row in (spacing_audit_rows or [])
    )
    pair_collections = {
        row.get("pair_id", ""): row.get("source_collection", "")
        for row in conversion_rows
        if row.get("pair_id") and row.get("source_collection")
    }
    pair_collections.update(
        {
            row.get("pair_id", ""): row.get("source_collection", "")
            for row in match_rows
            if row.get("pair_id")
            and row.get("source_collection")
            and row.get("validation_role") == "EXTERNAL_CLINICAL"
        }
    )
    collection_results: dict[str, dict[str, int]] = {}
    for collection in sorted(set(pair_collections.values())):
        pair_ids = {
            pair_id
            for pair_id, source_collection in pair_collections.items()
            if source_collection == collection
        }
        collection_results[collection] = {
            "pairs": len(pair_ids),
            "conversion_success": sum(
                row.get("pair_id") in pair_ids and row.get("status") == "SUCCESS"
                for row in conversion_rows
            ),
            "position_validation_pass": sum(
                row.get("pair_id") in pair_ids and row.get("status") == "PASS"
                for row in validation_rows
            ),
            "position_validation_exact": sum(
                row.get("pair_id") in pair_ids
                and row.get("status") == "PASS"
                and row.get("exact_match") == "YES"
                for row in validation_rows
            ),
            "pydicom_seg_pass": sum(
                row.get("pair_id") in pair_ids and row.get("status") == "PASS"
                for row in (interoperability_rows or [])
            ),
            "pydicom_seg_failed": sum(
                row.get("pair_id") in pair_ids and row.get("status") == "FAILED"
                for row in (interoperability_rows or [])
            ),
            "pydicom_seg_discrepant": sum(
                row.get("pair_id") in pair_ids
                and row.get("status") == "DISCREPANT"
                for row in (interoperability_rows or [])
            ),
            "inconsistent_seg_spacing": sum(
                row.get("pair_id") in pair_ids
                and row.get("declared_vs_frame_spacing_consistent") == "NO"
                for row in (spacing_audit_rows or [])
            ),
            "extraction_success": sum(
                row.get("pair_id") in pair_ids and row.get("status") == "SUCCESS"
                for row in extraction_rows
            ),
        }
    external_pairs = [
        row for row in match_rows if row.get("validation_role") == "EXTERNAL_CLINICAL"
    ]
    external_patients = {
        row.get("seg_patient_id", "") for row in external_pairs if row.get("seg_patient_id")
    }
    exact_validations = sum(
        row.get("status") == "PASS" and row.get("exact_match") == "YES"
        for row in validation_rows
    )
    all_exact_matched = match_statuses.get("MATCHED_EXACT_UID", 0) == len(match_rows)
    no_decoder_failure = validations.get("PASS", 0) == len(validation_rows)
    extraction_matches_validation = extractions.get("SUCCESS", 0) == exact_validations
    status = "PASS" if (
        manifest_comparison.get("status") == "PASS"
        and not inventory.get("read_errors")
        and all_exact_matched
        and no_decoder_failure
        and extraction_matches_validation
    ) else "FAIL"
    return {
        "status": status,
        "manifest": manifest_comparison,
        "dicom_files": len(inventory.get("dicom_files", [])),
        "ct_series": len(inventory.get("ct_rows", [])),
        "seg_objects": len({row.get("seg_file", "") for row in inventory.get("seg_rows", [])}),
        "read_errors": len(inventory.get("read_errors", [])),
        "match_statuses": dict(match_statuses),
        "validation_roles": dict(roles),
        "external_clinical_patients": len(external_patients),
        "external_clinical_pairs": len(external_pairs),
        "conversion_statuses": dict(conversions),
        "independent_validation_statuses": dict(validations),
        "independent_exact_matches": exact_validations,
        "pydicom_seg_interoperability_statuses": dict(interoperability),
        "inconsistent_declared_seg_spacing_objects": inconsistent_seg_spacing,
        "collection_results": collection_results,
        "extraction_statuses": dict(extractions),
        "long_matrix_rows": (
            extractions.get("SUCCESS", 0) * EXPECTED_ORIGINAL_FEATURE_COUNT
        ),
    }


def write_summary_reports(output_root: Path, summary: dict[str, Any]) -> None:
    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "external_validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest = summary["manifest"]
    collection_lines = [
        "| Collection | Pairs | Conversion success | Position-aware exact | "
        "pydicom-seg pass/failed/discrepant | Inconsistent SEG spacing | "
        "PyRadiomics success |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for collection, results in summary.get("collection_results", {}).items():
        collection_lines.append(
            f"| {collection} | {results['pairs']} | "
            f"{results['conversion_success']} | "
            f"{results['position_validation_exact']} | "
            f"{results['pydicom_seg_pass']}/"
            f"{results['pydicom_seg_failed']}/"
            f"{results['pydicom_seg_discrepant']} | "
            f"{results['inconsistent_seg_spacing']} | "
            f"{results['extraction_success']} |"
        )
    lines = [
        "# QIN-LungCT-Seg External Technical Validation",
        "",
        f"Overall status: **{summary['status']}**.",
        "",
        "## Cohort Boundary",
        "",
        f"- Downloaded DICOM files: {summary['dicom_files']}",
        f"- Manifest series: {manifest['actual_series']}/{manifest['expected_series']}",
        f"- CT series: {summary['ct_series']}",
        f"- SEG objects: {summary['seg_objects']}",
        f"- External clinical patients: {summary['external_clinical_patients']}",
        f"- External clinical SEG pairs: {summary['external_clinical_pairs']}",
        f"- Validation roles: {summary['validation_roles']}",
        "",
        "## Technical Yield",
        "",
        f"- Match statuses: {summary['match_statuses']}",
        f"- Conversion statuses: {summary['conversion_statuses']}",
        f"- Independent validation statuses: {summary['independent_validation_statuses']}",
        f"- Exact independent-decoder matches: {summary['independent_exact_matches']}",
        f"- pydicom-seg interoperability statuses: {summary['pydicom_seg_interoperability_statuses']}",
        f"- SEG objects with inconsistent declared z-spacing: {summary['inconsistent_declared_seg_spacing_objects']}",
        f"- PyRadiomics statuses: {summary['extraction_statuses']}",
        f"- Expected long-matrix rows: {summary['long_matrix_rows']}",
        "",
        "## Collection-Specific Results",
        "",
        *collection_lines,
        "",
        "## Interpretation Boundary",
        "",
        "This is cross-collection technical validation of DICOM SEG transfer and radiomics readiness. It is not radiologist re-annotation, clinical contour validation, outcome validation, or biomarker validation.",
        "",
    ]
    (reports_dir / "external_validation_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


EXTERNAL_PUBLIC_TABLE_SPECS = [
    {
        "input": "external_ct_series_metadata.csv",
        "output": "external_ct_series_metadata_public.csv",
        "path_columns": ["series_dir", "representative_file", "sop_instance_uids_sample"],
        "drop_columns": ["series_dir", "representative_file", "sop_instance_uids_sample"],
    },
    {
        "input": "external_seg_metadata.csv",
        "output": "external_seg_metadata_public.csv",
        "path_columns": ["seg_file", "read_error"],
        "drop_columns": ["seg_file"],
    },
    {
        "input": "external_ct_seg_match_table.csv",
        "output": "external_ct_seg_match_table_public.csv",
        "path_columns": ["seg_file"],
        "drop_columns": ["seg_file"],
    },
    {
        "input": "external_seg_conversion_status.csv",
        "output": "external_seg_conversion_status_public.csv",
        "path_columns": ["seg_file", "image_path", "mask_path", "error"],
        "drop_columns": ["seg_file", "image_path", "mask_path"],
    },
    {
        "input": "external_pydicom_seg_interoperability.csv",
        "output": "external_pydicom_seg_interoperability_public.csv",
        "path_columns": ["error"],
    },
    {
        "input": "external_seg_spacing_interoperability_audit.csv",
        "output": "external_seg_spacing_interoperability_audit_public.csv",
        "path_columns": ["pydicom_seg_error"],
    },
    {
        "input": "external_independent_seg_validation.csv",
        "output": "external_independent_seg_validation_public.csv",
        "path_columns": ["error"],
    },
    {
        "input": "external_patient_overlay_audit.csv",
        "output": "external_patient_overlay_audit_public.csv",
        "path_columns": ["overlay_file"],
        "drop_columns": ["overlay_file"],
    },
    {
        "input": "external_pyradiomics_extraction_status.csv",
        "output": "external_pyradiomics_extraction_status_public.csv",
        "path_columns": ["image_path", "mask_path", "warning", "error"],
        "drop_columns": ["image_path", "mask_path"],
    },
    {
        "input": "external_pyradiomics_features_wide.csv",
        "output": "external_pyradiomics_features_wide_public.csv",
        "path_columns": ["image_path", "mask_path"],
        "drop_columns": ["image_path", "mask_path"],
    },
    {
        "input": "external_pyradiomics_features_long.csv",
        "output": "external_pyradiomics_features_long_public.csv",
        "path_columns": [],
    },
]


def write_external_public_tables(
    output_root: Path,
    specs: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    import pandas as pd

    try:
        from .workflow_public_tables import publicize_dataframe
    except ImportError:
        from workflow_public_tables import publicize_dataframe

    tables_dir = output_root / "tables"
    public_dir = output_root / "public_tables"
    public_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    for spec in specs or EXTERNAL_PUBLIC_TABLE_SPECS:
        source = tables_dir / str(spec["input"])
        if not source.exists():
            raise FileNotFoundError(source)
        frame = pd.read_csv(source)
        public = publicize_dataframe(
            frame, list(spec.get("path_columns", []))
        )
        drop_columns = [
            column
            for column in spec.get("drop_columns", [])
            if column in public.columns
        ]
        if drop_columns:
            public = public.drop(columns=drop_columns)
        selected_columns = spec.get("columns")
        if selected_columns:
            public = public[
                [column for column in selected_columns if column in public.columns]
            ]
        destination = public_dir / str(spec["output"])
        public.to_csv(destination, index=False)
        manifest_rows.append(
            {
                "public_table": destination.name,
                "row_count": len(public),
                "column_count": len(public.columns),
                "source_table": source.name,
            }
        )
    pd.DataFrame(manifest_rows).to_csv(
        public_dir / "external_public_table_manifest.csv", index=False
    )
    return manifest_rows


def run(
    data_root: Path = DEFAULT_DATA_ROOT,
    tcia_manifest: Path = DEFAULT_TCIA_MANIFEST,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> dict[str, Any]:
    tables_dir = output_root / "tables"
    public_dir = output_root / "public_tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    public_dir.mkdir(parents=True, exist_ok=True)

    inventory = inventory_dicom(data_root)
    expected_series = read_tcia_series_uids(tcia_manifest)
    manifest_comparison = compare_series_uid_sets(
        expected_series, inventory["actual_series_uids"]
    )
    primary_uids = {
        row.get("SeriesInstanceUID", "")
        for row in read_csv(PRIMARY_CT_TABLE)
        if row.get("SeriesInstanceUID")
    }
    matches = build_annotated_matches(
        inventory["ct_rows"], inventory["seg_rows"], primary_uids
    )
    external_pairs = select_external_clinical_pairs(matches)

    metadata_module = _load_numbered_script(
        "02_dicom_metadata_audit.py", "qin_external_metadata_fields"
    )
    matching_module = _load_numbered_script(
        "03_ct_seg_matching_audit.py", "qin_external_matching_fields"
    )
    write_csv(
        tables_dir / "external_ct_series_metadata.csv",
        inventory["ct_rows"],
        ["source_collection"] + metadata_module.CT_FIELDS,
    )
    write_csv(
        tables_dir / "external_seg_metadata.csv",
        inventory["seg_rows"],
        ["source_collection"] + metadata_module.SEG_FIELDS,
    )
    write_csv(
        tables_dir / "external_ct_seg_match_table.csv",
        matches,
        matching_module.MATCH_FIELDS + ["source_collection", "validation_role"],
    )
    write_csv(
        tables_dir / "external_dicom_read_errors.csv",
        inventory["read_errors"],
        ["file", "error"],
    )
    (tables_dir / "external_manifest_comparison.json").write_text(
        json.dumps(manifest_comparison, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    conversions = convert_external_pairs(
        external_pairs, inventory["ct_rows"], output_root
    )
    run_independent_validation(output_root)
    validations = read_csv(tables_dir / "external_independent_seg_validation.csv")
    extractions = run_external_radiomics(output_root)
    interoperability = read_csv(
        tables_dir / "external_pydicom_seg_interoperability.csv"
    )
    spacing_audit = read_csv(
        tables_dir / "external_seg_spacing_interoperability_audit.csv"
    )
    summary = build_summary(
        manifest_comparison,
        inventory,
        matches,
        conversions,
        validations,
        extractions,
        interoperability,
        spacing_audit,
    )
    write_summary_reports(output_root, summary)
    write_external_public_tables(output_root)
    (public_dir / "external_validation_summary_public.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
