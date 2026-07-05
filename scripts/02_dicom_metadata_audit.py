#!/usr/bin/env python3
from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from audit_utils import (
    DATA_RAW,
    LOGS,
    TABLES,
    classify_dicom_dataset,
    dcmread_metadata,
    dicom_value,
    discover_candidate_dicom_files,
    ensure_project_dirs,
    get_attr,
    referenced_series_uid_from_seg,
    referenced_sop_instances_from_seg,
    safe_str,
    segment_rows_from_seg,
    setup_file_logger,
    write_csv,
)


CT_FIELDS = [
    "PatientID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "Modality",
    "SeriesDescription",
    "Manufacturer",
    "KVP",
    "SliceThickness",
    "ReconstructionDiameter",
    "ConvolutionKernel",
    "PixelSpacing",
    "Rows",
    "Columns",
    "number_of_slices",
    "image_orientation",
    "image_position_range",
    "z_spacing_estimated",
    "series_dir",
    "representative_file",
    "dicom_file_count",
    "readable_file_count",
    "sop_instance_uids_sample",
]

SEG_FIELDS = [
    "seg_file",
    "PatientID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "ReferencedSeriesInstanceUID",
    "segment_number",
    "segment_label",
    "segment_algorithm_type",
    "referenced_sop_instances",
    "referenced_sop_instance_count_sampled",
    "Rows",
    "Columns",
    "PixelSpacing",
    "NumberOfFrames",
    "dicom_seg_readable",
    "read_error",
]


def numeric_list(value: Any) -> list[float]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        value = str(value).replace(",", "\\").split("\\")
    output = []
    for item in value:
        try:
            output.append(float(item))
        except (TypeError, ValueError):
            continue
    return output


def image_position(ds: Any) -> list[float]:
    return numeric_list(get_attr(ds, "ImagePositionPatient", []))


def z_spacing(positions: list[list[float]]) -> str:
    z_values = sorted({round(pos[2], 6) for pos in positions if len(pos) >= 3})
    if len(z_values) < 2:
        return ""
    diffs = [abs(b - a) for a, b in zip(z_values[:-1], z_values[1:]) if abs(b - a) > 1e-6]
    if not diffs:
        return ""
    return f"{statistics.median(diffs):.6g}"


def position_range(positions: list[list[float]]) -> str:
    z_values = [pos[2] for pos in positions if len(pos) >= 3]
    if not z_values:
        return ""
    return f"{min(z_values):.6g} to {max(z_values):.6g}"


def common_parent(paths: list[Path]) -> str:
    if not paths:
        return ""
    try:
        import os

        return os.path.commonpath([str(path.parent) for path in paths])
    except Exception:
        return str(paths[0].parent)


def build_ct_rows(ct_items: list[tuple[Path, Any]]) -> list[dict[str, str]]:
    grouped: dict[str, list[tuple[Path, Any]]] = defaultdict(list)
    for path, ds in ct_items:
        grouped[dicom_value(ds, "SeriesInstanceUID")].append((path, ds))
    rows = []
    for series_uid, items in sorted(grouped.items(), key=lambda item: item[0]):
        paths = [path for path, _ in items]
        datasets = [ds for _, ds in items]
        first = datasets[0]
        positions = [image_position(ds) for ds in datasets]
        sop_uids = [dicom_value(ds, "SOPInstanceUID") for ds in datasets if dicom_value(ds, "SOPInstanceUID")]
        rows.append(
            {
                "PatientID": dicom_value(first, "PatientID"),
                "StudyInstanceUID": dicom_value(first, "StudyInstanceUID"),
                "SeriesInstanceUID": series_uid,
                "Modality": dicom_value(first, "Modality"),
                "SeriesDescription": dicom_value(first, "SeriesDescription"),
                "Manufacturer": dicom_value(first, "Manufacturer"),
                "KVP": dicom_value(first, "KVP"),
                "SliceThickness": dicom_value(first, "SliceThickness"),
                "ReconstructionDiameter": dicom_value(first, "ReconstructionDiameter"),
                "ConvolutionKernel": dicom_value(first, "ConvolutionKernel"),
                "PixelSpacing": dicom_value(first, "PixelSpacing"),
                "Rows": dicom_value(first, "Rows"),
                "Columns": dicom_value(first, "Columns"),
                "number_of_slices": safe_str(len(sop_uids) or len(items)),
                "image_orientation": dicom_value(first, "ImageOrientationPatient"),
                "image_position_range": position_range(positions),
                "z_spacing_estimated": z_spacing(positions),
                "series_dir": common_parent(paths),
                "representative_file": safe_str(paths[0]),
                "dicom_file_count": safe_str(len(items)),
                "readable_file_count": safe_str(len(items)),
                "sop_instance_uids_sample": ";".join(sop_uids[:20]),
            }
        )
    return rows


def build_seg_rows(seg_items: list[tuple[Path, Any]], read_errors: dict[str, str]) -> list[dict[str, str]]:
    rows = []
    for path, ds in seg_items:
        referenced_uids = referenced_sop_instances_from_seg(ds)
        base = {
            "seg_file": safe_str(path),
            "PatientID": dicom_value(ds, "PatientID"),
            "StudyInstanceUID": dicom_value(ds, "StudyInstanceUID"),
            "SeriesInstanceUID": dicom_value(ds, "SeriesInstanceUID"),
            "ReferencedSeriesInstanceUID": referenced_series_uid_from_seg(ds),
            "referenced_sop_instances": ";".join(referenced_uids),
            "referenced_sop_instance_count_sampled": safe_str(len(referenced_uids)),
            "Rows": dicom_value(ds, "Rows"),
            "Columns": dicom_value(ds, "Columns"),
            "PixelSpacing": dicom_value(ds, "PixelSpacing"),
            "NumberOfFrames": dicom_value(ds, "NumberOfFrames"),
            "dicom_seg_readable": "YES",
            "read_error": read_errors.get(str(path), ""),
        }
        for segment in segment_rows_from_seg(ds):
            rows.append({**base, **segment})
    return rows


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("dicom_metadata_audit", LOGS / "dicom_metadata_audit.txt")
    logger.info("# DICOM Metadata Audit")
    files = discover_candidate_dicom_files(DATA_RAW)
    logger.info("Candidate files under %s: %s", DATA_RAW, len(files))
    ct_items: list[tuple[Path, Any]] = []
    seg_items: list[tuple[Path, Any]] = []
    read_errors: dict[str, str] = {}
    try:
        import pydicom  # noqa: F401
    except Exception as exc:
        logger.info("BLOCKED: pydicom is unavailable: %s: %s", type(exc).__name__, exc)
        write_csv(TABLES / "ct_series_metadata.csv", [], CT_FIELDS)
        write_csv(TABLES / "seg_metadata.csv", [], SEG_FIELDS)
        return 0
    for path in files:
        try:
            ds = dcmread_metadata(path, stop_before_pixels=True)
            kind = classify_dicom_dataset(ds)
            if kind == "CT":
                ct_items.append((path, ds))
            elif kind == "SEG":
                seg_items.append((path, ds))
        except Exception as exc:
            read_errors[str(path)] = f"{type(exc).__name__}: {exc}"
    ct_rows = build_ct_rows(ct_items)
    seg_rows = build_seg_rows(seg_items, read_errors)
    logger.info("Readable CT instances: %s", len(ct_items))
    logger.info("CT series: %s", len(ct_rows))
    logger.info("SEG files: %s", len({str(path) for path, _ in seg_items}))
    logger.info("Non-readable or non-DICOM files with errors: %s", len(read_errors))
    for path, error in list(read_errors.items())[:50]:
        logger.info("Read error: %s | %s", path, error)
    write_csv(TABLES / "ct_series_metadata.csv", ct_rows, CT_FIELDS)
    write_csv(TABLES / "seg_metadata.csv", seg_rows, SEG_FIELDS)
    print(f"Wrote {TABLES / 'ct_series_metadata.csv'}")
    print(f"Wrote {TABLES / 'seg_metadata.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
