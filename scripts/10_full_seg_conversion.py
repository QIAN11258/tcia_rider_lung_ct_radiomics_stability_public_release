#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from audit_utils import DATA_PROCESSED, FIGURES, LOGS, TABLES, ensure_project_dirs, read_csv, setup_file_logger, write_csv
from step1_utils import (
    pair_output_stem,
    parse_date_from_series_dir,
    reconstruction_setting_label,
    standardize_kernel,
    standardize_slice_thickness,
)


STATUS_FIELDS = [
    "pair_id",
    "patient_id",
    "study_uid",
    "ct_series_uid",
    "seg_series_uid",
    "seg_file",
    "match_status",
    "study_date",
    "slice_thickness",
    "slice_thickness_label",
    "kernel_raw",
    "kernel_label",
    "reconstruction_setting_label",
    "conversion_backend",
    "image_path",
    "mask_path",
    "overlay_png",
    "size_match",
    "spacing_match",
    "origin_match",
    "direction_match",
    "mask_voxel_count",
    "status",
    "error",
]


def load_pilot_module() -> Any:
    path = Path(__file__).resolve().parent / "04_seg_conversion_pilot.py"
    spec = importlib.util.spec_from_file_location("seg_conversion_pilot_step1", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load pilot conversion module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact_matched_pairs() -> list[dict[str, str]]:
    rows = read_csv(TABLES / "ct_seg_match_table.csv")
    return [row for row in rows if row.get("match_status") == "MATCHED_EXACT_UID" and row.get("matched_ct_series_uid")]


def ct_metadata_by_uid() -> dict[str, dict[str, str]]:
    rows = read_csv(TABLES / "ct_series_metadata.csv")
    return {row.get("SeriesInstanceUID", ""): row for row in rows if row.get("SeriesInstanceUID")}


def base_row(index: int, pair: dict[str, str], ct_meta: dict[str, str]) -> dict[str, str]:
    patient_id = pair.get("seg_patient_id") or pair.get("matched_ct_patient_id")
    ct_uid = pair.get("matched_ct_series_uid", "")
    slice_raw = ct_meta.get("SliceThickness", "")
    kernel_raw = ct_meta.get("ConvolutionKernel", "")
    slice_label = standardize_slice_thickness(slice_raw)
    kernel_label = standardize_kernel(kernel_raw)
    return {
        "pair_id": f"full_{index:04d}",
        "patient_id": patient_id,
        "study_uid": pair.get("matched_ct_study_uid") or pair.get("seg_study_uid", ""),
        "ct_series_uid": ct_uid,
        "seg_series_uid": pair.get("seg_series_uid", ""),
        "seg_file": pair.get("seg_file", ""),
        "match_status": pair.get("match_status", ""),
        "study_date": parse_date_from_series_dir(ct_meta.get("series_dir", "")),
        "slice_thickness": slice_raw,
        "slice_thickness_label": slice_label,
        "kernel_raw": kernel_raw,
        "kernel_label": kernel_label,
        "reconstruction_setting_label": reconstruction_setting_label(slice_label, kernel_label),
        "conversion_backend": "pydicom+SimpleITK",
        "image_path": "",
        "mask_path": "",
        "overlay_png": "",
        "size_match": "",
        "spacing_match": "",
        "origin_match": "",
        "direction_match": "",
        "mask_voxel_count": "",
        "status": "",
        "error": "",
    }


def blocked_rows(reason: str, pairs: list[dict[str, str]], ct_by_uid: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    rows = []
    for index, pair in enumerate(pairs, start=1):
        row = base_row(index, pair, ct_by_uid.get(pair.get("matched_ct_series_uid", ""), {}))
        row["status"] = "BLOCKED"
        row["error"] = reason
        rows.append(row)
    if not rows:
        rows.append({field: "" for field in STATUS_FIELDS} | {"status": "BLOCKED", "error": reason})
    return rows


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("full_seg_conversion", LOGS / "full_seg_conversion.txt")
    logger.info("# Full DICOM SEG Conversion")
    pilot = load_pilot_module()
    missing = pilot.missing_required_modules()
    pairs = exact_matched_pairs()
    ct_by_uid = ct_metadata_by_uid()
    logger.info("Exact CT-SEG pairs selected: %s", len(pairs))
    all_match_rows = read_csv(TABLES / "ct_seg_match_table.csv")
    excluded = len([row for row in all_match_rows if row.get("match_status") != "MATCHED_EXACT_UID"])
    logger.info("Non-exact pairs excluded from Step 1 conversion: %s", excluded)

    if missing:
        reason = "Missing required modules for conversion: " + ", ".join(missing)
        logger.info("BLOCKED: %s", reason)
        write_csv(TABLES / "full_seg_conversion_status.csv", blocked_rows(reason, pairs, ct_by_uid), STATUS_FIELDS)
        return 0
    if not pairs:
        reason = "No MATCHED_EXACT_UID rows available in ct_seg_match_table.csv"
        logger.info("BLOCKED: %s", reason)
        write_csv(TABLES / "full_seg_conversion_status.csv", blocked_rows(reason, pairs, ct_by_uid), STATUS_FIELDS)
        return 0

    import numpy as np
    import SimpleITK as sitk

    images_dir = DATA_PROCESSED / "full_nifti" / "images"
    masks_dir = DATA_PROCESSED / "full_nifti" / "masks"
    overlay_dir = FIGURES / "full_overlay_png"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    status_rows: list[dict[str, str]] = []
    overlay_success_count = 0
    for index, pair in enumerate(pairs, start=1):
        ct_uid = pair.get("matched_ct_series_uid", "")
        ct_meta = ct_by_uid.get(ct_uid, {})
        row = base_row(index, pair, ct_meta)
        stem = pair_output_stem(index, row["patient_id"], ct_uid, row["slice_thickness_label"], row["kernel_label"])
        image_path = images_dir / f"{stem}_image.nii.gz"
        mask_path = masks_dir / f"{stem}_mask.nii.gz"
        try:
            seg_file = Path(row["seg_file"])
            if not seg_file.exists():
                raise FileNotFoundError(f"SEG file not found: {seg_file}")
            if not ct_meta:
                raise KeyError(f"No CT metadata found for series {ct_uid}")
            ct_files = pilot.find_ct_files(ct_uid, ct_meta.get("series_dir", ""))
            if not ct_files:
                raise FileNotFoundError(f"No CT DICOM files found for series {ct_uid}")
            ct_image = pilot.read_ct_image(ct_files)
            mask_image = pilot.decode_seg_mask(seg_file, ct_files, ct_image)
            size_match = "YES" if ct_image.GetSize() == mask_image.GetSize() else "NO"
            spacing_match = pilot.same_tuple(ct_image.GetSpacing(), mask_image.GetSpacing())
            origin_match = pilot.same_tuple(ct_image.GetOrigin(), mask_image.GetOrigin())
            direction_match = pilot.same_tuple(ct_image.GetDirection(), mask_image.GetDirection())
            mask_voxels = int(np.count_nonzero(sitk.GetArrayViewFromImage(mask_image)))
            if size_match != "YES" or spacing_match != "YES" or origin_match != "YES" or direction_match != "YES":
                raise ValueError(
                    "Image-mask geometry mismatch: "
                    f"size={size_match}, spacing={spacing_match}, origin={origin_match}, direction={direction_match}"
                )
            if mask_voxels <= 0:
                raise ValueError("Converted mask has zero non-zero voxels")
            sitk.WriteImage(ct_image, str(image_path))
            sitk.WriteImage(mask_image, str(mask_path))
            overlay_png = ""
            if overlay_success_count < 20:
                overlay_png = pilot.write_overlay(ct_image, mask_image, overlay_dir / f"{stem}_overlay.png")
                overlay_success_count += 1
            row.update(
                {
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "overlay_png": overlay_png,
                    "size_match": size_match,
                    "spacing_match": spacing_match,
                    "origin_match": origin_match,
                    "direction_match": direction_match,
                    "mask_voxel_count": str(mask_voxels),
                    "status": "SUCCESS",
                    "error": "",
                }
            )
            logger.info("SUCCESS %s ct=%s mask_voxels=%s", row["pair_id"], ct_uid, mask_voxels)
        except Exception as exc:
            row.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
            logger.info("FAILED %s ct=%s: %s: %s", row["pair_id"], ct_uid, type(exc).__name__, exc)
        status_rows.append(row)
        if index % 10 == 0:
            write_csv(TABLES / "full_seg_conversion_status.csv", status_rows, STATUS_FIELDS)

    write_csv(TABLES / "full_seg_conversion_status.csv", status_rows, STATUS_FIELDS)
    logger.info("Conversion success: %s/%s", sum(row["status"] == "SUCCESS" for row in status_rows), len(status_rows))
    print(f"Wrote {TABLES / 'full_seg_conversion_status.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
