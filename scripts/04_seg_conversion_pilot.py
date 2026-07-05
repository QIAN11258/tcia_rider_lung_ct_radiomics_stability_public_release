#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from audit_utils import DATA_PROCESSED, DATA_RAW, FIGURES, LOGS, TABLES, ensure_project_dirs, read_csv, safe_str, setup_file_logger, write_csv


STATUS_FIELDS = [
    "pair_id",
    "PatientID",
    "ct_series_uid",
    "seg_file",
    "status",
    "conversion_backend",
    "image_path",
    "mask_path",
    "overlay_png",
    "size_match",
    "spacing_match",
    "origin_match",
    "direction_match",
    "error",
]

MATCHED_STATUSES = {"MATCHED_EXACT_UID", "MATCHED_STUDY_PATIENT_GEOMETRY"}


def missing_required_modules() -> list[str]:
    required = ["pydicom", "SimpleITK", "numpy"]
    missing = []
    for module in required:
        if importlib.util.find_spec(module) is None:
            missing.append(module)
    return missing


def module_available(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def matched_pairs() -> list[dict[str, str]]:
    rows = read_csv(TABLES / "ct_seg_match_table.csv")
    return [row for row in rows if row.get("match_status") in MATCHED_STATUSES and row.get("matched_ct_series_uid")]


def ct_metadata_by_uid() -> dict[str, dict[str, str]]:
    rows = read_csv(TABLES / "ct_series_metadata.csv")
    return {row.get("SeriesInstanceUID", ""): row for row in rows}


def find_ct_files(series_uid: str, series_dir: str) -> list[Path]:
    import pydicom

    roots = []
    if series_dir:
        path = Path(series_dir)
        if path.exists():
            roots.append(path)
    if not roots:
        roots.append(DATA_RAW)
    output = []
    for root in roots:
        for path in sorted(root.rglob("*") if root.is_dir() else [root]):
            if not path.is_file():
                continue
            try:
                ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
                if safe_str(getattr(ds, "SeriesInstanceUID", "")) == series_uid and safe_str(getattr(ds, "Modality", "")).upper() == "CT":
                    output.append(path)
            except Exception:
                continue
    return sort_ct_files(output)


def sort_ct_files(paths: list[Path]) -> list[Path]:
    import pydicom

    keyed = []
    for path in paths:
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            instance = getattr(ds, "InstanceNumber", None)
            position = getattr(ds, "ImagePositionPatient", None)
            z = float(position[2]) if position is not None and len(position) >= 3 else None
            key = (0, z) if z is not None else (1, int(instance) if instance is not None else str(path))
            keyed.append((key, path))
        except Exception:
            keyed.append(((2, str(path)), path))
    return [path for _, path in sorted(keyed, key=lambda item: item[0])]


def read_ct_image(ct_files: list[Path]):
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(path) for path in ct_files])
    return reader.Execute()


def ct_sop_index(ct_files: list[Path]) -> dict[str, int]:
    import pydicom

    mapping = {}
    for index, path in enumerate(ct_files):
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        sop_uid = safe_str(getattr(ds, "SOPInstanceUID", ""))
        if sop_uid:
            mapping[sop_uid] = index
    return mapping


def frame_segment_number(frame_group: Any) -> str:
    for item in getattr(frame_group, "SegmentIdentificationSequence", []) or []:
        value = safe_str(getattr(item, "ReferencedSegmentNumber", ""))
        if value:
            return value
    return ""


def frame_source_sop_uid(frame_group: Any) -> str:
    for derivation in getattr(frame_group, "DerivationImageSequence", []) or []:
        for source in getattr(derivation, "SourceImageSequence", []) or []:
            value = safe_str(getattr(source, "ReferencedSOPInstanceUID", ""))
            if value:
                return value
    return ""


def first_segment_number(ds: Any) -> str:
    for segment in getattr(ds, "SegmentSequence", []) or []:
        value = safe_str(getattr(segment, "SegmentNumber", ""))
        if value:
            return value
    return "1"


def decode_seg_mask(seg_file: Path, ct_files: list[Path], ct_image: Any):
    import numpy as np
    import pydicom
    import SimpleITK as sitk

    ds = pydicom.dcmread(str(seg_file), force=True)
    pixel_array = ds.pixel_array
    if pixel_array.ndim == 2:
        pixel_array = pixel_array[np.newaxis, :, :]
    if pixel_array.ndim != 3:
        raise ValueError(f"Expected SEG pixel_array with 2 or 3 dimensions, got shape {pixel_array.shape}")
    depth = ct_image.GetSize()[2]
    height = ct_image.GetSize()[1]
    width = ct_image.GetSize()[0]
    if pixel_array.shape[1] != height or pixel_array.shape[2] != width:
        raise ValueError(
            f"SEG rows/columns {pixel_array.shape[1:]} do not match CT size {(height, width)}"
        )
    mask_array = np.zeros((depth, height, width), dtype=np.uint8)
    selected_segment = first_segment_number(ds)
    frame_groups = list(getattr(ds, "PerFrameFunctionalGroupsSequence", []) or [])
    sop_to_index = ct_sop_index(ct_files)
    mapped_frames = 0
    sequential_frames = []
    for frame_index in range(pixel_array.shape[0]):
        frame_group = frame_groups[frame_index] if frame_index < len(frame_groups) else None
        if frame_group is not None:
            segment_number = frame_segment_number(frame_group)
            if segment_number and segment_number != selected_segment:
                continue
            sop_uid = frame_source_sop_uid(frame_group)
            if sop_uid and sop_uid in sop_to_index:
                mask_array[sop_to_index[sop_uid]] = (pixel_array[frame_index] > 0).astype(np.uint8)
                mapped_frames += 1
                continue
        sequential_frames.append(frame_index)
    if mapped_frames == 0:
        if len(sequential_frames) != depth:
            raise ValueError(
                f"Could not map SEG frames to CT slices by referenced SOP UID; frames={len(sequential_frames)}, CT depth={depth}"
            )
        for slice_index, frame_index in enumerate(sequential_frames):
            mask_array[slice_index] = (pixel_array[frame_index] > 0).astype(np.uint8)
    mask = sitk.GetImageFromArray(mask_array)
    mask.CopyInformation(ct_image)
    return mask


def same_tuple(a: tuple[float, ...], b: tuple[float, ...], tolerance: float = 1e-5) -> str:
    if len(a) != len(b):
        return "NO"
    for left, right in zip(a, b):
        if abs(float(left) - float(right)) > tolerance:
            return "NO"
    return "YES"


def write_overlay(ct_image: Any, mask_image: Any, path: Path) -> str:
    if not module_available("matplotlib") or not module_available("numpy") or not module_available("SimpleITK"):
        return ""
    import matplotlib.pyplot as plt
    import numpy as np
    import SimpleITK as sitk

    ct = sitk.GetArrayFromImage(ct_image)
    mask = sitk.GetArrayFromImage(mask_image)
    if mask.max() > 0:
        slice_index = int(np.argmax(mask.reshape(mask.shape[0], -1).sum(axis=1)))
    else:
        slice_index = ct.shape[0] // 2
    image = ct[slice_index].astype(float)
    low, high = np.percentile(image, [1, 99])
    if high > low:
        image = np.clip((image - low) / (high - low), 0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(image, cmap="gray")
    plt.imshow(np.ma.masked_where(mask[slice_index] == 0, mask[slice_index]), cmap="autumn", alpha=0.45)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0)
    plt.close()
    return str(path)


def blocked_row(reason: str) -> dict[str, str]:
    return {
        "pair_id": "",
        "PatientID": "",
        "ct_series_uid": "",
        "seg_file": "",
        "status": "BLOCKED",
        "conversion_backend": "",
        "image_path": "",
        "mask_path": "",
        "overlay_png": "",
        "size_match": "",
        "spacing_match": "",
        "origin_match": "",
        "direction_match": "",
        "error": reason,
    }


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("seg_conversion_pilot", LOGS / "seg_conversion_pilot.txt")
    logger.info("# DICOM SEG Conversion Pilot")
    out_dir = DATA_PROCESSED / "pilot_nifti"
    overlay_dir = FIGURES / "pilot_overlay_png"
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    pairs = matched_pairs()[:10]
    logger.info("Matched pairs selected for pilot: %s", len(pairs))
    logger.info("Optional highdicom available: %s", module_available("highdicom"))
    logger.info("Optional pydicom_seg available: %s", module_available("pydicom_seg"))
    missing = missing_required_modules()
    if missing:
        reason = "Missing required modules for conversion: " + ", ".join(missing)
        logger.info("BLOCKED: %s", reason)
        rows = [blocked_row(reason)] if not pairs else []
        for index, pair in enumerate(pairs, start=1):
            rows.append({**blocked_row(reason), "pair_id": str(index), "PatientID": pair.get("seg_patient_id", ""), "ct_series_uid": pair.get("matched_ct_series_uid", ""), "seg_file": pair.get("seg_file", "")})
        write_csv(TABLES / "seg_conversion_pilot_status.csv", rows, STATUS_FIELDS)
        return 0
    if not pairs:
        reason = "No matched CT-SEG pairs available from ct_seg_match_table.csv"
        logger.info("BLOCKED: %s", reason)
        write_csv(TABLES / "seg_conversion_pilot_status.csv", [blocked_row(reason)], STATUS_FIELDS)
        return 0
    import SimpleITK as sitk

    ct_by_uid = ct_metadata_by_uid()
    status_rows = []
    for index, pair in enumerate(pairs, start=1):
        patient_id = pair.get("seg_patient_id") or pair.get("matched_ct_patient_id")
        ct_uid = pair.get("matched_ct_series_uid", "")
        seg_file = Path(pair.get("seg_file", ""))
        pair_id = f"pilot_{index:02d}"
        base = {
            "pair_id": pair_id,
            "PatientID": patient_id,
            "ct_series_uid": ct_uid,
            "seg_file": str(seg_file),
            "conversion_backend": "pydicom+SimpleITK",
            "image_path": "",
            "mask_path": "",
            "overlay_png": "",
            "size_match": "",
            "spacing_match": "",
            "origin_match": "",
            "direction_match": "",
        }
        try:
            if not seg_file.exists():
                raise FileNotFoundError(f"SEG file not found: {seg_file}")
            ct_meta = ct_by_uid.get(ct_uid, {})
            ct_files = find_ct_files(ct_uid, ct_meta.get("series_dir", ""))
            if not ct_files:
                raise FileNotFoundError(f"No CT DICOM files found for series {ct_uid}")
            ct_image = read_ct_image(ct_files)
            mask_image = decode_seg_mask(seg_file, ct_files, ct_image)
            image_path = out_dir / f"{pair_id}_ct.nii.gz"
            mask_path = out_dir / f"{pair_id}_mask.nii.gz"
            sitk.WriteImage(ct_image, str(image_path))
            sitk.WriteImage(mask_image, str(mask_path))
            overlay_path = overlay_dir / f"{pair_id}_overlay.png"
            overlay = write_overlay(ct_image, mask_image, overlay_path)
            status_rows.append(
                {
                    **base,
                    "status": "SUCCESS",
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "overlay_png": overlay,
                    "size_match": "YES" if ct_image.GetSize() == mask_image.GetSize() else "NO",
                    "spacing_match": same_tuple(ct_image.GetSpacing(), mask_image.GetSpacing()),
                    "origin_match": same_tuple(ct_image.GetOrigin(), mask_image.GetOrigin()),
                    "direction_match": same_tuple(ct_image.GetDirection(), mask_image.GetDirection()),
                    "error": "",
                }
            )
            logger.info("SUCCESS %s %s", pair_id, ct_uid)
        except Exception as exc:
            status_rows.append({**base, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
            logger.info("FAILED %s %s: %s: %s", pair_id, ct_uid, type(exc).__name__, exc)
    write_csv(TABLES / "seg_conversion_pilot_status.csv", status_rows, STATUS_FIELDS)
    print(f"Wrote {TABLES / 'seg_conversion_pilot_status.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
