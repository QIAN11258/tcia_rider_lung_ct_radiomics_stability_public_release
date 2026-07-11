#!/usr/bin/env python3
"""Independent DICOM SEG validation and patient-level overlay audit."""

from __future__ import annotations

import argparse
import csv
from typing import Any
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONVERSION_TABLE = PROJECT_ROOT / "outputs" / "tables" / "full_seg_conversion_status.csv"
VALIDATION_TABLE = PROJECT_ROOT / "outputs" / "tables" / "independent_seg_validation.csv"
PUBLIC_VALIDATION_TABLE = (
    PROJECT_ROOT / "outputs" / "tables" / "workflow_public" / "independent_seg_validation_public.csv"
)
OVERLAY_TABLE = PROJECT_ROOT / "outputs" / "tables" / "patient_overlay_audit.csv"
PUBLIC_OVERLAY_TABLE = (
    PROJECT_ROOT / "outputs" / "tables" / "workflow_public" / "patient_overlay_audit_public.csv"
)
OVERLAY_DIR = PROJECT_ROOT / "outputs" / "figures" / "patient_overlay_png"
FIGURE_STEM = (
    PROJECT_ROOT / "manuscript_workflow_technical_note" / "figures" / "figure4_patient_level_overlay_audit"
)
QA_REPORT = PROJECT_ROOT / "outputs" / "reports" / "patient_overlay_qa.md"


VALIDATION_FIELDS = [
    "pair_id",
    "patient_id",
    "seg_series_uid",
    "custom_backend",
    "independent_backend",
    "reference_voxels",
    "comparator_voxels",
    "xor_voxels",
    "dice",
    "exact_match",
    "status",
    "error",
]

PUBLIC_VALIDATION_FIELDS = [
    "pair_id",
    "patient_id",
    "seg_series_uid",
    "custom_backend",
    "independent_backend",
    "reference_voxels",
    "comparator_voxels",
    "xor_voxels",
    "dice",
    "exact_match",
    "status",
]

OVERLAY_FIELDS = [
    "case_label",
    "patient_id",
    "pair_id",
    "reconstruction_setting_label",
    "mask_voxel_count",
    "overlay_file",
    "review_status",
]

PUBLIC_OVERLAY_FIELDS = [
    "case_label",
    "pair_id",
    "reconstruction_setting_label",
    "mask_voxel_count",
    "overlay_file",
    "review_status",
]


def compare_binary_masks(reference: Any, comparator: Any) -> dict[str, float | int | str]:
    import numpy as np

    reference_mask = np.asarray(reference) > 0
    comparator_mask = np.asarray(comparator) > 0
    if reference_mask.shape != comparator_mask.shape:
        raise ValueError(
            f"Mask shape mismatch: reference={reference_mask.shape}, comparator={comparator_mask.shape}"
        )

    reference_voxels = int(reference_mask.sum())
    comparator_voxels = int(comparator_mask.sum())
    intersection = int(np.logical_and(reference_mask, comparator_mask).sum())
    xor_voxels = int(np.logical_xor(reference_mask, comparator_mask).sum())
    denominator = reference_voxels + comparator_voxels
    dice = 1.0 if denominator == 0 else (2.0 * intersection) / denominator
    return {
        "reference_voxels": reference_voxels,
        "comparator_voxels": comparator_voxels,
        "xor_voxels": xor_voxels,
        "dice": dice,
        "exact_match": "YES" if xor_voxels == 0 else "NO",
    }


def map_frames_to_reference_grid(
    frame_pixels: Any,
    frame_positions: list[tuple[float, float, float]],
    reference_image: Any,
    index_tolerance: float = 0.01,
) -> Any:
    import numpy as np

    frames = np.asarray(frame_pixels)
    if frames.ndim == 2:
        frames = frames[np.newaxis, :, :]
    if frames.ndim != 3 or len(frames) != len(frame_positions):
        raise ValueError(
            f"Frame/position mismatch: frames={frames.shape}, positions={len(frame_positions)}"
        )
    width, height, depth = reference_image.GetSize()
    output = np.zeros((depth, height, width), dtype=np.uint8)
    frame_height, frame_width = frames.shape[1:]
    for frame, position in zip(frames, frame_positions):
        continuous = reference_image.TransformPhysicalPointToContinuousIndex(
            tuple(float(value) for value in position)
        )
        rounded = tuple(int(round(value)) for value in continuous)
        if any(abs(value - index) > index_tolerance for value, index in zip(continuous, rounded)):
            raise ValueError(
                f"Frame position does not map to the reference grid: position={position}, "
                f"continuous_index={continuous}"
            )
        x_index, y_index, z_index = rounded
        if (
            x_index < 0
            or y_index < 0
            or z_index < 0
            or x_index + frame_width > width
            or y_index + frame_height > height
            or z_index >= depth
        ):
            raise ValueError(
                f"Mapped frame is outside the reference grid: index={rounded}, "
                f"frame_size={(frame_width, frame_height)}, reference_size={(width, height, depth)}"
            )
        target = output[
            z_index,
            y_index : y_index + frame_height,
            x_index : x_index + frame_width,
        ]
        np.logical_or(target, frame > 0, out=target)
    return output


def decode_position_aware_mask(dataset: Any, reference_image: Any) -> Any:
    import numpy as np
    import SimpleITK as sitk

    pixels = dataset.pixel_array
    if pixels.ndim == 2:
        pixels = pixels[np.newaxis, :, :]
    segment_numbers = [
        int(getattr(segment, "SegmentNumber"))
        for segment in getattr(dataset, "SegmentSequence", []) or []
    ]
    if not segment_numbers:
        raise ValueError("SEG object has no SegmentSequence")
    selected_segment = min(segment_numbers)
    shared_groups = list(getattr(dataset, "SharedFunctionalGroupsSequence", []) or [])
    shared_identification = None
    if shared_groups:
        shared_identification = getattr(
            shared_groups[0], "SegmentIdentificationSequence", None
        )
    selected_frames = []
    positions: list[tuple[float, float, float]] = []
    frame_groups = list(getattr(dataset, "PerFrameFunctionalGroupsSequence", []) or [])
    for frame_index, frame_group in enumerate(frame_groups):
        identification = getattr(
            frame_group, "SegmentIdentificationSequence", shared_identification
        )
        if identification:
            frame_segment = int(
                getattr(identification[0], "ReferencedSegmentNumber")
            )
            if frame_segment != selected_segment:
                continue
        plane_positions = getattr(frame_group, "PlanePositionSequence", None)
        if not plane_positions:
            raise ValueError(f"SEG frame {frame_index} has no PlanePositionSequence")
        position = tuple(
            float(value) for value in plane_positions[0].ImagePositionPatient
        )
        if len(position) != 3:
            raise ValueError(f"Invalid frame position for frame {frame_index}: {position}")
        selected_frames.append(pixels[frame_index])
        positions.append(position)
    if not selected_frames:
        raise ValueError(f"No frames found for segment {selected_segment}")
    mapped = map_frames_to_reference_grid(
        np.asarray(selected_frames), positions, reference_image
    )
    image = sitk.GetImageFromArray(mapped)
    image.CopyInformation(reference_image)
    return image


def make_overlay_rgb(image: Any, mask: Any) -> Any:
    import numpy as np

    image_array = np.asarray(image, dtype=float)
    mask_array = np.asarray(mask) > 0
    if image_array.shape != mask_array.shape or image_array.ndim != 2:
        raise ValueError(
            f"Overlay inputs must be matching 2D arrays: image={image_array.shape}, mask={mask_array.shape}"
        )

    low, high = np.percentile(image_array, [1, 99])
    if high > low:
        gray = np.clip((image_array - low) / (high - low), 0, 1)
    else:
        gray = np.zeros_like(image_array, dtype=float)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[mask_array] = 0.45 * rgb[mask_array] + 0.55 * np.array([0.84, 0.14, 0.12])
    return np.round(rgb * 255).astype(np.uint8)


def select_patient_representatives(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("status") != "SUCCESS" or not row.get("patient_id"):
            continue
        patient_id = row["patient_id"]
        current = selected.get(patient_id)
        candidate_key = (int(row.get("mask_voxel_count") or 0), row.get("pair_id", ""))
        current_key = (
            int(current.get("mask_voxel_count") or 0),
            current.get("pair_id", ""),
        ) if current else None
        if current is None or candidate_key > current_key:
            selected[patient_id] = row
    return [selected[patient_id] for patient_id in sorted(selected)]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def validate_pair(row: dict[str, str], backend: str = "pydicom_seg") -> dict[str, Any]:
    import numpy as np
    import pydicom
    import pydicom_seg
    import SimpleITK as sitk

    result: dict[str, Any] = {
        "pair_id": row.get("pair_id", ""),
        "patient_id": row.get("patient_id", ""),
        "seg_series_uid": row.get("seg_series_uid", ""),
        "custom_backend": row.get("conversion_backend", "pydicom+SimpleITK"),
        "independent_backend": (
            "DICOM frame-position decoder"
            if backend == "position_aware"
            else f"pydicom-seg {getattr(pydicom_seg, '__version__', 'unknown')}"
        ),
        "reference_voxels": "",
        "comparator_voxels": "",
        "xor_voxels": "",
        "dice": "",
        "exact_match": "",
        "status": "",
        "error": "",
    }
    try:
        ct_image = sitk.ReadImage(row["image_path"])
        custom_mask = sitk.ReadImage(row["mask_path"])
        dataset = pydicom.dcmread(row["seg_file"])
        if backend == "position_aware":
            independent_image = decode_position_aware_mask(dataset, ct_image)
        elif backend == "pydicom_seg":
            independent_image = pydicom_seg.MultiClassReader().read(dataset).image
        else:
            raise ValueError(f"Unknown independent validation backend: {backend}")
        independent_mask = sitk.Resample(
            independent_image,
            ct_image,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        metrics = compare_binary_masks(
            sitk.GetArrayFromImage(custom_mask),
            sitk.GetArrayFromImage(independent_mask),
        )
        result.update(metrics)
        result["dice"] = f"{float(metrics['dice']):.6f}"
        result["status"] = "PASS" if metrics["exact_match"] == "YES" else "DISCREPANT"
    except Exception as exc:
        result["status"] = "FAILED"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def write_patient_overlay(row: dict[str, str], case_label: str, output_dir: Path) -> Path:
    import numpy as np
    import SimpleITK as sitk
    from PIL import Image

    ct = sitk.GetArrayFromImage(sitk.ReadImage(row["image_path"]))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(row["mask_path"]))
    slice_index = int(np.argmax((mask > 0).reshape(mask.shape[0], -1).sum(axis=1)))
    overlay = make_overlay_rgb(ct[slice_index], mask[slice_index])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{case_label}_{row['pair_id']}_overlay.png"
    Image.fromarray(overlay).save(path, dpi=(300, 300))
    return path


def build_contact_sheet(overlay_rows: list[dict[str, Any]], figure_stem: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from PIL import Image

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 6,
        }
    )
    columns = 8
    rows = (len(overlay_rows) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(7.2, 0.98 * rows), facecolor="white")
    axes_flat = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for axis, row in zip(axes_flat, overlay_rows):
        with Image.open(row["overlay_file"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.text(
            0.03,
            0.95,
            row["case_label"],
            transform=axis.transAxes,
            ha="left",
            va="top",
            color="white",
            fontsize=6,
            fontweight="bold",
            bbox={"facecolor": "black", "edgecolor": "none", "pad": 1.0, "alpha": 0.72},
        )
        axis.set_axis_off()
    for axis in axes_flat[len(overlay_rows) :]:
        axis.set_axis_off()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005, wspace=0.02, hspace=0.02)
    figure_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(figure_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(figure_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(figure_stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def write_qa_report(
    path: Path,
    validation_rows: list[dict[str, Any]],
    overlay_rows: list[dict[str, Any]],
) -> None:
    compared = [row for row in validation_rows if row["status"] in {"PASS", "DISCREPANT"}]
    exact = [row for row in compared if row["exact_match"] == "YES"]
    failed = [row for row in validation_rows if row["status"] == "FAILED"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "# Independent DICOM SEG and Overlay QA",
                "",
                f"- Successful custom conversions evaluated: {len(validation_rows)}",
                f"- Independently decoded pairs: {len(compared)}",
                f"- Exact voxel-wise matches: {len(exact)}",
                f"- Independent-decoder failures: {len(failed)}",
                f"- Patient-level overlays generated: {len(overlay_rows)}",
                "",
                "Independent masks were decoded with pydicom-seg and resampled to the corresponding CT grid with nearest-neighbor interpolation before voxel-wise comparison.",
                "",
                "Overlay plate contract: one successful pair per patient, selected deterministically by the largest non-zero mask voxel count. CT intensities were scaled by the 1st and 99th percentiles within each displayed slice, and the binary mask was shown as a global red alpha overlay.",
                "",
                "Review boundary: overlay files were generated as a technical review surface. They do not constitute independent radiologist re-annotation or clinical validation.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def run(
    conversion_table: Path = CONVERSION_TABLE,
    validation_table: Path = VALIDATION_TABLE,
    public_validation_table: Path = PUBLIC_VALIDATION_TABLE,
    overlay_table: Path = OVERLAY_TABLE,
    public_overlay_table: Path = PUBLIC_OVERLAY_TABLE,
    overlay_dir: Path = OVERLAY_DIR,
    figure_stem: Path = FIGURE_STEM,
    qa_report: Path = QA_REPORT,
    backend: str = "pydicom_seg",
) -> int:
    rows = read_csv(conversion_table)
    successful = [row for row in rows if row.get("status") == "SUCCESS"]
    validation_rows = [validate_pair(row, backend=backend) for row in successful]
    write_csv(validation_table, validation_rows, VALIDATION_FIELDS)
    write_csv(public_validation_table, validation_rows, PUBLIC_VALIDATION_FIELDS)

    representative_rows = select_patient_representatives(successful)
    overlay_rows: list[dict[str, Any]] = []
    for index, row in enumerate(representative_rows, start=1):
        case_label = f"P{index:02d}"
        overlay_path = write_patient_overlay(row, case_label, overlay_dir)
        overlay_rows.append(
            {
                "case_label": case_label,
                "patient_id": row["patient_id"],
                "pair_id": row["pair_id"],
                "reconstruction_setting_label": row.get("reconstruction_setting_label", ""),
                "mask_voxel_count": row.get("mask_voxel_count", ""),
                "overlay_file": str(overlay_path),
                "review_status": "GENERATED_FOR_TECHNICAL_REVIEW",
            }
        )
    write_csv(overlay_table, overlay_rows, OVERLAY_FIELDS)
    public_rows = [
        row | {"overlay_file": Path(str(row["overlay_file"])).name}
        for row in overlay_rows
    ]
    write_csv(public_overlay_table, public_rows, PUBLIC_OVERLAY_FIELDS)
    build_contact_sheet(overlay_rows, figure_stem)
    write_qa_report(qa_report, validation_rows, overlay_rows)

    failures = [row for row in validation_rows if row["status"] != "PASS"]
    return 0 if not failures and len(overlay_rows) == len({row["patient_id"] for row in successful}) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion-table", type=Path, default=CONVERSION_TABLE)
    parser.add_argument(
        "--backend",
        choices=["pydicom_seg", "position_aware"],
        default="pydicom_seg",
    )
    args = parser.parse_args()
    raise SystemExit(run(conversion_table=args.conversion_table, backend=args.backend))


if __name__ == "__main__":
    main()
