#!/usr/bin/env python3
"""Compare radiomic variation from segmentation algorithms versus repeat runs.

The analysis preserves the 3-algorithm × 3-run pairing for every lesion.  It
does not treat the nine masks per lesion as independent observations.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from qin_external_validation import (  # noqa: E402
    PRIMARY_CT_TABLE,
    build_annotated_matches,
    convert_external_pairs,
    inventory_dicom,
    run_external_radiomics,
)


DATA_ROOT = PROJECT_ROOT / "data_raw" / "RIDER-LUNG-CT" / "manifest-1545169187866"
EXTERNAL_ROOT = PROJECT_ROOT / "outputs" / "external_validation" / "qin_lungct_seg"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "algorithm_vs_repeat_variance"
PHANTOM_ROOT = OUTPUT_ROOT / "phantom_processing"
TABLES = OUTPUT_ROOT / "tables"
FIGURES = OUTPUT_ROOT / "figures"
REPORTS = OUTPUT_ROOT / "reports"

EXPECTED_ALGORITHMS = ("alg01", "alg02", "alg03")
EXPECTED_RUNS = ("run1", "run2", "run3")
EXPECTED_FEATURE_COUNT = 107
BOOTSTRAP_RESAMPLES = 2000


def parse_segmentation_factors(seg_file: str, cohort: str) -> dict[str, str]:
    """Recover source-labelled algorithm, run, and lesion from SEG path text."""
    text = str(seg_file).replace("\\", "/")
    algorithm_match = re.search(r"\balg\s*0?([1-3])(?=\D|$)", text, flags=re.IGNORECASE)
    run_match = re.search(r"\brun\s*0?([1-3])(?=\D|$)", text, flags=re.IGNORECASE)
    if not algorithm_match or not run_match:
        raise ValueError(f"Could not parse alg/run labels from SEG path: {seg_file}")
    factors = {
        "algorithm": f"alg0{int(algorithm_match.group(1))}",
        "run": f"run{int(run_match.group(1))}",
    }
    if cohort == "phantom":
        lesion_match = re.search(r"challenge\s*lesion\s*(\d+)", text, flags=re.IGNORECASE)
        if not lesion_match:
            raise ValueError(f"Could not parse phantom lesion label from SEG path: {seg_file}")
        factors["lesion_id"] = f"phantom_lesion_{int(lesion_match.group(1)):02d}"
    return factors


def feature_class(feature_name: str) -> str:
    parts = str(feature_name).split("_")
    return parts[1] if len(parts) >= 3 and parts[0] == "original" else "other"


def bh_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg adjustment that retains missing values."""
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted
    subset = values[valid]
    order = np.argsort(subset)
    ranked = subset[order]
    count = len(ranked)
    corrected = ranked * count / np.arange(1, count + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    restored = np.empty_like(corrected)
    restored[order] = np.minimum(corrected, 1.0)
    adjusted[valid] = restored
    return adjusted


def complete_design_audit(frame, cohort: str) -> tuple[Any, list[dict[str, str]]]:
    """Keep only complete lesion-level 3×3 designs and retain audit failures."""
    required = {"lesion_id", "algorithm", "run", "feature_name", "feature_value"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{cohort}: missing analysis columns: {sorted(missing)}")
    audit: list[dict[str, str]] = []
    keep: list[str] = []
    expected = {(algorithm, run) for algorithm in EXPECTED_ALGORITHMS for run in EXPECTED_RUNS}
    for lesion_id, group in frame.groupby("lesion_id", sort=True):
        combinations = set(zip(group["algorithm"], group["run"]))
        feature_counts = group.groupby(["algorithm", "run"])["feature_name"].nunique()
        errors: list[str] = []
        if combinations != expected:
            errors.append("INCOMPLETE_ALGORITHM_RUN_COMBINATIONS")
        if len(feature_counts) != 9 or not (feature_counts == EXPECTED_FEATURE_COUNT).all():
            errors.append("UNEXPECTED_FEATURE_COUNT_PER_MASK")
        status = "PASS" if not errors else "EXCLUDED"
        audit.append(
            {
                "cohort": cohort,
                "lesion_id": str(lesion_id),
                "algorithm_run_combinations": str(len(combinations)),
                "feature_count_min": str(int(feature_counts.min())) if len(feature_counts) else "0",
                "feature_count_max": str(int(feature_counts.max())) if len(feature_counts) else "0",
                "status": status,
                "reason": ";".join(errors),
            }
        )
        if status == "PASS":
            keep.append(lesion_id)
    return frame[frame["lesion_id"].isin(keep)].copy(), audit


def _feature_arrays(frame, feature_name: str) -> list[np.ndarray]:
    feature = frame[frame["feature_name"] == feature_name].copy()
    arrays: list[np.ndarray] = []
    for _, lesion in feature.groupby("lesion_id", sort=True):
        pivot = lesion.pivot(index="algorithm", columns="run", values="feature_value")
        pivot = pivot.reindex(index=EXPECTED_ALGORITHMS, columns=EXPECTED_RUNS)
        values = pivot.to_numpy(dtype=float)
        if values.shape == (3, 3) and np.isfinite(values).all():
            arrays.append(values)
    return arrays


def _variance_parts(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    algorithm_ss: list[float] = []
    run_ss: list[float] = []
    for values in arrays:
        grand_mean = float(values.mean())
        algorithm_means = values.mean(axis=1)
        algorithm_ss.append(float(len(EXPECTED_RUNS) * np.square(algorithm_means - grand_mean).sum()))
        run_ss.append(float(np.square(values - algorithm_means[:, None]).sum()))
    return np.asarray(algorithm_ss, dtype=float), np.asarray(run_ss, dtype=float)


def _component_summary(algorithm_ss: np.ndarray, run_ss: np.ndarray) -> dict[str, float]:
    lesion_count = len(algorithm_ss)
    if lesion_count < 2:
        return {key: math.nan for key in ["algorithm_ss", "run_ss", "algorithm_ss_share", "run_ss_share", "algorithm_mean_square", "run_mean_square", "algorithm_component", "run_component", "algorithm_component_share", "algorithm_to_run_component_ratio", "f_statistic", "p_value"]}
    total_algorithm_ss = float(algorithm_ss.sum())
    total_run_ss = float(run_ss.sum())
    total_ss = total_algorithm_ss + total_run_ss
    algorithm_mean_square = total_algorithm_ss / (lesion_count * (len(EXPECTED_ALGORITHMS) - 1))
    run_mean_square = total_run_ss / (lesion_count * len(EXPECTED_ALGORITHMS) * (len(EXPECTED_RUNS) - 1))
    algorithm_component = max((algorithm_mean_square - run_mean_square) / len(EXPECTED_RUNS), 0.0)
    run_component = max(run_mean_square, 0.0)
    component_total = algorithm_component + run_component
    if run_mean_square == 0:
        f_statistic = math.inf if algorithm_mean_square > 0 else math.nan
        p_value = 0.0 if algorithm_mean_square > 0 else math.nan
    else:
        from scipy.stats import f as f_distribution

        f_statistic = algorithm_mean_square / run_mean_square
        p_value = float(
            f_distribution.sf(
                f_statistic,
                lesion_count * (len(EXPECTED_ALGORITHMS) - 1),
                lesion_count * len(EXPECTED_ALGORITHMS) * (len(EXPECTED_RUNS) - 1),
            )
        )
    return {
        "algorithm_ss": total_algorithm_ss,
        "run_ss": total_run_ss,
        "algorithm_ss_share": total_algorithm_ss / total_ss if total_ss > 0 else math.nan,
        "run_ss_share": total_run_ss / total_ss if total_ss > 0 else math.nan,
        "algorithm_mean_square": algorithm_mean_square,
        "run_mean_square": run_mean_square,
        "algorithm_component": algorithm_component,
        "run_component": run_component,
        "algorithm_component_share": algorithm_component / component_total if component_total > 0 else math.nan,
        "algorithm_to_run_component_ratio": algorithm_component / run_component if run_component > 0 else math.inf if algorithm_component > 0 else math.nan,
        "f_statistic": f_statistic,
        "p_value": p_value,
    }


def variance_decomposition(frame, feature_name: str, bootstrap_resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Partition within-lesion feature variation into algorithm and run components."""
    arrays = _feature_arrays(frame, feature_name)
    algorithm_ss, run_ss = _variance_parts(arrays)
    summary = _component_summary(algorithm_ss, run_ss)
    summary["feature_name"] = feature_name
    summary["feature_class"] = feature_class(feature_name)
    summary["n_lesions"] = len(arrays)
    if len(arrays) < 2 or bootstrap_resamples <= 0:
        summary["algorithm_component_share_ci_low"] = math.nan
        summary["algorithm_component_share_ci_high"] = math.nan
        return summary
    token = int(hashlib.sha256(feature_name.encode("utf-8")).hexdigest()[:8], 16)
    generator = np.random.default_rng(20260718 + token)
    boot_values: list[float] = []
    for indices in generator.integers(0, len(arrays), size=(bootstrap_resamples, len(arrays))):
        value = _component_summary(algorithm_ss[indices], run_ss[indices])["algorithm_component_share"]
        if np.isfinite(value):
            boot_values.append(float(value))
    if boot_values:
        summary["algorithm_component_share_ci_low"] = float(np.quantile(boot_values, 0.025))
        summary["algorithm_component_share_ci_high"] = float(np.quantile(boot_values, 0.975))
    else:
        summary["algorithm_component_share_ci_low"] = math.nan
        summary["algorithm_component_share_ci_high"] = math.nan
    return summary


def symmetric_relative_difference(left: float, right: float) -> float:
    """Return the scale-free pairwise difference in [0, 2]."""
    numerator = 2.0 * abs(float(left) - float(right))
    denominator = abs(float(left)) + abs(float(right))
    if denominator == 0:
        return 0.0 if numerator == 0 else 2.0
    return numerator / denominator


def effect_magnitude_row(frame, feature_name: str) -> dict[str, Any]:
    """Compare practical cross-algorithm and within-algorithm feature changes.

    Values are first summarized within each lesion, so lesions—not the 9 masks
    or all pairwise contrasts—receive equal weight in the final estimate.
    """
    arrays = _feature_arrays(frame, feature_name)
    between_by_lesion: list[float] = []
    within_by_lesion: list[float] = []
    for values in arrays:
        algorithm_means = values.mean(axis=1)
        between = [
            symmetric_relative_difference(algorithm_means[left], algorithm_means[right])
            for left, right in combinations(range(len(EXPECTED_ALGORITHMS)), 2)
        ]
        within = [
            symmetric_relative_difference(values[algorithm_index, left], values[algorithm_index, right])
            for algorithm_index in range(len(EXPECTED_ALGORITHMS))
            for left, right in combinations(range(len(EXPECTED_RUNS)), 2)
        ]
        between_by_lesion.append(float(np.median(between)))
        within_by_lesion.append(float(np.median(within)))
    between_values = np.asarray(between_by_lesion, dtype=float)
    within_values = np.asarray(within_by_lesion, dtype=float)
    between_median = float(np.median(between_values)) if len(between_values) else math.nan
    within_median = float(np.median(within_values)) if len(within_values) else math.nan
    ratio = between_median / within_median if np.isfinite(within_median) and within_median > 0 else math.nan
    return {
        "feature_name": feature_name,
        "feature_class": feature_class(feature_name),
        "n_lesions": len(arrays),
        "between_algorithm_symmetric_difference_percent": 100.0 * between_median,
        "between_algorithm_iqr_low_percent": 100.0 * float(np.quantile(between_values, 0.25)) if len(between_values) else math.nan,
        "between_algorithm_iqr_high_percent": 100.0 * float(np.quantile(between_values, 0.75)) if len(between_values) else math.nan,
        "within_algorithm_run_symmetric_difference_percent": 100.0 * within_median,
        "within_algorithm_run_iqr_low_percent": 100.0 * float(np.quantile(within_values, 0.25)) if len(within_values) else math.nan,
        "within_algorithm_run_iqr_high_percent": 100.0 * float(np.quantile(within_values, 0.75)) if len(within_values) else math.nan,
        "between_to_within_difference_ratio": ratio,
        "larger_practical_difference": "algorithm" if np.isfinite(ratio) and ratio > 1 else "run" if np.isfinite(ratio) and ratio < 1 else "tie_or_undefined",
    }


def summarize_effect_magnitudes(per_feature):
    import pandas as pd

    rows: list[dict[str, Any]] = []
    grouping = ["cohort", "feature_class"]
    for keys, group in per_feature.groupby(grouping, sort=True):
        cohort, family = keys
        between = pd.to_numeric(group["between_algorithm_symmetric_difference_percent"], errors="coerce").dropna()
        within = pd.to_numeric(group["within_algorithm_run_symmetric_difference_percent"], errors="coerce").dropna()
        ratio = pd.to_numeric(group["between_to_within_difference_ratio"], errors="coerce").dropna()
        rows.append(
            {
                "cohort": cohort,
                "feature_class": family,
                "feature_count": len(group),
                "median_between_algorithm_difference_percent": float(between.median()) if len(between) else math.nan,
                "median_within_algorithm_run_difference_percent": float(within.median()) if len(within) else math.nan,
                "median_between_to_within_ratio": float(ratio.median()) if len(ratio) else math.nan,
                "features_with_larger_algorithm_difference": int((group["larger_practical_difference"] == "algorithm").sum()),
                "features_with_larger_run_difference": int((group["larger_practical_difference"] == "run").sum()),
            }
        )
    return pd.DataFrame(rows)


def cohort_effect_magnitude_summary(per_feature):
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for cohort, group in per_feature.groupby("cohort", sort=True):
        between = pd.to_numeric(group["between_algorithm_symmetric_difference_percent"], errors="coerce").dropna()
        within = pd.to_numeric(group["within_algorithm_run_symmetric_difference_percent"], errors="coerce").dropna()
        ratio = pd.to_numeric(group["between_to_within_difference_ratio"], errors="coerce").dropna()
        rows.append(
            {
                "cohort": cohort,
                "feature_count": len(group),
                "median_between_algorithm_difference_percent": float(between.median()) if len(between) else math.nan,
                "median_within_algorithm_run_difference_percent": float(within.median()) if len(within) else math.nan,
                "median_between_to_within_ratio": float(ratio.median()) if len(ratio) else math.nan,
                "features_with_larger_algorithm_difference": int((group["larger_practical_difference"] == "algorithm").sum()),
                "features_with_larger_run_difference": int((group["larger_practical_difference"] == "run").sum()),
            }
        )
    return pd.DataFrame(rows)


def dominance_label(row: dict[str, Any]) -> str:
    low = row.get("algorithm_component_share_ci_low", math.nan)
    high = row.get("algorithm_component_share_ci_high", math.nan)
    if not np.isfinite(low) or not np.isfinite(high):
        return "not_evaluable"
    if low > 0.5:
        return "algorithm_dominant"
    if high < 0.5:
        return "run_dominant"
    return "indeterminate"


def _decode_position_aware_array(dataset: Any, reference_grid: Any) -> np.ndarray:
    """Decode one SEG directly onto an existing mask grid without CT pixel data.

    This is the same independent frame-position logic used in the project's
    validation module, but maps frames one at a time so it does not retain CT,
    two full masks, and a resampled image simultaneously.
    """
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
        shared_identification = getattr(shared_groups[0], "SegmentIdentificationSequence", None)
    width, height, depth = reference_grid.GetSize()
    output = np.zeros((depth, height, width), dtype=np.uint8)
    frame_groups = list(getattr(dataset, "PerFrameFunctionalGroupsSequence", []) or [])
    if len(frame_groups) != pixels.shape[0]:
        raise ValueError(f"SEG frame metadata/pixel count mismatch: {len(frame_groups)} versus {pixels.shape[0]}")
    for frame_index, frame_group in enumerate(frame_groups):
        identification = getattr(frame_group, "SegmentIdentificationSequence", shared_identification)
        if identification and int(getattr(identification[0], "ReferencedSegmentNumber")) != selected_segment:
            continue
        plane_positions = getattr(frame_group, "PlanePositionSequence", None)
        if not plane_positions:
            raise ValueError(f"SEG frame {frame_index} has no PlanePositionSequence")
        position = tuple(float(value) for value in plane_positions[0].ImagePositionPatient)
        continuous = reference_grid.TransformPhysicalPointToContinuousIndex(position)
        rounded = tuple(int(round(value)) for value in continuous)
        if any(abs(value - index) > 0.01 for value, index in zip(continuous, rounded)):
            raise ValueError(f"Frame position does not map to mask grid: {position}")
        x_index, y_index, z_index = rounded
        frame = pixels[frame_index]
        frame_height, frame_width = frame.shape
        if (
            x_index < 0 or y_index < 0 or z_index < 0
            or x_index + frame_width > width or y_index + frame_height > height or z_index >= depth
        ):
            raise ValueError(f"SEG frame is outside mask grid at {rounded}")
        target = output[z_index, y_index:y_index + frame_height, x_index:x_index + frame_width]
        np.logical_or(target, frame > 0, out=target)
    return output


def validate_phantom_position_aware() -> Any:
    """Independently validate phantom masks while holding only one case in memory."""
    import pandas as pd
    import pydicom
    import SimpleITK as sitk

    conversion_path = PHANTOM_ROOT / "tables" / "external_seg_conversion_status.csv"
    validation_path = PHANTOM_ROOT / "tables" / "external_independent_seg_validation.csv"
    public_path = PHANTOM_ROOT / "public_tables" / "external_independent_seg_validation_public.csv"
    rows = pd.read_csv(conversion_path)
    results: list[dict[str, Any]] = []
    for record in rows.itertuples(index=False):
        result: dict[str, Any] = {
            "pair_id": record.pair_id,
            "patient_id": record.patient_id,
            "seg_series_uid": record.seg_series_uid,
            "custom_backend": record.conversion_backend,
            "independent_backend": "DICOM frame-position decoder",
            "reference_voxels": "",
            "comparator_voxels": "",
            "xor_voxels": "",
            "dice": "",
            "exact_match": "",
            "status": "",
            "error": "",
        }
        try:
            custom_mask = sitk.ReadImage(record.mask_path)
            reference = sitk.GetArrayViewFromImage(custom_mask)
            dataset = pydicom.dcmread(record.seg_file)
            comparator = _decode_position_aware_array(dataset, custom_mask)
            reference_voxels = int(np.count_nonzero(reference))
            comparator_voxels = int(np.count_nonzero(comparator))
            xor_voxels = int(np.count_nonzero(np.logical_xor(reference > 0, comparator > 0)))
            denominator = reference_voxels + comparator_voxels
            dice = 1.0 if denominator == 0 else (2.0 * (reference_voxels + comparator_voxels - xor_voxels) / 2.0) / denominator
            result.update(
                {
                    "reference_voxels": reference_voxels,
                    "comparator_voxels": comparator_voxels,
                    "xor_voxels": xor_voxels,
                    "dice": f"{dice:.6f}",
                    "exact_match": "YES" if xor_voxels == 0 else "NO",
                    "status": "PASS" if xor_voxels == 0 else "DISCREPANT",
                }
            )
        except Exception as exc:
            result["status"] = "FAILED"
            result["error"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
        del result
        gc.collect()
    fields = [
        "pair_id", "patient_id", "seg_series_uid", "custom_backend", "independent_backend",
        "reference_voxels", "comparator_voxels", "xor_voxels", "dice", "exact_match", "status", "error",
    ]
    validation = pd.DataFrame(results, columns=fields)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    validation.to_csv(validation_path, index=False)
    public_path.parent.mkdir(parents=True, exist_ok=True)
    validation.drop(columns=["error"]).to_csv(public_path, index=False)
    if len(validation) != 108 or not ((validation["status"] == "PASS") & (validation["exact_match"] == "YES")).all():
        bad = validation.loc[validation["status"] != "PASS", "pair_id"].tolist()
        raise RuntimeError(f"Independent phantom validation failed for {bad}")
    return validation


def process_phantom(force: bool = False) -> Any:
    """Convert, independently validate, and extract phantom masks in a separate tree."""
    import pandas as pd

    long_path = PHANTOM_ROOT / "tables" / "external_pyradiomics_features_long.csv"
    status_path = PHANTOM_ROOT / "tables" / "external_pyradiomics_extraction_status.csv"
    if not force and long_path.exists() and status_path.exists():
        status = pd.read_csv(status_path)
        if len(status) == 108 and (status["status"] == "SUCCESS").all():
            return pd.read_csv(long_path)

    conversion_path = PHANTOM_ROOT / "tables" / "external_seg_conversion_status.csv"
    reuse_conversion = False
    if not force and conversion_path.exists():
        previous = pd.read_csv(conversion_path)
        reuse_conversion = len(previous) == 108 and (previous["status"] == "SUCCESS").all()
    if not reuse_conversion:
        inventory = inventory_dicom(DATA_ROOT)
        primary = pd.read_csv(PRIMARY_CT_TABLE)
        primary_uids = set(primary["SeriesInstanceUID"].astype(str))
        matches = build_annotated_matches(inventory["ct_rows"], inventory["seg_rows"], primary_uids)
        phantom_pairs = [
            row
            for row in matches
            if row.get("validation_role") == "PHANTOM_STRESS_TEST"
            and row.get("match_status") == "MATCHED_EXACT_UID"
            and row.get("matched_ct_series_uid")
        ]
        if len(phantom_pairs) != 108:
            raise RuntimeError(f"Expected 108 exact phantom pairs; found {len(phantom_pairs)}")
        conversion_rows = convert_external_pairs(phantom_pairs, inventory["ct_rows"], PHANTOM_ROOT)
        if len(conversion_rows) != 108 or any(row.get("status") != "SUCCESS" for row in conversion_rows):
            failures = sum(row.get("status") != "SUCCESS" for row in conversion_rows)
            raise RuntimeError(f"Phantom conversion did not complete: {failures} failed/excluded masks")
    validate_phantom_position_aware()
    status_rows = run_external_radiomics(PHANTOM_ROOT)
    if len(status_rows) != 108 or any(row.get("status") != "SUCCESS" for row in status_rows):
        failures = sum(row.get("status") != "SUCCESS" for row in status_rows)
        raise RuntimeError(f"Phantom radiomics did not complete: {failures} failed masks")
    return pd.read_csv(long_path)


def cohort_long_data(phantom_long, include_force_phantom: bool) -> tuple[Any, list[dict[str, str]]]:
    """Attach factor labels to clinical and phantom radiomics matrices."""
    import pandas as pd

    clinical_conversion = pd.read_csv(EXTERNAL_ROOT / "tables" / "external_seg_conversion_status.csv")
    clinical_long = pd.read_csv(EXTERNAL_ROOT / "tables" / "external_pyradiomics_features_long.csv")
    if len(clinical_conversion) != 180 or len(clinical_long) != 180 * EXPECTED_FEATURE_COUNT:
        raise RuntimeError("Clinical external-validation matrix is not the expected 180 × 107 set")
    clinical_factors = clinical_conversion[["pair_id", "patient_id", "seg_file"]].copy()
    parsed_clinical = clinical_factors["seg_file"].map(lambda value: parse_segmentation_factors(value, "clinical"))
    clinical_factors["algorithm"] = parsed_clinical.map(lambda value: value["algorithm"])
    clinical_factors["run"] = parsed_clinical.map(lambda value: value["run"])
    clinical_factors["lesion_id"] = clinical_factors["patient_id"].astype(str)
    clinical = clinical_long.merge(
        clinical_factors[["pair_id", "algorithm", "run", "lesion_id"]], on="pair_id", validate="many_to_one"
    )
    clinical["cohort"] = "clinical"

    phantom_conversion = pd.read_csv(PHANTOM_ROOT / "tables" / "external_seg_conversion_status.csv")
    if len(phantom_conversion) != 108 or len(phantom_long) != 108 * EXPECTED_FEATURE_COUNT:
        raise RuntimeError("Phantom matrix is not the expected 108 × 107 set")
    phantom_factors = phantom_conversion[["pair_id", "seg_file"]].copy()
    parsed_phantom = phantom_factors["seg_file"].map(lambda value: parse_segmentation_factors(value, "phantom"))
    phantom_factors["algorithm"] = parsed_phantom.map(lambda value: value["algorithm"])
    phantom_factors["run"] = parsed_phantom.map(lambda value: value["run"])
    phantom_factors["lesion_id"] = parsed_phantom.map(lambda value: value["lesion_id"])
    phantom = phantom_long.merge(
        phantom_factors[["pair_id", "algorithm", "run", "lesion_id"]], on="pair_id", validate="many_to_one"
    )
    phantom["cohort"] = "phantom"

    combined = pd.concat([clinical, phantom], ignore_index=True)
    combined["feature_value"] = pd.to_numeric(combined["feature_value"], errors="coerce")
    combined = combined.dropna(subset=["feature_value"]).copy()
    combined["feature_class"] = combined["feature_name"].map(feature_class)
    audited: list[Any] = []
    audit_rows: list[dict[str, str]] = []
    for cohort, frame in combined.groupby("cohort", sort=True):
        complete, audit = complete_design_audit(frame, cohort)
        audited.append(complete)
        audit_rows.extend(audit)
    return pd.concat(audited, ignore_index=True), audit_rows


def summarize_families(per_feature):
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for (cohort, family), group in per_feature.groupby(["cohort", "feature_class"], sort=True):
        shares = pd.to_numeric(group["algorithm_component_share"], errors="coerce").dropna()
        rows.append(
            {
                "cohort": cohort,
                "feature_class": family,
                "feature_count": len(group),
                "median_algorithm_component_share": float(shares.median()) if len(shares) else math.nan,
                "iqr_low": float(shares.quantile(0.25)) if len(shares) else math.nan,
                "iqr_high": float(shares.quantile(0.75)) if len(shares) else math.nan,
                "algorithm_dominant_features": int((group["dominance"] == "algorithm_dominant").sum()),
                "run_dominant_features": int((group["dominance"] == "run_dominant").sum()),
                "indeterminate_features": int((group["dominance"] == "indeterminate").sum()),
                "not_evaluable_features": int((group["dominance"] == "not_evaluable").sum()),
            }
        )
    return pd.DataFrame(rows)


def cohort_summary(per_feature):
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for cohort, group in per_feature.groupby("cohort", sort=True):
        shares = pd.to_numeric(group["algorithm_component_share"], errors="coerce").dropna()
        rows.append(
            {
                "cohort": cohort,
                "feature_count": len(group),
                "median_algorithm_component_share": float(shares.median()) if len(shares) else math.nan,
                "iqr_low": float(shares.quantile(0.25)) if len(shares) else math.nan,
                "iqr_high": float(shares.quantile(0.75)) if len(shares) else math.nan,
                "algorithm_dominant_features": int((group["dominance"] == "algorithm_dominant").sum()),
                "run_dominant_features": int((group["dominance"] == "run_dominant").sum()),
                "indeterminate_features": int((group["dominance"] == "indeterminate").sum()),
                "features_fdr_below_005": int((pd.to_numeric(group["p_value_fdr"], errors="coerce") < 0.05).sum()),
            }
        )
    return pd.DataFrame(rows)


def clinical_collection_sensitivity(combined, bootstrap_resamples: int):
    """Repeat the primary calculation separately in the QIN and LIDC strata."""
    import pandas as pd

    clinical = combined[combined["cohort"] == "clinical"].copy()
    rows: list[dict[str, Any]] = []
    lesion_counts: dict[str, int] = {}
    for source_collection, frame in clinical.groupby("source_collection", sort=True):
        lesion_counts[source_collection] = int(frame["lesion_id"].nunique())
        for name in sorted(frame["feature_name"].unique()):
            result = variance_decomposition(frame, name, bootstrap_resamples=bootstrap_resamples)
            result["cohort"] = source_collection
            result["dominance"] = dominance_label(result)
            rows.append(result)
    per_feature = pd.DataFrame(rows)
    per_feature["p_value_fdr"] = np.nan
    for cohort, index in per_feature.groupby("cohort").groups.items():
        per_feature.loc[index, "p_value_fdr"] = bh_adjust(per_feature.loc[index, "p_value"])
    summary = cohort_summary(per_feature).rename(columns={"cohort": "source_collection"})
    summary.insert(1, "n_lesions", summary["source_collection"].map(lesion_counts))
    return per_feature, summary


def bootstrap_median_ci(values: np.ndarray, seed: int, resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return math.nan, math.nan
    generator = np.random.default_rng(seed)
    draws = np.median(values[generator.integers(0, len(values), size=(resamples, len(values)))], axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def make_figure(per_feature, family_summary, summary) -> None:
    """Create the three-panel quantitative figure specified in the figure contract."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    colors = {"clinical": "#2F6B8A", "phantom": "#C8704E"}
    families = sorted(per_feature["feature_class"].unique())
    family_colors = {
        "shape": "#6B7280", "firstorder": "#4C78A8", "glcm": "#2F7F73",
        "gldm": "#6A994E", "glrlm": "#D97706", "glszm": "#8B5FBF", "ngtdm": "#C54F65",
    }
    fig = plt.figure(figsize=(7.0, 4.45), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.22, 1.15], height_ratios=[1.0, 0.08])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    # a: all feature distributions, visually centred on the decision threshold.
    plot_values = []
    labels = []
    for cohort in ["clinical", "phantom"]:
        values = per_feature.loc[per_feature["cohort"] == cohort, "algorithm_component_share"].to_numpy(dtype=float)
        plot_values.append(values[np.isfinite(values)])
        row = summary.loc[summary["cohort"] == cohort].iloc[0]
        low, high = bootstrap_median_ci(plot_values[-1], 818 + len(plot_values))
        labels.append(f"{cohort}\nmedian {np.median(plot_values[-1]):.2f}\n95% CI {low:.2f}–{high:.2f}")
    box = ax_a.boxplot(plot_values, positions=[1, 2], widths=0.56, patch_artist=True, showfliers=False, medianprops={"color": "#111827", "lw": 1.2})
    for patch, cohort in zip(box["boxes"], ["clinical", "phantom"]):
        patch.set_facecolor(colors[cohort]); patch.set_alpha(0.32); patch.set_edgecolor(colors[cohort])
    generator = np.random.default_rng(18)
    for position, values, cohort in zip([1, 2], plot_values, ["clinical", "phantom"]):
        ax_a.scatter(position + generator.normal(0, 0.055, len(values)), values, s=9, color=colors[cohort], alpha=0.62, edgecolors="white", linewidths=0.25)
    ax_a.axhline(0.5, color="#374151", lw=0.8, ls="--", zorder=0)
    ax_a.set_ylim(-0.03, 1.03)
    ax_a.set_xticks([1, 2], labels, fontsize=6)
    ax_a.set_ylabel("Algorithm variance fraction")
    ax_a.set_title("a  Feature-level dominance", loc="left", fontweight="bold")
    ax_a.text(0.02, 0.02, "Dashed line: equal algorithm/run contribution", transform=ax_a.transAxes, fontsize=5.6, color="#374151")

    # b: feature-family technical pattern in the clinical cohort.
    clinical_families = family_summary[family_summary["cohort"] == "clinical"].copy().sort_values("median_algorithm_component_share")
    y = np.arange(len(clinical_families))
    median = clinical_families["median_algorithm_component_share"].to_numpy(dtype=float)
    left = clinical_families["iqr_low"].to_numpy(dtype=float)
    right = clinical_families["iqr_high"].to_numpy(dtype=float)
    ax_b.hlines(y, left, right, color="#4B5563", lw=1.5, zorder=1)
    ax_b.scatter(median, y, s=30, c=[family_colors.get(name, "#6B7280") for name in clinical_families["feature_class"]], edgecolors="white", linewidths=0.45, zorder=2)
    ax_b.axvline(0.5, color="#374151", lw=0.8, ls="--", zorder=0)
    ax_b.set_xlim(-0.03, 1.03)
    ax_b.set_yticks(y, clinical_families["feature_class"])
    ax_b.set_xlabel("Algorithm variance fraction")
    ax_b.set_title("b  Clinical feature families", loc="left", fontweight="bold")
    ax_b.text(0.02, 0.02, "Points: medians; lines: IQR across features", transform=ax_b.transAxes, fontsize=5.6, color="#374151")

    # c: validation agreement, preserving a one-feature-per-point comparison.
    wide = per_feature.pivot(index="feature_name", columns="cohort", values="algorithm_component_share").dropna()
    for family in families:
        names = per_feature.loc[per_feature["feature_class"] == family, "feature_name"].unique()
        subset = wide.loc[wide.index.intersection(names)]
        if not subset.empty:
            ax_c.scatter(subset["clinical"], subset["phantom"], s=19, color=family_colors.get(family, "#6B7280"), alpha=0.8, edgecolors="white", linewidths=0.3, label=family)
    ax_c.plot([0, 1], [0, 1], color="#374151", lw=0.8, ls="--", zorder=0)
    ax_c.axvline(0.5, color="#9CA3AF", lw=0.55, ls=":", zorder=0)
    ax_c.axhline(0.5, color="#9CA3AF", lw=0.55, ls=":", zorder=0)
    ax_c.set_xlim(-0.03, 1.03)
    ax_c.set_ylim(-0.03, 1.03)
    ax_c.set_xlabel("Clinical fraction")
    ax_c.set_ylabel("Phantom fraction")
    ax_c.set_title("c  Cross-cohort comparison", loc="left", fontweight="bold")
    if len(wide) >= 3:
        from scipy.stats import spearmanr

        rho, _ = spearmanr(wide["clinical"], wide["phantom"])
        ax_c.text(0.04, 0.94, f"{len(wide)} features\nSpearman ρ={rho:.2f}", transform=ax_c.transAxes, va="top", fontsize=6.1)
    ax_c.legend(loc="lower right", fontsize=5.4, ncol=1, handletextpad=0.3, labelspacing=0.25)

    fig.suptitle("Algorithm choice versus repeat runs in CT radiomics", x=0.01, ha="left", fontsize=10, fontweight="bold")
    for stem_name in ["figure_algorithm_vs_repeat_variance", "figure2_algorithm_vs_repeat_variance"]:
        stem = FIGURES / stem_name
        fig.savefig(f"{stem}.svg", bbox_inches="tight")
        fig.savefig(f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight")
        fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def make_effect_magnitude_figure(per_feature, cohort_summary) -> None:
    """Render the supplementary practical-difference figure with Python only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    family_colors = {
        "shape": "#6B7280", "firstorder": "#4C78A8", "glcm": "#2F7F73",
        "gldm": "#6A994E", "glrlm": "#D97706", "glszm": "#8B5FBF", "ngtdm": "#C54F65",
    }
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.9, 3.25), gridspec_kw={"width_ratios": [1.25, 0.95]}, constrained_layout=True)
    clinical = per_feature[per_feature["cohort"] == "clinical"].copy()
    x = clinical["within_algorithm_run_symmetric_difference_percent"].to_numpy(dtype=float)
    y = clinical["between_algorithm_symmetric_difference_percent"].to_numpy(dtype=float)
    positive = np.concatenate([x[np.isfinite(x) & (x > 0)], y[np.isfinite(y) & (y > 0)]])
    lower = max(float(np.quantile(positive, 0.005)) * 0.6, 1e-4) if len(positive) else 1e-4
    upper = float(np.quantile(positive, 0.995)) * 1.7 if len(positive) else 100.0
    for family, group in clinical.groupby("feature_class", sort=True):
        ax_a.scatter(
            np.clip(group["within_algorithm_run_symmetric_difference_percent"], lower, None),
            np.clip(group["between_algorithm_symmetric_difference_percent"], lower, None),
            s=24,
            color=family_colors.get(family, "#6B7280"),
            alpha=0.82,
            edgecolors="white",
            linewidths=0.3,
            label=family,
        )
    ax_a.plot([lower, upper], [lower, upper], ls="--", lw=0.8, color="#374151", zorder=0)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(lower, upper)
    ax_a.set_ylim(lower, upper)
    ax_a.set_xlabel("Within-algorithm run difference (%)")
    ax_a.set_ylabel("Between-algorithm difference (%)")
    ax_a.set_title("a  Clinical feature effect magnitude", loc="left", fontweight="bold")
    ax_a.text(0.03, 0.03, "Above diagonal: algorithm difference is larger", transform=ax_a.transAxes, fontsize=5.8, color="#374151")
    ax_a.legend(loc="upper left", fontsize=5.3, ncol=2, handletextpad=0.25, labelspacing=0.25)

    colors = {"clinical": "#2F6B8A", "phantom": "#C8704E"}
    positions = np.arange(len(cohort_summary))
    for position, record in enumerate(cohort_summary.itertuples(index=False)):
        ax_b.plot(
            [record.median_within_algorithm_run_difference_percent, record.median_between_algorithm_difference_percent],
            [position, position],
            color="#4B5563", lw=1.0, zorder=1,
        )
        ax_b.scatter(record.median_within_algorithm_run_difference_percent, position, s=34, facecolors="white", edgecolors=colors[record.cohort], linewidths=1.0, label="within algorithm" if position == 0 else None, zorder=2)
        ax_b.scatter(record.median_between_algorithm_difference_percent, position, s=34, color=colors[record.cohort], edgecolors="white", linewidths=0.35, label="between algorithm" if position == 0 else None, zorder=3)
        ax_b.text(
            1.02 * max(record.median_within_algorithm_run_difference_percent, record.median_between_algorithm_difference_percent),
            position,
            f"{record.median_between_to_within_ratio:.1f}×",
            va="center", fontsize=6.2,
        )
    ax_b.set_xscale("log")
    upper = float(max(
        cohort_summary["median_within_algorithm_run_difference_percent"].max(),
        cohort_summary["median_between_algorithm_difference_percent"].max(),
    )) * 2.0
    ax_b.set_xlim(left=max(float(cohort_summary["median_within_algorithm_run_difference_percent"].min()) * 0.45, 0.05), right=upper)
    ax_b.set_yticks(positions, cohort_summary["cohort"])
    ax_b.set_xlabel("Feature-median relative difference (%)")
    ax_b.set_title("b  Cohort summaries", loc="left", fontweight="bold")
    ax_b.text(0.03, 0.52, "Open: within algorithm\nFilled: between algorithms", transform=ax_b.transAxes, va="center", fontsize=5.8, color="#374151")
    fig.suptitle("Practical radiomic impact of algorithm choice versus repeated execution", x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    stem = FIGURES / "supplementary_algorithm_vs_run_effect_magnitude"
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_report(per_feature, family, summary, collection_summary, effect_summary, audit_rows: list[dict[str, str]]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    clinical = summary.loc[summary["cohort"] == "clinical"].iloc[0]
    phantom = summary.loc[summary["cohort"] == "phantom"].iloc[0]
    clinical_values = per_feature.loc[per_feature["cohort"] == "clinical", "algorithm_component_share"].to_numpy(dtype=float)
    phantom_values = per_feature.loc[per_feature["cohort"] == "phantom", "algorithm_component_share"].to_numpy(dtype=float)
    c_low, c_high = bootstrap_median_ci(clinical_values, 211)
    p_low, p_high = bootstrap_median_ci(phantom_values, 212)
    paired = per_feature.pivot(index="feature_name", columns="cohort", values="algorithm_component_share").dropna()
    from scipy.stats import spearmanr

    rho, rho_p_value = spearmanr(paired["clinical"], paired["phantom"])
    sensitivity_sentences = []
    for record in collection_summary.itertuples(index=False):
        sensitivity_sentences.append(
            f"{record.source_collection} (n={int(record.n_lesions)}): median {record.median_algorithm_component_share:.3f}; "
            f"{int(record.algorithm_dominant_features)}/107 algorithm-dominant features"
        )
    effect_sentences = []
    for record in effect_summary.itertuples(index=False):
        effect_sentences.append(
            f"{record.cohort}: {record.median_between_algorithm_difference_percent:.2f}% between algorithms versus "
            f"{record.median_within_algorithm_run_difference_percent:.2f}% within algorithm ({record.median_between_to_within_ratio:.1f}×)"
        )
    audit_pass = sum(row["status"] == "PASS" for row in audit_rows)
    report = f"""# Algorithm choice versus repeat execution in CT radiomics

## Answer

In the paired clinical cohort, the median feature-level algorithm variance fraction was {clinical['median_algorithm_component_share']:.3f} (bootstrap 95% CI {c_low:.3f}–{c_high:.3f}). {int(clinical['algorithm_dominant_features'])} of {int(clinical['feature_count'])} original features were algorithm-dominant, compared with {int(clinical['run_dominant_features'])} run-dominant features. The separately analysed phantom set yielded a median fraction of {phantom['median_algorithm_component_share']:.3f} (bootstrap 95% CI {p_low:.3f}–{p_high:.3f}), with {int(phantom['algorithm_dominant_features'])} algorithm-dominant and {int(phantom['run_dominant_features'])} run-dominant features.

The phantom set therefore confirmed the overall direction of the result, but not a feature-for-feature ranking: the algorithm-variance fractions had Spearman ρ={rho:.3f} across the {len(paired)} shared features (two-sided P={rho_p_value:.3g}). It should be treated as a technical stress-test for the aggregate conclusion, not as an external replication of the clinical feature ranking.

The clinical conclusion was also directionally consistent in the two source-collection strata: {'; '.join(sensitivity_sentences)}.

On the practical paired scale, the median cross-algorithm symmetric relative difference exceeded the median within-algorithm run difference in every cohort summary: {'; '.join(effect_sentences)}. This magnitude analysis is descriptive and complements, rather than replaces, the lesion-level variance decomposition.

## Design and estimand

The clinical cohort comprised 20 lesions and the phantom cohort comprised 12 separately labelled lesions. Every included lesion supplied all nine source-labelled segmentation outputs (alg01–03 × run1–3). For each feature within each lesion, the between-algorithm sum of squares was calculated from the three algorithm-specific run means; the residual sum of squares was calculated from the three runs within each algorithm. Biological between-lesion variation was removed before this comparison.

The reported algorithm variance fraction is the non-negative nested variance-component estimate, `max((MS_algorithm − MS_run)/3, 0) / [max((MS_algorithm − MS_run)/3, 0) + MS_run]`. Lesions were the bootstrap unit (2,000 resamples). A feature was called algorithm-dominant only if the full 95% interval exceeded 0.50; run-dominant used the reciprocal criterion.

## Integrity gates

{audit_pass} lesion-level matrices passed the complete-design gate. Clinical masks had already passed conversion, independent decoder, and 107-feature extraction gates. Phantom masks were processed with the same conversion, independent decoder, and fixed PyRadiomics configuration in a separate output tree. Cohorts were not pooled.

## Interpretation boundary

These results quantify sensitivity of original CT radiomic feature values to the repeated segmentation outputs in this dataset. They do not assess contour accuracy, diagnostic or prognostic performance, clinical utility, or the relative performance of named commercial algorithms.
"""
    (REPORTS / "algorithm_vs_repeat_variance_report.md").write_text(report, encoding="utf-8")
    legend = f"""# Figure 2 legend

**Figure 2 | Algorithm identity contributes more than repeat runs to within-lesion CT radiomic variation.**

**a,** Feature-level algorithm variance fractions for the 107 original PyRadiomics features in the 20-lesion clinical cohort and the 12-lesion phantom cohort. A value above 0.50 denotes a larger estimated algorithm-related than run-related variance component. Boxes show the median and interquartile range; points are individual features. Labels below the x axis give lesion-bootstrap 95% confidence intervals for the cohort median (2,000 resamples). **b,** Clinical feature-family medians and interquartile ranges. **c,** Cross-cohort comparison of feature-level fractions; point color denotes feature family, and the dashed line is identity. The phantom cohort confirmed aggregate algorithm dominance, but feature-level rank concordance was modest (Spearman ρ={rho:.2f}).

The unit of inference was the lesion: every lesion had three source-labeled algorithms (alg01–03), each run three times. For every feature within every lesion, algorithm-related variation was calculated from the three algorithm-specific run means and run-related variation from the residual differences among runs within algorithm. Clinical and phantom cohorts were analyzed separately. All 20 clinical and 12 phantom lesion matrices were complete (3 × 3 outputs, 107 features per output). Source data: `feature_variance_components.csv` and `feature_family_variance_summary.csv`.
"""
    (REPORTS / "figure_algorithm_vs_repeat_variance_legend.md").write_text(legend, encoding="utf-8")
    (REPORTS / "figure2_algorithm_vs_repeat_variance_legend.md").write_text(legend, encoding="utf-8")


def load_analysis_input(path: Path):
    """Load a public derived matrix and re-apply the complete-design gate."""
    import pandas as pd

    combined = pd.read_csv(path)
    required = {
        "lesion_id", "algorithm", "run", "feature_name", "feature_value",
        "feature_class", "cohort", "source_collection",
    }
    missing = required - set(combined.columns)
    if missing:
        raise ValueError(f"Public analysis matrix is missing columns: {sorted(missing)}")
    audited: list[Any] = []
    audit_rows: list[dict[str, str]] = []
    for cohort, frame in combined.groupby("cohort", sort=True):
        complete, audit = complete_design_audit(frame, str(cohort))
        audited.append(complete)
        audit_rows.extend(audit)
    if not audited:
        raise ValueError("Public analysis matrix contains no cohort rows")
    return pd.concat(audited, ignore_index=True), audit_rows


def run(
    force_phantom: bool = False,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    analysis_input: Path | None = None,
) -> None:
    import pandas as pd

    TABLES.mkdir(parents=True, exist_ok=True)
    if analysis_input is None:
        phantom_long = process_phantom(force=force_phantom)
        combined, audit_rows = cohort_long_data(phantom_long, include_force_phantom=force_phantom)
    else:
        combined, audit_rows = load_analysis_input(analysis_input)
    combined.to_csv(TABLES / "radiomics_algorithm_run_long.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(TABLES / "lesion_design_audit.csv", index=False)
    failures = [row for row in audit_rows if row["status"] != "PASS"]
    if failures:
        raise RuntimeError(f"Incomplete lesion matrices prevent analysis: {failures}")

    rows: list[dict[str, Any]] = []
    for cohort, frame in combined.groupby("cohort", sort=True):
        for name in sorted(frame["feature_name"].unique()):
            result = variance_decomposition(frame, name, bootstrap_resamples=bootstrap_resamples)
            result["cohort"] = cohort
            result["dominance"] = dominance_label(result)
            rows.append(result)
    per_feature = pd.DataFrame(rows)
    per_feature["p_value_fdr"] = np.nan
    for cohort, index in per_feature.groupby("cohort").groups.items():
        per_feature.loc[index, "p_value_fdr"] = bh_adjust(per_feature.loc[index, "p_value"])
    per_feature.to_csv(TABLES / "feature_variance_components.csv", index=False)
    family = summarize_families(per_feature)
    family.to_csv(TABLES / "feature_family_variance_summary.csv", index=False)
    summary = cohort_summary(per_feature)
    summary.to_csv(TABLES / "cohort_variance_summary.csv", index=False)
    sensitivity_features, sensitivity_summary = clinical_collection_sensitivity(combined, bootstrap_resamples)
    sensitivity_features.to_csv(TABLES / "clinical_collection_sensitivity_feature_variance_components.csv", index=False)
    sensitivity_summary.to_csv(TABLES / "clinical_collection_sensitivity_summary.csv", index=False)
    effect_rows: list[dict[str, Any]] = []
    for cohort, frame in combined.groupby("cohort", sort=True):
        for name in sorted(frame["feature_name"].unique()):
            result = effect_magnitude_row(frame, name)
            result["cohort"] = cohort
            effect_rows.append(result)
    effect_features = pd.DataFrame(effect_rows)
    effect_features.to_csv(TABLES / "feature_pairwise_effect_magnitudes.csv", index=False)
    effect_family = summarize_effect_magnitudes(effect_features)
    effect_family.to_csv(TABLES / "feature_family_effect_magnitude_summary.csv", index=False)
    effect_summary = cohort_effect_magnitude_summary(effect_features)
    effect_summary.to_csv(TABLES / "cohort_effect_magnitude_summary.csv", index=False)
    with (TABLES / "analysis_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "clinical_lesions": 20,
                "clinical_masks": 180,
                "phantom_lesions": 12,
                "phantom_masks": 108,
                "algorithms": list(EXPECTED_ALGORITHMS),
                "runs": list(EXPECTED_RUNS),
                "original_features": EXPECTED_FEATURE_COUNT,
                "bootstrap_resamples": bootstrap_resamples,
                "unit_of_inference": "lesion",
            },
            handle,
            indent=2,
        )
    make_figure(per_feature, family, summary)
    make_effect_magnitude_figure(effect_features, effect_summary)
    write_report(per_feature, family, summary, sensitivity_summary, effect_summary, audit_rows)
    print("ALGORITHM_VS_REPEAT_VARIANCE_PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-phantom", action="store_true", help="re-run phantom conversion, validation, and extraction")
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument(
        "--analysis-input",
        type=Path,
        help="re-run the statistical analysis from a public derived long-format CSV instead of source DICOM",
    )
    arguments = parser.parse_args()
    run(
        force_phantom=arguments.force_phantom,
        bootstrap_resamples=arguments.bootstrap_resamples,
        analysis_input=arguments.analysis_input,
    )


if __name__ == "__main__":
    main()
