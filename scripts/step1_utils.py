from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from matching_utils import canonical_kernel, canonical_slice_thickness, parse_float


SCAN_LABEL_NOT_INFERRED = "SCAN_LABEL_NOT_RELIABLY_INFERRED"
MAIN_RECONSTRUCTION_SETTINGS = [
    "1.25mm_lung",
    "1.25mm_standard",
    "2.5mm_lung",
    "2.5mm_standard",
    "5mm_lung",
    "5mm_standard",
]
FEATURE_PREFIX = "original_"
ICC_MODEL_LABEL = "two-way mixed-effects absolute agreement, single measure"


def audit_slice_spacing(
    positions_mm: Sequence[float],
    tolerance_mm: float = 0.01,
) -> dict[str, float | int | str]:
    positions = sorted(float(value) for value in positions_mm)
    if len(positions) < 2:
        return {
            "position_count": len(positions),
            "median_spacing_mm": math.nan,
            "minimum_spacing_mm": math.nan,
            "maximum_spacing_mm": math.nan,
            "max_deviation_mm": math.nan,
            "uniform": "NO",
            "reason": "INSUFFICIENT_SLICE_POSITIONS",
        }

    differences = np.diff(np.asarray(positions, dtype=float))
    median_spacing = float(np.median(differences))
    max_deviation = float(np.max(np.abs(differences - median_spacing)))
    uniform = median_spacing > 0 and max_deviation <= float(tolerance_mm)
    return {
        "position_count": len(positions),
        "median_spacing_mm": median_spacing,
        "minimum_spacing_mm": float(np.min(differences)),
        "maximum_spacing_mm": float(np.max(differences)),
        "max_deviation_mm": max_deviation,
        "uniform": "YES" if uniform else "NO",
        "reason": "" if uniform else "NONUNIFORM_OR_DUPLICATE_SLICE_POSITIONS",
    }


def slice_coordinate(image_position: Sequence[float], image_orientation: Sequence[float]) -> float:
    if len(image_position) < 3 or len(image_orientation) < 6:
        raise ValueError("Image position requires 3 values and orientation requires 6 values")
    row = np.asarray(image_orientation[:3], dtype=float)
    column = np.asarray(image_orientation[3:6], dtype=float)
    normal = np.cross(row, column)
    norm = float(np.linalg.norm(normal))
    if norm <= 0:
        raise ValueError("Image orientation row and column vectors do not define a slice normal")
    normal /= norm
    return float(np.dot(np.asarray(image_position[:3], dtype=float), normal))


def standardize_slice_thickness(value: Any) -> str:
    return canonical_slice_thickness(value)


def standardize_kernel(value: Any) -> str:
    return canonical_kernel(value)


def reconstruction_setting_label(slice_label: str, kernel_label: str) -> str:
    if slice_label in {"unknown", ""} or kernel_label in {"unknown", ""}:
        return "unknown"
    if slice_label == "other" or kernel_label == "other":
        return "other"
    return f"{slice_label}_{kernel_label}"


def display_slice_label(slice_label: str) -> str:
    return {
        "1.25mm": "1.25 mm",
        "2.5mm": "2.5 mm",
        "5mm": "5 mm",
        "other": "other",
        "unknown": "unknown",
    }.get(slice_label, slice_label)


def safe_filename_token(value: Any, fallback: str = "unknown") -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        text = fallback
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return text.strip("._-") or fallback


def uid_short(uid: Any, length: int = 12) -> str:
    text = "" if uid is None else str(uid).strip()
    if not text:
        return "uid_unknown"
    return safe_filename_token(text[-length:])


def parse_date_from_series_dir(series_dir: Any) -> str:
    text = "" if series_dir is None else str(series_dir)
    match = re.search(r"(?:^|/)(\d{2})-(\d{2})-(\d{4})-[^/]*", text)
    if not match:
        return ""
    month, day, year = match.groups()
    try:
        return datetime(int(year), int(month), int(day)).date().isoformat()
    except ValueError:
        return ""


def infer_scan_labels(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        copied = dict(row)
        grouped[str(copied.get("patient_id", ""))].append(copied)

    labeled: list[dict[str, Any]] = []
    for patient_id in sorted(grouped):
        patient_rows = grouped[patient_id]
        dates = sorted({str(row.get("study_date", "")).strip() for row in patient_rows if str(row.get("study_date", "")).strip()})
        reliable = len(dates) == 2 and all(str(row.get("study_date", "")).strip() in dates for row in patient_rows)
        date_to_label = {dates[0]: "test", dates[1]: "retest"} if reliable else {}
        for row in patient_rows:
            date = str(row.get("study_date", "")).strip()
            if reliable:
                row["scan_label"] = date_to_label[date]
                row["scan_label_source"] = "series_dir_date_folder"
                row["scan_label_na_reason"] = ""
            else:
                row["scan_label"] = SCAN_LABEL_NOT_INFERRED
                row["scan_label_source"] = ""
                if not dates:
                    reason = "NO_STUDY_DATE_AVAILABLE"
                else:
                    reason = f"PATIENT_HAS_{len(dates)}_UNIQUE_STUDY_DATES"
                row["scan_label_na_reason"] = reason
        labeled.extend(patient_rows)
    return labeled


def feature_class_from_name(feature_name: Any) -> str:
    text = "" if feature_name is None else str(feature_name)
    if not text.startswith(FEATURE_PREFIX):
        return "unknown"
    parts = text.split("_", 2)
    return parts[1] if len(parts) >= 3 else "unknown"


def original_feature_columns(columns: Sequence[str]) -> list[str]:
    return [column for column in columns if str(column).startswith(FEATURE_PREFIX)]


def as_float(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return float(value)
        except Exception:
            return math.nan
    text = str(value).strip()
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def finite_float_array(values: Iterable[Any]) -> np.ndarray:
    arr = np.array([as_float(value) for value in values], dtype=float)
    return arr[np.isfinite(arr)]


def coefficient_of_variation_percent(values: Iterable[Any], near_zero_epsilon: float = 1e-8) -> tuple[float, str]:
    arr = finite_float_array(values)
    if arr.size < 2:
        return math.nan, "INSUFFICIENT_VALUES"
    mean = float(np.mean(arr))
    scale = float(np.mean(np.abs(arr)))
    if abs(mean) <= near_zero_epsilon * max(scale, 1.0):
        return math.nan, "CV_UNSTABLE_MEAN_NEAR_ZERO"
    return float(np.std(arr, ddof=1) / abs(mean) * 100.0), ""


def icc_two_way_mixed_absolute_agreement(matrix: Any) -> tuple[float, str]:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        return math.nan, "ICC_INPUT_NOT_2D"
    values = values[np.all(np.isfinite(values), axis=1)]
    n_subjects, n_raters = values.shape if values.ndim == 2 else (0, 0)
    if n_subjects < 2:
        return math.nan, "INSUFFICIENT_PAIRED_SUBJECTS"
    if n_raters < 2:
        return math.nan, "INSUFFICIENT_REPEATED_MEASURES"
    if float(np.nanvar(values)) <= 0.0:
        return math.nan, "ZERO_VARIANCE"

    grand_mean = float(np.mean(values))
    subject_means = np.mean(values, axis=1)
    rater_means = np.mean(values, axis=0)

    ss_subject = n_raters * float(np.sum((subject_means - grand_mean) ** 2))
    ss_rater = n_subjects * float(np.sum((rater_means - grand_mean) ** 2))
    residual = values - subject_means[:, None] - rater_means[None, :] + grand_mean
    ss_error = float(np.sum(residual**2))

    ms_subject = ss_subject / (n_subjects - 1)
    ms_rater = ss_rater / (n_raters - 1)
    ms_error = ss_error / ((n_subjects - 1) * (n_raters - 1))
    denominator = ms_subject + (n_raters - 1) * ms_error + (n_raters * (ms_rater - ms_error) / n_subjects)
    if abs(denominator) <= 1e-12:
        return math.nan, "ICC_DENOMINATOR_ZERO"
    return float((ms_subject - ms_error) / denominator), ""


def spearman_correlation(x_values: Iterable[Any], y_values: Iterable[Any]) -> tuple[float, str]:
    try:
        from scipy.stats import spearmanr
    except Exception as exc:
        return math.nan, f"SCIPY_UNAVAILABLE: {type(exc).__name__}: {exc}"
    x = np.asarray([as_float(value) for value in x_values], dtype=float)
    y = np.asarray([as_float(value) for value in y_values], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return math.nan, "INSUFFICIENT_PAIRED_SUBJECTS"
    if float(np.var(x)) <= 0.0 or float(np.var(y)) <= 0.0:
        return math.nan, "ZERO_VARIANCE"
    result = spearmanr(x, y)
    return float(result.statistic), ""


def concordance_correlation_coefficient(x_values: Iterable[Any], y_values: Iterable[Any]) -> tuple[float, str]:
    x = np.asarray([as_float(value) for value in x_values], dtype=float)
    y = np.asarray([as_float(value) for value in y_values], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return math.nan, "INSUFFICIENT_PAIRED_SUBJECTS"
    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    var_x = float(np.var(x))
    var_y = float(np.var(y))
    covariance = float(np.mean((x - mean_x) * (y - mean_y)))
    denominator = var_x + var_y + (mean_x - mean_y) ** 2
    if abs(denominator) <= 1e-12:
        return math.nan, "CCC_DENOMINATOR_ZERO"
    return float((2.0 * covariance) / denominator), ""


def median_absolute_percent_difference(x_values: Iterable[Any], y_values: Iterable[Any]) -> tuple[float, str]:
    x = np.asarray([as_float(value) for value in x_values], dtype=float)
    y = np.asarray([as_float(value) for value in y_values], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return math.nan, "INSUFFICIENT_PAIRED_SUBJECTS"
    denominator = (np.abs(x) + np.abs(y)) / 2.0
    valid = denominator > 1e-12
    if not np.any(valid):
        return math.nan, "PERCENT_DIFFERENCE_DENOMINATOR_ZERO"
    return float(np.median(np.abs(x[valid] - y[valid]) / denominator[valid] * 100.0)), ""


def classify_stability(icc: Any, cv_percent: Any) -> str:
    icc_value = as_float(icc)
    cv_value = as_float(cv_percent)
    if not np.isfinite(icc_value) or not np.isfinite(cv_value):
        return "not evaluable"
    if icc_value >= 0.90 and cv_value < 10.0:
        return "highly stable"
    if icc_value >= 0.75 and cv_value < 20.0:
        return "stable"
    if icc_value < 0.75 or cv_value >= 20.0:
        return "unstable"
    return "not evaluable"


def benjamini_hochberg(p_values: Sequence[Any]) -> list[float]:
    values = np.asarray([as_float(value) for value in p_values], dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_indices = np.where(np.isfinite(values))[0]
    if finite_indices.size == 0:
        return adjusted.tolist()
    finite_values = values[finite_indices]
    order = np.argsort(finite_values)
    ranked = finite_values[order]
    m = float(len(ranked))
    running = 1.0
    corrected = np.empty_like(ranked)
    for reverse_index in range(len(ranked) - 1, -1, -1):
        rank = reverse_index + 1
        running = min(running, ranked[reverse_index] * m / rank)
        corrected[reverse_index] = running
    original_order_corrected = np.empty_like(corrected)
    original_order_corrected[order] = corrected
    adjusted[finite_indices] = np.clip(original_order_corrected, 0.0, 1.0)
    return adjusted.tolist()


def pair_output_stem(index: int, patient_id: Any, series_uid: Any, slice_label: str, kernel_label: str) -> str:
    patient = safe_filename_token(patient_id, "patient_unknown")
    return f"pair_{index:04d}_{patient}_{uid_short(series_uid)}_{safe_filename_token(slice_label)}_{safe_filename_token(kernel_label)}"


def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def format_float(value: Any) -> str:
    number = as_float(value)
    if not np.isfinite(number):
        return ""
    return f"{number:.10g}"
