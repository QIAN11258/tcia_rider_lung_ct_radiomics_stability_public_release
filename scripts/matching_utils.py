from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable


MATCHED_STATUSES = {"MATCHED_EXACT_UID", "MATCHED_STUDY_PATIENT_GEOMETRY"}


def normalize_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def normalize_uid(value: Any) -> str:
    return normalize_text(value)


def parse_float(value: Any) -> float | None:
    text = normalize_text(value)
    if not text:
        return None
    try:
        return float(text.split("\\")[0].split(",")[0].strip())
    except ValueError:
        return None


def parse_spacing(value: Any) -> tuple[float, ...]:
    text = normalize_text(value)
    if not text:
        return ()
    parts = text.replace(",", "\\").split("\\")
    values = []
    for part in parts:
        try:
            values.append(float(part.strip()))
        except ValueError:
            continue
    return tuple(values)


def almost_equal(a: float | None, b: float | None, tolerance: float = 1e-3) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tolerance


def canonical_slice_thickness(value: Any) -> str:
    parsed = parse_float(value)
    if parsed is None:
        return "unknown"
    targets = [(1.25, "1.25mm"), (2.5, "2.5mm"), (5.0, "5mm")]
    for target, label in targets:
        if abs(parsed - target) <= 0.05:
            return label
    return "other"


def canonical_kernel(value: Any) -> str:
    text = normalize_text(value).lower()
    if not text:
        return "unknown"
    if "lung" in text or text in {"b70f", "b80f", "fc51", "sharp"}:
        return "lung"
    if "standard" in text or "std" in text or text in {"b30f", "b31f", "b40f", "smooth"}:
        return "standard"
    return "other"


def same_geometry(ct_row: dict[str, str], seg_row: dict[str, str]) -> bool:
    row_match = normalize_text(ct_row.get("Rows")) == normalize_text(seg_row.get("Rows"))
    col_match = normalize_text(ct_row.get("Columns")) == normalize_text(seg_row.get("Columns"))
    if not row_match or not col_match:
        return False
    ct_spacing = parse_spacing(ct_row.get("PixelSpacing"))
    seg_spacing = parse_spacing(seg_row.get("PixelSpacing"))
    if ct_spacing and seg_spacing and len(ct_spacing) >= 2 and len(seg_spacing) >= 2:
        return almost_equal(ct_spacing[0], seg_spacing[0], 1e-3) and almost_equal(
            ct_spacing[1], seg_spacing[1], 1e-3
        )
    return True


def build_match_rows(ct_rows: Iterable[dict[str, str]], seg_rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    ct_rows = list(ct_rows)
    seg_rows = list(seg_rows)
    ct_by_series = {normalize_uid(row.get("SeriesInstanceUID")): row for row in ct_rows if row.get("SeriesInstanceUID")}
    output = []
    for seg in seg_rows:
        referenced_uid = normalize_uid(seg.get("ReferencedSeriesInstanceUID"))
        base = {
            "seg_file": normalize_text(seg.get("seg_file") or seg.get("file_path")),
            "seg_patient_id": normalize_text(seg.get("PatientID")),
            "seg_study_uid": normalize_text(seg.get("StudyInstanceUID")),
            "seg_series_uid": normalize_text(seg.get("SeriesInstanceUID")),
            "referenced_series_uid": referenced_uid,
            "match_status": "UNMATCHED",
            "matched_ct_patient_id": "",
            "matched_ct_study_uid": "",
            "matched_ct_series_uid": "",
            "candidate_ct_series_count": "0",
            "match_reason": "",
        }
        if referenced_uid and referenced_uid in ct_by_series:
            ct = ct_by_series[referenced_uid]
            output.append(
                {
                    **base,
                    "match_status": "MATCHED_EXACT_UID",
                    "matched_ct_patient_id": normalize_text(ct.get("PatientID")),
                    "matched_ct_study_uid": normalize_text(ct.get("StudyInstanceUID")),
                    "matched_ct_series_uid": normalize_text(ct.get("SeriesInstanceUID")),
                    "candidate_ct_series_count": "1",
                    "match_reason": "SEG ReferencedSeriesInstanceUID matched CT SeriesInstanceUID",
                }
            )
            continue
        candidates = [
            ct
            for ct in ct_rows
            if normalize_text(ct.get("PatientID")) == normalize_text(seg.get("PatientID"))
            and normalize_text(ct.get("StudyInstanceUID")) == normalize_text(seg.get("StudyInstanceUID"))
        ]
        geometry_candidates = [ct for ct in candidates if same_geometry(ct, seg)]
        if len(geometry_candidates) == 1:
            ct = geometry_candidates[0]
            output.append(
                {
                    **base,
                    "match_status": "MATCHED_STUDY_PATIENT_GEOMETRY",
                    "matched_ct_patient_id": normalize_text(ct.get("PatientID")),
                    "matched_ct_study_uid": normalize_text(ct.get("StudyInstanceUID")),
                    "matched_ct_series_uid": normalize_text(ct.get("SeriesInstanceUID")),
                    "candidate_ct_series_count": "1",
                    "match_reason": "Unique CT series matched PatientID + StudyInstanceUID + Rows/Columns/PixelSpacing",
                }
            )
        elif len(geometry_candidates) > 1:
            output.append(
                {
                    **base,
                    "match_status": "AMBIGUOUS",
                    "candidate_ct_series_count": str(len(geometry_candidates)),
                    "match_reason": "Multiple CT series matched PatientID + StudyInstanceUID + geometry",
                }
            )
        else:
            output.append(
                {
                    **base,
                    "match_status": "UNMATCHED",
                    "candidate_ct_series_count": str(len(candidates)),
                    "match_reason": "No exact referenced UID match and no unique geometry fallback candidate",
                }
            )
    return output


def reconstruction_coverage_rows(
    ct_rows: Iterable[dict[str, str]], match_rows: Iterable[dict[str, str]]
) -> list[dict[str, str]]:
    ct_rows = list(ct_rows)
    matched_counts = Counter()
    for row in match_rows:
        if row.get("match_status") in MATCHED_STATUSES and row.get("matched_ct_series_uid"):
            matched_counts[row["matched_ct_series_uid"]] += 1
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ct in ct_rows:
        key = (
            normalize_text(ct.get("PatientID")),
            canonical_slice_thickness(ct.get("SliceThickness")),
            canonical_kernel(ct.get("ConvolutionKernel")),
        )
        item = grouped.setdefault(
            key,
            {
                "PatientID": key[0],
                "slice_thickness_category": key[1],
                "kernel_category": key[2],
                "ct_series_count": 0,
                "matched_pair_count": 0,
                "series_uids": [],
            },
        )
        item["ct_series_count"] += 1
        series_uid = normalize_text(ct.get("SeriesInstanceUID"))
        item["series_uids"].append(series_uid)
        item["matched_pair_count"] += matched_counts.get(series_uid, 0)
    rows = []
    for item in grouped.values():
        rows.append(
            {
                "PatientID": item["PatientID"],
                "slice_thickness_category": item["slice_thickness_category"],
                "kernel_category": item["kernel_category"],
                "ct_series_count": str(item["ct_series_count"]),
                "matched_pair_count": str(item["matched_pair_count"]),
                "series_uids": ";".join(uid for uid in item["series_uids"] if uid),
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            row["PatientID"],
            row["slice_thickness_category"],
            row["kernel_category"],
        ),
    )


def patient_match_summary(match_rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, Counter] = defaultdict(Counter)
    for row in match_rows:
        patient_id = row.get("seg_patient_id") or row.get("matched_ct_patient_id") or "UNKNOWN"
        grouped[patient_id][row.get("match_status", "UNKNOWN")] += 1
    rows = []
    for patient_id, counter in grouped.items():
        rows.append(
            {
                "PatientID": patient_id,
                "matched_pairs": str(sum(counter[status] for status in MATCHED_STATUSES)),
                "exact_uid_pairs": str(counter["MATCHED_EXACT_UID"]),
                "geometry_pairs": str(counter["MATCHED_STUDY_PATIENT_GEOMETRY"]),
                "ambiguous_pairs": str(counter["AMBIGUOUS"]),
                "unmatched_pairs": str(counter["UNMATCHED"]),
            }
        )
    return sorted(rows, key=lambda row: row["PatientID"])
