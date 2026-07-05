#!/usr/bin/env python3
from __future__ import annotations

from collections import defaultdict

from audit_utils import LOGS, TABLES, ensure_project_dirs, read_csv, setup_file_logger, write_csv
from matching_utils import build_match_rows, patient_match_summary, reconstruction_coverage_rows


MATCH_FIELDS = [
    "seg_file",
    "seg_patient_id",
    "seg_study_uid",
    "seg_series_uid",
    "referenced_series_uid",
    "segment_count",
    "segment_labels",
    "match_status",
    "matched_ct_patient_id",
    "matched_ct_study_uid",
    "matched_ct_series_uid",
    "candidate_ct_series_count",
    "match_reason",
]

COVERAGE_FIELDS = [
    "PatientID",
    "slice_thickness_category",
    "kernel_category",
    "ct_series_count",
    "matched_pair_count",
    "series_uids",
]


def collapse_seg_rows(seg_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], dict[str, str]] = {}
    labels: dict[tuple[str, str], set[str]] = defaultdict(set)
    numbers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in seg_rows:
        key = (row.get("seg_file", ""), row.get("SeriesInstanceUID", ""))
        grouped.setdefault(key, row)
        if row.get("segment_label"):
            labels[key].add(row["segment_label"])
        if row.get("segment_number"):
            numbers[key].add(row["segment_number"])
    collapsed = []
    for key, row in grouped.items():
        item = dict(row)
        item["segment_labels"] = ";".join(sorted(labels[key]))
        item["segment_count"] = str(len(numbers[key]) or len(labels[key]) or 1)
        collapsed.append(item)
    return collapsed


def add_segment_context(match_rows: list[dict[str, str]], seg_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_file = {row.get("seg_file", ""): row for row in seg_rows}
    output = []
    for row in match_rows:
        seg = by_file.get(row.get("seg_file", ""), {})
        output.append(
            {
                **row,
                "segment_count": seg.get("segment_count", ""),
                "segment_labels": seg.get("segment_labels", ""),
            }
        )
    return output


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("ct_seg_matching_audit", LOGS / "ct_seg_matching_audit.txt")
    logger.info("# CT-SEG Matching Audit")
    ct_rows = read_csv(TABLES / "ct_series_metadata.csv")
    seg_rows_raw = read_csv(TABLES / "seg_metadata.csv")
    seg_rows = collapse_seg_rows(seg_rows_raw)
    logger.info("CT series rows: %s", len(ct_rows))
    logger.info("SEG file rows: %s", len(seg_rows))
    match_rows = add_segment_context(build_match_rows(ct_rows, seg_rows), seg_rows)
    coverage_rows = reconstruction_coverage_rows(ct_rows, match_rows)
    summary_rows = patient_match_summary(match_rows)
    for row in summary_rows:
        logger.info(
            "Patient %s: matched=%s exact=%s geometry=%s ambiguous=%s unmatched=%s",
            row["PatientID"],
            row["matched_pairs"],
            row["exact_uid_pairs"],
            row["geometry_pairs"],
            row["ambiguous_pairs"],
            row["unmatched_pairs"],
        )
    logger.info("Match statuses: %s", {status: sum(1 for row in match_rows if row["match_status"] == status) for status in sorted({row["match_status"] for row in match_rows})})
    logger.info("Coverage rows: %s", len(coverage_rows))
    write_csv(TABLES / "ct_seg_match_table.csv", match_rows, MATCH_FIELDS)
    write_csv(TABLES / "reconstruction_setting_coverage.csv", coverage_rows, COVERAGE_FIELDS)
    print(f"Wrote {TABLES / 'ct_seg_match_table.csv'}")
    print(f"Wrote {TABLES / 'reconstruction_setting_coverage.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
