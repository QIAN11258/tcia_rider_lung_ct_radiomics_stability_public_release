#!/usr/bin/env python3
from __future__ import annotations

from collections import Counter

from audit_utils import DATA_RAW, LOGS, TABLES, discover_candidate_dicom_files, ensure_project_dirs, read_csv
from matching_utils import MATCHED_STATUSES, canonical_kernel, canonical_slice_thickness


REPORT_PATH = LOGS / "feasibility_audit_report.md"


def count_unique(rows: list[dict[str, str]], key: str) -> int:
    return len({row.get(key, "") for row in rows if row.get(key, "")})


def success_rate(rows: list[dict[str, str]], success_status: str = "SUCCESS") -> tuple[int, int, str]:
    evaluable = [row for row in rows if row.get("status") not in {"", "BLOCKED"}]
    if not evaluable:
        evaluable = rows
    successes = sum(1 for row in evaluable if row.get("status") == success_status)
    total = len(evaluable)
    if total == 0:
        return successes, total, "NA"
    return successes, total, f"{successes}/{total} ({successes / total:.1%})"


def status_counts(rows: list[dict[str, str]], key: str = "status") -> str:
    if not rows:
        return "none"
    counts = Counter(row.get(key, "UNKNOWN") or "UNKNOWN" for row in rows)
    return ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))


def coverage_text(ct_rows: list[dict[str, str]]) -> tuple[str, str]:
    thickness_counts = Counter(canonical_slice_thickness(row.get("SliceThickness")) for row in ct_rows)
    kernel_counts = Counter(canonical_kernel(row.get("ConvolutionKernel")) for row in ct_rows)
    thickness = ", ".join(f"{key}: {thickness_counts.get(key, 0)}" for key in ["1.25mm", "2.5mm", "5mm", "other", "unknown"])
    kernels = ", ".join(f"{key}: {kernel_counts.get(key, 0)}" for key in ["lung", "standard", "other", "unknown"])
    return thickness, kernels


def determine_final_status(
    ct_series_count: int,
    seg_file_count: int,
    matched_pairs: int,
    conversion_successes: int,
    radiomics_successes: int,
) -> str:
    if ct_series_count > 0 and seg_file_count > 0 and matched_pairs > 0 and conversion_successes > 0 and radiomics_successes > 0:
        return "FEASIBILITY_PASS"
    if ct_series_count == 0 or seg_file_count == 0 or matched_pairs == 0:
        return "FEASIBILITY_BLOCKED"
    return "FEASIBILITY_PARTIAL_PASS"


def blockers(
    local_file_count: int,
    ct_series_count: int,
    seg_file_count: int,
    matched_pairs: int,
    conversion_rows: list[dict[str, str]],
    radiomics_rows: list[dict[str, str]],
) -> list[str]:
    output = []
    if local_file_count == 0:
        output.append("data_raw/ contains no local DICOM files; DICOM read, CT-SEG matching, conversion, and radiomics are blocked until data are downloaded.")
    if ct_series_count == 0:
        output.append("No local CT series were detected.")
    if seg_file_count == 0:
        output.append("No local DICOM SEG files were detected.")
    if matched_pairs == 0:
        output.append("No CT-SEG pairs were matched.")
    for row in conversion_rows:
        if row.get("status") in {"BLOCKED", "FAILED"} and row.get("error"):
            output.append(f"SEG conversion {row.get('status')}: {row.get('error')}")
            break
    for row in radiomics_rows:
        if row.get("status") in {"BLOCKED", "FAILED"} and row.get("error"):
            output.append(f"PyRadiomics {row.get('status')}: {row.get('error')}")
            break
    return output or ["No major blockers were detected in generated audit tables."]


def main() -> int:
    ensure_project_dirs()
    local_files = discover_candidate_dicom_files(DATA_RAW)
    ct_rows = read_csv(TABLES / "ct_series_metadata.csv")
    seg_rows = read_csv(TABLES / "seg_metadata.csv")
    match_rows = read_csv(TABLES / "ct_seg_match_table.csv")
    coverage_rows = read_csv(TABLES / "reconstruction_setting_coverage.csv")
    conversion_rows = read_csv(TABLES / "seg_conversion_pilot_status.csv")
    radiomics_rows = read_csv(TABLES / "pyradiomics_pilot_status.csv")
    tcia_collection_rows = read_csv(TABLES / "tcia_collection_audit.csv")
    ct_series_count = count_unique(ct_rows, "SeriesInstanceUID")
    seg_file_count = count_unique(seg_rows, "seg_file")
    matched_pairs = sum(1 for row in match_rows if row.get("match_status") in MATCHED_STATUSES)
    conversion_successes, conversion_total, conversion_rate = success_rate(conversion_rows)
    radiomics_successes, radiomics_total, radiomics_rate = success_rate(radiomics_rows)
    thickness_text, kernel_text = coverage_text(ct_rows)
    final_status = determine_final_status(
        ct_series_count,
        seg_file_count,
        matched_pairs,
        conversion_successes,
        radiomics_successes,
    )
    block_list = blockers(
        len(local_files),
        ct_series_count,
        seg_file_count,
        matched_pairs,
        conversion_rows,
        radiomics_rows,
    )
    lines = [
        "# Step 0 Feasibility Audit Report",
        "",
        "## 1. Project Purpose",
        "Audit whether TCIA RIDER-LUNG-CT and RIDER-LUNGCT-SEG can support a later radiomics reproducibility study of reconstruction slice thickness and kernel-dependent feature stability in NSCLC same-day repeat CT.",
        "",
        "## 2. Data Sources",
        "- CT target: TCIA RIDER-LUNG-CT / NBIA collection label `RIDER Lung CT`.",
        "- Segmentation target: TCIA analysis result `RIDER-LUNGCT-SEG`.",
        "- This Step 0 report does not run full radiomics statistics, ICC, CV, CCC, survival analysis, or manuscript results.",
        "",
        "## 3. Local File Counts",
        f"- Files under data_raw/: {len(local_files)}",
        f"- CT series detected locally: {ct_series_count}",
        f"- SEG files detected locally: {seg_file_count}",
        "",
        "## 4. TCIA Access Audit",
        f"- Collection audit rows: {len(tcia_collection_rows)}",
        f"- TCIA collection statuses: {status_counts(tcia_collection_rows, 'api_status')}",
        "",
        "## 5. CT-SEG Matching",
        f"- CT-SEG match rows: {len(match_rows)}",
        f"- Successfully matched CT-SEG pairs: {matched_pairs}",
        f"- Match status counts: {status_counts(match_rows, 'match_status')}",
        "",
        "## 6. Reconstruction Setting Coverage",
        f"- Slice thickness categories among local CT series: {thickness_text}",
        f"- Kernel categories among local CT series: {kernel_text}",
        f"- Coverage table rows: {len(coverage_rows)}",
        "",
        "## 7. DICOM SEG to Mask Pilot",
        f"- Conversion status counts: {status_counts(conversion_rows)}",
        f"- Conversion success rate: {conversion_rate}",
        "",
        "## 8. PyRadiomics Pilot",
        f"- PyRadiomics status counts: {status_counts(radiomics_rows)}",
        f"- PyRadiomics pilot success rate: {radiomics_rate}",
        "",
        "## 9. Main Blocking Points",
    ]
    lines.extend(f"- {item}" for item in block_list)
    lines.extend(
        [
            "",
            "## 10. Next Step Recommendations",
            "- Download RIDER Lung CT image DICOM and RIDER-LUNGCT-SEG segmentation files into data_raw/ using TCIA/NBIA Data Retriever or the TCIA web cart.",
            "- Re-run run_all_step0_feasibility.py after local DICOM files are present.",
            "- Inspect pilot_overlay_png images manually before trusting any radiomics extraction.",
            "- Only proceed to full reproducibility statistics after CT, SEG, UID matching, mask conversion, and PyRadiomics pilot all pass.",
            "",
            "## 11. Final Determination",
            f"FINAL_FEASIBILITY_STATUS: {final_status}",
            "",
        ]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    print(f"FINAL_FEASIBILITY_STATUS: {final_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
