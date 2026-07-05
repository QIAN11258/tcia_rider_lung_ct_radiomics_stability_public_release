#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path

from audit_utils import LOGS, MANUSCRIPT_HANDOFF, TABLES, ensure_project_dirs, setup_file_logger


def require_pandas():
    if importlib.util.find_spec("pandas") is None:
        raise ImportError("pandas is required to generate the Step 1 report")
    import pandas as pd

    return pd


def read_csv_or_empty(pd, path: Path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def table_value(table1, item: str, default: str = "0") -> str:
    if table1.empty or "item" not in table1.columns:
        return default
    rows = table1[table1["item"] == item]
    if rows.empty:
        return default
    value = rows["value"].iloc[0]
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except Exception:
        pass
    return str(value)


def first_class_summary(by_class) -> str:
    if by_class.empty or "stable_or_highly_stable_percent" not in by_class.columns:
        return "No feature class had evaluable stability summaries."
    ranked = by_class.copy()
    ranked["stable_percent_numeric"] = ranked["stable_or_highly_stable_percent"].astype(float)
    ranked = ranked.sort_values("stable_percent_numeric", ascending=False)
    best = ranked.iloc[0]
    return (
        f"The highest stable/highly stable proportion was observed for {best['feature_class']} "
        f"features ({best['stable_or_highly_stable_percent']:.1f}%)."
    )


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("generate_step1_report", LOGS / "generate_step1_report.txt")
    logger.info("# Generate Step 1 Report and Manuscript Handoff")
    try:
        pd = require_pandas()
    except ImportError as exc:
        logger.info("BLOCKED: %s", exc)
        return 0

    table1 = read_csv_or_empty(pd, TABLES / "table1_dataset_and_reconstruction_summary.csv")
    by_class = read_csv_or_empty(pd, TABLES / "table2_feature_stability_by_class.csv")
    stable = read_csv_or_empty(pd, TABLES / "table3_top_stable_features.csv")
    unstable = read_csv_or_empty(pd, TABLES / "table4_top_unstable_features.csv")
    failures = read_csv_or_empty(pd, TABLES / "supplementary_table_extraction_failures.csv")

    exact_pairs = table_value(table1, "Exact UID-matched CT-SEG pairs included")
    converted = table_value(table1, "Successful DICOM SEG conversions")
    conversion_failures = table_value(table1, "Failed DICOM SEG conversions")
    extracted = table_value(table1, "Successful PyRadiomics extractions")
    extraction_failures = table_value(table1, "Failed PyRadiomics extractions")
    patients = table_value(table1, "Patients in analysis matrix")
    pairs = table_value(table1, "Image-mask pairs in analysis matrix")
    features = table_value(table1, "Original feature columns")
    complete_coverage = table_value(table1, "Patients with complete six-setting coverage")
    reliable_rows = table_value(table1, "Rows with reliable test/retest labels")
    unreliable_rows = table_value(table1, "Rows without reliable test/retest labels")

    status = "STEP1_PASS"
    if converted == "0" or extracted == "0" or pairs == "0":
        status = "STEP1_BLOCKED"
    elif conversion_failures != "0" or extraction_failures != "0" or reliable_rows == "0":
        status = "STEP1_PARTIAL_WITH_RECORDED_LIMITATIONS"

    bullets = f"""
# Step 1 Result Bullets

- Exact UID-matched CT-SEG pairs included: {exact_pairs}.
- Successful DICOM SEG conversions: {converted}; failed conversions recorded: {conversion_failures}.
- Successful PyRadiomics extractions: {extracted}; extraction failures recorded: {extraction_failures}.
- Analysis matrix: {pairs} image-mask pairs from {patients} patients.
- Original PyRadiomics features per successful pair: {features}.
- Patients with complete six-setting reconstruction coverage: {complete_coverage}.
- Rows with conservative test/retest labels: {reliable_rows}; rows without reliable scan labels: {unreliable_rows}.
- {first_class_summary(by_class)}
- Stable feature table rows: {len(stable)}. Unstable feature table rows: {len(unstable)}.
- Failure audit rows: {len(failures)}.
- FINAL_STEP1_STATUS: {status}
"""

    methods_extraction = f"""
# Methods: Radiomics Extraction

DICOM segmentation objects were paired with CT series using the Step 0 CT-SEG matching table. Step 1 included only `MATCHED_EXACT_UID` pairs and excluded ambiguous or unmatched segmentations. Each exact CT-SEG pair was converted to an image NIfTI and binary mask NIfTI using the validated Step 0 pydicom and SimpleITK workflow. Image-mask size, spacing, origin, direction, and non-zero mask voxel count were audited before feature extraction.

PyRadiomics was run with `scripts/pyradiomics_params.yaml`. Only original feature classes were enabled: shape, firstorder, GLCM, GLRLM, GLSZM, GLDM, and NGTDM. Diagnostic outputs were written separately from the main feature table. No wavelet, LoG, deep learning, clinical prediction, survival, or subtype prediction analyses were performed.
"""

    methods_statistics = """
# Methods: Stability Statistics

Reconstruction slice thickness was standardized to 1.25 mm, 2.5 mm, 5 mm, other, or unknown. Reconstruction kernels were standardized to lung, standard, other, or unknown. The six primary reconstruction settings were 1.25mm_lung, 1.25mm_standard, 2.5mm_lung, 2.5mm_standard, 5mm_lung, and 5mm_standard.

Test/retest labels were inferred only when a patient had exactly two identifiable study dates in the local TCIA date-folder metadata. Patients with one, three, or more dates were marked `SCAN_LABEL_NOT_RELIABLY_INFERRED` and were not forced into test/retest comparisons.

Feature stability was summarized using ICC, CV, Spearman correlation, concordance correlation coefficient, and median absolute percent difference. ICC was computed as a two-way mixed-effects absolute-agreement single-measure model. Features were categorized as highly stable when ICC >= 0.90 and CV < 10%, stable when ICC >= 0.75 and CV < 20%, and unstable when ICC < 0.75 or CV >= 20%. Non-evaluable features retained explicit NA reasons.
"""

    results = f"""
# Results Text Draft

Among {exact_pairs} exact CT-SEG matches, {converted} pairs were successfully converted to aligned image-mask NIfTI files. PyRadiomics extraction succeeded for {extracted} converted pairs, yielding {features} original radiomics feature columns in the analysis matrix.

The final Step 1 analysis matrix contained {pairs} image-mask pairs from {patients} patients. Complete coverage across all six target reconstruction settings was observed for {complete_coverage} patients. Conservative scan-label inference identified {reliable_rows} rows as test/retest eligible and left {unreliable_rows} rows unassigned rather than guessing.

{first_class_summary(by_class)}

Detailed stable and unstable feature rankings are provided in Tables 3 and 4, and all feature-level stability metrics are provided in the supplementary stability table.
"""

    legends = """
# Figure Legends

**Figure 1 | Study flow.** Flow diagram showing exact CT-SEG selection, DICOM SEG conversion, PyRadiomics extraction, analysis matrix construction, and stable feature set derivation.

**Figure 2 | Feature stability classification by ICC and CV.** Scatter plot of feature-level ICC and CV values, colored by PyRadiomics feature class. CV is plotted on a logarithmic scale. Dashed lines indicate the prespecified ICC thresholds of 0.75 and 0.90 and CV thresholds of 20% and 10%.

**Figure 3 | Selected representative feature stability heatmap.** Heatmap of selected stable/highly stable, low-ICC unstable, and high-CV unstable features. The CV column displays CV percentages but uses a reversed color scale so lower CV values receive higher stability-color scores.

**Figure 4 | Stable and unstable feature proportions by feature class.** Stacked bars show the proportion of highly stable, stable, unstable, and non-evaluable features within each class; labels show the combined stable/highly stable proportion.

**Supplementary Figure | Exploratory Bland-Altman plots in the limited reliably labeled test/retest subset.** These plots are based on the limited subset with reliable test/retest labels and are not used for primary inference.

**Supplementary Figure | Reconstruction setting coverage and image-mask pair counts.** Patient coverage and image-mask pair totals across the six target reconstruction settings, with patient-level pair-count median and range. All six target settings were present for each patient, but pair counts per patient remained unequal across settings.
"""

    tables = """
# Table Titles and Footnotes

**Table 1. Dataset and reconstruction summary.** Counts of exact CT-SEG matches, conversion and extraction outcomes, analysis-matrix rows, feature columns, scan-label availability, and reconstruction-setting coverage.

**Table 2. Feature stability by class.** Feature-class summaries include evaluable feature counts, stable/highly stable proportions, unstable proportions, and median ICC/CV values.

**Table 3. Top stable radiomics features.** Features classified as stable or highly stable, ranked by ICC and CV.

**Table 4. Top unstable radiomics features.** Features classified as unstable, ranked by low ICC and high CV.

**Supplementary Table. All feature stability metrics.** Feature-level ICC, CV, Spearman correlation, concordance correlation coefficient, median absolute percent difference, and NA reasons.

**Supplementary Table. Extraction failures.** Conversion and PyRadiomics extraction failures with pair identifiers and recorded error messages.
"""

    limitations = """
# Step 1 Limitations

- Scan labels were inferred conservatively from local date-folder metadata. Patients without exactly two identifiable study dates were not forced into test/retest labels.
- Repeat-scan interpretation is limited by the small reliably labeled subset and is not used for primary inference.
- CV was not computed when feature means were near zero because the resulting value would be numerically unstable.
- The analysis is limited to original PyRadiomics features and does not include filtered, wavelet, LoG, deep learning, clinical prediction, survival, or subtype prediction analyses.
- Ambiguous CT-SEG matches were excluded from Step 1 rather than resolved manually.
"""

    ethics = """
# Ethics and Data Availability

This analysis uses the public TCIA RIDER-LUNG-CT dataset. The workflow operates on locally downloaded DICOM files and derived image-mask and radiomics tables. No private clinical identifiers were introduced by this Step 1 analysis.

Derived audit tables, feature tables, result tables, figures, and manuscript handoff files are generated under the project `outputs/` and `manuscript_handoff/` directories. Any manuscript should cite TCIA and the RIDER-LUNG-CT collection according to the journal's data-citation requirements.
"""

    write(MANUSCRIPT_HANDOFF / "step1_result_bullets.md", bullets)
    write(MANUSCRIPT_HANDOFF / "methods_radiomics_extraction.md", methods_extraction)
    write(MANUSCRIPT_HANDOFF / "methods_stability_statistics.md", methods_statistics)
    write(MANUSCRIPT_HANDOFF / "results_text_draft.md", results)
    write(MANUSCRIPT_HANDOFF / "figure_legends.md", legends)
    write(MANUSCRIPT_HANDOFF / "table_titles_and_footnotes.md", tables)
    write(MANUSCRIPT_HANDOFF / "limitations_step1.md", limitations)
    write(MANUSCRIPT_HANDOFF / "ethics_and_data_availability.md", ethics)

    report = f"""
# Step 1 Full Radiomics Extraction and Stability Analysis Report

{bullets}

## Generated Tables

- outputs/tables/full_seg_conversion_status.csv
- outputs/tables/full_pyradiomics_features.csv
- outputs/tables/full_pyradiomics_extraction_status.csv
- outputs/tables/radiomics_analysis_long.csv
- outputs/tables/radiomics_analysis_wide.csv
- outputs/tables/reconstruction_setting_summary.csv
- outputs/tables/feature_stability_overall.csv
- outputs/tables/feature_stability_by_class.csv
- outputs/tables/feature_stability_by_setting.csv
- outputs/tables/stable_feature_set.csv
- outputs/tables/unstable_feature_set.csv
- outputs/tables/table1_dataset_and_reconstruction_summary.csv
- outputs/tables/table2_feature_stability_by_class.csv
- outputs/tables/table3_top_stable_features.csv
- outputs/tables/table4_top_unstable_features.csv
- outputs/tables/supplementary_table_all_feature_stability.csv
- outputs/tables/supplementary_table_extraction_failures.csv

## Generated Manuscript Handoff

- manuscript_handoff/step1_result_bullets.md
- manuscript_handoff/methods_radiomics_extraction.md
- manuscript_handoff/methods_stability_statistics.md
- manuscript_handoff/results_text_draft.md
- manuscript_handoff/figure_legends.md
- manuscript_handoff/table_titles_and_footnotes.md
- manuscript_handoff/limitations_step1.md
- manuscript_handoff/ethics_and_data_availability.md
"""
    write(LOGS / "step1_analysis_report.md", report)
    logger.info("FINAL_STEP1_STATUS: %s", status)
    print(f"FINAL_STEP1_STATUS: {status}")
    print(f"Wrote {LOGS / 'step1_analysis_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
