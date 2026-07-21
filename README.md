# Auditable CT DICOM SEG and Radiomics Workflows on TCIA

This repository contains code and non-identifying derived outputs for five related analyses of public lung CT data:

1. **CT reconstruction settings are identifiable from lung cancer radiomics: a patient-independent RIDER-LUNG-CT analysis**
2. **Reconstruction Setting-Dependent Stability of CT Radiomics Features in Non-Small Cell Lung Cancer: A Public TCIA RIDER-LUNG-CT Study**
3. **Cross-Collection Validation of an Auditable DICOM SEG-to-Radiomics Workflow in Public Lung CT Data**
4. **Segmentation algorithm choice outweighs repeated execution in CT radiomics**
5. **Repeat-only validation overestimates CT radiomic reliability across segmentation algorithms**

The first analysis uses reconstruction setting as a patient-independent negative-control target and evaluates whether reconstruction changes patient ranking and hypothetical top-quartile feature strata. The third analysis is a Technical Note focused on denominator preservation, source geometry, mask-placement validation, and DICOM SEG interoperability. Public data reuse is not treated as the contribution; the contribution is the auditable workflow and its observed failure handling.

## Reconstruction Fingerprint Analysis

- 350 source-geometry-valid image-mask pairs from 32 patients
- 185 patient-setting median rows; 29 patients with all six settings
- 100/107 original PyRadiomics features associated with reconstruction after FDR correction
- Six-setting leave-one-patient-out balanced accuracy: 0.755 (95% CI, 0.689-0.819)
- Reconstruction-kernel balanced accuracy: 0.962 (95% CI, 0.919-0.995)
- Six-setting non-shape balanced accuracy: 0.667 (95% CI, 0.583-0.751)
- 74/107 features with minimum cross-setting patient-ranking rho below 0.75
- 82/107 features with maximum top-quartile reclassification above 20%

This is a technical-confounding analysis, not a clinical diagnostic or prognostic model. The top-quartile analysis is a hypothetical sensitivity operation, not a validated clinical threshold.

## Technical Note Evidence

### Primary RIDER Cohort

- 81,482 files after excluding operating-system metadata
- 81,480 files with a `.dcm` extension
- 81,105 CT DICOM files in 561 series
- 375 readable DICOM SEG objects
- 374 exact referenced-series matches and 1 ambiguous exclusion
- 23 nonuniform source-spacing exclusions and 1 technical conversion failure
- 350 successful conversions with exact pydicom-seg agreement
- 350 successful PyRadiomics extractions with 107 original features each

### External QIN-LungCT-Seg Validation

- 409/409 manifest series present: 31 CT series and 378 SEG objects
- 90 RIDER-overlap SEG objects excluded from external validation
- 108 phantom SEG objects retained as a separate technical stratum
- 180 clinical SEG objects from 20 non-overlapping QIN LUNG CT and LIDC-IDRI patients
- 180/180 successful conversions and exact physical-position decoder matches
- pydicom-seg interoperability: 126 pass, 51 failed, and 3 discrepant
- 54 LIDC-IDRI SEG objects with declared z-spacing inconsistent with per-frame physical positions
- 180/180 successful PyRadiomics extractions with 107 original features each

The 180 external SEG objects are repeated algorithm outputs linked to 20 patients and are not 180 independent biological samples.

## Algorithm Choice Versus Repeat Execution

- Balanced lesion-paired design: 20 clinical and 12 phantom lesions
- Three source-labeled segmentation algorithms and three runs per algorithm
- 180 clinical and 108 phantom masks; 107 original PyRadiomics features per mask
- Clinical median algorithm variance fraction: 0.818 (lesion-bootstrap 95% CI, 0.796–0.839)
- Phantom median algorithm variance fraction: 0.958 (95% CI, 0.954–0.961)
- Algorithm-dominant features: 85/107 clinically and 105/107 in the phantom; no run-dominant features

The inferential unit is the lesion, not the individual mask. The phantom cohort is a separate technical stress-test, not an external clinical validation cohort. The analysis does not assess contour accuracy or clinical biomarker validity.

## Repeat-only Reliability Validation

- Clinical feature-median repeat-only ICC: 0.983; cross-algorithm ICC: 0.898
- At ICC >= 0.75, 18/107 features passed repeat-only testing but failed cross-algorithm testing; 9 retained this classification in at least 80% and 3 in at least 95% of lesion-bootstrap resamples
- At ICC >= 0.90, the corresponding counts were 42/107, 21, and 11
- No leave-one-algorithm-out comparison eliminated threshold discordance (9-25 features at 0.75; 33-43 at 0.90)
- Phantom-to-clinical rank transfer was metric-dependent: Spearman rho was 0.646 for repeat-only ICC, 0.499 for cross-algorithm ICC, 0.299 for the reliability gap, and 0.135 for the prespecified algorithm-component share
- Direct phantom screening of clinical cross-algorithm reliability had 38.2%-39.2% sensitivity and Cohen kappa of 0.10-0.24 across the evaluated ICC thresholds

These estimates are cohort-, algorithm-, and threshold-dependent. They support adding cross-algorithm perturbations to radiomics robustness validation; they do not identify an inaccurate segmentation algorithm or establish clinical biomarker validity.

## Data Availability

The source CT images and DICOM SEG objects are publicly available from The Cancer Imaging Archive:

- Data From RIDER Lung CT (Version 2): https://doi.org/10.7937/K9/TCIA.2015.U1X8A5NR
- QIN-LungCT-Seg (Version 3): https://doi.org/10.7937/K9/TCIA.2015.1BUVFJR7

This repository does not redistribute source DICOM, DICOM SEG, derived NIfTI images, or masks.

## Reproducibility Files

Primary workflow public tables:

- `outputs/tables/workflow_public/ct_series_metadata_public.csv`
- `outputs/tables/workflow_public/seg_metadata_public.csv`
- `outputs/tables/workflow_public/ct_seg_match_table_public.csv`
- `outputs/tables/workflow_public/full_seg_conversion_status_public.csv`
- `outputs/tables/workflow_public/independent_seg_validation_public.csv`
- `outputs/tables/workflow_public/full_pyradiomics_extraction_status_public.csv`
- `outputs/tables/workflow_public/patient_overlay_audit_public.csv`
- `outputs/tables/workflow_public/workflow_public_table_manifest.csv`

External validation public tables and reports:

- `outputs/tables/external_validation/`
- `outputs/reports/external_validation/external_validation_report.md`
- `outputs/reports/external_validation/external_validation_summary.json`

Technical Note figures and source data:

- `outputs/figures/workflow_technical_note/`

Reconstruction fingerprint figures and source data:

- `outputs/ejr_revision/figures/`
- `outputs/ejr_revision/tables/`

Algorithm-versus-repeat analysis matrix, tables, reports, and figures:

- `outputs/algorithm_vs_repeat_variance/`

Repeat-only reliability analysis, reviewer-requested sensitivity tables, validation reports, and figures:

- `outputs/repeat_only_reliability/`

Key validation code:

- `scripts/seg_conversion_validation.py`
- `scripts/24_validate_seg_conversion_independent.py`
- `scripts/qin_external_validation.py`
- `scripts/25_run_qin_external_validation.py`
- `scripts/28_ejr_reconstruction_fingerprint.py`
- `scripts/29_ejr_study_flow.py`
- `scripts/34_algorithm_vs_repeat_variance.py`
- `scripts/35_ere_study_flow.py`
- `scripts/40_repeat_only_reliability.py`
- `scripts/41_repeat_only_reliability_figures.py`
- `scripts/44_reviewer_requested_sensitivity_analyses.py`

## Methods Summary

The workflow requires exact ReferencedSeriesInstanceUID matching, audits source slice coordinates at a 0.01 mm numerical tolerance, excludes nonuniform source series without interpolation, checks image-mask size/spacing/origin/direction, and requires exact voxel-wise agreement with a designated separate decoder before radiomics extraction.

Radiomics extraction used PyRadiomics 3.0.1 with `scripts/pyradiomics_params.yaml`. Only Original image features were extracted. The fixed settings included bin width 25, label 1, mask correction enabled, no intensity normalization, no explicit PyRadiomics resampling target, and Original image type only.

## Re-running Tests

Create a Python environment and install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The full conversion and extraction workflow requires locally downloaded TCIA data. The regression tests do not require redistribution of those source files.

The algorithm-versus-repeat statistics and figures can be regenerated directly from the public derived matrix:

```bash
python scripts/34_algorithm_vs_repeat_variance.py \
  --analysis-input outputs/algorithm_vs_repeat_variance/tables/radiomics_algorithm_run_long.csv
python scripts/35_ere_study_flow.py
```

The repeat-only reliability results, feature-level bootstrap classifications, complete phantom-clinical correlations, algorithm-exclusion analyses, and revised figures can be regenerated from the same public matrix:

```bash
python scripts/40_repeat_only_reliability.py
python scripts/44_reviewer_requested_sensitivity_analyses.py
python scripts/41_repeat_only_reliability_figures.py
```

## Public Release Boundary

Excluded from this repository:

- TCIA source DICOM and DICOM SEG files
- derived NIfTI image and mask files
- local virtual environments and absolute filesystem paths
- submission letters, title pages, and private contact metadata

## Citation

If using this repository, cite the associated manuscript when available and cite both TCIA source datasets by their persistent DOI.
