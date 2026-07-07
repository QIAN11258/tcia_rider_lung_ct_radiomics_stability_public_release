# TCIA RIDER-LUNG-CT Radiomics Stability

This repository contains code and non-identifying derived outputs for the manuscript:

**Reconstruction Setting-Dependent Stability of CT Radiomics Features in Non-Small Cell Lung Cancer: A Public TCIA RIDER-LUNG-CT Study**

The project evaluates reconstruction setting-associated stability of original CT radiomics features in the public TCIA RIDER-LUNG-CT resource using audited CT-DICOM SEG matching, DICOM SEG conversion, PyRadiomics feature extraction, and feature stability analysis.

## Auditable DICOM SEG-to-Radiomics Workflow Technical Note

This repository also contains path-sanitized workflow audit tables for a Technical Note on converting public CT DICOM and DICOM SEG data into radiomics-ready image-mask pairs. These tables support review of the preprocessing path without redistributing TCIA source DICOM, DICOM SEG, NIfTI, mask, or local workspace files.

Workflow public tables:

- `outputs/tables/workflow_public/ct_series_metadata_public.csv`
- `outputs/tables/workflow_public/seg_metadata_public.csv`
- `outputs/tables/workflow_public/ct_seg_match_table_public.csv`
- `outputs/tables/workflow_public/full_seg_conversion_status_public.csv`
- `outputs/tables/workflow_public/full_pyradiomics_extraction_status_public.csv`
- `outputs/tables/workflow_public/workflow_public_table_manifest.csv`

The workflow Technical Note reports the local manifest as 81,483 total files, including 81,480 `.dcm` files. Local audit tables identified 81,105 CT DICOM files and 375 readable DICOM SEG files. CT-SEG matching identified 374 exact UID-matched pairs and 1 ambiguous pair; DICOM SEG conversion succeeded for 373 of 374 exact pairs; PyRadiomics extraction succeeded for all 373 converted pairs.

## Data Availability

The source CT images and DICOM SEG segmentations are publicly available from TCIA RIDER-LUNG-CT and associated resources cited in the manuscript. This repository does not redistribute source DICOM, DICOM SEG, NIfTI, or mask files.

This public release includes project-derived non-identifying outputs:

- analysis code in `scripts/`
- regression tests in `tests/`
- manuscript result tables in `outputs/tables/`
- public radiomics feature tables with local paths and DICOM series identifiers removed
- final figure PNG files in `outputs/figures/`
- path-sanitized workflow audit tables in `outputs/tables/workflow_public/`
- selected manuscript handoff notes in `manuscript_handoff/`

Repository URL: https://github.com/QIAN11258/tcia_rider_lung_ct_radiomics_stability_public_release

## Main Reproducibility Files

- `outputs/tables/radiomics_analysis_wide_public.csv`
- `outputs/tables/radiomics_analysis_long_public.csv`
- `outputs/tables/supplementary_table_all_feature_stability.csv`
- `outputs/tables/statistical_tests_patient_setting_median_friedman.csv`
- `outputs/tables/table1_dataset_and_reconstruction_summary.csv`
- `outputs/tables/table2_feature_stability_by_class.csv`
- `outputs/tables/table3_top_stable_features.csv`
- `outputs/tables/table4_top_unstable_features.csv`

## Methods Summary

Radiomics extraction used PyRadiomics 3.0.1 with the fixed parameter file `scripts/pyradiomics_params.yaml`. Only Original image features were extracted. The main settings included bin width 25, label 1, mask correction enabled, no intensity normalization, no explicit PyRadiomics resampling target, and Original image type only.

Feature stability was summarized using ICC, CV, Spearman correlation, concordance correlation coefficient, and median absolute percent difference. Features were classified as highly stable when ICC >= 0.90 and CV < 10%, stable when ICC >= 0.75 and CV < 20%, and unstable otherwise.

## Re-running Tests

Create a Python environment and install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The full image conversion and feature extraction workflow requires locally downloaded TCIA DICOM and DICOM SEG files. Those source files are not included in this repository.

## Public Release Boundary

Excluded from this repository:

- TCIA source DICOM and DICOM SEG files
- derived NIfTI image and mask files
- local virtual environments
- submission cover letters, title pages, and files containing private submission metadata
- local absolute filesystem paths

## Citation

If using this repository, cite the associated manuscript when available and cite the TCIA RIDER-LUNG-CT source data according to TCIA requirements.
