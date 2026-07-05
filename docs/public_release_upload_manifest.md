# Public Release Upload Manifest

## Purpose

This manifest records the intended public-release scope for the Clinical Imaging submission. The public repository should support reproducibility of the analysis without redistributing TCIA source imaging data or local private workspace artifacts.

## Include

- `scripts/`
- `tests/`
- `run_all_step0_feasibility.py`
- `run_all_step1_analysis.py`
- `outputs/tables/table1_dataset_and_reconstruction_summary.csv`
- `outputs/tables/table2_feature_stability_by_class.csv`
- `outputs/tables/table3_top_stable_features.csv`
- `outputs/tables/table4_top_unstable_features.csv`
- `outputs/tables/supplementary_table_all_feature_stability.csv`
- `outputs/tables/statistical_tests_patient_setting_median_friedman.csv`
- `outputs/tables/supplementary_table_extraction_failures.csv`
- `outputs/tables/reconstruction_setting_summary.csv`
- `outputs/figures/figure1_study_flow.png`
- `outputs/figures/figure2_feature_stability_icc_cv.png`
- `outputs/figures/figure3_feature_stability_heatmap.png`
- `outputs/figures/figure4_stable_feature_proportion_by_class.png`
- `outputs/figures/supplementary_bland_altman_selected_features.png`
- `outputs/figures/supplementary_reconstruction_setting_coverage.png`
- selected `outputs/logs/*.md` audit reports after checking that local absolute paths and personal contact details are not exposed.

## Exclude

- `data_raw/`
- `data_interim/`
- `data_processed/`
- `.venv/`
- rendered DOCX quality-control folders
- submission cover letter files
- title page files containing telephone number or submission-system metadata
- temporary local logs containing absolute local filesystem paths
- any downloaded TCIA DICOM, DICOM SEG, NIfTI, or mask files

## Public Data Availability Wording

The source CT images and DICOM SEG segmentations analyzed in this study are publicly available from TCIA RIDER-LUNG-CT and associated resources cited in References 1-4. Project-derived non-identifying analysis outputs and analysis code, including audit tables, radiomics feature tables, statistical-test outputs, figure-generation outputs, and manuscript-supporting audit logs, are publicly available at https://github.com/QIAN11258/tcia_rider_lung_ct_radiomics_stability_public_release.

## Final Step Needed

Upload the included files to the public repository and use https://github.com/QIAN11258/tcia_rider_lung_ct_radiomics_stability_public_release in the manuscript Data Availability statement.
