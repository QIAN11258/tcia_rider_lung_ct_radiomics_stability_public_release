
# Step 1B Result Integrity Audit

**One-sentence argument:** In public NSCLC CT radiomics data, the audited analysis shows that feature stability is strongly dependent on reconstruction settings, with only a minority of original features meeting ICC/CV stability thresholds and with test-retest claims constrained by unreliable scan-label metadata.

**Terminology ledger:** Canonical terms: non-small cell lung cancer (NSCLC); TCIA RIDER-LUNG-CT; CT radiomics; DICOM SEG; reconstruction setting; slice thickness; reconstruction kernel; PyRadiomics; intraclass correlation coefficient (ICC); coefficient of variation (CV).

## File And Table Integrity

| file | exists | nonempty_file | readable | row_count | column_count | status | missing_columns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| outputs/logs/step1_analysis_report.md | YES | YES | YES |  |  | PASS |  |
| outputs/tables/full_seg_conversion_status.csv | YES | YES | YES | 374 | 24 | PASS |  |
| outputs/tables/full_pyradiomics_extraction_status.csv | YES | YES | YES | 373 | 9 | PASS |  |
| outputs/tables/full_pyradiomics_features.csv | YES | YES | YES | 373 | 123 | PASS |  |
| outputs/tables/radiomics_analysis_long.csv | YES | YES | YES | 39911 | 19 | PASS |  |
| outputs/tables/radiomics_analysis_wide.csv | YES | YES | YES | 373 | 123 | PASS |  |
| outputs/tables/reconstruction_setting_summary.csv | YES | YES | YES | 33 | 15 | PASS |  |
| outputs/tables/feature_stability_overall.csv | YES | YES | YES | 107 | 17 | PASS |  |
| outputs/tables/feature_stability_by_class.csv | YES | YES | YES | 7 | 13 | PASS |  |
| outputs/tables/feature_stability_by_setting.csv | YES | YES | YES | 642 | 17 | PASS |  |
| outputs/tables/stable_feature_set.csv | YES | YES | YES | 0 | 19 | PASS |  |
| outputs/tables/unstable_feature_set.csv | YES | YES | YES | 82 | 19 | PASS |  |
| outputs/tables/table1_dataset_and_reconstruction_summary.csv | YES | YES | YES | 12 | 2 | PASS |  |
| outputs/tables/table2_feature_stability_by_class.csv | YES | YES | YES | 7 | 13 | PASS |  |
| outputs/tables/table3_top_stable_features.csv | YES | YES | YES | 25 | 17 | PASS |  |
| outputs/tables/table4_top_unstable_features.csv | YES | YES | YES | 30 | 17 | PASS |  |
| outputs/tables/supplementary_table_all_feature_stability.csv | YES | YES | YES | 107 | 17 | PASS |  |
| outputs/tables/supplementary_table_extraction_failures.csv | YES | YES | YES | 1 | 6 | PASS |  |

## Consistency Checks

| check | observed | expected | status | detail |
| --- | --- | --- | --- | --- |
| conversion_success_plus_failure_equals_exact_matches | 374 | 374 | PASS |  |
| pyradiomics_success_rows | 373 | 373 | PASS |  |
| full_pyradiomics_features_rows | 373 | 373 | PASS |  |
| radiomics_analysis_long_rows | 39911 | 39911 | PASS |  |
| feature_stability_overall_rows | 107 | 107 | PASS |  |
| stability_classification_sum | 107 | 107 | PASS |  |
| highly_stable_count | 9 | 9 | PASS |  |
| stable_count | 16 | 16 | PASS |  |
| unstable_count | 82 | 82 | PASS |  |
| wide_original_feature_columns | 107 | 107 | PASS |  |

## Feature Integrity

- Original feature columns: 107.
- All-NA features: 0.
- Zero-variance features: 0.
- Mean-near-zero features: 0.
- Extreme CV features (CV >= 100%): 2.
- ICC/CV/Spearman/CCC/MAPD NA reasons: {'icc_na_reason': {}, 'cv_na_reason': {}, 'spearman_na_reason': {}, 'ccc_na_reason': {}, 'mapd_na_reason': {}}.

## Reconstruction Settings

- Missing reconstruction setting labels: 0.
- Abnormal reconstruction setting labels: none.
- Setting counts: {'2.5mm_lung': 67, '1.25mm_standard': 65, '1.25mm_lung': 65, '5mm_standard': 65, '5mm_lung': 63, '2.5mm_standard': 48}.

## Final Status

FINAL_STEP1B_STATUS: STEP1B_PASS_MANUSCRIPT_READY
