
# Limitations: Scan Label And Conversion

## Scan-Label Limitation

Repeat-scan labels could not be reliably inferred for most RIDER-LUNG-CT image-mask pairs from the available local metadata. Only 12 rows from one patient could be conservatively assigned to test or retest scans. Therefore, these data should not be used to support a primary repeat-scan reproducibility conclusion. Test-retest analyses should be described as exploratory sensitivity analyses, and the main manuscript should focus on reconstruction setting-dependent radiomics stability and its limitations.

## Conversion Limitation

One exact UID-matched CT-SEG pair failed during DICOM SEG conversion because SimpleITK could not determine an image reader for one CT DICOM file. The failure is retained in `outputs/tables/full_seg_conversion_status.csv` and `outputs/tables/supplementary_table_extraction_failures.csv`; it was not imputed or excluded silently.

## Manuscript-Safe Wording

Repeat-scan labels were conservatively inferred only when two study dates could be identified for a patient. Because reliable test/retest labels were available for only 12 rows from one patient, repeat-scan reproducibility analyses were considered exploratory and were not used as the primary basis for the manuscript conclusions.
