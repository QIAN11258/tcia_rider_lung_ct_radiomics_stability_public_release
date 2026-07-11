# QIN-LungCT-Seg External Technical Validation

Overall status: **PASS**.

## Cohort Boundary

- Downloaded DICOM files: 7192
- Manifest series: 409/409
- CT series: 31
- SEG objects: 378
- External clinical patients: 20
- External clinical SEG pairs: 180
- Validation roles: {'EXTERNAL_CLINICAL': 180, 'PHANTOM_STRESS_TEST': 108, 'PRIMARY_UID_OVERLAP_EXCLUDED': 90}

## Technical Yield

- Match statuses: {'MATCHED_EXACT_UID': 378}
- Conversion statuses: {'SUCCESS': 180}
- Independent validation statuses: {'PASS': 180}
- Exact independent-decoder matches: 180
- pydicom-seg interoperability statuses: {'PASS': 126, 'FAILED': 51, 'DISCREPANT': 3}
- SEG objects with inconsistent declared z-spacing: 54
- PyRadiomics statuses: {'SUCCESS': 180}
- Expected long-matrix rows: 19260

## Collection-Specific Results

| Collection | Pairs | Conversion success | Position-aware exact | pydicom-seg pass/failed/discrepant | Inconsistent SEG spacing | PyRadiomics success |
|---|---:|---:|---:|---:|---:|---:|
| LIDC-IDRI | 90 | 90 | 90 | 36/51/3 | 54 | 90 |
| QIN LUNG CT | 90 | 90 | 90 | 90/0/0 | 0 | 90 |

## Interpretation Boundary

This is cross-collection technical validation of DICOM SEG transfer and radiomics readiness. It is not radiologist re-annotation, clinical contour validation, outcome validation, or biomarker validation.
