
# Methods: Radiomics Extraction

DICOM segmentation objects were paired with CT series using the Step 0 CT-SEG matching table. Step 1 included only `MATCHED_EXACT_UID` pairs and excluded ambiguous or unmatched segmentations. Each exact CT-SEG pair was converted to an image NIfTI and binary mask NIfTI using the validated Step 0 pydicom and SimpleITK workflow. Image-mask size, spacing, origin, direction, and non-zero mask voxel count were audited before feature extraction.

PyRadiomics was run with `scripts/pyradiomics_params.yaml`. Only original feature classes were enabled: shape, firstorder, GLCM, GLRLM, GLSZM, GLDM, and NGTDM. Diagnostic outputs were written separately from the main feature table. No wavelet, LoG, deep learning, clinical prediction, survival, or subtype prediction analyses were performed.
