# Algorithm choice versus repeat execution

This directory is the non-identifying public analysis snapshot for the manuscript **Segmentation algorithm choice outweighs repeated execution in CT radiomics**.

## Reproducibility boundary

The public long-format matrix contains source collection, de-identified lesion identifier, source-labeled algorithm, repeat run, radiomic feature name, and derived feature value. It contains no source DICOM, DICOM SEG, NIfTI image or mask, absolute filesystem path, or private author metadata.

To regenerate the feature-level variance decomposition, collection sensitivity analysis, paired effect-magnitude summaries, reports, and quantitative figures from this snapshot, run from the repository root:

```bash
python scripts/34_algorithm_vs_repeat_variance.py \
  --analysis-input outputs/algorithm_vs_repeat_variance/tables/radiomics_algorithm_run_long.csv
python scripts/35_ere_study_flow.py
```

The complete clinical and phantom DICOM conversion workflow additionally requires a local copy of QIN-LungCT-Seg Version 3 and is not needed for this public-matrix rerun.

## Integrity anchors

- 20 clinical lesions and 180 masks
- 12 phantom lesions and 108 masks
- 3 source-labeled algorithms × 3 runs per lesion
- 107 original PyRadiomics features per mask
- lesion as the unit of inference
- 2,000 lesion-bootstrap resamples

The public source dataset is QIN-LungCT-Seg Version 3: <https://doi.org/10.7937/K9/TCIA.2015.1BUVFJR7>.
