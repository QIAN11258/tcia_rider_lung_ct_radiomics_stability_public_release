# Algorithm choice versus repeat execution: figure contract

## Core conclusion

Segmentation algorithm identity accounts for more within-lesion variation in CT radiomic features than repeated execution of the same algorithm, if that pattern is replicated in the phantom stress-test set.

## Evidence logic

- **Primary evidence:** Balanced 3-algorithm × 3-run measurements from 20 non-overlapping clinical lesions. For each feature and lesion, variation is partitioned into between-algorithm and within-algorithm-run components.
- **Technical validation:** The identical analysis is repeated in 12 separately labelled lesions in the phantom data. Phantom results are never pooled with the clinical cohort.
- **Guardrails:** Each cohort must contain every algorithm-run combination for every lesion; only masks with successful conversion, independent decoder agreement, and 107 original PyRadiomics features are included.

## Figure specification

- **Archetype:** quantitative grid.
- **Backend:** Python/matplotlib only.
- **Target/output:** two-column scientific figure, 178 mm wide; editable SVG/PDF, 600 dpi TIFF, and PNG preview.
- **Panel a (hero):** distribution of feature-level algorithm variance fractions in clinical and phantom cohorts, with the 50% decision boundary and bootstrap confidence intervals for the cohort median.
- **Panel b:** feature-family medians and interquartile ranges in the clinical cohort.
- **Panel c:** feature-level clinical-versus-phantom comparison, with the 1:1 line and direct annotation of rank concordance. This panel explicitly distinguishes replication of the aggregate direction from replication of the feature-level ranking.

## Statistics and review risks

- The unit of resampling is the lesion, never the individual mask.
- Algorithm-related and run-related sums of squares are calculated within lesion before pooling; biological between-lesion variation is therefore excluded from the comparison.
- The variance-fraction confidence interval is a 2,000-resample lesion bootstrap. A feature is labelled algorithm-dominant only when its two-sided 95% interval lies above 0.50; run-dominant uses the reciprocal criterion.
- Algorithm labels are source-file labels (alg01–03), not claims about named commercial products or clinical accuracy.
- Results quantify technical sensitivity of radiomics to these segmentation outputs; they do not establish contour correctness, clinical validity, or general performance of all algorithms.

## Supplementary effect-magnitude figure

- **Core conclusion:** On a scale-free paired-difference scale, cross-algorithm feature deviations are larger than differences among repeated executions of the same algorithm.
- **Panel a:** One point per clinical feature, comparing median within-algorithm run difference with median between-algorithm difference. The log-scaled identity line is the no-practical-advantage reference.
- **Panel b:** Cohort-level medians of the two paired-difference quantities. These descriptive effect sizes complement the variance-component estimates and do not replace their inference.
