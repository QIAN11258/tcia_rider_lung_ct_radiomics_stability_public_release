# Algorithm choice versus repeat execution in CT radiomics

## Answer

In the paired clinical cohort, the median feature-level algorithm variance fraction was 0.818 (bootstrap 95% CI 0.796–0.839). 85 of 107 original features were algorithm-dominant, compared with 0 run-dominant features. The separately analysed phantom set yielded a median fraction of 0.958 (bootstrap 95% CI 0.954–0.961), with 105 algorithm-dominant and 0 run-dominant features.

The phantom set therefore confirmed the overall direction of the result, but not a feature-for-feature ranking: the algorithm-variance fractions had Spearman ρ=0.135 across the 107 shared features (two-sided P=0.165). It should be treated as a technical stress-test for the aggregate conclusion, not as an external replication of the clinical feature ranking.

The clinical conclusion was also directionally consistent in the two source-collection strata: LIDC-IDRI (n=10): median 0.719; 32/107 algorithm-dominant features; QIN LUNG CT (n=10): median 0.909; 97/107 algorithm-dominant features.

On the practical paired scale, the median cross-algorithm symmetric relative difference exceeded the median within-algorithm run difference in every cohort summary: clinical: 25.59% between algorithms versus 3.09% within algorithm (8.1×); phantom: 11.39% between algorithms versus 0.36% within algorithm (26.2×). This magnitude analysis is descriptive and complements, rather than replaces, the lesion-level variance decomposition.

## Design and estimand

The clinical cohort comprised 20 lesions and the phantom cohort comprised 12 separately labelled lesions. Every included lesion supplied all nine source-labelled segmentation outputs (alg01–03 × run1–3). For each feature within each lesion, the between-algorithm sum of squares was calculated from the three algorithm-specific run means; the residual sum of squares was calculated from the three runs within each algorithm. Biological between-lesion variation was removed before this comparison.

The reported algorithm variance fraction is the non-negative nested variance-component estimate, `max((MS_algorithm − MS_run)/3, 0) / [max((MS_algorithm − MS_run)/3, 0) + MS_run]`. Lesions were the bootstrap unit (2,000 resamples). A feature was called algorithm-dominant only if the full 95% interval exceeded 0.50; run-dominant used the reciprocal criterion.

## Integrity gates

32 lesion-level matrices passed the complete-design gate. Clinical masks had already passed conversion, independent decoder, and 107-feature extraction gates. Phantom masks were processed with the same conversion, independent decoder, and fixed PyRadiomics configuration in a separate output tree. Cohorts were not pooled.

## Interpretation boundary

These results quantify sensitivity of original CT radiomic feature values to the repeated segmentation outputs in this dataset. They do not assess contour accuracy, diagnostic or prognostic performance, clinical utility, or the relative performance of named commercial algorithms.
