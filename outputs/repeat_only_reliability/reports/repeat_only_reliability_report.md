# Repeat-only validation overestimates CT radiomic reliability

## Primary answer

Within the clinical cohort, the feature-median repeat-only ICC was 0.983, compared with 0.898 across algorithm-specific run means. The median feature-level overestimation was 0.071 (lesion-bootstrap 95% CI, 0.054 to 0.227).

At ICC >= 0.75, repeat-only validation passed 107/107 clinical features, whereas cross-algorithm validation passed 89/107; 18 features were threshold-discordant passes. At ICC >= 0.90, the corresponding counts were 93, 51, and 42.

The sensitivity definition that treated all nine algorithm-run outputs as observed measurement conditions produced the same conclusion: 19 threshold-discordant passes at 0.75 and 37 at 0.90.

The phantom cohort showed a larger screening gap: 70 threshold-discordant passes at 0.75 and 78 at 0.90.

## Phantom transfer boundary

The feature-level ranking of the within-lesion algorithm variance fraction was weak between phantom and clinical cohorts (Spearman rho=0.135, two-sided P=0.165). When phantom cross-algorithm ICC >= 0.75 was used as a direct screen for clinical cross-algorithm reliability, sensitivity was only 38.2% and Cohen kappa was 0.100. The phantom therefore supports the aggregate need for cross-algorithm testing but does not supply a transferable clinical feature whitelist.

## Estimands

For each algorithm separately, repeat-only reliability was the two-way mixed-effects absolute-agreement single-measure ICC, ICC(A,1), across its three repeat runs. The primary repeat-only estimate was the median of the three algorithm-specific ICCs. Cross-algorithm reliability was ICC(A,1) across the three algorithm-specific run means, isolating agreement among the observed algorithms after averaging stochastic repeat noise. An ICC across all nine algorithm-run conditions was retained as a sensitivity estimand. A threshold-discordant pass was prespecified as a feature meeting the repeat-only threshold but failing the cross-algorithm threshold. Lesions, not masks or features, were resampled for 2,000 bootstrap replicates.
