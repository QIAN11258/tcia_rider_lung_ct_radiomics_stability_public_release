## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-21
- Verification Status: ANALYZED
- Version Label: reviewer_requested_sensitivity_v1

# Reviewer-requested sensitivity analyses

## Feature-level bootstrap classification

Using 2,000 lesion-bootstrap resamples, the original clinical point-estimate analysis contained 18 threshold-discordant passes at ICC >= 0.75. Of these, 9 had at least 80% bootstrap support and 3 had at least 95% support. At ICC >= 0.90, the corresponding values were 42, 21, and 11.

These stability rules describe how often the same feature met the joint condition `repeat-only ICC >= threshold` and `cross-algorithm ICC < threshold` after lesions were resampled. They do not turn cross-algorithm reliability into a biological or predictive ground truth.

## Complete clinical-phantom correlations

All four feature-level transfer metrics are disclosed below. `algorithm_component_share` is retained as the prespecified primary transfer metric; the other correlations are explicitly exploratory. Confidence intervals propagate lesion sampling uncertainty in both cohorts, and q values apply Benjamini-Hochberg correction across the four reported correlations.

| metric | analysis_role | spearman_rho | CI | two_sided_p_value | bh_fdr_q_value_across_four_metrics |
|---|---|---|---|---|---|
| repeat_only_icc_median | exploratory_complete_disclosure | 0.646 | 0.372 to 0.720 | 5.737e-14 | 2.295e-13 |
| cross_algorithm_icc | exploratory_complete_disclosure | 0.499 | 0.219 to 0.713 | 4.359e-08 | 8.718e-08 |
| reliability_overestimation | exploratory_complete_disclosure | 0.299 | 0.030 to 0.623 | 0.002 | 0.002 |
| algorithm_component_share | primary_prespecified_transfer_metric | 0.135 | -0.272 to 0.394 | 0.165 | 0.165 |

Feature-level transfer was therefore metric-dependent rather than uniformly weak. The repeat-only and cross-algorithm ICC rankings showed moderate positive associations, whereas the prespecified algorithm-component ranking was weak and its lesion-bootstrap interval crossed zero. The direct phantom threshold screen must still be judged by its previously reported low sensitivity and low kappa, not by one selected rank correlation.

## Leave-one-algorithm-out analysis

Excluding one algorithm at a time produced clinical discordant-pass counts ranging from 9 to 25 at ICC >= 0.75 and from 33 to 43 at ICC >= 0.90.

Among the 18 full-design discordant features at 0.75, 16 remained discordant in at least one two-algorithm comparison, 14 in at least two, and 5 in all three. At 0.90, the corresponding counts among 42 features were 42, 32, and 17.

| retained_pair | excluded_algorithm | icc_threshold | repeat_pass_count | cross_pass_count | discordant_pass_count |
|---|---|---|---|---|---|
| alg01+alg02 | alg03 | 0.750 | 105 | 80 | 25 |
| alg01+alg02 | alg03 | 0.900 | 92 | 62 | 33 |
| alg01+alg03 | alg02 | 0.750 | 107 | 98 | 9 |
| alg01+alg03 | alg02 | 0.900 | 96 | 67 | 33 |
| alg02+alg03 | alg01 | 0.750 | 104 | 89 | 15 |
| alg02+alg03 | alg01 | 0.900 | 88 | 46 | 43 |

No single algorithm exclusion eliminated clinical threshold discordance at either cutoff. The range across retained pairs nevertheless shows that the magnitude is algorithm-combination dependent and should not be presented as a universal feature count.

## Interpretation boundary

The bootstrap analysis separates stable threshold discordance from classifications close to the cutoff. The pair analysis tests whether the full three-algorithm result can be attributed to a single observed method; it does not establish that any algorithm is inaccurate or representative of current products. The phantom analysis assesses transfer of feature rankings and classifications, not biological realism or clinical usefulness.
