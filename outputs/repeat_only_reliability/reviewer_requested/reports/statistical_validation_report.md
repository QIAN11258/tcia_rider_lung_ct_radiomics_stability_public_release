## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Origin Date: 2026-07-21
- Verification Status: VERIFIED
- Version Label: reviewer_requested_validation_v1

# Statistical Validation Report

- **Source:** `reviewer_requested_sensitivity_v1`
- **Overall confidence:** CAUTION
- **Reason:** The computation is deterministic and internally verified, but ICC classifications remain cohort- and threshold-dependent, the clinical cohort contains 20 lesions, and radiomic features are correlated.

## Statistical findings

| Finding | Estimate | Uncertainty/robustness | Confidence |
|---|---:|---|---|
| Clinical discordant passes at ICC≥0.75 | 18 point-estimate features | 9 retained at ≥80% and 3 at ≥95% bootstrap classification frequency | CAUTION |
| Clinical discordant passes at ICC≥0.90 | 42 point-estimate features | 21 retained at ≥80% and 11 at ≥95% bootstrap classification frequency | CAUTION |
| Clinical–phantom repeat-only ICC ranking | Spearman ρ=0.646 | lesion-bootstrap 95% CI, 0.372–0.720; BH q=2.29×10⁻¹³ | CAUTION |
| Clinical–phantom cross-algorithm ICC ranking | Spearman ρ=0.499 | lesion-bootstrap 95% CI, 0.219–0.713; BH q=8.72×10⁻⁸ | CAUTION |
| Clinical–phantom reliability-overestimation ranking | Spearman ρ=0.299 | lesion-bootstrap 95% CI, 0.030–0.623; BH q=0.00234 | CAUTION |
| Clinical–phantom algorithm-component ranking (primary) | Spearman ρ=0.135 | lesion-bootstrap 95% CI, −0.272–0.394; BH q=0.165 | CAUTION |
| Leave-one-algorithm-out discordance, ICC≥0.75 | 9–25 features | no exclusion reduced the count to zero | CAUTION |
| Leave-one-algorithm-out discordance, ICC≥0.90 | 33–43 features | no exclusion reduced the count to zero | CAUTION |

## Interpretation

The point-estimate counts of 18 and 42 are reproducible, but only one-half meet the prespecified ≥80% lesion-bootstrap stability rule and fewer meet the ≥95% rule. The manuscript should report both the point-estimate and stability-supported counts, rather than treating every threshold crossing as equally certain.

Phantom–clinical rank transfer is metric-dependent. The ICC-based rankings show moderate positive associations, while the prespecified algorithm-component ranking is weak and uncertain. Consequently, `ρ=0.135` cannot support a blanket statement that all phantom feature rankings transfer poorly. The separate threshold-screen result—low sensitivity and low kappa despite relatively high positive predictive value—remains the stronger evidence that a phantom cannot independently define a clinical feature allowlist.

All three two-algorithm comparisons retain discordant features, so the main failure mode is not eliminated by removing one observed algorithm. Counts nevertheless vary materially by retained pair; the result supports a conditional workflow warning, not a universal number of affected features.

## Warnings

| Type | Detail | Affected result |
|---|---|---|
| Threshold reification | ICC cutoffs discretize continuous, uncertain estimates. | 18/42 point-estimate counts |
| Cohort-dependent ICC | Between-lesion heterogeneity affects ICC magnitude and pass counts. | pooled and pairwise classifications |
| Small lesion sample | Clinical n=20 and phantom n=12 produce wide lesion-bootstrap intervals. | all reliability and correlation estimates |
| Correlated feature units | Conventional Spearman p values treat the 107 feature pairs as observations even though radiomic features are correlated. Emphasize lesion-bootstrap intervals and effect sizes. | four rank correlations |
| Multiplicity | All four calculated correlations are now disclosed and BH-adjusted; only algorithm-component share is designated primary. | phantom transfer analysis |
| Post-review sensitivity rules | The 80% and 95% classification-frequency rules were added after review and must be labelled sensitivity analyses, not preregistered thresholds. | stable discordant counts |

## Fallacy scan

- **Coverage:** 11/11 statistical fallacy types checked.

| Fallacy | Severity | Assessment |
|---|---|---|
| Simpson's paradox | CAUTION | Source-collection heterogeneity is substantial, although the repeat-versus-cross direction persists in both collections. Keep stratified results visible. |
| Ecological fallacy | NOTE | No patient-level clinical inference is made from feature-level reliability results. |
| Berkson's paradox | NOTE | The complete-design gate selects lesions with all nine measurements; no causal association is inferred from that selected set. |
| Collider bias | NOTE | No covariate-adjusted causal model is used. |
| Base-rate neglect | NOTE | Phantom sensitivity, PPV, agreement, and kappa are jointly reported; high PPV is not interpreted without the low sensitivity. |
| Regression to the mean | NOTE | No extreme-value selected pre/post comparison is used. |
| Survivorship bias | NOTE | All eligible complete-design lesions are analyzed and missingness is absent within the retained cube; generalization remains limited to this resource. |
| Look-elsewhere effect | CAUTION | Selective presentation was corrected by disclosing all four correlations and applying BH adjustment. |
| Garden of forking paths | CAUTION | Multiple estimands and thresholds exist; they are now explicitly labelled primary, exploratory, or sensitivity analyses. |
| Correlation implies causation | NOTE | Correlations are interpreted as rank transfer, not causal effects. |
| Reverse causality | NOTE | No directional causal relationship is asserted. |

## Reproducibility

- **Method:** deterministic re-run with fixed seeds and unchanged input.
- **Verdict:** REPRODUCIBLE.
- **Tests:** 17/17 relevant unit tests passed across the new sensitivity analysis, the base repeat-only reliability analysis, and the original algorithm-versus-run variance analysis.
- **Artifact comparison:** all nine generated file hashes were identical across two complete 2,000-resample runs before the validation report was added.
- **Input provenance:** the full input SHA-256 and software versions are recorded in `analysis_manifest.json`.
