# Repeat-only versus cross-algorithm reliability

This directory contains non-identifying derived results for the analysis **Repeat-only validation overestimates CT radiomic reliability across segmentation algorithms**.

## Contents

- `tables/`: feature-level reliability classifications and cohort summaries
- `reviewer_requested/tables/`: feature-level lesion-bootstrap classifications, complete phantom-clinical correlations, and leave-one-algorithm-out results
- `reports/`: primary analysis summary
- `reviewer_requested/reports/`: sensitivity-analysis and statistical-validation reports
- `figures/`: publication figures in PNG, SVG, and TIFF formats

The analysis uses the public derived matrix at `../algorithm_vs_repeat_variance/tables/radiomics_algorithm_run_long.csv`. Lesions, rather than masks or features, are the resampling unit.

## Reproduce

From the repository root:

```bash
python scripts/40_repeat_only_reliability.py
python scripts/44_reviewer_requested_sensitivity_analyses.py
python scripts/41_repeat_only_reliability_figures.py
python -m unittest discover -s tests -v
```

The `false_pass_count` field name is retained in machine-readable tables for backward compatibility. In the manuscript and human-readable reports, these cases are called **threshold-discordant passes**: features meeting the specified ICC cutoff under repeat-only testing but not under cross-algorithm testing.

## Interpretation boundary

The results quantify reliability under three source-labeled segmentation algorithms and three runs per algorithm in the analyzed public cohorts. They do not establish contour accuracy, predictive validity, or a universal number of affected features. Phantom-to-clinical transfer is metric-dependent, and the phantom results do not define an independent clinical feature allowlist.
