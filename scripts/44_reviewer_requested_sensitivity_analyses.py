#!/usr/bin/env python3
"""Run reviewer-requested reliability sensitivity analyses.

This script extends, without replacing, the audited repeat-only reliability
analysis. It adds three outputs:

1. feature-level lesion-bootstrap classification probabilities;
2. complete clinical-phantom rank correlations with lesion-bootstrap intervals;
3. two-algorithm/leave-one-algorithm-out sensitivity analyses.

The biological replicate remains the lesion. Algorithms, runs, and all 107
features remain paired within every bootstrap resample.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = PROJECT_ROOT / "scripts/40_repeat_only_reliability.py"
INPUT = PROJECT_ROOT / "outputs/algorithm_vs_repeat_variance/tables/radiomics_algorithm_run_long.csv"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/repeat_only_reliability/reviewer_requested"
TABLES = OUTPUT_ROOT / "tables"
REPORTS = OUTPUT_ROOT / "reports"

BOOTSTRAP_RESAMPLES = 2000
THRESHOLDS = (0.75, 0.90)
STABILITY_LEVELS = (0.80, 0.95)
SEEDS = {"clinical": 2026072101, "phantom": 2026072102}
CORRELATION_METRICS = (
    "repeat_only_icc_median",
    "cross_algorithm_icc",
    "reliability_overestimation",
    "algorithm_component_share",
)


def _load_base_module():
    spec = importlib.util.spec_from_file_location("repeat_only_reliability_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load base analysis module: {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = _load_base_module()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    """Return a reproducible path without exposing a contributor's filesystem."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment preserving missing values."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted
    subset = values[valid]
    order = np.argsort(subset)
    ranked = subset[order]
    corrected = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    restored = np.empty_like(corrected)
    restored[order] = np.minimum(corrected, 1.0)
    adjusted[valid] = restored
    return adjusted


def variance_component_share(cube: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
    """Return algorithm-component shares for original or bootstrapped lesions.

    Parameters
    ----------
    cube:
        Feature x lesion x algorithm x run array.
    indices:
        Bootstrap index matrix shaped resample x sampled-lesion. If omitted,
        returns one row for the original lesion sample.
    """
    feature_count, lesion_count, algorithm_count, run_count = cube.shape
    if algorithm_count != 3 or run_count != 3:
        raise ValueError("Variance-component analysis requires a complete 3 x 3 cube")
    grand = np.mean(cube, axis=(2, 3))
    algorithm_means = np.mean(cube, axis=3)
    algorithm_ss = run_count * np.sum(
        np.square(algorithm_means - grand[:, :, None]), axis=2
    )
    run_ss = np.sum(np.square(cube - algorithm_means[:, :, :, None]), axis=(2, 3))
    if indices is None:
        indices = np.arange(lesion_count, dtype=int)[None, :]
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 2 or indices.shape[1] != lesion_count:
        raise ValueError("Bootstrap indices must have shape resamples x lesion_count")

    total_algorithm_ss = np.sum(algorithm_ss[:, indices], axis=2).T
    total_run_ss = np.sum(run_ss[:, indices], axis=2).T
    algorithm_ms = total_algorithm_ss / (lesion_count * (algorithm_count - 1))
    run_ms = total_run_ss / (lesion_count * algorithm_count * (run_count - 1))
    algorithm_component = np.maximum((algorithm_ms - run_ms) / run_count, 0.0)
    run_component = np.maximum(run_ms, 0.0)
    denominator = algorithm_component + run_component
    output = np.full((indices.shape[0], feature_count), np.nan, dtype=float)
    np.divide(
        algorithm_component,
        denominator,
        out=output,
        where=denominator > 0,
    )
    return output


def bootstrap_feature_estimates(
    cube: np.ndarray,
    resamples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Generate lesion-bootstrap feature estimates using shared resamples."""
    generator = np.random.default_rng(seed)
    lesion_count = cube.shape[1]
    feature_count = cube.shape[0]
    indices = generator.integers(0, lesion_count, size=(resamples, lesion_count))
    repeat = np.full((resamples, feature_count), np.nan, dtype=float)
    cross = np.full((resamples, feature_count), np.nan, dtype=float)
    for resample_index, lesion_indices in enumerate(indices):
        estimates = BASE.reliability_estimates(cube[:, lesion_indices, :, :])
        repeat[resample_index] = estimates["fixed_median"]
        cross[resample_index] = estimates["cross_algorithm"]
    return {
        "indices": indices,
        "repeat_only_icc_median": repeat,
        "cross_algorithm_icc": cross,
        "reliability_overestimation": repeat - cross,
        "algorithm_component_share": variance_component_share(cube, indices),
    }


def standardize_point_metrics(estimates: dict[str, np.ndarray], cube: np.ndarray) -> dict[str, np.ndarray]:
    """Add explicit manuscript-facing names to the base module's point estimates."""
    standardized = dict(estimates)
    standardized["repeat_only_icc_median"] = standardized["fixed_median"]
    standardized["cross_algorithm_icc"] = standardized["cross_algorithm"]
    standardized["reliability_overestimation"] = (
        standardized["fixed_median"] - standardized["cross_algorithm"]
    )
    standardized["algorithm_component_share"] = variance_component_share(cube)[0]
    return standardized


def _quantiles(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.nanquantile(values, 0.025, axis=0),
        np.nanquantile(values, 0.975, axis=0),
    )


def feature_bootstrap_table(
    cohort: str,
    features: list[str],
    point: dict[str, np.ndarray],
    bootstrap: dict[str, np.ndarray],
) -> pd.DataFrame:
    repeat_low, repeat_high = _quantiles(bootstrap["repeat_only_icc_median"])
    cross_low, cross_high = _quantiles(bootstrap["cross_algorithm_icc"])
    gap_low, gap_high = _quantiles(bootstrap["reliability_overestimation"])
    component_low, component_high = _quantiles(bootstrap["algorithm_component_share"])
    rows: list[dict[str, Any]] = []
    for feature_index, feature_name in enumerate(features):
        row: dict[str, Any] = {
            "cohort": cohort,
            "feature_name": feature_name,
            "feature_class": BASE.feature_class(feature_name),
            "repeat_only_icc_point": point["fixed_median"][feature_index],
            "repeat_only_icc_ci_low": repeat_low[feature_index],
            "repeat_only_icc_ci_high": repeat_high[feature_index],
            "cross_algorithm_icc_point": point["cross_algorithm"][feature_index],
            "cross_algorithm_icc_ci_low": cross_low[feature_index],
            "cross_algorithm_icc_ci_high": cross_high[feature_index],
            "reliability_overestimation_point": (
                point["fixed_median"][feature_index]
                - point["cross_algorithm"][feature_index]
            ),
            "reliability_overestimation_ci_low": gap_low[feature_index],
            "reliability_overestimation_ci_high": gap_high[feature_index],
            "algorithm_component_share_point": point["algorithm_component_share"][feature_index],
            "algorithm_component_share_ci_low": component_low[feature_index],
            "algorithm_component_share_ci_high": component_high[feature_index],
        }
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            repeat_boot = bootstrap["repeat_only_icc_median"][:, feature_index] >= threshold
            cross_boot = bootstrap["cross_algorithm_icc"][:, feature_index] >= threshold
            discordant_boot = repeat_boot & ~cross_boot
            repeat_point = bool(point["fixed_median"][feature_index] >= threshold)
            cross_point = bool(point["cross_algorithm"][feature_index] >= threshold)
            discordant_point = repeat_point and not cross_point
            probability = float(np.mean(discordant_boot))
            row.update(
                {
                    f"point_repeat_pass_{suffix}": repeat_point,
                    f"point_cross_pass_{suffix}": cross_point,
                    f"point_discordant_pass_{suffix}": discordant_point,
                    f"bootstrap_repeat_pass_probability_{suffix}": float(np.mean(repeat_boot)),
                    f"bootstrap_cross_pass_probability_{suffix}": float(np.mean(cross_boot)),
                    f"bootstrap_discordant_probability_{suffix}": probability,
                    f"stable_discordant_80_{suffix}": discordant_point and probability >= 0.80,
                    f"stable_discordant_95_{suffix}": discordant_point and probability >= 0.95,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_feature_bootstrap(feature_table: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cohort, group in feature_table.groupby("cohort", sort=True):
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            point = group[f"point_discordant_pass_{suffix}"].astype(bool)
            probability = group[f"bootstrap_discordant_probability_{suffix}"].astype(float)
            point_probabilities = probability[point]
            rows.append(
                {
                    "cohort": cohort,
                    "icc_threshold": threshold,
                    "point_discordant_count": int(point.sum()),
                    "stable_discordant_count_80": int((point & (probability >= 0.80)).sum()),
                    "stable_discordant_count_95": int((point & (probability >= 0.95)).sum()),
                    "point_discordant_count_below_80": int((point & (probability < 0.80)).sum()),
                    "median_bootstrap_discordant_probability_among_point_discordant": (
                        float(point_probabilities.median()) if len(point_probabilities) else math.nan
                    ),
                    "minimum_bootstrap_discordant_probability_among_point_discordant": (
                        float(point_probabilities.min()) if len(point_probabilities) else math.nan
                    ),
                    "maximum_bootstrap_discordant_probability_among_point_discordant": (
                        float(point_probabilities.max()) if len(point_probabilities) else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def complete_clinical_phantom_correlations(
    point_by_cohort: dict[str, dict[str, np.ndarray]],
    bootstrap_by_cohort: dict[str, dict[str, np.ndarray]],
    resamples: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metric in CORRELATION_METRICS:
        clinical_point = point_by_cohort["clinical"][metric]
        phantom_point = point_by_cohort["phantom"][metric]
        point_result = spearmanr(clinical_point, phantom_point)
        bootstrap_rho = np.full(resamples, np.nan, dtype=float)
        for resample_index in range(resamples):
            bootstrap_rho[resample_index] = spearmanr(
                bootstrap_by_cohort["clinical"][metric][resample_index],
                bootstrap_by_cohort["phantom"][metric][resample_index],
            ).statistic
        finite = bootstrap_rho[np.isfinite(bootstrap_rho)]
        rows.append(
            {
                "metric": metric,
                "analysis_role": (
                    "primary_prespecified_transfer_metric"
                    if metric == "algorithm_component_share"
                    else "exploratory_complete_disclosure"
                ),
                "feature_count": len(clinical_point),
                "spearman_rho": float(point_result.statistic),
                "two_sided_p_value": float(point_result.pvalue),
                "lesion_bootstrap_ci_low": float(np.quantile(finite, 0.025)),
                "lesion_bootstrap_ci_high": float(np.quantile(finite, 0.975)),
                "bootstrap_valid_resamples": len(finite),
                "bootstrap_probability_rho_above_zero": float(np.mean(finite > 0)),
            }
        )
    table = pd.DataFrame(rows)
    table["bh_fdr_q_value_across_four_metrics"] = bh_adjust(
        table["two_sided_p_value"].to_numpy(dtype=float)
    )
    return table


def pairwise_algorithm_estimates(cube: np.ndarray, retained: tuple[int, int]) -> dict[str, np.ndarray]:
    fixed = np.column_stack(
        [BASE.icc_absolute_agreement(cube[:, :, index, :]) for index in retained]
    )
    repeat = np.nanmedian(fixed, axis=1)
    cross = BASE.icc_absolute_agreement(np.mean(cube[:, :, retained, :], axis=3))
    return {
        "fixed": fixed,
        "fixed_median": repeat,
        "cross_algorithm": cross,
        "reliability_overestimation": repeat - cross,
    }


def algorithm_pair_feature_table(
    cohort: str,
    features: list[str],
    cube: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    algorithms = tuple(BASE.EXPECTED_ALGORITHMS)
    for retained in combinations(range(3), 2):
        excluded_index = next(index for index in range(3) if index not in retained)
        estimates = pairwise_algorithm_estimates(cube, retained)
        retained_names = (algorithms[retained[0]], algorithms[retained[1]])
        for feature_index, feature_name in enumerate(features):
            row: dict[str, Any] = {
                "cohort": cohort,
                "feature_name": feature_name,
                "feature_class": BASE.feature_class(feature_name),
                "retained_algorithm_1": retained_names[0],
                "retained_algorithm_2": retained_names[1],
                "retained_pair": f"{retained_names[0]}+{retained_names[1]}",
                "excluded_algorithm": algorithms[excluded_index],
                "fixed_icc_retained_1": estimates["fixed"][feature_index, 0],
                "fixed_icc_retained_2": estimates["fixed"][feature_index, 1],
                "repeat_only_icc_pair_median": estimates["fixed_median"][feature_index],
                "cross_algorithm_icc_pair": estimates["cross_algorithm"][feature_index],
                "reliability_overestimation_pair": estimates["reliability_overestimation"][feature_index],
            }
            for threshold in THRESHOLDS:
                suffix = str(int(round(threshold * 100)))
                repeat_pass = bool(estimates["fixed_median"][feature_index] >= threshold)
                cross_pass = bool(estimates["cross_algorithm"][feature_index] >= threshold)
                row[f"repeat_pass_{suffix}"] = repeat_pass
                row[f"cross_pass_{suffix}"] = cross_pass
                row[f"discordant_pass_{suffix}"] = repeat_pass and not cross_pass
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_algorithm_pairs(pair_table: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouping = ["cohort", "retained_pair", "excluded_algorithm"]
    for (cohort, retained_pair, excluded), group in pair_table.groupby(grouping, sort=True):
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            repeat_pass = group[f"repeat_pass_{suffix}"].astype(bool)
            cross_pass = group[f"cross_pass_{suffix}"].astype(bool)
            discordant = group[f"discordant_pass_{suffix}"].astype(bool)
            rows.append(
                {
                    "cohort": cohort,
                    "retained_pair": retained_pair,
                    "excluded_algorithm": excluded,
                    "icc_threshold": threshold,
                    "repeat_pass_count": int(repeat_pass.sum()),
                    "cross_pass_count": int(cross_pass.sum()),
                    "discordant_pass_count": int(discordant.sum()),
                    "discordant_percent_of_repeat_passes": (
                        100.0 * int(discordant.sum()) / int(repeat_pass.sum())
                        if repeat_pass.any()
                        else math.nan
                    ),
                    "median_pair_reliability_overestimation": float(
                        group["reliability_overestimation_pair"].median()
                    ),
                }
            )
    return pd.DataFrame(rows)


def pair_discordance_persistence(
    pair_table: pd.DataFrame,
    point_by_cohort: dict[str, dict[str, np.ndarray]],
    features_by_cohort: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for cohort, group in pair_table.groupby("cohort", sort=True):
        feature_order = features_by_cohort[cohort]
        point = point_by_cohort[cohort]
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            pivot = group.pivot(
                index="feature_name",
                columns="retained_pair",
                values=f"discordant_pass_{suffix}",
            ).reindex(feature_order)
            pair_count = pivot.astype(bool).sum(axis=1)
            full_discordant = (
                (point["fixed_median"] >= threshold)
                & (point["cross_algorithm"] < threshold)
            )
            for feature_index, feature_name in enumerate(feature_order):
                feature_rows.append(
                    {
                        "cohort": cohort,
                        "feature_name": feature_name,
                        "feature_class": BASE.feature_class(feature_name),
                        "icc_threshold": threshold,
                        "full_three_algorithm_discordant": bool(full_discordant[feature_index]),
                        "discordant_pair_count_out_of_three": int(pair_count.loc[feature_name]),
                        "discordant_in_any_pair": bool(pair_count.loc[feature_name] >= 1),
                        "discordant_in_at_least_two_pairs": bool(pair_count.loc[feature_name] >= 2),
                        "discordant_in_all_three_pairs": bool(pair_count.loc[feature_name] == 3),
                    }
                )
            pair_values = pair_count.to_numpy(dtype=int)
            summary_rows.append(
                {
                    "cohort": cohort,
                    "icc_threshold": threshold,
                    "full_three_algorithm_discordant_count": int(full_discordant.sum()),
                    "features_discordant_in_any_pair": int((pair_values >= 1).sum()),
                    "features_discordant_in_at_least_two_pairs": int((pair_values >= 2).sum()),
                    "features_discordant_in_all_three_pairs": int((pair_values == 3).sum()),
                    "full_discordant_remaining_in_any_pair": int(
                        (full_discordant & (pair_values >= 1)).sum()
                    ),
                    "full_discordant_remaining_in_at_least_two_pairs": int(
                        (full_discordant & (pair_values >= 2)).sum()
                    ),
                    "full_discordant_remaining_in_all_three_pairs": int(
                        (full_discordant & (pair_values == 3)).sum()
                    ),
                }
            )
    return pd.DataFrame(feature_rows), pd.DataFrame(summary_rows)


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    display = frame.loc[:, columns].copy()
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    rows = [header, separator]
    for record in display.itertuples(index=False, name=None):
        values: list[str] = []
        for column, value in zip(columns, record):
            if isinstance(value, float):
                if "p_value" in column or "q_value" in column:
                    values.append(f"{value:.3e}" if abs(value) < 0.001 else f"{value:.3f}")
                else:
                    values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_report(
    feature_summary: pd.DataFrame,
    correlations: pd.DataFrame,
    pair_summary: pd.DataFrame,
    persistence_summary: pd.DataFrame,
    resamples: int,
) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    clinical_boot = feature_summary.loc[feature_summary["cohort"] == "clinical"].copy()
    clinical_pairs = pair_summary.loc[pair_summary["cohort"] == "clinical"].copy()
    clinical_persistence = persistence_summary.loc[
        persistence_summary["cohort"] == "clinical"
    ].copy()
    boot75 = clinical_boot.loc[clinical_boot["icc_threshold"] == 0.75].iloc[0]
    boot90 = clinical_boot.loc[clinical_boot["icc_threshold"] == 0.90].iloc[0]
    persist75 = clinical_persistence.loc[
        clinical_persistence["icc_threshold"] == 0.75
    ].iloc[0]
    persist90 = clinical_persistence.loc[
        clinical_persistence["icc_threshold"] == 0.90
    ].iloc[0]
    pair75 = clinical_pairs.loc[clinical_pairs["icc_threshold"] == 0.75]
    pair90 = clinical_pairs.loc[clinical_pairs["icc_threshold"] == 0.90]

    correlation_display = correlations.copy()
    correlation_display["CI"] = correlation_display.apply(
        lambda row: f"{row.lesion_bootstrap_ci_low:.3f} to {row.lesion_bootstrap_ci_high:.3f}",
        axis=1,
    )
    correlation_text = _markdown_table(
        correlation_display,
        [
            "metric",
            "analysis_role",
            "spearman_rho",
            "CI",
            "two_sided_p_value",
            "bh_fdr_q_value_across_four_metrics",
        ],
    )
    pair_text = _markdown_table(
        clinical_pairs,
        [
            "retained_pair",
            "excluded_algorithm",
            "icc_threshold",
            "repeat_pass_count",
            "cross_pass_count",
            "discordant_pass_count",
        ],
    )
    text = f"""## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-21
- Verification Status: ANALYZED
- Version Label: reviewer_requested_sensitivity_v1

# Reviewer-requested sensitivity analyses

## Feature-level bootstrap classification

Using {resamples:,} lesion-bootstrap resamples, the original clinical point-estimate analysis contained {int(boot75.point_discordant_count)} threshold-discordant passes at ICC >= 0.75. Of these, {int(boot75.stable_discordant_count_80)} had at least 80% bootstrap support and {int(boot75.stable_discordant_count_95)} had at least 95% support. At ICC >= 0.90, the corresponding values were {int(boot90.point_discordant_count)}, {int(boot90.stable_discordant_count_80)}, and {int(boot90.stable_discordant_count_95)}.

These stability rules describe how often the same feature met the joint condition `repeat-only ICC >= threshold` and `cross-algorithm ICC < threshold` after lesions were resampled. They do not turn cross-algorithm reliability into a biological or predictive ground truth.

## Complete clinical-phantom correlations

All four feature-level transfer metrics are disclosed below. `algorithm_component_share` is retained as the prespecified primary transfer metric; the other correlations are explicitly exploratory. Confidence intervals propagate lesion sampling uncertainty in both cohorts, and q values apply Benjamini-Hochberg correction across the four reported correlations.

{correlation_text}

Feature-level transfer was therefore metric-dependent rather than uniformly weak. The repeat-only and cross-algorithm ICC rankings showed moderate positive associations, whereas the prespecified algorithm-component ranking was weak and its lesion-bootstrap interval crossed zero. The direct phantom threshold screen must still be judged by its previously reported low sensitivity and low kappa, not by one selected rank correlation.

## Leave-one-algorithm-out analysis

Excluding one algorithm at a time produced clinical discordant-pass counts ranging from {int(pair75.discordant_pass_count.min())} to {int(pair75.discordant_pass_count.max())} at ICC >= 0.75 and from {int(pair90.discordant_pass_count.min())} to {int(pair90.discordant_pass_count.max())} at ICC >= 0.90.

Among the {int(persist75.full_three_algorithm_discordant_count)} full-design discordant features at 0.75, {int(persist75.full_discordant_remaining_in_any_pair)} remained discordant in at least one two-algorithm comparison, {int(persist75.full_discordant_remaining_in_at_least_two_pairs)} in at least two, and {int(persist75.full_discordant_remaining_in_all_three_pairs)} in all three. At 0.90, the corresponding counts among {int(persist90.full_three_algorithm_discordant_count)} features were {int(persist90.full_discordant_remaining_in_any_pair)}, {int(persist90.full_discordant_remaining_in_at_least_two_pairs)}, and {int(persist90.full_discordant_remaining_in_all_three_pairs)}.

{pair_text}

No single algorithm exclusion eliminated clinical threshold discordance at either cutoff. The range across retained pairs nevertheless shows that the magnitude is algorithm-combination dependent and should not be presented as a universal feature count.

## Interpretation boundary

The bootstrap analysis separates stable threshold discordance from classifications close to the cutoff. The pair analysis tests whether the full three-algorithm result can be attributed to a single observed method; it does not establish that any algorithm is inaccurate or representative of current products. The phantom analysis assesses transfer of feature rankings and classifications, not biological realism or clinical usefulness.
"""
    (REPORTS / "reviewer_requested_sensitivity_report.md").write_text(text, encoding="utf-8")


def run(input_path: Path, resamples: int) -> None:
    if resamples < 20:
        raise ValueError("At least 20 bootstrap resamples are required")
    TABLES.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(input_path)

    features_by_cohort: dict[str, list[str]] = {}
    point_by_cohort: dict[str, dict[str, np.ndarray]] = {}
    bootstrap_by_cohort: dict[str, dict[str, np.ndarray]] = {}
    feature_tables: list[pd.DataFrame] = []
    pair_tables: list[pd.DataFrame] = []

    for cohort, group in frame.groupby("cohort", sort=True):
        cohort_name = str(cohort)
        features, lesions, cube = BASE.build_feature_cube(group)
        features_by_cohort[cohort_name] = features
        point = standardize_point_metrics(BASE.reliability_estimates(cube), cube)
        point_by_cohort[cohort_name] = point
        bootstrap = bootstrap_feature_estimates(
            cube,
            resamples=resamples,
            seed=SEEDS[cohort_name],
        )
        bootstrap_by_cohort[cohort_name] = bootstrap
        feature_tables.append(
            feature_bootstrap_table(cohort_name, features, point, bootstrap)
        )
        pair_tables.append(algorithm_pair_feature_table(cohort_name, features, cube))

    if features_by_cohort.get("clinical") != features_by_cohort.get("phantom"):
        raise ValueError("Clinical and phantom feature identities/order do not match")

    feature_table = pd.concat(feature_tables, ignore_index=True)
    feature_summary = summarize_feature_bootstrap(feature_table)
    correlations = complete_clinical_phantom_correlations(
        point_by_cohort,
        bootstrap_by_cohort,
        resamples,
    )
    pair_table = pd.concat(pair_tables, ignore_index=True)
    pair_summary = summarize_algorithm_pairs(pair_table)
    persistence, persistence_summary = pair_discordance_persistence(
        pair_table,
        point_by_cohort,
        features_by_cohort,
    )

    files = {
        "feature_level_bootstrap_classification.csv": feature_table,
        "feature_level_bootstrap_summary.csv": feature_summary,
        "clinical_phantom_complete_correlations.csv": correlations,
        "algorithm_pair_feature_classification.csv": pair_table,
        "algorithm_pair_exclusion_summary.csv": pair_summary,
        "algorithm_pair_discordance_persistence.csv": persistence,
        "algorithm_pair_persistence_summary.csv": persistence_summary,
    }
    for filename, table in files.items():
        table.to_csv(TABLES / filename, index=False)

    manifest = {
        "analysis": "reviewer_requested_sensitivity_analyses",
        "version": "v1",
        "input": portable_path(input_path),
        "input_sha256": sha256_file(input_path),
        "feature_count": len(features_by_cohort["clinical"]),
        "clinical_lesion_count": int(frame.loc[frame["cohort"] == "clinical", "lesion_id"].nunique()),
        "phantom_lesion_count": int(frame.loc[frame["cohort"] == "phantom", "lesion_id"].nunique()),
        "bootstrap_resamples": resamples,
        "bootstrap_unit": "lesion",
        "bootstrap_seeds": SEEDS,
        "icc_thresholds": list(THRESHOLDS),
        "stable_discordance_probabilities": list(STABILITY_LEVELS),
        "correlation_metrics": list(CORRELATION_METRICS),
        "primary_transfer_metric": "algorithm_component_share",
        "multiple_comparison_method": "Benjamini-Hochberg across four disclosed correlations",
        "algorithm_exclusion_design": "all three retained two-algorithm pairs; each excludes one observed algorithm",
        "python": sys.version,
        "python_executable": Path(sys.executable).name,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "outputs": sorted(files),
    }
    with (TABLES / "analysis_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    write_report(feature_summary, correlations, pair_summary, persistence_summary, resamples)
    print("REVIEWER_REQUESTED_SENSITIVITY_PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = parser.parse_args()
    run(args.input, args.bootstrap_resamples)


if __name__ == "__main__":
    main()
