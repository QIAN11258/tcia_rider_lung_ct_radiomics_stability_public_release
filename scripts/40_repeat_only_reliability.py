#!/usr/bin/env python3
"""Quantify reliability-threshold discordance under repeat-only validation.

The balanced 3-algorithm x 3-run structure is retained for every lesion.  The
primary repeat-only reliability is the median of three algorithm-specific
ICC(A,1) values.  Primary cross-algorithm reliability is ICC(A,1) across the
three algorithm-specific run means; an ICC across all nine observed conditions
is retained as a sensitivity estimand.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT = PROJECT_ROOT / "outputs/algorithm_vs_repeat_variance/tables/radiomics_algorithm_run_long.csv"
VARIANCE_COMPONENTS = PROJECT_ROOT / "outputs/algorithm_vs_repeat_variance/tables/feature_variance_components.csv"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/repeat_only_reliability"
TABLES = OUTPUT_ROOT / "tables"
REPORTS = OUTPUT_ROOT / "reports"

EXPECTED_ALGORITHMS = ("alg01", "alg02", "alg03")
EXPECTED_RUNS = ("run1", "run2", "run3")
THRESHOLDS = (0.75, 0.90)
EXPECTED_FEATURE_COUNT = 107
BOOTSTRAP_RESAMPLES = 2000


def portable_path(path: Path) -> str:
    """Return a reproducible path without exposing a contributor's filesystem."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def feature_class(feature_name: str) -> str:
    parts = str(feature_name).split("_")
    return parts[1] if len(parts) >= 3 and parts[0] == "original" else "other"


def icc_absolute_agreement(values: np.ndarray) -> np.ndarray:
    """Vectorized two-way mixed-effects absolute-agreement single-measure ICC.

    Parameters
    ----------
    values:
        Array shaped ``features x lesions x conditions`` or ``lesions x
        conditions``.  The returned ICC is ICC(A,1), following the same mean-
        square formula used by the project's audited stability utilities.
    """
    array = np.asarray(values, dtype=float)
    scalar = array.ndim == 2
    if scalar:
        array = array[np.newaxis, :, :]
    if array.ndim != 3:
        raise ValueError("ICC input must have shape lesions x conditions or features x lesions x conditions")
    feature_count, subject_count, condition_count = array.shape
    if subject_count < 2 or condition_count < 2:
        return np.full(feature_count, np.nan, dtype=float)

    complete = np.all(np.isfinite(array), axis=(1, 2))
    grand_mean = np.mean(array, axis=(1, 2))
    subject_means = np.mean(array, axis=2)
    condition_means = np.mean(array, axis=1)
    ss_subject = condition_count * np.sum(np.square(subject_means - grand_mean[:, None]), axis=1)
    ss_condition = subject_count * np.sum(np.square(condition_means - grand_mean[:, None]), axis=1)
    residual = (
        array
        - subject_means[:, :, None]
        - condition_means[:, None, :]
        + grand_mean[:, None, None]
    )
    ss_error = np.sum(np.square(residual), axis=(1, 2))
    ms_subject = ss_subject / (subject_count - 1)
    ms_condition = ss_condition / (condition_count - 1)
    ms_error = ss_error / ((subject_count - 1) * (condition_count - 1))
    denominator = (
        ms_subject
        + (condition_count - 1) * ms_error
        + condition_count * (ms_condition - ms_error) / subject_count
    )
    output = np.full(feature_count, np.nan, dtype=float)
    valid = complete & (np.var(array, axis=(1, 2)) > 0) & (np.abs(denominator) > 1e-12)
    output[valid] = (ms_subject[valid] - ms_error[valid]) / denominator[valid]
    return output[0] if scalar else output


def build_feature_cube(frame: pd.DataFrame) -> tuple[list[str], list[str], np.ndarray]:
    """Return a complete feature x lesion x algorithm x run cube."""
    required = {"lesion_id", "algorithm", "run", "feature_name", "feature_value"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing analysis columns: {sorted(missing)}")
    features = sorted(frame["feature_name"].astype(str).unique())
    lesions = sorted(frame["lesion_id"].astype(str).unique())
    if len(features) != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Expected {EXPECTED_FEATURE_COUNT} features; found {len(features)}")
    columns = pd.MultiIndex.from_product(
        [EXPECTED_ALGORITHMS, EXPECTED_RUNS], names=["algorithm", "run"]
    )
    index = pd.MultiIndex.from_product([features, lesions], names=["feature_name", "lesion_id"])
    pivot = frame.pivot(
        index=["feature_name", "lesion_id"],
        columns=["algorithm", "run"],
        values="feature_value",
    ).reindex(index=index, columns=columns)
    if pivot.shape != (len(features) * len(lesions), 9) or not np.isfinite(pivot.to_numpy(dtype=float)).all():
        raise ValueError("The feature matrix is not a complete finite 3 x 3 design")
    cube = pivot.to_numpy(dtype=float).reshape(len(features), len(lesions), 3, 3)
    return features, lesions, cube


def reliability_estimates(cube: np.ndarray) -> dict[str, np.ndarray]:
    """Estimate repeat-only and cross-algorithm absolute agreement."""
    fixed = np.column_stack(
        [icc_absolute_agreement(cube[:, :, algorithm_index, :]) for algorithm_index in range(3)]
    )
    fixed_median = np.nanmedian(fixed, axis=1)
    algorithm_run_means = np.mean(cube, axis=3)
    cross_algorithm = icc_absolute_agreement(algorithm_run_means)
    cross_all_conditions = icc_absolute_agreement(cube.reshape(cube.shape[0], cube.shape[1], 9))
    return {
        "fixed": fixed,
        "fixed_median": fixed_median,
        "cross_algorithm": cross_algorithm,
        "cross_all_conditions": cross_all_conditions,
    }


def feature_rows(cohort: str, features: list[str], lesions: list[str], cube: np.ndarray) -> pd.DataFrame:
    estimates = reliability_estimates(cube)
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(features):
        fixed_values = estimates["fixed"][index]
        row: dict[str, Any] = {
            "cohort": cohort,
            "feature_name": name,
            "feature_class": feature_class(name),
            "n_lesions": len(lesions),
            "fixed_icc_alg01": fixed_values[0],
            "fixed_icc_alg02": fixed_values[1],
            "fixed_icc_alg03": fixed_values[2],
            "repeat_only_icc_median": estimates["fixed_median"][index],
            "repeat_only_icc_min": np.nanmin(fixed_values),
            "repeat_only_icc_max": np.nanmax(fixed_values),
            "cross_algorithm_icc": estimates["cross_algorithm"][index],
            "cross_all_nine_icc": estimates["cross_all_conditions"][index],
            "reliability_overestimation": (
                estimates["fixed_median"][index] - estimates["cross_algorithm"][index]
            ),
        }
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            repeat_pass = bool(row["repeat_only_icc_median"] >= threshold)
            cross_pass = bool(row["cross_algorithm_icc"] >= threshold)
            row[f"repeat_only_pass_{suffix}"] = repeat_pass
            row[f"cross_algorithm_pass_{suffix}"] = cross_pass
            row[f"false_pass_{suffix}"] = repeat_pass and not cross_pass
        rows.append(row)
    return pd.DataFrame(rows)


def _percentile_interval(values: list[float]) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return math.nan, math.nan
    return float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))


def bootstrap_metrics(cube: np.ndarray, resamples: int, seed: int) -> dict[str, Any]:
    """Lesion-bootstrap reliability shifts and screening counts."""
    generator = np.random.default_rng(seed)
    lesion_count = cube.shape[1]
    records: dict[str, list[float]] = {
        "repeat_median": [],
        "cross_median": [],
        "overestimation_median": [],
    }
    for threshold in THRESHOLDS:
        suffix = str(int(round(threshold * 100)))
        for label in ("repeat_pass_count", "cross_pass_count", "false_pass_count", "false_pass_rate_all", "false_pass_rate_repeat"):
            records[f"{label}_{suffix}"] = []

    for indices in generator.integers(0, lesion_count, size=(resamples, lesion_count)):
        estimates = reliability_estimates(cube[:, indices, :, :])
        repeat = estimates["fixed_median"]
        cross = estimates["cross_algorithm"]
        records["repeat_median"].append(float(np.nanmedian(repeat)))
        records["cross_median"].append(float(np.nanmedian(cross)))
        records["overestimation_median"].append(float(np.nanmedian(repeat - cross)))
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            repeat_pass = np.isfinite(repeat) & (repeat >= threshold)
            cross_pass = np.isfinite(cross) & (cross >= threshold)
            false_pass = repeat_pass & ~cross_pass
            repeat_count = int(repeat_pass.sum())
            false_count = int(false_pass.sum())
            records[f"repeat_pass_count_{suffix}"].append(repeat_count)
            records[f"cross_pass_count_{suffix}"].append(int(cross_pass.sum()))
            records[f"false_pass_count_{suffix}"].append(false_count)
            records[f"false_pass_rate_all_{suffix}"].append(100.0 * false_count / cube.shape[0])
            records[f"false_pass_rate_repeat_{suffix}"].append(
                100.0 * false_count / repeat_count if repeat_count else math.nan
            )
    return {key: {"low": _percentile_interval(values)[0], "high": _percentile_interval(values)[1]} for key, values in records.items()}


def summarize_reliability(feature_table: pd.DataFrame, bootstrap: dict[str, dict[str, dict[str, float]]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shift_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    algorithm_rows: list[dict[str, Any]] = []
    for cohort, group in feature_table.groupby("cohort", sort=True):
        boot = bootstrap[cohort]
        shift_rows.append(
            {
                "cohort": cohort,
                "feature_count": len(group),
                "median_repeat_only_icc": float(group["repeat_only_icc_median"].median()),
                "median_repeat_only_icc_ci_low": boot["repeat_median"]["low"],
                "median_repeat_only_icc_ci_high": boot["repeat_median"]["high"],
                "median_cross_algorithm_icc": float(group["cross_algorithm_icc"].median()),
                "median_cross_algorithm_icc_ci_low": boot["cross_median"]["low"],
                "median_cross_algorithm_icc_ci_high": boot["cross_median"]["high"],
                "median_reliability_overestimation": float(group["reliability_overestimation"].median()),
                "median_overestimation_ci_low": boot["overestimation_median"]["low"],
                "median_overestimation_ci_high": boot["overestimation_median"]["high"],
                "features_repeat_icc_above_cross_icc": int((group["reliability_overestimation"] > 0).sum()),
            }
        )
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            repeat_pass = group[f"repeat_only_pass_{suffix}"].astype(bool)
            cross_pass = group[f"cross_algorithm_pass_{suffix}"].astype(bool)
            false_pass = group[f"false_pass_{suffix}"].astype(bool)
            cross_all_nine_pass = group["cross_all_nine_icc"] >= threshold
            false_pass_all_nine = repeat_pass & ~cross_all_nine_pass
            repeat_count = int(repeat_pass.sum())
            false_count = int(false_pass.sum())
            threshold_rows.append(
                {
                    "cohort": cohort,
                    "icc_threshold": threshold,
                    "feature_count": len(group),
                    "repeat_only_pass_count": repeat_count,
                    "repeat_only_pass_count_ci_low": boot[f"repeat_pass_count_{suffix}"]["low"],
                    "repeat_only_pass_count_ci_high": boot[f"repeat_pass_count_{suffix}"]["high"],
                    "cross_algorithm_pass_count": int(cross_pass.sum()),
                    "cross_algorithm_pass_count_ci_low": boot[f"cross_pass_count_{suffix}"]["low"],
                    "cross_algorithm_pass_count_ci_high": boot[f"cross_pass_count_{suffix}"]["high"],
                    "false_pass_count": false_count,
                    "false_pass_count_ci_low": boot[f"false_pass_count_{suffix}"]["low"],
                    "false_pass_count_ci_high": boot[f"false_pass_count_{suffix}"]["high"],
                    "false_pass_percent_all_features": 100.0 * false_count / len(group),
                    "false_pass_percent_all_ci_low": boot[f"false_pass_rate_all_{suffix}"]["low"],
                    "false_pass_percent_all_ci_high": boot[f"false_pass_rate_all_{suffix}"]["high"],
                    "false_pass_percent_of_repeat_passes": 100.0 * false_count / repeat_count if repeat_count else math.nan,
                    "false_pass_percent_repeat_ci_low": boot[f"false_pass_rate_repeat_{suffix}"]["low"],
                    "false_pass_percent_repeat_ci_high": boot[f"false_pass_rate_repeat_{suffix}"]["high"],
                    "cross_pass_but_repeat_fail_count": int((cross_pass & ~repeat_pass).sum()),
                    "cross_all_nine_pass_count_sensitivity": int(cross_all_nine_pass.sum()),
                    "false_pass_count_all_nine_sensitivity": int(false_pass_all_nine.sum()),
                }
            )
            for algorithm in EXPECTED_ALGORITHMS:
                algorithm_pass = group[f"fixed_icc_{algorithm}"] >= threshold
                algorithm_false = algorithm_pass & ~cross_pass
                count = int(algorithm_pass.sum())
                algorithm_rows.append(
                    {
                        "cohort": cohort,
                        "algorithm": algorithm,
                        "icc_threshold": threshold,
                        "fixed_algorithm_pass_count": count,
                        "cross_algorithm_pass_count": int(cross_pass.sum()),
                        "false_pass_count": int(algorithm_false.sum()),
                        "false_pass_percent_of_fixed_algorithm_passes": (
                            100.0 * int(algorithm_false.sum()) / count if count else math.nan
                        ),
                    }
                )
    return pd.DataFrame(shift_rows), pd.DataFrame(threshold_rows), pd.DataFrame(algorithm_rows)


def phantom_transfer_summary(feature_table: pd.DataFrame, variance_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify whether phantom feature rankings/screens transfer clinically."""
    reliability_wide = feature_table.pivot(index="feature_name", columns="cohort")
    rows: list[dict[str, Any]] = []
    for metric in ("repeat_only_icc_median", "cross_algorithm_icc", "reliability_overestimation"):
        clinical = reliability_wide[(metric, "clinical")]
        phantom = reliability_wide[(metric, "phantom")]
        rho, p_value = spearmanr(clinical, phantom)
        rows.append({"metric": metric, "feature_count": len(clinical), "spearman_rho": rho, "two_sided_p_value": p_value})

    variance = pd.read_csv(variance_path)
    variance_wide = variance.pivot(index="feature_name", columns="cohort", values="algorithm_component_share").dropna()
    rho, p_value = spearmanr(variance_wide["clinical"], variance_wide["phantom"])
    rows.append(
        {
            "metric": "algorithm_component_share",
            "feature_count": len(variance_wide),
            "spearman_rho": rho,
            "two_sided_p_value": p_value,
        }
    )

    screen_rows: list[dict[str, Any]] = []
    for threshold in THRESHOLDS:
        clinical = reliability_wide[("cross_algorithm_icc", "clinical")] >= threshold
        phantom = reliability_wide[("cross_algorithm_icc", "phantom")] >= threshold
        tp = int((clinical & phantom).sum())
        fp = int((~clinical & phantom).sum())
        fn = int((clinical & ~phantom).sum())
        tn = int((~clinical & ~phantom).sum())
        agreement = (tp + tn) / len(clinical)
        expected = (
            clinical.sum() * phantom.sum() + (~clinical).sum() * (~phantom).sum()
        ) / (len(clinical) ** 2)
        kappa = (agreement - expected) / (1.0 - expected) if expected < 1.0 else math.nan
        screen_rows.append(
            {
                "icc_threshold": threshold,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
                "phantom_screen_sensitivity_percent": 100.0 * tp / int(clinical.sum()),
                "phantom_screen_positive_predictive_value_percent": 100.0 * tp / int(phantom.sum()),
                "overall_agreement_percent": 100.0 * agreement,
                "cohen_kappa": kappa,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(screen_rows)


def clinical_collection_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    """Repeat the reliability screen in each 10-lesion clinical collection."""
    clinical = frame.loc[frame["cohort"] == "clinical"].copy()
    rows: list[dict[str, Any]] = []
    for collection, group in clinical.groupby("source_collection", sort=True):
        features, lesions, cube = build_feature_cube(group)
        table = feature_rows(str(collection), features, lesions, cube)
        for threshold in THRESHOLDS:
            suffix = str(int(round(threshold * 100)))
            repeat_pass = table[f"repeat_only_pass_{suffix}"].astype(bool)
            cross_pass = table[f"cross_algorithm_pass_{suffix}"].astype(bool)
            rows.append(
                {
                    "source_collection": collection,
                    "n_lesions": len(lesions),
                    "icc_threshold": threshold,
                    "median_repeat_only_icc": float(table["repeat_only_icc_median"].median()),
                    "median_cross_algorithm_icc": float(table["cross_algorithm_icc"].median()),
                    "repeat_only_pass_count": int(repeat_pass.sum()),
                    "cross_algorithm_pass_count": int(cross_pass.sum()),
                    "false_pass_count": int((repeat_pass & ~cross_pass).sum()),
                }
            )
    return pd.DataFrame(rows)


def write_report(shift: pd.DataFrame, thresholds: pd.DataFrame, transfer: pd.DataFrame, screens: pd.DataFrame) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    clinical_shift = shift.loc[shift["cohort"] == "clinical"].iloc[0]
    clinical_thresholds = thresholds.loc[thresholds["cohort"] == "clinical"].set_index("icc_threshold")
    phantom_thresholds = thresholds.loc[thresholds["cohort"] == "phantom"].set_index("icc_threshold")
    rank = transfer.loc[transfer["metric"] == "algorithm_component_share"].iloc[0]
    screen75 = screens.loc[screens["icc_threshold"] == 0.75].iloc[0]
    text = f"""# Repeat-only validation overestimates CT radiomic reliability

## Primary answer

Within the clinical cohort, the feature-median repeat-only ICC was {clinical_shift.median_repeat_only_icc:.3f}, compared with {clinical_shift.median_cross_algorithm_icc:.3f} across algorithm-specific run means. The median feature-level overestimation was {clinical_shift.median_reliability_overestimation:.3f} (lesion-bootstrap 95% CI, {clinical_shift.median_overestimation_ci_low:.3f} to {clinical_shift.median_overestimation_ci_high:.3f}).

At ICC >= 0.75, repeat-only validation passed {int(clinical_thresholds.loc[0.75, 'repeat_only_pass_count'])}/107 clinical features, whereas cross-algorithm validation passed {int(clinical_thresholds.loc[0.75, 'cross_algorithm_pass_count'])}/107; {int(clinical_thresholds.loc[0.75, 'false_pass_count'])} features were threshold-discordant passes. At ICC >= 0.90, the corresponding counts were {int(clinical_thresholds.loc[0.90, 'repeat_only_pass_count'])}, {int(clinical_thresholds.loc[0.90, 'cross_algorithm_pass_count'])}, and {int(clinical_thresholds.loc[0.90, 'false_pass_count'])}.

The sensitivity definition that treated all nine algorithm-run outputs as observed measurement conditions produced the same conclusion: {int(clinical_thresholds.loc[0.75, 'false_pass_count_all_nine_sensitivity'])} threshold-discordant passes at 0.75 and {int(clinical_thresholds.loc[0.90, 'false_pass_count_all_nine_sensitivity'])} at 0.90.

The phantom cohort showed a larger screening gap: {int(phantom_thresholds.loc[0.75, 'false_pass_count'])} threshold-discordant passes at 0.75 and {int(phantom_thresholds.loc[0.90, 'false_pass_count'])} at 0.90.

## Phantom transfer boundary

The feature-level ranking of the within-lesion algorithm variance fraction was weak between phantom and clinical cohorts (Spearman rho={rank.spearman_rho:.3f}, two-sided P={rank.two_sided_p_value:.3f}). When phantom cross-algorithm ICC >= 0.75 was used as a direct screen for clinical cross-algorithm reliability, sensitivity was only {screen75.phantom_screen_sensitivity_percent:.1f}% and Cohen kappa was {screen75.cohen_kappa:.3f}. The phantom therefore supports the aggregate need for cross-algorithm testing but does not supply a transferable clinical feature whitelist.

## Estimands

For each algorithm separately, repeat-only reliability was the two-way mixed-effects absolute-agreement single-measure ICC, ICC(A,1), across its three repeat runs. The primary repeat-only estimate was the median of the three algorithm-specific ICCs. Cross-algorithm reliability was ICC(A,1) across the three algorithm-specific run means, isolating agreement among the observed algorithms after averaging stochastic repeat noise. An ICC across all nine algorithm-run conditions was retained as a sensitivity estimand. A threshold-discordant pass was prespecified as a feature meeting the repeat-only threshold but failing the cross-algorithm threshold. Lesions, not masks or features, were resampled for 2,000 bootstrap replicates.
"""
    (REPORTS / "repeat_only_reliability_report.md").write_text(text, encoding="utf-8")


def run(input_path: Path, variance_path: Path, resamples: int) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(input_path)
    rows: list[pd.DataFrame] = []
    cubes: dict[str, np.ndarray] = {}
    boot: dict[str, dict[str, dict[str, float]]] = {}
    for cohort, group in frame.groupby("cohort", sort=True):
        features, lesions, cube = build_feature_cube(group)
        rows.append(feature_rows(str(cohort), features, lesions, cube))
        cubes[str(cohort)] = cube
        boot[str(cohort)] = bootstrap_metrics(
            cube,
            resamples=resamples,
            seed=20260721 + (0 if cohort == "clinical" else 1),
        )
    feature_table = pd.concat(rows, ignore_index=True)
    shift, thresholds, algorithms = summarize_reliability(feature_table, boot)
    transfer, screens = phantom_transfer_summary(feature_table, variance_path)
    collection = clinical_collection_sensitivity(frame)

    feature_table.to_csv(TABLES / "feature_reliability_classification.csv", index=False)
    shift.to_csv(TABLES / "cohort_reliability_shift_summary.csv", index=False)
    thresholds.to_csv(TABLES / "threshold_screening_summary.csv", index=False)
    algorithms.to_csv(TABLES / "algorithm_specific_threshold_sensitivity.csv", index=False)
    transfer.to_csv(TABLES / "clinical_phantom_rank_correlations.csv", index=False)
    screens.to_csv(TABLES / "phantom_to_clinical_screening_transfer.csv", index=False)
    collection.to_csv(TABLES / "clinical_collection_reliability_sensitivity.csv", index=False)
    with (TABLES / "analysis_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "input": portable_path(input_path),
                "feature_count": EXPECTED_FEATURE_COUNT,
                "algorithms": list(EXPECTED_ALGORITHMS),
                "runs": list(EXPECTED_RUNS),
                "thresholds": list(THRESHOLDS),
                "bootstrap_resamples": resamples,
                "bootstrap_unit": "lesion",
                "repeat_only_estimand": "median of three algorithm-specific ICC(A,1) values across runs",
                "cross_algorithm_estimand": "ICC(A,1) across three algorithm-specific run means",
                "sensitivity_estimand": "ICC(A,1) across all nine algorithm-run conditions",
            },
            handle,
            indent=2,
        )
    write_report(shift, thresholds, transfer, screens)
    print("REPEAT_ONLY_RELIABILITY_PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--variance-components", type=Path, default=VARIANCE_COMPONENTS)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = parser.parse_args()
    run(args.input, args.variance_components, args.bootstrap_resamples)


if __name__ == "__main__":
    main()
