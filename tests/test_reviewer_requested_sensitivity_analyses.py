import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
MODULE_PATH = PROJECT_ROOT / "scripts" / "44_reviewer_requested_sensitivity_analyses.py"
spec = importlib.util.spec_from_file_location("reviewer_sensitivity", MODULE_PATH)
sensitivity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sensitivity)


class ReviewerRequestedSensitivityTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_preserves_shapes(self):
        lesions = np.arange(12, dtype=float)
        cube = np.zeros((2, 12, 3, 3), dtype=float)
        for feature in range(2):
            for algorithm in range(3):
                for run in range(3):
                    cube[feature, :, algorithm, run] = (
                        (feature + 1) * lesions
                        + algorithm * (1.0 + 0.25 * lesions)
                        + 0.001 * run
                    )
        first = sensitivity.bootstrap_feature_estimates(cube, resamples=40, seed=1234)
        second = sensitivity.bootstrap_feature_estimates(cube, resamples=40, seed=1234)
        self.assertEqual(first["repeat_only_icc_median"].shape, (40, 2))
        self.assertEqual(first["algorithm_component_share"].shape, (40, 2))
        np.testing.assert_allclose(
            first["cross_algorithm_icc"], second["cross_algorithm_icc"], equal_nan=True
        )

    def test_variance_component_share_detects_algorithm_and_run_patterns(self):
        lesions = np.arange(8, dtype=float)
        cube = np.zeros((2, 8, 3, 3), dtype=float)
        for algorithm in range(3):
            for run in range(3):
                cube[0, :, algorithm, run] = lesions + 10.0 * algorithm
                cube[1, :, algorithm, run] = lesions + 10.0 * run
        shares = sensitivity.variance_component_share(cube)[0]
        self.assertAlmostEqual(float(shares[0]), 1.0, places=10)
        self.assertAlmostEqual(float(shares[1]), 0.0, places=10)

    def test_pair_exclusion_identifies_single_outlying_algorithm(self):
        lesions = np.arange(16, dtype=float)
        cube = np.zeros((1, 16, 3, 3), dtype=float)
        for run in range(3):
            cube[0, :, 0, run] = lesions + 0.001 * run
            cube[0, :, 1, run] = lesions + 0.002 * run
            cube[0, :, 2, run] = 100.0 + 3.0 * lesions + 0.001 * run
        without_outlier = sensitivity.pairwise_algorithm_estimates(cube, (0, 1))
        with_outlier = sensitivity.pairwise_algorithm_estimates(cube, (0, 2))
        self.assertGreater(float(without_outlier["cross_algorithm"][0]), 0.90)
        self.assertLess(float(with_outlier["cross_algorithm"][0]), 0.90)

    def test_bh_adjust_expected_values(self):
        adjusted = sensitivity.bh_adjust(np.array([0.01, 0.04, 0.03, np.nan]))
        self.assertAlmostEqual(float(adjusted[0]), 0.03)
        self.assertAlmostEqual(float(adjusted[1]), 0.04)
        self.assertAlmostEqual(float(adjusted[2]), 0.04)
        self.assertTrue(np.isnan(adjusted[3]))

    def test_complete_correlations_accept_explicit_point_metric_names(self):
        features = np.arange(8, dtype=float)
        metrics = {
            name: features + index
            for index, name in enumerate(sensitivity.CORRELATION_METRICS)
        }
        bootstrap = {
            name: np.vstack([values, values + 0.1])
            for name, values in metrics.items()
        }
        table = sensitivity.complete_clinical_phantom_correlations(
            {"clinical": metrics, "phantom": metrics},
            {"clinical": bootstrap, "phantom": bootstrap},
            resamples=2,
        )
        self.assertEqual(set(table["metric"]), set(sensitivity.CORRELATION_METRICS))
        self.assertTrue(np.allclose(table["spearman_rho"], 1.0))

    def test_base_point_estimates_are_standardized_for_all_correlation_metrics(self):
        lesions = np.arange(10, dtype=float)
        cube = np.zeros((2, 10, 3, 3), dtype=float)
        for feature in range(2):
            for algorithm in range(3):
                for run in range(3):
                    cube[feature, :, algorithm, run] = (
                        lesions * (feature + 1)
                        + algorithm * (1.0 + 0.1 * lesions)
                        + run * 0.001
                    )
        point = sensitivity.standardize_point_metrics(
            sensitivity.BASE.reliability_estimates(cube), cube
        )
        for metric in sensitivity.CORRELATION_METRICS:
            self.assertIn(metric, point)
            self.assertEqual(point[metric].shape, (2,))


if __name__ == "__main__":
    unittest.main()
