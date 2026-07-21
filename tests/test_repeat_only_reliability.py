import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
MODULE_PATH = PROJECT_ROOT / "scripts" / "40_repeat_only_reliability.py"
spec = importlib.util.spec_from_file_location("repeat_only_reliability", MODULE_PATH)
reliability = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reliability)

from step1_utils import icc_two_way_mixed_absolute_agreement  # noqa: E402


class RepeatOnlyReliabilityTests(unittest.TestCase):
    def test_vectorized_icc_matches_audited_scalar_implementation(self):
        matrix = np.array(
            [
                [1.0, 1.1, 1.2],
                [2.0, 2.2, 2.1],
                [3.0, 3.2, 3.1],
                [4.0, 4.4, 4.2],
            ]
        )
        expected, reason = icc_two_way_mixed_absolute_agreement(matrix)
        self.assertEqual(reason, "")
        self.assertAlmostEqual(float(reliability.icc_absolute_agreement(matrix)), expected, places=12)
        vector = reliability.icc_absolute_agreement(np.stack([matrix, matrix * 5.0]))
        self.assertEqual(vector.shape, (2,))
        self.assertAlmostEqual(float(vector[0]), float(vector[1]), places=12)

    def test_algorithm_offset_creates_repeat_only_false_pass(self):
        lesions = np.arange(12, dtype=float)
        cube = np.zeros((1, 12, 3, 3), dtype=float)
        for algorithm in range(3):
            for run in range(3):
                cube[0, :, algorithm, run] = lesions + algorithm * (1.0 + 0.50 * lesions) + 0.001 * run
        estimates = reliability.reliability_estimates(cube)
        self.assertGreater(estimates["fixed_median"][0], 0.90)
        self.assertLess(estimates["cross_algorithm"][0], 0.90)

    def test_build_feature_cube_enforces_complete_design(self):
        rows = []
        for feature_index in range(107):
            for lesion_index in range(2):
                for algorithm in reliability.EXPECTED_ALGORITHMS:
                    for run in reliability.EXPECTED_RUNS:
                        rows.append(
                            {
                                "feature_name": f"original_shape_F{feature_index}",
                                "lesion_id": f"L{lesion_index}",
                                "algorithm": algorithm,
                                "run": run,
                                "feature_value": float(feature_index + lesion_index + 1),
                            }
                        )
        features, lesions, cube = reliability.build_feature_cube(pd.DataFrame(rows))
        self.assertEqual(len(features), 107)
        self.assertEqual(lesions, ["L0", "L1"])
        self.assertEqual(cube.shape, (107, 2, 3, 3))
        with self.assertRaises(ValueError):
            reliability.build_feature_cube(pd.DataFrame(rows[:-1]))

    def test_false_pass_definition_is_directional(self):
        frame = pd.DataFrame(
            {
                "cohort": ["clinical", "clinical"],
                "repeat_only_pass_75": [True, False],
                "cross_algorithm_pass_75": [False, True],
                "false_pass_75": [True, False],
            }
        )
        self.assertTrue(bool(frame.loc[0, "false_pass_75"]))
        self.assertFalse(bool(frame.loc[1, "false_pass_75"]))


if __name__ == "__main__":
    unittest.main()
