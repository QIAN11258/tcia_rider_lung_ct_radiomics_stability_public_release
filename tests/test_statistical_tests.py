import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd
from scipy.stats import friedmanchisquare


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

MODULE_PATH = PROJECT_ROOT / "scripts" / "14_statistical_tests.py"
spec = importlib.util.spec_from_file_location("statistical_tests", MODULE_PATH)
statistical_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(statistical_tests)


class StatisticalTestsSensitivityTests(unittest.TestCase):
    def test_patient_setting_median_friedman_uses_one_median_per_patient_setting(self):
        rows = []
        for patient_idx in range(3):
            patient_id = f"P{patient_idx + 1}"
            for setting_idx, setting in enumerate(statistical_tests.MAIN_RECONSTRUCTION_SETTINGS):
                rows.append(
                    {
                        "patient_id": patient_id,
                        "reconstruction_setting_label": setting,
                        "original_firstorder_Mean": float(patient_idx + setting_idx),
                    }
                )
                rows.append(
                    {
                        "patient_id": patient_id,
                        "reconstruction_setting_label": setting,
                        "original_firstorder_Mean": float(patient_idx + setting_idx + 2),
                    }
                )
        frame = pd.DataFrame(rows)

        result = statistical_tests.patient_setting_median_friedman_row(
            pd,
            friedmanchisquare,
            frame,
            "original_firstorder_Mean",
        )

        self.assertEqual(result["n_complete_subjects"], "3")
        self.assertEqual(result["na_reason"], "")
        self.assertIn("median_range=", result["effect_summary"])

    def test_patient_setting_median_friedman_requires_three_complete_patients(self):
        rows = []
        for patient_idx in range(2):
            patient_id = f"P{patient_idx + 1}"
            for setting in statistical_tests.MAIN_RECONSTRUCTION_SETTINGS:
                rows.append(
                    {
                        "patient_id": patient_id,
                        "reconstruction_setting_label": setting,
                        "original_firstorder_Mean": float(patient_idx),
                    }
                )
        frame = pd.DataFrame(rows)

        result = statistical_tests.patient_setting_median_friedman_row(
            pd,
            friedmanchisquare,
            frame,
            "original_firstorder_Mean",
        )

        self.assertEqual(result["n_complete_subjects"], "2")
        self.assertEqual(result["na_reason"], "INSUFFICIENT_COMPLETE_SUBJECTS")


if __name__ == "__main__":
    unittest.main()
