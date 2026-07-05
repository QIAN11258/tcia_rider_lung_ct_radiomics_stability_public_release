import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

MODULE_PATH = PROJECT_ROOT / "scripts" / "18_step1B_result_integrity_audit.py"
spec = importlib.util.spec_from_file_location("step1b_audit", MODULE_PATH)
step1b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step1b)


class Step1BAuditTests(unittest.TestCase):
    def test_scan_label_audit_flags_insufficient_primary_repeat_scan_support(self):
        wide = pd.DataFrame(
            {
                "patient_id": ["P1"] * 12 + ["P2"] * 2,
                "scan_label": ["test"] * 6 + ["retest"] * 6 + ["SCAN_LABEL_NOT_RELIABLY_INFERRED"] * 2,
            }
        )

        audit = step1b.scan_label_audit(wide)

        self.assertEqual(audit["reliable_test_retest_rows"], 12)
        self.assertEqual(audit["reliable_test_retest_patients"], 1)
        self.assertFalse(audit["supports_primary_repeat_scan_claim"])

    def test_stability_count_audit_requires_expected_counts(self):
        stability = pd.DataFrame(
            {
                "feature_name": [f"feature_{i}" for i in range(107)],
                "feature_class": ["firstorder"] * 107,
                "stability_category": ["highly stable"] * 9 + ["stable"] * 16 + ["unstable"] * 82,
            }
        )

        audit = step1b.stability_count_audit(stability)

        self.assertTrue(audit["pass"])
        self.assertEqual(audit["highly_stable"], 9)
        self.assertEqual(audit["stable"], 16)
        self.assertEqual(audit["unstable"], 82)

    def test_final_status_passes_when_integrity_passes_and_positioning_is_safe(self):
        status = step1b.final_status(
            files_pass=True,
            consistency_pass=True,
            manuscript_can_proceed=True,
            has_scan_label_limitation=True,
            has_recorded_conversion_failure=True,
        )

        self.assertEqual(status, "STEP1B_PASS_MANUSCRIPT_READY")

    def test_final_status_blocks_when_required_files_are_missing(self):
        status = step1b.final_status(
            files_pass=False,
            consistency_pass=True,
            manuscript_can_proceed=True,
            has_scan_label_limitation=False,
            has_recorded_conversion_failure=False,
        )

        self.assertEqual(status, "STEP1B_BLOCKED")


if __name__ == "__main__":
    unittest.main()
