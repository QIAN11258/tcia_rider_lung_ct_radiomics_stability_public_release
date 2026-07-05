import math
import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from step1_utils import (
    coefficient_of_variation_percent,
    feature_class_from_name,
    icc_two_way_mixed_absolute_agreement,
    infer_scan_labels,
    parse_date_from_series_dir,
    reconstruction_setting_label,
    standardize_kernel,
    standardize_slice_thickness,
)


class Step1UtilsTests(unittest.TestCase):
    def test_reconstruction_setting_labels_match_requested_categories(self):
        self.assertEqual(standardize_slice_thickness("1.250000"), "1.25mm")
        self.assertEqual(standardize_slice_thickness("2.5"), "2.5mm")
        self.assertEqual(standardize_slice_thickness("5.00"), "5mm")
        self.assertEqual(standardize_slice_thickness("380.181824"), "other")
        self.assertEqual(standardize_slice_thickness(""), "unknown")
        self.assertEqual(standardize_kernel("LUNG"), "lung")
        self.assertEqual(standardize_kernel("STANDARD"), "standard")
        self.assertEqual(standardize_kernel("BONE"), "other")
        self.assertEqual(reconstruction_setting_label("1.25mm", "lung"), "1.25mm_lung")

    def test_scan_label_inference_requires_exactly_two_patient_dates(self):
        rows = [
            {"pair_id": "a", "patient_id": "P1", "study_date": "2007-01-01"},
            {"pair_id": "b", "patient_id": "P1", "study_date": "2007-01-02"},
            {"pair_id": "c", "patient_id": "P2", "study_date": "2007-01-01"},
            {"pair_id": "d", "patient_id": "P3", "study_date": "2007-01-01"},
            {"pair_id": "e", "patient_id": "P3", "study_date": "2007-01-02"},
            {"pair_id": "f", "patient_id": "P3", "study_date": "2007-01-03"},
        ]

        labeled = {row["pair_id"]: row for row in infer_scan_labels(rows)}

        self.assertEqual(labeled["a"]["scan_label"], "test")
        self.assertEqual(labeled["b"]["scan_label"], "retest")
        self.assertEqual(labeled["c"]["scan_label"], "SCAN_LABEL_NOT_RELIABLY_INFERRED")
        self.assertEqual(labeled["d"]["scan_label"], "SCAN_LABEL_NOT_RELIABLY_INFERRED")
        self.assertEqual(labeled["f"]["scan_label"], "SCAN_LABEL_NOT_RELIABLY_INFERRED")

    def test_parse_date_from_series_dir_uses_tcia_date_folder(self):
        path = "/root/RIDER-1/09-05-2006-NA-NA-04592/2.000000-Tumor Segmentation-85043"

        self.assertEqual(parse_date_from_series_dir(path), "2006-09-05")

    def test_feature_class_from_pyradiomics_name(self):
        self.assertEqual(feature_class_from_name("original_firstorder_Mean"), "firstorder")
        self.assertEqual(feature_class_from_name("original_shape_SurfaceArea"), "shape")
        self.assertEqual(feature_class_from_name("not_a_feature"), "unknown")

    def test_icc_is_one_for_identical_repeated_measurements(self):
        value, reason = icc_two_way_mixed_absolute_agreement(np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))

        self.assertEqual(reason, "")
        self.assertAlmostEqual(value, 1.0, places=9)

    def test_icc_records_reason_for_insufficient_subjects(self):
        value, reason = icc_two_way_mixed_absolute_agreement(np.array([[1.0, 1.0]]))

        self.assertTrue(math.isnan(value))
        self.assertEqual(reason, "INSUFFICIENT_PAIRED_SUBJECTS")

    def test_cv_records_near_zero_mean_instead_of_exploding(self):
        value, reason = coefficient_of_variation_percent([1.0, -1.0, 1.0, -1.0])

        self.assertTrue(math.isnan(value))
        self.assertEqual(reason, "CV_UNSTABLE_MEAN_NEAR_ZERO")


if __name__ == "__main__":
    unittest.main()
