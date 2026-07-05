import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from matching_utils import (
    canonical_kernel,
    canonical_slice_thickness,
    build_match_rows,
    reconstruction_coverage_rows,
)


class MatchingUtilsTests(unittest.TestCase):
    def test_exact_referenced_series_uid_match_wins(self):
        ct_rows = [
            {
                "PatientID": "P1",
                "StudyInstanceUID": "ST1",
                "SeriesInstanceUID": "CT1",
                "Rows": "512",
                "Columns": "512",
                "PixelSpacing": "0.7\\0.7",
                "SliceThickness": "1.25",
                "ConvolutionKernel": "BONE",
            }
        ]
        seg_rows = [
            {
                "seg_file": "seg.dcm",
                "PatientID": "P1",
                "StudyInstanceUID": "ST1",
                "SeriesInstanceUID": "SEG1",
                "ReferencedSeriesInstanceUID": "CT1",
            }
        ]

        matches = build_match_rows(ct_rows, seg_rows)

        self.assertEqual(matches[0]["match_status"], "MATCHED_EXACT_UID")
        self.assertEqual(matches[0]["matched_ct_series_uid"], "CT1")

    def test_geometry_fallback_flags_ambiguous_candidates(self):
        ct_rows = [
            {
                "PatientID": "P1",
                "StudyInstanceUID": "ST1",
                "SeriesInstanceUID": "CT1",
                "Rows": "512",
                "Columns": "512",
                "PixelSpacing": "0.7\\0.7",
            },
            {
                "PatientID": "P1",
                "StudyInstanceUID": "ST1",
                "SeriesInstanceUID": "CT2",
                "Rows": "512",
                "Columns": "512",
                "PixelSpacing": "0.7\\0.7",
            },
        ]
        seg_rows = [
            {
                "seg_file": "seg.dcm",
                "PatientID": "P1",
                "StudyInstanceUID": "ST1",
                "SeriesInstanceUID": "SEG1",
                "ReferencedSeriesInstanceUID": "",
                "Rows": "512",
                "Columns": "512",
                "PixelSpacing": "0.7\\0.7",
            }
        ]

        matches = build_match_rows(ct_rows, seg_rows)

        self.assertEqual(matches[0]["match_status"], "AMBIGUOUS")
        self.assertEqual(matches[0]["candidate_ct_series_count"], "2")

    def test_reconstruction_labels_normalize_requested_settings(self):
        self.assertEqual(canonical_slice_thickness("1.250000"), "1.25mm")
        self.assertEqual(canonical_slice_thickness("2.5"), "2.5mm")
        self.assertEqual(canonical_slice_thickness("5"), "5mm")
        self.assertEqual(canonical_kernel("LUNG"), "lung")
        self.assertEqual(canonical_kernel("STANDARD"), "standard")
        self.assertEqual(canonical_kernel("BONE"), "other")

    def test_reconstruction_coverage_counts_matched_pairs_by_setting(self):
        ct_rows = [
            {
                "PatientID": "P1",
                "StudyInstanceUID": "ST1",
                "SeriesInstanceUID": "CT1",
                "SliceThickness": "1.25",
                "ConvolutionKernel": "LUNG",
            }
        ]
        match_rows = [
            {
                "match_status": "MATCHED_EXACT_UID",
                "matched_ct_series_uid": "CT1",
            }
        ]

        rows = reconstruction_coverage_rows(ct_rows, match_rows)

        self.assertEqual(rows[0]["slice_thickness_category"], "1.25mm")
        self.assertEqual(rows[0]["kernel_category"], "lung")
        self.assertEqual(rows[0]["matched_pair_count"], "1")


if __name__ == "__main__":
    unittest.main()
