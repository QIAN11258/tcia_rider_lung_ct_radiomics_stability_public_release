import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from seg_conversion_validation import (
    compare_binary_masks,
    make_overlay_rgb,
    map_frames_to_reference_grid,
    select_patient_representatives,
)


class SegConversionValidationTests(unittest.TestCase):
    def test_compare_binary_masks_reports_exact_agreement(self):
        reference = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)
        comparator = reference.copy()

        metrics = compare_binary_masks(reference, comparator)

        self.assertEqual(metrics["reference_voxels"], 2)
        self.assertEqual(metrics["comparator_voxels"], 2)
        self.assertEqual(metrics["xor_voxels"], 0)
        self.assertEqual(metrics["exact_match"], "YES")
        self.assertAlmostEqual(metrics["dice"], 1.0)

    def test_compare_binary_masks_quantifies_partial_overlap(self):
        reference = np.array([[[1, 1], [0, 0]]], dtype=np.uint8)
        comparator = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)

        metrics = compare_binary_masks(reference, comparator)

        self.assertEqual(metrics["xor_voxels"], 2)
        self.assertEqual(metrics["exact_match"], "NO")
        self.assertAlmostEqual(metrics["dice"], 0.5)

    def test_select_patient_representatives_uses_largest_successful_mask(self):
        rows = [
            {"pair_id": "a", "patient_id": "P1", "status": "SUCCESS", "mask_voxel_count": "20"},
            {"pair_id": "b", "patient_id": "P1", "status": "SUCCESS", "mask_voxel_count": "50"},
            {"pair_id": "c", "patient_id": "P2", "status": "FAILED", "mask_voxel_count": "100"},
            {"pair_id": "d", "patient_id": "P2", "status": "SUCCESS", "mask_voxel_count": "10"},
        ]

        selected = select_patient_representatives(rows)

        self.assertEqual([row["pair_id"] for row in selected], ["b", "d"])

    def test_make_overlay_rgb_marks_mask_without_changing_shape(self):
        image = np.array([[0.0, 1.0], [2.0, 3.0]])
        mask = np.array([[0, 1], [0, 0]], dtype=np.uint8)

        overlay = make_overlay_rgb(image, mask)

        self.assertEqual(overlay.shape, (2, 2, 3))
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertGreater(int(overlay[0, 1, 0]), int(overlay[0, 1, 1]))

    def test_map_frames_to_reference_grid_uses_physical_positions_not_frame_order(self):
        import SimpleITK as sitk

        reference = sitk.Image([2, 2, 3], sitk.sitkInt16)
        reference.SetSpacing((1.0, 1.0, 2.0))
        frames = np.array(
            [
                [[0, 0], [0, 1]],
                [[1, 0], [0, 0]],
            ],
            dtype=np.uint8,
        )
        positions = [(0.0, 0.0, 4.0), (0.0, 0.0, 0.0)]

        mapped = map_frames_to_reference_grid(frames, positions, reference)

        self.assertEqual(mapped.shape, (3, 2, 2))
        self.assertEqual(int(mapped[0, 0, 0]), 1)
        self.assertEqual(int(mapped[2, 1, 1]), 1)
        self.assertEqual(int(mapped[1].sum()), 0)


if __name__ == "__main__":
    unittest.main()
