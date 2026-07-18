import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
MODULE_PATH = PROJECT_ROOT / "scripts" / "34_algorithm_vs_repeat_variance.py"
spec = importlib.util.spec_from_file_location("algorithm_vs_repeat", MODULE_PATH)
algorithm_vs_repeat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(algorithm_vs_repeat)

FLOW_MODULE_PATH = PROJECT_ROOT / "scripts" / "35_ere_study_flow.py"
flow_spec = importlib.util.spec_from_file_location("ere_study_flow", FLOW_MODULE_PATH)
ere_study_flow = importlib.util.module_from_spec(flow_spec)
flow_spec.loader.exec_module(ere_study_flow)


class AlgorithmVsRepeatVarianceTests(unittest.TestCase):
    def test_ere_study_flow_counts_match_complete_design_audit(self):
        counts = ere_study_flow.load_verified_counts()
        self.assertEqual(counts["clinical_lesions"], 20)
        self.assertEqual(counts["clinical_masks"], 180)
        self.assertEqual(counts["phantom_lesions"], 12)
        self.assertEqual(counts["phantom_masks"], 108)
        self.assertEqual(counts["algorithms"] * counts["runs"], 9)
        self.assertEqual(counts["features"], 107)

    def test_parse_segmentation_factors_parses_clinical_and_phantom_paths(self):
        clinical = algorithm_vs_repeat.parse_segmentation_factors(
            "/source/QIN CT challenge alg03 run2segmentation/1-1.dcm", "clinical"
        )
        phantom = algorithm_vs_repeat.parse_segmentation_factors(
            "/source/QIN CT challenge lesion12 alg01 run03 segmentation/1-1.dcm", "phantom"
        )
        self.assertEqual(clinical, {"algorithm": "alg03", "run": "run2"})
        self.assertEqual(phantom, {"algorithm": "alg01", "run": "run3", "lesion_id": "phantom_lesion_12"})

    def test_complete_design_audit_requires_all_nine_combinations_and_features(self):
        rows = []
        for algorithm in algorithm_vs_repeat.EXPECTED_ALGORITHMS:
            for run in algorithm_vs_repeat.EXPECTED_RUNS:
                for feature_index in range(107):
                    rows.append({"lesion_id": "L1", "algorithm": algorithm, "run": run, "feature_name": f"original_shape_F{feature_index}", "feature_value": 1.0})
        complete, audit = algorithm_vs_repeat.complete_design_audit(pd.DataFrame(rows), "clinical")
        self.assertEqual(len(complete), len(rows))
        self.assertEqual(audit[0]["status"], "PASS")
        incomplete = pd.DataFrame(rows[:-1])
        complete, audit = algorithm_vs_repeat.complete_design_audit(incomplete, "clinical")
        self.assertTrue(complete.empty)
        self.assertEqual(audit[0]["status"], "EXCLUDED")

    def test_public_analysis_input_reapplies_complete_design_gate(self):
        rows = []
        for cohort, lesion_id, source_collection in [
            ("clinical", "L1", "LIDC-IDRI"),
            ("phantom", "phantom_lesion_01", "Lung Phantom"),
        ]:
            for algorithm in algorithm_vs_repeat.EXPECTED_ALGORITHMS:
                for run in algorithm_vs_repeat.EXPECTED_RUNS:
                    for feature_index in range(107):
                        rows.append(
                            {
                                "lesion_id": lesion_id,
                                "algorithm": algorithm,
                                "run": run,
                                "feature_name": f"original_shape_F{feature_index}",
                                "feature_value": 1.0,
                                "feature_class": "shape",
                                "cohort": cohort,
                                "source_collection": source_collection,
                            }
                        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "public_analysis_input.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            combined, audit = algorithm_vs_repeat.load_analysis_input(path)
        self.assertEqual(len(combined), len(rows))
        self.assertEqual(len(audit), 2)
        self.assertTrue(all(row["status"] == "PASS" for row in audit))

    def test_variance_decomposition_identifies_algorithm_only_and_run_only_patterns(self):
        algorithm_rows = []
        run_rows = []
        for lesion in range(5):
            for algorithm_index, algorithm in enumerate(algorithm_vs_repeat.EXPECTED_ALGORITHMS):
                for run_index, run in enumerate(algorithm_vs_repeat.EXPECTED_RUNS):
                    base = 100.0 + lesion
                    algorithm_rows.append({"lesion_id": f"L{lesion}", "algorithm": algorithm, "run": run, "feature_name": "original_firstorder_Mean", "feature_value": base + 10 * algorithm_index})
                    run_rows.append({"lesion_id": f"L{lesion}", "algorithm": algorithm, "run": run, "feature_name": "original_firstorder_Mean", "feature_value": base + 10 * run_index})
        algorithm_result = algorithm_vs_repeat.variance_decomposition(pd.DataFrame(algorithm_rows), "original_firstorder_Mean", bootstrap_resamples=250)
        run_result = algorithm_vs_repeat.variance_decomposition(pd.DataFrame(run_rows), "original_firstorder_Mean", bootstrap_resamples=250)
        self.assertAlmostEqual(algorithm_result["algorithm_component_share"], 1.0, places=7)
        self.assertAlmostEqual(run_result["algorithm_component_share"], 0.0, places=7)
        self.assertEqual(algorithm_vs_repeat.dominance_label(algorithm_result), "algorithm_dominant")
        self.assertEqual(algorithm_vs_repeat.dominance_label(run_result), "run_dominant")

    def test_effect_magnitude_is_larger_between_algorithms_when_algorithm_offsets_dominate(self):
        rows = []
        for lesion in range(4):
            for algorithm_index, algorithm in enumerate(algorithm_vs_repeat.EXPECTED_ALGORITHMS):
                for run_index, run in enumerate(algorithm_vs_repeat.EXPECTED_RUNS):
                    rows.append(
                        {
                            "lesion_id": f"L{lesion}",
                            "algorithm": algorithm,
                            "run": run,
                            "feature_name": "original_firstorder_Mean",
                            "feature_value": 100.0 + lesion + 20.0 * algorithm_index + 0.5 * run_index,
                        }
                    )
        result = algorithm_vs_repeat.effect_magnitude_row(pd.DataFrame(rows), "original_firstorder_Mean")
        self.assertGreater(
            result["between_algorithm_symmetric_difference_percent"],
            result["within_algorithm_run_symmetric_difference_percent"],
        )
        self.assertEqual(result["larger_practical_difference"], "algorithm")

    def test_bh_adjust_is_monotonic_and_preserves_missing(self):
        adjusted = algorithm_vs_repeat.bh_adjust([0.01, 0.04, np.nan, 0.03])
        self.assertTrue(np.isnan(adjusted[2]))
        self.assertLessEqual(adjusted[0], adjusted[1])
        self.assertTrue(np.all((adjusted[np.isfinite(adjusted)] >= 0) & (adjusted[np.isfinite(adjusted)] <= 1)))


if __name__ == "__main__":
    unittest.main()
