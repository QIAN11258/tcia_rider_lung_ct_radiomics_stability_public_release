import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.qin_external_validation import (
    _load_numbered_script,
    annotate_match_rows,
    build_summary,
    classify_validation_role,
    compare_series_uid_sets,
    eligible_validated_rows,
    read_tcia_series_uids,
    select_external_clinical_pairs,
    spacing_consistency,
    write_external_public_tables,
)


class QinExternalValidationTests(unittest.TestCase):
    def test_load_numbered_script_resolves_sibling_imports(self):
        module = _load_numbered_script(
            "02_dicom_metadata_audit.py", "test_qin_metadata_module"
        )

        self.assertTrue(callable(module.build_ct_rows))

    def test_classify_validation_role_excludes_primary_overlap_before_collection(self):
        primary_uids = {"overlap-uid"}

        role = classify_validation_role("QIN LUNG CT", "overlap-uid", primary_uids)

        self.assertEqual(role, "PRIMARY_UID_OVERLAP_EXCLUDED")

    def test_classify_validation_role_separates_external_clinical_and_phantom(self):
        self.assertEqual(
            classify_validation_role("QIN LUNG CT", "qin-uid", set()),
            "EXTERNAL_CLINICAL",
        )
        self.assertEqual(
            classify_validation_role("LIDC-IDRI", "lidc-uid", set()),
            "EXTERNAL_CLINICAL",
        )
        self.assertEqual(
            classify_validation_role("Lung Phantom", "phantom-uid", set()),
            "PHANTOM_STRESS_TEST",
        )
        self.assertEqual(
            classify_validation_role("RIDER Lung CT", "rider-uid", set()),
            "NONEXTERNAL_SOURCE_EXCLUDED",
        )

    def test_select_external_clinical_pairs_requires_exact_match_and_external_role(self):
        rows = [
            {
                "seg_file": "qin-seg.dcm",
                "match_status": "MATCHED_EXACT_UID",
                "matched_ct_series_uid": "qin-uid",
                "validation_role": "EXTERNAL_CLINICAL",
            },
            {
                "seg_file": "overlap-seg.dcm",
                "match_status": "MATCHED_EXACT_UID",
                "matched_ct_series_uid": "overlap-uid",
                "validation_role": "PRIMARY_UID_OVERLAP_EXCLUDED",
            },
            {
                "seg_file": "ambiguous-seg.dcm",
                "match_status": "AMBIGUOUS",
                "matched_ct_series_uid": "",
                "validation_role": "EXTERNAL_CLINICAL",
            },
        ]

        selected = select_external_clinical_pairs(rows)

        self.assertEqual([row["seg_file"] for row in selected], ["qin-seg.dcm"])

    def test_compare_series_uid_sets_reports_exact_completeness(self):
        result = compare_series_uid_sets(
            {"series-1", "series-2"},
            {"series-2", "series-1"},
        )

        self.assertEqual(result["expected_series"], 2)
        self.assertEqual(result["actual_series"], 2)
        self.assertEqual(result["missing_series"], [])
        self.assertEqual(result["unexpected_series"], [])
        self.assertEqual(result["status"], "PASS")

    def test_read_tcia_series_uids_reads_only_manifest_series_block(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "test.tcia"
            manifest.write_text(
                "manifestVersion=3.0\nListOfSeriesToDownload=\nseries-1\nseries-2\n",
                encoding="utf-8",
            )

            self.assertEqual(read_tcia_series_uids(manifest), {"series-1", "series-2"})

    def test_annotate_match_rows_uses_seg_source_and_primary_overlap(self):
        match_rows = [
            {
                "seg_file": "qin-seg.dcm",
                "matched_ct_series_uid": "qin-uid",
                "match_status": "MATCHED_EXACT_UID",
            },
            {
                "seg_file": "rider-seg.dcm",
                "matched_ct_series_uid": "rider-uid",
                "match_status": "MATCHED_EXACT_UID",
            },
        ]
        seg_rows = [
            {"seg_file": "qin-seg.dcm", "source_collection": "QIN LUNG CT"},
            {"seg_file": "rider-seg.dcm", "source_collection": "RIDER Lung CT"},
        ]

        annotated = annotate_match_rows(match_rows, seg_rows, {"rider-uid"})

        self.assertEqual(annotated[0]["validation_role"], "EXTERNAL_CLINICAL")
        self.assertEqual(annotated[1]["validation_role"], "PRIMARY_UID_OVERLAP_EXCLUDED")

    def test_eligible_validated_rows_requires_conversion_and_decoder_pass(self):
        conversion_rows = [
            {"pair_id": "pair-1", "status": "SUCCESS"},
            {"pair_id": "pair-2", "status": "SUCCESS"},
            {"pair_id": "pair-3", "status": "FAILED"},
        ]
        validation_rows = [
            {"pair_id": "pair-1", "status": "PASS", "exact_match": "YES"},
            {"pair_id": "pair-2", "status": "DISCREPANT", "exact_match": "NO"},
            {"pair_id": "pair-3", "status": "PASS", "exact_match": "YES"},
        ]

        eligible = eligible_validated_rows(conversion_rows, validation_rows)

        self.assertEqual([row["pair_id"] for row in eligible], ["pair-1"])

    def test_spacing_consistency_compares_declared_and_frame_position_spacing(self):
        self.assertEqual(spacing_consistency(1.0, 1.0), "YES")
        self.assertEqual(spacing_consistency(2.0, 1.0), "NO")

    def test_build_summary_reports_collection_specific_interoperability(self):
        manifest = {"status": "PASS", "expected_series": 2, "actual_series": 2}
        inventory = {
            "dicom_files": ["a", "b"],
            "ct_rows": [{}, {}],
            "seg_rows": [{"seg_file": "a"}, {"seg_file": "b"}],
            "read_errors": [],
        }
        matches = [
            {
                "pair_id": "p1",
                "seg_file": "a",
                "seg_patient_id": "P1",
                "source_collection": "QIN LUNG CT",
                "validation_role": "EXTERNAL_CLINICAL",
                "match_status": "MATCHED_EXACT_UID",
            },
            {
                "pair_id": "p2",
                "seg_file": "b",
                "seg_patient_id": "P2",
                "source_collection": "LIDC-IDRI",
                "validation_role": "EXTERNAL_CLINICAL",
                "match_status": "MATCHED_EXACT_UID",
            },
        ]
        conversions = [
            {"pair_id": "p1", "source_collection": "QIN LUNG CT", "status": "SUCCESS"},
            {"pair_id": "p2", "source_collection": "LIDC-IDRI", "status": "SUCCESS"},
        ]
        validations = [
            {"pair_id": "p1", "status": "PASS", "exact_match": "YES"},
            {"pair_id": "p2", "status": "PASS", "exact_match": "YES"},
        ]
        extractions = [
            {"pair_id": "p1", "status": "SUCCESS"},
            {"pair_id": "p2", "status": "SUCCESS"},
        ]
        interoperability = [
            {"pair_id": "p1", "status": "PASS"},
            {"pair_id": "p2", "status": "FAILED"},
        ]
        spacing = [
            {"pair_id": "p1", "declared_vs_frame_spacing_consistent": "YES"},
            {"pair_id": "p2", "declared_vs_frame_spacing_consistent": "NO"},
        ]

        summary = build_summary(
            manifest,
            inventory,
            matches,
            conversions,
            validations,
            extractions,
            interoperability,
            spacing,
        )

        self.assertEqual(
            summary["collection_results"]["QIN LUNG CT"]["pydicom_seg_pass"], 1
        )
        self.assertEqual(
            summary["collection_results"]["LIDC-IDRI"]["pydicom_seg_failed"], 1
        )
        self.assertEqual(
            summary["collection_results"]["LIDC-IDRI"]["inconsistent_seg_spacing"], 1
        )

    def test_write_external_public_tables_removes_local_paths(self):
        with TemporaryDirectory() as directory:
            output_root = Path(directory)
            tables_dir = output_root / "tables"
            tables_dir.mkdir()
            (tables_dir / "conversion.csv").write_text(
                "pair_id,image_path,status,error\n"
                "p1,/Users/example/private/image.nii.gz,SUCCESS,\n",
                encoding="utf-8",
            )
            specs = [
                {
                    "input": "conversion.csv",
                    "output": "conversion_public.csv",
                    "path_columns": ["image_path", "error"],
                    "columns": ["pair_id", "status", "error"],
                }
            ]

            manifest = write_external_public_tables(output_root, specs=specs)

            public_text = (
                output_root / "public_tables" / "conversion_public.csv"
            ).read_text(encoding="utf-8")
            self.assertNotIn("/Users/example", public_text)
            self.assertNotIn("image_path", public_text)
            self.assertEqual(manifest[0]["row_count"], 1)


if __name__ == "__main__":
    unittest.main()
