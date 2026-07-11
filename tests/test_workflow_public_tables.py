"""Tests for workflow Technical Note public-table sanitization."""

import unittest

import pandas as pd

from scripts.workflow_public_tables import PROJECT_ROOT, publicize_dataframe, sanitize_path_value


class WorkflowPublicTablesTests(unittest.TestCase):
    def test_sanitize_path_value_replaces_local_project_paths(self):
        value = str(
            PROJECT_ROOT
            / "data_raw/RIDER-LUNG-CT/manifest-1719341001457/RIDER Lung CT"
            / "RIDER-1129164940/example/1-1.dcm"
        )

        sanitized = sanitize_path_value(value)

        self.assertEqual(sanitized, "<source_path_redacted>")

    def test_publicize_dataframe_removes_absolute_paths_from_selected_columns(self):
        df = pd.DataFrame(
            {
                "pair_id": ["full_0001"],
                "seg_file": [str(PROJECT_ROOT / "data_raw/RIDER-LUNG-CT/example/1-1.dcm")],
                "status": ["SUCCESS"],
            }
        )

        public = publicize_dataframe(df, path_columns=["seg_file"])
        csv_text = public.to_csv(index=False)

        self.assertNotIn(str(PROJECT_ROOT), csv_text)
        self.assertNotIn("data_raw", csv_text)
        self.assertIn("<source_path_redacted>", csv_text)

    def test_publicize_dataframe_sanitizes_error_messages(self):
        df = pd.DataFrame(
            {
                "pair_id": ["full_0374"],
                "error": [
                    f"Could not read {PROJECT_ROOT / 'data_raw/bad.dcm'}"
                ],
            }
        )

        public = publicize_dataframe(df, path_columns=["error"])

        self.assertNotIn(str(PROJECT_ROOT), public.loc[0, "error"])
        self.assertNotIn("data_raw", public.loc[0, "error"])
        self.assertIn("<source_path_redacted>", public.loc[0, "error"])

    def test_sanitize_path_value_removes_external_absolute_paths_without_fragments(self):
        value = (
            "RuntimeError: /Users/ec2-user/actions-runner/_work/SimpleITK/file.cxx:99 "
            "failed for data_raw/RIDER/file.dcm"
        )

        sanitized = sanitize_path_value(value)

        self.assertNotIn("/Users", sanitized)
        self.assertNotIn("actions-runner", sanitized)
        self.assertNotIn("data_raw", sanitized)
        self.assertIn("<absolute_path_redacted>", sanitized)
        self.assertIn("<source_path_redacted>", sanitized)


if __name__ == "__main__":
    unittest.main()
