import csv
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from audit_utils import classify_dicom_dataset, import_audit_rows, write_csv


class MiniDataset:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class AuditUtilsTests(unittest.TestCase):
    def test_write_csv_preserves_requested_columns_and_missing_values(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "nested" / "table.csv"
            rows = [{"a": "x"}, {"b": "y"}]

            write_csv(out, rows, ["a", "b"])

            with out.open(newline="", encoding="utf-8") as handle:
                parsed = list(csv.DictReader(handle))
        self.assertEqual(parsed, [{"a": "x", "b": ""}, {"a": "", "b": "y"}])

    def test_import_audit_rows_reports_builtin_module_as_installed(self):
        rows = import_audit_rows([("json", "json", "json")])

        self.assertEqual(rows[0]["package"], "json")
        self.assertEqual(rows[0]["installed"], "YES")
        self.assertEqual(rows[0]["import_name"], "json")

    def test_classify_dicom_dataset_uses_modality_first(self):
        self.assertEqual(classify_dicom_dataset(MiniDataset(Modality="CT")), "CT")
        self.assertEqual(classify_dicom_dataset(MiniDataset(Modality="SEG")), "SEG")
        self.assertEqual(classify_dicom_dataset(MiniDataset(Modality="MR")), "OTHER")


if __name__ == "__main__":
    unittest.main()
