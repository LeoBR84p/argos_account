import sys
import tempfile
import unittest
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_ia


class TestAnalyzeIA(unittest.TestCase):
    def test_resolve_output_paths_without_timestamp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            old_out = analyze_ia.ANALYZE_OUTPUT_DIR
            try:
                analyze_ia.ANALYZE_OUTPUT_DIR = tmp
                html, csv, parquet = analyze_ia._resolve_output_paths(Path("analyze_ia_202510-202512.csv"), None)
            finally:
                analyze_ia.ANALYZE_OUTPUT_DIR = old_out

        self.assertEqual(html.name, "analyze_ia_report_202510-202512.html")
        self.assertEqual(csv.name, "analyze_ia_report_202510-202512.csv")
        self.assertEqual(parquet.name, "analyze_ia_report_202510-202512.parquet")

    def test_resolve_input_csv_path_defaults_to_output_latest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            older = tmp / "analyze_ia_202401-202403.csv"
            newer = tmp / "analyze_ia_202510-202512.csv"
            older.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
            newer.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
            os.utime(older, (1, 1))
            os.utime(newer, (2, 2))

            old_output_dir = analyze_ia.OUTPUT_DIR
            try:
                analyze_ia.OUTPUT_DIR = tmp
                got = analyze_ia._resolve_input_csv_path(None)
            finally:
                analyze_ia.OUTPUT_DIR = old_output_dir

        self.assertEqual(got, newer)

    def test_make_input_parquet_path_uses_output_dir(self):
        old_output_dir = analyze_ia.OUTPUT_DIR
        try:
            analyze_ia.OUTPUT_DIR = Path("custom_output")
            got = analyze_ia._make_input_parquet_path(Path("analyze_ia_202510-202512.csv"), None)
        finally:
            analyze_ia.OUTPUT_DIR = old_output_dir

        self.assertEqual(got, Path("custom_output") / "analise_202510-202512.parquet")


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
