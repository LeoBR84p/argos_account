from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import outcome_reader as ordr


class TestOutcomeReader(unittest.TestCase):
    def test_sorted_models_by_source_file(self):
        models = [
            ordr.ModelSpec("z", "_z.py"),
            ordr.ModelSpec("a", "_a.py"),
            ordr.ModelSpec("m", "_m.py"),
        ]
        out = ordr._sorted_models_by_source_file(models)
        self.assertEqual([m.source_file for m in out], ["_a.py", "_m.py", "_z.py"])

    def test_find_latest_model_output_prefers_newest_mtime(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            csv_path = out_dir / "knn.csv"
            parquet_path = out_dir / "knn.parquet"

            csv_path.write_text("id;no_doc;atipico\n1;D1;1\n", encoding="utf-8")
            parquet_path.write_text("dummy", encoding="utf-8")

            base_ts = parquet_path.stat().st_mtime
            os.utime(parquet_path, (base_ts, base_ts))
            os.utime(csv_path, (base_ts + 10, base_ts + 10))

            with patch("outcome_reader.OUTPUT_DIR", out_dir):
                latest = ordr._find_latest_model_output("knn")

            self.assertEqual(latest.name, "knn.csv")

    def test_load_output_rows_and_no_doc_counts_filters_atipico_column(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "model.csv"
            csv_path.write_text(
                "id;no_doc;atipico\n"
                "1;DOC1;1\n"
                "2;DOC1;0\n"
                "3;DOC2;1\n",
                encoding="utf-8",
            )

            rows, counts, _ids = ordr._load_output_rows_and_no_doc_counts(csv_path)

            self.assertEqual(rows, 2)
            self.assertEqual(int(counts.loc["DOC1"]), 1)
            self.assertEqual(int(counts.loc["DOC2"]), 1)

    def test_load_score_baseline_counts_total_and_docs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            score_path = Path(tmpdir) / "painel_score.parquet"
            pd.DataFrame(
                {
                    "id": ["1", "2", "3"],
                    "emp": ["E1", "E1", "E2"],
                    "no_doc": ["D1", "D1", "D2"],
                    "data_lancto": ["01/01/2026", "02/01/2026", "03/01/2026"],
                }
            ).to_parquet(score_path, index=False)

            with patch("outcome_reader.SCORE_PATH", score_path):
                total_rows, counts, _score_df = ordr._load_score_baseline()

            self.assertEqual(total_rows, 3)
            self.assertEqual(int(counts.loc["D1"]), 2)
            self.assertEqual(int(counts.loc["D2"]), 1)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
