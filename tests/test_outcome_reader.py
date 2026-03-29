from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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


class TestNormalizeTextSeries(unittest.TestCase):
    def test_strips_whitespace(self):
        s = pd.Series(["  hello  ", "world   ", "  "])
        result = ordr._normalize_text_series(s)
        self.assertEqual(result.tolist(), ["hello", "world", ""])

    def test_converts_non_string(self):
        s = pd.Series([1, 2, None])
        result = ordr._normalize_text_series(s)
        self.assertIsInstance(result.iloc[0], str)


class TestCanonicalDocNumber(unittest.TestCase):
    def test_none_returns_empty(self):
        self.assertEqual(ordr._canonical_doc_number(None), "")

    def test_empty_string_returns_empty(self):
        self.assertEqual(ordr._canonical_doc_number(""), "")
        self.assertEqual(ordr._canonical_doc_number("   "), "")

    def test_float_string_truncated(self):
        self.assertEqual(ordr._canonical_doc_number("12345.0"), "12345")
        self.assertEqual(ordr._canonical_doc_number("98765.00"), "98765")

    def test_plain_integer_string_unchanged(self):
        self.assertEqual(ordr._canonical_doc_number("12345"), "12345")

    def test_mixed_string_unchanged(self):
        self.assertEqual(ordr._canonical_doc_number("ABC-123"), "ABC-123")


class TestLoadOutputRowsParquet(unittest.TestCase):
    def test_parquet_file_filtered(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.parquet"
            df = pd.DataFrame({
                "id": ["1", "2", "3"],
                "no_doc": ["DOC1", "DOC1", "DOC2"],
                "atipico": [1, 0, 1],
            })
            df.to_parquet(path, index=False)
            rows, counts, ids = ordr._load_output_rows_and_no_doc_counts(path)
        self.assertEqual(rows, 2)
        self.assertIn("DOC1", counts.index)

    def test_empty_csv_returns_zeros(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.csv"
            path.write_text("", encoding="utf-8")
            rows, counts, ids = ordr._load_output_rows_and_no_doc_counts(path)
        self.assertEqual(rows, 0)
        self.assertEqual(len(counts), 0)

    def test_unsupported_format_raises(self):
        with self.assertRaises(ValueError):
            ordr._load_output_rows_and_no_doc_counts(Path("file.txt"))


class TestBuildPeriodTag(unittest.TestCase):
    def test_returns_period_tag(self):
        df = pd.DataFrame({
            "data_lancto": pd.to_datetime(["2026-01-15", "2026-03-20"]),
        })
        tag = ordr._build_period_tag(df)
        self.assertEqual(tag, "202601-202603")

    def test_empty_dates_returns_sem_periodo(self):
        df = pd.DataFrame({"data_lancto": pd.Series([pd.NaT], dtype="datetime64[ns]")})
        tag = ordr._build_period_tag(df)
        self.assertEqual(tag, "sem_periodo")


class TestClamp01OutcomeReader(unittest.TestCase):
    def test_clamp_below_zero(self):
        self.assertEqual(ordr._clamp01(-5.0), 0.0)

    def test_clamp_above_one(self):
        self.assertEqual(ordr._clamp01(5.0), 1.0)

    def test_clamp_in_range(self):
        self.assertAlmostEqual(ordr._clamp01(0.5), 0.5)


class TestComputeModelWiScores(unittest.TestCase):
    def test_zero_total_returns_all_zeros(self):
        models = [ordr.ModelSpec("m1", "_m1.py")]
        fa = {"m1": pd.Series([True, False], index=["d1", "d2"])}
        cov = pd.Series([1, 0], index=["d1", "d2"])
        result = ordr._compute_model_wi_scores(
            models=models, fully_atypical_by_model=fa, coverage_by_model=cov, total_unique_no_doc=0
        )
        self.assertEqual(result["m1"], 0.0)

    def test_basic_wi_computation(self):
        models = [ordr.ModelSpec("m1", "_m1.py")]
        fa = {"m1": pd.Series([True, True], index=["d1", "d2"])}
        cov = pd.Series([2, 2], index=["d1", "d2"])
        result = ordr._compute_model_wi_scores(
            models=models, fully_atypical_by_model=fa, coverage_by_model=cov, total_unique_no_doc=2
        )
        self.assertIn("m1", result)
        self.assertGreaterEqual(result["m1"], 0.0)
        self.assertLessEqual(result["m1"], 1.0)


class TestComputeScoreRByNoDoc(unittest.TestCase):
    def test_returns_empty_when_no_models(self):
        result = ordr._compute_score_r_by_no_doc(
            model_wi={}, fully_atypical_by_model={}, phi=0.25
        )
        self.assertEqual(result, {})

    def test_non_atypical_gets_zero(self):
        fa = {"m1": pd.Series([False, False], index=["d1", "d2"])}
        wi = {"m1": 0.8}
        result = ordr._compute_score_r_by_no_doc(model_wi=wi, fully_atypical_by_model=fa, phi=0.25)
        self.assertEqual(result.get("d1", 0.0), 0.0)

    def test_atypical_gets_positive_score(self):
        fa = {"m1": pd.Series([True, False], index=["d1", "d2"])}
        wi = {"m1": 0.5}
        result = ordr._compute_score_r_by_no_doc(model_wi=wi, fully_atypical_by_model=fa, phi=0.25)
        self.assertGreater(result.get("d1", 0.0), 0.0)


class TestParseArgsOutcomeReader(unittest.TestCase):
    def test_defaults(self):
        with patch("sys.argv", ["outcome_reader.py"]):
            args = ordr._parse_args()
        self.assertEqual(args.k, ordr.MIN_MODELS_FOR_ANALYZE_IA)
        self.assertFalse(args.only_prints)

    def test_custom_k(self):
        with patch("sys.argv", ["outcome_reader.py", "--k", "5"]):
            args = ordr._parse_args()
        self.assertEqual(args.k, 5)

    def test_only_prints_flag(self):
        with patch("sys.argv", ["outcome_reader.py", "--only-prints"]):
            args = ordr._parse_args()
        self.assertTrue(args.only_prints)


class TestMainOutcomeReader(unittest.TestCase):
    def _base_inputs(self):
        score_df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "emp": ["E1", "E1", "E2"],
                "no_doc": ["D1", "D1", "D2"],
                "data_lancto": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            }
        )
        no_doc_total_counts = pd.Series({"D1": 2, "D2": 1}, dtype="int64")
        return 3, no_doc_total_counts, score_df

    def test_main_only_prints_path(self):
        total_rows, no_doc_total_counts, score_df = self._base_inputs()
        models = [
            ordr.ModelSpec("m1", "_a.py"),
            ordr.ModelSpec("m2", "_b.py"),
        ]

        def load_rows(_path: Path):
            counts = pd.Series({"D1": 2, "D2": 1}, dtype="int64")
            return 3, counts, pd.Series(["1", "2", "3"], dtype="string")

        with (
            patch("outcome_reader.ENSEMBLE_MODELS", models),
            patch("outcome_reader._sorted_models_by_source_file", return_value=models),
            patch("outcome_reader._parse_args", return_value=SimpleNamespace(k=1, only_prints=True, phi=0.25)),
            patch("outcome_reader._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)),
            patch("outcome_reader._find_latest_model_output", side_effect=[Path("m1.csv"), Path("m2.csv")]),
            patch("outcome_reader._load_output_rows_and_no_doc_counts", side_effect=load_rows),
            patch("outcome_reader._compute_model_wi_scores", return_value={"m1": 0.5, "m2": 0.5}),
            patch("outcome_reader._compute_score_r_by_no_doc", return_value={"D1": 0.6, "D2": 0.4}),
            patch("outcome_reader._export_analyze_ia_csv") as export_mock,
        ):
            ordr.main()

        export_mock.assert_not_called()

    def test_main_export_path(self):
        total_rows, no_doc_total_counts, score_df = self._base_inputs()
        models = [
            ordr.ModelSpec("m1", "_a.py"),
            ordr.ModelSpec("m2", "_b.py"),
        ]

        def load_rows(_path: Path):
            counts = pd.Series({"D1": 2, "D2": 1}, dtype="int64")
            return 3, counts, pd.Series(["1", "2", "3"], dtype="string")

        with (
            patch("outcome_reader.ENSEMBLE_MODELS", models),
            patch("outcome_reader._sorted_models_by_source_file", return_value=models),
            patch("outcome_reader._parse_args", return_value=SimpleNamespace(k=1, only_prints=False, phi=0.25)),
            patch("outcome_reader._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)),
            patch("outcome_reader._find_latest_model_output", side_effect=[Path("m1.csv"), Path("m2.csv")]),
            patch("outcome_reader._load_output_rows_and_no_doc_counts", side_effect=load_rows),
            patch("outcome_reader._compute_model_wi_scores", return_value={"m1": 0.5, "m2": 0.5}),
            patch("outcome_reader._compute_score_r_by_no_doc", return_value={"D1": 0.6, "D2": 0.4}),
            patch("outcome_reader._export_analyze_ia_csv", return_value=(Path("fake.csv"), 2)) as export_mock,
        ):
            ordr.main()

        export_mock.assert_called_once()
