from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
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

    def test_find_latest_model_output_prefers_parquet_even_if_csv_is_newer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            csv_path = out_dir / "knn.csv"
            parquet_path = out_dir / "knn.parquet"

            csv_path.write_text("id;emp;no_doc;atipico\n1;E1;D1;1\n", encoding="utf-8")
            parquet_path.write_text("dummy", encoding="utf-8")

            base_ts = parquet_path.stat().st_mtime
            os.utime(parquet_path, (base_ts, base_ts))
            os.utime(csv_path, (base_ts + 10, base_ts + 10))

            with patch("outcome_reader.OUTPUT_DIR", out_dir):
                self.assertEqual(ordr._find_latest_model_output("knn").name, "knn.parquet")
                parquet_path.unlink()
                self.assertEqual(ordr._find_latest_model_output("knn").name, "knn.csv")
                csv_path.unlink()
                with self.assertRaises(FileNotFoundError):
                    ordr._find_latest_model_output("knn")

    def test_load_output_rows_and_no_doc_counts_filters_atipico_column(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "model.csv"
            csv_path.write_text(
                "id;emp;no_doc;atipico\n"
                "1;E1;DOC1;1\n"
                "2;E1;DOC1;0\n"
                "3;E1;DOC2;1\n",
                encoding="utf-8",
            )

            rows, counts, _ids = ordr._load_output_rows_and_no_doc_counts(csv_path)

            self.assertEqual(rows, 2)
            self.assertEqual(int(counts.loc[("E1", "DOC1")]), 1)
            self.assertEqual(int(counts.loc[("E1", "DOC2")]), 1)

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
            self.assertEqual(int(counts.loc[("E1", "D1")]), 2)
            self.assertEqual(int(counts.loc[("E2", "D2")]), 1)

    def test_same_no_doc_in_two_companies_are_distinct_documents(self):
        """Chave do documento = (emp, no_doc): D1 da E1 e D1 da E2 nao se somam."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            score_path = tmp / "painel_score.parquet"
            pd.DataFrame(
                {"id": ["1", "2", "3"], "emp": ["E1", "E1", "E2"], "no_doc": ["D1", "D1", "D1"], "data_lancto": pd.to_datetime(["2026-01-01"] * 3)}
            ).to_parquet(score_path, index=False)
            out_path = tmp / "m.parquet"
            # O modelo marca as duas linhas da E1 (documento completo) e nada da E2.
            pd.DataFrame({"id": ["1", "2", "3"], "emp": ["E1", "E1", "E2"], "no_doc": ["D1", "D1", "D1"], "atipico": [1, 1, 0]}).to_parquet(out_path, index=False)
            with patch("outcome_reader.SCORE_PATH", score_path):
                _total, base, _df = ordr._load_score_baseline()
            _rows, counts, _ids = ordr._load_output_rows_and_no_doc_counts(out_path)
        fully = counts.reindex(base.index, fill_value=0).eq(base)
        self.assertEqual(list(fully[fully].index), [("E1", "D1")])

    def test_csv_output_with_nullable_int_no_doc_matches_baseline(self):
        """no_doc Int64 com nulo: o CSV relido virava 100.0/200.0 e nenhum documento casava com o score."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            score = pd.DataFrame(
                {
                    "id": pd.array([1, 2, 3, 4], dtype="Int64"),
                    "emp": ["E1"] * 4,
                    "no_doc": pd.array([100, 100, 200, None], dtype="Int64"),
                    "data_lancto": pd.to_datetime(["2026-04-01"] * 4),
                }
            )
            score_path = tmp / "painel_score.parquet"
            score.to_parquet(score_path)
            csv_path = tmp / "isoforest.csv"
            out = score.copy()
            out["atipico"] = 1
            out["no_doc"] = out["no_doc"].astype("float64")  # como o pandas relia o CSV antes
            out.to_csv(csv_path, sep=";", index=False)
            with patch("outcome_reader.SCORE_PATH", score_path):
                _total, base, _df = ordr._load_score_baseline()
            _rows, counts, _ids = ordr._load_output_rows_and_no_doc_counts(csv_path)
        self.assertEqual(sorted(base.index), [("E1", "100"), ("E1", "200")])
        fully = counts.reindex(base.index, fill_value=0).eq(base)
        self.assertEqual(sorted(fully[fully].index), [("E1", "100"), ("E1", "200")])

    def test_output_without_emp_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "m.csv"
            path.write_text("id;no_doc;atipico\n1;D1;1\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                ordr._load_output_rows_and_no_doc_counts(path)
        self.assertIn("emp", str(ctx.exception))

    def test_export_csv_writes_score_r_pct_with_dot_decimal(self):
        score_df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "emp": ["E1", "E1", "E2"],
                "no_doc": ["D1", "D2", "D1"],
                "data_lancto": pd.to_datetime(["2026-04-01", "2026-04-02", "2026-04-03"]),
            }
        )
        idx = pd.MultiIndex.from_tuples([("E1", "D1"), ("E1", "D2"), ("E2", "D1")], names=["emp", "no_doc"])
        coverage = pd.Series([15, 15, 3], index=idx, dtype="int16")
        score_r = {("E1", "D1"): 0.1875, ("E1", "D2"): 0.0025, ("E2", "D1"): 0.2}
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("outcome_reader.OUTPUT_DIR", Path(tmpdir)):
                path, n_docs = ordr._export_analyze_ia_csv(score_df, coverage, score_r, min_models=14)
            text = path.read_text(encoding="utf-8")
        self.assertEqual(n_docs, 2)
        self.assertEqual(
            text.splitlines(),
            ["emp;no_doc;data_lancto;score_r_pct", "E1;D1;01/04/2026;18.75", "E1;D2;02/04/2026;0.25"],
        )


class TestNormalizeTextSeries(unittest.TestCase):
    def test_strips_whitespace(self):
        s = pd.Series(["  hello  ", "world   ", "  "])
        result = ordr._normalize_text_series(s)
        self.assertEqual(result.tolist(), ["hello", "world", ""])

    def test_converts_non_string(self):
        s = pd.Series([1, 2, None])
        result = ordr._normalize_text_series(s)
        self.assertIsInstance(result.iloc[0], str)


class TestCanonicalDocSeries(unittest.TestCase):
    def test_matches_scalar_function(self):
        values = ["12345.0", "98765.00", "12345", "ABC-123", "  77 ", "", None, "-5.0", "+3", "1.5", 42, 7.0]
        series = pd.Series(values, dtype=object)
        expected = [ordr._canonical_doc_number(v) for v in values]
        got = ordr._canonical_doc_series(series).tolist()
        self.assertEqual(got, expected)

    def test_nan_no_doc_excluded_from_counts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.parquet"
            pd.DataFrame({"id": ["1", "2", "3"], "emp": ["E1"] * 3, "no_doc": ["DOC1", None, "DOC2"], "atipico": [1, 1, 1]}).to_parquet(path, index=False)
            rows, counts, _ids = ordr._load_output_rows_and_no_doc_counts(path)
        self.assertEqual(rows, 3)
        self.assertEqual(sorted(counts.index.tolist()), [("E1", "DOC1"), ("E1", "DOC2")])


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
                "emp": ["E1", "E1", "E1"],
                "no_doc": ["DOC1", "DOC1", "DOC2"],
                "atipico": [1, 0, 1],
            })
            df.to_parquet(path, index=False)
            rows, counts, ids = ordr._load_output_rows_and_no_doc_counts(path)
        self.assertEqual(rows, 2)
        self.assertIn(("E1", "DOC1"), counts.index)
        self.assertEqual(ids.tolist(), ["1", "3"])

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
        self.assertEqual(result["m1"], 1.0)

    def test_wi_uses_intersection_with_consensus(self):
        # m1 alerta d1,d2,d3; consenso (>=2) apenas em d1,d2 -> w1 = 2/3.
        # m2 alerta d4 sozinho (fora do consenso) -> w2 = 0 (a razao antiga daria min(1, pct_k2/taxa) > 0).
        models = [ordr.ModelSpec("m1", "_m1.py"), ordr.ModelSpec("m2", "_m2.py"), ordr.ModelSpec("m3", "_m3.py")]
        idx = ["d1", "d2", "d3", "d4", "d5"]
        fa = {
            "m1": pd.Series([True, True, True, False, False], index=idx),
            "m2": pd.Series([False, False, False, True, False], index=idx),
            "m3": pd.Series([True, True, False, False, False], index=idx),
        }
        cov = sum(s.astype(int) for s in fa.values())
        result = ordr._compute_model_wi_scores(models=models, fully_atypical_by_model=fa, coverage_by_model=cov, total_unique_no_doc=5)
        self.assertAlmostEqual(result["m1"], 2 / 3)
        self.assertEqual(result["m2"], 0.0)
        self.assertEqual(result["m3"], 1.0)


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
        self.assertAlmostEqual(result["d1"], 0.25 * (1 - 0.5))
        self.assertEqual(result["d2"], 0.0)

    @staticmethod
    def _score_r_reference_loop(model_wi, fully_atypical_by_model, phi):
        # Implementacao anterior (laco por doc x modelo), copiada como referencia.
        phi = ordr._clamp01(phi)
        score_r = {}
        if not fully_atypical_by_model:
            return score_r
        doc_index = next(iter(fully_atypical_by_model.values())).index
        for no_doc in doc_index:
            product_p_err = 1.0
            has_voter = False
            for model_name, model_series in fully_atypical_by_model.items():
                if bool(model_series.get(no_doc, False)):
                    has_voter = True
                    wi = ordr._clamp01(model_wi.get(model_name, 0.0))
                    product_p_err *= 1.0 - wi
            if not has_voter:
                score_r[str(no_doc).strip()] = 0.0
                continue
            score_r[str(no_doc).strip()] = ordr._clamp01((1.0 - product_p_err) * phi)
        return score_r

    def test_vectorized_score_r_matches_reference_loop(self):
        import numpy as np

        rng = np.random.default_rng(11)
        docs = [f"D{i}" for i in range(200)]
        models = [f"m{j}" for j in range(6)]
        fa = {m: pd.Series(rng.random(len(docs)) < 0.3, index=docs) for m in models}
        wi = {m: float(v) for m, v in zip(models, [0.0, 0.2, 0.5, 0.9, 1.0, 0.33])}
        got = ordr._compute_score_r_by_no_doc(model_wi=wi, fully_atypical_by_model=fa, phi=0.25)
        ref = self._score_r_reference_loop(wi, fa, 0.25)
        self.assertEqual(set(got), set(ref))
        for key in ref:
            self.assertAlmostEqual(got[key], ref[key], places=12, msg=key)
        # w = 1 em um votante -> R = phi exatamente.
        only_sure = {"m4": pd.Series([True], index=["X"])}
        self.assertAlmostEqual(ordr._compute_score_r_by_no_doc(model_wi={"m4": 1.0}, fully_atypical_by_model=only_sure, phi=0.25)["X"], 0.25)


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


class TestEnsembleEligibility(unittest.TestCase):
    def _write_meta(self, artifacts_dir: Path, name: str, payload) -> None:
        text = payload if isinstance(payload, str) else json.dumps(payload)
        (artifacts_dir / f"{name}_meta.json").write_text(text, encoding="utf-8")

    def test_filter_excludes_only_explicit_false_and_prints_warning(self):
        models = [ordr.ModelSpec("gmm", "_gmm.py"), ordr.ModelSpec("mcd", "_mcd.py"), ordr.ModelSpec("iqr", "_iqr.py"), ordr.ModelSpec("knn", "_knn.py")]
        with tempfile.TemporaryDirectory() as tmpdir:
            art = Path(tmpdir)
            self._write_meta(art, "gmm", {"ensemble_eligible": False, "ensemble_note": "BIC escolheu k=1"})
            self._write_meta(art, "mcd", {"ensemble_eligible": True})
            self._write_meta(art, "knn", "{nao e json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                eligible, excluded = ordr._filter_ensemble_eligible(models, art)
        self.assertEqual([m.model_name for m in eligible], ["mcd", "iqr", "knn"])
        self.assertEqual(excluded, ["gmm"])
        out = buf.getvalue()
        self.assertIn("AVISO: modelo 'gmm' excluido da votacao", out)
        self.assertIn("BIC escolheu k=1", out)
        self.assertIn("meta ilegivel", out)

    def test_resolve_min_models_keeps_k_when_enough_models(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(ordr._resolve_min_models(3, 14, label="--k"), 3)
        self.assertEqual(buf.getvalue(), "")

    def test_resolve_min_models_uses_min_and_warns(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(ordr._resolve_min_models(14, 13, label="--k"), 13)
            self.assertEqual(ordr._resolve_min_models(14, 0, label="--k"), 1)
        out = buf.getvalue()
        self.assertIn("AVISO: apenas 13 modelo(s) elegivel(is)", out)
        self.assertIn("max(1, min(14, 13)) = 13", out)

    def _run_main(self, k: int, artifacts_dir: Path) -> tuple[list[str], MagicMock, str]:
        total_rows, no_doc_total_counts, score_df = TestMainOutcomeReader()._base_inputs()
        models = [ordr.ModelSpec("m1", "_a.py"), ordr.ModelSpec("m2", "_b.py"), ordr.ModelSpec("gmm", "_gmm.py")]
        read_paths: list[str] = []

        def find_output(name: str) -> Path:
            read_paths.append(name)
            return Path(f"{name}.csv")

        def load_rows(_path: Path):
            return 3, pd.Series({"D1": 2, "D2": 1}, dtype="int64"), pd.Series(["1", "2", "3"], dtype="string")

        buf = io.StringIO()
        with (
            patch("outcome_reader.MODEL_ARTIFACTS_DIR", artifacts_dir),
            patch("outcome_reader.ENSEMBLE_MODELS", models),
            patch("outcome_reader._parse_args", return_value=SimpleNamespace(k=k, only_prints=False, phi=0.25)),
            patch("outcome_reader._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)),
            patch("outcome_reader._find_latest_model_output", side_effect=find_output),
            patch("outcome_reader._load_output_rows_and_no_doc_counts", side_effect=load_rows),
            patch("outcome_reader._export_analyze_ia_csv", return_value=(Path("fake.csv"), 2)) as export_mock,
            redirect_stdout(buf),
        ):
            ordr.main()
        return read_paths, export_mock, buf.getvalue()

    def test_main_excludes_ineligible_model_from_votes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            art = Path(tmpdir)
            self._write_meta(art, "gmm", {"ensemble_eligible": False})
            read_paths, export_mock, out = self._run_main(2, art)
        self.assertEqual(read_paths, ["m1", "m2"])
        self.assertEqual(export_mock.call_args.kwargs["min_models"], 2)
        coverage = export_mock.call_args.args[1]
        self.assertEqual(int(coverage.max()), 2)
        self.assertIn("excluido da votacao", out)
        self.assertNotIn("usando k efetivo", out)

    def test_main_reduces_k_when_fewer_eligible_models(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            art = Path(tmpdir)
            self._write_meta(art, "gmm", {"ensemble_eligible": False})
            _read_paths, export_mock, out = self._run_main(3, art)
        self.assertEqual(export_mock.call_args.kwargs["min_models"], 2)
        self.assertIn("usando k efetivo = max(1, min(3, 2)) = 2", out)

    def test_resolve_min_models_zero_eligible_message(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            effective = ordr._resolve_min_models(3, 0, label="--k")
        self.assertEqual(effective, 1)
        self.assertIn("usando k efetivo = max(1, min(3, 0)) = 1", buf.getvalue())

    def test_main_tolerates_missing_model_output(self):
        total_rows, no_doc_total_counts, score_df = TestMainOutcomeReader()._base_inputs()
        models = [ordr.ModelSpec("m1", "_a.py"), ordr.ModelSpec("m2", "_b.py")]

        def find_output(name: str) -> Path:
            if name == "m2":
                raise FileNotFoundError("sem output")
            return Path(f"{name}.csv")

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir, (
            patch("outcome_reader.MODEL_ARTIFACTS_DIR", Path(tmpdir))
        ), (
            patch("outcome_reader.ENSEMBLE_MODELS", models)
        ), patch("outcome_reader._parse_args", return_value=SimpleNamespace(k=1, only_prints=False, phi=0.25)), patch(
            "outcome_reader._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)
        ), patch("outcome_reader._find_latest_model_output", side_effect=find_output), patch(
            "outcome_reader._load_output_rows_and_no_doc_counts",
            return_value=(3, pd.Series({"D1": 2, "D2": 1}, dtype="int64"), pd.Series(["1", "2", "3"], dtype="string")),
        ), patch("outcome_reader._export_analyze_ia_csv", return_value=(Path("fake.csv"), 2)) as export_mock, redirect_stdout(buf):
            ordr.main()
        out = buf.getvalue()
        self.assertIn("AVISO: output ausente para m2", out)
        self.assertIn("(ausente)", out)
        coverage = export_mock.call_args.args[1]
        self.assertEqual(int(coverage.max()), 1)
        self.assertIn("NOTA (limitacao conhecida", out)

    def test_main_keeps_model_without_meta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            read_paths, export_mock, out = self._run_main(3, Path(tmpdir))
        self.assertEqual(read_paths, ["m1", "m2", "gmm"])
        self.assertEqual(export_mock.call_args.kwargs["min_models"], 3)
        self.assertNotIn("AVISO", out)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
