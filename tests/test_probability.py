from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import probability


class TestClamp01(unittest.TestCase):
    def test_value_inside_range_unchanged(self):
        self.assertAlmostEqual(probability._clamp01(0.5), 0.5)

    def test_value_below_zero_clamped_to_zero(self):
        self.assertEqual(probability._clamp01(-99.0), 0.0)

    def test_value_above_one_clamped_to_one(self):
        self.assertEqual(probability._clamp01(99.0), 1.0)

    def test_boundaries_exact(self):
        self.assertEqual(probability._clamp01(0.0), 0.0)
        self.assertEqual(probability._clamp01(1.0), 1.0)


class TestComputeKForConfidence(unittest.TestCase):
    def test_single_high_wi_score_returns_k1(self):
        # wi=1.0 → product(1-1.0)=0.0 < threshold imediatamente
        k = probability._compute_k_for_confidence([1.0], 0.01)
        self.assertEqual(k, 1)

    def test_all_zero_wi_scores_is_unreachable(self):
        # wi=0.0 → product nunca cai abaixo do threshold: nenhum k atinge a meta.
        self.assertIsNone(probability._compute_k_for_confidence([0.0] * 5, 0.01))

    def test_sorted_descending_uses_best_models_first(self):
        # desc = [0.99, 0.5]: k=1 -> 0.01 (nao < 0.01); k=2 -> 0.005 < 0.01.
        self.assertEqual(probability._compute_k_for_confidence([0.5, 0.99], 0.01), 2)
        # meta mais frouxa: o melhor modelo sozinho basta.
        self.assertEqual(probability._compute_k_for_confidence([0.5, 0.99], 0.02), 1)

    def test_empty_scores_is_unreachable(self):
        self.assertIsNone(probability._compute_k_for_confidence([], 0.01))

    def test_threshold_99_percent_unreachable_returns_none(self):
        # 0.5^3 = 0.125 >= 0.01: antes devolvia 3 (um k que NAO atinge 99%).
        self.assertIsNone(probability._compute_k_for_confidence([0.5, 0.5, 0.5], 0.01))
        self.assertEqual(probability._fmt_k(None), "inatingivel")
        self.assertEqual(probability._fmt_k(3), "3 modelo(s)")

    def test_result_deterministic(self):
        scores = [0.8, 0.7, 0.6]
        k1 = probability._compute_k_for_confidence(scores, 0.01)
        k2 = probability._compute_k_for_confidence(scores, 0.01)
        self.assertEqual(k1, k2)


class TestComputeDynamicBlindK(unittest.TestCase):
    def test_zero_p_err_returns_min_voters(self):
        k = probability._compute_dynamic_blind_k(0.0, 0.25, 0.01, 5)
        self.assertEqual(k, 5)

    def test_p_err_one_returns_min_voters(self):
        k = probability._compute_dynamic_blind_k(1.0, 0.25, 0.01, 5)
        self.assertEqual(k, 5)

    def test_result_at_least_min_voters(self):
        k = probability._compute_dynamic_blind_k(0.3, 0.25, 0.01, 5)
        self.assertGreaterEqual(k, 5)

    def test_higher_p_err_needs_more_voters(self):
        k_low = probability._compute_dynamic_blind_k(0.1, 0.25, 0.01, 1)
        k_high = probability._compute_dynamic_blind_k(0.5, 0.25, 0.01, 1)
        # maior p_err → mais votantes necessários
        self.assertGreaterEqual(k_high, k_low)

    def test_stricter_target_needs_more_voters(self):
        k_lax = probability._compute_dynamic_blind_k(0.3, 0.25, 0.01, 1)
        k_strict = probability._compute_dynamic_blind_k(0.3, 0.25, 0.0001, 1)
        self.assertGreaterEqual(k_strict, k_lax)

    def test_min_voters_floor_respected(self):
        k = probability._compute_dynamic_blind_k(0.001, 0.25, 0.01, 10)
        self.assertGreaterEqual(k, 10)

    def test_result_is_integer_and_finite(self):
        k = probability._compute_dynamic_blind_k(0.3, 0.25, 0.01, 3)
        self.assertIsInstance(k, int)
        self.assertTrue(math.isfinite(k))

    def test_zero_target_error_returns_min_voters(self):
        # target_error=0.0 → numerator = 0.0/phi = 0.0 ≤ 0.0 → return min_voters
        k = probability._compute_dynamic_blind_k(0.5, 0.25, 0.0, 3)
        self.assertEqual(k, 3)

    def test_negative_target_error_returns_min_voters(self):
        # target_error negative → numerator ≤ 0.0 → return min_voters
        k = probability._compute_dynamic_blind_k(0.5, 0.25, -0.01, 3)
        self.assertEqual(k, 3)

    def test_infinite_target_error_returns_min_voters(self):
        # raw_k nao finito deve cair no fallback seguro.
        k = probability._compute_dynamic_blind_k(0.5, 0.25, float("inf"), 4)
        self.assertEqual(k, 4)


class TestPrintTable(unittest.TestCase):
    def test_print_table_layout(self):
        rows = [{"modelo": "iqr", "score": "90.00%"}]
        cols = {"modelo": 10, "score": 8}
        buf = io.StringIO()
        with redirect_stdout(buf):
            probability._print_table(rows, cols)
        lines = buf.getvalue().splitlines()
        self.assertEqual(lines[0], "+------------+----------+")
        self.assertIn("|   modelo   |  score   |", lines[1])
        self.assertEqual(lines[3], "| iqr        |   90.00% |")
        self.assertEqual(lines[-1], lines[0])

    def test_empty_rows_prints_only_header(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            probability._print_table([], {"modelo": 10})
        self.assertEqual(len(buf.getvalue().splitlines()), 4)


class TestLoadConfigContamination(unittest.TestCase):
    """Valores vem do import de config.py (nao mais do config.json obsoleto)."""

    def test_returns_dict_with_all_ensemble_models(self):
        fake_module = SimpleNamespace(ISOFOR_CONTAMINATION=0.05, LOF_CONTAMINATION=0.03, ECOD_CONTAMINATION=0.02)
        result = probability._load_config_contamination(fake_module)
        self.assertIsInstance(result, dict)
        self.assertIn("isoforest", result)
        self.assertEqual(result["isoforest"], 0.05)
        self.assertEqual(result["lof"], 0.03)
        for spec in probability.ENSEMBLE_MODELS:
            self.assertIn(spec.model_name, result)

    def test_returns_none_for_missing_contamination_constant(self):
        fake_module = SimpleNamespace(OTHER=0.5)
        result = probability._load_config_contamination(fake_module)
        self.assertIsNone(result.get("isoforest"))

    def test_config_model_key_none_yields_none(self):
        """Models mapped to None in _CONFIG_MODEL_KEY should return None."""
        result = probability._load_config_contamination()
        self.assertIsNone(result.get("iqr"))
        self.assertIsNone(result.get("autoencoder"))
        self.assertIsNone(result.get("tcnautoencoder"))

    def test_default_reads_real_config_module(self):
        import config as project_config

        result = probability._load_config_contamination()
        self.assertEqual(result["isoforest"], float(project_config.ISOFOR_CONTAMINATION))
        self.assertEqual(result["lof"], float(project_config.LOF_CONTAMINATION))


class TestCheckConfigJsonSync(unittest.TestCase):
    def _write(self, tmp: Path, sha: str | None) -> tuple[Path, Path]:
        cfg = tmp / "config.py"
        cfg.write_text("ISOFOR_CONTAMINATION = 0.01\n", encoding="utf-8")
        js = tmp / "config.json"
        meta = {"generator": "test"}
        if sha is not None:
            meta["config_sha256"] = sha
        js.write_text(json.dumps({"_meta": meta, "models": {}}), encoding="utf-8")
        return cfg, js

    def test_matching_sha_passes(self):
        from convert_config2json import config_sha256

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg, js = self._write(tmp, None)
            js.write_text(json.dumps({"_meta": {"config_sha256": config_sha256(cfg)}, "models": {}}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                result = probability._check_config_json_sync(SimpleNamespace(info=lambda *a, **k: None), cfg, js)
        self.assertIsNone(result)
        self.assertEqual(buf.getvalue(), "")

    def test_mismatching_or_missing_sha_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg, js = self._write(tmp, "0" * 64)
            with self.assertRaises(RuntimeError):
                probability._check_config_json_sync(SimpleNamespace(info=lambda *a, **k: None), cfg, js)
            cfg, js = self._write(tmp, None)
            with self.assertRaises(RuntimeError):
                probability._check_config_json_sync(SimpleNamespace(info=lambda *a, **k: None), cfg, js)

    def test_missing_json_only_warns_with_json_event(self):
        events: list[str] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = tmp / "config.py"
            cfg.write_text("X = 1\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                probability._check_config_json_sync(SimpleNamespace(info=lambda msg, *a, **k: events.append(msg)), cfg, tmp / "config.json")
        self.assertEqual(len(events), 1)
        self.assertIn("config.json ausente", json.loads(events[0])["resultado"])
        self.assertIn("AVISO: config.json ausente", buf.getvalue())

    def test_crlf_config_matches_json_generated_from_lf(self):
        """crlf_check.py: config.py com CRLF e o config.json gerado do LF devem ser aceitos (antes RuntimeError)."""
        from convert_config2json import config_sha256

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg, js = self._write(tmp, None)
            js.write_text(json.dumps({"_meta": {"config_sha256": config_sha256(cfg)}, "models": {}}), encoding="utf-8")
            cfg.write_bytes(cfg.read_bytes().replace(b"\n", b"\r\n"))
            self.assertIsNone(probability._check_config_json_sync(SimpleNamespace(info=lambda *a, **k: None), cfg, js))

    def test_repo_config_json_is_in_sync(self):
        # src/config.json e regenerado por set_contamination/convert_config2json; deve refletir config.py.
        self.assertIsNone(probability._check_config_json_sync(SimpleNamespace(info=lambda *a, **k: None)))


class TestProbabilityMain(unittest.TestCase):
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

    def test_main_only_prints_branch_and_missing_output(self):
        total_rows, no_doc_total_counts, score_df = self._base_inputs()
        models = [
            SimpleNamespace(model_name="m1", source_file="_a.py"),
            SimpleNamespace(model_name="m2", source_file="_b.py"),
        ]

        def find_output(model_name: str):
            if model_name == "m1":
                return Path("m1.csv")
            raise FileNotFoundError("missing")

        def load_rows(_path: Path):
            counts = pd.Series({"D1": 1}, dtype="int64")
            return 2, counts, pd.Series(["1"], dtype="string")

        with (
            patch("probability.ENSEMBLE_MODELS", models),
            patch("probability._sorted_models_by_source_file", return_value=models),
            patch("probability._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)),
            patch("probability._load_config_contamination", return_value={"m1": 0.05, "m2": None}),
            patch("probability._check_config_json_sync"),
            patch("probability._find_latest_model_output", side_effect=find_output),
            patch("probability._load_output_rows_and_no_doc_counts", side_effect=load_rows),
            patch("probability._print_table"),
            patch("probability.pd.DataFrame.to_csv") as to_csv_mock,
            patch(
                "probability.argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(only_prints=True, phi=0.25, min_voters=2),
            ),
        ):
            probability.main()

        to_csv_mock.assert_not_called()

    def test_main_writes_parseable_csv_and_notes(self):
        total_rows, no_doc_total_counts, score_df = self._base_inputs()
        models = [
            SimpleNamespace(model_name="m1", source_file="_a.py"),
            SimpleNamespace(model_name="m2", source_file="_b.py"),
        ]

        def find_output(model_name: str):
            return Path(f"{model_name}.csv")

        def load_rows(_path: Path):
            counts = pd.Series({"D1": 2, "D2": 1}, dtype="int64")
            return 3, counts, pd.Series(["1", "2", "3"], dtype="string")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with (
                patch("probability.OUTPUT_DIR", out_dir),
                patch("probability.ENSEMBLE_MODELS", models),
                patch("probability._sorted_models_by_source_file", return_value=models),
                patch("probability._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)),
                patch("probability._load_config_contamination", return_value={"m1": 0.01, "m2": None}),
                patch("probability._check_config_json_sync"),
                patch("probability._find_latest_model_output", side_effect=find_output),
                patch("probability._load_output_rows_and_no_doc_counts", side_effect=load_rows),
                patch("probability._print_table"),
                patch(
                    "probability.argparse.ArgumentParser.parse_args",
                    return_value=SimpleNamespace(only_prints=False, phi=0.25, min_voters=2),
                ),
            ):
                probability.main()

            out_file = out_dir / "probabilidades.csv"
            self.assertTrue(out_file.exists())
            content = out_file.read_text(encoding="utf-8")
            self.assertIn("modelo;reg_atipicos", content)
            self.assertNotIn("NOTA;", content)
            # CSV parseavel: contamination numerica (NaN para fallback), flag booleana separada.
            df = pd.read_csv(out_file, sep=";")
            self.assertEqual(len(df), 2)
            self.assertEqual(float(df.loc[df["modelo"] == "m1", "contamination"].iloc[0]), 0.01)
            self.assertTrue(math.isnan(float(df.loc[df["modelo"] == "m2", "contamination"].iloc[0])))
            self.assertEqual(df["contamination_from_config"].tolist(), [True, False])
            # Ambos os modelos cobrem todos os docs -> consenso total -> Wi = 1, Peso 0 (definido).
            self.assertEqual(df["wi_score_pct"].tolist(), [100.0, 100.0])
            self.assertEqual(df["peso_em_k_pct"].tolist(), [0.0, 0.0])
            notes = (out_dir / "probabilidades_notas.txt").read_text(encoding="utf-8")
            self.assertIn("P_err_medio", notes)
            self.assertIn("k cego para confianca 99%", notes)
            self.assertIn("independencia", notes)
            self.assertIn("excesso_c_medio_pct", df.columns)
            self.assertNotIn("p_fp_alerta", df.columns)
            self.assertIn("inatingivel", notes)

    def test_main_marks_undefined_weight_when_model_has_no_alerts(self):
        total_rows, no_doc_total_counts, score_df = self._base_inputs()
        models = [
            SimpleNamespace(model_name="m1", source_file="_a.py"),
            SimpleNamespace(model_name="m2", source_file="_b.py"),
        ]

        def load_rows(path: Path):
            if path.name == "m1.csv":
                return 3, pd.Series({"D1": 2, "D2": 1}, dtype="int64"), pd.Series(["1", "2", "3"], dtype="string")
            return 0, pd.Series(dtype="int64"), pd.Series(dtype="string")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with (
                patch("probability.OUTPUT_DIR", out_dir),
                patch("probability.ENSEMBLE_MODELS", models),
                patch("probability._sorted_models_by_source_file", return_value=models),
                patch("probability._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)),
                patch("probability._load_config_contamination", return_value={"m1": 0.01, "m2": 0.01}),
                patch("probability._check_config_json_sync"),
                patch("probability._find_latest_model_output", side_effect=lambda name: Path(f"{name}.csv")),
                patch("probability._load_output_rows_and_no_doc_counts", side_effect=load_rows),
                patch("probability._print_table"),
                patch(
                    "probability.argparse.ArgumentParser.parse_args",
                    return_value=SimpleNamespace(only_prints=False, phi=0.25, min_voters=2),
                ),
            ):
                probability.main()
            df = pd.read_csv(out_dir / "probabilidades.csv", sep=";")
            # m1 sozinho: nenhum doc confirmado por outro modelo -> Wi = 0 (intersecao vazia).
            self.assertEqual(float(df.loc[df["modelo"] == "m1", "wi_score_pct"].iloc[0]), 0.0)
            # m2 sem alertas: peso indefinido (vazio no CSV).
            self.assertTrue(math.isnan(float(df.loc[df["modelo"] == "m2", "wi_score_pct"].iloc[0])))
            # m2 sem alertas: 1-Cmed/taxa indefinido (antes 100%, o limite errado de 1 - C/taxa com taxa -> 0).
            self.assertTrue(math.isnan(float(df.loc[df["modelo"] == "m2", "excesso_c_medio_pct"].iloc[0])))

    def test_c_real_uses_only_configured_contaminations_of_models_with_output(self):
        """synth_prob.py: C_real misturava a taxa observada do iqr (10%) e contava o gmm sem output."""
        total_rows, no_doc_total_counts, score_df = self._base_inputs()
        models = [SimpleNamespace(model_name=m, source_file=f"_{m}.py") for m in ("cfg", "obs", "ausente")]

        def find_output(name: str):
            if name == "ausente":
                raise FileNotFoundError(name)
            return Path(f"{name}.csv")

        def load_rows(path: Path):
            if path.name == "cfg.csv":  # 1 de 3 linhas -> taxa 1/3
                return 1, pd.Series({"D2": 1}, dtype="int64"), pd.Series(["3"], dtype="string")
            return 3, pd.Series({"D1": 2, "D2": 1}, dtype="int64"), pd.Series(["1", "2", "3"], dtype="string")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            buf = io.StringIO()
            with (
                redirect_stdout(buf),
                patch("probability.OUTPUT_DIR", out_dir),
                patch("probability.ENSEMBLE_MODELS", models),
                patch("probability._sorted_models_by_source_file", return_value=models),
                patch("probability._load_score_baseline", return_value=(total_rows, no_doc_total_counts, score_df)),
                patch("probability._load_config_contamination", return_value={"cfg": 0.1, "obs": None, "ausente": 0.5}),
                patch("probability._check_config_json_sync"),
                patch("probability._find_latest_model_output", side_effect=find_output),
                patch("probability._load_output_rows_and_no_doc_counts", side_effect=load_rows),
                patch("probability._print_table"),
                patch(
                    "probability.argparse.ArgumentParser.parse_args",
                    return_value=SimpleNamespace(only_prints=False, phi=0.25, min_voters=2),
                ),
            ):
                probability.main()
            df = pd.read_csv(out_dir / "probabilidades.csv", sep=";").set_index("modelo")
        # C_real = 0.1 (so "cfg"); antes = (0.1 + 1.0 observado + 0.5 sem output) / 3.
        self.assertIn("modelos com output): 10.0000%", buf.getvalue())
        self.assertAlmostEqual(float(df.loc["cfg", "excesso_c_medio_pct"]), round((1 - 0.1 / (1 / 3)) * 100, 4))
        self.assertAlmostEqual(float(df.loc["obs", "excesso_c_medio_pct"]), 90.0)
        self.assertTrue(math.isnan(float(df.loc["ausente", "excesso_c_medio_pct"])))


class TestCReal(unittest.TestCase):
    def test_excludes_observed_rates_and_missing_outputs(self):
        raw = [
            {"contamination": 0.01, "from_config": True, "has_output": True},
            {"contamination": 0.03, "from_config": True, "has_output": True},
            {"contamination": 0.10, "from_config": False, "has_output": True},   # taxa observada (iqr)
            {"contamination": 0.05, "from_config": True, "has_output": False},   # sem output
        ]
        self.assertAlmostEqual(probability._compute_c_real(raw), 0.02)

    def test_none_without_configured_models_with_output(self):
        self.assertIsNone(probability._compute_c_real([{"contamination": 0.1, "from_config": False, "has_output": True}]))
        self.assertIsNone(probability._compute_c_real([]))

    def test_excess_undefined_without_alerts_or_c_real(self):
        self.assertIsNone(probability._excess_over_c_mean(0.02, 0.0))
        self.assertIsNone(probability._excess_over_c_mean(None, 0.05))
        self.assertAlmostEqual(probability._excess_over_c_mean(0.02, 0.04), 0.5)
        self.assertEqual(probability._excess_over_c_mean(0.02, 0.01), 0.0)


class TestProbabilityEnsembleEligibility(unittest.TestCase):
    def _run_main(self, artifacts_dir: Path, out_dir: Path, *, min_voters: int, ensembler_min: int) -> tuple[list[str], str]:
        score_df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "emp": ["E1", "E1", "E2"],
                "no_doc": ["D1", "D1", "D2"],
                "data_lancto": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            }
        )
        no_doc_total_counts = pd.Series({"D1": 2, "D2": 1}, dtype="int64")
        models = [
            SimpleNamespace(model_name="m1", source_file="_a.py"),
            SimpleNamespace(model_name="m2", source_file="_b.py"),
            SimpleNamespace(model_name="gmm", source_file="_gmm.py"),
        ]
        read: list[str] = []

        def find_output(name: str) -> Path:
            read.append(name)
            return Path(f"{name}.csv")

        def load_rows(path: Path):
            if path.name == "m1.csv":
                return 3, pd.Series({"D1": 2, "D2": 1}, dtype="int64"), pd.Series(["1", "2", "3"], dtype="string")
            return 2, pd.Series({"D1": 2}, dtype="int64"), pd.Series(["1", "2"], dtype="string")

        buf = io.StringIO()
        with (
            patch("outcome_reader.MODEL_ARTIFACTS_DIR", artifacts_dir),
            patch("probability.OUTPUT_DIR", out_dir),
            patch("probability.ENSEMBLE_MODELS", models),
            patch("probability.project_config.ENSEMBLER_MIN_MODELS", ensembler_min),
            patch("probability._load_score_baseline", return_value=(3, no_doc_total_counts, score_df)),
            patch("probability._load_config_contamination", return_value={"m1": 0.01, "m2": 0.01, "gmm": 0.01}),
            patch("probability._check_config_json_sync"),
            patch("probability._find_latest_model_output", side_effect=find_output),
            patch("probability._load_output_rows_and_no_doc_counts", side_effect=load_rows),
            patch("probability._print_table"),
            patch(
                "probability.argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(only_prints=False, phi=0.25, min_voters=min_voters),
            ),
            redirect_stdout(buf),
        ):
            probability.main()
        return read, buf.getvalue()

    def test_ineligible_model_excluded_from_statistics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "gmm_meta.json").write_text(json.dumps({"ensemble_eligible": False, "ensemble_note": "k=1"}), encoding="utf-8")
            read, out = self._run_main(tmp, tmp, min_voters=2, ensembler_min=2)
            df = pd.read_csv(tmp / "probabilidades.csv", sep=";")
            notes = (tmp / "probabilidades_notas.txt").read_text(encoding="utf-8")
        self.assertEqual(read, ["m1", "m2"])
        self.assertEqual(df["modelo"].tolist(), ["m1", "m2"])
        self.assertIn("AVISO: modelo 'gmm' excluido da votacao", out)
        self.assertNotIn("usando k efetivo", out)
        self.assertIn("Modelos excluidos da votacao e das estatisticas (ensemble_eligible=false no meta): gmm", notes)
        self.assertIn("min_voters = 2", notes)

    def test_min_voters_and_ensembler_k_reduced_to_eligible_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "gmm_meta.json").write_text(json.dumps({"ensemble_eligible": False}), encoding="utf-8")
            _read, out = self._run_main(tmp, tmp, min_voters=5, ensembler_min=14)
            notes = (tmp / "probabilidades_notas.txt").read_text(encoding="utf-8")
        self.assertIn("menos que --min-voters=5; usando k efetivo = max(1, min(5, 2)) = 2", out)
        self.assertIn("menos que ENSEMBLER_MIN_MODELS=14; usando k efetivo = max(1, min(14, 2)) = 2", out)
        self.assertIn("min_voters = 2", notes)
        self.assertIn("k do ensemble efetivo = min(ENSEMBLER_MIN_MODELS, elegiveis) = 2", notes)

    def test_models_without_meta_stay_eligible(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            read, out = self._run_main(tmp, tmp, min_voters=2, ensembler_min=3)
            df = pd.read_csv(tmp / "probabilidades.csv", sep=";")
        self.assertEqual(read, ["m1", "m2", "gmm"])
        self.assertEqual(len(df), 3)
        self.assertNotIn("excluido da votacao", out)
        self.assertNotIn("usando k efetivo", out)


if __name__ == "__main__":
    from helpers import run_logged_unittest_main
    run_logged_unittest_main()
