import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _iqr as iqr


def _pair(no_conta_5d="12345", area="A", sign="positive", n=10, lower=0.0, upper=5.0, avg=2.0, median=2.0) -> dict:
    return {"no_conta_5d": no_conta_5d, "area_depto": area, "sign": sign, "n": n, "iqr": 1.0,
            "lower_bound": lower, "upper_bound": upper, "avg": avg, "median": median}


def _one_d(no_conta_1d="1", sign="positive", n=10, lower=0.0, upper=50.0, avg=20.0, median=20.0) -> dict:
    return {"no_conta_1d": no_conta_1d, "sign": sign, "n": n, "iqr": 2.0,
            "lower_bound": lower, "upper_bound": upper, "avg": avg, "median": median}


def _panel(values, contas=None, areas=None) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "emp": ["E"] * n,
            "no_doc": ["D"] * n,
            "tipo_doc": ["T"] * n,
            "no_conta_5d": contas or ["12345"] * n,
            "area_depto": areas or ["A"] * n,
            "data_lancto": ["2024-01-01"] * n,
            "mont_mi": values,
        }
    )


class TestIqr(unittest.TestCase):
    def test_validate_required_columns(self):
        """Verifica erro de validacao quando colunas obrigatorias estao ausentes."""
        with self.assertRaises(KeyError):
            iqr._validate_required_columns(pd.DataFrame({"id": [1]}))

    def test_prepare_account_keys(self):
        """Verifica preparacao de chaves de conta e classificacao de sinal positivo/negativo."""
        df = pd.DataFrame({"no_conta_5d": ["12345", "22345", "32345"], "area_depto": [" ADM ", None, ""], "mont_mi": [10.0, -1.0, np.nan]})
        out = iqr._prepare_account_keys(df)
        self.assertIn("no_conta_1d", out.columns)
        self.assertEqual(out.loc[0, "sign"], "positive")
        self.assertEqual(out.loc[1, "sign"], "negative")
        # mont_mi NaN nao tem sinal (nao vira "negative")
        self.assertTrue(pd.isna(out.loc[2, "sign"]))
        # mesma normalizacao de area_depto dos modelos: strip; nulo/vazio -> AUTO
        self.assertEqual(out["area_depto"].tolist(), ["ADM", "AUTO", "AUTO"])

    def test_load_iqr_dictionary(self):
        """Verifica carga do dicionario IQR com estrutura valida sem IO real."""
        payload = {
            "feature": "mont_mi",
            "rows": [_pair(area=" A ")],
            "rows_no_conta_1d": [_one_d()],
        }
        with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
            d5, d1 = iqr._load_iqr_dictionary(Path("x.json"))
        self.assertEqual(len(d5), 1)
        self.assertEqual(len(d1), 1)
        self.assertEqual(d5.loc[0, "area_depto"], "A")
        self.assertEqual(int(d5.loc[0, "n"]), 10)

    def test_load_iqr_dictionary_requires_raw_feature_and_n(self):
        """Contrato: dict_iqr calculado sobre mont_mi BRUTO e com n por grupo."""
        payload = {"feature": "mont_mi_w", "rows": [_pair()], "rows_no_conta_1d": [_one_d()]}
        with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
            with self.assertRaises(ValueError):
                iqr._load_iqr_dictionary(Path("x.json"))
        no_n = {"feature": "mont_mi", "rows": [{k: v for k, v in _pair().items() if k != "n"}], "rows_no_conta_1d": [_one_d()]}
        with patch("models._iqr.open", mock_open(read_data=json.dumps(no_n))):
            with self.assertRaises(KeyError):
                iqr._load_iqr_dictionary(Path("x.json"))

    def test_build_output(self):
        """Verifica deteccao de atipico por limites IQR com fallback global."""
        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E"],
                "no_doc": ["D"],
                "tipo_doc": ["T"],
                "no_conta_5d": ["12345"],
                "no_conta_1d": ["1"],
                "area_depto": ["A"],
                "data_lancto": ["2024-01-01"],
                "mont_mi": [10.0],
                "sign": ["positive"],
            }
        )
        dict_df = pd.DataFrame([_pair()])
        dict_1d = pd.DataFrame([_one_d(upper=5.0)])
        out = iqr._build_output(df, dict_df, dict_1d)
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out.iloc[0]["atipico"]), 1)
        self.assertEqual(out.iloc[0]["iqr_nivel"], iqr.LEVEL_PAIR)

    def test_small_pair_group_uses_1d_fallback(self):
        """Evidencia (audit_scalar/e6_iqr.py): par com n=1 tem IQR 0 e marcava qualquer valor diferente. Com
        n < IQR_MIN_GROUP_N o par e ignorado e vale o nivel no_conta_1d."""
        dict_df = pd.DataFrame([_pair(n=1, lower=500.0, upper=500.0, avg=500.0, median=500.0)])
        dict_1d = pd.DataFrame([_one_d(n=50, lower=0.0, upper=1000.0)])
        df = iqr._prepare_account_keys(_panel([500.01, 499.0, 2000.0]))
        out, counts = iqr._build_output(df, dict_df, dict_1d, return_level_counts=True)
        self.assertEqual(out["id"].tolist(), ["2"])
        self.assertEqual(out["iqr_nivel"].tolist(), [iqr.LEVEL_FALLBACK_1D])
        self.assertEqual(float(out.iloc[0]["upper_bound"]), 1000.0)
        self.assertEqual(counts[iqr.LEVEL_FALLBACK_1D], 3)
        self.assertEqual(counts["fallback_1d_por_n_pequeno"], 3)
        self.assertEqual(counts[iqr.LEVEL_PAIR], 0)
        # limite configurado: IQR_MIN_GROUP_N (config.py)
        with patch("models._iqr.IQR_MIN_GROUP_N", 1):
            out_small, _ = iqr._build_output(df, dict_df, dict_1d, return_level_counts=True)
        self.assertEqual(sorted(out_small["id"].tolist()), ["0", "1", "2"])

    def test_no_match_is_counted_and_never_atypical(self):
        """Sem par nem no_conta_1d com n suficiente (ou mont_mi NaN) -> no_match: sem limites, nunca atipico, contado."""
        dict_df = pd.DataFrame([_pair()])
        dict_1d = pd.DataFrame([_one_d(n=2)])
        df = iqr._prepare_account_keys(_panel([10.0, 1e9, np.nan], contas=["12345", "19999", "12345"]))
        out, counts = iqr._build_output(df, dict_df, dict_1d, return_level_counts=True)
        self.assertEqual(out["id"].tolist(), ["0"])
        self.assertEqual(counts[iqr.LEVEL_PAIR], 1)
        self.assertEqual(counts[iqr.LEVEL_NO_MATCH], 2)
        self.assertEqual(counts[iqr.LEVEL_FALLBACK_1D], 0)

    def test_sign_from_raw_amount_and_area_strip_match_dict(self):
        """Positivo raro em conta devedora usa o grupo positivo do dict (bruto) e area com espacos casa com o dict."""
        dict_df = pd.DataFrame(
            [
                _pair(no_conta_5d="21002", area="ADM", sign="negative", n=2000, lower=-3000.0, upper=0.0),
                _pair(no_conta_5d="21002", area="ADM", sign="positive", n=10, lower=0.0, upper=900.0),
            ]
        )
        dict_1d = pd.DataFrame([_one_d(no_conta_1d="2", sign="negative"), _one_d(no_conta_1d="2", sign="positive")])
        df = iqr._prepare_account_keys(_panel([1e9, -1e9, 100.0], contas=["21002"] * 3, areas=["ADM ", " ADM", "ADM"]))
        out, counts = iqr._build_output(df, dict_df, dict_1d, return_level_counts=True)
        self.assertEqual(sorted(out["id"].tolist()), ["0", "1"])
        self.assertEqual(counts[iqr.LEVEL_PAIR], 3)

    def test_format_brl_number(self):
        """Verifica formatacao BRL de numero e comportamento para NaN."""
        self.assertEqual(iqr._format_brl_number(1234.56), "1.234,56")
        self.assertEqual(iqr._format_brl_number(np.nan), "")


class TestIqrLoadDictionaryErrors(unittest.TestCase):
	def test_raises_when_rows_not_list(self):
		payload = {"rows": "not_a_list", "rows_no_conta_1d": []}
		with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
			with self.assertRaises(ValueError):
				iqr._load_iqr_dictionary(Path("x.json"))

	def test_raises_when_rows_1d_not_list(self):
		payload = {"rows": [], "rows_no_conta_1d": "not_a_list"}
		with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
			with self.assertRaises(ValueError):
				iqr._load_iqr_dictionary(Path("x.json"))

	def test_raises_when_dict_missing_columns(self):
		payload = {
			"rows": [{"no_conta_5d": "12345"}],
			"rows_no_conta_1d": [_one_d()],
		}
		with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
			with self.assertRaises(KeyError):
				iqr._load_iqr_dictionary(Path("x.json"))

	def test_raises_when_dict_1d_missing_columns(self):
		valid_row = _pair()
		payload = {
			"rows": [valid_row],
			"rows_no_conta_1d": [{"no_conta_1d": "1"}],
		}
		with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
			with self.assertRaises(KeyError):
				iqr._load_iqr_dictionary(Path("x.json"))


class TestIqrPrepareAccountKeysWithNoConta(unittest.TestCase):
	def test_no_conta_1d_from_no_conta_5d(self):
		"""no_conta_1d vem de no_conta_5d (mesma chave do dict_iqr e dos modelos)."""
		df = pd.DataFrame({
			"no_conta": ["92345"],
			"no_conta_5d": ["12345"],
			"area_depto": ["A"],
			"mont_mi": [5.0],
		})
		out = iqr._prepare_account_keys(df)
		self.assertEqual(out.iloc[0]["no_conta_1d"], "1")


class TestIqrSaveParquet(unittest.TestCase):
	def test_saves_parquet_file(self):
		import tempfile
		df = pd.DataFrame({
			"id": ["1"], "emp": ["E"], "no_doc": ["D"], "tipo_doc": ["T"],
			"no_conta_5d": ["12345"], "area_depto": ["A"],
			"data_lancto": pd.to_datetime(["2024-01-01"]),
			"mont_mi": [10.0], "iqr": [1.0], "upper_bound": [5.0],
			"lower_bound": [0.0], "atipico": [1], "iqr_nivel": ["pair"],
			"avg": [2.0], "median": [2.0],
		})
		with tempfile.TemporaryDirectory() as tmpdir:
			path = Path(tmpdir) / "out.parquet"
			iqr._save_parquet(df, path)
			self.assertTrue(path.exists())


class TestIqrSaveCsvBrl(unittest.TestCase):
	def test_saves_csv_with_brl_format(self):
		import tempfile
		df = pd.DataFrame({
			"id": ["1"], "emp": ["E"], "no_doc": ["D"], "tipo_doc": ["T"],
			"no_conta_5d": ["12345"], "area_depto": ["A"],
			"data_lancto": pd.to_datetime(["2024-01-01"]),
			"mont_mi": [1234.56], "iqr": [1.0], "upper_bound": [5.0],
			"lower_bound": [0.0], "atipico": [1], "iqr_nivel": ["pair"],
			"avg": [2.0], "median": [2.0],
		})
		with tempfile.TemporaryDirectory() as tmpdir:
			path = Path(tmpdir) / "out.csv"
			iqr._save_csv_brl(df, path)
			content = path.read_text(encoding="utf-8")
			self.assertIn("1.234,56", content)


class TestIqrMainRaisesWhenMissing(unittest.TestCase):
	def test_raises_when_panel_not_found(self):
		with patch("models._iqr.PANEL_SCORE_PATH", Path("/nonexistent/panel.parquet")):
			with self.assertRaises(FileNotFoundError):
				iqr.main()

	def test_raises_when_dict_not_found(self):
		import tempfile
		with tempfile.TemporaryDirectory() as tmpdir:
			panel = Path(tmpdir) / "panel.parquet"
			pd.DataFrame({"id": ["1"]}).to_parquet(panel)
			with patch("models._iqr.PANEL_SCORE_PATH", panel), \
				patch("models._iqr.DICT_IQR_PATH", Path("/nonexistent/dict.json")):
				with self.assertRaises(FileNotFoundError):
					iqr.main()

	def test_train_only_is_noop_without_score_panel(self):
		"""IQR nao treina: --train-only nao le painel_score nem grava saida; com --score-only junto e erro."""
		import contextlib
		import io
		with tempfile.TemporaryDirectory() as tmpdir:
			out_parquet = Path(tmpdir) / "iqr.parquet"
			stdout = io.StringIO()
			with patch("models._iqr.PANEL_SCORE_PATH", Path("/nonexistent/panel.parquet")), \
				patch("models._iqr.IQR_OUTPUT_PARQUET_PATH", out_parquet), \
				patch("models._iqr.log_execution_event") as log_mock, contextlib.redirect_stdout(stdout):
				iqr.main(train_only=True)
			self.assertFalse(out_parquet.exists())
		self.assertIn("train-only", stdout.getvalue())
		self.assertEqual(log_mock.call_count, 1)
		with self.assertRaises(ValueError):
			iqr.main(score_only=True, train_only=True)


class TestIqrMainHappyPath(unittest.TestCase):
	def test_main_runs_and_persists_outputs(self):
		class _DummyTqdm:
			def __init__(self, *args, **kwargs):
				_ = args, kwargs
			def __enter__(self):
				return self
			def __exit__(self, exc_type, exc, tb):
				_ = exc_type, exc, tb
				return False
			def set_postfix_str(self, text):
				_ = text
			def update(self, n):
				_ = n

		input_df = pd.DataFrame(
			{
				"id": ["1"],
				"emp": ["E"],
				"no_doc": ["D"],
				"tipo_doc": ["T"],
				"no_conta_5d": ["12345"],
				"area_depto": ["A"],
				"data_lancto": ["2026-01-01"],
				"mont_mi": [10.0],
			}
		)
		dict_df = pd.DataFrame([_pair()])
		dict_1d = pd.DataFrame([_one_d(upper=5.0)])

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			panel = tmp / "painel_score.parquet"
			dict_path = tmp / "dict_iqr.json"
			out_csv = tmp / "iqr.csv"
			out_parquet = tmp / "iqr.parquet"
			panel.write_text("ok", encoding="utf-8")
			dict_path.write_text("ok", encoding="utf-8")

			with (
				patch.object(iqr, "tqdm", _DummyTqdm),
				patch.object(iqr, "PANEL_SCORE_PATH", panel),
				patch.object(iqr, "DICT_IQR_PATH", dict_path),
				patch.object(iqr, "IQR_OUTPUT_CSV_PATH", out_csv),
				patch.object(iqr, "IQR_OUTPUT_PARQUET_PATH", out_parquet),
				patch.object(iqr, "OUTPUT_DIR", tmp),
				patch("models._iqr.pd.read_parquet", return_value=input_df),
				patch("models._iqr._load_iqr_dictionary", return_value=(dict_df, dict_1d)),
				patch("models._iqr._save_parquet") as save_parquet_mock,
				patch("models._iqr._save_csv_brl") as save_csv_mock,
				patch("models._iqr.log_execution_event") as log_mock,
			):
				import contextlib
				import io

				stdout = io.StringIO()
				with contextlib.redirect_stdout(stdout):
					iqr.main()

			self.assertTrue(save_parquet_mock.called)
			self.assertTrue(save_csv_mock.called)
			# contagem por nivel (inclui no_match) impressa e registrada no log
			self.assertIn("no_match=0", stdout.getvalue())
			results = [str(call.kwargs.get("result")) for call in log_mock.call_args_list]
			self.assertTrue(any("no_match=0" in r and "par_no_conta_5d_area_depto=1" in r for r in results))


class TestIqrRecalibrateNoop(unittest.TestCase):
	"""--recalibrate e no-op por paridade (IQR nao usa contamination): mensagem + evento JSON, sem ler entradas."""

	def test_recalibrate_is_noop_without_reading_panels_or_artifacts(self):
		import contextlib
		import io
		from unittest.mock import MagicMock as _MagicMock

		forbidden = AssertionError("--recalibrate nao deve ler paineis nem artefatos")
		stdout = io.StringIO()
		with contextlib.ExitStack() as stack:
			stack.enter_context(patch("models._iqr.get_general_logger", return_value=_MagicMock()))
			log_mock = stack.enter_context(patch("models._iqr.log_execution_event"))
			for target in ():
				stack.enter_context(patch(target, side_effect=forbidden))
			stack.enter_context(patch("builtins.open", side_effect=forbidden))
			stack.enter_context(patch("pandas.read_parquet", side_effect=forbidden))
			stack.enter_context(contextlib.redirect_stdout(stdout))
			iqr.main(recalibrate=True)
		out = stdout.getvalue()
		self.assertIn("Modo: recalibrate. IQR nao usa contamination (limite: Q1 - k*IQR e Q3 + k*IQR", out)
		self.assertIn("nada a fazer.", out)
		self.assertEqual(log_mock.call_count, 1)
		self.assertEqual(log_mock.call_args.kwargs["process_step"], "recalibrate - sem contamination (no-op)")
		self.assertIn("nao usa contamination", log_mock.call_args.kwargs["result"])

	def test_recalibrate_is_mutually_exclusive(self):
		for kwargs in ({"score_only": True}, {"train_only": True}, {"score_only": True, "train_only": True}):
			with self.subTest(**kwargs), self.assertRaises(ValueError):
				iqr.main(recalibrate=True, **kwargs)

	def test_cli_recalibrate_conflicts_with_other_modes(self):
		import subprocess
		import sys

		script = Path(__file__).resolve().parents[1] / "src" / "models" / "_iqr.py"
		proc = subprocess.run(
			[sys.executable, str(script), "--recalibrate", "--score-only"], capture_output=True, text=True, timeout=300
		)
		self.assertEqual(proc.returncode, 2, proc.stderr)
		self.assertIn("--recalibrate", proc.stderr)


if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



