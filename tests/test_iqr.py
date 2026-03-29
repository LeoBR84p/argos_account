import json
import sys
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
class TestIqr(unittest.TestCase):
    def test_validate_required_columns(self):
        """Verifica erro de validacao quando colunas obrigatorias estao ausentes."""
        with self.assertRaises(KeyError):
            iqr._validate_required_columns(pd.DataFrame({"id": [1]}))

    def test_prepare_account_keys(self):
        """Verifica preparacao de chaves de conta e classificacao de sinal positivo/negativo."""
        df = pd.DataFrame({"no_conta_5d": ["12345", "22345"], "mont_mi": [10.0, -1.0]})
        out = iqr._prepare_account_keys(df)
        self.assertIn("no_conta_1d", out.columns)
        self.assertEqual(out.loc[0, "sign"], "positive")
        self.assertEqual(out.loc[1, "sign"], "negative")

    def test_load_iqr_dictionary(self):
        """Verifica carga do dicionario IQR com estrutura valida sem IO real."""
        payload = {
            "rows": [{"no_conta_5d": "12345", "area_depto": "A", "sign": "positive", "iqr": 1, "lower_bound": 0, "upper_bound": 2, "avg": 1, "median": 1}],
            "rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "iqr": 1, "lower_bound": 0, "upper_bound": 2, "avg": 1, "median": 1}],
        }
        with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
            d5, d1 = iqr._load_iqr_dictionary(Path("x.json"))
        self.assertEqual(len(d5), 1)
        self.assertEqual(len(d1), 1)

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
        dict_df = pd.DataFrame({"no_conta_5d": ["12345"], "area_depto": ["A"], "sign": ["positive"], "iqr": [1.0], "lower_bound": [0.0], "upper_bound": [5.0], "avg": [2.0], "median": [2.0]})
        dict_1d = pd.DataFrame({"no_conta_1d": ["1"], "sign": ["positive"], "iqr": [1.0], "lower_bound": [0.0], "upper_bound": [5.0], "avg": [2.0], "median": [2.0]})
        out = iqr._build_output(df, dict_df, dict_1d)
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out.iloc[0]["atipico"]), 1)

    def test_format_brl_number(self):
        """Verifica formatacao BRL de numero e comportamento para NaN."""
        self.assertEqual(iqr._format_brl_number(1234.56), "1.234,56")
        self.assertEqual(iqr._format_brl_number(np.nan), "")


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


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
			"rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "iqr": 1, "lower_bound": 0, "upper_bound": 2, "avg": 1, "median": 1}],
		}
		with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
			with self.assertRaises(KeyError):
				iqr._load_iqr_dictionary(Path("x.json"))

	def test_raises_when_dict_1d_missing_columns(self):
		valid_row = {"no_conta_5d": "12345", "area_depto": "A", "sign": "positive", "iqr": 1, "lower_bound": 0, "upper_bound": 2, "avg": 1, "median": 1}
		payload = {
			"rows": [valid_row],
			"rows_no_conta_1d": [{"no_conta_1d": "1"}],
		}
		with patch("models._iqr.open", mock_open(read_data=json.dumps(payload))):
			with self.assertRaises(KeyError):
				iqr._load_iqr_dictionary(Path("x.json"))


class TestIqrPrepareAccountKeysWithNoConta(unittest.TestCase):
	def test_no_conta_column_used_for_1d(self):
		df = pd.DataFrame({
			"no_conta": ["12345"],
			"no_conta_5d": ["12345"],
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
		from paths import DICT_IQR_PATH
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



