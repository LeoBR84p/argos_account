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



