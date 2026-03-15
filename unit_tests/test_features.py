import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import mock_open, patch

import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import features
from models import _benford
def _as_float(value: Any) -> float:
    return float(pd.to_numeric(value, errors="coerce"))


def _as_int(value: Any) -> int:
    return int(_as_float(value))


class TestFeatures(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica normalizacao de area_depto com nulos e espacos para AUTO no pipeline de features."""
        df = pd.DataFrame({"area_depto": [None, "", "   ", "DPT/FIN"]})
        out = features._fill_area_depto(df)
        self.assertEqual(out.loc[0, "area_depto"], "AUTO")
        self.assertEqual(out.loc[1, "area_depto"], "AUTO")
        self.assertEqual(out.loc[2, "area_depto"], "AUTO")
        self.assertEqual(out.loc[3, "area_depto"], "DPT/FIN")

    def test_add_cyclical_date(self):
        """Verifica que codificacao ciclica aproxima 1/jan e 31/dez no espaco senoidal."""
        df = pd.DataFrame({"data_lancto": ["2024-01-01", "2024-12-31"]})
        out = features._add_cyclical_date(df.copy())
        self.assertIn("sin_data", out.columns)
        self.assertIn("cos_data", out.columns)
        sin0 = _as_float(out.loc[0, "sin_data"])
        sin1 = _as_float(out.loc[1, "sin_data"])
        cos0 = _as_float(out.loc[0, "cos_data"])
        cos1 = _as_float(out.loc[1, "cos_data"])
        d = math.sqrt(((sin0 - sin1) ** 2) + ((cos0 - cos1) ** 2))
        self.assertLess(d, 0.03)

    def test_fill_area_depto(self):
        """Verifica que area_depto ausente vira AUTO e valores validos sao preservados."""
        df = pd.DataFrame({"area_depto": [None, "", "  ", "FIN/CONT"]})
        out = features._fill_area_depto(df.copy())
        self.assertEqual(out.loc[0, "area_depto"], "AUTO")
        self.assertEqual(out.loc[1, "area_depto"], "AUTO")
        self.assertEqual(out.loc[2, "area_depto"], "AUTO")
        self.assertEqual(out.loc[3, "area_depto"], "FIN/CONT")

    def test_add_tipo_doc_hot(self):
        """Verifica que tipos em DOC_AUTO recebem hot=1 e demais recebem hot=0."""
        first_auto = next(iter(features.DOC_AUTO))
        df = pd.DataFrame({"tipo_doc": [first_auto, "ZZZ"]})
        out = features._add_tipo_doc_hot(df.copy())
        self.assertEqual(_as_int(out.loc[0, "tipo_doc_hot"]), 1)
        self.assertEqual(_as_int(out.loc[1, "tipo_doc_hot"]), 0)

    def test_add_winsorized_column(self):
        """Verifica que extremos sao clipados por grupo do primeiro digito da conta."""
        df = pd.DataFrame(
            {
                "no_conta_5d": ["10001", "10002", "10003", "10004", "20001", "20002", "20003", "20004"],
                "mont_mi": [1.0, 2.0, 3.0, 1000.0, 10.0, 11.0, 12.0, 13.0],
            }
        )
        out = features._add_winsorized_column(df, lower_quantile=0.25, upper_quantile=0.75)
        self.assertIn("mont_mi_w", out.columns)
        self.assertLess(_as_float(out.loc[3, "mont_mi_w"]), _as_float(out.loc[3, "mont_mi"]))
        self.assertAlmostEqual(_as_float(out.loc[4, "mont_mi_w"]), 10.75, places=4)

    def test_build_days_since_last_lookup(self):
        """Verifica calculo de dias_ultimo e marcador e_primeiro por grupo de conta e area."""
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "area_depto": ["A", "A", "A"],
                "no_conta_5d": ["12345", "12345", "12345"],
                "data_lancto": ["2024-01-01", "2024-01-03", "2024-01-04"],
                "no_doc": ["d1", "d2", "d3"],
            }
        )
        out = features._build_days_since_last_lookup(df)
        out = out.sort_values("id").reset_index(drop=True)
        self.assertEqual(_as_int(out.loc[0, "e_primeiro"]), 1)
        self.assertTrue(pd.isna(out.loc[0, "dias_ultimo"]))
        self.assertEqual(_as_int(out.loc[1, "dias_ultimo"]), 2)
        self.assertEqual(_as_int(out.loc[2, "dias_ultimo"]), 1)

    def test_build_log1p_var_median_3m_lookup(self):
        """Verifica transformacao sign(ratio)*log1p(abs(ratio)) para serie conhecida."""
        df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "area_depto": ["A", "A"],
                "no_conta_5d": ["12345", "12345"],
                "data_lancto": ["2024-01-01", "2024-01-02"],
                "no_doc": ["d1", "d2"],
                "mont_mi": [10.0, 20.0],
            }
        )
        out = features._build_log1p_var_median_3m_lookup(df).sort_values("id").reset_index(drop=True)
        expected_first = math.log1p(1.0)
        expected_second = math.log1p(20.0 / 15.0)
        self.assertAlmostEqual(_as_float(out.loc[0, "log1p_var_median_3m"]), expected_first, places=4)
        self.assertAlmostEqual(_as_float(out.loc[1, "log1p_var_median_3m"]), expected_second, places=4)

    def test_evaluate_mad(self):
        """Verifica classificacao de MAD em OK, Aceitavel, Atencao e Atipico."""
        self.assertEqual(_benford._evaluate_mad(0.005, 1), "OK")
        self.assertEqual(_benford._evaluate_mad(0.010, 1), "Aceit\u00e1vel")
        self.assertEqual(_benford._evaluate_mad(0.014, 1), "Aten\u00e7\u00e3o")
        self.assertEqual(_benford._evaluate_mad(0.030, 1), "At\u00edpico")

    def test_save_standardization_ruler(self):
        """Verifica persistencia da regua com payload JSON esperado sem IO real."""
        m = mock_open()
        with patch("features.open", m), patch("features.json.dump") as dump_mock:
            features._save_standardization_ruler(Path("dummy.json"), 10.0, 2.0)
        payload = dump_mock.call_args[0][0]
        self.assertEqual(payload["feature"], "mont_mi_w")
        self.assertEqual(payload["mean"], 10.0)
        self.assertEqual(payload["std"], 2.0)

    def test_load_standardization_ruler(self):
        """Verifica leitura da regua retornando media e desvio padrao corretos."""
        content = json.dumps({"mean": 3.5, "std": 1.2})
        with patch("features.open", mock_open(read_data=content)):
            mean, std = features._load_standardization_ruler(Path("dummy.json"))
        self.assertAlmostEqual(mean, 3.5, places=4)
        self.assertAlmostEqual(std, 1.2, places=4)

    def test_save_iqr_dictionary(self):
        """Verifica que o dicionario IQR gera payload com linhas por conta e fallback global."""
        df = pd.DataFrame(
            {
                "no_conta": ["12345", "12346", "22345", "22346"],
                "no_conta_5d": ["12345", "12346", "22345", "22346"],
                "area_depto": ["A", "A", "B", "B"],
                "mont_mi_w": [10.0, 20.0, -10.0, -20.0],
            }
        )
        with patch("features.open", mock_open()), patch("features.json.dump") as dump_mock:
            features._save_iqr_dictionary(Path("dummy.json"), df, 3.0)
        payload = dump_mock.call_args[0][0]
        self.assertIn("rows", payload)
        self.assertIn("rows_no_conta_1d", payload)
        self.assertGreaterEqual(len(payload["rows"]), 2)
        self.assertGreaterEqual(len(payload["rows_no_conta_1d"]), 2)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



