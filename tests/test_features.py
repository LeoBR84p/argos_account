import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, mock_open, patch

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

    def test_save_iqr_dictionary_raises_on_missing_columns(self):
        """Verifica que KeyError e lancado quando colunas obrigatorias estao ausentes."""
        df = pd.DataFrame({"irrelevant": [1, 2]})
        with self.assertRaises(KeyError):
            features._save_iqr_dictionary(Path("dummy.json"), df, 1.5)

    def test_load_data_with_mock_parquet(self):
        """Verifica que load_data lê um parquet e retorna DataFrame correto."""
        from unittest.mock import MagicMock
        fake_df = pd.DataFrame({"id": [1, 2], "emp": ["E1", "E2"]})
        fake_table = MagicMock()
        fake_table.to_pandas.return_value = fake_df
        with patch("features.pq.read_table", return_value=fake_table):
            result = features.load_data(Path("dummy.parquet"))
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(list(result.columns), ["id", "emp"])

    def test_filter_and_save(self):
        """Verifica que _filter_and_save filtra pelo periodo e grava parquet."""
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "data_lancto": pd.to_datetime(["2024-01-01", "2024-06-01", "2024-12-31"]),
                "emp": ["E"] * 3,
            }
        )
        with (
            patch("features.PROCESSED_DIR", Path("/tmp/test_features")),
            patch("features.pq.write_table"),
        ):
            result = features._filter_and_save(
                df,
                "2024-01-01",
                "2024-06-30",
                ["id", "data_lancto", "emp"],
                "test_out.parquet",
            )
        self.assertIsInstance(result, Path)

    def _make_train_df(self):
        """Cria um DataFrame de treino minimo compativel com build_train."""
        n = 20
        return pd.DataFrame(
            {
                "id": [str(i) for i in range(n)],
                "emp": ["E"] * n,
                "data_lancto": pd.date_range("2020-01-01", periods=n, freq="ME"),
                "no_doc": [str(i) for i in range(n)],
                "no_conta_5d": (["10001"] * 10) + (["20001"] * 10),
                "no_conta": (["10001"] * 10) + (["20001"] * 10),
                "mont_mi": [float(10 + i) for i in range(n)],
                "tipo_doc": ["AB"] * n,
                "conta_contr_5d": [None] * n,
                "area_depto": ["A"] * n,
            }
        )

    def test_build_train_runs_without_io(self):
        """Verifica que build_train retorna Path sem gravar arquivos reais."""
        df = self._make_train_df()
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame(
            {"id": ids, "dias_ultimo": [None] + [1] * (len(ids) - 1), "e_primeiro": [1] + [0] * (len(ids) - 1)}
        )
        var_3m_lookup = pd.DataFrame(
            {"id": ids, "log1p_var_median_3m": [0.0] * len(ids)}
        )
        with (
            patch("features.START_TRAIN", "2020-01-01"),
            patch("features.END_TRAIN", "2021-12-31"),
            patch("features._save_iqr_dictionary"),
            patch("features._save_standardization_ruler"),
            patch("features.pq.write_table"),
            patch("features.PROCESSED_DIR"),
            patch("features.PANEL_TRAIN_PATH", Path("train.parquet")),
            patch("features.PANEL_TEST_PATH", Path("test.parquet")),
        ):
            result = features.build_train(df, dias_lookup, var_3m_lookup)
        self.assertIsInstance(result, Path)

    def test_build_score_runs_without_io(self):
        """Verifica que build_score retorna Path sem gravar arquivos reais."""
        df = self._make_train_df()
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame(
            {"id": ids, "dias_ultimo": [None] + [1] * (len(ids) - 1), "e_primeiro": [1] + [0] * (len(ids) - 1)}
        )
        var_3m_lookup = pd.DataFrame(
            {"id": ids, "log1p_var_median_3m": [0.0] * len(ids)}
        )
        with (
            patch("features.START_SCORE", "2020-01-01"),
            patch("features.END_SCORE", "2025-12-31"),
            patch("features._load_standardization_ruler", return_value=(10.0, 2.0)),
            patch("features.pq.write_table"),
            patch("features.PROCESSED_DIR"),
            patch("features.PANEL_SCORE_PATH", Path("score.parquet")),
        ):
            result = features.build_score(df, dias_lookup, var_3m_lookup)
        self.assertIsInstance(result, Path)

    def test_main_function(self):
        """Verifica execucao do pipeline main() com todas as dependencias mockadas."""
        from unittest.mock import MagicMock as MM
        fake_df = self._make_train_df()
        fake_dias = pd.DataFrame({"id": fake_df["id"], "dias_ultimo": [None] * len(fake_df), "e_primeiro": [1] * len(fake_df)})
        fake_var = pd.DataFrame({"id": fake_df["id"], "log1p_var_median_3m": [0.0] * len(fake_df)})
        with (
            patch("features.get_general_logger", return_value=MM()),
            patch("features.log_execution_event"),
            patch("features.load_data", return_value=fake_df),
            patch("features._build_days_since_last_lookup", return_value=fake_dias),
            patch("features._build_log1p_var_median_3m_lookup", return_value=fake_var),
            patch("features.build_train", return_value=Path("train.parquet")),
            patch("features.build_score", return_value=Path("score.parquet")),
            patch("features.PANEL_TRAIN_PATH") as ptp,
            patch("features.PANEL_TEST_PATH") as ptest,
            patch("features.PANEL_SCORE_PATH") as psp,
            patch("features.pd.read_parquet", return_value=pd.DataFrame({"id": [1]})),
        ):
            ptp.exists.return_value = True
            ptest.exists.return_value = True
            psp.exists.return_value = True
            features.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



