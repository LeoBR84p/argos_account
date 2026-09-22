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
        fake_schema = MagicMock()
        fake_schema.names = ["id", "emp", "coluna_nao_usada"]
        with (
            patch("features.pq.read_schema", return_value=fake_schema),
            patch("features.pq.read_table", return_value=fake_table) as read_mock,
        ):
            result = features.load_data(Path("dummy.parquet"))
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(list(result.columns), ["id", "emp"])
        # So as colunas de LOAD_COLUMNS presentes no arquivo sao pedidas ao pyarrow.
        self.assertEqual(read_mock.call_args.kwargs["columns"], ["id", "emp"])

    def test_load_data_real_parquet_selects_only_load_columns(self):
        """Verifica que load_data le apenas LOAD_COLUMNS de um parquet real."""
        import tempfile

        df = pd.DataFrame({c: [1, 2] for c in features.LOAD_COLUMNS})
        df["nome"] = ["x", "y"]
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "raw.parquet"
            df.to_parquet(p)
            out = features.load_data(p)
        self.assertEqual(list(out.columns), features.LOAD_COLUMNS)

    def test_count_parquet_rows(self):
        """Verifica contagem de linhas pelo metadata e 0 para arquivo ausente."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "x.parquet"
            pd.DataFrame({"a": range(7)}).to_parquet(p)
            self.assertEqual(features._count_parquet_rows(p), 7)
            self.assertEqual(features._count_parquet_rows(Path(tmpdir) / "nao_existe.parquet"), 0)

    def test_fill_area_depto_keeps_category(self):
        """Verifica que area_depto category continua category, com vazio/nulo mapeado para AUTO."""
        df = pd.DataFrame({"area_depto": pd.Categorical(["FIN", "", "  ", None, "AUTO"])})
        out = features._fill_area_depto(df)
        self.assertIsInstance(out["area_depto"].dtype, pd.CategoricalDtype)
        self.assertEqual(out["area_depto"].astype(str).tolist(), ["FIN", "AUTO", "AUTO", "AUTO", "AUTO"])
        self.assertNotIn("", list(out["area_depto"].cat.categories))

    # ------------------------------------------------------------------
    # Testes de equivalencia contra as implementacoes anteriores (copiadas).
    # ------------------------------------------------------------------

    def _make_synthetic_ledger(self, seed: int = 3) -> pd.DataFrame:
        """Base sintetica com datas duplicadas, grupos pequenos, NaN em mont_mi e ids unicos."""
        rng = np.random.default_rng(seed)
        n = 400
        dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
        df = pd.DataFrame(
            {
                "id": np.arange(1000, 1000 + n),
                "emp": ["E"] * n,
                "data_lancto": dates,
                "no_doc": rng.integers(1, 60, n),
                "no_conta_5d": pd.Categorical(rng.choice(["11111", "12222", "23333", "24444", "31111", "45555", "49999"], n)),
                "mont_mi": np.round(rng.normal(0, 1000, n), 2),
                "tipo_doc": rng.choice(["AB", "RP", "D0"], n),
                "conta_contr_5d": [None] * n,
                "area_depto": pd.Categorical(rng.choice(["FIN", "OPS", "ADM"], n)),
            }
        )
        # grupo pequeno (1 linha), datas repetidas no mesmo grupo, NaN em mont_mi
        df.loc[0, "no_conta_5d"] = "49999"
        df.loc[[5, 6, 7], "data_lancto"] = pd.Timestamp("2024-03-01")
        df.loc[[5, 6, 7], "no_conta_5d"] = "11111"
        df.loc[[5, 6, 7], "area_depto"] = "FIN"
        df.loc[[6, 7], "no_doc"] = 9
        df.loc[[10, 11], "mont_mi"] = np.nan
        df.loc[[20, 21], "mont_mi"] = 0.0
        df = features._fill_area_depto(df)
        return df

    @staticmethod
    def _old_build_log1p_var_median_3m_lookup(df: pd.DataFrame) -> pd.DataFrame:
        """Implementacao anterior (groupby.apply por grupo) copiada como referencia."""
        ref = df[["id", "area_depto", "no_conta_5d", "data_lancto", "no_doc", "mont_mi"]].copy()
        ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])

        def _calc_group_variation(grp: pd.DataFrame) -> pd.DataFrame:
            g = grp.sort_values(["data_lancto", "no_doc"]).copy()
            g["mont_mi"] = pd.to_numeric(g["mont_mi"], errors="coerce")
            rolling_median = (
                g.set_index("data_lancto")["mont_mi"]
                .rolling(window="92D", min_periods=1)
                .median()
            )
            rolling_values = rolling_median.to_numpy(dtype=np.float64, copy=False)
            mont_values = g["mont_mi"].to_numpy(dtype=np.float64, copy=False)
            denom = np.where(rolling_values == 0.0, np.nan, rolling_values)
            ratio = mont_values / denom
            g["log1p_var_median_3m"] = np.sign(ratio) * np.log1p(np.abs(ratio))
            return g[["id", "log1p_var_median_3m"]]

        grouped = ref.groupby(["area_depto", "no_conta_5d"], dropna=False, sort=False, observed=False)[
            ["id", "data_lancto", "no_doc", "mont_mi"]
        ]
        var_lookup = grouped.apply(_calc_group_variation)
        if isinstance(var_lookup, pd.DataFrame):
            var_lookup = var_lookup.reset_index(drop=True)
        else:
            var_lookup = pd.DataFrame(columns=["id", "log1p_var_median_3m"])
        return var_lookup

    def test_log1p_var_median_3m_lookup_matches_old_apply_implementation(self):
        """Verifica que groupby.rolling reproduz a versao apply em dados com datas duplicadas."""
        df = self._make_synthetic_ledger()
        new = features._build_log1p_var_median_3m_lookup(df).sort_values("id").reset_index(drop=True)
        old = self._old_build_log1p_var_median_3m_lookup(df).sort_values("id").reset_index(drop=True)
        self.assertEqual(len(new), len(df))
        self.assertEqual(new["id"].tolist(), old["id"].tolist())
        np.testing.assert_array_equal(
            new["log1p_var_median_3m"].to_numpy(dtype=np.float64),
            old["log1p_var_median_3m"].to_numpy(dtype=np.float64),
        )
        # NaN de mont_mi permanece NaN na feature
        self.assertTrue(np.isnan(new.loc[new["id"].isin([1010, 1011]), "log1p_var_median_3m"]).all())

    def test_lookup_alignment_matches_merge_by_id(self):
        """Verifica que anexar lookups por indice equivale ao merge left por id."""
        df = self._make_synthetic_ledger()
        dias_lookup = features._build_days_since_last_lookup(df)
        var_lookup = features._build_log1p_var_median_3m_lookup(df)
        mask = df["data_lancto"] >= pd.Timestamp("2024-06-01")

        old = df.loc[mask].reset_index(drop=True)
        old = old.merge(dias_lookup, on="id", how="left")
        old = old.merge(var_lookup, on="id", how="left")

        new = df.loc[mask]
        new = features._attach_lookup(new, dias_lookup, ["dias_ultimo", "e_primeiro"])
        new = features._attach_lookup(new, var_lookup, ["log1p_var_median_3m"])
        new = new.reset_index(drop=True)

        self.assertEqual(list(new.columns), list(old.columns))
        self.assertEqual(new["id"].tolist(), old["id"].tolist())
        pd.testing.assert_series_equal(new["dias_ultimo"].astype("Int64"), old["dias_ultimo"].astype("Int64"))
        pd.testing.assert_series_equal(new["e_primeiro"].astype("Int64"), old["e_primeiro"].astype("Int64"))
        np.testing.assert_array_equal(
            new["log1p_var_median_3m"].to_numpy(dtype=np.float64),
            old["log1p_var_median_3m"].to_numpy(dtype=np.float64),
        )

    def test_temporal_holdout_cutoff(self):
        """Verifica cutoff = END_TRAIN - N meses e erro para N < 1."""
        self.assertEqual(features._temporal_holdout_cutoff("2025-12-31", 3), pd.Timestamp("2025-09-30"))
        self.assertEqual(features._temporal_holdout_cutoff("2025-06-30", 1), pd.Timestamp("2025-05-30"))
        with self.assertRaises(ValueError):
            features._temporal_holdout_cutoff("2025-12-31", 0)

    def test_temporal_split_mask_boundary(self):
        """Verifica fronteira: data == cutoff vai para treino; data > cutoff vai para teste."""
        cutoff = pd.Timestamp("2025-09-30")
        dates = pd.Series(pd.to_datetime(["2025-01-15", "2025-09-29", "2025-09-30", "2025-10-01", "2025-12-31"]))
        mask = features._temporal_split_mask(dates, cutoff)
        self.assertEqual(mask.tolist(), [False, False, False, True, True])

    def test_temporal_split_mask_accepts_strings(self):
        """Verifica que datas em texto sao convertidas antes da comparacao."""
        mask = features._temporal_split_mask(pd.Series(["2025-09-30", "2025-10-01"]), pd.Timestamp("2025-09-30"))
        self.assertEqual(mask.tolist(), [False, True])

    def test_temporal_split_mask_empty_test_raises(self):
        """Verifica ValueError claro quando nao ha linhas depois do cutoff."""
        dates = pd.Series(pd.to_datetime(["2025-01-01", "2025-09-30"]))
        with self.assertRaisesRegex(ValueError, "painel_test=0"):
            features._temporal_split_mask(dates, pd.Timestamp("2025-09-30"))

    def test_temporal_split_mask_empty_train_raises(self):
        """Verifica ValueError claro quando todas as linhas estao depois do cutoff."""
        dates = pd.Series(pd.to_datetime(["2025-10-01", "2025-12-31"]))
        with self.assertRaisesRegex(ValueError, "painel_train=0"):
            features._temporal_split_mask(dates, pd.Timestamp("2025-09-30"))

    def test_temporal_split_mask_null_date_raises(self):
        """Verifica ValueError quando data_lancto tem nulo."""
        dates = pd.Series(pd.to_datetime(["2025-01-01", None, "2025-12-31"]))
        with self.assertRaises(ValueError):
            features._temporal_split_mask(dates, pd.Timestamp("2025-09-30"))

    def test_build_train_temporal_split_and_ruler_on_train_only(self):
        """Verifica painel_test = ultimos meses, painel_train = anteriores e regua so no painel_train."""
        df = self._make_train_df()  # 20 fins de mes: 2020-01-31 .. 2021-08-31
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame({"id": ids, "dias_ultimo": [1] * len(ids), "e_primeiro": [0] * len(ids)})
        var_3m_lookup = pd.DataFrame({"id": ids, "log1p_var_median_3m": [0.0] * len(ids)})
        written: dict[str, pd.DataFrame] = {}

        def _capture(subset, out_path, label):
            written[label] = subset.copy()

        with (
            patch("features.START_TRAIN", "2020-01-01"),
            patch("features.END_TRAIN", "2021-08-31"),
            patch("features.TEST_HOLDOUT_MONTHS", 3),
            patch("features._save_iqr_dictionary") as iqr_mock,
            patch("features._save_standardization_ruler") as ruler_mock,
            patch("features._write_panel", side_effect=_capture),
            patch("features.PROCESSED_DIR"),
        ):
            features.build_train(df, dias_lookup, var_3m_lookup)
        train_out = written["painel_train.parquet"]
        test_out = written["painel_test.parquet"]
        cutoff = pd.Timestamp("2021-05-31")
        self.assertEqual(len(train_out) + len(test_out), len(df))
        self.assertTrue((pd.to_datetime(train_out["data_lancto"]) <= cutoff).all())
        self.assertTrue((pd.to_datetime(test_out["data_lancto"]) > cutoff).all())
        self.assertEqual(len(test_out), 3)  # 2021-06, 2021-07, 2021-08
        # dict_iqr no periodo de treino inteiro (train + test).
        self.assertEqual(len(iqr_mock.call_args[0][1]), len(df))
        # regua so no painel_train.
        _path, mean, std = ruler_mock.call_args[0]
        expected = features._add_winsorized_column(df.copy(), column="mont_mi")
        expected = expected.loc[pd.to_datetime(expected["data_lancto"]) <= cutoff, "mont_mi_w"]
        self.assertAlmostEqual(mean, float(expected.mean()), places=10)
        self.assertAlmostEqual(std, float(expected.std(ddof=0)), places=10)

    def test_build_train_empty_test_panel_raises(self):
        """Verifica erro claro quando o periodo de teste nao tem linhas."""
        df = self._make_train_df()
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame({"id": ids, "dias_ultimo": [1] * len(ids), "e_primeiro": [0] * len(ids)})
        var_3m_lookup = pd.DataFrame({"id": ids, "log1p_var_median_3m": [0.0] * len(ids)})
        with (
            patch("features.START_TRAIN", "2020-01-01"),
            patch("features.END_TRAIN", "2020-06-30"),
            patch("features.TEST_HOLDOUT_MONTHS", 12),
            patch("features._save_iqr_dictionary"),
            patch("features._save_standardization_ruler"),
            patch("features._write_panel"),
            patch("features.PROCESSED_DIR"),
        ):
            with self.assertRaisesRegex(ValueError, "painel_train=0"):
                features.build_train(df, dias_lookup, var_3m_lookup)

    @staticmethod
    def _old_iqr_rows(df: pd.DataFrame, multiplier: float) -> tuple[list[dict], list[dict]]:
        """Implementacao anterior de _save_iqr_dictionary (lambda quantile + iterrows) copiada."""
        ref = df[["no_conta", "no_conta_5d", "area_depto", "mont_mi_w"]].copy()
        ref["no_conta_5d"] = ref["no_conta_5d"].astype(str)
        ref["no_conta_1d"] = ref["no_conta"].astype(str).str[0]
        ref["area_depto"] = ref["area_depto"].astype(str)
        ref["mont_mi_w"] = pd.to_numeric(ref["mont_mi_w"], errors="coerce")
        ref = ref.dropna(subset=["mont_mi_w"])
        ref["sign"] = ref["mont_mi_w"].apply(lambda x: "positive" if x >= 0 else "negative")

        grouped = ref.groupby(["no_conta_5d", "area_depto", "sign"], dropna=False, observed=False)["mont_mi_w"]
        stats_df = grouped.agg(
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
            avg="mean",
            median="median",
        ).reset_index()
        stats_df["iqr"] = stats_df["q3"] - stats_df["q1"]
        stats_df["lower_bound"] = stats_df["q1"] - (float(multiplier) * stats_df["iqr"])
        stats_df["upper_bound"] = stats_df["q3"] + (float(multiplier) * stats_df["iqr"])

        grouped_1d = ref.groupby(["no_conta_1d", "sign"], dropna=False, observed=False)["mont_mi_w"]
        stats_1d_df = grouped_1d.agg(
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
            avg="mean",
            median="median",
        ).reset_index()
        stats_1d_df["iqr"] = stats_1d_df["q3"] - stats_1d_df["q1"]
        stats_1d_df["lower_bound"] = stats_1d_df["q1"] - (float(multiplier) * stats_1d_df["iqr"])
        stats_1d_df["upper_bound"] = stats_1d_df["q3"] + (float(multiplier) * stats_1d_df["iqr"])

        rows = [
            {
                "no_conta_5d": row["no_conta_5d"],
                "area_depto": row["area_depto"],
                "sign": row["sign"],
                "iqr": float(row["iqr"]),
                "lower_bound": float(row["lower_bound"]),
                "upper_bound": float(row["upper_bound"]),
                "avg": float(row["avg"]),
                "median": float(row["median"]),
            }
            for _, row in stats_df.iterrows()
        ]
        rows_1d = [
            {
                "no_conta_1d": row["no_conta_1d"],
                "sign": row["sign"],
                "iqr": float(row["iqr"]),
                "lower_bound": float(row["lower_bound"]),
                "upper_bound": float(row["upper_bound"]),
                "avg": float(row["avg"]),
                "median": float(row["median"]),
            }
            for _, row in stats_1d_df.iterrows()
        ]
        return rows, rows_1d

    def test_save_iqr_dictionary_matches_old_implementation(self):
        """Verifica linhas e valores identicos ao dict_iqr anterior; novas chaves n, q1, q3."""
        df = self._make_synthetic_ledger()
        df = features._add_winsorized_column(df, column="mont_mi")
        df = df.dropna(subset=["mont_mi_w"]).reset_index(drop=True)
        df["no_conta"] = df["no_conta_5d"].astype(str) + "00001"
        old_rows, old_rows_1d = self._old_iqr_rows(df, 3.0)

        with patch("features.open", mock_open()), patch("features.json.dump") as dump_mock:
            features._save_iqr_dictionary(Path("dummy.json"), df, 3.0)
        payload = dump_mock.call_args[0][0]
        self.assertFalse(dump_mock.call_args.kwargs["allow_nan"])

        def _key(row: dict, cols: list[str]) -> tuple:
            return tuple(row[c] for c in cols)

        for new_rows, old, cols in (
            (payload["rows"], old_rows, ["no_conta_5d", "area_depto", "sign"]),
            (payload["rows_no_conta_1d"], old_rows_1d, ["no_conta_1d", "sign"]),
        ):
            self.assertEqual(len(new_rows), len(old))
            old_by_key = {_key(r, cols): r for r in old}
            self.assertEqual(sorted(_key(r, cols) for r in new_rows), sorted(old_by_key))
            for row in new_rows:
                ref = old_by_key[_key(row, cols)]
                for field in ("iqr", "lower_bound", "upper_bound", "avg", "median"):
                    self.assertEqual(row[field], ref[field], msg=f"{cols} {field}")
                    self.assertIsInstance(row[field], float)
                self.assertIsInstance(row["n"], int)
                self.assertGreaterEqual(row["n"], 1)
                self.assertEqual(row["iqr"], row["q3"] - row["q1"])
        # n por linha soma o total de linhas validas
        self.assertEqual(sum(r["n"] for r in payload["rows"]), len(df))
        self.assertEqual(sum(r["n"] for r in payload["rows_no_conta_1d"]), len(df))

    def test_save_iqr_dictionary_na_key_is_json_null(self):
        """Verifica que no_conta_5d ausente gera chave null (nao 'nan') e nao exige no_conta."""
        df = pd.DataFrame(
            {
                "no_conta_5d": pd.array(["12345", "12345", None, None], dtype="string"),
                "area_depto": ["A", "A", "B", "B"],
                "mont_mi_w": [10.0, 20.0, -10.0, -20.0],
            }
        )
        with patch("features.open", mock_open()), patch("features.json.dump") as dump_mock:
            features._save_iqr_dictionary(Path("dummy.json"), df, 3.0)
        payload = dump_mock.call_args[0][0]
        keys_5d = {r["no_conta_5d"] for r in payload["rows"]}
        keys_1d = {r["no_conta_1d"] for r in payload["rows_no_conta_1d"]}
        self.assertEqual(keys_5d, {"12345", None})
        self.assertEqual(keys_1d, {"1", None})
        json.dumps(payload, allow_nan=False)

    def test_main_score_only_runs_only_build_score(self):
        """Verifica que main(score_only=True) nao chama build_train e nao recalcula ruler/dict_iqr."""
        from unittest.mock import MagicMock as MM
        fake_df = self._make_train_df()
        fake_dias = pd.DataFrame({"id": fake_df["id"], "dias_ultimo": [None] * len(fake_df), "e_primeiro": [1] * len(fake_df)})
        fake_var = pd.DataFrame({"id": fake_df["id"], "log1p_var_median_3m": [0.0] * len(fake_df)})
        with (
            patch("features.get_general_logger", return_value=MM()),
            patch("features.log_execution_event") as log_mock,
            patch("features.load_data", return_value=fake_df),
            patch("features._build_days_since_last_lookup", return_value=fake_dias),
            patch("features._build_log1p_var_median_3m_lookup", return_value=fake_var),
            patch("features.build_train") as build_train_mock,
            patch("features.build_score", return_value=Path("score.parquet")) as build_score_mock,
            patch("features._save_iqr_dictionary") as iqr_mock,
            patch("features._save_standardization_ruler") as ruler_mock,
            patch("features._count_parquet_rows", return_value=1),
            patch("features.RULER_PATH") as ruler_path,
        ):
            ruler_path.exists.return_value = True
            features.main(score_only=True)
        build_train_mock.assert_not_called()
        build_score_mock.assert_called_once()
        iqr_mock.assert_not_called()
        ruler_mock.assert_not_called()
        steps = [c.kwargs["process_step"] for c in log_mock.call_args_list]
        self.assertEqual(len(steps), 4)
        self.assertTrue(steps[-1].startswith("4/4 - gerar score (score-only)"))

    def test_main_score_only_raises_when_ruler_missing(self):
        """Verifica erro claro no modo score-only sem ruler.json."""
        from unittest.mock import MagicMock as MM
        with (
            patch("features.get_general_logger", return_value=MM()),
            patch("features.load_data") as load_mock,
            patch("features.RULER_PATH") as ruler_path,
        ):
            ruler_path.exists.return_value = False
            with self.assertRaises(FileNotFoundError):
                features.main(score_only=True)
        load_mock.assert_not_called()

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
            patch("features.END_TRAIN", "2021-08-31"),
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
            patch("features._count_parquet_rows", return_value=1),
        ):
            features.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



