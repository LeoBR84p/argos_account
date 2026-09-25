import json
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(SRC), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import _lof as lof  # noqa: E402
from config import LOF_CONTAMINATION  # noqa: E402
from _score_only_fixture import build_runtime_root  # noqa: E402


# --- Implementacoes anteriores (referencia para os testes de equivalencia numerica) ---
def _legacy_normalize_category(value, fill_auto):
    if pd.isna(value):
        return "AUTO" if fill_auto else "OOV"
    text = str(value).strip()
    if not text:
        return "AUTO" if fill_auto else "OOV"
    return text


def _legacy_extract_embedding_matrix(series, category_to_vector, embedding_dim, fill_auto):
    fallback_oov = np.asarray(category_to_vector["OOV"], dtype=np.float32)
    normalized = series.map(lambda raw: _legacy_normalize_category(raw, fill_auto=fill_auto)).astype(str)
    mapped = normalized.map(category_to_vector)
    values = mapped.to_numpy(dtype=object)
    missing_mask = mapped.isna().to_numpy()
    rows = np.empty((len(series), embedding_dim), dtype=np.float32)
    rows[missing_mask] = fallback_oov
    if (~missing_mask).any():
        rows[~missing_mask] = np.vstack([np.asarray(v, dtype=np.float32) for v in values[~missing_mask].tolist()])
    return rows


def _legacy_downsample_training_frame(train_full, cap, random_state):
    if cap <= 0 or len(train_full) <= cap:
        return train_full
    work = train_full.copy()
    work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
    work["period_ym"] = work["data_lancto"].dt.to_period("M").astype(str)
    work["no_conta_1d"] = work["no_conta_5d"].astype(str).str[0]
    work["stratum"] = work["period_ym"].fillna("unknown") + "|" + work["no_conta_1d"].fillna("?")
    total_rows = len(work)
    by_stratum = work.groupby("stratum", sort=False).size().reset_index(name="n")
    target = int(cap)
    by_stratum["quota_float"] = by_stratum["n"] * (target / total_rows)
    by_stratum["quota"] = np.floor(by_stratum["quota_float"]).astype(int)
    by_stratum["quota"] = by_stratum[["quota", "n"]].min(axis=1)
    remainder = max(target - int(by_stratum["quota"].sum()), 0)
    if remainder > 0:
        by_stratum["frac"] = by_stratum["quota_float"] - np.floor(by_stratum["quota_float"])
        by_stratum = by_stratum.sort_values(by=["frac", "n"], ascending=[False, False], kind="stable").reset_index(drop=True)
        quota_arr = by_stratum["quota"].to_numpy(dtype=np.int64, copy=True)
        n_arr = by_stratum["n"].to_numpy(dtype=np.int64, copy=False)
        for i in range(len(quota_arr)):
            if remainder <= 0:
                break
            if quota_arr[i] < n_arr[i]:
                quota_arr[i] += 1
                remainder -= 1
        by_stratum["quota"] = quota_arr
    quota_map = dict(zip(by_stratum["stratum"].astype(str).tolist(), by_stratum["quota"].astype(int).tolist()))
    parts = []
    for stratum, grp in work.groupby("stratum", sort=False):
        n_take = quota_map.get(str(stratum), 0)
        if n_take <= 0:
            continue
        parts.append(grp if n_take >= len(grp) else grp.sample(n=n_take, random_state=random_state))
    sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=random_state)
    sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
    return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


def _legacy_format_brl_number(value):
    if pd.isna(value):
        return ""
    us = f"{float(value):,.2f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


def _synthetic_training_frame(n: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.integers(pd.Timestamp("2024-01-01").value // 10**9, pd.Timestamp("2024-06-30").value // 10**9, size=n), unit="s").normalize()
    df = pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "data_lancto": dates,
            "no_conta_5d": rng.choice(["11001", "21002", "31003", "41004"], size=n),
            "mont_mi": rng.normal(size=n),
        }
    )
    df.loc[df.index[:7], "data_lancto"] = pd.NaT  # estrato de data invalida
    return df


def _embedding_dicts(dim: int = 10) -> tuple[dict, dict]:
    account_dict = {"embedding_dim": dim, "category_to_vector": {"OOV": [0.0] * dim, "AUTO": [0.0] * dim, "12345": [0.1] * dim, "10000": [0.1] * dim}}
    unit_dict = {"embedding_dim": dim, "category_to_vector": {"OOV": [0.0] * dim, "AUTO": [0.0] * dim, "A": [0.2] * dim, "ADM": [0.2] * dim}}
    return account_dict, unit_dict


def _dummy_scaler() -> Any:
    return lof.StandardScaler().fit(np.random.default_rng(0).normal(size=(20, len(lof.SCALAR_FEATURES))))


def _dias_dominance_panel(n: int = 2000, seed: int = 11) -> tuple[pd.DataFrame, np.ndarray]:
    """dias_ultimo em dias (exponencial, escala 365) e 20 montantes extremos plantados (|mont_mi_z| = 6)."""
    rng = np.random.default_rng(seed)
    train = pd.DataFrame(
        {
            "no_conta_5d": ["10000"] * n,
            "area_depto": ["ADM"] * n,
            "mont_mi": rng.normal(size=n),
            "mont_mi_z": rng.normal(size=n),
            "tipo_doc_hot": rng.integers(0, 2, size=n),
            "sin_data": rng.uniform(-1, 1, size=n),
            "cos_data": rng.uniform(-1, 1, size=n),
            "dias_ultimo": rng.exponential(scale=365.0, size=n).round(),
            "e_primeiro": np.zeros(n, dtype=int),
            "log1p_var_median_3m": rng.normal(0.3, 0.2, size=n),
        }
    )
    planted = np.arange(20)
    train.loc[planted, "mont_mi_z"] = np.where(planted % 2 == 0, 6.0, -6.0)
    train.loc[planted, "dias_ultimo"] = float(train["dias_ultimo"].median())
    return train, planted


class TestLof(unittest.TestCase):
    def test_normalize_category_series(self):
        """Verifica mapeamento de categoria nula e vazia para tokens padrao."""
        s = pd.Series([None, "   ", " ABC "], dtype=object)
        self.assertEqual(lof._normalize_category_series(s, True).tolist(), ["AUTO", "AUTO", "ABC"])
        self.assertEqual(lof._normalize_category_series(s, False).tolist(), ["OOV", "OOV", "ABC"])

    def test_to_float32_feature(self):
        """Verifica saneamento de NaN e infinitos para fill_value em float32."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = lof._to_float32_feature(s, fill_value=-7.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -7.0, -7.0, -7.0], dtype=np.float32), decimal=4)

    def test_extract_embedding_matrix(self):
        """Verifica mapeamento vetorizado com token conhecido, OOV e AUTO no fallback."""
        c2v = {
            "OOV": [0.0, 0.0, 0.0],
            "AUTO": [9.0, 9.0, 9.0],
            "A": [1.0, 2.0, 3.0],
        }
        series = pd.Series(["A", "", "X"])  # conhecido, AUTO, ausente
        out = lof._extract_embedding_matrix(series, {"embedding_dim": 3, "category_to_vector": c2v}, fill_auto=True)
        self.assertEqual(out.shape, (3, 3))
        assert_array_almost_equal(out[0], np.array([1.0, 2.0, 3.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[1], np.array([9.0, 9.0, 9.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[2], np.array([0.0, 0.0, 0.0], dtype=np.float32), decimal=4)

    def test_fit_feature_scaler_standardizes_all_scalars(self):
        """StandardScaler nas escalares (nao so em log1p_var_median_3m), com mont_mi_z em passthrough (identidade);
        desvio 0 -> escala 1; embeddings intactos."""
        df = TestLofAdditionalBranches()._base_df().loc[[0, 0, 0]].reset_index(drop=True)
        df["mont_mi_z"] = [0.0, 1.0, 2.0]
        df["dias_ultimo"] = [1.0, 30.0, 300.0]
        scaler = lof._fit_feature_scaler(df)
        self.assertEqual(scaler.n_features_in_, len(lof.SCALAR_FEATURES))
        self.assertEqual(float(scaler.scale_[lof.SCALAR_FEATURES.index("e_primeiro")]), 1.0)
        acc, unit = _embedding_dicts(2)
        X, _, _ = lof._prepare_model_matrix(df, acc, unit, scaler)
        n_scalar = len(lof.SCALAR_FEATURES)
        z_idx = lof.SCALAR_FEATURES.index("mont_mi_z")
        scaled_cols = [i for i in range(n_scalar) if i != z_idx]
        assert_array_almost_equal(X[:, scaled_cols].mean(axis=0), np.zeros(n_scalar - 1), decimal=5)
        assert_array_almost_equal(X[:, z_idx], np.array([0.0, 1.0, 2.0]), decimal=6)
        assert_array_almost_equal(X[:, lof.SCALAR_FEATURES.index("dias_ultimo")].std(), 1.0, decimal=5)
        assert_array_almost_equal(X[:, n_scalar : n_scalar + 2], np.full((3, 2), 0.1, dtype=np.float32), decimal=6)
        self.assertFalse(hasattr(lof, "ROBUST_SCALE_FEATURE"))
        with self.assertRaises(ValueError):
            lof._fit_feature_scaler(df.iloc[0:0])

    def test_lof_not_dominated_by_dias_ultimo(self):
        """Experimento do relatorio: sem padronizacao das escalares (antes: RobustScaler so em log1p_var_median_3m)
        os 20 maiores graus sao caudas de dias_ultimo; com o StandardScaler os montantes extremos plantados voltam ao topo."""
        train, planted = _dias_dominance_panel()
        acc, unit = _embedding_dicts()
        recall = {}
        for label, scaler in (("sem_padronizacao", None), ("standard_scaler", lof._fit_feature_scaler(train))):
            X_fit, _, _ = lof._prepare_model_matrix(train, acc, unit, scaler)
            model = lof._fit_lof(X_fit)
            top = np.argsort(np.asarray(model.negative_outlier_factor_))[: len(planted)]
            recall[label] = len(set(top.tolist()) & set(planted.tolist())) / len(planted)
        self.assertLessEqual(recall["sem_padronizacao"], 0.2)
        self.assertGreaterEqual(recall["standard_scaler"], 0.7)

    def test_resolve_algorithm_name(self):
        """Verifica mapeamento dos codigos de algoritmo para nomes do sklearn."""
        with patch("models._lof.LOF_ALGORITHM", 1):
            self.assertEqual(lof._resolve_algorithm_name(), "auto")
        with patch("models._lof.LOF_ALGORITHM", 2):
            self.assertEqual(lof._resolve_algorithm_name(), "ball_tree")
        with patch("models._lof.LOF_ALGORITHM", 3):
            self.assertEqual(lof._resolve_algorithm_name(), "brute")
        with patch("models._lof.LOF_ALGORITHM", 999):
            with self.assertRaises(ValueError):
                lof._resolve_algorithm_name()

    def test_downsample_training_frame(self):
        """Verifica amostragem estratificada com cap respeitado e proporcoes aproximadas por estrato."""
        df = pd.DataFrame(
            {
                "data_lancto": ["2024-01-01"] * 8 + ["2024-02-01"] * 2,
                "no_conta_5d": ["10000"] * 8 + ["20000"] * 2,
            }
        )
        with patch("models._lof.LOF_TRAINING_ROWS_CAP", 10):
            same = lof._downsample_training_frame(df)
            self.assertEqual(len(same), 10)
        with patch("models._lof.LOF_TRAINING_ROWS_CAP", 5):
            sampled = lof._downsample_training_frame(df)
            self.assertEqual(len(sampled), 5)
            sampled["stratum"] = pd.to_datetime(sampled["data_lancto"]).dt.to_period("M").astype(str) + "|" + sampled["no_conta_5d"].str[0]
            counts = sampled["stratum"].value_counts(normalize=True)
            self.assertGreater(counts.max(), 0.5)

    def test_stratum_labels_treat_invalid_date_and_null_account(self):
        df = pd.DataFrame({"data_lancto": [pd.NaT, "2024-03-05", "2024-03-06"], "no_conta_5d": ["11001", None, "21002"]})
        self.assertEqual(lof._stratum_labels(df).tolist(), ["unknown|1", "2024-03|?", "2024-03|2"])

    def test_prepare_reference_keys_nan_amount_and_null_account(self):
        df = pd.DataFrame({"no_conta_5d": pd.Series(["11001", None, " 21002 "], dtype=object), "area_depto": ["ADM", None, ""], "mont_mi": [5.0, np.nan, -2.0]})
        out = lof._prepare_reference_keys(df)
        self.assertEqual(out["sign"].tolist(), ["positive", None, "negative"])
        self.assertEqual(out["no_conta_5d"].tolist(), ["11001", None, "21002"])
        self.assertEqual(out["no_conta_1d"].tolist(), ["1", None, "2"])
        self.assertEqual(out["area_depto"].tolist(), ["ADM", "AUTO", "AUTO"])

    def test_collect_training_metadata(self):
        """Verifica metadados de periodo e estatisticas globais para serie conhecida."""
        df = pd.DataFrame({"data_lancto": ["2024-01-01", "2024-01-03"], "mont_mi": [10.0, 20.0]})
        meta = lof._collect_training_metadata(df)
        self.assertEqual(meta["training_period_start"], "2024-01-01")
        self.assertEqual(meta["training_period_end"], "2024-01-03")
        self.assertAlmostEqual(meta["global_avg"], 15.0, places=4)
        self.assertAlmostEqual(meta["global_median"], 15.0, places=4)

    def test_compute_degree_stats(self):
        """Verifica estatisticas e percentis com tratamento de array vazio e valores nao finitos."""
        stats = lof._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["p50"], 1.5, places=4)
        empty = lof._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)
        self.assertEqual(empty["max"], 0.0)


class TestLofMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._lof.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                lof.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._lof.TRAIN_PATH", fake_train):
                with patch("models._lof.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        lof.main()


class TestLofAdditionalBranches(unittest.TestCase):
    def _base_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E"],
                "no_doc": ["D"],
                "tipo_doc": ["T"],
                "no_conta_5d": ["12345"],
                "area_depto": ["A"],
                "data_lancto": ["2026-01-01"],
                "log1p_var_median_3m": [0.1],
                "mont_mi_z": [0.0],
                "tipo_doc_hot": [0],
                "sin_data": [0.1],
                "cos_data": [0.9],
                "dias_ultimo": [1.0],
                "e_primeiro": [0],
                "mont_mi": [10.0],
            }
        )

    def test_validate_required_columns_missing_mont_variants(self):
        df = self._base_df().drop(columns=["mont_mi_z"], errors="ignore")
        with self.assertRaises(KeyError):
            lof._validate_required_columns(df, "painel")
        # sem fallback para o winsorizado: mont_mi_wz nao substitui mont_mi_z
        with self.assertRaises(KeyError) as ctx:
            lof._validate_required_columns(df.assign(mont_mi_wz=0.0), "painel_train")
        self.assertIn("mont_mi_z", str(ctx.exception))
        self.assertNotIn("mont_mi_wz", lof.LOAD_COLUMNS)

    def test_prepare_reference_keys_raises_without_mont_columns(self):
        df = pd.DataFrame({"no_conta_5d": ["12345"], "area_depto": ["A"]})
        with self.assertRaises(KeyError):
            lof._prepare_reference_keys(df)

    def test_load_embedding_dictionary_error_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "d.json"

            p.write_text(json.dumps({"x": 1}), encoding="utf-8")
            with self.assertRaises(KeyError):
                lof._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"AUTO": [0.0]}}), encoding="utf-8")
            with self.assertRaises(KeyError):
                lof._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"OOV": "bad", "AUTO": [0.0]}}), encoding="utf-8")
            with self.assertRaises(TypeError):
                lof._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"OOV": [0.0], "AUTO": [0.0, 1.0]}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                lof._load_embedding_dictionary(p, "f")

    def test_load_iqr_dictionary_error_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "iqr.json"
            p.write_text(json.dumps({"rows": [{"no_conta_5d": "1"}], "rows_no_conta_1d": []}), encoding="utf-8")
            with self.assertRaises(KeyError):
                lof._load_iqr_dictionary(p)

            p.write_text(
                json.dumps(
                    {
                        "rows": [{"no_conta_5d": "1", "area_depto": "A", "sign": "positive", "avg": 1.0, "median": 1.0}],
                        "rows_no_conta_1d": [{"no_conta_1d": "1"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(KeyError):
                lof._load_iqr_dictionary(p)

    def test_build_global_reference_stats_empty(self):
        avg, med = lof._build_global_reference_stats(pd.DataFrame({"mont_mi": [np.nan]}))
        self.assertEqual((avg, med), (0.0, 0.0))

    def test_fit_lof_passes_leaf_size_only_for_ball_tree(self):
        class _DummyLOF:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            def fit(self, X):
                self.fitted = np.asarray(X)
                self.negative_outlier_factor_ = -np.ones(len(X), dtype=np.float32)
                return self

        with patch("models._lof.LocalOutlierFactor", _DummyLOF), patch("models._lof.LOF_ALGORITHM", 2):
            model = lof._fit_lof(np.zeros((3, 2), dtype=np.float32))
            model_any = cast(Any, model)
            self.assertIn("leaf_size", model_any.kwargs)

        with patch("models._lof.LocalOutlierFactor", _DummyLOF), patch("models._lof.LOF_ALGORITHM", 3):
            model = lof._fit_lof(np.zeros((3, 2), dtype=np.float32))
            model_any = cast(Any, model)
            self.assertNotIn("leaf_size", model_any.kwargs)

    def test_predict_lof_threshold_and_labels(self):
        df = self._base_df().loc[np.arange(1).repeat(3)].reset_index(drop=True)
        df["no_conta_1d"] = "1"
        df["sign"] = "positive"
        # Linhas distintas: o score so pontua as linhas distintas da matriz (dedup) e o modelo falso devolve 3 valores.
        df["mont_mi_z"] = [0.0, 1.0, 2.0]
        account_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "12345": [0.1] * 10}}
        unit_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "A": [0.2] * 10}}
        scaler = lof._fit_feature_scaler(df)

        class _Model:
            offset_ = -0.5
            def score_samples(self, X):
                _ = X
                return np.array([-0.1, -0.8, -0.6], dtype=np.float64)

        out, thr = lof._predict_lof(cast(Any, _Model()), df.copy(), account_dict, unit_dict, scaler)
        self.assertAlmostEqual(thr, 0.5, places=6)
        self.assertEqual(out["atipico"].tolist(), [0, 1, 1])
        # score-only: threshold do artefato (payload["threshold_degree"]) prevalece sobre -offset_
        out2, thr2 = lof._predict_lof(cast(Any, _Model()), df.copy(), account_dict, unit_dict, scaler, threshold_degree=0.7)
        self.assertAlmostEqual(thr2, 0.7, places=6)
        self.assertEqual(out2["atipico"].tolist(), [0, 1, 0])

    def test_predict_lof_empty_panel_does_not_call_scaler(self):
        account_dict, unit_dict = _embedding_dicts(2)
        scaler = MagicMock()

        class _Model:
            offset_ = -0.5

            def score_samples(self, X):
                raise AssertionError("score_samples nao deve ser chamado com painel vazio")

        out, thr = lof._predict_lof(cast(Any, _Model()), self._base_df().iloc[0:0].copy(), account_dict, unit_dict, scaler)
        scaler.transform.assert_not_called()
        self.assertEqual(len(out), 0)
        self.assertAlmostEqual(thr, 0.5)

    def test_predict_lof_batches_match_full_and_validate_size(self):
        """Verifica que o score em lotes (matriz montada uma vez) reproduz o score completo e valida o retorno."""
        df = self._base_df().loc[np.arange(1).repeat(7)].reset_index(drop=True)
        df["mont_mi_z"] = np.linspace(-1.0, 1.0, 7)
        account_dict = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0] * 2, "AUTO": [0.0] * 2, "12345": [0.1] * 2}}
        unit_dict = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0] * 2, "AUTO": [0.0] * 2, "A": [0.2] * 2}}
        scaler = lof._fit_feature_scaler(df)

        class _Model:
            offset_ = -0.5
            def score_samples(self, X):
                return -np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1)

        with patch("models._lof.LOF_SCORE_BATCH_SIZE", 3):
            out_batch, _ = lof._predict_lof(cast(Any, _Model()), df.copy(), account_dict, unit_dict, scaler)
        X_full, _, _ = lof._prepare_model_matrix(df, account_dict, unit_dict, scaler)
        expected = (-_Model().score_samples(X_full)).astype(np.float32)
        assert_array_almost_equal(out_batch["atipico_degree"].to_numpy(dtype=np.float32), expected, decimal=6)

        class _Broken:
            offset_ = -0.5
            def score_samples(self, X):
                return np.zeros(len(X) + 1)

        with self.assertRaises(ValueError):
            lof._predict_lof(cast(Any, _Broken()), df.copy(), account_dict, unit_dict, scaler)

    def test_fit_lof_requires_novelty(self):
        with patch("models._lof.LOF_NOVELTY", False):
            with self.assertRaises(ValueError):
                lof._fit_lof(np.zeros((3, 2), dtype=np.float32))

    def test_validate_required_columns_requires_feature_columns(self):
        df = self._base_df().drop(columns=["dias_ultimo"])
        with self.assertRaises(KeyError):
            lof._validate_required_columns(df, "painel")
        with self.assertRaises(KeyError):
            lof._validate_required_columns(self._base_df().drop(columns=["mont_mi"]), "painel")
        lof._validate_required_columns(self._base_df(), "painel")


class TestLofVectorizedEquivalence(unittest.TestCase):
    """Otimizacoes devem ser numericamente identicas as implementacoes anteriores."""

    def test_normalize_category_series_matches_scalar(self):
        series = pd.Series([" A ", "", None, np.nan, 12345, 1.5, pd.NA, "  ", "x y"], dtype=object)
        for fill_auto in (True, False):
            expected = series.map(lambda v: _legacy_normalize_category(v, fill_auto)).tolist()
            self.assertEqual(lof._normalize_category_series(series, fill_auto).tolist(), expected)
        cat = pd.Series(["B", None, ""], dtype="category")
        self.assertEqual(lof._normalize_category_series(cat, True).tolist(), ["B", "AUTO", "AUTO"])

    def test_extract_embedding_matrix_matches_legacy(self):
        rng = np.random.default_rng(3)
        c2v = {tok: [float(x) for x in rng.normal(size=4)] for tok in ["OOV", "AUTO", "A", "B", "C"]}
        series = pd.Series(["A", "B", "", None, "Z", " C ", "A", np.nan] * 25, dtype=object)
        for fill_auto in (True, False):
            legacy = _legacy_extract_embedding_matrix(series, c2v, 4, fill_auto)
            new = lof._extract_embedding_matrix(series, {"embedding_dim": 4, "category_to_vector": c2v}, fill_auto=fill_auto)
            self.assertEqual(new.dtype, np.float32)
            assert_array_almost_equal(new, legacy, decimal=7)
        # dicionario carregado do disco ja traz tokens/matrix e produz o mesmo resultado
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "d.json"
            p.write_text(json.dumps({"category_to_vector": c2v}), encoding="utf-8")
            loaded = lof._load_embedding_dictionary(p, "f")
        self.assertIn("tokens", loaded)
        self.assertEqual(loaded["matrix"].shape, (5, 4))
        self.assertEqual(len(loaded["sha256"]), 64)
        assert_array_almost_equal(
            lof._extract_embedding_matrix(series, loaded, fill_auto=False),
            _legacy_extract_embedding_matrix(series, c2v, 4, False),
            decimal=7,
        )

    def test_extract_embedding_matrix_raises_on_dim_mismatch(self):
        with self.assertRaises(ValueError):
            lof._extract_embedding_matrix(pd.Series(["A"]), {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0], "A": [1.0]}}, fill_auto=False)

    def test_downsample_training_frame_matches_legacy(self):
        df = _synthetic_training_frame()
        for cap in (50, 123, 399):
            with patch("models._lof.LOF_TRAINING_ROWS_CAP", cap):
                new = lof._downsample_training_frame(df)
            legacy = _legacy_downsample_training_frame(df, cap, lof.LOF_RANDOM_STATE).drop(columns=["no_conta_1d"], errors="ignore")
            self.assertEqual(len(new), cap)
            pd.testing.assert_frame_equal(new.reset_index(drop=True), legacy.reset_index(drop=True))
        with patch("models._lof.LOF_TRAINING_ROWS_CAP", 1000):
            self.assertIs(lof._downsample_training_frame(df), df)

    def test_stratified_sample_respects_cap_and_is_deterministic(self):
        """Amostra do diagnostico: <= cap, deterministica pela seed, subconjunto na ordem original; sem cap = proprio df."""
        df = _synthetic_training_frame()
        for cap in (1, 37, 250):
            first = lof._stratified_sample(df, cap, lof.LOF_RANDOM_STATE)
            second = lof._stratified_sample(df, cap, lof.LOF_RANDOM_STATE)
            self.assertEqual(len(first), cap)
            pd.testing.assert_frame_equal(first, second)
            positions = pd.Index(df["id"]).get_indexer(first["id"])
            self.assertTrue((positions >= 0).all())  # subconjunto do painel
            self.assertTrue(np.all(np.diff(positions) > 0))  # ordem original preservada
        self.assertFalse(lof._stratified_sample(df, 37, lof.LOF_RANDOM_STATE)["id"].equals(lof._stratified_sample(df, 37, lof.LOF_RANDOM_STATE + 1)["id"]))
        for cap in (0, -1, len(df), len(df) + 1):
            self.assertIs(lof._stratified_sample(df, cap, lof.LOF_RANDOM_STATE), df)
        # O ajuste do modelo final segue identico: _downsample_training_frame = _stratified_sample(LOF_TRAINING_ROWS_CAP)
        with patch("models._lof.LOF_TRAINING_ROWS_CAP", 123):
            pd.testing.assert_frame_equal(lof._downsample_training_frame(df), lof._stratified_sample(df, 123, lof.LOF_RANDOM_STATE))

    def test_format_brl_series_matches_legacy(self):
        series = pd.Series([0.0, 1.5, -1234567.891, np.nan, 1e12, 0.005, -0.5, None], dtype=object)
        expected = series.map(_legacy_format_brl_number).tolist()
        self.assertEqual(lof._format_brl_series(series).tolist(), expected)
        self.assertEqual(expected[2], "-1.234.567,89")

    def test_build_global_reference_stats_uses_raw_amount(self):
        df = pd.DataFrame({"mont_mi": [1.0, 3.0], "mont_mi_w": [100.0, 300.0]})
        self.assertEqual(lof._build_global_reference_stats(df), (2.0, 2.0))
        self.assertEqual(lof.REFERENCE_BASE_COLUMN, "mont_mi")


def _persist_dummy(tmp: Path, offset: float = -0.5) -> tuple[Path, Path]:
    model_path = tmp / "lof.joblib"
    meta_path = tmp / "lof_meta.json"
    with patch("models._lof.MODEL_ARTIFACTS_DIR", tmp), patch("models._lof.MODEL_PATH", model_path), patch("models._lof.MODEL_META_PATH", meta_path):
        lof._persist_model(
            model=cast(Any, types.SimpleNamespace(offset_=offset)),
            feature_scaler=_dummy_scaler(),
            feature_names=[f"f{i}" for i in range(27)],
            embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
            training_meta={"training_rows_total": 1000, "training_rows_fit": 800, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30", "global_avg": 12.5, "global_median": 9.0},
            embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
            embedding_hashes={"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64},
            holdout_diagnostics=lof._holdout_diagnostics_block(enabled=True, threshold_train_only=0.5, threshold_test_calibrated=0.6, anomaly_rate_test=0.05, n_test=40),
        )
    return model_path, meta_path


class TestLofScoreOnly(unittest.TestCase):
    def test_persist_model_rejects_non_finite_threshold(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                _persist_dummy(Path(tmpdir), offset=np.nan)

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que payload e meta persistem as chaves exigidas pelo modo score-only (schema 2)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _persist_dummy(Path(tmpdir))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)

        for obj in (payload, meta):
            self.assertEqual(obj["score_only_schema_version"], lof.SCORE_ONLY_SCHEMA_VERSION)
            self.assertGreaterEqual(obj["score_only_schema_version"], 2)
            self.assertAlmostEqual(obj["threshold_degree"], 0.5, places=8)
            self.assertAlmostEqual(obj["global_avg"], 12.5, places=8)
            self.assertAlmostEqual(obj["global_median"], 9.0, places=8)
            self.assertEqual(obj["reference_base_column"], "mont_mi")
            self.assertEqual(obj["embedding_dict_sha256"], {"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64})
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertEqual(meta["training_rows_fit"], 800)
        self.assertAlmostEqual(payload["contamination"], float(lof.LOF_CONTAMINATION))
        self.assertIsInstance(payload["feature_scaler"], lof.StandardScaler)
        self.assertEqual(payload["scaled_feature_names"], lof.SCALAR_FEATURES)
        self.assertNotIn("scaler", payload)
        self.assertNotIn("fill_values", payload)
        self.assertEqual(meta["feature_scaling"]["method"], "StandardScaler")
        self.assertEqual(meta["feature_scaling"]["features_scaled"], [f for f in lof.SCALAR_FEATURES if f != "mont_mi_z"])
        self.assertEqual(meta["feature_scaling"]["passthrough_features"], ["mont_mi_z"])
        self.assertTrue(meta["holdout_diagnostics"]["enabled"])
        self.assertAlmostEqual(meta["holdout_diagnostics"]["threshold_delta_rel"], 0.2)
        self.assertEqual(lof._resolve_algorithm_name(), "brute")
        self.assertNotIn("leaf_size", meta["parameters"])  # brute: leaf_size nao se aplica

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que artefato antigo (sem score_only_schema_version) falha pedindo retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_dummy(tmp)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            meta.pop("score_only_schema_version", None)
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

            score = tmp / "score.parquet"
            dict_iqr = tmp / "dict_iqr.json"
            dict_acc = tmp / "dict_account.json"
            dict_unit = tmp / "dict_unit.json"
            for p in [score, dict_iqr, dict_acc, dict_unit]:
                p.write_text("ok", encoding="utf-8")

            with (
                patch("models._lof.MODEL_PATH", model_path),
                patch("models._lof.MODEL_META_PATH", meta_path),
                patch("models._lof.SCORE_PATH", score),
                patch("models._lof.DICT_IQR_PATH", dict_iqr),
                patch("models._lof.DICT_ACCOUNT_IK_PATH", dict_acc),
                patch("models._lof.DICT_UNIT_IK_PATH", dict_unit),
                patch("models._lof.get_general_logger", return_value=MagicMock()),
                patch("models._lof.get_drift_logger", return_value=MagicMock()),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    lof.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        with patch("models._lof.MODEL_PATH", Path("/nonexistent/lof.joblib")):
            with self.assertRaises(FileNotFoundError):
                lof.score_pipeline()

    def test_main_dispatches_by_mode(self):
        """Padrao: train_pipeline e depois score_pipeline; score_only so pontua; train_only so treina."""
        calls: list[str] = []
        with (
            patch("models._lof.train_pipeline", side_effect=lambda: calls.append("train")),
            patch("models._lof.score_pipeline", side_effect=lambda: calls.append("score")),
        ):
            lof.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            lof.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            lof.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                lof.main(score_only=True, train_only=True)
        calls.clear()
        with (
            patch("models._lof.train_pipeline", side_effect=lambda: calls.append("train")),
            patch("models._lof.score_pipeline", side_effect=lambda: calls.append("score")),
            patch("models._lof.recalibrate_pipeline", side_effect=lambda: calls.append("recalibrate")),
        ):
            lof.main(recalibrate=True)
            self.assertEqual(calls, ["recalibrate"])
            for flags in ({"score_only": True}, {"train_only": True}):
                with self.assertRaises(ValueError):
                    lof.main(recalibrate=True, **flags)


class _FakeLofModel:
    """LOF falso e deterministico (distancia ao centro do ajuste); offset_ no quantil 1-contamination."""

    def __init__(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.center_ = X.mean(axis=0)
        self.negative_outlier_factor_ = self.score_samples(X).astype(np.float32)
        self.offset_ = np.percentile(self.negative_outlier_factor_, 100.0 * float(lof.LOF_CONTAMINATION))

    def score_samples(self, X):
        return -np.linalg.norm(np.asarray(X, dtype=np.float64) - self.center_, axis=1)


def _pipeline_panel(n: int, start: str, end: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, size=n), unit="s").normalize()
    mont = rng.normal(100.0, 30.0, size=n)
    return pd.DataFrame(
        {
            "id": [f"{seed}-{i}" for i in range(n)],
            "emp": ["E1"] * n,
            "no_doc": [f"D{i}" for i in range(n)],
            "tipo_doc": ["AA"] * n,
            "no_conta_5d": rng.choice(["10000", "20000"], size=n),
            "area_depto": rng.choice(["ADM", "FIN"], size=n),
            "data_lancto": dates,
            "mont_mi": mont,
            "mont_mi_z": (mont - 100.0) / 30.0,
            "tipo_doc_hot": rng.integers(0, 2, size=n),
            "sin_data": np.sin(np.arange(n)),
            "cos_data": np.cos(np.arange(n)),
            "dias_ultimo": rng.integers(1, 30, size=n).astype(float),
            "e_primeiro": rng.integers(0, 2, size=n),
            "log1p_var_median_3m": rng.normal(0.0, 0.2, size=n),
        }
    )


class TestLofHoldoutDiagnostics(unittest.TestCase):
    """Diagnostico fora da amostra: auxiliar so no painel_train, final em train+test, score independente da flag."""

    def _run(self, holdout_enabled: bool, n_train: int = 60, extra: tuple = ()) -> tuple[list[int], dict, pd.DataFrame]:
        """Treino (sem painel_score) + score pelo main() padrao; `extra` sao patches adicionais."""
        train = _pipeline_panel(n_train, "2025-01-01", "2025-09-30", seed=1)
        test = _pipeline_panel(25, "2025-10-01", "2025-12-31", seed=2)
        score = _pipeline_panel(30, "2026-01-01", "2026-03-31", seed=3)
        emb = {"OOV": [0.0, 0.0], "AUTO": [0.0, 0.0], "10000": [0.3, -0.2], "20000": [-0.1, 0.4], "ADM": [0.2, 0.1], "FIN": [-0.3, 0.2]}
        fit_rows: list[int] = []

        def _spy_fit(X):
            fit_rows.append(int(X.shape[0]))
            return _FakeLofModel(X)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_path = tmp / "emb.json"
            dict_path.write_text(json.dumps({"category_to_vector": emb}), encoding="utf-8")
            iqr_path = tmp / "dict_iqr.json"
            iqr_path.write_text(
                json.dumps(
                    {
                        "rows": [{"no_conta_5d": "10000", "area_depto": "ADM", "sign": "positive", "avg": 100.0, "median": 99.0}],
                        "rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "avg": 90.0, "median": 91.0}],
                    }
                ),
                encoding="utf-8",
            )
            score_path = tmp / "painel_score.parquet"
            score.to_parquet(score_path, index=False)
            with (
                patch("models._lof._load_panels", return_value=(train.copy(), test.copy())),
                patch("models._lof.SCORE_PATH", score_path),
                patch("models._lof._fit_lof", side_effect=_spy_fit),
                patch("models._lof.HOLDOUT_DIAGNOSTICS", holdout_enabled),
                patch("models._lof.LOF_TRAINING_ROWS_CAP", 0),
                patch("models._lof.DICT_ACCOUNT_IK_PATH", dict_path),
                patch("models._lof.DICT_UNIT_IK_PATH", dict_path),
                patch("models._lof.DICT_IQR_PATH", iqr_path),
                patch("models._lof.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._lof.MODEL_PATH", tmp / "lof.joblib"),
                patch("models._lof.MODEL_META_PATH", tmp / "lof_meta.json"),
                patch("models._lof.OUTPUT_DIR", tmp),
                patch("models._lof.OUTPUT_CSV_PATH", tmp / "lof.csv"),
                patch("models._lof.OUTPUT_PARQUET_PATH", tmp / "lof.parquet"),
                patch("models._lof.get_general_logger"),
                patch("models._lof.get_drift_logger"),
                patch("models._lof.log_execution_event"),
                patch("models._lof.log_drift_event"),
                ExitStack() as stack,
            ):
                for extra_patch in extra:
                    stack.enter_context(extra_patch)
                lof.main()
            meta = json.loads((tmp / "lof_meta.json").read_text(encoding="utf-8"))
            output = pd.read_parquet(tmp / "lof.parquet")
        return fit_rows, meta, output

    def test_auxiliary_fit_uses_only_train_rows_and_final_uses_train_plus_test(self):
        fit_rows, meta, _ = self._run(holdout_enabled=True)
        self.assertEqual(fit_rows, [60, 85])  # auxiliar (so painel_train) e final (train+test)
        block = meta["holdout_diagnostics"]
        self.assertTrue(block["enabled"])
        self.assertIsNone(block["skipped_reason"])
        self.assertEqual(block["n_test"], 25)
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
            self.assertIsNotNone(block[key])
        self.assertNotEqual(block["threshold_train_only"], meta["threshold_degree"])
        # Caps nao atingidos: painel_train e painel_test inteiros (mesmo diagnostico de antes da amostragem).
        self.assertEqual((block["train_rows_total"], block["train_rows_used"]), (60, 60))
        self.assertEqual((block["test_rows_total"], block["test_rows_scored"]), (25, 25))
        self.assertEqual(block["sampling_seed"], int(lof.LOF_RANDOM_STATE))
        self.assertEqual(block["train_rows_cap"], int(lof.LOF_HOLDOUT_TRAIN_CAP))
        self.assertEqual(block["test_sample_cap"], int(lof.LOF_HOLDOUT_TEST_SAMPLE))

    def test_holdout_caps_sample_train_and_test_and_meta_records_sizes(self):
        """Caps do diagnostico atingidos: auxiliar em LOF_HOLDOUT_TRAIN_CAP linhas, LOF_HOLDOUT_TEST_SAMPLE pontuadas.

        O ajuste final (train+test, LOF_TRAINING_ROWS_CAP), o threshold de decisao e o score nao mudam.
        """
        caps = (patch("models._lof.LOF_HOLDOUT_TRAIN_CAP", 40), patch("models._lof.LOF_HOLDOUT_TEST_SAMPLE", 10))
        fit_rows, meta, out = self._run(holdout_enabled=True, extra=caps)
        self.assertEqual(fit_rows, [40, 85])
        block = meta["holdout_diagnostics"]
        self.assertEqual((block["train_rows_total"], block["train_rows_used"]), (60, 40))
        self.assertEqual((block["test_rows_total"], block["test_rows_scored"]), (25, 10))
        self.assertEqual(block["n_test"], 10)
        self.assertEqual((block["train_rows_cap"], block["test_sample_cap"]), (40, 10))
        self.assertEqual(block["sampling_seed"], int(lof.LOF_RANDOM_STATE))
        self.assertIn("estratificadas", block["sampling"])
        self.assertIn("test_rows_scored=10/25", lof._format_holdout_log(block))
        # Deterministico: mesma seed -> mesmo diagnostico.
        _, meta_again, _ = self._run(holdout_enabled=True, extra=(patch("models._lof.LOF_HOLDOUT_TRAIN_CAP", 40), patch("models._lof.LOF_HOLDOUT_TEST_SAMPLE", 10)))
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "n_test", "test_rows_scored"]:
            self.assertEqual(meta_again["holdout_diagnostics"][key], block[key])
        _, meta_off, out_off = self._run(holdout_enabled=False)
        self.assertEqual(meta["threshold_degree"], meta_off["threshold_degree"])
        pd.testing.assert_frame_equal(out.reset_index(drop=True), out_off.reset_index(drop=True))

    def test_disabled_skips_auxiliary_fit(self):
        fit_rows, meta, _ = self._run(holdout_enabled=False)
        self.assertEqual(fit_rows, [85])
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNone(meta["holdout_diagnostics"]["anomaly_rate_test"])
        for key in ["sampling_seed", "train_rows_used", "test_rows_total", "test_rows_scored"]:
            self.assertIsNone(meta["holdout_diagnostics"][key])

    def test_small_train_panel_skips_diagnostic_without_aborting(self):
        with patch("builtins.print") as print_mock:
            fit_rows, meta, _ = self._run(holdout_enabled=True, n_train=10)
        self.assertEqual(fit_rows, [35])  # so o ajuste final
        self.assertIn("n_neighbors + 1", meta["holdout_diagnostics"]["skipped_reason"])
        self.assertTrue(any("AVISO" in str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self.assertEqual(meta["holdout_diagnostics"]["train_rows_used"], 10)
        self.assertEqual(meta["holdout_diagnostics"]["test_rows_scored"], 0)

    def test_score_is_identical_with_flag_on_or_off(self):
        _, meta_on, out_on = self._run(holdout_enabled=True)
        _, meta_off, out_off = self._run(holdout_enabled=False)
        self.assertEqual(meta_on["threshold_degree"], meta_off["threshold_degree"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on.reset_index(drop=True), out_off.reset_index(drop=True))


def _runtime_patches(root: Path, drift_mock: MagicMock) -> list[Any]:
    art = root / "model_artifacts"
    proc = root / "input" / "processed"
    out = root / "output"
    targets = {
        "TRAIN_PATH": proc / "painel_train.parquet",
        "TEST_PATH": proc / "painel_test.parquet",
        "SCORE_PATH": proc / "painel_score.parquet",
        "DICT_IQR_PATH": art / "dict_iqr.json",
        "DICT_ACCOUNT_IK_PATH": art / "dict_account_ik.json",
        "DICT_UNIT_IK_PATH": art / "dict_unit_ik.json",
        "DICT_ACCOUNT_IK_TRAIN_PATH": art / "dict_account_ik_train.json",
        "DICT_UNIT_IK_TRAIN_PATH": art / "dict_unit_ik_train.json",
        "MODEL_ARTIFACTS_DIR": art,
        "MODEL_PATH": art / "lof.joblib",
        "MODEL_META_PATH": art / "lof_meta.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "lof.csv",
        "OUTPUT_PARQUET_PATH": out / "lof.parquet",
    }
    patches = [patch(f"models._lof.{name}", value) for name, value in targets.items()]
    patches += [
        patch("models._lof.get_general_logger", return_value=MagicMock()),
        patch("models._lof.get_drift_logger", return_value=MagicMock()),
        patch("models._lof.log_drift_event", drift_mock),
    ]
    return patches


class TestLofRuntimeScoreOnly(unittest.TestCase):
    """Treino real + score-only em runtime sintetico (fixture de tests/_score_only_fixture.py)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="lof_rt_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        with ExitStack() as stack:
            for p in _runtime_patches(cls.base_root, MagicMock()):
                stack.enter_context(p)
            lof.main()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    def _score_only(self, root: Path, *extra: Any) -> MagicMock:
        drift = MagicMock()
        with ExitStack() as stack:
            for p in [*_runtime_patches(root, drift), *extra]:
                stack.enter_context(p)
            lof.score_pipeline()
        return drift

    def test_artifact_has_scaler_hashes_and_holdout(self):
        payload = joblib.load(self.base_root / "model_artifacts" / "lof.joblib")
        meta = json.loads((self.base_root / "model_artifacts" / "lof_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["feature_scaler"].n_features_in_, len(lof.SCALAR_FEATURES))
        self.assertEqual(len(payload["embedding_dict_sha256"]["dict_unit_ik"]), 64)
        self.assertTrue(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNotNone(meta["holdout_diagnostics"]["anomaly_rate_test"])
        self.assertIsNotNone(meta["holdout_diagnostics"]["threshold_test_calibrated"])

    def test_contamination_change_warns_and_drift_logs_artifact_value(self):
        root = self._copy_root("contam")
        artifact_contamination = float(joblib.load(root / "model_artifacts" / "lof.joblib")["contamination"])
        with patch("builtins.print") as print_mock:
            drift = self._score_only(root, patch("models._lof.LOF_CONTAMINATION", 0.10))
        printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
        self.assertIn("AVISO", printed)
        extra = drift.call_args.kwargs["extra"]
        self.assertEqual(extra["contamination"], artifact_contamination)
        self.assertEqual(extra["config_contamination"], 0.10)

    def test_score_only_fails_when_ik_dict_changes(self):
        root = self._copy_root("swap")
        dict_path = root / "model_artifacts" / "dict_account_ik.json"
        payload = json.loads(dict_path.read_text(encoding="utf-8"))
        payload["category_to_vector"]["11001"] = [v + 1.0 for v in payload["category_to_vector"]["11001"]]
        dict_path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(RuntimeError) as ctx:
            with patch("sys.stderr"):
                self._score_only(root)
        self.assertIn("dict_account_ik", str(ctx.exception))

    def test_score_only_empty_panel_overwrites_output_with_empty(self):
        """Painel de score vazio: nao chama o scaler e sobrescreve output/lof.* com saida vazia (sem output antigo)."""
        root = self._copy_root("empty")
        score_path = root / "input" / "processed" / "painel_score.parquet"
        pd.read_parquet(score_path).iloc[0:0].to_parquet(score_path, index=False)
        out_parquet = root / "output" / "lof.parquet"
        out_csv = root / "output" / "lof.csv"
        self.assertGreater(len(pd.read_parquet(out_parquet)), 0)  # saida antiga do treino
        self._score_only(root)
        self.assertEqual(len(pd.read_parquet(out_parquet)), 0)
        self.assertEqual(len(pd.read_csv(out_csv, sep=";")), 0)

    def _main(self, root: Path, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in _runtime_patches(root, MagicMock()):
                stack.enter_context(p)
            lof.main(**kwargs)

    def test_train_only_without_score_panel(self):
        """--train-only treina e persiste o artefato sem painel_score e sem gravar saidas nem contagens do score."""
        root = self._copy_root("train_only")
        (root / "input" / "processed" / "painel_score.parquet").unlink()
        for path in (root / "model_artifacts" / "lof.joblib", root / "model_artifacts" / "lof_meta.json", root / "output" / "lof.parquet", root / "output" / "lof.csv"):
            path.unlink()
        self._main(root, train_only=True)
        self.assertTrue((root / "model_artifacts" / "lof.joblib").exists())
        self.assertFalse((root / "output" / "lof.parquet").exists())
        meta = json.loads((root / "model_artifacts" / "lof_meta.json").read_text(encoding="utf-8"))
        for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
            self.assertNotIn(key, meta)
        self.assertNotIn("painel_score", json.dumps(meta))

    def test_train_only_then_score_only_matches_default(self):
        default_root = self._copy_root("default_run")
        split_root = self._copy_root("split_run")
        (split_root / "output" / "lof.parquet").unlink()
        self._main(default_root)
        self._main(split_root, train_only=True)
        self.assertFalse((split_root / "output" / "lof.parquet").exists())
        self._main(split_root, score_only=True)
        expected = pd.read_parquet(default_root / "output" / "lof.parquet")
        actual = pd.read_parquet(split_root / "output" / "lof.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual((split_root / "output" / "lof.csv").read_bytes(), (default_root / "output" / "lof.csv").read_bytes())


def _heavy_tail_panel(n: int, seed: int, n_plant: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Painel sintetico: mont_mi_z ~ N(0,1) (regua robusta), 0.5% de cauda com |z| em [200, 5000] e, opcionalmente,
    n_plant desvios moderados plantados (|z| ~ U(4, 6), demais features tipicas)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    tail = rng.random(n) < 0.005
    z[tail] = rng.choice([-1.0, 1.0], int(tail.sum())) * np.exp(rng.uniform(np.log(200.0), np.log(5000.0), int(tail.sum())))
    planted = rng.choice(np.flatnonzero(~tail), n_plant, replace=False) if n_plant else np.array([], dtype=int)
    z[planted] = rng.choice([-1.0, 1.0], n_plant) * rng.uniform(4.0, 6.0, n_plant)
    df = pd.DataFrame(
        {
            "no_conta_5d": ["10000"] * n,
            "area_depto": ["ADM"] * n,
            "mont_mi": 100.0 + 10.0 * z,
            "mont_mi_z": z,
            "tipo_doc_hot": (rng.random(n) < 0.7).astype(float),
            "sin_data": np.sin(rng.uniform(0, 2 * np.pi, n)),
            "cos_data": np.cos(rng.uniform(0, 2 * np.pi, n)),
            "dias_ultimo": rng.exponential(30.0, n).round(),
            "e_primeiro": (rng.random(n) < 0.05).astype(float),
            "log1p_var_median_3m": rng.normal(0.0, 0.3, n),
        }
    )
    return df, planted


class TestLofHoldoutSamplingKeepsFinalModel(unittest.TestCase):
    """LOF real (fixture pequena): a amostragem do diagnostico nao altera modelo final, threshold nem score.

    Caps nao atingidos -> diagnostico igual ao calculo anterior (auxiliar no painel_train inteiro, painel_test inteiro).
    """

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="lof_hs_"))
        cls.root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        cls.runs = {
            "off": cls._train(patch("models._lof.HOLDOUT_DIAGNOSTICS", False)),
            "no_cap_hit": cls._train(),
            "caps_hit": cls._train(patch("models._lof.LOF_HOLDOUT_TRAIN_CAP", 200), patch("models._lof.LOF_HOLDOUT_TEST_SAMPLE", 80)),
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @classmethod
    def _train(cls, *extra: Any) -> tuple[dict, dict, pd.DataFrame]:
        with ExitStack() as stack:
            for p in [*_runtime_patches(cls.root, MagicMock()), *extra]:
                stack.enter_context(p)
            lof.main()
        art = cls.root / "model_artifacts"
        payload = joblib.load(art / "lof.joblib")
        meta = json.loads((art / "lof_meta.json").read_text(encoding="utf-8"))
        return payload, meta, pd.read_parquet(cls.root / "output" / "lof.parquet")

    def test_final_payload_threshold_and_score_identical(self):
        ref_payload, ref_meta, ref_out = self.runs["off"]
        for name in ("no_cap_hit", "caps_hit"):
            payload, meta, out = self.runs[name]
            with self.subTest(run=name):
                self.assertEqual(payload["threshold_degree"], ref_payload["threshold_degree"])
                self.assertEqual(meta["threshold_degree"], ref_meta["threshold_degree"])
                self.assertEqual(payload["model"].offset_, ref_payload["model"].offset_)
                np.testing.assert_array_equal(payload["model"]._fit_X, ref_payload["model"]._fit_X)
                np.testing.assert_array_equal(payload["model"].negative_outlier_factor_, ref_payload["model"].negative_outlier_factor_)
                np.testing.assert_array_equal(payload["feature_scaler"].mean_, ref_payload["feature_scaler"].mean_)
                np.testing.assert_array_equal(payload["feature_scaler"].scale_, ref_payload["feature_scaler"].scale_)
                self.assertEqual(meta["training_rows_fit"], ref_meta["training_rows_fit"])
                self.assertGreater(len(out), 0)
                pd.testing.assert_frame_equal(out.reset_index(drop=True), ref_out.reset_index(drop=True))

    def test_holdout_without_cap_hit_matches_full_panel_diagnostic(self):
        block = self.runs["no_cap_hit"][1]["holdout_diagnostics"]
        self.assertEqual((block["train_rows_used"], block["train_rows_total"]), (900, 900))
        self.assertEqual((block["test_rows_scored"], block["test_rows_total"]), (300, 300))
        # Calculo anterior a amostragem: auxiliar no painel_train inteiro e painel_test inteiro pontuado.
        proc = self.root / "input" / "processed"
        # Contrato C1: o auxiliar usa os dicionarios IK ajustados so no painel_train.
        self.assertEqual(block["holdout_ik_dicts"], lof.HOLDOUT_IK_DICTS_TRAIN)
        acc = lof._load_embedding_dictionary(self.root / "model_artifacts" / "dict_account_ik_train.json", "no_conta_5d")
        unit = lof._load_embedding_dictionary(self.root / "model_artifacts" / "dict_unit_ik_train.json", "area_depto")
        train_df = lof._prepare_reference_keys(lof._read_panel(proc / "painel_train.parquet"))
        test_df = lof._prepare_reference_keys(lof._read_panel(proc / "painel_test.parquet"))
        scaler = lof._fit_feature_scaler(train_df)
        X_aux, _, _ = lof._prepare_model_matrix(train_df, acc, unit, scaler)
        scored, threshold_train_only = lof._predict_lof(lof._fit_lof(X_aux), test_df, acc, unit, scaler)
        degrees = scored["atipico_degree"].to_numpy(dtype=np.float64)
        self.assertEqual(block["threshold_train_only"], threshold_train_only)
        self.assertEqual(block["threshold_test_calibrated"], float(np.quantile(degrees, 1.0 - float(lof.LOF_CONTAMINATION))))
        self.assertEqual(block["anomaly_rate_test"], float((degrees > threshold_train_only).mean()))
        self.assertEqual(block["n_test"], 300)

    def test_holdout_with_caps_hit_records_sample_sizes(self):
        block = self.runs["caps_hit"][1]["holdout_diagnostics"]
        self.assertIsNone(block["skipped_reason"])
        self.assertEqual((block["train_rows_used"], block["train_rows_total"]), (200, 900))
        self.assertEqual((block["test_rows_scored"], block["test_rows_total"]), (80, 300))
        self.assertEqual(block["n_test"], 80)
        self.assertEqual(block["sampling_seed"], int(lof.LOF_RANDOM_STATE))
        self.assertIsNotNone(block["threshold_test_calibrated"])


class TestLofRecalibrate(unittest.TestCase):
    """--recalibrate: threshold recalculado com a contamination do config, sem retreino nem paineis (contrato RECALIBRATE)."""

    C_NEW = 0.05

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="lof_recal_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        cls._main(cls.base_root, train_only=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @classmethod
    def _main(cls, root: Path, *extra: Any, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in [*_runtime_patches(root, MagicMock()), *extra]:
                stack.enter_context(p)
            lof.main(**kwargs)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    @staticmethod
    def _artifacts(root: Path) -> tuple[dict, dict]:
        art = root / "model_artifacts"
        return joblib.load(art / "lof.joblib"), json.loads((art / "lof_meta.json").read_text(encoding="utf-8"))

    def test_payload_has_recalibration_and_same_contamination_reproduces_threshold(self):
        payload, meta = self._artifacts(self.base_root)
        recal = payload["recalibration"]
        self.assertEqual((recal["schema_version"], payload["recalibration_schema_version"], meta["recalibration_schema_version"]), (1, 1, 1))
        self.assertEqual(recal["degree_orientation"], "maior = mais atipico")
        self.assertEqual(recal["rule"], lof.RECALIBRATION_RULE)
        self.assertEqual(meta["contamination"], float(LOF_CONTAMINATION))
        reference = recal["reference"]["train_degree"]
        self.assertEqual(reference.size, meta["training_rows_fit"])
        self.assertEqual(reference.dtype, np.float32)
        np.testing.assert_array_equal(reference, -payload["model"].negative_outlier_factor_)
        offset = lof._offset_from_reference(reference, float(LOF_CONTAMINATION))
        self.assertEqual(offset, payload["model"].offset_)
        self.assertEqual(float(-offset), payload["threshold_degree"])
        # formula do sklearn 1.7.2 (LocalOutlierFactor.fit)
        self.assertEqual(offset, np.percentile(payload["model"].negative_outlier_factor_, 100.0 * float(LOF_CONTAMINATION)))
        # Holdout: graus do auxiliar (amostras) reproduzem o bloco do meta com a mesma funcao do treino.
        holdout = recal["holdout"]
        self.assertEqual(holdout["aux_train_degree"].size, meta["holdout_diagnostics"]["train_rows_used"])
        self.assertEqual(holdout["test_degree"].size, meta["holdout_diagnostics"]["test_rows_scored"])
        recomputed = lof._holdout_from_degrees(holdout, float(LOF_CONTAMINATION))
        for key in lof.HOLDOUT_CONTAMINATION_KEYS:
            self.assertEqual(recomputed[key], meta["holdout_diagnostics"][key], key)

    def test_recalibrate_equals_training_from_scratch_and_score_only_output(self):
        recal_root = self._copy_root("recal")
        scratch_root = self._copy_root("scratch")
        new_c = patch("models._lof.LOF_CONTAMINATION", self.C_NEW)
        with patch("builtins.print") as print_mock:
            self._main(recal_root, new_c, recalibrate=True)
        self.assertTrue(any("Recalibrado" in str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self._main(scratch_root, patch("models._lof.LOF_CONTAMINATION", self.C_NEW), train_only=True)
        rp, rm = self._artifacts(recal_root)
        sp, sm = self._artifacts(scratch_root)
        self.assertEqual(rp["contamination"], self.C_NEW)
        self.assertEqual(rp["threshold_degree"], sp["threshold_degree"])
        self.assertEqual(rm["threshold_degree"], sm["threshold_degree"])
        self.assertEqual(rm["parameters"]["contamination"], sm["parameters"]["contamination"])
        self.assertEqual(rm["holdout_diagnostics"], sm["holdout_diagnostics"])
        self.assertNotEqual(rm["threshold_degree"], self._artifacts(self.base_root)[1]["threshold_degree"])
        self._assert_same_model(rp["model"], sp["model"], rm, sm)
        history = rm["recalibration_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["contamination_anterior"], float(LOF_CONTAMINATION))
        self.assertEqual(history[0]["contamination_nova"], self.C_NEW)
        self.assertEqual(history[0]["threshold_novo"], rm["threshold_degree"])
        self.assertEqual(rm["recalibrated_at"], history[0]["at"])
        # score-only apos recalibrar: mesma saida do treino do zero e sem aviso de contamination.
        with patch("builtins.print") as print_mock:
            self._main(recal_root, patch("models._lof.LOF_CONTAMINATION", self.C_NEW), score_only=True)
        self.assertFalse(any("AVISO" in str(c.args[0]) and "contamination" in str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self._main(scratch_root, patch("models._lof.LOF_CONTAMINATION", self.C_NEW), score_only=True)
        expected = pd.read_parquet(scratch_root / "output" / "lof.parquet")
        actual = pd.read_parquet(recal_root / "output" / "lof.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual((recal_root / "output" / "lof.csv").read_bytes(), (scratch_root / "output" / "lof.csv").read_bytes())
        self.assertFalse(list((recal_root / "model_artifacts").glob("*.tmp")))

    def _assert_same_model(self, recal_model, scratch_model, recal_meta, scratch_meta):
        self.assertEqual(recal_model.offset_, scratch_model.offset_)
        self.assertEqual(type(recal_model.offset_), type(scratch_model.offset_))
        self.assertEqual(recal_model.contamination, scratch_model.contamination)
        np.testing.assert_array_equal(recal_model.negative_outlier_factor_, scratch_model.negative_outlier_factor_)

    def test_recalibrate_does_not_read_panels(self):
        root = self._copy_root("no_panels")
        for panel in (root / "input" / "processed").glob("*.parquet"):
            panel.unlink()
        out_before = {p.name: p.read_bytes() for p in (root / "output").glob("lof.*")}
        with (
            patch("models._lof._read_panel", side_effect=AssertionError("painel lido no --recalibrate")),
            patch("builtins.print"),
        ):
            self._main(root, patch("models._lof.LOF_CONTAMINATION", self.C_NEW), recalibrate=True)
        self.assertEqual(self._artifacts(root)[0]["contamination"], self.C_NEW)
        self.assertEqual({p.name: p.read_bytes() for p in (root / "output").glob("lof.*")}, out_before)

    def test_artifact_without_recalibration_raises(self):
        root = self._copy_root("legacy")
        model_path = root / "model_artifacts" / "lof.joblib"
        payload = joblib.load(model_path)
        del payload["recalibration"]
        joblib.dump(payload, model_path)
        with self.assertRaises(RuntimeError) as ctx, patch("sys.stderr"):
            self._main(root, patch("models._lof.LOF_CONTAMINATION", self.C_NEW), recalibrate=True)
        self.assertIn("recalibration", str(ctx.exception))
        self.assertIn("Reexecute o treino", str(ctx.exception))

    def test_noop_when_contamination_equal(self):
        root = self._copy_root("noop")
        art = root / "model_artifacts"
        before = {name: (art / name).read_bytes() for name in ("lof.joblib", "lof_meta.json")}
        with patch("builtins.print") as print_mock:
            self._main(root, recalibrate=True)
        self.assertEqual({name: (art / name).read_bytes() for name in ("lof.joblib", "lof_meta.json")}, before)
        self.assertTrue(any("nada a recalibrar" in str(c.args[0]) for c in print_mock.call_args_list if c.args))


class TestLofMontMiZPassthrough(unittest.TestCase):
    """mont_mi_z ja vem padronizado pela regua winsorizada do painel_train: fica fora da reescala (identidade)."""

    def test_scaler_identity_on_mont_mi_z_and_score_only_roundtrip(self):
        df, _ = _heavy_tail_panel(600, seed=5)
        df = lof._prepare_reference_keys(df)
        scaler = lof._fit_feature_scaler(df)
        z_idx = lof.SCALAR_FEATURES.index("mont_mi_z")
        self.assertEqual(lof.PASSTHROUGH_FEATURES, ["mont_mi_z"])
        self.assertEqual(int(scaler.n_features_in_), len(lof.SCALAR_FEATURES))
        self.assertEqual((float(scaler.mean_[z_idx]), float(scaler.scale_[z_idx]), float(scaler.var_[z_idx])), (0.0, 1.0, 1.0))
        dias_idx = lof.SCALAR_FEATURES.index("dias_ultimo")
        self.assertGreater(float(scaler.scale_[dias_idx]), 10.0)  # demais escalares continuam padronizadas
        acc, unit = _embedding_dicts(2)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "payload.joblib"
            joblib.dump({"feature_scaler": scaler, "scaled_feature_names": list(lof.SCALAR_FEATURES)}, path)
            payload = joblib.load(path)
        loaded = payload["feature_scaler"]
        self.assertEqual((float(loaded.mean_[z_idx]), float(loaded.scale_[z_idx])), (0.0, 1.0))
        X_module, _, _ = lof._prepare_model_matrix(df, acc, unit, loaded)
        raw, _, _ = lof._prepare_model_matrix(df, acc, unit, None)
        np.testing.assert_array_equal(X_module[:, z_idx], raw[:, z_idx])
        # analyze_contamination nao reaplica o scaler: le os graus de recalibration.reference do artefato.

    def test_passthrough_recovers_moderate_amount_deviations(self):
        """Evidencia (scratchpad passthrough/evidence_knn_lof.py): com cauda pesada (|z| em milhares) o desvio bruto
        de mont_mi_z (~140) comprime |z| ~ 4-6 para ~0.04 e os desvios moderados plantados somem do topo; com
        mont_mi_z em passthrough eles entram no topo (top-K, K = contamination * n_score)."""
        train, _ = _heavy_tail_panel(3000, seed=21)
        score, planted = _heavy_tail_panel(1500, seed=22, n_plant=20)
        train = lof._prepare_reference_keys(train)
        acc, unit = _embedding_dicts(2)
        k = int(np.ceil(float(lof.LOF_CONTAMINATION) * len(score)))
        hits = {}
        for label in ("antes", "depois"):
            scaler = lof.StandardScaler().fit(lof._scalar_matrix(train)) if label == "antes" else lof._fit_feature_scaler(train)
            X_fit, _, _ = lof._prepare_model_matrix(train, acc, unit, scaler)
            model = lof._fit_lof(X_fit)
            X_score, _, _ = lof._prepare_model_matrix(lof._prepare_reference_keys(score.copy()), acc, unit, scaler)
            degree = -np.asarray(model.score_samples(X_score), dtype=np.float64)
            top = np.argsort(-degree, kind="stable")[:k]
            hits[label] = len(set(top.tolist()) & set(planted.tolist()))
        self.assertLessEqual(hits["antes"], 4, msg=hits)
        self.assertGreaterEqual(hits["depois"], 12, msg=hits)
        self.assertGreaterEqual(hits["depois"] - hits["antes"], 10, msg=hits)

def _write_ik_dict_r6(path: Path, dim: int, scale: float) -> None:
    c2v = {"OOV": [0.0] * dim, "AUTO": [0.0] * dim, "10000": [scale] * dim}
    path.write_text(json.dumps({"category_to_vector": c2v}), encoding="utf-8")


def _ik_dict_pair_r6(tmp: Path, suffix: str, scale: float) -> tuple[Path, Path]:
    acc = tmp / f"dict_account_ik{suffix}.json"
    unit = tmp / f"dict_unit_ik{suffix}.json"
    _write_ik_dict_r6(acc, 3, scale)
    _write_ik_dict_r6(unit, 2, scale)
    return acc, unit


def _lof_score_frame_r6(n: int) -> pd.DataFrame:
    return pd.DataFrame({"id": np.arange(n)})


class TestLofRound6(unittest.TestCase):
    """Rodada 6: dicts IK so do painel_train (C1), busca por blocos e dedup no score, leaf_size efetivo, escrita atomica."""

    def test_holdout_uses_train_only_ik_dicts_when_present(self):
        """Contrato C1: o auxiliar do diagnostico usa dict_*_ik_train.json e o meta registra a origem."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            train_acc, train_unit = _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = lof._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = lof._load_embedding_dictionary(full_unit, "area_depto")
            with patch("models._lof.DICT_ACCOUNT_IK_TRAIN_PATH", train_acc), patch("models._lof.DICT_UNIT_IK_TRAIN_PATH", train_unit):
                h_acc, h_unit, info = lof._load_holdout_embedding_dictionaries(account, unit)
            self.assertEqual(info["holdout_ik_dicts"], lof.HOLDOUT_IK_DICTS_TRAIN)
            self.assertEqual(h_acc["category_to_vector"]["10000"], [2.0] * 3)
            self.assertEqual(h_unit["category_to_vector"]["10000"], [2.0] * 2)
            self.assertEqual(info["holdout_ik_dicts_sha256"], lof._embedding_hashes(h_acc, h_unit))
            self.assertNotEqual(info["holdout_ik_dicts_sha256"], lof._embedding_hashes(account, unit))

    def test_holdout_falls_back_to_full_ik_dicts_with_warning(self):
        """Sem os dicts so do painel_train: dicionarios completos e holdout_ik_dicts = 'train+test (otimista)'."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = lof._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = lof._load_embedding_dictionary(full_unit, "area_depto")
            # so um dos dois presente tambem cai no fallback
            with patch("models._lof.DICT_ACCOUNT_IK_TRAIN_PATH", tmp / "dict_account_ik_train.json"), patch("models._lof.DICT_UNIT_IK_TRAIN_PATH", tmp / "ausente.json"):
                h_acc, h_unit, info = lof._load_holdout_embedding_dictionaries(account, unit)
                message = lof._holdout_ik_fallback_message()
        self.assertIs(h_acc, account)
        self.assertIs(h_unit, unit)
        self.assertEqual(info["holdout_ik_dicts"], "train+test (otimista)")
        self.assertIn("ausente.json", message)
        self.assertNotIn("dict_account_ik_train.json", message)

    def test_persist_model_is_atomic(self):
        """Falha ao gravar o meta nao altera o artefato anterior nem deixa temporarios (tmp + os.replace, meta por ultimo)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = tmp / "lof.joblib", tmp / "lof_meta.json"
            model_path.write_bytes(b"payload antigo")
            meta_path.write_text("meta antigo", encoding="utf-8")
            replaced: list[str] = []
            real_replace = lof.os.replace
            with (
                patch("models._lof.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._lof.MODEL_PATH", model_path),
                patch("models._lof.MODEL_META_PATH", meta_path),
                patch("models._lof.json.dump", side_effect=OSError("disco cheio")),
            ):
                with self.assertRaises(OSError):
                    _persist_dummy(tmp)
            self.assertEqual(model_path.read_bytes(), b"payload antigo")
            self.assertEqual(meta_path.read_text(encoding="utf-8"), "meta antigo")
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), sorted([model_path.name, meta_path.name]))
            with (
                patch("models._lof.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._lof.MODEL_PATH", model_path),
                patch("models._lof.MODEL_META_PATH", meta_path),
                patch("models._lof.os.replace", side_effect=lambda a, b: (replaced.append(Path(b).name), real_replace(a, b))),
            ):
                _persist_dummy(tmp)
            self.assertEqual(replaced, [model_path.name, meta_path.name])
            joblib.load(model_path)
            json.loads(meta_path.read_text(encoding="utf-8"))

    def _real_lof(self, algorithm: int, n_features: int = 21) -> Any:
        X = np.random.default_rng(5).normal(size=(300, n_features)).astype(np.float32)
        with patch("models._lof.LOF_ALGORITHM", algorithm):
            return lof._fit_lof(X)

    def _persist_real(self, tmp: Path, model: Any, algorithm: int) -> dict:
        with (
            patch("models._lof.LOF_ALGORITHM", algorithm),
            patch("models._lof.MODEL_ARTIFACTS_DIR", tmp),
            patch("models._lof.MODEL_PATH", tmp / "lof.joblib"),
            patch("models._lof.MODEL_META_PATH", tmp / "lof_meta.json"),
        ):
            lof._persist_model(
                model=model,
                feature_scaler=_dummy_scaler(),
                feature_names=[f"f{i}" for i in range(27)],
                embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
                training_meta={"training_rows_total": 300, "training_rows_fit": 300, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0},
                embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 1, "unit_categories": 1},
                embedding_hashes={"dict_account_ik": "a", "dict_unit_ik": "b"},
                holdout_diagnostics=lof._holdout_diagnostics_block(enabled=False),
            )
        return json.loads((tmp / "lof_meta.json").read_text(encoding="utf-8"))

    def test_leaf_size_in_meta_only_when_tree_is_used(self):
        """Item 41: algorithm='auto' com d > 15 vira brute no sklearn -> sem leaf_size; ball_tree -> com leaf_size."""
        with tempfile.TemporaryDirectory() as tmpdir:
            auto_model = self._real_lof(1)
            self.assertEqual(auto_model._fit_method, "brute")
            meta = self._persist_real(Path(tmpdir), auto_model, 1)
            self.assertEqual(meta["parameters"]["algorithm_name"], "auto")
            self.assertEqual(meta["parameters"]["algorithm_effective"], "brute")
            self.assertNotIn("leaf_size", meta["parameters"])
            tree_model = self._real_lof(2)
            meta = self._persist_real(Path(tmpdir), tree_model, 2)
            self.assertEqual(meta["parameters"]["algorithm_effective"], "ball_tree")
            self.assertEqual(meta["parameters"]["leaf_size"], lof.LOF_LEAF_SIZE)
            auto_low_dim = self._real_lof(1, n_features=5)
            meta = self._persist_real(Path(tmpdir), auto_low_dim, 1)
            self.assertEqual(meta["parameters"]["algorithm_effective"], "kd_tree")
            self.assertIn("leaf_size", meta["parameters"])

    def _predict_with_matrix(self, model: Any, X: np.ndarray, **patches: Any) -> pd.DataFrame:
        with ExitStack() as stack:
            stack.enter_context(patch("models._lof._prepare_model_matrix", return_value=(X, None, None)))
            for name, value in patches.items():
                stack.enter_context(patch(f"models._lof.{name}", value))
            out, _ = lof._predict_lof(model, _lof_score_frame_r6(len(X)), {}, {}, None)
        return out

    def test_predict_dedup_is_bitwise_identical_and_block_search_within_4_ulp(self):
        """Itens 26/37: dedup sem busca por blocos = score_samples bit a bit; com blocos: mesmas flags, <= 4 ulp."""
        from test_neighbors_core import _embedding_frame

        Xtr, Xq = _embedding_frame(n_train=5000, n_query=3000, seed=3)
        with patch("models._lof.LOF_N_NEIGHBORS", 10), patch("models._lof.LOF_CONTAMINATION", 0.05):
            model = lof._fit_lof(Xtr)
        with lof._thread_limits():
            reference = -np.asarray(model.score_samples(Xq), dtype=np.float64)
        threshold = float(-model.offset_)
        calls: list[int] = []
        real_score_samples = model.score_samples

        def _spy(X):
            calls.append(len(X))
            return real_score_samples(X)

        with patch.object(model, "score_samples", side_effect=_spy):
            plain = self._predict_with_matrix(model, Xq, LOF_BLOCK_SEARCH=False)
        self.assertEqual(calls, [len(np.unique(Xq, axis=0))])  # so as linhas distintas foram pontuadas
        self.assertLess(calls[0], len(Xq))
        np.testing.assert_array_equal(plain["atipico_degree"].to_numpy(), reference.astype(np.float32))
        np.testing.assert_array_equal(plain["atipico"].to_numpy(), (reference > threshold).astype(np.int8))

        block = self._predict_with_matrix(model, Xq, LOF_BLOCK_SEARCH=True)
        ulps = np.abs(block["atipico_degree"].to_numpy().view(np.int32).astype(np.int64) - reference.astype(np.float32).view(np.int32).astype(np.int64))
        self.assertLessEqual(int(ulps.max()), 4)
        np.testing.assert_array_equal(block["atipico"].to_numpy(), plain["atipico"].to_numpy())


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



