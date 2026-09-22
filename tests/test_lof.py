import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _lof as lof


# --- Implementacoes anteriores (referencia para os testes de equivalencia numerica) ---
def _legacy_extract_embedding_matrix(series, category_to_vector, embedding_dim, fill_auto):
    fallback_oov = np.asarray(category_to_vector["OOV"], dtype=np.float32)
    normalized = series.map(lambda raw: lof._normalize_category(raw, fill_auto=fill_auto)).astype(str)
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
    df.loc[df.index[:7], "data_lancto"] = pd.NaT  # estrato 'NaT|x'
    return df


class TestLof(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica mapeamento de categoria nula e vazia para tokens padrao."""
        self.assertEqual(lof._normalize_category(None, True), "AUTO")
        self.assertEqual(lof._normalize_category(None, False), "OOV")
        self.assertEqual(lof._normalize_category("   ", True), "AUTO")
        self.assertEqual(lof._normalize_category(" ABC ", False), "ABC")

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

    def test_fit_log1p_robust_scaler(self):
        """Verifica retorno de center e scale e normalizacao de scale zero para 1.0."""
        df = pd.DataFrame({lof.ROBUST_SCALE_FEATURE: [1.0, 1.0, 1.0]})
        scaler, info = lof._fit_log1p_robust_scaler(df)
        self.assertIn("center", info)
        self.assertIn("scale", info)
        self.assertAlmostEqual(float(scaler.scale_[0]), 1.0, places=4)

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
        account_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "12345": [0.1] * 10}}
        unit_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "A": [0.2] * 10}}
        scaler, _ = lof._fit_log1p_robust_scaler(df)

        class _Model:
            offset_ = -0.5
            def score_samples(self, X):
                _ = X
                return np.array([-0.1, -0.8, -0.6], dtype=np.float64)

        out, thr = lof._predict_lof(cast(Any, _Model()), df.copy(), account_dict, unit_dict, scaler)
        self.assertAlmostEqual(thr, 0.5, places=6)
        self.assertEqual(out["atipico"].tolist(), [0, 1, 1])

    def test_predict_lof_batches_match_full_and_validate_size(self):
        """Verifica que o score em lotes (matriz montada uma vez) reproduz o score completo e valida o retorno."""
        df = self._base_df().loc[np.arange(1).repeat(7)].reset_index(drop=True)
        df["mont_mi_z"] = np.linspace(-1.0, 1.0, 7)
        account_dict = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0] * 2, "AUTO": [0.0] * 2, "12345": [0.1] * 2}}
        unit_dict = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0] * 2, "AUTO": [0.0] * 2, "A": [0.2] * 2}}
        scaler, _ = lof._fit_log1p_robust_scaler(df)

        class _Model:
            offset_ = -0.5
            def score_samples(self, X):
                return -np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1)

        with patch("models._lof.LOF_SCORE_BATCH_SIZE", 3):
            out_batch, _ = lof._predict_lof(cast(Any, _Model()), df.copy(), account_dict, unit_dict, scaler)
        X_full, _, _ = lof._prepare_model_matrix(df, account_dict, unit_dict, robust_scaler=scaler)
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
            expected = series.map(lambda v: lof._normalize_category(v, fill_auto)).tolist()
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

    def test_format_brl_series_matches_legacy(self):
        series = pd.Series([0.0, 1.5, -1234567.891, np.nan, 1e12, 0.005, -0.5, None], dtype=object)
        expected = series.map(_legacy_format_brl_number).tolist()
        self.assertEqual(lof._format_brl_series(series).tolist(), expected)
        self.assertEqual(expected[2], "-1.234.567,89")

    def test_build_global_reference_stats_uses_output_column(self):
        df = pd.DataFrame({"mont_mi": [1.0, 3.0], "mont_mi_w": [100.0, 300.0]})
        self.assertEqual(lof._build_global_reference_stats(df), (2.0, 2.0))
        self.assertEqual(lof._reference_base_column(df), "mont_mi")
        self.assertEqual(lof._reference_base_column(df.drop(columns=["mont_mi"])), "mont_mi_w")


class TestLofScoreOnly(unittest.TestCase):
    def _persist_dummy(self, tmp: Path) -> tuple[Path, Path]:
        import types

        model_path = tmp / "lof.joblib"
        meta_path = tmp / "lof_meta.json"
        model = types.SimpleNamespace(offset_=-0.5)
        scaler, scaling_info = lof._fit_log1p_robust_scaler(pd.DataFrame({lof.ROBUST_SCALE_FEATURE: [0.1, 0.2, 0.3]}))
        with patch("models._lof.MODEL_ARTIFACTS_DIR", tmp), patch("models._lof.MODEL_PATH", model_path), patch("models._lof.MODEL_META_PATH", meta_path):
            lof._persist_model(
                cast(Any, model),
                [f"f{i}" for i in range(27)],
                {"no_conta_5d": 10, "area_depto": 10},
                {"training_rows_total": 1000, "training_rows_fit": 800, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30", "global_avg": 12.5, "global_median": 9.0, "reference_base_column": "mont_mi_w"},
                {"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                scaler,
                scaling_info,
            )
        return model_path, meta_path

    def test_persist_model_rejects_non_finite_threshold(self):
        import types

        scaler, scaling_info = lof._fit_log1p_robust_scaler(pd.DataFrame({lof.ROBUST_SCALE_FEATURE: [0.1, 0.2, 0.3]}))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch("models._lof.MODEL_ARTIFACTS_DIR", tmp), patch("models._lof.MODEL_PATH", tmp / "m.joblib"), patch("models._lof.MODEL_META_PATH", tmp / "m.json"):
                with self.assertRaises(ValueError):
                    lof._persist_model(
                        cast(Any, types.SimpleNamespace(offset_=np.nan)),
                        ["f0"],
                        {"no_conta_5d": 1, "area_depto": 1},
                        {"training_rows_total": 10, "training_rows_fit": 10, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0, "reference_base_column": "mont_mi"},
                        {"account_dim": 1, "unit_dim": 1, "account_categories": 1, "unit_categories": 1},
                        scaler,
                        scaling_info,
                    )

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que payload e meta persistem as chaves exigidas pelo modo score-only."""
        import joblib

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = self._persist_dummy(Path(tmpdir))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)

        for obj in (payload, meta):
            self.assertEqual(obj["score_only_schema_version"], 1)
            self.assertAlmostEqual(obj["threshold_degree"], 0.5, places=8)
            self.assertAlmostEqual(obj["global_avg"], 12.5, places=8)
            self.assertAlmostEqual(obj["global_median"], 9.0, places=8)
            self.assertEqual(obj["reference_base_column"], "mont_mi_w")
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertEqual(meta["training_rows_fit"], 800)

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que artefato antigo (sem score_only_schema_version) falha pedindo retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = self._persist_dummy(tmp)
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
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    lof.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        with patch("models._lof.MODEL_PATH", Path("/nonexistent/lof.joblib")):
            with self.assertRaises(FileNotFoundError):
                lof.score_pipeline()

    def test_main_dispatches_by_mode(self):
        """Verifica que main() delega a train_pipeline e main(score_only=True) a score_pipeline."""
        with patch("models._lof.train_pipeline") as train_mock, patch("models._lof.score_pipeline") as score_mock:
            lof.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()

        with patch("models._lof.train_pipeline") as train_mock, patch("models._lof.score_pipeline") as score_mock:
            lof.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



