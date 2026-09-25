import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any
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

from models import _isoforest as isoforest  # noqa: E402
from _score_only_fixture import build_runtime_root  # noqa: E402


def _legacy_normalize_category(value, fill_auto):
    if pd.isna(value):
        return "AUTO" if fill_auto else "OOV"
    text = str(value).strip()
    if not text:
        return "AUTO" if fill_auto else "OOV"
    return text


def _legacy_format_brl_number(value):
    if pd.isna(value):
        return ""
    us = f"{float(value):,.2f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


class TestIsoforest(unittest.TestCase):
    def test_normalize_category_series(self):
        """Verifica mapeamento de categoria nula e vazia para AUTO/OOV."""
        s = pd.Series([None, " ", " AB "], dtype=object)
        self.assertEqual(isoforest._normalize_category_series(s, True).tolist(), ["AUTO", "AUTO", "AB"])
        self.assertEqual(isoforest._normalize_category_series(s, False).tolist(), ["OOV", "OOV", "AB"])

    def test_to_float32_feature(self):
        """Verifica conversao para float32 com limpeza de NaN e infinitos."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = isoforest._to_float32_feature(s, fill_value=-5.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -5.0, -5.0, -5.0], dtype=np.float32), decimal=4)

    def test_extract_embedding_matrix(self):
        """Verifica mapeamento de embeddings com fallback OOV e validacao de dimensao."""
        c2v = {
            "OOV": [0.0, 0.0, 0.0],
            "AUTO": [9.0, 9.0, 9.0],
            "A": [1.0, 2.0, 3.0],
        }
        series = pd.Series(["A", "X", ""])
        tokens, matrix = isoforest._build_embedding_lookup(c2v, 3)
        out = isoforest._extract_embedding_matrix(series, tokens, matrix, fill_auto=True)
        self.assertEqual(out.shape, (3, 3))
        assert_array_almost_equal(out[0], np.array([1.0, 2.0, 3.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[1], np.array([0.0, 0.0, 0.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[2], np.array([9.0, 9.0, 9.0], dtype=np.float32), decimal=4)
        bad = {"OOV": [0.0, 0.0]}
        with self.assertRaises(ValueError):
            isoforest._build_embedding_lookup(bad, 3)

    def test_downsample_training_frame(self):
        """Verifica fallback de downsampling quando colunas de estratificacao nao estao disponiveis."""
        df = pd.DataFrame({"x": range(10)})
        with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 10):
            same = isoforest._downsample_training_frame(df)
            self.assertEqual(len(same), 10)
        with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 5):
            sampled = isoforest._downsample_training_frame(df)
            self.assertEqual(len(sampled), 5)

    def test_downsample_training_frame_stratified(self):
        """Verifica amostragem estratificada proporcional por periodo e no_conta_1d no IF."""
        df = pd.DataFrame(
            {
                "data_lancto": ["2024-01-01"] * 8 + ["2024-02-01"] * 2,
                "no_conta_5d": ["10000"] * 8 + ["20000"] * 2,
            }
        )
        with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 5):
            sampled = isoforest._downsample_training_frame(df)
        self.assertEqual(len(sampled), 5)
        strata = (
            pd.to_datetime(sampled["data_lancto"]).dt.to_period("M").astype(str)
            + "|"
            + sampled["no_conta_5d"].astype(str).str[0]
        )
        counts = strata.value_counts().to_dict()
        self.assertEqual(counts.get("2024-01|1", 0), 4)
        self.assertEqual(counts.get("2024-02|2", 0), 1)

    def test_compute_degree_stats(self):
        """Verifica estatisticas com filtragem de valores nao finitos e caso vazio."""
        stats = isoforest._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["mean"], 1.5, places=4)
        empty = isoforest._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)

    def test_build_global_reference_stats(self):
        """Verifica media e mediana globais e fallback para base vazia."""
        avg, med = isoforest._build_global_reference_stats(pd.DataFrame({"mont_mi": [10.0, 20.0]}))
        self.assertAlmostEqual(avg, 15.0, places=4)
        self.assertAlmostEqual(med, 15.0, places=4)
        avg0, med0 = isoforest._build_global_reference_stats(pd.DataFrame({"mont_mi": [np.nan]}))
        self.assertEqual(avg0, 0.0)
        self.assertEqual(med0, 0.0)

    def test_format_brl_series(self):
        """Verifica formatacao monetaria brasileira para casos padrao."""
        out = isoforest._format_brl_series(pd.Series([1234.56, -10, np.nan], dtype=object)).tolist()
        self.assertEqual(out, ["1.234,56", "-10,00", ""])

    def test_prepare_reference_keys_nan_amount_and_null_account(self):
        """mont_mi NaN -> sign nulo (nao 'negative'); no_conta_5d nulo nao vira 'None'/'N'."""
        df = pd.DataFrame({"no_conta_5d": pd.Series(["11001", None, " 21002 "], dtype=object), "area_depto": ["ADM", None, ""], "mont_mi": [5.0, np.nan, -2.0]})
        out = isoforest._prepare_reference_keys(df)
        self.assertEqual(out["sign"].tolist(), ["positive", None, "negative"])
        self.assertEqual(out["no_conta_5d"].tolist(), ["11001", None, "21002"])
        self.assertEqual(out["no_conta_1d"].tolist(), ["1", None, "2"])
        self.assertEqual(out["area_depto"].tolist(), ["ADM", "AUTO", "AUTO"])

    def test_isoforest_does_not_scale_features(self):
        """Cortes por eixo: sem padronizacao (o payload nao tem feature_scaler)."""
        self.assertFalse(hasattr(isoforest, "_fit_feature_scaler"))


class TestIsoforestMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._isoforest.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                isoforest.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._isoforest.TRAIN_PATH", fake_train):
                with patch("models._isoforest.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        isoforest.main()


class TestIsoforestScoreOnly(unittest.TestCase):
    def test_persist_model_writes_score_only_keys(self):
        """Verifica que payload e meta recebem schema_version, threshold=-offset_ e estatisticas globais."""
        import joblib
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(n_estimators=4, max_samples=16, contamination=0.05, random_state=3)
        model.fit(np.random.default_rng(3).normal(size=(32, 27)).astype(np.float32))
        training_meta = {
            "training_rows_total": 1000,
            "training_period_start": "2024-01-01",
            "training_period_end": "2025-09-30",
            "global_avg": 12.5,
            "global_median": 9.75,
            "training_rows_fit": 32,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "isoforest.joblib"
            meta_path = tmp / "isoforest_meta.json"
            with (
                patch("models._isoforest.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._isoforest.MODEL_PATH", model_path),
                patch("models._isoforest.MODEL_META_PATH", meta_path),
            ):
                isoforest._persist_model(**_persist_kwargs(model, training_meta))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], isoforest.SCORE_ONLY_SCHEMA_VERSION)
            self.assertGreaterEqual(container["score_only_schema_version"], 2)
            self.assertAlmostEqual(float(container["threshold_degree"]), float(-model.offset_), places=6)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5, places=6)
            self.assertAlmostEqual(float(container["global_median"]), 9.75, places=6)
            self.assertEqual(container["reference_base_column"], "mont_mi")
            self.assertEqual(container["embedding_dict_sha256"], {"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64})
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertEqual(meta["training_rows_fit"], 32)
        self.assertAlmostEqual(payload["contamination"], float(isoforest.ISOFOR_CONTAMINATION))
        self.assertNotIn("fill_values", payload)
        self.assertNotIn("feature_scaler", payload)
        self.assertTrue(meta["holdout_diagnostics"]["enabled"])
        self.assertEqual(meta["holdout_diagnostics"]["n_test"], 40)

    def test_persist_model_rejects_non_finite_threshold(self):
        """Verifica que threshold/estatisticas nao finitos impedem a persistencia (nunca NaN no JSON)."""
        model = SimpleNamespace(offset_=np.nan)
        training_meta = {"training_rows_total": 10, "training_rows_fit": 10, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0}
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with (
                patch("models._isoforest.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._isoforest.MODEL_PATH", tmp / "m.joblib"),
                patch("models._isoforest.MODEL_META_PATH", tmp / "m.json"),
            ):
                with self.assertRaises(ValueError):
                    isoforest._persist_model(**_persist_kwargs(model, training_meta))
                self.assertFalse((tmp / "m.joblib").exists())

    def test_collect_training_metadata_uses_raw_amount(self):
        # Mesma coluna de mont_mi/sign: montante bruto (nunca o winsorizado).
        df = pd.DataFrame({"data_lancto": ["2024-01-01", "2024-02-01"], "mont_mi_w": [10.0, 20.0], "mont_mi": [1.0, 2.0]})
        meta = isoforest._collect_training_metadata(df)
        self.assertAlmostEqual(meta["global_avg"], 1.5, places=4)
        self.assertEqual(isoforest.REFERENCE_BASE_COLUMN, "mont_mi")

    def test_predict_isolation_forest_uses_artifact_threshold(self):
        """Verifica que o threshold do artefato prevalece sobre -offset_ quando informado."""
        score_df = pd.DataFrame(
            {
                "no_conta_5d": ["10000", "10000"],
                "area_depto": ["ADM", "ADM"],
                "mont_mi_z": [0.0, 2.0],
                "tipo_doc_hot": [0, 1],
                "sin_data": [0.0, 0.5],
                "cos_data": [1.0, 0.8],
                "dias_ultimo": [1.0, 2.0],
                "e_primeiro": [0, 1],
                "log1p_var_median_3m": [0.1, 0.2],
            }
        )
        account = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "10000": [0.1]}}
        unit = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "ADM": [0.2]}}

        class _Model:
            offset_ = -0.5

            def score_samples(self, X):
                return np.array([-0.1] * len(X), dtype=np.float64)

        out, thr = isoforest._predict_isolation_forest(_Model(), score_df.copy(), account, unit)
        self.assertAlmostEqual(thr, 0.5, places=6)
        self.assertEqual(int(out["atipico"].sum()), 0)
        out2, thr2 = isoforest._predict_isolation_forest(_Model(), score_df.copy(), account, unit, threshold_degree=0.05)
        self.assertAlmostEqual(thr2, 0.05, places=6)
        self.assertEqual(int(out2["atipico"].sum()), 2)

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que meta antigo (sem score_only_schema_version) exige retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meta_path = tmp / "isoforest_meta.json"
            meta_path.write_text(json.dumps({"model_type": "IsolationForest"}), encoding="utf-8")
            touched = {}
            for name in ("isoforest.joblib", "painel_score.parquet", "dict_iqr.json", "dict_account_ik.json", "dict_unit_ik.json"):
                touched[name] = tmp / name
                touched[name].touch()
            with (
                patch("models._isoforest.MODEL_PATH", touched["isoforest.joblib"]),
                patch("models._isoforest.MODEL_META_PATH", meta_path),
                patch("models._isoforest.SCORE_PATH", touched["painel_score.parquet"]),
                patch("models._isoforest.DICT_IQR_PATH", touched["dict_iqr.json"]),
                patch("models._isoforest.DICT_ACCOUNT_IK_PATH", touched["dict_account_ik.json"]),
                patch("models._isoforest.DICT_UNIT_IK_PATH", touched["dict_unit_ik.json"]),
                patch.object(isoforest, "log_execution_event"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    isoforest.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))
        self.assertIn("python src/models/_isoforest.py", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        with patch("models._isoforest.MODEL_PATH", Path("/nonexistent/isoforest.joblib")):
            with self.assertRaises(FileNotFoundError):
                isoforest.score_pipeline()

    def test_main_dispatches_by_mode_flags(self):
        """Padrao: train_pipeline e depois score_pipeline; score_only so pontua; train_only so treina; recalibrate so recalibra."""
        calls: list[str] = []
        with (
            patch.object(isoforest, "train_pipeline", side_effect=lambda: calls.append("train")),
            patch.object(isoforest, "score_pipeline", side_effect=lambda: calls.append("score")),
            patch.object(isoforest, "recalibrate_pipeline", side_effect=lambda: calls.append("recalibrate")),
        ):
            isoforest.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            isoforest.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            isoforest.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                isoforest.main(score_only=True, train_only=True)
            calls.clear()
            isoforest.main(recalibrate=True)
            self.assertEqual(calls, ["recalibrate"])
            for flags in ({"score_only": True}, {"train_only": True}):
                with self.assertRaises(ValueError):
                    isoforest.main(recalibrate=True, **flags)

    def test_fit_offset_matches_sklearn_fit_with_contamination(self):
        """offset_ definido por _offset_from_reference == offset_ do fit do sklearn com contamination numerica."""
        from sklearn.ensemble import IsolationForest

        X = np.random.default_rng(5).normal(size=(3000, 9)).astype(np.float32)
        for contamination in (0.0054, 0.05):
            with (
                patch.object(isoforest, "ISOFOR_CONTAMINATION", contamination),
                patch.object(isoforest, "ISOFOR_N_ESTIMATORS", 20),
                patch.object(isoforest, "ISOFOR_MAX_SAMPLES", 256),
                patch.object(isoforest, "ISOFOR_SCORE_BATCH_SIZE", 700),
            ):
                model, _, train_degree = isoforest._fit_isolation_forest(X)
            reference = IsolationForest(
                n_estimators=20, contamination=contamination, max_samples=256, random_state=isoforest.ISOFOR_RANDOM_STATE
            ).fit(X)
            self.assertEqual(model.offset_, reference.offset_)
            self.assertEqual(model.contamination, contamination)
            self.assertEqual(train_degree.dtype, np.float64)
            np.testing.assert_array_equal(train_degree, -reference.score_samples(X))


def _legacy_downsample_stratified(train_full: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Implementacao anterior (com copy + groupby/sample) usada como referencia de equivalencia."""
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
    allocated = int(by_stratum["quota"].sum())
    remainder = max(target - allocated, 0)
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
    quota_map = dict(zip(by_stratum["stratum"].astype(str).tolist(), by_stratum["quota"].to_numpy(dtype=np.int64).tolist()))
    parts = []
    for stratum, grp in work.groupby("stratum", sort=False):
        n_take = quota_map.get(str(stratum), 0)
        if n_take <= 0:
            continue
        if n_take >= len(grp):
            parts.append(grp)
        else:
            parts.append(grp.sample(n=n_take, random_state=seed))
    sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=seed)
    sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
    return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


def _legacy_extract_embedding_matrix(series, category_to_vector, embedding_dim, fill_auto, normalize):
    """Implementacao anterior (map(dict) + vstack por linha) usada como referencia de equivalencia."""
    fallback_oov = np.asarray(category_to_vector["OOV"], dtype=np.float32)
    if normalize:
        normalized = series.map(lambda raw: _legacy_normalize_category(raw, fill_auto=fill_auto)).astype(str)
    else:
        normalized = series.map(lambda raw: ("AUTO" if fill_auto else "OOV") if pd.isna(raw) else raw)
    mapped = normalized.map(category_to_vector)
    values = mapped.to_numpy(dtype=object)
    missing_mask = mapped.isna().to_numpy()
    rows = np.empty((len(series), embedding_dim), dtype=np.float32)
    rows[missing_mask] = fallback_oov
    if (~missing_mask).any():
        rows[~missing_mask] = np.vstack([np.asarray(v, dtype=np.float32) for v in values[~missing_mask].tolist()])
    return rows


def _synthetic_panel(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
    df = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "id": [str(i) for i in range(n)],
            "emp": ["E1"] * n,
            "no_doc": [f"D{i}" for i in range(n)],
            "tipo_doc": ["AA"] * n,
            "no_conta_5d": rng.choice(["11001", "21002", "31003", " 11001", None], size=n),
            "area_depto": rng.choice(["ADM", "FIN", "", "  ", None], size=n),
            "data_lancto": dates,
            "mont_mi": rng.normal(size=n),
            "mont_mi_z": rng.normal(size=n),
            "tipo_doc_hot": rng.integers(0, 2, n),
            "sin_data": rng.normal(size=n),
            "cos_data": rng.normal(size=n),
            "dias_ultimo": rng.integers(0, 30, n).astype(float),
            "e_primeiro": rng.integers(0, 2, n),
            "log1p_var_median_3m": rng.normal(size=n),
        }
    )
    if n > 7:
        df.loc[df.index[:5], "data_lancto"] = pd.NaT
        df.loc[df.index[7], "dias_ultimo"] = np.nan
    return df


class TestIsoforestEquivalence(unittest.TestCase):
    """Otimizacoes devem reproduzir exatamente a implementacao anterior em dados sinteticos."""

    def test_downsample_matches_legacy_implementation(self):
        df = _synthetic_panel(400, seed=3)
        cases = [df, df.set_index(np.arange(len(df)) % 37)]  # RangeIndex e indice com rotulos duplicados
        for frame in cases:
            for cap in (50, 123, 399):
                with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", cap), patch("models._isoforest.ISOFOR_RANDOM_STATE", 11):
                    new = isoforest._downsample_training_frame(frame)
                old = _legacy_downsample_stratified(frame, cap, 11)
                self.assertEqual(len(new), cap)
                np.testing.assert_array_equal(new["row_id"].to_numpy(), old["row_id"].to_numpy())

    def test_normalize_category_series_matches_scalar(self):
        s = pd.Series(["A", " B ", "", "   ", None, np.nan, 1.5, 7, True], dtype=object)
        for fill_auto in (True, False):
            expected = s.map(lambda x: _legacy_normalize_category(x, fill_auto=fill_auto)).astype(object)
            out = isoforest._normalize_category_series(s, fill_auto=fill_auto)
            self.assertEqual(out.tolist(), expected.tolist())
        cat = pd.Series(["x", None, "y"], dtype="category")
        self.assertEqual(isoforest._normalize_category_series(cat, True).tolist(), ["x", "AUTO", "y"])

    def test_extract_embedding_matrix_matches_legacy(self):
        df = _synthetic_panel(300, seed=5)
        c2v = {"OOV": [0.1, 0.2], "AUTO": [0.5, 0.6], "11001": [1.0, 2.0], "ADM": [3.0, 4.0], "FIN": [5.0, 6.0]}
        tokens, matrix = isoforest._build_embedding_lookup(c2v, 2)
        for column, fill_auto, normalize in (("no_conta_5d", False, True), ("area_depto", True, True)):
            new = isoforest._extract_embedding_matrix(df[column], tokens, matrix, fill_auto=fill_auto, normalize=normalize)
            old = _legacy_extract_embedding_matrix(df[column], c2v, 2, fill_auto, normalize)
            np.testing.assert_array_equal(new, old)
        prepared = isoforest._prepare_reference_keys(df)
        new = isoforest._extract_embedding_matrix(prepared["area_depto"], tokens, matrix, fill_auto=True, normalize=False)
        old = _legacy_extract_embedding_matrix(prepared["area_depto"], c2v, 2, True, True)
        np.testing.assert_array_equal(new, old)

    def test_prepare_model_matrix_matches_legacy_pipeline(self):
        df = isoforest._prepare_reference_keys(_synthetic_panel(200, seed=9))
        acc = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.1, 0.2], "AUTO": [0.5, 0.6], "11001": [1.0, 2.0]}}
        unit = {"embedding_dim": 3, "category_to_vector": {"OOV": [0.0] * 3, "AUTO": [9.0] * 3, "ADM": [1.0, 2.0, 3.0]}}
        X, names, sizes = isoforest._prepare_model_matrix(df, acc, unit)
        base = np.column_stack([isoforest._to_float32_feature(df[c], fill_value=-1.0 if c == "dias_ultimo" else 0.0) for c in isoforest.SCALAR_FEATURES])
        old_acc = _legacy_extract_embedding_matrix(df["no_conta_5d"], acc["category_to_vector"], 2, False, True)
        old_unit = _legacy_extract_embedding_matrix(df["area_depto"], unit["category_to_vector"], 3, True, True)
        expected = np.concatenate([base, old_acc, old_unit], axis=1).astype(np.float32)
        expected = np.clip(np.nan_to_num(expected), -isoforest.FEATURE_ABS_CLIP, isoforest.FEATURE_ABS_CLIP)
        np.testing.assert_array_equal(X, expected)
        self.assertEqual(names, isoforest._build_feature_names(2, 3))
        self.assertEqual(sizes, {"no_conta_5d": 2, "area_depto": 3})

    def test_score_samples_batched_matches_full_call(self):
        from sklearn.ensemble import IsolationForest

        X = np.random.default_rng(4).normal(size=(1000, 9)).astype(np.float32)
        model = IsolationForest(n_estimators=16, max_samples=64, contamination=0.05, random_state=1, n_jobs=2).fit(X)
        full = model.score_samples(X)
        with patch("models._isoforest.ISOFOR_SCORE_MAX_BATCH_ROWS", 128):
            batched = isoforest._score_samples_batched(model, X, batch_size=333, n_jobs=4)
        np.testing.assert_array_equal(batched, full)
        self.assertEqual(model.n_jobs, 2)
        self.assertEqual(isoforest._score_samples_batched(model, X[:0], 10, 2).shape, (0,))

    def test_format_brl_series_matches_scalar_formatter(self):
        s = pd.Series([1234.56, -10, 0.0, np.nan, 1e9, -0.005, 999999.995, None], dtype=object)
        expected = s.apply(_legacy_format_brl_number).tolist()
        self.assertEqual(isoforest._format_brl_series(s).tolist(), expected)

    def test_validate_required_columns_requires_used_features(self):
        df = _synthetic_panel(5, seed=1)
        isoforest._validate_required_columns(df, "painel")
        with self.assertRaises(KeyError):
            isoforest._validate_required_columns(df.drop(columns=["sin_data"]), "painel")
        with self.assertRaises(KeyError):
            isoforest._validate_required_columns(df.drop(columns=["mont_mi"]), "painel")
        # contrato de montante: sem fallback para as colunas winsorizadas
        with self.assertRaises(KeyError):
            isoforest._validate_required_columns(df.drop(columns=["mont_mi"]).assign(mont_mi_w=1.0), "painel")
        with self.assertRaises(KeyError) as ctx:
            isoforest._validate_required_columns(df.drop(columns=["mont_mi_z"]).assign(mont_mi_wz=1.0), "painel_train")
        self.assertIn("mont_mi_z", str(ctx.exception))
        self.assertNotIn("mont_mi_wz", isoforest.LOAD_COLUMNS)

    def test_stratum_labels_invalid_date_and_null_account_keep_legacy_groups(self):
        """NaT -> 'unknown' e conta nula -> '?': mesmos grupos (e mesma amostra) da implementacao anterior."""
        df = _synthetic_panel(400, seed=3)
        with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 100), patch("models._isoforest.ISOFOR_RANDOM_STATE", 11):
            new = isoforest._downsample_training_frame(df)
        old = _legacy_downsample_stratified(df, 100, 11)
        np.testing.assert_array_equal(new["row_id"].to_numpy(), old["row_id"].to_numpy())

    def test_load_columns_exclude_recomputed_keys(self):
        self.assertNotIn("sign", isoforest.LOAD_COLUMNS)
        self.assertNotIn("no_conta_1d", isoforest.LOAD_COLUMNS)

    def test_predict_compares_in_float64_before_cast(self):
        score_df = isoforest._prepare_reference_keys(_synthetic_panel(3, seed=2))
        acc = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0]}}
        unit = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0]}}
        threshold = 0.5
        just_above = np.nextafter(threshold, 1.0)  # > threshold em float64, == threshold apos cast para float32

        class _Model:
            offset_ = -threshold

            def score_samples(self, X):
                return np.array([-just_above] * len(X), dtype=np.float64)

        out, _ = isoforest._predict_isolation_forest(_Model(), score_df, acc, unit)
        self.assertEqual(int(out["atipico"].sum()), 3)
        self.assertEqual(out["atipico_degree"].dtype, np.float32)


def _persist_kwargs(model: Any, training_meta: dict) -> dict:
    return {
        "model": model,
        "feature_names": [f"f{i}" for i in range(27)],
        "embedding_sizes": {"no_conta_5d": 10, "area_depto": 10},
        "training_meta": training_meta,
        "resolved_max_samples": 16,
        "embedding_meta": {"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
        "embedding_hashes": {"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64},
        "holdout_diagnostics": isoforest._holdout_diagnostics_block(enabled=True, threshold_train_only=0.5, threshold_test_calibrated=0.55, anomaly_rate_test=0.01, n_test=40),
    }


class _FakeIsoModel:
    """Isolation Forest falso e deterministico (distancia ao centro); offset_ no quantil 1-contamination."""

    def __init__(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.center_ = X.mean(axis=0)
        self.train_degree_ = -self.score_samples(X)
        self.offset_ = isoforest._offset_from_reference(self.train_degree_, float(isoforest.ISOFOR_CONTAMINATION))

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


class TestIsoforestHoldoutDiagnostics(unittest.TestCase):
    """Diagnostico fora da amostra: floresta auxiliar so no painel_train, final em train+test, score independente da flag."""

    def _run(self, holdout_enabled: bool, n_train: int = 60) -> tuple[list[int], dict, pd.DataFrame]:
        """Treino (sem painel_score) + score pelo main() padrao."""
        train = _pipeline_panel(n_train, "2025-01-01", "2025-09-30", seed=1)
        test = _pipeline_panel(25, "2025-10-01", "2025-12-31", seed=2)
        score = _pipeline_panel(30, "2026-01-01", "2026-03-31", seed=3)
        score.loc[0, "mont_mi_z"] = 50.0  # garante ao menos um atipico na saida
        emb = {"OOV": [0.0, 0.0], "AUTO": [0.0, 0.0], "10000": [0.3, -0.2], "20000": [-0.1, 0.4], "ADM": [0.2, 0.1], "FIN": [-0.3, 0.2]}
        fit_rows: list[int] = []

        def _spy_fit(X):
            fit_rows.append(int(X.shape[0]))
            fake = _FakeIsoModel(X)
            return fake, int(X.shape[0]), fake.train_degree_

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_path = tmp / "emb.json"
            dict_path.write_text(json.dumps({"category_to_vector": emb}), encoding="utf-8")
            iqr_path = tmp / "dict_iqr.json"
            iqr_path.write_text(json.dumps({"rows": [{"no_conta_5d": "10000", "area_depto": "ADM", "sign": "positive", "avg": 100.0, "median": 99.0}], "rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "avg": 90.0, "median": 91.0}]}), encoding="utf-8")
            score_path = tmp / "painel_score.parquet"
            score.to_parquet(score_path, index=False)
            with (
                patch("models._isoforest._load_panels", return_value=(train.copy(), test.copy())),
                patch("models._isoforest.SCORE_PATH", score_path),
                patch("models._isoforest._fit_isolation_forest", side_effect=_spy_fit),
                patch("models._isoforest.HOLDOUT_DIAGNOSTICS", holdout_enabled),
                patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 0),
                patch("models._isoforest.DICT_ACCOUNT_IK_PATH", dict_path),
                patch("models._isoforest.DICT_UNIT_IK_PATH", dict_path),
                patch("models._isoforest.DICT_IQR_PATH", iqr_path),
                patch("models._isoforest.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._isoforest.MODEL_PATH", tmp / "isoforest.joblib"),
                patch("models._isoforest.MODEL_META_PATH", tmp / "isoforest_meta.json"),
                patch("models._isoforest.OUTPUT_DIR", tmp),
                patch("models._isoforest.OUTPUT_CSV_PATH", tmp / "isoforest.csv"),
                patch("models._isoforest.OUTPUT_PARQUET_PATH", tmp / "isoforest.parquet"),
                patch("models._isoforest.get_general_logger"),
                patch("models._isoforest.get_drift_logger"),
                patch("models._isoforest.log_execution_event"),
                patch("models._isoforest.log_drift_event"),
            ):
                isoforest.main()
            meta = json.loads((tmp / "isoforest_meta.json").read_text(encoding="utf-8"))
            output = pd.read_parquet(tmp / "isoforest.parquet")
        return fit_rows, meta, output

    def test_auxiliary_fit_uses_only_train_rows_and_final_uses_train_plus_test(self):
        fit_rows, meta, _ = self._run(holdout_enabled=True)
        self.assertEqual(fit_rows, [60, 85])
        block = meta["holdout_diagnostics"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["n_test"], 25)
        self.assertEqual(block["holdout_months"], int(isoforest.TEST_HOLDOUT_MONTHS))
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
            self.assertIsNotNone(block[key])
        self.assertNotEqual(block["threshold_train_only"], meta["threshold_degree"])

    def test_disabled_skips_auxiliary_fit(self):
        fit_rows, meta, _ = self._run(holdout_enabled=False)
        self.assertEqual(fit_rows, [85])
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])

    def test_empty_train_panel_skips_diagnostic_without_aborting(self):
        with patch("builtins.print") as print_mock:
            fit_rows, meta, _ = self._run(holdout_enabled=True, n_train=0)
        self.assertEqual(fit_rows, [25])
        self.assertIn("painel_train vazio", meta["holdout_diagnostics"]["skipped_reason"])
        self.assertTrue(any("AVISO" in str(c.args[0]) for c in print_mock.call_args_list if c.args))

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
        "MODEL_PATH": art / "isoforest.joblib",
        "MODEL_META_PATH": art / "isoforest_meta.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "isoforest.csv",
        "OUTPUT_PARQUET_PATH": out / "isoforest.parquet",
    }
    patches = [patch(f"models._isoforest.{name}", value) for name, value in targets.items()]
    patches += [
        patch("models._isoforest.get_general_logger", return_value=MagicMock()),
        patch("models._isoforest.get_drift_logger", return_value=MagicMock()),
        patch("models._isoforest.log_drift_event", drift_mock),
        patch("models._isoforest.ISOFOR_N_ESTIMATORS", 25),
    ]
    return patches


class TestIsoforestRuntimeScoreOnly(unittest.TestCase):
    """Treino real + score-only em runtime sintetico (fixture de tests/_score_only_fixture.py)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="isoforest_rt_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        with ExitStack() as stack:
            for p in _runtime_patches(cls.base_root, MagicMock()):
                stack.enter_context(p)
            isoforest.train_pipeline()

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
            isoforest.score_pipeline()
        return drift

    def test_artifact_has_hashes_and_holdout(self):
        payload = joblib.load(self.base_root / "model_artifacts" / "isoforest.joblib")
        meta = json.loads((self.base_root / "model_artifacts" / "isoforest_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(len(payload["embedding_dict_sha256"]["dict_account_ik"]), 64)
        self.assertTrue(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNotNone(meta["holdout_diagnostics"]["anomaly_rate_test"])

    def test_contamination_change_warns_and_drift_logs_artifact_value(self):
        root = self._copy_root("contam")
        artifact_contamination = float(joblib.load(root / "model_artifacts" / "isoforest.joblib")["contamination"])
        with patch("builtins.print") as print_mock:
            drift = self._score_only(root, patch("models._isoforest.ISOFOR_CONTAMINATION", 0.10))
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

    def test_score_only_empty_panel_writes_empty_output(self):
        root = self._copy_root("empty")
        score_path = root / "input" / "processed" / "painel_score.parquet"
        pd.read_parquet(score_path).iloc[0:0].to_parquet(score_path, index=False)
        out_parquet = root / "output" / "isoforest.parquet"
        self._score_only(root)
        self.assertEqual(len(pd.read_parquet(out_parquet)), 0)

    def _main(self, root: Path, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in _runtime_patches(root, MagicMock()):
                stack.enter_context(p)
            isoforest.main(**kwargs)

    def test_train_only_without_score_panel(self):
        """--train-only treina e persiste o artefato sem painel_score e sem gravar saidas nem referencias ao score."""
        root = self._copy_root("train_only")
        (root / "input" / "processed" / "painel_score.parquet").unlink()
        for name in ("isoforest.joblib", "isoforest_meta.json"):
            (root / "model_artifacts" / name).unlink()
        self._main(root, train_only=True)
        self.assertTrue((root / "model_artifacts" / "isoforest.joblib").exists())
        self.assertFalse((root / "output" / "isoforest.parquet").exists())
        meta_text = (root / "model_artifacts" / "isoforest_meta.json").read_text(encoding="utf-8")
        self.assertNotIn("painel_score", meta_text)
        self.assertNotIn("score_rows", meta_text)

    def test_train_only_then_score_only_matches_default(self):
        default_root = self._copy_root("default_run")
        split_root = self._copy_root("split_run")
        self._main(default_root)
        self._main(split_root, train_only=True)
        self.assertFalse((split_root / "output" / "isoforest.parquet").exists())
        self._main(split_root, score_only=True)
        expected = pd.read_parquet(default_root / "output" / "isoforest.parquet")
        actual = pd.read_parquet(split_root / "output" / "isoforest.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(
            (split_root / "output" / "isoforest.csv").read_bytes(),
            (default_root / "output" / "isoforest.csv").read_bytes(),
        )


class TestIsoforestRecalibrate(unittest.TestCase):
    """--recalibrate: threshold/offset_ recalculados com a contamination do config, sem retreino nem paineis."""

    NEW_CONTAMINATION = 0.05

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="isoforest_recal_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        cls._run(cls.base_root, train_only=True)
        # Referencia: treino do zero com a nova contamination.
        cls.fresh_root = cls._tmp / "fresh"
        shutil.copytree(cls.base_root, cls.fresh_root)
        cls._run(cls.fresh_root, patch.object(isoforest, "ISOFOR_CONTAMINATION", cls.NEW_CONTAMINATION))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @staticmethod
    def _run(root: Path, *extra: Any, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in [*_runtime_patches(root, MagicMock()), *extra]:
                stack.enter_context(p)
            isoforest.main(**kwargs)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    @staticmethod
    def _artifacts(root: Path) -> tuple[dict, dict]:
        payload = joblib.load(root / "model_artifacts" / "isoforest.joblib")
        meta = json.loads((root / "model_artifacts" / "isoforest_meta.json").read_text(encoding="utf-8"))
        return payload, meta

    def test_same_contamination_reproduces_training_threshold(self):
        payload, meta = self._artifacts(self.base_root)
        recal = payload["recalibration"]
        self.assertEqual(recal["schema_version"], 1)
        self.assertEqual(payload["recalibration_schema_version"], 1)
        self.assertEqual(meta["recalibration_schema_version"], 1)
        self.assertEqual(recal["degree_orientation"], "maior = mais atipico")
        self.assertEqual(recal["reference"]["train_degree"].dtype, np.float64)
        self.assertEqual(len(recal["reference"]["train_degree"]), meta["training_rows_fit"])
        offset = isoforest._offset_from_reference(recal["reference"]["train_degree"], payload["contamination"])
        self.assertEqual(offset, payload["model"].offset_)
        self.assertEqual(-offset, payload["threshold_degree"])
        with patch.object(isoforest, "ISOFOR_CONTAMINATION", payload["contamination"]):
            holdout = isoforest._holdout_from_degrees(recal["holdout"], payload["contamination"])
        # holdout_ik_dicts* (origem dos dicionarios IK do auxiliar, contrato C1) nao vem dos graus.
        self.assertEqual(holdout, {k: v for k, v in meta["holdout_diagnostics"].items() if not k.startswith("holdout_ik_dicts")})
        self.assertEqual(meta["holdout_diagnostics"]["holdout_ik_dicts"], isoforest.HOLDOUT_IK_DICTS_TRAIN)

    def test_recalibrate_equals_training_from_scratch_and_score_only_output(self):
        root = self._copy_root("recal")
        processed = root / "input" / "processed"
        hidden = self._tmp / "recal_hidden"
        hidden.mkdir()
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (processed / name).rename(hidden / name)
        with patch("builtins.print") as print_mock:
            self._run(root, patch.object(isoforest, "ISOFOR_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("Recalibrado", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (hidden / name).rename(processed / name)

        payload, meta = self._artifacts(root)
        fresh_payload, fresh_meta = self._artifacts(self.fresh_root)
        self.assertEqual(payload["threshold_degree"], fresh_payload["threshold_degree"])
        self.assertEqual(payload["model"].offset_, fresh_payload["model"].offset_)
        self.assertEqual(payload["contamination"], self.NEW_CONTAMINATION)
        self.assertEqual(meta["threshold_degree"], fresh_meta["threshold_degree"])
        self.assertEqual(meta["contamination"], self.NEW_CONTAMINATION)
        self.assertEqual(meta["parameters"]["contamination"], self.NEW_CONTAMINATION)
        self.assertEqual(meta["holdout_diagnostics"], fresh_meta["holdout_diagnostics"])
        self.assertIn("recalibrated_at", meta)
        history = meta["recalibration_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["contamination_nova"], self.NEW_CONTAMINATION)
        self.assertEqual(history[0]["threshold_novo"], payload["threshold_degree"])
        self.assertEqual(history[0]["contamination_anterior"], float(isoforest.ISOFOR_CONTAMINATION))

        with patch("builtins.print") as print_mock:
            self._run(root, patch.object(isoforest, "ISOFOR_CONTAMINATION", self.NEW_CONTAMINATION), score_only=True)
        self.assertNotIn("AVISO", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        expected = pd.read_parquet(self.fresh_root / "output" / "isoforest.parquet")
        actual = pd.read_parquet(root / "output" / "isoforest.parquet")
        self.assertGreater(len(actual), 0)
        pd.testing.assert_frame_equal(actual, expected)

    def test_recalibrate_without_recalibration_block_raises(self):
        root = self._copy_root("legacy")
        model_path = root / "model_artifacts" / "isoforest.joblib"
        payload = joblib.load(model_path)
        payload.pop("recalibration")
        joblib.dump(payload, model_path)
        with patch("sys.stderr"):
            with self.assertRaises(RuntimeError) as ctx:
                self._run(root, patch.object(isoforest, "ISOFOR_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("python src/models/_isoforest.py", str(ctx.exception))

    def test_same_contamination_is_noop(self):
        root = self._copy_root("noop")
        art = root / "model_artifacts"
        before = {name: (art / name).read_bytes() for name in ("isoforest.joblib", "isoforest_meta.json")}
        with patch("builtins.print") as print_mock:
            self._run(root, recalibrate=True)
        self.assertIn("nada a recalibrar", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self.assertEqual({name: (art / name).read_bytes() for name in before}, before)

def _write_ik_dict_r6(path: Path, dim: int, scale: float) -> None:
    c2v = {"OOV": [0.0] * dim, "AUTO": [0.0] * dim, "10000": [scale] * dim}
    path.write_text(json.dumps({"category_to_vector": c2v}), encoding="utf-8")


def _ik_dict_pair_r6(tmp: Path, suffix: str, scale: float) -> tuple[Path, Path]:
    acc = tmp / f"dict_account_ik{suffix}.json"
    unit = tmp / f"dict_unit_ik{suffix}.json"
    _write_ik_dict_r6(acc, 3, scale)
    _write_ik_dict_r6(unit, 2, scale)
    return acc, unit


class TestIsoforestRound6(unittest.TestCase):
    """Rodada 6: dicts IK so do painel_train (C1), dedup no score, escrita atomica."""

    def test_holdout_uses_train_only_ik_dicts_when_present(self):
        """Contrato C1: o auxiliar do diagnostico usa dict_*_ik_train.json e o meta registra a origem."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            train_acc, train_unit = _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = isoforest._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = isoforest._load_embedding_dictionary(full_unit, "area_depto")
            with patch("models._isoforest.DICT_ACCOUNT_IK_TRAIN_PATH", train_acc), patch("models._isoforest.DICT_UNIT_IK_TRAIN_PATH", train_unit):
                h_acc, h_unit, info = isoforest._load_holdout_embedding_dictionaries(account, unit)
            self.assertEqual(info["holdout_ik_dicts"], isoforest.HOLDOUT_IK_DICTS_TRAIN)
            self.assertEqual(h_acc["category_to_vector"]["10000"], [2.0] * 3)
            self.assertEqual(h_unit["category_to_vector"]["10000"], [2.0] * 2)
            self.assertEqual(info["holdout_ik_dicts_sha256"], isoforest._embedding_hashes(h_acc, h_unit))
            self.assertNotEqual(info["holdout_ik_dicts_sha256"], isoforest._embedding_hashes(account, unit))

    def test_holdout_falls_back_to_full_ik_dicts_with_warning(self):
        """Sem os dicts so do painel_train: dicionarios completos e holdout_ik_dicts = 'train+test (otimista)'."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = isoforest._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = isoforest._load_embedding_dictionary(full_unit, "area_depto")
            # so um dos dois presente tambem cai no fallback
            with patch("models._isoforest.DICT_ACCOUNT_IK_TRAIN_PATH", tmp / "dict_account_ik_train.json"), patch("models._isoforest.DICT_UNIT_IK_TRAIN_PATH", tmp / "ausente.json"):
                h_acc, h_unit, info = isoforest._load_holdout_embedding_dictionaries(account, unit)
                message = isoforest._holdout_ik_fallback_message()
        self.assertIs(h_acc, account)
        self.assertIs(h_unit, unit)
        self.assertEqual(info["holdout_ik_dicts"], "train+test (otimista)")
        self.assertIn("ausente.json", message)
        self.assertNotIn("dict_account_ik_train.json", message)

    def test_persist_model_is_atomic(self):
        """Falha ao gravar o meta nao altera o artefato anterior nem deixa temporarios (tmp + os.replace, meta por ultimo)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = tmp / "isoforest.joblib", tmp / "isoforest_meta.json"
            model_path.write_bytes(b"payload antigo")
            meta_path.write_text("meta antigo", encoding="utf-8")
            replaced: list[str] = []
            real_replace = isoforest.os.replace
            with (
                patch("models._isoforest.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._isoforest.MODEL_PATH", model_path),
                patch("models._isoforest.MODEL_META_PATH", meta_path),
                patch("models._isoforest.json.dump", side_effect=OSError("disco cheio")),
            ):
                with self.assertRaises(OSError):
                    isoforest._persist_model(**_persist_kwargs(self._model(), self._training_meta()))
            self.assertEqual(model_path.read_bytes(), b"payload antigo")
            self.assertEqual(meta_path.read_text(encoding="utf-8"), "meta antigo")
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), sorted([model_path.name, meta_path.name]))
            with (
                patch("models._isoforest.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._isoforest.MODEL_PATH", model_path),
                patch("models._isoforest.MODEL_META_PATH", meta_path),
                patch("models._isoforest.os.replace", side_effect=lambda a, b: (replaced.append(Path(b).name), real_replace(a, b))),
            ):
                isoforest._persist_model(**_persist_kwargs(self._model(), self._training_meta()))
            self.assertEqual(replaced, [model_path.name, meta_path.name])
            joblib.load(model_path)
            json.loads(meta_path.read_text(encoding="utf-8"))

    def _model(self):
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(n_estimators=4, max_samples=16, contamination=0.05, random_state=3)
        return model.fit(np.random.default_rng(3).normal(size=(32, 27)).astype(np.float32))

    def _training_meta(self):
        return {"training_rows_total": 32, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0, "training_rows_fit": 32}

    def test_score_dedup_is_bitwise_identical(self):
        """Item 37: _score_samples_batched pontua so as linhas distintas; resultado = score_samples integral."""
        from sklearn.ensemble import IsolationForest

        rng = np.random.default_rng(8)
        base = rng.normal(size=(300, 27)).astype(np.float32)
        X = base[rng.integers(0, 300, 2000)]
        model = IsolationForest(n_estimators=30, max_samples=64, random_state=2).fit(base)
        reference = model.score_samples(X)
        calls: list[int] = []
        real = model.score_samples

        def _spy(Xb):
            calls.append(len(Xb))
            return real(Xb)

        with patch.object(model, "score_samples", side_effect=_spy):
            got = isoforest._score_samples_batched(model, X, 256, 2)
        np.testing.assert_array_equal(got, reference)
        self.assertEqual(sum(calls), len(np.unique(X, axis=0)))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


