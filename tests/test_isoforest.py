import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _isoforest as isoforest
class TestIsoforest(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica mapeamento de categoria nula e vazia para AUTO/OOV."""
        self.assertEqual(isoforest._normalize_category(None, True), "AUTO")
        self.assertEqual(isoforest._normalize_category(None, False), "OOV")
        self.assertEqual(isoforest._normalize_category(" ", True), "AUTO")
        self.assertEqual(isoforest._normalize_category(" AB ", False), "AB")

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

    def test_format_brl_number(self):
        """Verifica formatacao monetaria brasileira para casos padrao."""
        self.assertEqual(isoforest._format_brl_number(1234.56), "1.234,56")
        self.assertEqual(isoforest._format_brl_number(-10), "-10,00")
        self.assertEqual(isoforest._format_brl_number(np.nan), "")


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
            "reference_base_column": "mont_mi_w",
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
                isoforest._persist_model(
                    model,
                    [f"f{i}" for i in range(27)],
                    {"no_conta_5d": 10, "area_depto": 10},
                    training_meta,
                    16,
                    {"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                )
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], 1)
            self.assertAlmostEqual(float(container["threshold_degree"]), float(-model.offset_), places=6)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5, places=6)
            self.assertAlmostEqual(float(container["global_median"]), 9.75, places=6)
            self.assertEqual(container["reference_base_column"], "mont_mi_w")
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertEqual(meta["training_rows_fit"], 32)

    def test_persist_model_rejects_non_finite_threshold(self):
        """Verifica que threshold/estatisticas nao finitos impedem a persistencia (nunca NaN no JSON)."""
        model = SimpleNamespace(offset_=np.nan)
        training_meta = {"training_rows_total": 10, "training_rows_fit": 10, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0, "reference_base_column": "mont_mi"}
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with (
                patch("models._isoforest.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._isoforest.MODEL_PATH", tmp / "m.joblib"),
                patch("models._isoforest.MODEL_META_PATH", tmp / "m.json"),
            ):
                with self.assertRaises(ValueError):
                    isoforest._persist_model(model, ["f"], {"no_conta_5d": 1, "area_depto": 1}, training_meta, 1, {"account_dim": 1, "unit_dim": 1, "account_categories": 1, "unit_categories": 1})
                self.assertFalse((tmp / "m.joblib").exists())

    def test_collect_training_metadata_reports_reference_base_column(self):
        # Mesma coluna que _prepare_reference_keys usa para mont_mi/sign (mont_mi se existir, senao mont_mi_w).
        df = pd.DataFrame({"data_lancto": ["2024-01-01", "2024-02-01"], "mont_mi_w": [10.0, 20.0], "mont_mi": [1.0, 2.0]})
        meta = isoforest._collect_training_metadata(df)
        self.assertEqual(meta["reference_base_column"], "mont_mi")
        self.assertAlmostEqual(meta["global_avg"], 1.5, places=4)
        meta_no_mi = isoforest._collect_training_metadata(df.drop(columns=["mont_mi"]))
        self.assertEqual(meta_no_mi["reference_base_column"], "mont_mi_w")
        self.assertAlmostEqual(meta_no_mi["global_avg"], 15.0, places=4)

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

    def test_main_dispatches_by_score_only_flag(self):
        """Verifica que main() chama train_pipeline e main(score_only=True) chama score_pipeline."""
        with patch.object(isoforest, "train_pipeline") as train_mock, patch.object(isoforest, "score_pipeline") as score_mock:
            isoforest.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()
        with patch.object(isoforest, "train_pipeline") as train_mock, patch.object(isoforest, "score_pipeline") as score_mock:
            isoforest.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()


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
        normalized = series.map(lambda raw: isoforest._normalize_category(raw, fill_auto=fill_auto)).astype(str)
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
            expected = s.map(lambda x: isoforest._normalize_category(x, fill_auto=fill_auto)).astype(object)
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
        expected = s.apply(isoforest._format_brl_number).tolist()
        self.assertEqual(isoforest._format_brl_series(s).tolist(), expected)

    def test_validate_required_columns_requires_used_features(self):
        df = _synthetic_panel(5, seed=1)
        isoforest._validate_required_columns(df, "painel")
        with self.assertRaises(KeyError):
            isoforest._validate_required_columns(df.drop(columns=["sin_data"]), "painel")
        with self.assertRaises(KeyError):
            isoforest._validate_required_columns(df.drop(columns=["mont_mi"]), "painel")
        isoforest._validate_required_columns(df.drop(columns=["mont_mi"]).assign(mont_mi_w=1.0), "painel")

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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


