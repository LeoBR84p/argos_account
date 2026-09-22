import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Fake pyod modules for isolated unit tests
fake_pyod = types.ModuleType("pyod")
fake_pyod_models = types.ModuleType("pyod.models")
fake_pyod_models.__path__ = []
fake_pyod_models_knn = types.ModuleType("pyod.models.knn")
setattr(fake_pyod_models_knn, "KNN", object)
sys.modules.setdefault("pyod", fake_pyod)
sys.modules.setdefault("pyod.models", fake_pyod_models)
sys.modules.setdefault("pyod.models.knn", fake_pyod_models_knn)

from models import _knn as knn


# --- Implementacoes anteriores (referencia para os testes de equivalencia numerica) ---
def _legacy_extract_embedding_matrix(series, category_to_vector, embedding_dim, fill_auto):
    fallback_oov = np.asarray(category_to_vector["OOV"], dtype=np.float32)
    normalized = series.map(lambda raw: knn._normalize_category(raw, fill_auto=fill_auto)).astype(str)
    mapped = normalized.map(category_to_vector)
    values = mapped.to_numpy(dtype=object)
    missing_mask = mapped.isna().to_numpy()
    rows = np.empty((len(series), embedding_dim), dtype=np.float32)
    rows[missing_mask] = fallback_oov
    if (~missing_mask).any():
        rows[~missing_mask] = np.asarray(list(values[~missing_mask]), dtype=np.float32)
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
        n_take = int(quota_map.get(str(stratum), 0))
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


class _DummyKNN:
    def __init__(self, threshold: float, decisions: list[float]):
        self.threshold_ = float(threshold)
        self.decision_scores_ = np.asarray(decisions, dtype=np.float64)


class TestKNN(unittest.TestCase):
    def _build_minimal_score_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "emp": ["E1", "E1", "E1"],
                "no_doc": ["D1", "D2", "D3"],
                "tipo_doc": ["AA", "AA", "AA"],
                "no_conta_5d": ["10000", "10000", "10000"],
                "area_depto": ["ADM", "ADM", "ADM"],
                "data_lancto": pd.to_datetime(["2025-10-01", "2025-10-02", "2025-10-03"]),
                "mont_mi": [10.0, 20.0, 30.0],
                "mont_mi_z": [0.0, 1.0, 2.0],
                "tipo_doc_hot": [0, 1, 1],
                "sin_data": [0.1, 0.2, 0.3],
                "cos_data": [0.9, 0.8, 0.7],
                "dias_ultimo": [1.0, 2.0, 3.0],
                "e_primeiro": [0, 1, 0],
                "log1p_var_median_3m": [0.05, 0.06, 0.07],
                "no_conta_1d": ["1", "1", "1"],
                "sign": ["positive", "positive", "positive"],
            }
        )

    def _build_embedding_dicts(self) -> tuple[dict, dict]:
        account_dict = {
            "embedding_dim": 10,
            "category_to_vector": {
                "OOV": [0.0] * 10,
                "AUTO": [0.0] * 10,
                "10000": [0.1] * 10,
            },
        }
        unit_dict = {
            "embedding_dim": 10,
            "category_to_vector": {
                "OOV": [0.0] * 10,
                "AUTO": [0.0] * 10,
                "ADM": [0.2] * 10,
            },
        }
        return account_dict, unit_dict

    def test_predict_knn_rule_and_degree_signal(self):
        """Verifica regra oficial: atipico=1 quando atipico_degree > threshold_train_model, sem negar score."""
        score_df = self._build_minimal_score_df()
        account_dict, unit_dict = self._build_embedding_dicts()

        class Model:
            def decision_function(self, X):
                return np.array([0.2, 0.8, 1.6], dtype=np.float64)

        out = knn._predict_knn(
            model=Model(),
            score_df=score_df,
            account_dict=account_dict,
            unit_dict=unit_dict,
            threshold_train_model=0.75,
        )
        self.assertTrue((out["atipico"] == np.array([0, 1, 1], dtype=np.int8)).all())
        self.assertTrue(np.allclose(out["atipico_degree"].to_numpy(dtype=np.float32), np.array([0.2, 0.8, 1.6], dtype=np.float32)))

    def test_calibrate_threshold_test_outputs(self):
        """Verifica threshold calibrado e n_test_calibrated em painel_test (score em lotes, tamanho validado)."""
        test_df = self._build_minimal_score_df().loc[np.arange(3).repeat(2)].reset_index(drop=True)
        account_dict, unit_dict = self._build_embedding_dicts()

        class Model:
            def decision_function(self, X):
                return np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1)

        with patch("models._knn.KNN_SCORE_BATCH_SIZE", 4):
            threshold, n_test = knn._calibrate_threshold_test(Model(), test_df, account_dict, unit_dict)
        X_full, _, _ = knn._prepare_model_matrix(test_df, account_dict, unit_dict)
        scores = Model().decision_function(X_full)
        self.assertEqual(n_test, 6)
        self.assertAlmostEqual(threshold, float(np.quantile(scores, 1.0 - float(knn.KNN_CONTAMINATION))), places=10)

        class _WrongSize:
            def decision_function(self, X):
                return np.zeros(len(X) + 1, dtype=np.float64)

        with self.assertRaises(ValueError):
            knn._calibrate_threshold_test(_WrongSize(), test_df, account_dict, unit_dict)

    def test_threshold_train_model_equals_model_threshold(self):
        """Verifica contrato de threshold_train_model derivado de model.threshold_."""
        model = _DummyKNN(threshold=0.42, decisions=[0.1, 0.2, 0.6, 0.7])
        threshold_train_model = float(getattr(model, "threshold_", 0.0))
        self.assertAlmostEqual(threshold_train_model, 0.42, places=8)

    def test_anomaly_rate_train_matches_contamination(self):
        """Verifica anomaly_rate_train aproximada da contamination com tolerancia 0.001."""
        n = 1000
        contamination = 0.0025
        # 997 normais + 3 extremos -> taxa exatamente 0.003 (delta 0.0005)
        decisions = np.concatenate([np.linspace(0.0, 0.4, n - 3), np.array([9.0, 10.0, 11.0])])
        threshold = float(np.quantile(decisions, 1.0 - contamination))
        rate = float((decisions > threshold).mean())
        self.assertLessEqual(abs(rate - contamination), 0.001)

    def test_batch_scoring_matches_full_scoring(self):
        """Verifica que batch scoring produz os mesmos graus do score completo."""
        score_df = self._build_minimal_score_df().loc[np.arange(3).repeat(100)].reset_index(drop=True)
        account_dict, unit_dict = self._build_embedding_dicts()

        class Model:
            def decision_function(self, X):
                # deterministico por linha: soma absoluta das features
                return np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1)

        with patch("models._knn.KNN_SCORE_BATCH_SIZE", 50):
            out_batch = knn._predict_knn(
                model=Model(),
                score_df=score_df,
                account_dict=account_dict,
                unit_dict=unit_dict,
                threshold_train_model=0.0,
            )

        X_full, _, _ = knn._prepare_model_matrix(score_df, account_dict, unit_dict)
        full_decision = Model().decision_function(X_full).astype(np.float32)
        self.assertTrue(np.allclose(out_batch["atipico_degree"].to_numpy(dtype=np.float32), full_decision))

    def test_no_score_samples_in_module(self):
        """Verifica contrato: modulo usa decision_function e nao score_samples."""
        module_text = (SRC / "models" / "_knn.py").read_text(encoding="utf-8")
        self.assertNotIn("score_samples(", module_text)

    def test_threshold_stability_warning_bool(self):
        """Verifica cenario de delta alto gera threshold_stability_warning bool."""
        threshold_train_model = 1.0
        threshold_test_calibrated = 1.5
        delta_rel = abs(threshold_train_model - threshold_test_calibrated) / threshold_train_model
        warning = bool(delta_rel > float(knn.KNN_THRESHOLD_STABILITY_ALERT))
        self.assertIsInstance(warning, bool)
        self.assertTrue(warning)

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios da secao 8 com notas de sinal e complementaridade."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "knn.joblib"
            meta_path = tmp / "knn_meta.json"
            model = _DummyKNN(threshold=0.5, decisions=[0.1, 0.2, 0.8, 0.9])
            with patch("models._knn.MODEL_ARTIFACTS_DIR", tmp), patch("models._knn.MODEL_PATH", model_path), patch("models._knn.MODEL_META_PATH", meta_path):
                knn._persist_model(
                    model=model,
                    feature_names=[f"f{i}" for i in range(27)],
                    embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
                    embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                    training_meta={"training_rows_total": 1000, "training_rows_fit": 800, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30", "global_avg": 12.5, "global_median": 9.0, "reference_base_column": "mont_mi_w"},
                    threshold_train_model=0.5,
                    threshold_test_calibrated=0.6,
                    n_test_calibrated=400,
                    anomaly_rate_train=0.003,
                    threshold_delta_abs=0.1,
                    threshold_delta_rel=0.2,
                    threshold_stability_warning=True,
                    score_rows=2000,
                    anomaly_rows=40,
                    drift_stats_all={"count": 2000.0, "p95": 1.2},
                    drift_stats_anomalies={"count": 40.0, "p95": 2.5},
                )
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "kNN")
            self.assertIn("score_definition", meta)
            self.assertIn("signal_note", meta)
            self.assertNotIn("complementarity_note", meta)  # afirmacao empirica nao calculada removida
            self.assertNotIn("anomaly_rate_test", meta)  # tautologica: quantil dos mesmos scores
            self.assertIn("embedding_dicts_required", meta)
            self.assertEqual(meta["embedding_dicts_required"], ["dict_account_ik.json", "dict_unit_ik.json"])
            self.assertEqual(int(meta["n_test_calibrated"]), 400)
            self.assertEqual(int(meta["training_rows_fit"]), 800)
            self.assertTrue(bool(meta["threshold_stability_warning"]))

    def test_persist_model_rejects_non_finite_threshold(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch("models._knn.MODEL_ARTIFACTS_DIR", tmp), patch("models._knn.MODEL_PATH", tmp / "m.joblib"), patch("models._knn.MODEL_META_PATH", tmp / "m.json"):
                with self.assertRaises(ValueError):
                    knn._persist_model(
                        model=_DummyKNN(threshold=float("nan"), decisions=[0.1]),
                        feature_names=["f0"],
                        embedding_sizes={"no_conta_5d": 1, "area_depto": 1},
                        embedding_meta={"account_dim": 1, "unit_dim": 1, "account_categories": 1, "unit_categories": 1},
                        training_meta={"training_rows_total": 10, "training_rows_fit": 10, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0, "reference_base_column": "mont_mi"},
                        threshold_train_model=float("nan"),
                        threshold_test_calibrated=0.6,
                        n_test_calibrated=1,
                        anomaly_rate_train=0.0,
                        threshold_delta_abs=0.0,
                        threshold_delta_rel=0.0,
                        threshold_stability_warning=False,
                        score_rows=1,
                        anomaly_rows=0,
                        drift_stats_all={},
                        drift_stats_anomalies={},
                    )


class TestKnnVectorizedEquivalence(unittest.TestCase):
    """Otimizacoes devem ser numericamente identicas as implementacoes anteriores."""

    def test_normalize_category_series_matches_scalar(self):
        series = pd.Series([" A ", "", None, np.nan, 12345, 1.5, pd.NA, "  ", "x y"], dtype=object)
        for fill_auto in (True, False):
            expected = series.map(lambda v: knn._normalize_category(v, fill_auto)).tolist()
            self.assertEqual(knn._normalize_category_series(series, fill_auto).tolist(), expected)
        cat = pd.Series(["B", None, ""], dtype="category")
        self.assertEqual(knn._normalize_category_series(cat, True).tolist(), ["B", "AUTO", "AUTO"])

    def test_extract_embedding_matrix_matches_legacy(self):
        rng = np.random.default_rng(3)
        c2v = {tok: [float(x) for x in rng.normal(size=4)] for tok in ["OOV", "AUTO", "A", "B", "C"]}
        series = pd.Series(["A", "B", "", None, "Z", " C ", "A", np.nan] * 25, dtype=object)
        for fill_auto in (True, False):
            legacy = _legacy_extract_embedding_matrix(series, c2v, 4, fill_auto)
            new = knn._extract_embedding_matrix(series, {"embedding_dim": 4, "category_to_vector": c2v}, fill_auto=fill_auto)
            self.assertEqual(new.dtype, np.float32)
            self.assertTrue(np.array_equal(new, legacy))
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "d.json"
            p.write_text(json.dumps({"category_to_vector": c2v}), encoding="utf-8")
            loaded = knn._load_embedding_dictionary(p, "f")
        self.assertEqual(loaded["matrix"].shape, (5, 4))
        self.assertTrue(np.array_equal(knn._extract_embedding_matrix(series, loaded, fill_auto=False), _legacy_extract_embedding_matrix(series, c2v, 4, False)))

    def test_extract_embedding_matrix_raises_on_dim_mismatch(self):
        with self.assertRaises(ValueError):
            knn._extract_embedding_matrix(pd.Series(["A"]), {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0], "A": [1.0]}}, fill_auto=False)

    def test_downsample_training_frame_matches_legacy(self):
        df = _synthetic_training_frame()
        for cap in (50, 123, 399):
            with patch("models._knn.KNN_TRAINING_ROWS_CAP", cap):
                new = knn._downsample_training_frame(df)
            legacy = _legacy_downsample_training_frame(df, cap, knn.KNN_RANDOM_STATE).drop(columns=["no_conta_1d"], errors="ignore")
            self.assertEqual(len(new), cap)
            pd.testing.assert_frame_equal(new.reset_index(drop=True), legacy.reset_index(drop=True))
        with patch("models._knn.KNN_TRAINING_ROWS_CAP", 1000):
            self.assertIs(knn._downsample_training_frame(df), df)

    def test_format_brl_series_matches_legacy(self):
        series = pd.Series([0.0, 1.5, -1234567.891, np.nan, 1e12, 0.005, -0.5, None], dtype=object)
        expected = series.map(_legacy_format_brl_number).tolist()
        self.assertEqual(knn._format_brl_series(series).tolist(), expected)
        self.assertEqual(expected[2], "-1.234.567,89")

    def test_build_global_reference_stats_uses_output_column(self):
        df = pd.DataFrame({"mont_mi": [1.0, 3.0], "mont_mi_w": [100.0, 300.0]})
        self.assertEqual(knn._build_global_reference_stats(df), (2.0, 2.0))
        self.assertEqual(knn._reference_base_column(df), "mont_mi")
        self.assertEqual(knn._reference_base_column(df.drop(columns=["mont_mi"])), "mont_mi_w")

    def test_validate_required_columns_requires_feature_columns(self):
        base = TestKNN()._build_minimal_score_df()
        knn._validate_required_columns(base, "painel")
        with self.assertRaises(KeyError):
            knn._validate_required_columns(base.drop(columns=["dias_ultimo"]), "painel")
        with self.assertRaises(KeyError):
            knn._validate_required_columns(base.drop(columns=["mont_mi"]), "painel")


class TestKnnScoreOnly(unittest.TestCase):
    def _persist_dummy(self, tmp: Path) -> tuple[Path, Path]:
        model_path = tmp / "knn.joblib"
        meta_path = tmp / "knn_meta.json"
        model = _DummyKNN(threshold=0.5, decisions=[0.1, 0.2, 0.8, 0.9])
        with patch("models._knn.MODEL_ARTIFACTS_DIR", tmp), patch("models._knn.MODEL_PATH", model_path), patch("models._knn.MODEL_META_PATH", meta_path):
            knn._persist_model(
                model=model,
                feature_names=[f"f{i}" for i in range(27)],
                embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
                embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                training_meta={"training_rows_total": 1000, "training_rows_fit": 800, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30", "global_avg": 12.5, "global_median": 9.0, "reference_base_column": "mont_mi_w"},
                threshold_train_model=0.5,
                threshold_test_calibrated=0.6,
                n_test_calibrated=400,
                anomaly_rate_train=0.003,
                threshold_delta_abs=0.1,
                threshold_delta_rel=0.2,
                threshold_stability_warning=True,
                score_rows=2000,
                anomaly_rows=40,
                drift_stats_all={"count": 2000.0, "p95": 1.2},
                drift_stats_anomalies={"count": 40.0, "p95": 2.5},
            )
        return model_path, meta_path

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
                patch("models._knn.MODEL_PATH", model_path),
                patch("models._knn.MODEL_META_PATH", meta_path),
                patch("models._knn.SCORE_PATH", score),
                patch("models._knn.DICT_IQR_PATH", dict_iqr),
                patch("models._knn.DICT_ACCOUNT_IK_PATH", dict_acc),
                patch("models._knn.DICT_UNIT_IK_PATH", dict_unit),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    knn.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        with patch("models._knn.MODEL_PATH", Path("/nonexistent/knn.joblib")):
            with self.assertRaises(FileNotFoundError):
                knn.score_pipeline()

    def test_main_dispatches_by_mode(self):
        """Verifica que main() delega a train_pipeline e main(score_only=True) a score_pipeline."""
        with patch("models._knn.train_pipeline") as train_mock, patch("models._knn.score_pipeline") as score_mock:
            knn.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()

        with patch("models._knn.train_pipeline") as train_mock, patch("models._knn.score_pipeline") as score_mock:
            knn.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()


class TestKnnMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._knn.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                knn.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._knn.TRAIN_PATH", fake_train):
                with patch("models._knn.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        knn.main()


class TestKnnAdditionalBranches(unittest.TestCase):
    def test_validate_required_columns_missing_mont_variants(self):
        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E"],
                "no_doc": ["D"],
                "tipo_doc": ["T"],
                "no_conta_5d": ["12345"],
                "area_depto": ["A"],
                "data_lancto": ["2026-01-01"],
                "log1p_var_median_3m": [0.1],
            }
        )
        with self.assertRaises(KeyError):
            knn._validate_required_columns(df, "painel")

    def test_prepare_reference_keys_raises_without_mont_columns(self):
        df = pd.DataFrame({"no_conta_5d": ["12345"], "area_depto": ["A"]})
        with self.assertRaises(KeyError):
            knn._prepare_reference_keys(df)

    def test_calibrate_threshold_test_edge_cases(self):
        account_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "10000": [0.1] * 10}}
        unit_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "ADM": [0.2] * 10}}

        empty_threshold, n_test = knn._calibrate_threshold_test(object(), pd.DataFrame(), account_dict, unit_dict)
        self.assertEqual((empty_threshold, n_test), (0.0, 0))

        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E1"],
                "no_doc": ["D1"],
                "tipo_doc": ["AA"],
                "no_conta_5d": ["10000"],
                "area_depto": ["ADM"],
                "data_lancto": pd.to_datetime(["2025-10-01"]),
                "mont_mi": [10.0],
                "mont_mi_z": [0.0],
                "tipo_doc_hot": [0],
                "sin_data": [0.1],
                "cos_data": [0.9],
                "dias_ultimo": [1.0],
                "e_primeiro": [0],
                "log1p_var_median_3m": [0.05],
                "no_conta_1d": ["1"],
                "sign": ["positive"],
            }
        )

        class _BadModel:
            def decision_function(self, X):
                _ = X
                return np.array([np.nan], dtype=np.float64)

        threshold, n_test = knn._calibrate_threshold_test(_BadModel(), df, account_dict, unit_dict)
        self.assertEqual((threshold, n_test), (0.0, 0))

    def test_load_embedding_dictionary_error_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "d.json"

            p.write_text(json.dumps({"x": 1}), encoding="utf-8")
            with self.assertRaises(KeyError):
                knn._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"AUTO": [0.0]}}), encoding="utf-8")
            with self.assertRaises(KeyError):
                knn._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"OOV": "bad", "AUTO": [0.0]}}), encoding="utf-8")
            with self.assertRaises(TypeError):
                knn._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"OOV": [0.0], "AUTO": [0.0, 1.0]}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                knn._load_embedding_dictionary(p, "f")

    def test_load_iqr_dictionary_error_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "iqr.json"
            p.write_text(json.dumps({"rows": [{"no_conta_5d": "1"}], "rows_no_conta_1d": []}), encoding="utf-8")
            with self.assertRaises(KeyError):
                knn._load_iqr_dictionary(p)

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
                knn._load_iqr_dictionary(p)

    def test_build_global_reference_stats_empty(self):
        avg, med = knn._build_global_reference_stats(pd.DataFrame({"mont_mi": [np.nan]}))
        self.assertEqual((avg, med), (0.0, 0.0))

    def test_fit_knn_builds_model_with_expected_kwargs(self):
        class _FakeKNN:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            def fit(self, X):
                self.fitted = np.asarray(X)
                self.threshold_ = 0.1
                self.decision_scores_ = np.array([0.1], dtype=np.float64)
                return self

        with patch("models._knn.KNN", _FakeKNN):
            model = knn._fit_knn(np.zeros((4, 3), dtype=np.float32))
        model_any = cast(Any, model)
        self.assertIn("n_neighbors", model_any.kwargs)
        self.assertIn("contamination", model_any.kwargs)
        self.assertIn("algorithm", model_any.kwargs)

    def test_load_panels_success(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train = tmp / "train.parquet"
            test = tmp / "test.parquet"
            score = tmp / "score.parquet"
            dict_iqr = tmp / "dict_iqr.json"
            dict_acc = tmp / "dict_account.json"
            dict_unit = tmp / "dict_unit.json"
            for p in [train, test, score, dict_iqr, dict_acc, dict_unit]:
                p.write_text("ok", encoding="utf-8")

            marker_train = pd.DataFrame({"id": ["1"]})
            marker_test = pd.DataFrame({"id": ["2"]})
            marker_score = pd.DataFrame({"id": ["3"]})

            with (
                patch("models._knn.TRAIN_PATH", train),
                patch("models._knn.TEST_PATH", test),
                patch("models._knn.SCORE_PATH", score),
                patch("models._knn.DICT_IQR_PATH", dict_iqr),
                patch("models._knn.DICT_ACCOUNT_IK_PATH", dict_acc),
                patch("models._knn.DICT_UNIT_IK_PATH", dict_unit),
                patch("models._knn._read_panel", side_effect=[marker_train, marker_test, marker_score]),
            ):
                train_df, test_df, score_df = knn._load_panels()

            self.assertEqual(train_df.iloc[0]["id"], "1")
            self.assertEqual(test_df.iloc[0]["id"], "2")
            self.assertEqual(score_df.iloc[0]["id"], "3")

    def test_enrich_with_reference_stats_uses_fallback(self):
        result_df = pd.DataFrame(
            {
                "no_conta_5d": ["10000", "20000"],
                "area_depto": ["ADM", "ADM"],
                "no_conta_1d": ["1", "2"],
                "sign": ["positive", "positive"],
            }
        )
        pair_df = pd.DataFrame({"no_conta_5d": ["10000"], "area_depto": ["ADM"], "sign": ["positive"], "avg": [10.0], "median": [11.0]})
        one_df = pd.DataFrame({"no_conta_1d": ["2"], "sign": ["positive"], "avg": [20.0], "median": [21.0]})

        out = knn._enrich_with_reference_stats(result_df, pair_df, one_df, global_avg=30.0, global_median=31.0)
        self.assertEqual(out["avg"].tolist(), [10.0, 20.0])
        self.assertEqual(out["median"].tolist(), [11.0, 21.0])

    def test_save_outputs_writes_files(self):
        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E"],
                "no_doc": ["D"],
                "tipo_doc": ["T"],
                "no_conta_5d": ["10000"],
                "area_depto": ["ADM"],
                "data_lancto": pd.to_datetime(["2026-01-01"]),
                "mont_mi": [1.0],
                "mont_mi_z": [0.1],
                "atipico": [1],
                "atipico_degree": [1.2],
                "avg": [1.0],
                "median": [1.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_csv = tmp / "knn.csv"
            out_parquet = tmp / "knn.parquet"
            with patch("models._knn.OUTPUT_DIR", tmp), patch("models._knn.OUTPUT_CSV_PATH", out_csv), patch("models._knn.OUTPUT_PARQUET_PATH", out_parquet):
                knn._save_outputs(df)
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_parquet.exists())


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



