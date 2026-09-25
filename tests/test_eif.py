import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _eif as eif  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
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


def _dummy_scaler() -> Any:
    return eif.StandardScaler().fit(np.random.default_rng(0).normal(size=(20, len(eif.SCALAR_FEATURES))))


class TestEIF(unittest.TestCase):
    def test_c_factor_non_negative(self):
        """Verifica fator c(n) em casos limite e n regular."""
        self.assertEqual(eif._c_factor(0), 0.0)
        self.assertEqual(eif._c_factor(1), 0.0)
        # Convencao de Liu et al. (2008) / sklearn: c(2) = 1 (nao 2(ln 1 + gamma) - 1).
        self.assertEqual(eif._c_factor(2), 1.0)
        self.assertGreater(eif._c_factor(10), 0.0)
        self.assertAlmostEqual(eif._c_factor(10), 2.0 * (np.log(9.0) + 0.5772156649) - 2.0 * 9.0 / 10.0, places=9)

    def test_eif_tree_path_lengths_vectorized_finite(self):
        """Verifica que path_lengths vetorizado retorna valores finitos."""
        X_train = np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [0.5, 0.2],
                [0.2, 0.7],
            ],
            dtype=np.float32,
        )
        tree = eif.EIFTree(d=2, max_depth=4)
        rng = np.random.default_rng(123)
        tree.fit(X_train, rng)
        c_cache = np.array([eif._c_factor(i) for i in range(10)], dtype=np.float64)
        X_new = np.array([[0.1, 0.1], [2.0, 2.0]], dtype=np.float32)
        out = tree.path_lengths_vectorized(X_new, c_cache)
        self.assertEqual(out.shape, (2,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_eif_tree_normals_float64_with_float32_values(self):
        """Verifica contrato: normals/intercepts em float64 (sem cast por passo) com valores arredondados em float32."""
        X_train = np.random.default_rng(5).normal(size=(64, 7)).astype(np.float32)
        tree = eif.EIFTree(d=7, max_depth=6)
        tree.fit(X_train, np.random.default_rng(5))
        self.assertEqual(tree.normals.dtype, np.float64)
        self.assertEqual(tree.intercepts.dtype, np.float64)
        np.testing.assert_array_equal(tree.normals, tree.normals.astype(np.float32).astype(np.float64))
        np.testing.assert_array_equal(tree.intercepts, tree.intercepts.astype(np.float32).astype(np.float64))

    def test_path_lengths_vectorized_does_not_call_c_factor(self):
        """Verifica que path_lengths_vectorized usa apenas c_cache e nao recalcula c(n)."""
        X_train = np.random.default_rng(11).normal(size=(128, 4)).astype(np.float32)
        tree = eif.EIFTree(d=4, max_depth=6)
        tree.fit(X_train, np.random.default_rng(11))
        X_new = np.random.default_rng(12).normal(size=(16, 4)).astype(np.float32)
        c_cache = np.array([eif._c_factor(i) for i in range(256)], dtype=np.float64)

        with patch("models._eif._c_factor", side_effect=RuntimeError("_c_factor nao deve ser chamado em path_lengths_vectorized")):
            out = tree.path_lengths_vectorized(X_new, c_cache)

        self.assertEqual(out.shape, (16,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_extended_isolation_forest_separates_outlier(self):
        """Verifica que outlier sintetico recebe grau maior que inliers medianos."""
        rng = np.random.default_rng(77)
        X_train = rng.normal(loc=0.0, scale=1.0, size=(300, 5)).astype(np.float32)
        model = eif.ExtendedIsolationForest(
            n_estimators=64,
            max_samples=128,
            max_depth=7,
            random_state=91,
        )
        model.fit(X_train)
        inlier_degree = -model.decision_function(X_train)
        x_anom = (X_train.mean(axis=0, keepdims=True) + 5.0 * X_train.std(axis=0, keepdims=True)).astype(np.float32)
        anom_degree = float((-model.decision_function(x_anom))[0])
        self.assertGreater(anom_degree, float(np.median(inlier_degree)))

    def test_predict_eif_rule_from_threshold_degree(self):
        """Verifica regra oficial: atipico=1 quando atipico_degree > threshold_degree."""
        score_df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "emp": ["E1", "E1"],
                "no_doc": ["D1", "D2"],
                "tipo_doc": ["AA", "AA"],
                "no_conta_5d": ["10000", "10000"],
                "area_depto": ["ADM", "ADM"],
                "data_lancto": pd.to_datetime(["2025-10-01", "2025-10-02"]),
                "mont_mi": [10.0, 20.0],
                "mont_mi_z": [0.0, 2.0],
                "tipo_doc_hot": [0, 1],
                "sin_data": [0.0, 0.5],
                "cos_data": [1.0, 0.8],
                "dias_ultimo": [1.0, 2.0],
                "e_primeiro": [0, 1],
                "log1p_var_median_3m": [0.1, 0.2],
            }
        )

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

        model = eif.ExtendedIsolationForest(
            n_estimators=32,
            max_samples=64,
            max_depth=6,
            random_state=19,
        )
        X_train = np.random.default_rng(19).normal(size=(200, 27)).astype(np.float32)
        model.fit(X_train)

        out = eif._predict_eif(
            model=model,
            score_df=score_df,
            account_dict=account_dict,
            unit_dict=unit_dict,
            feature_scaler=eif._fit_feature_scaler(score_df),
            threshold_degree=0.50,
        )
        self.assertTrue((out["atipico"].isin([0, 1])).all())
        self.assertTrue((out["atipico"] == (out["atipico_degree"] > 0.50).astype(np.int8)).all())

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios incluindo implementation e complementarity_note."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "eif.joblib"
            meta_path = tmp / "eif_meta.json"
            model = eif.ExtendedIsolationForest(
                n_estimators=8,
                max_samples=16,
                max_depth=4,
                random_state=13,
            )
            model.fit(np.random.default_rng(13).normal(size=(64, 27)).astype(np.float32))
            with patch("models._eif.MODEL_ARTIFACTS_DIR", tmp), patch("models._eif.MODEL_PATH", model_path), patch("models._eif.MODEL_META_PATH", meta_path):
                eif._persist_model(
                    model=model,
                    feature_scaler=_dummy_scaler(),
                    feature_names=[f"f{i}" for i in range(27)],
                    embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
                    embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                    embedding_hashes={"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64},
                    training_meta={"training_rows_total": 1000, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30", "global_avg": 10.0, "global_median": 9.0, "training_rows_fit": 64},
                    threshold_degree=0.45,
                    threshold_decision=-0.45,
                    anomaly_rate_train=0.0025,
                    holdout_diagnostics=eif._holdout_diagnostics_block(enabled=True, threshold_train_only=0.40, threshold_test_calibrated=0.50, anomaly_rate_test=0.0030, n_test=400),
                )
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "EIF")
            self.assertIn("implementation", meta)
            self.assertIn("models._eif_core", meta["implementation"])
            self.assertIn("intercepto uniforme", meta["algorithm_reference"])
            self.assertNotIn("complementarity_note", meta)
            self.assertNotIn("threshold_test_calibrated", meta)
            self.assertEqual(meta["configured_features"], eif.EIF_FEATURE_COLUMNS)
            self.assertEqual(meta["training_rows_fit"], 64)
            self.assertTrue(bool(meta["threshold_stability_warning"]))  # |0.40 - 0.50| / 0.40 = 0.25
            self.assertTrue(meta["holdout_diagnostics"]["enabled"])
            self.assertAlmostEqual(float(meta["holdout_diagnostics"]["threshold_train_only"]), 0.40, places=6)
            self.assertAlmostEqual(float(meta["threshold_delta_rel"]), 0.25, places=6)
            self.assertAlmostEqual(float(meta["threshold_degree"]), 0.45, places=6)
            self.assertAlmostEqual(float(meta["threshold_decision"]), -0.45, places=6)
            self.assertAlmostEqual(float(meta["threshold_test_calibrated_decision"]), -0.50, places=6)
            self.assertAlmostEqual(float(meta["threshold_test_calibrated_degree"]), 0.50, places=6)
            self.assertAlmostEqual(float(meta["anomaly_rate_train"]), 0.0025, places=6)
            self.assertAlmostEqual(float(meta["anomaly_rate_test"]), 0.0030, places=6)
            self.assertEqual(int(meta["n_test_calibrated"]), 400)
            self.assertEqual(meta["feature_scaling"]["method"], "StandardScaler")
            self.assertEqual(meta["feature_scaling"]["features_scaled"], [f for f in eif.SCALAR_FEATURES if f != "mont_mi_z"])
            self.assertEqual(meta["feature_scaling"]["passthrough_features"], ["mont_mi_z"])
            self.assertNotIn("contamination", vars(model))  # atributo morto removido do ExtendedIsolationForest

    def test_fit_feature_scaler_standardizes_scalars_only(self):
        """EIF corta por hiperplanos obliquos: as escalares sao padronizadas (desvio 0 -> 1), exceto mont_mi_z
        (passthrough, ja na regua winsorizada); embeddings nao."""
        df = _synthetic_panel(50, seed=4)
        df["e_primeiro"] = 0
        scaler = eif._fit_feature_scaler(df)
        self.assertEqual(float(scaler.scale_[eif.SCALAR_FEATURES.index("e_primeiro")]), 1.0)
        acc = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.5, 0.5], "AUTO": [0.5, 0.5]}}
        prepared = eif._prepare_reference_keys(df)
        X, _, _ = eif._prepare_model_matrix(prepared, acc, acc, scaler)
        n_scalar = len(eif.SCALAR_FEATURES)
        z_idx = eif.SCALAR_FEATURES.index("mont_mi_z")
        scaled_cols = [i for i in range(n_scalar) if i != z_idx]
        np.testing.assert_allclose(X[:, scaled_cols].mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(X[:, n_scalar:], 0.5)
        raw, _, _ = eif._prepare_model_matrix(prepared, acc, acc, None)
        np.testing.assert_allclose(X[:, z_idx], raw[:, z_idx], rtol=0, atol=0)
        np.testing.assert_allclose(X[:, :n_scalar], scaler.transform(raw[:, :n_scalar]), rtol=1e-6, atol=1e-6)
        empty, _, _ = eif._prepare_model_matrix(prepared.iloc[0:0], acc, acc, scaler)
        self.assertEqual(empty.shape, (0, n_scalar + 4))
        with self.assertRaises(ValueError):
            eif._fit_feature_scaler(df.iloc[0:0])

    def test_prepare_reference_keys_nan_amount_and_null_account(self):
        df = pd.DataFrame({"no_conta_5d": pd.Series(["11001", None, " 21002 "], dtype=object), "area_depto": ["ADM", None, ""], "mont_mi": [5.0, np.nan, -2.0]})
        out = eif._prepare_reference_keys(df)
        self.assertEqual(out["sign"].tolist(), ["positive", None, "negative"])
        self.assertEqual(out["no_conta_5d"].tolist(), ["11001", None, "21002"])
        self.assertEqual(out["no_conta_1d"].tolist(), ["1", None, "2"])

    def test_load_embedding_dictionary_validates_required_tokens(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "emb.json"
            path.write_text(json.dumps({"category_to_vector": {"AUTO": [0.0, 0.0]}}), encoding="utf-8")
            with self.assertRaises(KeyError):
                eif._load_embedding_dictionary(path, "no_conta_5d")

    def test_extract_embedding_matrix_raises_on_oov_dim_mismatch(self):
        with self.assertRaises(ValueError):
            eif._build_embedding_lookup({"OOV": [0.0], "AUTO": [0.0], "A": [1.0]}, embedding_dim=2)

    def test_downsample_training_frame_returns_input_when_cap_non_positive(self):
        df = pd.DataFrame({"no_conta_5d": ["10000"], "data_lancto": pd.to_datetime(["2025-01-01"])})
        with patch("models._eif.EIF_TRAINING_ROWS_CAP", 0):
            out = eif._downsample_training_frame(df)
        self.assertEqual(len(out), len(df))

    def test_calibrate_threshold_test_handles_non_finite(self):
        class _Model:
            def decision_function(self, X):
                _ = X
                return np.array([np.nan, np.inf], dtype=np.float64)

        test_df = pd.DataFrame(
            {
                "no_conta_5d": ["10000", "10000"],
                "area_depto": ["ADM", "ADM"],
                "mont_mi_z": [0.1, 0.2],
                "tipo_doc_hot": [0, 1],
                "sin_data": [0.0, 0.1],
                "cos_data": [1.0, 0.9],
                "dias_ultimo": [1.0, 2.0],
                "e_primeiro": [0, 1],
                "log1p_var_median_3m": [0.1, 0.2],
            }
        )
        account = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "10000": [0.1]}}
        unit = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "ADM": [0.1]}}
        thr, n, rate = eif._calibrate_threshold_test(cast(Any, _Model()), test_df, account, unit, None, -0.5)
        self.assertEqual(thr, 0.0)
        self.assertEqual(n, 0)
        self.assertEqual(rate, 0.0)

    def test_save_csv_brl_formats_numbers(self):
        df = pd.DataFrame(
            {
                "data_lancto": pd.to_datetime(["2025-01-01"]),
                "mont_mi": [1234.56],
                "mont_mi_z": [1.25],
                "atipico_degree": [2.0],
                "avg": [100.0],
                "median": [90.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "eif.csv"
            eif._save_csv_brl(df, out)
            text = out.read_text(encoding="utf-8")
        self.assertIn("1.234,56", text)


class TestEifMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._eif.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                eif.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._eif.TRAIN_PATH", fake_train):
                with patch("models._eif.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        eif.main()

    def test_main_happy_path_with_mocked_pipeline(self):
        class _DummyTqdm:
            def __init__(self, *args, **kwargs):
                _ = args, kwargs

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                _ = exc_type, exc, tb
                return False

            def update(self, n):
                _ = n

        base_df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E1"],
                "no_doc": ["D1"],
                "tipo_doc": ["A"],
                "no_conta_5d": ["10000"],
                "area_depto": ["ADM"],
                "data_lancto": pd.to_datetime(["2025-01-01"]),
                "mont_mi": [10.0],
                "mont_mi_z": [0.1],
                "tipo_doc_hot": [0],
                "sin_data": [0.0],
                "cos_data": [1.0],
                "dias_ultimo": [1.0],
                "e_primeiro": [0],
                "log1p_var_median_3m": [0.1],
                "no_conta_1d": ["1"],
                "sign": ["positive"],
            }
        )

        class _DummyModel:
            max_samples_resolved = 1

            def fit(self, X):
                _ = X
                return self

            def decision_function(self, X):
                return np.array([-0.2] * len(X), dtype=np.float32)

        with (
            patch.object(eif, "tqdm", _DummyTqdm),
            patch.object(eif, "_load_panels", return_value=(base_df.copy(), base_df.copy())),
            patch.object(eif, "_validate_required_columns"),
            patch.object(eif, "_load_embedding_dictionary", side_effect=[{"embedding_dim": 1, "total_categories": 2, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "10000": [0.1]}, "sha256": "a" * 64}, {"embedding_dim": 1, "total_categories": 2, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "ADM": [0.1]}, "sha256": "b" * 64}]),
            patch.object(eif, "_prepare_reference_keys", side_effect=lambda x: x.copy()),
            patch.object(eif, "_collect_training_metadata", return_value={"training_rows_total": 2, "training_period_start": "2025-01-01", "training_period_end": "2025-01-01", "global_avg": 10.0, "global_median": 10.0}),
            patch.object(eif, "_downsample_training_frame", side_effect=lambda x: x.copy()),
            patch.object(eif, "_prepare_model_matrix", return_value=(np.ones((1, 9), dtype=np.float32), ["f"], {"no_conta_5d": 1, "area_depto": 1})),
            patch.object(eif, "ExtendedIsolationForest", return_value=_DummyModel()),
            patch.object(eif, "_calibrate_threshold_test", return_value=(-0.2, 1, 0.01)),
            patch.object(eif, "_predict_eif", return_value=base_df.assign(atipico=1, atipico_degree=0.2)),
            patch.object(eif, "_compute_degree_stats", return_value={"count": 1.0, "mean": 0.2, "std": 0.0, "p50": 0.2, "p90": 0.2, "p95": 0.2, "p99": 0.2, "max": 0.2}),
            patch.object(eif, "_load_iqr_dictionary", return_value=(pd.DataFrame([{"no_conta_5d": "10000", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 10.0}]), pd.DataFrame([{"no_conta_1d": "1", "sign": "positive", "avg": 10.0, "median": 10.0}]))),
            patch.object(eif, "_enrich_with_reference_stats", side_effect=lambda result_df, *args, **kwargs: result_df.assign(avg=10.0, median=10.0)),
            patch.object(eif, "_persist_model"),
            patch.object(eif, "_save_outputs"),
            patch.object(eif, "log_drift_event"),
            patch.object(eif, "log_execution_event"),
        ):
            eif.main(train_only=True)


class TestEifScoreOnly(unittest.TestCase):
    def _persist_kwargs(self, model):
        return dict(
            model=model,
            feature_scaler=_dummy_scaler(),
            feature_names=[f"f{i}" for i in range(27)],
            embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
            embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
            embedding_hashes={"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64},
            training_meta={
                "training_rows_total": 1000,
                "training_period_start": "2024-01-01",
                "training_period_end": "2025-09-30",
                "global_avg": 12.5,
                "global_median": 9.75,
                "training_rows_fit": 32,
            },
            threshold_degree=0.45,
            threshold_decision=-0.45,
            anomaly_rate_train=0.0025,
            holdout_diagnostics=eif._holdout_diagnostics_block(enabled=True, threshold_train_only=0.48, threshold_test_calibrated=0.50, anomaly_rate_test=0.0030, n_test=400),
        )

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que payload e meta recebem schema_version, threshold e estatisticas globais."""
        import joblib

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "eif.joblib"
            meta_path = tmp / "eif_meta.json"
            model = eif.ExtendedIsolationForest(n_estimators=4, max_samples=16, max_depth=4, random_state=3)
            model.fit(np.random.default_rng(3).normal(size=(32, 27)).astype(np.float32))
            with patch("models._eif.MODEL_ARTIFACTS_DIR", tmp), patch("models._eif.MODEL_PATH", model_path), patch("models._eif.MODEL_META_PATH", meta_path):
                eif._persist_model(**self._persist_kwargs(model))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], eif.SCORE_ONLY_SCHEMA_VERSION)
            self.assertGreaterEqual(container["score_only_schema_version"], 2)
            self.assertAlmostEqual(float(container["threshold_degree"]), 0.45, places=6)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5, places=6)
            self.assertAlmostEqual(float(container["global_median"]), 9.75, places=6)
            self.assertEqual(container["reference_base_column"], "mont_mi")
            self.assertEqual(container["embedding_dict_sha256"], {"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64})
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertAlmostEqual(payload["contamination"], float(eif.EIF_CONTAMINATION))
        self.assertIsInstance(payload["feature_scaler"], eif.StandardScaler)
        self.assertEqual(payload["scaled_feature_names"], eif.SCALAR_FEATURES)
        self.assertNotIn("fill_values", payload)

    def test_persist_model_rejects_non_finite_threshold(self):
        """Verifica que threshold nao finito impede a persistencia (nunca NaN no JSON)."""
        model = eif.ExtendedIsolationForest(n_estimators=2, max_samples=8, max_depth=3, random_state=1)
        model.fit(np.random.default_rng(1).normal(size=(16, 27)).astype(np.float32))
        kwargs = self._persist_kwargs(model)
        kwargs["threshold_degree"] = float("nan")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch("models._eif.MODEL_ARTIFACTS_DIR", tmp), patch("models._eif.MODEL_PATH", tmp / "m.joblib"), patch("models._eif.MODEL_META_PATH", tmp / "m.json"):
                with self.assertRaises(ValueError):
                    eif._persist_model(**kwargs)
                self.assertFalse((tmp / "m.joblib").exists())

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que meta antigo (sem score_only_schema_version) exige retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meta_path = tmp / "eif_meta.json"
            meta_path.write_text(json.dumps({"model_type": "EIF", "threshold_degree": 0.4}), encoding="utf-8")
            touched = {}
            for name in ("eif.joblib", "painel_score.parquet", "dict_iqr.json", "dict_account_ik.json", "dict_unit_ik.json"):
                touched[name] = tmp / name
                touched[name].touch()
            with (
                patch("models._eif.MODEL_PATH", touched["eif.joblib"]),
                patch("models._eif.MODEL_META_PATH", meta_path),
                patch("models._eif.SCORE_PATH", touched["painel_score.parquet"]),
                patch("models._eif.DICT_IQR_PATH", touched["dict_iqr.json"]),
                patch("models._eif.DICT_ACCOUNT_IK_PATH", touched["dict_account_ik.json"]),
                patch("models._eif.DICT_UNIT_IK_PATH", touched["dict_unit_ik.json"]),
                patch.object(eif, "log_execution_event"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    eif.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))
        self.assertIn("python src/models/_eif.py", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        with patch("models._eif.MODEL_PATH", Path("/nonexistent/eif.joblib")):
            with self.assertRaises(FileNotFoundError):
                eif.score_pipeline()

    def test_main_dispatches_by_mode_flags(self):
        """Padrao: train_pipeline e depois score_pipeline; score_only so pontua; train_only so treina."""
        calls: list[str] = []
        with (
            patch.object(eif, "train_pipeline", side_effect=lambda: calls.append("train")),
            patch.object(eif, "score_pipeline", side_effect=lambda: calls.append("score")),
            patch.object(eif, "recalibrate_pipeline", side_effect=lambda: calls.append("recalibrate")),
        ):
            eif.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            eif.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            eif.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                eif.main(score_only=True, train_only=True)
            calls.clear()
            eif.main(recalibrate=True)
            self.assertEqual(calls, ["recalibrate"])
            for flags in ({"score_only": True}, {"train_only": True}):
                with self.assertRaises(ValueError):
                    eif.main(recalibrate=True, **flags)

    def test_load_model_payload_registers_legacy_main_symbols(self):
        """Verifica o workaround para payloads serializados com classes em __main__."""
        import joblib
        import sys as _sys

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "eif.joblib"
            model = eif.ExtendedIsolationForest(n_estimators=2, max_samples=8, max_depth=3, random_state=1)
            model.fit(np.random.default_rng(1).normal(size=(16, 3)).astype(np.float32))
            required = {"feature_scaler": None, "scaled_feature_names": [], "embedding_dict_sha256": {}, "threshold_degree": 0.5, "contamination": 0.01}
            joblib.dump({"model": model, "feature_names": ["a", "b", "c"], **required}, model_path)
            main_mod = _sys.modules["__main__"]
            had_tree = hasattr(main_mod, "EIFTree")
            had_forest = hasattr(main_mod, "ExtendedIsolationForest")
            calls = {"n": 0}
            real_load = joblib.load

            def _flaky_load(path):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise AttributeError("Can't get attribute 'EIFTree' on <module '__main__'>")
                return real_load(path)

            try:
                with patch.object(eif.joblib, "load", side_effect=_flaky_load):
                    payload = eif._load_model_payload(model_path)
                self.assertEqual(calls["n"], 2)
                self.assertIs(getattr(main_mod, "EIFTree"), eif.EIFTree)
                self.assertIs(getattr(main_mod, "ExtendedIsolationForest"), eif.ExtendedIsolationForest)
                self.assertEqual(payload["feature_names"], ["a", "b", "c"])
            finally:
                if not had_tree and hasattr(main_mod, "EIFTree"):
                    delattr(main_mod, "EIFTree")
                if not had_forest and hasattr(main_mod, "ExtendedIsolationForest"):
                    delattr(main_mod, "ExtendedIsolationForest")


class _LegacyEIFTree:
    """Implementacao anterior de EIFTree (normals/intercepts float32, cast por passo) como referencia."""

    def __init__(self, d: int, max_depth: int) -> None:
        self.d = d
        self.max_depth = max_depth
        max_nodes = (1 << (max_depth + 1)) - 1
        self.normals = np.zeros((max_nodes, d), dtype=np.float32)
        self.intercepts = np.zeros((max_nodes,), dtype=np.float32)
        self.left_child = np.full((max_nodes,), -1, dtype=np.int32)
        self.right_child = np.full((max_nodes,), -1, dtype=np.int32)
        self.leaf_sizes = np.zeros((max_nodes,), dtype=np.int32)
        self.n_nodes = 0

    def fit(self, X, rng):
        self._build(X, np.arange(int(X.shape[0]), dtype=np.int32), 0, rng)

    def _build(self, X, indices, depth, rng):
        node = int(self.n_nodes)
        self.n_nodes += 1
        n_points = int(indices.size)
        if n_points <= 1 or depth >= self.max_depth:
            self.leaf_sizes[node] = n_points
            return node
        normal = rng.normal(loc=0.0, scale=1.0, size=self.d).astype(np.float64)
        norm = float(np.linalg.norm(normal))
        if not np.isfinite(norm) or norm <= 0.0:
            self.leaf_sizes[node] = n_points
            return node
        normal = normal / norm
        proj = np.dot(X[indices], normal)
        p_min, p_max = float(np.min(proj)), float(np.max(proj))
        if (not np.isfinite(p_min)) or (not np.isfinite(p_max)) or p_min == p_max:
            self.leaf_sizes[node] = n_points
            return node
        intercept = float(rng.uniform(p_min, p_max))
        go_left = proj <= intercept
        if bool(go_left.all()) or bool((~go_left).all()):
            self.leaf_sizes[node] = n_points
            return node
        self.normals[node] = normal.astype(np.float32, copy=False)
        self.intercepts[node] = np.float32(intercept)
        self.left_child[node] = np.int32(self._build(X, indices[go_left], depth + 1, rng))
        self.right_child[node] = np.int32(self._build(X, indices[~go_left], depth + 1, rng))
        return node

    def path_lengths_vectorized(self, X_new, c_cache):
        n = int(X_new.shape[0])
        nodes = np.zeros((n,), dtype=np.int32)
        depths = np.zeros((n,), dtype=np.float32)
        active = np.ones((n,), dtype=bool)
        for _ in range(self.max_depth + 2):
            if not bool(active.any()):
                break
            active_idx = np.where(active)[0]
            node_idx = nodes[active_idx]
            leaf_mask = (self.left_child[node_idx] < 0) | (self.right_child[node_idx] < 0)
            if bool(leaf_mask.any()):
                leaf_rows = active_idx[leaf_mask]
                leaf_sizes = np.clip(self.leaf_sizes[node_idx[leaf_mask]], 0, len(c_cache) - 1)
                depths[leaf_rows] += c_cache[leaf_sizes].astype(np.float32, copy=False)
                active[leaf_rows] = False
            non_leaf_mask = ~leaf_mask
            if not bool(non_leaf_mask.any()):
                continue
            rows = active_idx[non_leaf_mask]
            current_nodes = node_idx[non_leaf_mask]
            depths[rows] += 1.0
            projections = np.einsum("ij,ij->i", X_new[rows], self.normals[current_nodes], dtype=np.float64)
            go_left = projections <= self.intercepts[current_nodes].astype(np.float64, copy=False)
            nodes[rows] = np.where(go_left, self.left_child[current_nodes], self.right_child[current_nodes]).astype(np.int32, copy=False)
        if bool(active.any()):
            active_idx = np.where(active)[0]
            leaf_sizes = np.clip(self.leaf_sizes[nodes[active_idx]], 0, len(c_cache) - 1)
            depths[active_idx] += c_cache[leaf_sizes].astype(np.float32, copy=False)
        return depths


def _legacy_fit_forest(X, n_estimators, max_samples, max_depth, random_state):
    """Laco de fit + decision_function sequencial anteriores (mesmo rng, c(n) corrigido)."""
    X = np.asarray(X, dtype=np.float32)
    n_samples = X.shape[0]
    max_samples_resolved = int(min(max(max_samples, 1), n_samples))
    c_cache = np.array([eif._c_factor(i) for i in range(max_samples_resolved + 1)], dtype=np.float64)
    rng = np.random.default_rng(random_state)
    trees = []
    for _ in range(n_estimators):
        if n_samples <= max_samples_resolved:
            sample_idx = np.arange(n_samples, dtype=np.int32)
        else:
            sample_idx = rng.choice(n_samples, size=max_samples_resolved, replace=False).astype(np.int32)
        tree = _LegacyEIFTree(d=X.shape[1], max_depth=max_depth)
        tree.fit(X[sample_idx], rng)
        trees.append(tree)

    def decision_function(X_new):
        X_new = np.asarray(X_new, dtype=np.float32)
        lengths = np.zeros((X_new.shape[0],), dtype=np.float64)
        for tree in trees:
            lengths += tree.path_lengths_vectorized(X_new, c_cache).astype(np.float64, copy=False)
        mean_lengths = lengths / float(len(trees))
        c_max = eif._c_factor(max_samples_resolved)
        return (-np.power(2.0, -mean_lengths / c_max)).astype(np.float32, copy=False)

    return trees, c_cache, decision_function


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
    quota_map = dict(zip(by_stratum["stratum"].astype(str).tolist(), by_stratum["quota"].astype(int).tolist()))
    parts = []
    for stratum, grp in work.groupby("stratum", sort=False):
        n_take = int(quota_map.get(str(stratum), 0))
        if n_take <= 0:
            continue
        parts.append(grp if n_take >= len(grp) else grp.sample(n=n_take, random_state=seed))
    sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=seed)
    sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
    return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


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


class TestEifEquivalence(unittest.TestCase):
    """Otimizacoes (float64 nos nos, soma paralela por arvore, lotes) devem ser bit-identicas a versao anterior."""

    def test_forest_matches_legacy_sequential_implementation(self):
        X_train = np.random.default_rng(21).normal(size=(600, 12)).astype(np.float32)
        X_new = np.random.default_rng(22).normal(size=(2500, 12)).astype(np.float32)
        model = eif.ExtendedIsolationForest(n_estimators=24, max_samples=128, max_depth=7, random_state=8, n_jobs=4)
        model.fit(X_train)
        legacy_trees, c_cache, legacy_decision = _legacy_fit_forest(X_train, 24, 128, 7, 8)
        np.testing.assert_array_equal(model._c_cache, c_cache)
        for new_tree, old_tree in zip(model.trees, legacy_trees):
            np.testing.assert_array_equal(new_tree.left_child, old_tree.left_child)
            np.testing.assert_array_equal(new_tree.normals, old_tree.normals.astype(np.float64))
            np.testing.assert_array_equal(new_tree.path_lengths_vectorized(X_new.astype(np.float64), c_cache), old_tree.path_lengths_vectorized(X_new, c_cache))
        parallel = model.decision_function(X_new)
        np.testing.assert_array_equal(parallel, legacy_decision(X_new))
        model.n_jobs = 1
        np.testing.assert_array_equal(model.decision_function(X_new), parallel)
        np.testing.assert_array_equal(eif.decision_function_batched(model, X_new, 300), parallel)
        self.assertEqual(eif.decision_function_batched(model, X_new[:0], 300).shape, (0,))

    def test_path_lengths_accept_legacy_float32_artifacts(self):
        """Arvores desserializadas de artefatos antigos (float32) pontuam igual pela nova classe."""
        X_train = np.random.default_rng(1).normal(size=(128, 5)).astype(np.float32)
        X_new = np.random.default_rng(2).normal(size=(64, 5)).astype(np.float32)
        tree = eif.EIFTree(d=5, max_depth=6)
        tree.fit(X_train, np.random.default_rng(3))
        c_cache = np.array([eif._c_factor(i) for i in range(129)], dtype=np.float64)
        expected = tree.path_lengths_vectorized(X_new, c_cache)
        legacy = eif.EIFTree(d=5, max_depth=6)
        legacy.__dict__.update({k: (v.astype(np.float32) if k in ("normals", "intercepts") else v) for k, v in tree.__dict__.items()})
        np.testing.assert_array_equal(legacy.path_lengths_vectorized(X_new, c_cache), expected)
        forest = eif.ExtendedIsolationForest(n_estimators=1, max_samples=128, max_depth=6, random_state=3)
        forest.fit(X_train)
        del forest.__dict__["n_jobs"]  # artefato antigo sem o atributo
        self.assertTrue(np.all(np.isfinite(forest.decision_function(X_new))))

    def test_eif_classes_live_in_importable_module(self):
        self.assertEqual(eif.EIFTree.__module__, "models._eif_core")
        self.assertEqual(eif.ExtendedIsolationForest.__module__, "models._eif_core")

    def test_downsample_matches_legacy_implementation(self):
        df = _synthetic_panel(400, seed=3)
        for frame in (df, df.set_index(np.arange(len(df)) % 37)):
            for cap in (50, 123, 399):
                with patch("models._eif.EIF_TRAINING_ROWS_CAP", cap), patch("models._eif.EIF_RANDOM_STATE", 11):
                    new = eif._downsample_training_frame(frame)
                old = _legacy_downsample_stratified(frame, cap, 11)
                self.assertEqual(len(new), cap)
                np.testing.assert_array_equal(new["row_id"].to_numpy(), old["row_id"].to_numpy())

    def test_normalize_category_series_matches_scalar(self):
        s = pd.Series(["A", " B ", "", "   ", None, np.nan, 1.5, 7, True], dtype=object)
        for fill_auto in (True, False):
            expected = s.map(lambda x: _legacy_normalize_category(x, fill_auto=fill_auto)).astype(object)
            self.assertEqual(eif._normalize_category_series(s, fill_auto=fill_auto).tolist(), expected.tolist())

    def test_extract_embedding_matrix_matches_legacy(self):
        df = _synthetic_panel(300, seed=5)
        c2v = {"OOV": [0.1, 0.2], "AUTO": [0.5, 0.6], "11001": [1.0, 2.0], "ADM": [3.0, 4.0], "FIN": [5.0, 6.0]}
        tokens, matrix = eif._build_embedding_lookup(c2v, 2)

        def legacy(series, fill_auto):
            normalized = series.map(lambda raw: _legacy_normalize_category(raw, fill_auto=fill_auto)).astype(str)
            mapped = normalized.map(c2v)
            rows = np.empty((len(series), 2), dtype=np.float32)
            missing = mapped.isna().to_numpy()
            rows[missing] = np.asarray(c2v["OOV"], dtype=np.float32)
            if (~missing).any():
                rows[~missing] = np.asarray(list(mapped.to_numpy(dtype=object)[~missing]), dtype=np.float32)
            return rows

        np.testing.assert_array_equal(eif._extract_embedding_matrix(df["no_conta_5d"], tokens, matrix, fill_auto=False), legacy(df["no_conta_5d"], False))
        np.testing.assert_array_equal(eif._extract_embedding_matrix(df["area_depto"], tokens, matrix, fill_auto=True), legacy(df["area_depto"], True))
        prepared = eif._prepare_reference_keys(df)
        np.testing.assert_array_equal(
            eif._extract_embedding_matrix(prepared["area_depto"], tokens, matrix, fill_auto=True, normalize=False),
            legacy(prepared["area_depto"], True),
        )

    def test_predict_eif_in_place_and_float64_comparison(self):
        score_df = eif._prepare_reference_keys(_synthetic_panel(4, seed=2))
        acc = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0]}}
        unit = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0]}}
        just_above = np.float32(np.nextafter(0.5, 1.0))  # arredonda para 0.5 em float32

        class _Model:
            def decision_function(self, X):
                return np.array([-0.5] * len(X), dtype=np.float32)

        out = eif._predict_eif(model=cast(Any, _Model()), score_df=score_df, account_dict=acc, unit_dict=unit, feature_scaler=None, threshold_degree=float(np.nextafter(0.5, 0.0)))
        self.assertIs(out, score_df)
        self.assertEqual(int(out["atipico"].sum()), 4)
        self.assertEqual(out["atipico_degree"].dtype, np.float32)
        _ = just_above

    def test_format_brl_series_matches_scalar_formatter(self):
        s = pd.Series([1234.56, -10, 0.0, np.nan, 1e9, -0.005, 999999.995, None], dtype=object)
        self.assertEqual(eif._format_brl_series(s).tolist(), s.apply(_legacy_format_brl_number).tolist())

    def test_validate_required_columns_requires_used_features(self):
        df = _synthetic_panel(5, seed=1)
        eif._validate_required_columns(df, "painel")
        with self.assertRaises(KeyError):
            eif._validate_required_columns(df.drop(columns=["cos_data"]), "painel")
        with self.assertRaises(KeyError):
            eif._validate_required_columns(df.drop(columns=["mont_mi"]), "painel")
        # contrato de montante: mont_mi_z obrigatorio, sem fallback para mont_mi_wz
        with self.assertRaises(KeyError) as ctx:
            eif._validate_required_columns(df.drop(columns=["mont_mi_z"]).assign(mont_mi_wz=0.0), "painel_train")
        self.assertIn("mont_mi_z", str(ctx.exception))
        self.assertNotIn("mont_mi_wz", eif.LOAD_COLUMNS)
        self.assertNotIn("sign", eif.LOAD_COLUMNS)
        self.assertNotIn("no_conta_1d", eif.LOAD_COLUMNS)

    def test_global_reference_stats_use_raw_amount(self):
        df = pd.DataFrame({"mont_mi": [1.0, 3.0], "mont_mi_w": [10.0, 30.0]})
        self.assertEqual(eif.REFERENCE_BASE_COLUMN, "mont_mi")
        avg, med = eif._build_global_reference_stats(df)
        self.assertAlmostEqual(avg, 2.0)
        self.assertAlmostEqual(med, 2.0)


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


class TestEifFormatBrlEmpty(unittest.TestCase):
    def test_format_brl_series_empty_or_all_nan(self):
        """Execucao sem atipicos: serie vazia ou so NaN nao quebra o CSV BRL."""
        self.assertEqual(eif._format_brl_series(pd.Series([], dtype=float)).tolist(), [])
        self.assertEqual(eif._format_brl_series(pd.Series([np.nan, None], dtype=object)).tolist(), ["", ""])


class TestEifHoldoutDiagnostics(unittest.TestCase):
    """Diagnostico fora da amostra: auxiliar so no painel_train, final em train+test, score independente da flag."""

    def test_calibrate_threshold_test_rate_uses_reference_threshold(self):
        class _Model:
            def decision_function(self, X):
                return np.linspace(-1.0, 1.0, len(X))

        test_df = _pipeline_panel(11, "2025-10-01", "2025-12-31", seed=5)
        test_df["no_conta_1d"] = "1"
        account = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0]}}
        unit = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0]}}
        thr, n, rate = eif._calibrate_threshold_test(cast(Any, _Model()), test_df, account, unit, None, -0.5)
        scores = np.linspace(-1.0, 1.0, 11)
        self.assertEqual(n, 11)
        self.assertAlmostEqual(thr, float(np.quantile(scores, float(eif.EIF_CONTAMINATION))), places=6)
        self.assertAlmostEqual(rate, float((scores < -0.5).mean()), places=12)

    def _run(self, holdout_enabled: bool, n_train: int = 80) -> tuple[list[int], dict, pd.DataFrame]:
        """Treino (sem painel_score) + score pelo main() padrao."""
        train = _pipeline_panel(n_train, "2025-01-01", "2025-09-30", seed=1)
        test = _pipeline_panel(30, "2025-10-01", "2025-12-31", seed=2)
        score = _pipeline_panel(40, "2026-01-01", "2026-03-31", seed=3)
        emb = {"OOV": [0.0, 0.0], "AUTO": [0.0, 0.0], "10000": [0.3, -0.2], "20000": [-0.1, 0.4], "ADM": [0.2, 0.1], "FIN": [-0.3, 0.2]}
        fit_rows: list[int] = []
        real_fit = eif._fit_eif

        def _spy_fit(X):
            fit_rows.append(int(X.shape[0]))
            return real_fit(X)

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
            patches = [
                patch.object(eif, "_load_panels", return_value=(train.copy(), test.copy())),
                patch.object(eif, "SCORE_PATH", score_path),
                patch.object(eif, "_fit_eif", side_effect=_spy_fit),
                patch.object(eif, "HOLDOUT_DIAGNOSTICS", holdout_enabled),
                patch.object(eif, "EIF_TRAINING_ROWS_CAP", 0),
                patch.object(eif, "EIF_N_ESTIMATORS", 16),
                patch.object(eif, "EIF_MAX_SAMPLES", 32),
                patch.object(eif, "EIF_CONTAMINATION", 0.05),
                patch.object(eif, "DICT_ACCOUNT_IK_PATH", dict_path),
                patch.object(eif, "DICT_UNIT_IK_PATH", dict_path),
                patch.object(eif, "DICT_IQR_PATH", iqr_path),
                patch.object(eif, "MODEL_ARTIFACTS_DIR", tmp),
                patch.object(eif, "MODEL_PATH", tmp / "eif.joblib"),
                patch.object(eif, "MODEL_META_PATH", tmp / "eif_meta.json"),
                patch.object(eif, "OUTPUT_DIR", tmp),
                patch.object(eif, "OUTPUT_CSV_PATH", tmp / "eif.csv"),
                patch.object(eif, "OUTPUT_PARQUET_PATH", tmp / "eif.parquet"),
                patch.object(eif, "get_general_logger"),
                patch.object(eif, "get_drift_logger"),
                patch.object(eif, "log_execution_event"),
                patch.object(eif, "log_drift_event"),
            ]
            with ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                eif.main()
            meta = json.loads((tmp / "eif_meta.json").read_text(encoding="utf-8"))
            output = pd.read_parquet(tmp / "eif.parquet")
        return fit_rows, meta, output

    def test_auxiliary_fit_uses_only_train_rows_and_final_uses_train_plus_test(self):
        fit_rows, meta, _ = self._run(holdout_enabled=True)
        self.assertEqual(fit_rows, [80, 110])  # auxiliar (so painel_train) e final (train+test)
        block = meta["holdout_diagnostics"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["n_test"], 30)
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
            self.assertIsNotNone(block[key])
        self.assertAlmostEqual(meta["threshold_test_calibrated_degree"], block["threshold_test_calibrated"], places=12)
        self.assertAlmostEqual(meta["threshold_test_calibrated_decision"], -block["threshold_test_calibrated"], places=12)

    def test_disabled_skips_auxiliary_fit_and_records_disabled_block(self):
        fit_rows, meta, _ = self._run(holdout_enabled=False)
        self.assertEqual(fit_rows, [110])
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNone(meta["holdout_diagnostics"]["threshold_train_only"])
        self.assertIsNone(meta["threshold_test_calibrated_degree"])
        self.assertIsNone(meta["anomaly_rate_test"])

    def test_score_is_identical_with_flag_on_or_off(self):
        _, meta_on, out_on = self._run(holdout_enabled=True)
        _, meta_off, out_off = self._run(holdout_enabled=False)
        self.assertEqual(meta_on["threshold_degree"], meta_off["threshold_degree"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on.reset_index(drop=True), out_off.reset_index(drop=True))

    def test_empty_train_panel_skips_diagnostic_without_aborting(self):
        with patch("builtins.print") as print_mock:
            fit_rows, meta, _ = self._run(holdout_enabled=True, n_train=0)
        self.assertEqual(fit_rows, [30])  # so o ajuste final (painel_test)
        self.assertIn("painel_train vazio", meta["holdout_diagnostics"]["skipped_reason"])
        self.assertIsNone(meta["holdout_diagnostics"]["threshold_train_only"])
        self.assertTrue(any("AVISO" in str(c.args[0]) for c in print_mock.call_args_list if c.args))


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
        "MODEL_PATH": art / "eif.joblib",
        "MODEL_META_PATH": art / "eif_meta.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "eif.csv",
        "OUTPUT_PARQUET_PATH": out / "eif.parquet",
    }
    patches = [patch.object(eif, name, value) for name, value in targets.items()]
    patches += [
        patch.object(eif, "get_general_logger", return_value=MagicMock()),
        patch.object(eif, "get_drift_logger", return_value=MagicMock()),
        patch.object(eif, "log_drift_event", drift_mock),
        patch.object(eif, "EIF_N_ESTIMATORS", 20),
    ]
    return patches


class TestEifRuntimeScoreOnly(unittest.TestCase):
    """Treino real + score-only em runtime sintetico (fixture de tests/_score_only_fixture.py)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="eif_rt_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        with ExitStack() as stack:
            for p in _runtime_patches(cls.base_root, MagicMock()):
                stack.enter_context(p)
            eif.train_pipeline()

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
            eif.score_pipeline()
        return drift

    def test_artifact_has_scaler_and_hashes(self):
        payload = joblib.load(self.base_root / "model_artifacts" / "eif.joblib")
        self.assertEqual(payload["feature_scaler"].n_features_in_, len(eif.SCALAR_FEATURES))
        self.assertEqual(payload["scaled_feature_names"], eif.SCALAR_FEATURES)
        self.assertEqual(len(payload["embedding_dict_sha256"]["dict_account_ik"]), 64)

    def test_contamination_change_warns_and_drift_logs_artifact_value(self):
        root = self._copy_root("contam")
        artifact_contamination = float(joblib.load(root / "model_artifacts" / "eif.joblib")["contamination"])
        with patch("builtins.print") as print_mock:
            drift = self._score_only(root, patch.object(eif, "EIF_CONTAMINATION", 0.10))
        printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
        self.assertIn("AVISO", printed)
        extra = drift.call_args.kwargs["extra"]
        self.assertEqual(extra["contamination"], artifact_contamination)
        self.assertEqual(extra["config_contamination"], 0.10)

    def test_score_only_fails_when_ik_dict_changes(self):
        root = self._copy_root("swap")
        dict_path = root / "model_artifacts" / "dict_unit_ik.json"
        payload = json.loads(dict_path.read_text(encoding="utf-8"))
        payload["category_to_vector"]["FIN"] = [v + 1.0 for v in payload["category_to_vector"]["FIN"]]
        dict_path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(RuntimeError) as ctx:
            with patch("sys.stderr"):
                self._score_only(root)
        self.assertIn("dict_unit_ik", str(ctx.exception))

    def test_score_only_empty_panel_writes_empty_output(self):
        root = self._copy_root("empty")
        score_path = root / "input" / "processed" / "painel_score.parquet"
        pd.read_parquet(score_path).iloc[0:0].to_parquet(score_path, index=False)
        self._score_only(root)
        self.assertEqual(len(pd.read_parquet(root / "output" / "eif.parquet")), 0)

    def _main(self, root: Path, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in _runtime_patches(root, MagicMock()):
                stack.enter_context(p)
            eif.main(**kwargs)

    def test_train_only_without_score_panel(self):
        """--train-only treina e persiste o artefato sem painel_score e sem gravar saidas nem contagens do score."""
        root = self._copy_root("train_only")
        (root / "input" / "processed" / "painel_score.parquet").unlink()
        for name in ("eif.joblib", "eif_meta.json"):
            (root / "model_artifacts" / name).unlink()
        self._main(root, train_only=True)
        self.assertTrue((root / "model_artifacts" / "eif.joblib").exists())
        self.assertFalse((root / "output" / "eif.parquet").exists())
        meta = json.loads((root / "model_artifacts" / "eif_meta.json").read_text(encoding="utf-8"))
        for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
            self.assertNotIn(key, meta)
        self.assertNotIn("painel_score", json.dumps(meta))

    def test_train_only_then_score_only_matches_default(self):
        default_root = self._copy_root("default_run")
        split_root = self._copy_root("split_run")
        self._main(default_root)
        self._main(split_root, train_only=True)
        self.assertFalse((split_root / "output" / "eif.parquet").exists())
        self._main(split_root, score_only=True)
        expected = pd.read_parquet(default_root / "output" / "eif.parquet")
        actual = pd.read_parquet(split_root / "output" / "eif.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual((split_root / "output" / "eif.csv").read_bytes(), (default_root / "output" / "eif.csv").read_bytes())


class TestEifRecalibrate(unittest.TestCase):
    """--recalibrate: threshold recalculado com a contamination do config, sem retreino nem paineis."""

    NEW_CONTAMINATION = 0.05

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="eif_recal_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        cls._run(cls.base_root, train_only=True)
        cls.fresh_root = cls._tmp / "fresh"
        shutil.copytree(cls.base_root, cls.fresh_root)
        cls._run(cls.fresh_root, patch.object(eif, "EIF_CONTAMINATION", cls.NEW_CONTAMINATION))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @staticmethod
    def _run(root: Path, *extra: Any, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in [*_runtime_patches(root, MagicMock()), *extra]:
                stack.enter_context(p)
            eif.main(**kwargs)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    @staticmethod
    def _artifacts(root: Path) -> tuple[dict, dict]:
        payload = joblib.load(root / "model_artifacts" / "eif.joblib")
        meta = json.loads((root / "model_artifacts" / "eif_meta.json").read_text(encoding="utf-8"))
        return payload, meta

    def test_same_contamination_reproduces_training_threshold(self):
        payload, meta = self._artifacts(self.base_root)
        recal = payload["recalibration"]
        self.assertEqual(recal["schema_version"], 1)
        self.assertEqual(payload["recalibration_schema_version"], 1)
        self.assertEqual(meta["recalibration_schema_version"], 1)
        self.assertEqual(recal["reference"]["train_degree"].dtype, np.float32)
        self.assertEqual(len(recal["reference"]["train_degree"]), meta["training_rows_fit"])
        threshold_decision, rate = eif._threshold_decision_from_degrees(recal["reference"]["train_degree"], payload["contamination"])
        self.assertEqual(-threshold_decision, payload["threshold_degree"])
        self.assertEqual(threshold_decision, meta["threshold_decision"])
        self.assertEqual(rate, meta["anomaly_rate_train"])
        holdout = eif._holdout_from_degrees(recal["holdout"], payload["contamination"])
        # holdout_ik_dicts* (origem dos dicionarios IK do auxiliar, contrato C1) nao vem dos graus.
        self.assertEqual(holdout, {k: v for k, v in meta["holdout_diagnostics"].items() if not k.startswith("holdout_ik_dicts")})
        self.assertEqual(meta["holdout_diagnostics"]["holdout_ik_dicts"], eif.HOLDOUT_IK_DICTS_TRAIN)

    def test_analyze_contamination_reads_persisted_reference(self):
        """analyze_contamination nao repontua paineis: le recalibration.reference do payload do EIF."""
        import analyze_contamination as ac

        payload, _ = self._artifacts(self.base_root)
        with patch.object(ac, "_load_model_meta", return_value=None):
            info = ac._collect_reference("eif", payload)
        np.testing.assert_array_equal(info["scores"], payload["recalibration"]["reference"]["train_degree"].astype(np.float64))
        self.assertEqual(info["reference_key"], "train_degree")
        self.assertEqual(info["contamination_artifact"], payload["contamination"])
        self.assertAlmostEqual(info["threshold_current"], payload["threshold_degree"], places=6)

    def test_recalibrate_equals_training_from_scratch_and_score_only_output(self):
        root = self._copy_root("recal")
        processed = root / "input" / "processed"
        hidden = self._tmp / "recal_hidden"
        hidden.mkdir()
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (processed / name).rename(hidden / name)
        with patch("builtins.print") as print_mock:
            self._run(root, patch.object(eif, "EIF_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("Recalibrado", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (hidden / name).rename(processed / name)

        payload, meta = self._artifacts(root)
        fresh_payload, fresh_meta = self._artifacts(self.fresh_root)
        self.assertEqual(payload["threshold_degree"], fresh_payload["threshold_degree"])
        self.assertEqual(payload["contamination"], self.NEW_CONTAMINATION)
        for key in (
            "threshold_degree",
            "threshold_decision",
            "anomaly_rate_train",
            "holdout_diagnostics",
            "threshold_test_calibrated_degree",
            "threshold_test_calibrated_decision",
            "anomaly_rate_test",
            "threshold_delta_rel",
        ):
            self.assertEqual(meta[key], fresh_meta[key], key)
        self.assertEqual(meta["contamination"], self.NEW_CONTAMINATION)
        self.assertEqual(meta["parameters"]["contamination"], self.NEW_CONTAMINATION)
        self.assertIn("recalibrated_at", meta)
        history = meta["recalibration_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["contamination_anterior"], float(eif.EIF_CONTAMINATION))
        self.assertEqual(history[0]["threshold_novo"], payload["threshold_degree"])

        with patch("builtins.print") as print_mock:
            self._run(root, patch.object(eif, "EIF_CONTAMINATION", self.NEW_CONTAMINATION), score_only=True)
        self.assertNotIn("AVISO", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        expected = pd.read_parquet(self.fresh_root / "output" / "eif.parquet")
        actual = pd.read_parquet(root / "output" / "eif.parquet")
        self.assertGreater(len(actual), 0)
        pd.testing.assert_frame_equal(actual, expected)

    def test_recalibrate_without_recalibration_block_raises(self):
        root = self._copy_root("legacy")
        model_path = root / "model_artifacts" / "eif.joblib"
        payload = joblib.load(model_path)
        payload.pop("recalibration")
        joblib.dump(payload, model_path)
        with patch("sys.stderr"):
            with self.assertRaises(RuntimeError) as ctx:
                self._run(root, patch.object(eif, "EIF_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("python src/models/_eif.py", str(ctx.exception))

    def test_same_contamination_is_noop(self):
        root = self._copy_root("noop")
        art = root / "model_artifacts"
        before = {name: (art / name).read_bytes() for name in ("eif.joblib", "eif_meta.json")}
        with patch("builtins.print") as print_mock:
            self._run(root, recalibrate=True)
        self.assertIn("nada a recalibrar", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self.assertEqual({name: (art / name).read_bytes() for name in before}, before)


def _passthrough_embedding_dicts() -> tuple[dict, dict]:
    acc = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0, 0.0], "AUTO": [0.0, 0.0], "10000": [0.1, 0.2]}}
    unit = {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0, 0.0], "AUTO": [0.0, 0.0], "ADM": [0.3, 0.4]}}
    return acc, unit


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


class TestEifMontMiZPassthrough(unittest.TestCase):
    """mont_mi_z ja vem padronizado pela regua winsorizada do painel_train: fica fora da reescala (identidade)."""

    def test_scaler_identity_on_mont_mi_z_and_score_only_roundtrip(self):
        df, _ = _heavy_tail_panel(600, seed=5)
        df = eif._prepare_reference_keys(df)
        scaler = eif._fit_feature_scaler(df)
        z_idx = eif.SCALAR_FEATURES.index("mont_mi_z")
        self.assertEqual(eif.PASSTHROUGH_FEATURES, ["mont_mi_z"])
        self.assertEqual(int(scaler.n_features_in_), len(eif.SCALAR_FEATURES))
        self.assertEqual((float(scaler.mean_[z_idx]), float(scaler.scale_[z_idx]), float(scaler.var_[z_idx])), (0.0, 1.0, 1.0))
        dias_idx = eif.SCALAR_FEATURES.index("dias_ultimo")
        self.assertGreater(float(scaler.scale_[dias_idx]), 10.0)  # demais escalares continuam padronizadas
        acc, unit = _passthrough_embedding_dicts()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "payload.joblib"
            joblib.dump({"feature_scaler": scaler, "scaled_feature_names": list(eif.SCALAR_FEATURES)}, path)
            payload = joblib.load(path)
        loaded = payload["feature_scaler"]
        self.assertEqual((float(loaded.mean_[z_idx]), float(loaded.scale_[z_idx])), (0.0, 1.0))
        X_module, _, _ = eif._prepare_model_matrix(df, acc, unit, loaded)
        raw, _, _ = eif._prepare_model_matrix(df, acc, unit, None)
        np.testing.assert_array_equal(X_module[:, z_idx], raw[:, z_idx])

def _write_ik_dict_r6(path: Path, dim: int, scale: float) -> None:
    c2v = {"OOV": [0.0] * dim, "AUTO": [0.0] * dim, "10000": [scale] * dim}
    path.write_text(json.dumps({"category_to_vector": c2v}), encoding="utf-8")


def _ik_dict_pair_r6(tmp: Path, suffix: str, scale: float) -> tuple[Path, Path]:
    acc = tmp / f"dict_account_ik{suffix}.json"
    unit = tmp / f"dict_unit_ik{suffix}.json"
    _write_ik_dict_r6(acc, 3, scale)
    _write_ik_dict_r6(unit, 2, scale)
    return acc, unit


class TestEifRound6(unittest.TestCase):
    """Rodada 6: dicts IK so do painel_train (C1), dedup no score, escrita atomica."""

    def test_holdout_uses_train_only_ik_dicts_when_present(self):
        """Contrato C1: o auxiliar do diagnostico usa dict_*_ik_train.json e o meta registra a origem."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            train_acc, train_unit = _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = eif._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = eif._load_embedding_dictionary(full_unit, "area_depto")
            with patch("models._eif.DICT_ACCOUNT_IK_TRAIN_PATH", train_acc), patch("models._eif.DICT_UNIT_IK_TRAIN_PATH", train_unit):
                h_acc, h_unit, info = eif._load_holdout_embedding_dictionaries(account, unit)
            self.assertEqual(info["holdout_ik_dicts"], eif.HOLDOUT_IK_DICTS_TRAIN)
            self.assertEqual(h_acc["category_to_vector"]["10000"], [2.0] * 3)
            self.assertEqual(h_unit["category_to_vector"]["10000"], [2.0] * 2)
            self.assertEqual(info["holdout_ik_dicts_sha256"], eif._embedding_hashes(h_acc, h_unit))
            self.assertNotEqual(info["holdout_ik_dicts_sha256"], eif._embedding_hashes(account, unit))

    def test_holdout_falls_back_to_full_ik_dicts_with_warning(self):
        """Sem os dicts so do painel_train: dicionarios completos e holdout_ik_dicts = 'train+test (otimista)'."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = eif._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = eif._load_embedding_dictionary(full_unit, "area_depto")
            # so um dos dois presente tambem cai no fallback
            with patch("models._eif.DICT_ACCOUNT_IK_TRAIN_PATH", tmp / "dict_account_ik_train.json"), patch("models._eif.DICT_UNIT_IK_TRAIN_PATH", tmp / "ausente.json"):
                h_acc, h_unit, info = eif._load_holdout_embedding_dictionaries(account, unit)
                message = eif._holdout_ik_fallback_message()
        self.assertIs(h_acc, account)
        self.assertIs(h_unit, unit)
        self.assertEqual(info["holdout_ik_dicts"], "train+test (otimista)")
        self.assertIn("ausente.json", message)
        self.assertNotIn("dict_account_ik_train.json", message)

    def test_persist_model_is_atomic(self):
        """Falha ao gravar o meta nao altera o artefato anterior nem deixa temporarios (tmp + os.replace, meta por ultimo)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = tmp / "eif.joblib", tmp / "eif_meta.json"
            model_path.write_bytes(b"payload antigo")
            meta_path.write_text("meta antigo", encoding="utf-8")
            replaced: list[str] = []
            real_replace = eif.os.replace
            with (
                patch("models._eif.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._eif.MODEL_PATH", model_path),
                patch("models._eif.MODEL_META_PATH", meta_path),
                patch("models._eif.json.dump", side_effect=OSError("disco cheio")),
            ):
                with self.assertRaises(OSError):
                    eif._persist_model(**TestEifScoreOnly._persist_kwargs(None, self._model()))
            self.assertEqual(model_path.read_bytes(), b"payload antigo")
            self.assertEqual(meta_path.read_text(encoding="utf-8"), "meta antigo")
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), sorted([model_path.name, meta_path.name]))
            with (
                patch("models._eif.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._eif.MODEL_PATH", model_path),
                patch("models._eif.MODEL_META_PATH", meta_path),
                patch("models._eif.os.replace", side_effect=lambda a, b: (replaced.append(Path(b).name), real_replace(a, b))),
            ):
                eif._persist_model(**TestEifScoreOnly._persist_kwargs(None, self._model()))
            self.assertEqual(replaced, [model_path.name, meta_path.name])
            joblib.load(model_path)
            json.loads(meta_path.read_text(encoding="utf-8"))

    def _model(self):
        model = eif.ExtendedIsolationForest(n_estimators=4, max_samples=16, max_depth=4, random_state=3)
        return model.fit(np.random.default_rng(3).normal(size=(32, 27)).astype(np.float32))

    def test_score_dedup_is_bitwise_identical(self):
        """Item 37: pontuar so as linhas distintas e expandir = decision_function integral, bit a bit."""
        rng = np.random.default_rng(7)
        base = rng.normal(size=(300, 27)).astype(np.float32)
        X = base[rng.integers(0, 300, 2000)]
        model = eif.ExtendedIsolationForest(n_estimators=20, max_samples=64, max_depth=6, random_state=1, n_jobs=2).fit(base)
        reference = model.decision_function(X)
        calls: list[int] = []
        real = model.decision_function

        def _spy(Xb):
            calls.append(len(Xb))
            return real(Xb)

        with patch.object(model, "decision_function", side_effect=_spy):
            got = eif.decision_function_batched(model, X, 128)
        np.testing.assert_array_equal(got, reference)
        self.assertEqual(sum(calls), len(np.unique(X, axis=0)))
        with patch("models._eif._prepare_model_matrix", return_value=(X, None, None)):
            out = eif._predict_eif(model=model, score_df=pd.DataFrame({"id": np.arange(len(X))}), account_dict={}, unit_dict={}, feature_scaler=None, threshold_degree=0.5)
        np.testing.assert_array_equal(out["atipico_degree"].to_numpy(), (-reference.astype(np.float64)).astype(np.float32))
        np.testing.assert_array_equal(out["atipico"].to_numpy(), (-reference.astype(np.float64) > 0.5).astype(np.int8))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


