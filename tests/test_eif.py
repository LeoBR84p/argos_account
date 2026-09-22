import json
import sys
import tempfile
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

from models import _eif as eif
class TestEIF(unittest.TestCase):
    def test_c_factor_non_negative(self):
        """Verifica fator c(n) em casos limite e n regular."""
        self.assertEqual(eif._c_factor(0), 0.0)
        self.assertEqual(eif._c_factor(1), 0.0)
        self.assertGreater(eif._c_factor(10), 0.0)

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

    def test_eif_tree_normals_dtype_float32(self):
        """Verifica contrato de memoria: normals deve ser float32 apos fit."""
        X_train = np.random.default_rng(5).normal(size=(64, 7)).astype(np.float32)
        tree = eif.EIFTree(d=7, max_depth=6)
        tree.fit(X_train, np.random.default_rng(5))
        self.assertEqual(tree.normals.dtype, np.float32)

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
            contamination=0.01,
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
            contamination=0.05,
            random_state=19,
        )
        X_train = np.random.default_rng(19).normal(size=(200, 27)).astype(np.float32)
        model.fit(X_train)

        out = eif._predict_eif(
            model=model,
            score_df=score_df,
            account_dict=account_dict,
            unit_dict=unit_dict,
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
                contamination=0.05,
                random_state=13,
            )
            model.fit(np.random.default_rng(13).normal(size=(64, 27)).astype(np.float32))
            with patch("models._eif.MODEL_ARTIFACTS_DIR", tmp), patch("models._eif.MODEL_PATH", model_path), patch("models._eif.MODEL_META_PATH", meta_path):
                eif._persist_model(
                    model=model,
                    feature_names=[f"f{i}" for i in range(27)],
                    embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
                    embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                    training_meta={"training_rows_total": 1000, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30", "global_avg": 10.0, "global_median": 9.0, "reference_base_column": "mont_mi_w"},
                    threshold_degree=0.45,
                    threshold_decision=-0.45,
                    threshold_test_calibrated_decision=-0.50,
                    threshold_test_calibrated_degree=0.50,
                    threshold_delta_abs=0.05,
                    threshold_delta_rel=0.11,
                    threshold_stability_warning=True,
                    anomaly_rate_train=0.0025,
                    anomaly_rate_test=0.0030,
                    n_test_calibrated=400,
                    score_rows=500,
                    anomaly_rows=12,
                    drift_stats_all={"count": 500.0, "p95": 0.9},
                    drift_stats_anomalies={"count": 12.0, "p95": 1.2},
                )
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "EIF")
            self.assertIn("implementation", meta)
            self.assertIn("complementarity_note", meta)
            self.assertTrue(bool(meta["threshold_stability_warning"]))
            self.assertAlmostEqual(float(meta["threshold_degree"]), 0.45, places=6)
            self.assertAlmostEqual(float(meta["threshold_decision"]), -0.45, places=6)
            self.assertAlmostEqual(float(meta["threshold_test_calibrated_decision"]), -0.50, places=6)
            self.assertAlmostEqual(float(meta["threshold_test_calibrated_degree"]), 0.50, places=6)
            self.assertAlmostEqual(float(meta["anomaly_rate_train"]), 0.0025, places=6)
            self.assertAlmostEqual(float(meta["anomaly_rate_test"]), 0.0030, places=6)
            self.assertEqual(int(meta["n_test_calibrated"]), 400)

    def test_load_embedding_dictionary_validates_required_tokens(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "emb.json"
            path.write_text(json.dumps({"category_to_vector": {"AUTO": [0.0, 0.0]}}), encoding="utf-8")
            with self.assertRaises(KeyError):
                eif._load_embedding_dictionary(path, "no_conta_5d")

    def test_extract_embedding_matrix_raises_on_oov_dim_mismatch(self):
        s = pd.Series(["A", "B"])
        with self.assertRaises(ValueError):
            eif._extract_embedding_matrix(s, {"OOV": [0.0], "AUTO": [0.0], "A": [1.0]}, embedding_dim=2, fill_auto=False)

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
        thr, n, rate = eif._calibrate_threshold_test(cast(Any, _Model()), test_df, account, unit)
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
            patch.object(eif, "_load_panels", return_value=(base_df.copy(), base_df.copy(), base_df.copy())),
            patch.object(eif, "_validate_required_columns"),
            patch.object(eif, "_load_embedding_dictionary", side_effect=[{"embedding_dim": 1, "total_categories": 2, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "10000": [0.1]}}, {"embedding_dim": 1, "total_categories": 2, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "ADM": [0.1]}}]),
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
            eif.main()


class TestEifScoreOnly(unittest.TestCase):
    def _persist_kwargs(self, model):
        return dict(
            model=model,
            feature_names=[f"f{i}" for i in range(27)],
            embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
            embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
            training_meta={
                "training_rows_total": 1000,
                "training_period_start": "2024-01-01",
                "training_period_end": "2025-09-30",
                "global_avg": 12.5,
                "global_median": 9.75,
                "reference_base_column": "mont_mi_w",
            },
            threshold_degree=0.45,
            threshold_decision=-0.45,
            threshold_test_calibrated_decision=-0.50,
            threshold_test_calibrated_degree=0.50,
            threshold_delta_abs=0.05,
            threshold_delta_rel=0.11,
            threshold_stability_warning=False,
            anomaly_rate_train=0.0025,
            anomaly_rate_test=0.0030,
            n_test_calibrated=400,
            score_rows=500,
            anomaly_rows=12,
            drift_stats_all={"count": 500.0, "p95": 0.9},
            drift_stats_anomalies={"count": 12.0, "p95": 1.2},
        )

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que payload e meta recebem schema_version, threshold e estatisticas globais."""
        import joblib

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "eif.joblib"
            meta_path = tmp / "eif_meta.json"
            model = eif.ExtendedIsolationForest(n_estimators=4, max_samples=16, max_depth=4, contamination=0.05, random_state=3)
            model.fit(np.random.default_rng(3).normal(size=(32, 27)).astype(np.float32))
            with patch("models._eif.MODEL_ARTIFACTS_DIR", tmp), patch("models._eif.MODEL_PATH", model_path), patch("models._eif.MODEL_META_PATH", meta_path):
                eif._persist_model(**self._persist_kwargs(model))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], 1)
            self.assertAlmostEqual(float(container["threshold_degree"]), 0.45, places=6)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5, places=6)
            self.assertAlmostEqual(float(container["global_median"]), 9.75, places=6)
            self.assertEqual(container["reference_base_column"], "mont_mi_w")
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})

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

    def test_main_dispatches_by_score_only_flag(self):
        """Verifica que main() chama train_pipeline e main(score_only=True) chama score_pipeline."""
        with patch.object(eif, "train_pipeline") as train_mock, patch.object(eif, "score_pipeline") as score_mock:
            eif.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()
        with patch.object(eif, "train_pipeline") as train_mock, patch.object(eif, "score_pipeline") as score_mock:
            eif.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()

    def test_load_model_payload_registers_legacy_main_symbols(self):
        """Verifica o workaround para payloads serializados com classes em __main__."""
        import joblib
        import sys as _sys

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "eif.joblib"
            model = eif.ExtendedIsolationForest(n_estimators=2, max_samples=8, max_depth=3, contamination=0.05, random_state=1)
            model.fit(np.random.default_rng(1).normal(size=(16, 3)).astype(np.float32))
            joblib.dump({"model": model, "feature_names": ["a", "b", "c"]}, model_path)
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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



