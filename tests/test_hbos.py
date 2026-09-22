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


class DummyHBOS:
    def __init__(self, contamination: float = 0.1, n_bins: int | str = 10):
        self.contamination = contamination
        self.n_bins = n_bins
        self.threshold_ = 0.0
        self.hist_: list[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "DummyHBOS":
        arr = np.asarray(X, dtype=np.float32)
        self.hist_ = []
        for col_idx in range(arr.shape[1]):
            col = arr[:, col_idx]
            bins_count = 7 if self.n_bins == "auto" else int(self.n_bins)
            hist, _ = np.histogram(col, bins=bins_count)
            self.hist_.append(hist.astype(np.int64))
        scores = arr.sum(axis=1)
        self.threshold_ = 0.0 if scores.size == 0 else float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32).sum(axis=1)


fake_pyod = types.ModuleType("pyod")
setattr(fake_pyod, "__version__", "2.0.7")
fake_pyod_models = types.ModuleType("pyod.models")
fake_pyod_models_hbos = types.ModuleType("pyod.models.hbos")
setattr(fake_pyod_models_hbos, "HBOS", DummyHBOS)
setattr(fake_pyod, "models", fake_pyod_models)
sys.modules.setdefault("pyod", fake_pyod)
sys.modules.setdefault("pyod.models", fake_pyod_models)
sys.modules.setdefault("pyod.models.hbos", fake_pyod_models_hbos)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _hbos as hbos
class TestHbos(unittest.TestCase):
    def test_prepare_scalar_matrix_uses_4_features(self):
        """Verifica conjunto de features configurado para HBOS e fallback de mont_mi_wz."""
        df = pd.DataFrame(
            {
                "mont_mi_wz": [1.0, 2.0],
                "log1p_var_median_3m": [0.4, 0.6],
                "dias_ultimo": [3.0, 7.0],
                "tipo_doc_hot": [0.0, 1.0],
            }
        )
        matrix, feature_names = hbos._prepare_scalar_matrix(df)
        self.assertEqual(feature_names, hbos.HBOS_FEATURE_COLUMNS)
        self.assertEqual(matrix.shape, (2, 4))
        self.assertAlmostEqual(float(matrix[0, 0]), 1.0, places=4)

    def test_prepare_scalar_matrix_applies_clip(self):
        """Verifica clipping de magnitude para estabilidade numerica."""
        df = pd.DataFrame(
            {
                "mont_mi_z": [hbos.FEATURE_ABS_CLIP * 4.0],
                "log1p_var_median_3m": [0.0],
                "dias_ultimo": [0.0],
                "tipo_doc_hot": [0.0],
            }
        )
        matrix, _ = hbos._prepare_scalar_matrix(df)
        self.assertAlmostEqual(float(matrix[0, 0]), float(hbos.FEATURE_ABS_CLIP), places=4)

    def test_select_active_features_excludes_zero_variance(self):
        """Verifica exclusao de coluna constante via mesma politica do ECOD."""
        matrix = np.array(
            [
                [1.0, 0.0, 3.0],
                [2.0, 0.0, 5.0],
                [4.0, 0.0, 7.0],
            ],
            dtype=np.float32,
        )
        filtered, active, excluded, active_mask, variances = hbos._select_active_features(
            matrix,
            ["a", "b", "c"],
            variance_epsilon=1e-12,
        )
        self.assertEqual(filtered.shape, (3, 2))
        self.assertEqual(active, ["a", "c"])
        self.assertEqual(excluded, ["b"])
        self.assertEqual(active_mask, [True, False, True])
        self.assertAlmostEqual(variances["b"], 0.0, places=8)

    def test_extract_bin_counts(self):
        """Verifica extracao de bins efetivos por feature ativa via model.hist_."""
        model = DummyHBOS(contamination=0.2, n_bins="auto").fit(
            np.array(
                [
                    [1.0, 0.2],
                    [2.0, 0.5],
                    [3.0, 0.8],
                    [4.0, 1.1],
                ],
                dtype=np.float32,
            )
        )
        bins = hbos._extract_bin_counts(cast(Any, model), ["f1", "f2"])
        self.assertEqual(bins, {"f1": 7, "f2": 7})

    def test_fit_hbos_fallback_to_int_bins(self):
        """Verifica fallback para int quando versao nao suporta n_bins='auto'."""

        class AutoUnsupportedHBOS:
            def __init__(self, contamination: float = 0.1, n_bins: int | str = 10):
                if n_bins == "auto":
                    raise TypeError("auto nao suportado")
                self.contamination = contamination
                self.n_bins = int(n_bins)
                self.threshold_ = 1.0
                self.hist_ = [np.ones((self.n_bins,), dtype=np.int64)]

            def fit(self, X: np.ndarray):
                return self

        with patch("models._hbos.HBOS", AutoUnsupportedHBOS):
            model, strategy, pyod_version = hbos._fit_hbos(np.array([[1.0], [2.0]], dtype=np.float32))
        self.assertEqual(strategy, "fallback_int")
        self.assertTrue(hasattr(model, "threshold_"))
        self.assertIsInstance(pyod_version, str)

    def test_predict_hbos_batches(self):
        """Verifica score em lotes com threshold do modelo de treino."""
        model = DummyHBOS(contamination=0.25, n_bins="auto")
        model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
        score_df = pd.DataFrame(
            {
                "mont_mi_z": [0.0, 2.0, 8.0],
                "log1p_var_median_3m": [0.0, 0.0, 0.0],
                "dias_ultimo": [0.0, 0.0, 0.0],
                "tipo_doc_hot": [0.0, 1.0, 1.0],
            }
        )
        with patch("models._hbos.HBOS_SCORE_BATCH_SIZE", 2):
            out, threshold = hbos._predict_hbos(cast(Any, model), score_df, hbos.HBOS_FEATURE_COLUMNS)
        self.assertAlmostEqual(threshold, model.threshold_, places=4)
        self.assertEqual(out["atipico"].tolist(), [0, 0, 1])

    def test_calibrate_threshold_test(self):
        """Verifica threshold observacional calibrado no painel_test."""
        model = DummyHBOS(contamination=0.25, n_bins="auto")
        model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
        test_df = pd.DataFrame(
            {
                "mont_mi_z": [0.0, 2.0, 8.0],
                "log1p_var_median_3m": [0.0, 0.0, 0.0],
                "dias_ultimo": [0.0, 0.0, 0.0],
                "tipo_doc_hot": [0.0, 1.0, 1.0],
            }
        )
        threshold = hbos._calibrate_threshold_test(cast(Any, model), test_df, hbos.HBOS_FEATURE_COLUMNS)
        self.assertGreaterEqual(threshold, 0.0)

    def test_persist_model_records_hbos_meta_fields(self):
        """Verifica metadados obrigatorios de bins, estrategia aplicada e thresholds."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "hbos.joblib"
            meta_path = tmp / "hbos_meta.json"
            with patch("models._hbos.MODEL_ARTIFACTS_DIR", tmp), patch("models._hbos.MODEL_PATH", model_path), patch("models._hbos.MODEL_META_PATH", meta_path):
                hbos._persist_model(
                    model=cast(Any, DummyHBOS(contamination=0.2)),
                    feature_names=hbos.HBOS_FEATURE_COLUMNS,
                    active_features=["mont_mi_z", "dias_ultimo"],
                    excluded_features=["tipo_doc_hot", "log1p_var_median_3m"],
                    active_mask=[True, False, True, False],
                    feature_variances={
                        "mont_mi_z": 1.0,
                        "log1p_var_median_3m": 0.0,
                        "dias_ultimo": 0.5,
                        "tipo_doc_hot": 0.0,
                    },
                    training_meta={
                        "training_rows_total": 10,
                        "training_period_start": "2024-01-01",
                        "training_period_end": "2024-01-31",
                        "global_avg": 5.0,
                        "global_median": 4.0,
                    },
                    threshold_train_model=0.75,
                    threshold_test_calibrated=0.70,
                    score_rows=8,
                    anomaly_rows=2,
                    drift_stats_all={"count": 8.0, "p95": 1.2},
                    drift_stats_anomalies={"count": 2.0, "p95": 2.4},
                    train_rows_after_downsampling=6,
                    n_bins_effective={"mont_mi_z": 7, "dias_ultimo": 120},
                    bins_out_of_range_warning={"dias_ultimo": 120},
                    bins_strategy_requested="auto",
                    bins_strategy_applied="fallback_int",
                    pyod_version="2.0.7",
                )
                payload = hbos.joblib.load(model_path)
                self.assertEqual(payload["features_dropped_constant"], ["tipo_doc_hot", "log1p_var_median_3m"])
                self.assertEqual(payload["bins_strategy_applied"], "fallback_int")
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
                self.assertEqual(meta["model_type"], "HBOS")
                self.assertEqual(meta["configured_features"], hbos.HBOS_FEATURE_COLUMNS)
                self.assertEqual(meta["features_dropped_constant"], ["tipo_doc_hot", "log1p_var_median_3m"])
                self.assertEqual(meta["n_bins_effective"], {"mont_mi_z": 7, "dias_ultimo": 120})
                self.assertEqual(meta["bins_out_of_range_warning"], {"dias_ultimo": 120})
                self.assertEqual(meta["bins_strategy_requested"], "auto")
                self.assertEqual(meta["bins_strategy_applied"], "fallback_int")
                self.assertEqual(meta["pyod_version"], "2.0.7")
                self.assertEqual(meta["score_rows"], 8)
                self.assertEqual(meta["anomaly_rows"], 2)
                self.assertAlmostEqual(float(meta["parameters"]["threshold_train_model"]), 0.75, places=6)
                self.assertAlmostEqual(float(meta["parameters"]["threshold_test_calibrated"]), 0.70, places=6)


class TestHbosMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._hbos.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                hbos.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._hbos.TRAIN_PATH", fake_train):
                with patch("models._hbos.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        hbos.main()


class TestHbosScoreOnly(unittest.TestCase):
    def _training_meta(self) -> dict:
        return {
            "training_rows_total": 10,
            "training_period_start": "2024-01-01",
            "training_period_end": "2024-01-31",
            "global_avg": 5.0,
            "global_median": 4.0,
            "reference_base_column": "mont_mi_w",
        }

    def test_persist_model_writes_score_only_keys(self):
        """Verifica chaves novas do score-only no payload e no meta."""
        model = DummyHBOS(contamination=0.2, n_bins="auto")
        model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "hbos.joblib"
            meta_path = tmp / "hbos_meta.json"
            with patch("models._hbos.MODEL_ARTIFACTS_DIR", tmp), patch("models._hbos.MODEL_PATH", model_path), patch("models._hbos.MODEL_META_PATH", meta_path):
                hbos._persist_model(
                    model=cast(Any, model),
                    feature_names=hbos.HBOS_FEATURE_COLUMNS,
                    active_features=["mont_mi_z", "dias_ultimo"],
                    excluded_features=["tipo_doc_hot", "log1p_var_median_3m"],
                    active_mask=[True, False, True, False],
                    feature_variances={"mont_mi_z": 1.0, "log1p_var_median_3m": 0.0, "dias_ultimo": 0.5, "tipo_doc_hot": 0.0},
                    training_meta=self._training_meta(),
                    threshold_train_model=float(model.threshold_),
                    threshold_test_calibrated=0.70,
                    score_rows=8,
                    anomaly_rows=2,
                    drift_stats_all={"count": 8.0},
                    drift_stats_anomalies={"count": 2.0},
                    train_rows_after_downsampling=6,
                    n_bins_effective={"mont_mi_z": 7, "dias_ultimo": 7},
                    bins_out_of_range_warning={},
                    bins_strategy_requested="auto",
                    bins_strategy_applied="auto",
                    pyod_version="2.0.7",
                )
                payload = hbos.joblib.load(model_path)
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
        for store in (payload, meta):
            self.assertEqual(store["score_only_schema_version"], 1)
            self.assertAlmostEqual(float(store["global_avg"]), 5.0, places=6)
            self.assertAlmostEqual(float(store["global_median"]), 4.0, places=6)
            self.assertEqual(store["reference_base_column"], "mont_mi_w")
            self.assertAlmostEqual(float(store["threshold_degree"]), float(model.threshold_), places=6)
        self.assertAlmostEqual(float(payload["threshold_train_model"]), float(model.threshold_), places=6)
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2024-01-31"})

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica falha clara pedindo retreino quando o meta nao tem score_only_schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "hbos.joblib"
            meta_path = tmp / "hbos_meta.json"
            dict_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            model_path.write_bytes(b"")
            dict_path.write_text("{}", encoding="utf-8")
            pd.DataFrame({"id": ["1"]}).to_parquet(score_path)
            meta_path.write_text(
                json.dumps({"model_type": "HBOS", "global_avg": 1.0, "global_median": 1.0, "threshold_degree": 0.5}),
                encoding="utf-8",
            )
            with patch("models._hbos.MODEL_PATH", model_path), patch("models._hbos.MODEL_META_PATH", meta_path), \
                patch("models._hbos.DICT_IQR_PATH", dict_path), patch("models._hbos.SCORE_PATH", score_path):
                with self.assertRaises(RuntimeError) as ctx:
                    hbos.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))
        self.assertIn("python src/models/_hbos.py", str(ctx.exception))

    def test_main_dispatches_to_pipelines(self):
        """Verifica que main(score_only=True) chama score_pipeline e main() chama train_pipeline."""
        with patch("models._hbos.score_pipeline") as score_mock, patch("models._hbos.train_pipeline") as train_mock:
            hbos.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()
        with patch("models._hbos.score_pipeline") as score_mock, patch("models._hbos.train_pipeline") as train_mock:
            hbos.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



