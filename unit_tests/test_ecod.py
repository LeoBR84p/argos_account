import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


class DummyECOD:
    def __init__(self, contamination: float = 0.1, n_jobs: int = 1):
        self.contamination = contamination
        self.n_jobs = n_jobs
        self.threshold_ = 0.0
        self.decision_scores_ = np.array([], dtype=np.float32)

    def fit(self, X: np.ndarray) -> "DummyECOD":
        scores = np.asarray(X, dtype=np.float32).sum(axis=1)
        self.decision_scores_ = scores
        self.threshold_ = 0.0 if scores.size == 0 else float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32).sum(axis=1)


fake_pyod = types.ModuleType("pyod")
fake_pyod_models = types.ModuleType("pyod.models")
fake_pyod_models_ecod = types.ModuleType("pyod.models.ecod")
setattr(fake_pyod_models_ecod, "ECOD", DummyECOD)
setattr(fake_pyod, "models", fake_pyod_models)
sys.modules.setdefault("pyod", fake_pyod)
sys.modules.setdefault("pyod.models", fake_pyod_models)
sys.modules.setdefault("pyod.models.ecod", fake_pyod_models_ecod)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _ecod as ecod
class TestEcod(unittest.TestCase):
    def test_prepare_scalar_matrix_uses_fallback_column(self):
        """Verifica fallback de mont_mi_wz quando mont_mi_z nao esta disponivel."""
        df = pd.DataFrame(
            {
                "mont_mi_wz": [1.0, 2.0],
                "tipo_doc_hot": [0, 1],
                "sin_data": [0.0, 1.0],
                "cos_data": [1.0, 0.0],
                "dias_ultimo": [5, 6],
                "e_primeiro": [0, 1],
                "log1p_var_median_3m": [0.3, 0.4],
            }
        )
        matrix, feature_names = ecod._prepare_scalar_matrix(df)
        self.assertEqual(matrix.shape, (2, len(feature_names)))
        self.assertAlmostEqual(float(matrix[0, 0]), 1.0, places=4)

    def test_prepare_scalar_matrix_applies_clip(self):
        """Verifica clipping de magnitude identico ao contrato dos demais modulos."""
        df = pd.DataFrame(
            {
                "mont_mi_z": [ecod.FEATURE_ABS_CLIP * 4.0],
                "tipo_doc_hot": [0.0],
                "sin_data": [0.0],
                "cos_data": [0.0],
                "dias_ultimo": [0.0],
                "e_primeiro": [0.0],
                "log1p_var_median_3m": [0.0],
            }
        )
        matrix, _ = ecod._prepare_scalar_matrix(df)
        self.assertAlmostEqual(float(matrix[0, 0]), float(ecod.FEATURE_ABS_CLIP), places=4)

    def test_select_active_features_excludes_zero_variance(self):
        """Verifica exclusao de colunas com variancia zero e persistencia do mask."""
        matrix = np.array(
            [
                [1.0, 0.0, 3.0],
                [2.0, 0.0, 5.0],
                [4.0, 0.0, 7.0],
            ],
            dtype=np.float32,
        )
        filtered, active, excluded, active_mask, variances = ecod._select_active_features(
            matrix,
            ["a", "b", "c"],
            variance_epsilon=1e-12,
        )
        self.assertEqual(filtered.shape, (3, 2))
        self.assertEqual(active, ["a", "c"])
        self.assertEqual(excluded, ["b"])
        self.assertEqual(active_mask, [True, False, True])
        self.assertAlmostEqual(variances["b"], 0.0, places=8)

    def test_predict_ecod_batches(self):
        """Verifica score em lotes com threshold derivado do modelo."""
        model = DummyECOD(contamination=0.25)
        model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
        score_df = pd.DataFrame(
            {
                "mont_mi_z": [0.0, 2.0, 8.0],
                "tipo_doc_hot": [0.0, 1.0, 1.0],
                "sin_data": [0.0, 0.0, 0.0],
                "cos_data": [0.0, 0.0, 0.0],
                "dias_ultimo": [0.0, 0.0, 0.0],
                "e_primeiro": [0.0, 0.0, 0.0],
                "log1p_var_median_3m": [0.0, 0.0, 0.0],
            }
        )
        with patch("models._ecod.ECOD_SCORE_BATCH_SIZE", 2):
            out, threshold = ecod._predict_ecod(model, score_df, ["mont_mi_z", "tipo_doc_hot"])
        self.assertAlmostEqual(threshold, model.threshold_, places=4)
        self.assertEqual(out["atipico"].tolist(), [0, 0, 1])

    def test_downsample_training_frame_stratified(self):
        """Verifica amostragem estratificada proporcional por periodo e no_conta_1d."""
        df = pd.DataFrame(
            {
                "data_lancto": ["2024-01-01"] * 8 + ["2024-02-01"] * 2,
                "no_conta_5d": ["10000"] * 8 + ["20000"] * 2,
            }
        )
        with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 5):
            sampled = ecod._downsample_training_frame(df)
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
        stats = ecod._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["mean"], 1.5, places=4)
        empty = ecod._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)
        self.assertEqual(empty["max"], 0.0)

    def test_persist_model_records_active_mask(self):
        """Verifica persistencia do payload com active_mask e metadados coerentes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "ecod.joblib"
            meta_path = tmp / "ecod_meta.json"
            with patch("models._ecod.MODELS_DIR", tmp), patch("models._ecod.MODEL_PATH", model_path), patch("models._ecod.MODEL_META_PATH", meta_path):
                ecod._persist_model(
                    model=DummyECOD(contamination=0.2),
                    feature_names=["a", "b"],
                    active_features=["a"],
                    excluded_features=["b"],
                    active_mask=[True, False],
                    feature_variances={"a": 1.0, "b": 0.0},
                    training_meta={
                        "training_rows_total": 10,
                        "training_period_start": "2024-01-01",
                        "training_period_end": "2024-01-31",
                        "global_avg": 5.0,
                        "global_median": 4.0,
                    },
                    threshold_degree=0.75,
                    score_rows=8,
                    anomaly_rows=2,
                    drift_stats_all={"count": 8.0, "p95": 1.2},
                    drift_stats_anomalies={"count": 2.0, "p95": 2.4},
                    train_rows_after_downsampling=6,
                )
                payload = ecod.joblib.load(model_path)
                self.assertEqual(payload["active_mask"], [True, False])
                self.assertEqual(payload["excluded_features"], ["b"])
                self.assertEqual(payload["features_dropped_constant"], ["b"])
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
                self.assertEqual(meta["active_mask"], [True, False])
                self.assertEqual(meta["excluded_features"], ["b"])
                self.assertEqual(meta["features_dropped_constant"], ["b"])
                self.assertEqual(meta["score_rows"], 8)
                self.assertEqual(meta["anomaly_rows"], 2)
                self.assertEqual(meta["train_rows_after_downsampling"], 6)
                self.assertEqual(meta["drift_stats_all"], {"count": 8.0, "p95": 1.2})
                self.assertEqual(meta["drift_stats_anomalies"], {"count": 2.0, "p95": 2.4})


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


