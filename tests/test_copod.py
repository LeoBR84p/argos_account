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


class DummyCOPOD:
    def __init__(self, contamination: float = 0.1, n_jobs: int = -1):
        self.contamination = contamination
        self.n_jobs = n_jobs
        self.threshold_ = 0.0
        self.decision_calls = 0

    def fit(self, X: np.ndarray) -> "DummyCOPOD":
        arr = np.asarray(X, dtype=np.float32)
        scores = arr.sum(axis=1)
        self.threshold_ = 0.0 if scores.size == 0 else float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        self.decision_calls += 1
        return np.asarray(X, dtype=np.float32).sum(axis=1)


fake_pyod = types.ModuleType("pyod")
setattr(fake_pyod, "__version__", "2.0.7")
fake_pyod_models = types.ModuleType("pyod.models")
fake_pyod_models_copod = types.ModuleType("pyod.models.copod")
setattr(fake_pyod_models_copod, "COPOD", DummyCOPOD)
setattr(fake_pyod, "models", fake_pyod_models)
sys.modules.setdefault("pyod", fake_pyod)
sys.modules.setdefault("pyod.models", fake_pyod_models)
sys.modules.setdefault("pyod.models.copod", fake_pyod_models_copod)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _copod as copod
class TestCopod(unittest.TestCase):
    def test_prepare_scalar_matrix_uses_7_features(self):
        """Verifica conjunto de features configurado para COPOD e fallback de mont_mi_wz."""
        df = pd.DataFrame(
            {
                "mont_mi_wz": [1.0, 2.0],
                "tipo_doc_hot": [0.0, 1.0],
                "sin_data": [0.1, 0.2],
                "cos_data": [0.9, 0.8],
                "dias_ultimo": [3.0, 7.0],
                "e_primeiro": [0.0, 1.0],
                "log1p_var_median_3m": [0.4, 0.6],
            }
        )
        matrix, feature_names = copod._prepare_scalar_matrix(df)
        self.assertEqual(feature_names, copod.COPOD_FEATURE_COLUMNS)
        self.assertEqual(matrix.shape, (2, 7))
        self.assertAlmostEqual(float(matrix[0, 0]), 1.0, places=4)

    def test_select_active_features_excludes_zero_variance(self):
        """Verifica exclusao de coluna constante via mesma politica do ECOD/HBOS."""
        matrix = np.array(
            [
                [1.0, 0.0, 3.0],
                [2.0, 0.0, 5.0],
                [4.0, 0.0, 7.0],
            ],
            dtype=np.float32,
        )
        filtered, active, excluded, active_mask, variances = copod._select_active_features(
            matrix,
            ["a", "b", "c"],
            variance_epsilon=1e-12,
        )
        self.assertEqual(filtered.shape, (3, 2))
        self.assertEqual(active, ["a", "c"])
        self.assertEqual(excluded, ["b"])
        self.assertEqual(active_mask, [True, False, True])
        self.assertAlmostEqual(variances["b"], 0.0, places=8)

    def test_score_copod_calls_decision_function_once(self):
        """Verifica contrato de score full batch: uma unica chamada ao decision_function."""
        model = DummyCOPOD(contamination=0.25, n_jobs=-1)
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
        out, threshold = copod._score_copod(cast(Any, model), score_df, copod.COPOD_FEATURE_COLUMNS)
        self.assertAlmostEqual(threshold, model.threshold_, places=4)
        self.assertEqual(model.decision_calls, 1)
        self.assertEqual(out["atipico"].tolist(), [0, 0, 1])

    def test_calibrate_threshold_test(self):
        """Verifica threshold observacional calibrado no painel_test."""
        model = DummyCOPOD(contamination=0.25, n_jobs=-1)
        model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
        test_df = pd.DataFrame(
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
        threshold = copod._calibrate_threshold_test(cast(Any, model), test_df, copod.COPOD_FEATURE_COLUMNS)
        self.assertGreaterEqual(threshold, 0.0)

    def test_persist_model_records_copod_meta_fields(self):
        """Verifica metadados obrigatorios do COPOD incluindo n_jobs efetivo e deltas de threshold."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "copod.joblib"
            meta_path = tmp / "copod_meta.json"
            with patch("models._copod.MODEL_ARTIFACTS_DIR", tmp), patch("models._copod.MODEL_PATH", model_path), patch("models._copod.MODEL_META_PATH", meta_path):
                copod._persist_model(
                    model=cast(Any, DummyCOPOD(contamination=0.2, n_jobs=-1)),
                    feature_names=copod.COPOD_FEATURE_COLUMNS,
                    active_features=["mont_mi_z", "sin_data", "cos_data", "e_primeiro"],
                    excluded_features=["tipo_doc_hot", "dias_ultimo", "log1p_var_median_3m"],
                    active_mask=[True, False, True, True, False, True, False],
                    feature_variances={
                        "mont_mi_z": 1.0,
                        "tipo_doc_hot": 0.0,
                        "sin_data": 0.5,
                        "cos_data": 0.3,
                        "dias_ultimo": 0.0,
                        "e_primeiro": 0.2,
                        "log1p_var_median_3m": 0.0,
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
                    threshold_delta_abs=0.05,
                    threshold_delta_rel=0.20,
                    score_rows=8,
                    anomaly_rows=2,
                    drift_stats_all={"count": 8.0, "p95": 1.2},
                    drift_stats_anomalies={"count": 2.0, "p95": 2.4},
                    train_rows_after_downsampling=6,
                    n_jobs_effective=-1,
                    pyod_version="2.0.7",
                )
                payload = copod.joblib.load(model_path)
                self.assertEqual(payload["scoring_mode"], "full_batch")
                self.assertEqual(payload["n_jobs_effective"], -1)
                self.assertAlmostEqual(float(payload["threshold_delta_abs"]), 0.05, places=6)
                self.assertTrue(payload["threshold_stability_warning"])
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
                self.assertEqual(meta["model_type"], "COPOD")
                self.assertEqual(meta["scoring_mode"], "full_batch")
                self.assertEqual(meta["n_jobs_effective"], -1)
                self.assertEqual(meta["configured_features"], copod.COPOD_FEATURE_COLUMNS)
                self.assertEqual(meta["configured_features_count"], 7)
                self.assertEqual(meta["active_features_count"], 4)
                self.assertIn("sin_data", meta["feature_inclusion_rationale"])
                self.assertIn("cos_data", meta["feature_inclusion_rationale"])
                self.assertIn("e_primeiro", meta["feature_inclusion_rationale"])
                self.assertIn("sin_data", meta["active_features"])
                self.assertIn("cos_data", meta["active_features"])
                self.assertIn("e_primeiro", meta["active_features"])
                self.assertAlmostEqual(float(meta["threshold_train_model"]), 0.75, places=6)
                self.assertAlmostEqual(float(meta["threshold_test_calibrated"]), 0.70, places=6)
                self.assertAlmostEqual(float(meta["threshold_delta_abs"]), 0.05, places=6)
                self.assertTrue(meta["threshold_stability_warning"])


class TestCopodMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._copod.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                copod.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._copod.TRAIN_PATH", fake_train):
                with patch("models._copod.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        copod.main()


class TestCopodScoreOnly(unittest.TestCase):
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
        """Verifica chaves novas do score-only no payload e no meta e limpeza de atributos transitorios."""
        model = DummyCOPOD(contamination=0.2, n_jobs=-1)
        model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
        model.U_l = np.ones((4, 2), dtype=np.float32)
        model.U_r = np.ones((4, 2), dtype=np.float32)
        model.U_skew = np.ones((4, 2), dtype=np.float32)
        model.O = np.ones((4, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "copod.joblib"
            meta_path = tmp / "copod_meta.json"
            with patch("models._copod.MODEL_ARTIFACTS_DIR", tmp), patch("models._copod.MODEL_PATH", model_path), patch("models._copod.MODEL_META_PATH", meta_path):
                copod._persist_model(
                    model=cast(Any, model),
                    feature_names=copod.COPOD_FEATURE_COLUMNS,
                    active_features=["mont_mi_z", "sin_data"],
                    excluded_features=["tipo_doc_hot", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m"],
                    active_mask=[True, False, True, False, False, False, False],
                    feature_variances={name: 0.0 for name in copod.COPOD_FEATURE_COLUMNS},
                    training_meta=self._training_meta(),
                    threshold_train_model=float(model.threshold_),
                    threshold_test_calibrated=0.70,
                    threshold_delta_abs=0.05,
                    threshold_delta_rel=0.05,
                    score_rows=8,
                    anomaly_rows=2,
                    drift_stats_all={"count": 8.0},
                    drift_stats_anomalies={"count": 2.0},
                    train_rows_after_downsampling=6,
                    n_jobs_effective=-1,
                    pyod_version="2.0.7",
                )
                payload = copod.joblib.load(model_path)
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
        for store in (payload, meta):
            self.assertEqual(store["score_only_schema_version"], 1)
            self.assertAlmostEqual(float(store["global_avg"]), 5.0, places=6)
            self.assertAlmostEqual(float(store["global_median"]), 4.0, places=6)
            self.assertEqual(store["reference_base_column"], "mont_mi_w")
            self.assertAlmostEqual(float(store["threshold_degree"]), float(model.threshold_), places=6)
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2024-01-31"})
        for attr in ("U_l", "U_r", "U_skew", "O"):
            self.assertFalse(hasattr(payload["model"], attr), attr)

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica falha clara pedindo retreino quando o meta nao tem score_only_schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "copod.joblib"
            meta_path = tmp / "copod_meta.json"
            dict_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            model_path.write_bytes(b"")
            dict_path.write_text("{}", encoding="utf-8")
            pd.DataFrame({"id": ["1"]}).to_parquet(score_path)
            meta_path.write_text(
                json.dumps({"model_type": "COPOD", "global_avg": 1.0, "global_median": 1.0, "threshold_degree": 0.5}),
                encoding="utf-8",
            )
            with patch("models._copod.MODEL_PATH", model_path), patch("models._copod.MODEL_META_PATH", meta_path), \
                patch("models._copod.DICT_IQR_PATH", dict_path), patch("models._copod.SCORE_PATH", score_path):
                with self.assertRaises(RuntimeError) as ctx:
                    copod.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))
        self.assertIn("python src/models/_copod.py", str(ctx.exception))

    def test_main_dispatches_to_pipelines(self):
        """Verifica que main(score_only=True) chama score_pipeline e main() chama train_pipeline."""
        with patch("models._copod.score_pipeline") as score_mock, patch("models._copod.train_pipeline") as train_mock:
            copod.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()
        with patch("models._copod.score_pipeline") as score_mock, patch("models._copod.train_pipeline") as train_mock:
            copod.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



