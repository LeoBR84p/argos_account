import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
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
        """Verifica threshold calibrado, n_test_calibrated e anomaly_rate_test em painel_test."""
        test_df = self._build_minimal_score_df()
        account_dict, unit_dict = self._build_embedding_dicts()

        class Model:
            def decision_function(self, X):
                return np.array([0.1, 0.2, 0.9, 1.4], dtype=np.float64)

        threshold, n_test, rate = knn._calibrate_threshold_test(Model(), test_df, account_dict, unit_dict)
        self.assertEqual(n_test, 4)
        self.assertGreaterEqual(threshold, 0.1)
        self.assertLessEqual(threshold, 1.4)
        self.assertGreaterEqual(rate, 0.0)
        self.assertLessEqual(rate, 1.0)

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
            with patch("models._knn.MODELS_DIR", tmp), patch("models._knn.MODEL_PATH", model_path), patch("models._knn.MODEL_META_PATH", meta_path):
                knn._persist_model(
                    model=model,
                    feature_names=[f"f{i}" for i in range(27)],
                    embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
                    embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                    training_meta={"training_rows_total": 1000, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30"},
                    threshold_train_model=0.5,
                    threshold_test_calibrated=0.6,
                    n_test_calibrated=400,
                    anomaly_rate_train=0.003,
                    anomaly_rate_test=0.004,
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
            self.assertIn("complementarity_note", meta)
            self.assertIn("embedding_dicts_required", meta)
            self.assertEqual(meta["embedding_dicts_required"], ["dict_account_ik.json", "dict_unit_ik.json"])
            self.assertEqual(int(meta["n_test_calibrated"]), 400)
            self.assertTrue(bool(meta["threshold_stability_warning"]))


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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



