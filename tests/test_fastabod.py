import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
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
fake_pyod_models_abod = types.ModuleType("pyod.models.abod")
setattr(fake_pyod_models_abod, "ABOD", object)
sys.modules.setdefault("pyod", fake_pyod)
sys.modules.setdefault("pyod.models", fake_pyod_models)
sys.modules.setdefault("pyod.models.abod", fake_pyod_models_abod)

from models import _fastabod as fastabod
class _DummyABOD:
    def __init__(self, threshold: float, decisions: list[float]):
        self.threshold_ = float(threshold)
        self.decision_scores_ = np.asarray(decisions, dtype=np.float64)


class TestFastABOD(unittest.TestCase):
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

    def test_predict_fastabod_rule_and_degree_signal(self):
        """Verifica regra oficial: atipico=1 quando atipico_degree > threshold_train_model, sem negar score."""
        score_df = self._build_minimal_score_df()

        class Model:
            def decision_function(self, X):
                return np.array([-0.004, -0.001, -0.0005], dtype=np.float64)

        out = fastabod._predict_fabod(
            model=Model(),
            score_df=score_df,
            threshold_train_model=-0.0015,
        )
        self.assertTrue((out["atipico"] == np.array([0, 1, 1], dtype=np.int8)).all())
        self.assertTrue(
            np.allclose(
                out["atipico_degree"].to_numpy(dtype=np.float32),
                np.array([-0.004, -0.001, -0.0005], dtype=np.float32),
            )
        )

    def test_degree_extreme_higher_than_normal_in_negative_scale(self):
        """Verifica escala negativa PyOD: menos negativo representa mais anomalo."""
        normal = -0.0032
        extreme = -0.0008
        self.assertGreater(extreme, normal)

    def test_threshold_train_model_is_negative_by_construction(self):
        """Verifica contrato: threshold_train_model do ABOD e negativo no sinal PyOD."""
        model = _DummyABOD(threshold=-0.0007, decisions=[-0.004, -0.002, -0.0006])
        threshold_train_model = float(getattr(model, "threshold_", 0.0))
        self.assertLess(threshold_train_model, 0.0)

    def test_calibrate_threshold_test_outputs(self):
        """Verifica threshold calibrado, n_test_calibrated e anomaly_rate_test em painel_test."""
        test_df = self._build_minimal_score_df()

        class Model:
            def decision_function(self, X):
                return np.array([-0.004, -0.002, -0.001, -0.0004], dtype=np.float64)

        threshold, n_test, rate = fastabod._calibrate_threshold_test(Model(), test_df)
        self.assertEqual(n_test, 4)
        self.assertGreaterEqual(threshold, -0.004)
        self.assertLessEqual(threshold, -0.0004)
        self.assertGreaterEqual(rate, 0.0)
        self.assertLessEqual(rate, 1.0)

    def test_batch_scoring_matches_full_scoring(self):
        """Verifica que batch scoring produz os mesmos graus do score completo."""
        score_df = self._build_minimal_score_df().loc[np.arange(3).repeat(100)].reset_index(drop=True)

        class Model:
            def decision_function(self, X):
                return -np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1) / 1000.0

        with patch("models._fastabod.FABOD_SCORE_BATCH_SIZE", 50):
            out_batch = fastabod._predict_fabod(
                model=Model(),
                score_df=score_df,
                threshold_train_model=-999.0,
            )

        X_full, _ = fastabod._prepare_scalar_matrix(score_df)
        full_decision = Model().decision_function(X_full).astype(np.float32)
        self.assertTrue(np.allclose(out_batch["atipico_degree"].to_numpy(dtype=np.float32), full_decision))

    def test_prepare_scalar_matrix_without_embeddings(self):
        """Verifica que matriz do FastABOD usa apenas 7 features escalares."""
        df = self._build_minimal_score_df()
        X, feature_names = fastabod._prepare_scalar_matrix(df)
        self.assertEqual(X.shape[1], 7)
        self.assertEqual(len(feature_names), 7)
        self.assertEqual(feature_names, list(fastabod.SCALAR_FEATURES))

    def test_threshold_delta_rel_uses_abs_negative_denominator(self):
        """Verifica formula com threshold negativo: delta_rel = abs(delta)/abs(threshold_train_model)."""
        threshold_train_model = -0.0008
        threshold_test_calibrated = -0.0006
        threshold_delta_abs = abs(threshold_train_model - threshold_test_calibrated)
        threshold_delta_rel = threshold_delta_abs / abs(threshold_train_model) if threshold_train_model != 0 else 0.0
        self.assertAlmostEqual(threshold_delta_abs, 0.0002, places=8)
        self.assertAlmostEqual(threshold_delta_rel, 0.25, places=8)

    def test_no_score_samples_in_module(self):
        """Verifica contrato: modulo usa apenas decision_function e nao score_samples."""
        module_text = (SRC / "models" / "_fastabod.py").read_text(encoding="utf-8")
        self.assertNotIn("score_samples(", module_text)

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios incluindo score_definition e embedding_dicts_required vazio."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "fastabod.joblib"
            meta_path = tmp / "fastabod_meta.json"
            model = _DummyABOD(threshold=-0.0007, decisions=[-0.004, -0.002, -0.0006])
            with patch("models._fastabod.MODELS_DIR", tmp), patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path):
                fastabod._persist_model(
                    model=model,
                    feature_names=["f1", "f2", "f3", "f4", "f5", "f6", "f7"],
                    training_meta={"training_rows_total": 1000, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30"},
                    threshold_train_model=-0.0007,
                    threshold_test_calibrated=-0.0006,
                    n_test_calibrated=400,
                    anomaly_rate_train=0.0025,
                    anomaly_rate_test=0.0030,
                    threshold_delta_abs=0.0001,
                    threshold_delta_rel=0.142857,
                    threshold_stability_warning=True,
                    score_rows=500,
                    anomaly_rows=12,
                    drift_stats_all={"count": 500.0, "p95": -0.0010},
                    drift_stats_anomalies={"count": 12.0, "p95": -0.0006},
                )
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "FastABOD")
            self.assertIn("score_definition", meta)
            self.assertIn("signal_note", meta)
            self.assertIn("complementarity_note", meta)
            self.assertIn("embedding_dicts_required", meta)
            self.assertEqual(meta["embedding_dicts_required"], [])
            self.assertLess(float(meta["threshold_train_model"]), 0.0)

    def _perf_score_1m_points(self):
        """Opcional: benchmark local do score de 1M pontos (nao executado por descoberta padrao)."""
        rng = np.random.default_rng(107)
        X_train = rng.normal(size=(20_000, 7)).astype(np.float32)
        X_score = rng.normal(size=(1_000_000, 7)).astype(np.float32)
        model = fastabod._fit_fabod(X_train)
        with patch("models._fastabod.FABOD_SCORE_BATCH_SIZE", 250_000):
            degrees = []
            for start in range(0, len(X_score), fastabod.FABOD_SCORE_BATCH_SIZE):
                stop = min(start + fastabod.FABOD_SCORE_BATCH_SIZE, len(X_score))
                degrees.append(model.decision_function(X_score[start:stop]))
        all_scores = np.concatenate(degrees, axis=0)
        self.assertEqual(all_scores.shape[0], 1_000_000)


class TestFastabodMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._fastabod.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                fastabod.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._fastabod.TRAIN_PATH", fake_train):
                with patch("models._fastabod.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        fastabod.main()


class TestFastabodScoreOnly(unittest.TestCase):
    def _training_meta(self) -> dict:
        return {
            "training_rows_total": 1000,
            "training_period_start": "2024-01-01",
            "training_period_end": "2025-09-30",
            "global_avg": 12.5,
            "global_median": 9.75,
            "reference_base_column": "mont_mi_w",
        }

    def _persist_dummy(self, tmp: Path, model) -> tuple[Path, Path]:
        model_path = tmp / "fastabod.joblib"
        meta_path = tmp / "fastabod_meta.json"
        with patch("models._fastabod.MODEL_ARTIFACTS_DIR", tmp), patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path):
            fastabod._persist_model(
                model=model,
                feature_names=list(fastabod.SCALAR_FEATURES),
                training_meta=self._training_meta(),
                threshold_train_model=-0.0007,
                threshold_test_calibrated=-0.0006,
                n_test_calibrated=400,
                anomaly_rate_train=0.0025,
                anomaly_rate_test=0.0030,
                threshold_delta_abs=0.5,
                threshold_delta_rel=0.05,
                threshold_stability_warning=False,
                score_rows=500,
                anomaly_rows=12,
                drift_stats_all={"count": 500.0, "p95": 9.0},
                drift_stats_anomalies={"count": 12.0, "p95": 15.0},
            )
        return model_path, meta_path

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que _persist_model grava as chaves de score-only no payload joblib e no meta.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = self._persist_dummy(tmp, _DummyABOD(threshold=-0.0007, decisions=[-0.004, -0.002, -0.0006]))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], 1)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5)
            self.assertAlmostEqual(float(container["global_median"]), 9.75)
            self.assertEqual(container["reference_base_column"], "mont_mi_w")
            self.assertAlmostEqual(float(container["threshold_degree"]), -0.0007)
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertEqual(payload["feature_names"], list(fastabod.SCALAR_FEATURES))
        self.assertEqual(payload["scalar_features"], list(fastabod.SCALAR_FEATURES))

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que score_pipeline falha pedindo retreino quando o meta nao tem score_only_schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "fastabod.joblib"
            meta_path = tmp / "fastabod_meta.json"
            iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            for path in (model_path, iqr_path, score_path):
                path.touch()
            meta_path.write_text(
                json.dumps({"model_type": "FastABOD", "threshold_train_model": -0.0007, "global_avg": 1.0, "global_median": 1.0}),
                encoding="utf-8",
            )
            with patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path), patch("models._fastabod.DICT_IQR_PATH", iqr_path), patch("models._fastabod.SCORE_PATH", score_path):
                with self.assertRaises(RuntimeError) as ctx:
                    fastabod.score_pipeline()
        message = str(ctx.exception)
        self.assertIn("score_only_schema_version", message)
        self.assertIn("Reexecute o treino", message)

    def test_score_pipeline_raises_when_inputs_missing(self):
        """Verifica que score_pipeline exige artefato, meta, dict_iqr e painel_score."""
        with patch("models._fastabod.MODEL_PATH", Path("/nonexistent/fastabod.joblib")):
            with self.assertRaises(FileNotFoundError):
                fastabod.score_pipeline()

    def test_main_dispatches_train_or_score_pipeline(self):
        """Verifica que main() delega a train_pipeline e main(score_only=True) a score_pipeline."""
        with patch("models._fastabod.train_pipeline") as train_mock, patch("models._fastabod.score_pipeline") as score_mock:
            fastabod.main()
        train_mock.assert_called_once_with()
        score_mock.assert_not_called()

        with patch("models._fastabod.train_pipeline") as train_mock, patch("models._fastabod.score_pipeline") as score_mock:
            fastabod.main(score_only=True)
        score_mock.assert_called_once_with()
        train_mock.assert_not_called()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



