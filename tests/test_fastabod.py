import json
import sys
import tempfile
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

# _fastabod nao importa pyod: o score usa models._abod_core.AbodVectorized.
from models import _fastabod as fastabod
from models._abod_core import AbodVectorized


class _DummyABOD:
    def __init__(self, threshold: float, decisions: list[float], n_duplicates_removed: int = 0):
        self.threshold_ = float(threshold)
        self.decision_scores_ = np.asarray(decisions, dtype=np.float64)
        self.n_duplicates_removed_ = int(n_duplicates_removed)
        self.n_train_ = int(len(decisions))
        self.n_neighbors_ = 10


def _training_meta() -> dict:
    return {
        "training_rows_total": 1000,
        "training_rows_fit": 1000,
        "training_period_start": "2024-01-01",
        "training_period_end": "2025-09-30",
        "global_avg": 12.5,
        "global_median": 9.75,
        "reference_base_column": "mont_mi",
    }


def _persist_kwargs(model, **overrides) -> dict:
    kwargs = dict(
        model=model,
        feature_names=list(fastabod.SCALAR_FEATURES),
        training_meta=_training_meta(),
        threshold_train_model=-0.0007,
        threshold_test_calibrated=-0.0006,
        n_test_calibrated=400,
        anomaly_rate_train=0.0025,
        anomaly_rate_test=0.0030,
        threshold_delta_abs=0.0001,
        threshold_delta_rel=0.142857,
        threshold_stability_warning=True,
        score_rows=500,
        score_nan_rows=3,
        anomaly_rows=12,
        drift_stats_all={"count": 500.0, "p95": -0.0010},
        drift_stats_anomalies={"count": 12.0, "p95": -0.0006},
    )
    kwargs.update(overrides)
    return kwargs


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

    def test_predict_fastabod_nan_scores_are_not_atipico_and_are_counted(self):
        """Verifica que score NaN (menos de 2 pares validos) vira atipico=0 e e contado em score_nan_rows."""
        score_df = self._build_minimal_score_df()

        class Model:
            def decision_function(self, X):
                return np.array([np.nan, -0.001, np.nan], dtype=np.float64)

        out = fastabod._predict_fabod(model=Model(), score_df=score_df, threshold_train_model=-999.0)
        self.assertEqual(out["atipico"].tolist(), [0, 1, 0])
        self.assertEqual(fastabod._count_nan_scores(out), 2)

    def test_fit_fabod_uses_abod_vectorized_and_is_picklable(self):
        """Verifica que _fit_fabod devolve AbodVectorized com threshold finito, dedup e round-trip por joblib."""
        rng = np.random.default_rng(107)
        X_train = rng.normal(size=(120, 7))
        X_train = np.vstack([X_train, X_train[:5]])
        model = fastabod._fit_fabod(X_train)
        self.assertIsInstance(model, AbodVectorized)
        self.assertEqual(model.n_duplicates_removed_, 5)
        self.assertEqual(model.n_train_, 120)
        self.assertTrue(np.isfinite(model.threshold_))
        self.assertLessEqual(model.threshold_, 0.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "m.joblib"
            joblib.dump({"model": model}, path)
            loaded = joblib.load(path)["model"]
        X_score = rng.normal(size=(30, 7))
        np.testing.assert_allclose(loaded.decision_function(X_score), model.decision_function(X_score), rtol=0.0, atol=0.0)

    def test_fit_fabod_raises_when_threshold_not_finite(self):
        """Verifica ValueError quando o threshold do treino nao e finito."""

        class _NanAbod:
            def __init__(self, **kwargs):
                _ = kwargs
                self.threshold_ = float("nan")

            def fit(self, X):
                return self

        with patch("models._fastabod.AbodVectorized", _NanAbod):
            with self.assertRaises(ValueError):
                fastabod._fit_fabod(np.zeros((10, 7)))
        with patch("models._fastabod.FABOD_METHOD", "default"):
            with self.assertRaises(ValueError):
                fastabod._fit_fabod(np.zeros((10, 7)))

    def test_calibrate_threshold_test_outputs(self):
        """Verifica threshold calibrado, n_test_calibrated e anomaly_rate_test em painel_test."""
        test_df = self._build_minimal_score_df()

        class Model:
            def decision_function(self, X):
                return np.array([-0.004, -0.002, -0.001], dtype=np.float64)[: len(X)]

        threshold, n_test, rate = fastabod._calibrate_threshold_test(Model(), test_df)
        self.assertEqual(n_test, 3)
        self.assertGreaterEqual(threshold, -0.004)
        self.assertLessEqual(threshold, -0.001)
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
        self.assertEqual(X_full.dtype, np.float64)
        full_decision = Model().decision_function(X_full).astype(np.float32)
        self.assertTrue(np.allclose(out_batch["atipico_degree"].to_numpy(dtype=np.float32), full_decision))

    def test_prepare_scalar_matrix_without_embeddings(self):
        """Verifica que matriz do FastABOD usa apenas 7 features escalares em float64."""
        df = self._build_minimal_score_df()
        X, feature_names = fastabod._prepare_scalar_matrix(df)
        self.assertEqual(X.shape[1], 7)
        self.assertEqual(X.dtype, np.float64)
        self.assertEqual(len(feature_names), 7)
        self.assertEqual(feature_names, list(fastabod.SCALAR_FEATURES))

    def test_compute_threshold_delta_uses_abs_negative_denominator(self):
        """Verifica formula com threshold negativo: delta_rel = abs(delta)/abs(threshold_train_model)."""
        delta_abs, delta_rel = fastabod._compute_threshold_delta(-0.0008, -0.0006)
        self.assertAlmostEqual(delta_abs, 0.0002, places=8)
        self.assertAlmostEqual(delta_rel, 0.25, places=8)
        self.assertEqual(fastabod._compute_threshold_delta(0.0, -0.1)[1], 0.0)

    def test_no_score_samples_or_pyod_in_module(self):
        """Verifica contrato: modulo usa apenas decision_function, sem score_samples, sem pyod e sem supressao de warnings."""
        module_text = (SRC / "models" / "_fastabod.py").read_text(encoding="utf-8")
        self.assertNotIn("score_samples(", module_text)
        self.assertNotIn("pyod", module_text)
        self.assertNotIn("catch_warnings", module_text)
        self.assertIn("from models._abod_core import AbodVectorized", module_text)

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios incluindo anomaly_degree_definition, dedup, score_nan_rows e sem afirmacoes empiricas."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "fastabod.joblib"
            meta_path = tmp / "fastabod_meta.json"
            model = _DummyABOD(threshold=-0.0007, decisions=[-0.004, -0.002, -0.0006], n_duplicates_removed=4)
            with patch("models._fastabod.MODEL_ARTIFACTS_DIR", tmp), patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path):
                fastabod._persist_model(**_persist_kwargs(model, feature_names=["f1", "f2", "f3", "f4", "f5", "f6", "f7"]))
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "FastABOD")
            self.assertEqual(meta["anomaly_degree_definition"], "-Var(wcos) sobre pares de k vizinhos")
            self.assertNotIn("score_definition", meta)
            self.assertIn("AbodVectorized", meta["implementation"])
            self.assertIn("signal_note", meta)
            self.assertIn("complementarity_note", meta)
            self.assertNotIn("~0.9", meta["complementarity_note"])
            self.assertIn("embedding_dicts_required", meta)
            self.assertEqual(meta["embedding_dicts_required"], [])
            self.assertEqual(meta["n_duplicates_removed"], 4)
            self.assertEqual(meta["n_train_distinct"], 3)
            self.assertEqual(meta["score_nan_rows"], 3)
            self.assertEqual(meta["parameters"]["algorithm"], fastabod.FABOD_ALGORITHM)
            self.assertEqual(meta["parameters"]["matrix_dtype"], "float64")
            self.assertLess(float(meta["threshold_train_model"]), 0.0)
            self.assertAlmostEqual(float(meta["threshold_degree"]), -0.0007)

    def test_persist_model_rejects_non_finite_threshold(self):
        """Verifica que threshold NaN aborta a persistencia (nunca grava NaN no meta)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch("models._fastabod.MODEL_ARTIFACTS_DIR", tmp), patch("models._fastabod.MODEL_PATH", tmp / "m.joblib"), patch("models._fastabod.MODEL_META_PATH", tmp / "m.json"):
                with self.assertRaises(ValueError):
                    fastabod._persist_model(**_persist_kwargs(_DummyABOD(threshold=float("nan"), decisions=[-0.1])))
                with self.assertRaises(KeyError):
                    fastabod._persist_model(**_persist_kwargs(_DummyABOD(threshold=-0.1, decisions=[-0.1]), training_meta={"training_rows_total": 1}))

    def _perf_score_1m_points(self):
        """Opcional: benchmark local do score de 1M pontos (nao executado por descoberta padrao)."""
        rng = np.random.default_rng(107)
        X_train = rng.normal(size=(20_000, 7))
        X_score = rng.normal(size=(1_000_000, 7))
        model = fastabod._fit_fabod(X_train)
        all_scores = model.decision_function(X_score)
        self.assertEqual(all_scores.shape[0], 1_000_000)


class TestFastabodMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._fastabod.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                fastabod.main()

    def test_raises_when_test_panel_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._fastabod.TRAIN_PATH", fake_train):
                with patch("models._fastabod.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        fastabod.main()


class TestFastabodScoreOnly(unittest.TestCase):
    def _persist_dummy(self, tmp: Path, model) -> tuple[Path, Path]:
        model_path = tmp / "fastabod.joblib"
        meta_path = tmp / "fastabod_meta.json"
        with patch("models._fastabod.MODEL_ARTIFACTS_DIR", tmp), patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path):
            fastabod._persist_model(**_persist_kwargs(model, threshold_delta_rel=0.05))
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
            self.assertEqual(container["reference_base_column"], "mont_mi")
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
