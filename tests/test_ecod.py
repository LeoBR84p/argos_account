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
            with patch("models._ecod.MODEL_ARTIFACTS_DIR", tmp), patch("models._ecod.MODEL_PATH", model_path), patch("models._ecod.MODEL_META_PATH", meta_path):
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


class TestEcodResolveFeatureSeries(unittest.TestCase):
	def test_uses_mont_mi_wz_when_z_missing(self):
		df = pd.DataFrame({"mont_mi_wz": [1.0, 2.0]})
		result = ecod._resolve_feature_series(df, "mont_mi_z")
		self.assertEqual(list(result), [1.0, 2.0])

	def test_raises_when_column_missing(self):
		df = pd.DataFrame({"other_col": [1.0]})
		with self.assertRaises(KeyError):
			ecod._resolve_feature_series(df, "mont_mi_z")

	def test_uses_direct_column_for_other_features(self):
		df = pd.DataFrame({"tipo_doc_hot": [0.0, 1.0]})
		result = ecod._resolve_feature_series(df, "tipo_doc_hot")
		self.assertEqual(list(result), [0.0, 1.0])


class TestEcodDownsampleTrainingFrame(unittest.TestCase):
	def _base_df(self, n: int) -> pd.DataFrame:
		return pd.DataFrame({
			"no_conta_5d": [f"1000{i % 5}" for i in range(n)],
			"data_lancto": pd.date_range("2024-01-01", periods=n, freq="D"),
			"mont_mi_z": [float(i) for i in range(n)],
		})

	def test_no_downsample_when_under_cap(self):
		df = self._base_df(10)
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 100):
			result = ecod._downsample_training_frame(df)
		self.assertEqual(len(result), 10)

	def test_no_downsample_when_cap_is_zero(self):
		df = self._base_df(10)
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 0):
			result = ecod._downsample_training_frame(df)
		self.assertEqual(len(result), 10)

	def test_downsamples_to_cap(self):
		df = self._base_df(200)
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 50):
			result = ecod._downsample_training_frame(df)
		self.assertLessEqual(len(result), 55)  # may be slightly over due to rounding

	def test_fallback_when_date_columns_missing(self):
		df = pd.DataFrame({"mont_mi_z": range(200)})
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 50):
			result = ecod._downsample_training_frame(df)
		self.assertEqual(len(result), 50)


class TestEcodMainRaisesWhenMissing(unittest.TestCase):
	def test_raises_when_train_panel_missing(self):
		with patch("models._ecod.TRAIN_PATH", Path("/nonexistent/train.parquet")):
			with self.assertRaises(FileNotFoundError):
				ecod.main()

	def test_raises_when_test_panel_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			train = Path(tmpdir) / "train.parquet"
			pd.DataFrame({"id": ["1"]}).to_parquet(train)
			with patch("models._ecod.TRAIN_PATH", train), \
				patch("models._ecod.TEST_PATH", Path("/nonexistent/test.parquet")):
				with self.assertRaises(FileNotFoundError):
					ecod.main()

	def test_raises_when_score_panel_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			train = Path(tmpdir) / "train.parquet"
			test = Path(tmpdir) / "test.parquet"
			pd.DataFrame({"id": ["1"]}).to_parquet(train)
			pd.DataFrame({"id": ["1"]}).to_parquet(test)
			with patch("models._ecod.TRAIN_PATH", train), \
				patch("models._ecod.TEST_PATH", test), \
				patch("models._ecod.SCORE_PATH", Path("/nonexistent/score.parquet")):
				with self.assertRaises(FileNotFoundError):
					ecod.main()


class TestEcodScoreOnly(unittest.TestCase):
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
		model = DummyECOD(contamination=0.2)
		model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
		model.U_l = np.ones((4, 2), dtype=np.float32)
		model.O = np.ones((4, 2), dtype=np.float32)
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path = tmp / "ecod.joblib"
			meta_path = tmp / "ecod_meta.json"
			with patch("models._ecod.MODEL_ARTIFACTS_DIR", tmp), patch("models._ecod.MODEL_PATH", model_path), patch("models._ecod.MODEL_META_PATH", meta_path):
				ecod._persist_model(
					model=model,
					feature_names=["a", "b"],
					active_features=["a"],
					excluded_features=["b"],
					active_mask=[True, False],
					feature_variances={"a": 1.0, "b": 0.0},
					training_meta=self._training_meta(),
					threshold_degree=float(model.threshold_),
					score_rows=8,
					anomaly_rows=2,
					drift_stats_all={"count": 8.0},
					drift_stats_anomalies={"count": 2.0},
					train_rows_after_downsampling=6,
				)
				payload = ecod.joblib.load(model_path)
				with open(meta_path, "r", encoding="utf-8-sig") as fp:
					meta = json.load(fp)
		for store in (payload, meta):
			self.assertEqual(store["score_only_schema_version"], 1)
			self.assertAlmostEqual(float(store["global_avg"]), 5.0, places=6)
			self.assertAlmostEqual(float(store["global_median"]), 4.0, places=6)
			self.assertEqual(store["reference_base_column"], "mont_mi_w")
			self.assertAlmostEqual(float(store["threshold_degree"]), float(model.threshold_), places=6)
		self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2024-01-31"})
		self.assertFalse(hasattr(payload["model"], "U_l"))
		self.assertFalse(hasattr(payload["model"], "O"))

	def test_score_pipeline_raises_without_schema_version(self):
		"""Verifica falha clara pedindo retreino quando o meta nao tem score_only_schema_version."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path = tmp / "ecod.joblib"
			meta_path = tmp / "ecod_meta.json"
			dict_path = tmp / "dict_iqr.json"
			score_path = tmp / "painel_score.parquet"
			model_path.write_bytes(b"")
			dict_path.write_text("{}", encoding="utf-8")
			pd.DataFrame({"id": ["1"]}).to_parquet(score_path)
			meta_path.write_text(
				json.dumps({"model_type": "ECOD", "global_avg": 1.0, "global_median": 1.0, "threshold_degree": 0.5}),
				encoding="utf-8",
			)
			with patch("models._ecod.MODEL_PATH", model_path), patch("models._ecod.MODEL_META_PATH", meta_path), \
				patch("models._ecod.DICT_IQR_PATH", dict_path), patch("models._ecod.SCORE_PATH", score_path):
				with self.assertRaises(RuntimeError) as ctx:
					ecod.score_pipeline()
		self.assertIn("score_only_schema_version", str(ctx.exception))
		self.assertIn("python src/models/_ecod.py", str(ctx.exception))

	def test_main_dispatches_to_pipelines(self):
		"""Verifica que main(score_only=True) chama score_pipeline e main() chama train_pipeline."""
		with patch("models._ecod.score_pipeline") as score_mock, patch("models._ecod.train_pipeline") as train_mock:
			ecod.main(score_only=True)
			score_mock.assert_called_once_with()
			train_mock.assert_not_called()
		with patch("models._ecod.score_pipeline") as score_mock, patch("models._ecod.train_pipeline") as train_mock:
			ecod.main()
			train_mock.assert_called_once_with()
			score_mock.assert_not_called()
