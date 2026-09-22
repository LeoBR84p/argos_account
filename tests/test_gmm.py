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

# Ensure parent package entry is valid for submodule imports.
if "pyod" in sys.modules and not hasattr(sys.modules["pyod"], "__path__"):
	del sys.modules["pyod"]
if "pyod.models" in sys.modules and not hasattr(sys.modules["pyod.models"], "__path__"):
	del sys.modules["pyod.models"]
if "pyod.models.gmm" in sys.modules and not hasattr(sys.modules["pyod.models.gmm"], "GMM"):
	del sys.modules["pyod.models.gmm"]

from models import _gmm as gmm


class _DummyDetector:
	def __init__(self, *, converged: bool):
		self.converged_ = bool(converged)


class _DummyGMM:
	def __init__(
		self,
		*,
		threshold: float,
		decisions: list[float],
		weights: list[float],
		converged: bool,
		n_iter: int,
		lower_bound: float,
	):
		self.threshold_ = float(threshold)
		self.decision_scores_ = np.asarray(decisions, dtype=np.float64)
		self.weights_ = np.asarray(weights, dtype=np.float64)
		self.n_iter_ = int(n_iter)
		self.lower_bound_ = float(lower_bound)
		self.detector_ = _DummyDetector(converged=converged)

	def decision_function(self, X):
		Xn = np.asarray(X, dtype=np.float64)
		base = np.sum(Xn * Xn, axis=1)
		return base + float(self.threshold_) / 10.0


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
		feature_names=list(gmm.SCALAR_FEATURES),
		training_meta=_training_meta(),
		threshold_train_model=8.5,
		threshold_test_calibrated=9.0,
		n_test_calibrated=400,
		anomaly_rate_train=0.0025,
		anomaly_rate_test=0.0030,
		threshold_delta_abs=0.5,
		threshold_delta_rel=0.0588235,
		threshold_stability_warning=False,
		converged=True,
		n_iter_em=2,
		lower_bound=-10.25,
		bic=6204.0,
		aic=6074.0,
		score_rows=500,
		anomaly_rows=12,
		drift_stats_all={"count": 500.0, "p95": 9.0},
		drift_stats_anomalies={"count": 12.0, "p95": 15.0},
	)
	kwargs.update(overrides)
	return kwargs


class TestGMM(unittest.TestCase):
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

	def test_predict_gmm_rule_and_degree_signal(self):
		"""Verifica regra oficial: atipico=1 quando atipico_degree > threshold_train_model, sem negar score."""
		score_df = self._build_minimal_score_df()

		class Model:
			def decision_function(self, X):
				return np.array([2.0, 5.1, 9.8], dtype=np.float64)

		out = gmm._predict_gmm(
			model=Model(),
			score_df=score_df,
			threshold_train_model=5.0,
		)
		self.assertTrue((out["atipico"] == np.array([0, 1, 1], dtype=np.int8)).all())
		self.assertTrue(np.allclose(out["atipico_degree"].to_numpy(dtype=np.float32), np.array([2.0, 5.1, 9.8], dtype=np.float32)))

	def test_predict_gmm_negative_threshold_and_nan(self):
		"""Verifica que threshold negativo (p(x) > 1) funciona na regra e que score NaN nunca vira atipico."""
		score_df = self._build_minimal_score_df()

		class Model:
			def decision_function(self, X):
				return np.array([-2.0, -0.5, np.nan], dtype=np.float64)

		out = gmm._predict_gmm(model=Model(), score_df=score_df, threshold_train_model=-1.0)
		self.assertEqual(out["atipico"].tolist(), [0, 1, 0])

	def test_degree_extreme_higher_than_normal_in_positive_scale(self):
		"""Verifica escala positiva do GMM: ponto extremo recebe score maior que ponto normal."""
		rng = np.random.default_rng(117)
		X_train = rng.normal(size=(400, 7))
		model = gmm._fit_gmm(X_train)
		normal = np.zeros((1, 7), dtype=np.float64)
		extreme = np.full((1, 7), 6.0, dtype=np.float64)
		normal_score = float(np.asarray(model.decision_function(normal), dtype=np.float64)[0])
		extreme_score = float(np.asarray(model.decision_function(extreme), dtype=np.float64)[0])
		self.assertGreater(extreme_score, normal_score)

	def test_calibrate_threshold_test_outputs(self):
		"""Verifica threshold calibrado, n_test_calibrated e anomaly_rate_test em painel_test."""
		test_df = self._build_minimal_score_df().loc[np.arange(3).repeat(5)].reset_index(drop=True)
		rng = np.random.default_rng(117)
		model = gmm._fit_gmm(rng.normal(size=(300, 7)))
		threshold, n_test, rate = gmm._calibrate_threshold_test(model, test_df)
		self.assertEqual(n_test, len(test_df))
		self.assertTrue(np.isfinite(threshold))
		self.assertGreaterEqual(rate, 0.0)
		self.assertLessEqual(rate, 1.0)

	def test_batch_scoring_matches_full_scoring(self):
		"""Verifica que batch scoring produz os mesmos graus do score completo."""
		rng = np.random.default_rng(117)
		X_train = rng.normal(size=(500, 7))
		model = gmm._fit_gmm(X_train)
		score_df = self._build_minimal_score_df().loc[np.arange(3).repeat(100)].reset_index(drop=True)

		with patch("models._gmm.GMM_SCORE_BATCH_SIZE", 50):
			out_batch = gmm._predict_gmm(
				model=model,
				score_df=score_df,
				threshold_train_model=float(model.threshold_),
			)

		X_full, _ = gmm._prepare_scalar_matrix(score_df)
		self.assertEqual(X_full.dtype, np.float64)
		full_decision = np.asarray(model.decision_function(X_full), dtype=np.float32)
		self.assertTrue(np.allclose(out_batch["atipico_degree"].to_numpy(dtype=np.float32), full_decision))

	def test_prepare_scalar_matrix_without_embeddings(self):
		"""Verifica que matriz do GMM usa apenas 7 features escalares em float64."""
		df = self._build_minimal_score_df()
		X, feature_names = gmm._prepare_scalar_matrix(df)
		self.assertEqual(X.shape[1], 7)
		self.assertEqual(X.dtype, np.float64)
		self.assertEqual(len(feature_names), 7)
		self.assertEqual(feature_names, list(gmm.SCALAR_FEATURES))

	def test_compute_threshold_delta_allows_negative_threshold(self):
		"""Verifica delta_rel = abs(delta)/abs(threshold_train_model), inclusive com threshold negativo."""
		delta_abs, delta_rel = gmm._compute_threshold_delta(8.0, 9.2)
		self.assertAlmostEqual(delta_abs, 1.2, places=8)
		self.assertAlmostEqual(delta_rel, 0.15, places=8)
		delta_abs, delta_rel = gmm._compute_threshold_delta(-4.0, -3.0)
		self.assertAlmostEqual(delta_abs, 1.0, places=8)
		self.assertAlmostEqual(delta_rel, 0.25, places=8)
		self.assertEqual(gmm._compute_threshold_delta(0.0, 2.0)[1], 0.0)

	def test_no_score_samples_in_module(self):
		"""Verifica contrato: modulo usa apenas decision_function e nao score_samples."""
		module_text = (SRC / "models" / "_gmm.py").read_text(encoding="utf-8")
		self.assertNotIn("score_samples(", module_text)

	def test_weights_length_and_sum(self):
		"""Verifica que pesos do GMM correspondem ao numero de componentes e somam aproximadamente 1."""
		rng = np.random.default_rng(117)
		model = gmm._fit_gmm(rng.normal(size=(300, 7)))
		weights = np.asarray(model.weights_, dtype=np.float64)
		self.assertEqual(len(weights), 1)
		self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)

	def test_converged_true_on_well_conditioned_data(self):
		"""Verifica convergencia do EM em dados sinteticos bem condicionados."""
		rng = np.random.default_rng(117)
		model = gmm._fit_gmm(rng.normal(size=(500, 7)))
		detector = model.detector_
		self.assertIsNotNone(detector)
		assert detector is not None
		self.assertTrue(bool(detector.converged_))

	def test_bic_aic_are_finite_and_positive(self):
		"""Verifica BIC/AIC finitos e positivos em dados sinteticos bem condicionados."""
		rng = np.random.default_rng(117)
		X_train = rng.normal(size=(500, 7))
		model = gmm._fit_gmm(X_train)
		detector = model.detector_
		self.assertIsNotNone(detector)
		assert detector is not None
		bic = float(detector.bic(X_train))
		aic = float(detector.aic(X_train))
		self.assertTrue(np.isfinite(bic))
		self.assertTrue(np.isfinite(aic))
		self.assertGreater(bic, 0.0)
		self.assertGreater(aic, 0.0)

	def test_persist_model_meta_required_fields(self):
		"""Verifica metadados obrigatorios incluindo BIC/AIC, convergencia, pesos e nota condicional ao k."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path = tmp / "gmm.joblib"
			meta_path = tmp / "gmm_meta.json"
			model = _DummyGMM(
				threshold=8.5,
				decisions=[1.0, 2.0, 10.0],
				weights=[1.0],
				converged=True,
				n_iter=2,
				lower_bound=-10.25,
			)
			with patch("models._gmm.MODEL_ARTIFACTS_DIR", tmp), patch("models._gmm.MODEL_PATH", model_path), patch("models._gmm.MODEL_META_PATH", meta_path):
				gmm._persist_model(**_persist_kwargs(model, feature_names=["f1", "f2", "f3", "f4", "f5", "f6", "f7"]))
			with open(meta_path, "r", encoding="utf-8-sig") as fp:
				meta = json.load(fp)
			self.assertEqual(meta["model_type"], "GMM")
			self.assertIn("weights_fitted", meta)
			self.assertIn("n_components_fitted", meta)
			self.assertIn("converged", meta)
			self.assertIn("n_iter_em", meta)
			self.assertIn("lower_bound", meta)
			self.assertIn("bic", meta)
			self.assertIn("aic", meta)
			self.assertIn("gaussian_assumption_note", meta)
			self.assertIn("complementarity_note", meta)
			self.assertIn("n_components_note", meta)
			self.assertIn("anomaly_degree_definition", meta)
			self.assertNotIn("score_definition", meta)
			self.assertNotIn("multimodalidade", meta["complementarity_note"])
			self.assertIn("unica gaussiana", meta["complementarity_note"])
			self.assertNotIn("positivo", meta["signal_note"])
			self.assertEqual(meta["embedding_dicts_required"], [])
			self.assertEqual(len(meta["weights_fitted"]), meta["n_components_fitted"])
			self.assertAlmostEqual(sum(meta["weights_fitted"]), 1.0, places=6)
			self.assertTrue(bool(meta["converged"]))
			self.assertTrue(np.isfinite(float(meta["bic"])))
			self.assertTrue(np.isfinite(float(meta["aic"])))
			self.assertEqual(meta["training_rows_fit"], 1000)

	def test_persist_model_multicomponent_note_and_finite_guards(self):
		"""Verifica nota de multimodalidade so com k > 1, null para diagnosticos nao finitos e erro em threshold nao finito."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path = tmp / "gmm.joblib"
			meta_path = tmp / "gmm_meta.json"
			model = _DummyGMM(threshold=-0.75, decisions=[1.0], weights=[0.5, 0.5], converged=False, n_iter=100, lower_bound=float("-inf"))
			with patch("models._gmm.MODEL_ARTIFACTS_DIR", tmp), patch("models._gmm.MODEL_PATH", model_path), patch("models._gmm.MODEL_META_PATH", meta_path):
				gmm._persist_model(**_persist_kwargs(model, threshold_train_model=-0.75, threshold_test_calibrated=-0.5, bic=float("nan"), lower_bound=float("-inf")))
				meta_text = meta_path.read_text(encoding="utf-8")
				self.assertNotIn("NaN", meta_text)
				self.assertNotIn("Infinity", meta_text)
				meta = json.loads(meta_text)
				self.assertIn("multimodalidade", meta["complementarity_note"])
				self.assertIsNone(meta["bic"])
				self.assertIsNone(meta["lower_bound"])
				self.assertAlmostEqual(meta["threshold_degree"], -0.75)
				self.assertAlmostEqual(joblib.load(model_path)["threshold_degree"], -0.75)
				with self.assertRaises(ValueError):
					gmm._persist_model(**_persist_kwargs(model, threshold_train_model=float("nan")))
				with self.assertRaises(KeyError):
					gmm._persist_model(**_persist_kwargs(model, training_meta={"training_rows_total": 1}))

	def _perf_score_1m_points(self):
		"""Opcional: benchmark local do score de 1M pontos com batch == full."""
		rng = np.random.default_rng(117)
		X_train = rng.normal(size=(20_000, 7))
		X_score = rng.normal(size=(1_000_000, 7))
		model = gmm._fit_gmm(X_train)
		with patch("models._gmm.GMM_SCORE_BATCH_SIZE", 250_000):
			degrees = []
			for start in range(0, len(X_score), gmm.GMM_SCORE_BATCH_SIZE):
				stop = min(start + gmm.GMM_SCORE_BATCH_SIZE, len(X_score))
				degrees.append(model.decision_function(X_score[start:stop]))
		all_scores = np.concatenate(degrees, axis=0)
		full_scores = np.asarray(model.decision_function(X_score), dtype=np.float64)
		self.assertEqual(all_scores.shape[0], 1_000_000)
		self.assertTrue(np.allclose(all_scores, full_scores))


class TestGmmMainRaisesWhenMissing(unittest.TestCase):
	def test_raises_when_train_panel_missing(self):
		with patch("models._gmm.TRAIN_PATH", Path("/nonexistent/train.parquet")):
			with self.assertRaises(FileNotFoundError):
				gmm.main()

	def test_raises_when_test_panel_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			fake_train = Path(tmpdir) / "train.parquet"
			fake_train.touch()
			with patch("models._gmm.TRAIN_PATH", fake_train):
				with patch("models._gmm.TEST_PATH", Path("/nonexistent/test.parquet")):
					with self.assertRaises(FileNotFoundError):
						gmm.main()


class TestGmmScoreOnly(unittest.TestCase):
	def _persist_dummy(self, tmp: Path, model) -> tuple[Path, Path]:
		model_path = tmp / "gmm.joblib"
		meta_path = tmp / "gmm_meta.json"
		with patch("models._gmm.MODEL_ARTIFACTS_DIR", tmp), patch("models._gmm.MODEL_PATH", model_path), patch("models._gmm.MODEL_META_PATH", meta_path):
			gmm._persist_model(**_persist_kwargs(model, threshold_delta_rel=0.05))
		return model_path, meta_path

	def test_persist_model_writes_score_only_keys(self):
		"""Verifica que _persist_model grava as chaves de score-only no payload joblib e no meta.json."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path, meta_path = self._persist_dummy(tmp, _DummyGMM(threshold=8.5, decisions=[1.0, 2.0, 10.0], weights=[1.0], converged=True, n_iter=2, lower_bound=-10.25))
			payload = joblib.load(model_path)
			with open(meta_path, "r", encoding="utf-8-sig") as fp:
				meta = json.load(fp)
		for container in (payload, meta):
			self.assertEqual(container["score_only_schema_version"], 1)
			self.assertAlmostEqual(float(container["global_avg"]), 12.5)
			self.assertAlmostEqual(float(container["global_median"]), 9.75)
			self.assertEqual(container["reference_base_column"], "mont_mi")
			self.assertAlmostEqual(float(container["threshold_degree"]), 8.5)
		self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
		self.assertEqual(payload["feature_names"], list(gmm.SCALAR_FEATURES))
		self.assertEqual(payload["scalar_features"], list(gmm.SCALAR_FEATURES))

	def test_score_pipeline_raises_without_schema_version(self):
		"""Verifica que score_pipeline falha pedindo retreino quando o meta nao tem score_only_schema_version."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path = tmp / "gmm.joblib"
			meta_path = tmp / "gmm_meta.json"
			iqr_path = tmp / "dict_iqr.json"
			score_path = tmp / "painel_score.parquet"
			for path in (model_path, iqr_path, score_path):
				path.touch()
			meta_path.write_text(
				json.dumps({"model_type": "GMM", "threshold_train_model": 8.5, "global_avg": 1.0, "global_median": 1.0}),
				encoding="utf-8",
			)
			with patch("models._gmm.MODEL_PATH", model_path), patch("models._gmm.MODEL_META_PATH", meta_path), patch("models._gmm.DICT_IQR_PATH", iqr_path), patch("models._gmm.SCORE_PATH", score_path):
				with self.assertRaises(RuntimeError) as ctx:
					gmm.score_pipeline()
		message = str(ctx.exception)
		self.assertIn("score_only_schema_version", message)
		self.assertIn("Reexecute o treino", message)

	def test_score_pipeline_raises_when_inputs_missing(self):
		"""Verifica que score_pipeline exige artefato, meta, dict_iqr e painel_score."""
		with patch("models._gmm.MODEL_PATH", Path("/nonexistent/gmm.joblib")):
			with self.assertRaises(FileNotFoundError):
				gmm.score_pipeline()

	def test_main_dispatches_train_or_score_pipeline(self):
		"""Verifica que main() delega a train_pipeline e main(score_only=True) a score_pipeline."""
		with patch("models._gmm.train_pipeline") as train_mock, patch("models._gmm.score_pipeline") as score_mock:
			gmm.main()
		train_mock.assert_called_once_with()
		score_mock.assert_not_called()

		with patch("models._gmm.train_pipeline") as train_mock, patch("models._gmm.score_pipeline") as score_mock:
			gmm.main(score_only=True)
		score_mock.assert_called_once_with()
		train_mock.assert_not_called()


if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
