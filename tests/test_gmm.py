import io
import json
import logging
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

# pyod real (instalado no .venv): nenhum stub em sys.modules
from models import _gmm as gmm


def _fit_k(X, k: int = 1):
	"""GMM do modulo com um unico candidato k (selecao por BIC trivial)."""
	with patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (int(k),)):
		model, _ = gmm._fit_gmm(np.asarray(X, dtype=np.float64))
	return model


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
	}


def _holdout(**overrides) -> dict:
	kwargs = {
		"enabled": True,
		"n_components_selected_train_only": 1,
		"threshold_train_only": 8.5,
		"threshold_test_calibrated": 9.0,
		"anomaly_rate_test": 0.0030,
		"n_test": 400,
		"n_test_scored": 398,
	}
	kwargs.update(overrides)
	return gmm._build_holdout_diagnostics(**kwargs)


def _selection(k: int = 1) -> dict:
	return {
		"n_components_selected": int(k),
		"candidates": [1, 2, 3],
		"bic_by_k": {"1": 6204.0, "2": 6300.0, "3": None},
		"aic_by_k": {"1": 6074.0, "2": 6100.0, "3": None},
		"converged_by_k": {"1": True, "2": True, "3": None},
	}


def _persist_kwargs(model, **overrides) -> dict:
	kwargs = dict(
		model=model,
		feature_names=list(gmm.FEATURE_NAMES),
		training_meta=_training_meta(),
		holdout=_holdout(),
		selection=_selection(1),
		converged=True,
		n_iter_em=2,
		lower_bound=-10.25,
		bic=6204.0,
		aic=6074.0,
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
		X_train = rng.normal(size=(400, 5))
		model = _fit_k(X_train, 1)
		normal = np.zeros((1, 5), dtype=np.float64)
		extreme = np.full((1, 5), 6.0, dtype=np.float64)
		normal_score = float(np.asarray(model.decision_function(normal), dtype=np.float64)[0])
		extreme_score = float(np.asarray(model.decision_function(extreme), dtype=np.float64)[0])
		self.assertGreater(extreme_score, normal_score)

	def test_calibrate_threshold_test_outputs(self):
		"""Verifica threshold calibrado, n_test_scored e anomaly_rate_test em painel_test."""
		test_df = self._build_minimal_score_df().loc[np.arange(3).repeat(5)].reset_index(drop=True)
		rng = np.random.default_rng(117)
		model = _fit_k(rng.normal(size=(300, 5)), 1)
		threshold, n_test, rate = gmm._calibrate_threshold_test(gmm._holdout_test_scores(model, test_df), float(model.threshold_))
		self.assertEqual(n_test, len(test_df))
		assert threshold is not None and rate is not None
		self.assertTrue(np.isfinite(threshold))
		self.assertGreaterEqual(rate, 0.0)
		self.assertLessEqual(rate, 1.0)

	def test_calibrate_threshold_test_rate_uses_reference_threshold(self):
		"""Verifica anomaly_rate_test = fracao de graus > threshold_reference (threshold do auxiliar)."""
		test_df = self._build_minimal_score_df()

		class Model:
			def decision_function(self, X):
				return np.array([1.0, 2.0, 3.0], dtype=np.float64)

		with patch("models._gmm.GMM_CONTAMINATION", 0.5):
			threshold, n_test, rate = gmm._calibrate_threshold_test(gmm._holdout_test_scores(Model(), test_df), threshold_reference=1.5)
		self.assertAlmostEqual(threshold, 2.0)
		self.assertEqual(n_test, 3)
		self.assertAlmostEqual(rate, 2.0 / 3.0)
		empty = gmm._holdout_test_scores(Model(), test_df.iloc[0:0])
		self.assertEqual(empty.size, 0)
		self.assertEqual(gmm._calibrate_threshold_test(empty, 1.5), (None, 0, None))

		class NanModel:
			def decision_function(self, X):
				return np.array([1.0, np.nan, 3.0], dtype=np.float64)

		# n_test_scored conta so graus finitos; a taxa e sobre TODAS as linhas (NaN nunca e atipico)
		threshold, n_scored, rate = gmm._calibrate_threshold_test(gmm._holdout_test_scores(NanModel(), test_df), threshold_reference=1.5)
		self.assertEqual(n_scored, 2)
		self.assertAlmostEqual(rate, 1.0 / 3.0)

	def test_batch_scoring_matches_full_scoring(self):
		"""Verifica que batch scoring produz os mesmos graus do score completo."""
		rng = np.random.default_rng(117)
		X_train = rng.normal(size=(500, 5))
		model = _fit_k(X_train, 1)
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
		"""Matriz do GMM: 5 features escalares CONTINUAS (sem tipo_doc_hot/e_primeiro), float64."""
		df = self._build_minimal_score_df()
		X, feature_names = gmm._prepare_scalar_matrix(df)
		self.assertEqual(X.shape[1], 5)
		self.assertEqual(X.dtype, np.float64)
		self.assertEqual(feature_names, ["mont_mi_z", "sin_data", "cos_data", "dias_ultimo", "log1p_var_median_3m"])
		self.assertEqual(gmm.EXCLUDED_BINARY_FEATURES, ["tipo_doc_hot", "e_primeiro"])
		with self.assertRaises(KeyError):
			gmm._prepare_scalar_matrix(df.drop(columns=["mont_mi_z"]).assign(mont_mi_wz=1.0))

	def test_bic_reflects_continuous_multimodality_without_binaries(self):
		"""Evidencia (audit_scalar/e4b_gmm.py): 5 gaussianas correlacionadas + 2 binarias independentes -> BIC escolhe
		k>1 so para separar as classes binarias; so com as continuas (matriz do modulo) o BIC escolhe k=1."""
		rng = np.random.default_rng(5)
		n = 1000
		C = rng.multivariate_normal(np.zeros(5), np.eye(5) + 0.3, size=n)
		B = np.column_stack([(rng.random(n) < 0.7), (rng.random(n) < 0.05)]).astype(float)
		df = pd.DataFrame(C, columns=list(gmm.FEATURE_NAMES)).assign(tipo_doc_hot=B[:, 0], e_primeiro=B[:, 1])
		with patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (1, 2, 3)):
			with_binaries, _ = gmm._select_n_components_bic(np.column_stack([C, B]))
			X, _ = gmm._prepare_scalar_matrix(df)
			selection, _ = gmm._select_n_components_bic(X)
		self.assertGreater(with_binaries["n_components_selected"], 1)
		self.assertEqual(selection["n_components_selected"], 1)

	def test_fit_gmm_reuses_selection_fit_and_matches_pyod(self):
		"""O GMM final reaproveita o ajuste EM do k escolhido (um fit por candidato) e e identico ao pyod GMM.fit."""
		rng = np.random.default_rng(0)
		X = np.vstack([rng.normal(size=(300, 3)), rng.normal(size=(200, 3)) + 5.0])
		fits: list[int] = []
		real_fit = gmm.GaussianMixture.fit

		def _count_fit(self, X_, y=None):
			fits.append(int(self.n_components))
			return real_fit(self, X_, y)

		with patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (1, 2, 3)), patch.object(gmm.GaussianMixture, "fit", _count_fit):
			model, selection = gmm._fit_gmm(X)
		self.assertEqual(sorted(fits), [1, 2, 3])
		k = selection["n_components_selected"]
		self.assertEqual(k, 2)
		reference = gmm.GMM(
			n_components=k, covariance_type=gmm.GMM_COVARIANCE_TYPE, tol=gmm.GMM_TOL, reg_covar=gmm.GMM_REG_COVAR,
			max_iter=gmm.GMM_MAX_ITER, n_init=gmm.GMM_N_INIT, random_state=gmm.GMM_RANDOM_STATE,
			contamination=gmm.GMM_CONTAMINATION,
		).fit(X)
		np.testing.assert_array_equal(model.decision_scores_, reference.decision_scores_)
		self.assertEqual(model.threshold_, reference.threshold_)
		np.testing.assert_array_equal(model.labels_, reference.labels_)
		np.testing.assert_array_equal(model.decision_function(X[:20]), reference.decision_function(X[:20]))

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
		model = _fit_k(rng.normal(size=(300, 5)), 1)
		weights = np.asarray(model.weights_, dtype=np.float64)
		self.assertEqual(len(weights), 1)
		self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)

	def test_converged_true_on_well_conditioned_data(self):
		"""Verifica convergencia do EM em dados sinteticos bem condicionados."""
		rng = np.random.default_rng(117)
		model = _fit_k(rng.normal(size=(500, 5)), 1)
		detector = model.detector_
		self.assertIsNotNone(detector)
		assert detector is not None
		self.assertTrue(bool(detector.converged_))

	def test_bic_aic_are_finite_and_positive(self):
		"""Verifica BIC/AIC finitos e positivos em dados sinteticos bem condicionados."""
		rng = np.random.default_rng(117)
		X_train = rng.normal(size=(500, 5))
		model = _fit_k(X_train, 1)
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
				gmm._persist_model(**_persist_kwargs(model, feature_names=["f1", "f2", "f3", "f4", "f5"]))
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
			self.assertNotIn("n_components_note", meta)
			self.assertEqual(meta["n_components_selected"], 1)
			self.assertEqual(meta["parameters"]["n_components"], 1)
			self.assertEqual(meta["parameters"]["n_components_candidates"], [1, 2, 3])
			self.assertEqual(meta["bic_by_k"], {"1": 6204.0, "2": 6300.0, "3": None})
			self.assertEqual(meta["aic_by_k"], {"1": 6074.0, "2": 6100.0, "3": None})
			self.assertIs(meta["ensemble_eligible"], False)
			self.assertIn("fora da votacao", meta["ensemble_note"])
			block = meta["holdout_diagnostics"]
			self.assertIs(block["enabled"], True)
			self.assertEqual(block["holdout_months"], gmm.TEST_HOLDOUT_MONTHS)
			self.assertIn("painel_train", block["method"])
			self.assertAlmostEqual(block["threshold_train_only"], 8.5)
			self.assertAlmostEqual(block["threshold_test_calibrated"], 9.0)
			self.assertAlmostEqual(block["anomaly_rate_test"], 0.0030)
			self.assertAlmostEqual(block["contamination"], gmm.GMM_CONTAMINATION)
			self.assertEqual(block["n_test"], 400)
			self.assertEqual(block["n_test_scored"], 398)
			self.assertEqual(block["n_components_selected_train_only"], 1)
			self.assertIs(block["threshold_stability_warning"], False)
			# sem chaves duplicadas do bloco holdout nem anomaly_rate_train (tautologica)
			for removed in ("threshold_test_calibrated", "anomaly_rate_test", "n_test_calibrated", "threshold_train_only",
							"threshold_train_model", "anomaly_rate_train", "threshold_delta_abs", "threshold_delta_rel",
							"threshold_stability_warning", "reference_base_column"):
				self.assertNotIn(removed, meta)
			self.assertEqual(meta["excluded_binary_features"], ["tipo_doc_hot", "e_primeiro"])
			self.assertNotIn("in-sample", json.dumps(meta))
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
				gmm._persist_model(
					**_persist_kwargs(
						model,
						holdout=_holdout(threshold_train_only=-0.8, threshold_test_calibrated=-0.5),
						selection=_selection(2),
						bic=float("nan"),
						lower_bound=float("-inf"),
					)
				)
				meta_text = meta_path.read_text(encoding="utf-8")
				self.assertNotIn("NaN", meta_text)
				self.assertNotIn("Infinity", meta_text)
				meta = json.loads(meta_text)
				self.assertIn("multimodalidade", meta["complementarity_note"])
				self.assertIs(meta["ensemble_eligible"], True)
				self.assertEqual(meta["n_components_selected"], 2)
				self.assertIn("participa da votacao", meta["ensemble_note"])
				self.assertIsNone(meta["bic"])
				self.assertIsNone(meta["lower_bound"])
				self.assertAlmostEqual(meta["threshold_degree"], -0.75)
				self.assertAlmostEqual(joblib.load(model_path)["threshold_degree"], -0.75)
				nan_model = _DummyGMM(threshold=float("nan"), decisions=[1.0], weights=[1.0], converged=True, n_iter=2, lower_bound=-1.0)
				with self.assertRaises(ValueError):
					gmm._persist_model(**_persist_kwargs(nan_model))
				with self.assertRaises(KeyError):
					gmm._persist_model(**_persist_kwargs(model, training_meta={"training_rows_total": 1}))

	def _perf_score_1m_points(self):
		"""Opcional: benchmark local do score de 1M pontos com batch == full."""
		rng = np.random.default_rng(117)
		X_train = rng.normal(size=(20_000, 5))
		X_score = rng.normal(size=(1_000_000, 5))
		model = _fit_k(X_train, 1)
		with patch("models._gmm.GMM_SCORE_BATCH_SIZE", 250_000):
			degrees = []
			for start in range(0, len(X_score), gmm.GMM_SCORE_BATCH_SIZE):
				stop = min(start + gmm.GMM_SCORE_BATCH_SIZE, len(X_score))
				degrees.append(model.decision_function(X_score[start:stop]))
		all_scores = np.concatenate(degrees, axis=0)
		full_scores = np.asarray(model.decision_function(X_score), dtype=np.float64)
		self.assertEqual(all_scores.shape[0], 1_000_000)
		self.assertTrue(np.allclose(all_scores, full_scores))


class TestGmmBicSelection(unittest.TestCase):
	def test_unimodal_data_selects_one_component(self):
		"""Verifica que dados de uma unica gaussiana levam BIC a k=1."""
		rng = np.random.default_rng(117)
		X = rng.normal(size=(600, 3))
		with patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (1, 2, 3)):
			selection, _ = gmm._select_n_components_bic(X)
		self.assertEqual(selection["n_components_selected"], 1)
		self.assertEqual(selection["candidates"], [1, 2, 3])
		self.assertEqual(set(selection["bic_by_k"]), {"1", "2", "3"})
		self.assertEqual(min(selection["bic_by_k"], key=lambda k: selection["bic_by_k"][k]), "1")

	def test_bimodal_data_selects_more_than_one_component(self):
		"""Verifica que dados com dois grupos bem separados levam BIC a k >= 2."""
		rng = np.random.default_rng(117)
		X = np.vstack([rng.normal(loc=-8.0, size=(300, 3)), rng.normal(loc=8.0, size=(300, 3))])
		with patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (1, 2, 3)):
			selection, _ = gmm._select_n_components_bic(X)
		self.assertGreaterEqual(selection["n_components_selected"], 2)
		bic = selection["bic_by_k"]
		self.assertLess(bic[str(selection["n_components_selected"])], bic["1"])
		self.assertTrue(all(np.isfinite(v) for v in selection["aic_by_k"].values()))

	def test_uses_same_hyperparameters_and_tie_breaks_on_smaller_k(self):
		"""Verifica parametros repassados ao GaussianMixture e desempate pelo menor k."""
		created: list[dict] = []

		class _FakeMixture:
			def __init__(self, **kwargs):
				created.append(kwargs)
				self.converged_ = True

			def fit(self, X):
				return self

			def bic(self, X):
				return 10.0

			def aic(self, X):
				return 5.0

		with patch("models._gmm.GaussianMixture", _FakeMixture), patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (3, 1, 2)):
			selection, _ = gmm._select_n_components_bic(np.zeros((10, 2)))
		self.assertEqual(selection["n_components_selected"], 1)
		self.assertEqual([c["n_components"] for c in created], [1, 2, 3])
		for kwargs in created:
			self.assertEqual(kwargs["covariance_type"], gmm.GMM_COVARIANCE_TYPE)
			self.assertEqual(kwargs["tol"], float(gmm.GMM_TOL))
			self.assertEqual(kwargs["reg_covar"], float(gmm.GMM_REG_COVAR))
			self.assertEqual(kwargs["max_iter"], int(gmm.GMM_MAX_ITER))
			self.assertEqual(kwargs["n_init"], int(gmm.GMM_N_INIT))
			self.assertEqual(kwargs["random_state"], int(gmm.GMM_RANDOM_STATE))

	def test_skips_candidates_larger_than_sample_and_validates_candidates(self):
		"""Verifica k > n_amostras ignorado (None) e erro para candidatos invalidos."""
		rng = np.random.default_rng(117)
		X = rng.normal(size=(3, 2))
		with patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (1, 5)):
			selection, _ = gmm._select_n_components_bic(X)
		self.assertEqual(selection["n_components_selected"], 1)
		self.assertIsNone(selection["bic_by_k"]["5"])
		self.assertIsNone(selection["aic_by_k"]["5"])
		for bad in ((), (0, 1)):
			with patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", bad):
				with self.assertRaises(ValueError):
					gmm._select_n_components_bic(X)


def _synthetic_panel(n: int, start: str, seed: int) -> pd.DataFrame:
	rng = np.random.default_rng(seed)
	dates = pd.date_range(start, periods=n, freq="D")
	day = dates.day_of_year.to_numpy(dtype=np.float64)
	return pd.DataFrame(
		{
			"id": [f"{start}-{i}" for i in range(n)],
			"emp": ["E1"] * n,
			"no_doc": [f"D{i}" for i in range(n)],
			"tipo_doc": ["AB"] * n,
			"no_conta_5d": rng.choice(["11111", "22222"], n),
			"area_depto": ["ADM"] * n,
			"data_lancto": dates,
			"mont_mi": rng.normal(100.0, 10.0, n),
			"mont_mi_z": rng.normal(0.0, 1.0, n),
			"tipo_doc_hot": rng.integers(0, 2, n),
			"sin_data": np.sin(2 * np.pi * day / 365.0),
			"cos_data": np.cos(2 * np.pi * day / 365.0),
			"dias_ultimo": rng.integers(0, 30, n).astype(np.float64),
			"e_primeiro": rng.integers(0, 2, n),
			"log1p_var_median_3m": rng.normal(0.0, 0.3, n),
		}
	)


class TestGmmHoldoutDiagnostics(unittest.TestCase):
	N_TRAIN = 240
	N_TEST = 90

	def _run_train_pipeline(self, holdout_enabled: bool, train_only: bool = False) -> dict:
		"""main() real (treino + score); com train_only so o treino, sem painel_score (SCORE_PATH inexistente)."""
		train_df = _synthetic_panel(self.N_TRAIN, "2024-01-01", 1)
		test_df = _synthetic_panel(self.N_TEST, "2024-10-01", 2)
		score_df = _synthetic_panel(120, "2025-01-01", 3)
		iqr_pair = pd.DataFrame({"no_conta_5d": ["11111"], "area_depto": ["ADM"], "sign": ["positive"], "avg": [1.0], "median": [1.0]})
		iqr_1d = pd.DataFrame({"no_conta_1d": ["1"], "sign": ["positive"], "avg": [1.0], "median": [1.0]})
		fit_calls: list[np.ndarray] = []
		real_fit = gmm._fit_gmm

		def _spy_fit(X):
			fit_calls.append(np.array(X, copy=True))
			return real_fit(X)

		saved: dict = {}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			score_path, iqr_path = tmp / ("ausente.parquet" if train_only else "painel_score.parquet"), tmp / "dict_iqr.json"
			if not train_only:
				score_df.to_parquet(score_path, index=False)
			iqr_path.write_text("{}", encoding="utf-8")
			with (
				patch("models._gmm.HOLDOUT_DIAGNOSTICS", holdout_enabled),
				patch("models._gmm.GMM_N_COMPONENTS_CANDIDATES", (1, 2)),
				patch("models._gmm.GMM_TRAINING_ROWS_CAP", 0),
				patch("models._gmm._load_panels", return_value=(train_df.copy(), test_df.copy())),
				patch("models._gmm.SCORE_PATH", score_path),
				patch("models._gmm.DICT_IQR_PATH", iqr_path),
				patch("models._gmm._load_iqr_dictionary", return_value=(iqr_pair, iqr_1d)),
				patch("models._gmm._fit_gmm", side_effect=_spy_fit),
				patch("models._gmm._save_outputs", side_effect=lambda df: saved.setdefault("result", df.copy())),
				patch("models._gmm.get_general_logger"),
				patch("models._gmm.get_drift_logger"),
				patch("models._gmm.log_execution_event"),
				patch("models._gmm.log_drift_event") as drift_mock,
				patch("models._gmm.MODEL_ARTIFACTS_DIR", tmp),
				patch("models._gmm.MODEL_PATH", tmp / "gmm.joblib"),
				patch("models._gmm.MODEL_META_PATH", tmp / "gmm_meta.json"),
			):
				gmm.main(train_only=train_only)
			meta = json.loads((tmp / "gmm_meta.json").read_text(encoding="utf-8"))
			payload = joblib.load(tmp / "gmm.joblib")
		return {
			"fit_calls": fit_calls,
			"meta": meta,
			"payload": payload,
			"result": saved.get("result"),
			"drift_extra": drift_mock.call_args.kwargs["extra"] if drift_mock.called else None,
			"train_df": train_df,
			"test_df": test_df,
		}

	def test_enabled_fits_auxiliary_on_train_only_and_final_on_train_plus_test(self):
		"""Auxiliar ajustado so com painel_train (k escolhido por BIC so no painel_train) e modelo final com train+test."""
		run = self._run_train_pipeline(True)
		self.assertEqual(len(run["fit_calls"]), 2)
		final_X, aux_X = run["fit_calls"]
		expected_final, _ = gmm._prepare_scalar_matrix(pd.concat([run["train_df"], run["test_df"]], ignore_index=True))
		expected_aux, _ = gmm._prepare_scalar_matrix(run["train_df"])
		np.testing.assert_array_equal(final_X, expected_final)
		np.testing.assert_array_equal(aux_X, expected_aux)
		meta = run["meta"]
		block = meta["holdout_diagnostics"]
		self.assertIs(block["enabled"], True)
		self.assertEqual(block["n_test"], self.N_TEST)
		self.assertEqual(block["n_test_scored"], self.N_TEST)
		self.assertIn(block["n_components_selected_train_only"], (1, 2))
		for key in ("threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"):
			self.assertIsNotNone(block[key], key)
		self.assertGreaterEqual(block["anomaly_rate_test"], 0.0)
		self.assertLessEqual(block["anomaly_rate_test"], 1.0)
		self.assertNotEqual(block["threshold_train_only"], meta["threshold_degree"])
		self.assertEqual(meta["training_rows_fit_train_only"], self.N_TRAIN)
		self.assertIn(meta["n_components_selected"], (1, 2))
		self.assertEqual(meta["ensemble_eligible"], meta["n_components_selected"] > 1)
		# diagnosticos do treino ficam no meta; o drift e do score (contagens do painel_score)
		self.assertNotIn("threshold_train_only", run["drift_extra"])
		self.assertEqual(run["drift_extra"]["score_rows"], 120)

	def test_disabled_skips_auxiliary_fit_and_writes_null_diagnostics(self):
		"""Verifica HOLDOUT_DIAGNOSTICS=False: um unico ajuste e diagnosticos None no meta; meta sem contagens do score."""
		run = self._run_train_pipeline(False)
		self.assertEqual(len(run["fit_calls"]), 1)
		meta = run["meta"]
		block = meta["holdout_diagnostics"]
		self.assertIs(block["enabled"], False)
		for key in ("threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel", "threshold_stability_warning", "n_test", "n_test_scored", "n_components_selected_train_only"):
			self.assertIsNone(block[key], key)
		for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
			self.assertNotIn(key, meta)
		self.assertNotIn("score", meta["input_files"])

	def test_train_only_does_not_read_score_panel(self):
		"""--train-only: treina sem painel_score, sem saida nem drift do score; meta sem contagens do score."""
		run = self._run_train_pipeline(False, train_only=True)
		self.assertIsNone(run["result"])
		self.assertIsNone(run["drift_extra"])
		self.assertEqual(len(run["fit_calls"]), 1)
		self.assertNotIn("score", run["meta"]["input_files"])
		for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
			self.assertNotIn(key, run["meta"])

	def test_score_is_identical_with_or_without_diagnostics(self):
		"""Verifica que atipico, graus e threshold de decisao nao dependem de HOLDOUT_DIAGNOSTICS."""
		on = self._run_train_pipeline(True)
		off = self._run_train_pipeline(False)
		self.assertEqual(on["meta"]["threshold_degree"], off["meta"]["threshold_degree"])
		self.assertEqual(on["payload"]["threshold_degree"], off["payload"]["threshold_degree"])
		self.assertEqual(on["meta"]["n_components_selected"], off["meta"]["n_components_selected"])
		pd.testing.assert_frame_equal(on["result"].reset_index(drop=True), off["result"].reset_index(drop=True))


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
			gmm._persist_model(**_persist_kwargs(model, holdout=_holdout()))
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
			self.assertEqual(container["score_only_schema_version"], gmm.SCORE_ONLY_SCHEMA_VERSION)
			self.assertAlmostEqual(float(container["global_avg"]), 12.5)
			self.assertAlmostEqual(float(container["global_median"]), 9.75)
			self.assertAlmostEqual(float(container["threshold_degree"]), 8.5)
			self.assertNotIn("reference_base_column", container)
		self.assertEqual(gmm.SCORE_ONLY_SCHEMA_VERSION, 2)
		self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
		self.assertEqual(payload["feature_names"], list(gmm.FEATURE_NAMES))
		self.assertNotIn("scalar_features", payload)
		self.assertNotIn("fill_values", payload)

	def test_validate_score_artifact_checks_real_panel(self):
		"""Score-only valida o painel real: features presentes e com valores finitos; constante gera aviso."""
		df = pd.DataFrame({name: [0.1, 0.2, 0.3] for name in gmm.FEATURE_NAMES})
		payload = {"feature_names": list(gmm.FEATURE_NAMES)}
		gmm._validate_score_artifact(payload, df)
		with self.assertRaises(ValueError):
			gmm._validate_score_artifact({"feature_names": ["mont_mi_z"]}, df)
		with self.assertRaises(ValueError):
			gmm._validate_score_artifact(payload, df.drop(columns=["dias_ultimo"]))
		with self.assertRaises(ValueError):
			gmm._validate_score_artifact(payload, df.assign(mont_mi_z="x"))
		with patch.object(gmm, "_warn_event") as warn:
			gmm._validate_score_artifact(payload, df.assign(cos_data=1.0))
		warn.assert_called_once()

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
		"""main(): treino e depois score; score_only so score; train_only so treino; ambos juntos e erro."""
		calls: list[str] = []
		with patch("models._gmm.train_pipeline", side_effect=lambda: calls.append("train")), patch("models._gmm.score_pipeline", side_effect=lambda: calls.append("score")):
			gmm.main()
			self.assertEqual(calls, ["train", "score"])
			calls.clear()
			gmm.main(score_only=True)
			self.assertEqual(calls, ["score"])
			calls.clear()
			gmm.main(train_only=True)
			self.assertEqual(calls, ["train"])
			with self.assertRaises(ValueError):
				gmm.main(score_only=True, train_only=True)


_RECAL_C0 = 0.05
_RECAL_C1 = 0.2


_HOLDOUT_N_TRAIN = 240
_HOLDOUT_N_TEST = 90
_RECAL_IQR_PAYLOAD = {
	"rows": [{"no_conta_5d": "11111", "area_depto": "ADM", "sign": "positive", "avg": 100.0, "median": 99.0}],
	"rows_no_conta_1d": [
		{"no_conta_1d": "1", "sign": "positive", "avg": 100.0, "median": 99.0},
		{"no_conta_1d": "2", "sign": "positive", "avg": 100.0, "median": 99.0},
	],
}


def _recal_write_inputs(tmp: Path) -> None:
	_synthetic_panel(_HOLDOUT_N_TRAIN, "2024-01-01", 1).to_parquet(tmp / "train.parquet", index=False)
	test = _synthetic_panel(_HOLDOUT_N_TEST, "2024-10-01", 2)
	test["mont_mi_z"] = test["mont_mi_z"] + 3.0
	test.to_parquet(tmp / "test.parquet", index=False)
	score = _synthetic_panel(60, "2025-01-01", 3)
	score.loc[score.index[:5], "mont_mi_z"] = 50.0
	score.to_parquet(tmp / "score.parquet", index=False)
	(tmp / "dict_iqr.json").write_text(json.dumps(_RECAL_IQR_PAYLOAD), encoding="utf-8")


def _recal_run(tmp: Path, contamination: float, **mode) -> str:
	"""main(**mode) real com artefatos em tmp e GMM_CONTAMINATION = contamination; devolve o stdout."""
	null_logger = logging.getLogger("gmm_recalibrate_test")
	null_logger.addHandler(logging.NullHandler())
	null_logger.propagate = False
	buffer = io.StringIO()
	with ExitStack() as stack:
		for target, value in [
			("TRAIN_PATH", tmp / "train.parquet"), ("TEST_PATH", tmp / "test.parquet"), ("SCORE_PATH", tmp / "score.parquet"),
			("DICT_IQR_PATH", tmp / "dict_iqr.json"), ("MODEL_PATH", tmp / "model.joblib"), ("MODEL_META_PATH", tmp / "meta.json"),
			("OUTPUT_CSV_PATH", tmp / "out.csv"), ("OUTPUT_PARQUET_PATH", tmp / "out.parquet"), ("MODEL_ARTIFACTS_DIR", tmp),
			("OUTPUT_DIR", tmp), ("HOLDOUT_DIAGNOSTICS", True), ("GMM_CONTAMINATION", contamination),
		]:
			stack.enter_context(patch.object(gmm, target, value))
		stack.enter_context(patch.object(gmm, "get_general_logger", return_value=null_logger))
		stack.enter_context(patch.object(gmm, "get_drift_logger", return_value=null_logger))
		stack.enter_context(redirect_stdout(buffer))
		gmm.main(**mode)
	return buffer.getvalue()


def _recal_meta(tmp: Path) -> dict:
	return json.loads((tmp / "meta.json").read_text(encoding="utf-8"))


class TestGMMRecalibrate(unittest.TestCase):
	def test_training_persists_reference_that_reproduces_threshold(self):
		"""recalibration no payload: reference['train'] reproduz exatamente o threshold do treino (e o holdout)."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			payload = gmm.joblib.load(tmp / "model.joblib")
			meta = _recal_meta(tmp)
		recalibration = payload["recalibration"]
		self.assertEqual(payload["recalibration_schema_version"], 1)
		self.assertEqual(meta["recalibration_schema_version"], 1)
		self.assertEqual(recalibration["schema_version"], 1)
		self.assertEqual(recalibration["degree_orientation"], "maior = mais atipico")
		self.assertIn("percentile", recalibration["rule"])
		reference = recalibration["reference"]["train"]
		self.assertEqual(reference.dtype, np.float64)
		self.assertEqual(reference.shape[0], _HOLDOUT_N_TRAIN + _HOLDOUT_N_TEST)
		self.assertEqual(gmm._threshold_from_reference(reference, _RECAL_C0), payload["threshold_degree"])
		self.assertEqual(payload["threshold_degree"], meta["threshold_degree"])
		self.assertEqual(payload["contamination"], _RECAL_C0)
		self.assertEqual(meta["contamination"], _RECAL_C0)
		self.assertEqual(recalibration["holdout"]["train"].shape[0], _HOLDOUT_N_TRAIN)
		self.assertEqual(recalibration["holdout"]["test"].shape[0], _HOLDOUT_N_TEST)
		with patch.object(gmm, "GMM_CONTAMINATION", _RECAL_C0):
			rebuilt = gmm._recalibrate_holdout(recalibration["holdout"], meta["holdout_diagnostics"])
		self.assertEqual(rebuilt, meta["holdout_diagnostics"])

	def test_recalibrate_equals_training_from_scratch(self):
		"""treino(c0) + --recalibrate(c1) == treino(c1): mesmo limite, mesmo holdout e mesmo output do score-only."""
		with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
			tmp_a, tmp_b = Path(dir_a), Path(dir_b)
			_recal_write_inputs(tmp_a)
			_recal_write_inputs(tmp_b)
			_recal_run(tmp_a, _RECAL_C0, train_only=True)
			warned = _recal_run(tmp_a, _RECAL_C1, score_only=True)
			self.assertIn("--recalibrate", warned)
			threshold_c0 = _recal_meta(tmp_a)["threshold_degree"]
			printed = _recal_run(tmp_a, _RECAL_C1, recalibrate=True)
			self.assertIn("Recalibracao GMM", printed)
			after = _recal_run(tmp_a, _RECAL_C1, score_only=True)
			self.assertNotIn("AVISO", after)
			out_a = pd.read_parquet(tmp_a / "out.parquet")
			payload_a, meta_a = gmm.joblib.load(tmp_a / "model.joblib"), _recal_meta(tmp_a)
			_recal_run(tmp_b, _RECAL_C1, train_only=True)
			_recal_run(tmp_b, _RECAL_C1, score_only=True)
			out_b = pd.read_parquet(tmp_b / "out.parquet")
			payload_b, meta_b = gmm.joblib.load(tmp_b / "model.joblib"), _recal_meta(tmp_b)
		self.assertNotEqual(threshold_c0, meta_a["threshold_degree"])
		self.assertEqual(payload_a["threshold_degree"], payload_b["threshold_degree"])
		self.assertEqual(meta_a["threshold_degree"], meta_b["threshold_degree"])
		self.assertEqual(payload_a["model"].threshold_, payload_b["model"].threshold_)
		self.assertEqual(meta_a["parameters"]["contamination"], _RECAL_C1)
		self.assertEqual(meta_a["contamination"], _RECAL_C1)
		self.assertEqual(payload_a["contamination"], _RECAL_C1)
		self.assertEqual(meta_a["holdout_diagnostics"], meta_b["holdout_diagnostics"])
		self.assertGreater(len(out_a), 0)
		pd.testing.assert_frame_equal(out_a, out_b)
		history = meta_a["recalibration_history"]
		self.assertEqual(len(history), 1)
		self.assertEqual(history[0]["contamination_anterior"], _RECAL_C0)
		self.assertEqual(history[0]["threshold_anterior"], threshold_c0)
		self.assertEqual(history[0]["contamination_nova"], _RECAL_C1)
		self.assertEqual(history[0]["threshold_novo"], meta_b["threshold_degree"])
		self.assertEqual(meta_a["recalibrated_at"], history[0]["at"])

	def test_recalibrate_does_not_read_panels(self):
		"""--recalibrate sem painel_train/test/score (nem dict_iqr) presentes: so o artefato e lido."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			for name in ["train.parquet", "test.parquet", "score.parquet", "dict_iqr.json"]:
				(tmp / name).unlink()
			with patch.object(gmm, "_read_panel", side_effect=AssertionError("painel lido no --recalibrate")):
				_recal_run(tmp, _RECAL_C1, recalibrate=True)
			self.assertFalse((tmp / "out.parquet").exists())
			self.assertEqual([p.name for p in tmp.iterdir() if p.name.endswith(".tmp")], [])
			meta = _recal_meta(tmp)
		self.assertEqual(meta["parameters"]["contamination"], _RECAL_C1)

	def test_recalibrate_without_recalibration_raises(self):
		"""Artefato sem `recalibration` (ou com outro schema) -> RuntimeError pedindo retreino."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			payload = gmm.joblib.load(tmp / "model.joblib")
			payload["recalibration"]["schema_version"] = 99
			gmm.joblib.dump(payload, tmp / "model.joblib")
			with self.assertRaises(RuntimeError) as ctx:
				_recal_run(tmp, _RECAL_C1, recalibrate=True)
			self.assertIn("Reexecute o treino", str(ctx.exception))
			payload.pop("recalibration")
			gmm.joblib.dump(payload, tmp / "model.joblib")
			with self.assertRaises(RuntimeError):
				_recal_run(tmp, _RECAL_C1, recalibrate=True)

	def test_recalibrate_noop_when_contamination_unchanged(self):
		"""Contamination do config igual a do artefato: nada e regravado."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			before = {name: (tmp / name).read_bytes() for name in ["model.joblib", "meta.json"]}
			printed = _recal_run(tmp, _RECAL_C0, recalibrate=True)
			after = {name: (tmp / name).read_bytes() for name in ["model.joblib", "meta.json"]}
		self.assertIn("nada a recalibrar", printed)
		self.assertEqual(before, after)

	def test_main_rejects_recalibrate_with_other_modes(self):
		for kwargs in ({"recalibrate": True, "score_only": True}, {"recalibrate": True, "train_only": True}):
			with self.assertRaises(ValueError):
				gmm.main(**kwargs)


def _failing_json_dump(obj, fp, **kwargs):
	"""Simula queda no meio da escrita do meta: grava um pedaco do JSON e levanta."""
	fp.write('{"model_type": "X", "thre')
	raise OSError("simulado: processo interrompido durante a escrita do meta")


class TestGmmRound6(unittest.TestCase):
	"""Rodada 6: escrita atomica do artefato (item 21) e treino sem _prepare_reference_keys (item 34)."""

	def _artifact_bytes(self, tmp: Path) -> tuple[bytes, bytes]:
		return (tmp / "model.joblib").read_bytes(), (tmp / "meta.json").read_bytes()

	def test_persist_failure_keeps_previous_artifact_pair(self):
		"""Falha na escrita do meta (ou do payload) durante o retreino nao deixa payload novo com meta antigo/truncado."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			before = self._artifact_bytes(tmp)
			with patch.object(gmm.json, "dump", side_effect=_failing_json_dump):
				with self.assertRaises(OSError):
					_recal_run(tmp, _RECAL_C1, train_only=True)
			self.assertEqual(self._artifact_bytes(tmp), before)
			with patch.object(gmm.joblib, "dump", side_effect=OSError("simulado: disco cheio no payload")):
				with self.assertRaises(OSError):
					_recal_run(tmp, _RECAL_C1, train_only=True)
			self.assertEqual(self._artifact_bytes(tmp), before)
			self.assertEqual(sorted(p.name for p in tmp.iterdir() if p.name.endswith(".tmp")), [])
			meta = json.loads((tmp / "meta.json").read_text(encoding="utf-8"))
			self.assertEqual(float(meta["contamination"]), _RECAL_C0)
			# o par anterior continua pontuando
			_recal_run(tmp, _RECAL_C0, score_only=True)

	def test_training_does_not_prepare_reference_keys(self):
		"""_prepare_reference_keys (sign/no_conta_1d/area_depto) so no score; treino e auxiliar usam o painel lido."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			with patch.object(gmm, "_prepare_reference_keys", wraps=gmm._prepare_reference_keys) as spy:
				_recal_run(tmp, _RECAL_C0, train_only=True)
				self.assertEqual(spy.call_count, 0)
				_recal_run(tmp, _RECAL_C0, score_only=True)
				self.assertEqual(spy.call_count, 1)


if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
