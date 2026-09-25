import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

import analyze_contamination as ac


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

	def set_postfix_str(self, text):
		_ = text


class _DummyPbar(_DummyTqdm):
	pass


def _planted(fraction: float, n: int = 50_000, seed: int = 0) -> np.ndarray:
	"""Corpo N(0, 1) + grupo plantado N(6, 0.7) com a fracao pedida (0 = normal pura)."""
	rng = np.random.default_rng(seed)
	n_out = int(round(n * fraction))
	return np.concatenate([rng.normal(size=n - n_out), rng.normal(6.0, 0.7, size=n_out)])


def _payload(
	reference: dict[str, Any] | None,
	*,
	contamination: float | None = 0.01,
	rule: str = "threshold = quantil (1 - contamination) de reference['train']",
	holdout: dict[str, Any] | None = None,
	schema: Any = 1,
	**extra: Any,
) -> dict[str, Any]:
	"""Payload sintetico no formato do contrato (recalibration schema 1), sem modelo real."""
	payload: dict[str, Any] = {"model": None, "recalibration_schema_version": schema}
	if contamination is not None:
		payload["contamination"] = contamination
	if reference is not None:
		payload["recalibration"] = {
			"schema_version": schema,
			"degree_orientation": "maior = mais atipico",
			"reference": reference,
			"rule": rule,
			"holdout": holdout,
			**extra,
		}
	return payload


class _ArtifactsMixin:
	"""Grava payloads sinteticos (.joblib) e aponta MODEL_PATHS/MODEL_META_PATHS para um diretorio temporario."""

	def _write_artifacts(self, tmp: Path, payloads: dict[str, dict[str, Any]]) -> tuple[dict[str, Path], dict[str, Path]]:
		model_paths: dict[str, Path] = {}
		meta_paths: dict[str, Path] = {}
		for name in ac.MODEL_PATHS:
			model_paths[name] = tmp / f"{name}.joblib"
			meta_paths[name] = tmp / f"{name}_meta.json"
			if name in payloads:
				joblib.dump(payloads[name], model_paths[name])
		return model_paths, meta_paths

	@staticmethod
	def _all_payloads(seed: int = 0) -> dict[str, dict[str, Any]]:
		payloads: dict[str, dict[str, Any]] = {}
		for idx, name in enumerate(ac.MODEL_PATHS):
			ref = _planted(0.01, n=20_000, seed=seed + idx).astype(np.float32)
			payloads[name] = _payload({"train": ref}, contamination=0.01)
		return payloads


class TestReferenceSource(_ArtifactsMixin, unittest.TestCase):
	def test_module_does_not_read_panels_or_rescore(self):
		"""A fonte e so o artefato: paineis, dicionarios IK, matrizes e cache nao existem mais no modulo."""
		for name in (
			"PANEL_TRAIN_PATH",
			"PANEL_TEST_PATH",
			"PANEL_SCORE_PATH",
			"DICT_ACCOUNT_IK_PATH",
			"DICT_UNIT_IK_PATH",
			"_load_fit_panel",
			"_load_or_build_precomputed_matrices",
			"_collect_scores_by_group",
			"_score_group_a",
			"_score_group_b",
			"_save_scores_parquet",
		):
			self.assertFalse(hasattr(ac, name), msg=name)
		self.assertEqual(ac.SOURCE_LABEL, "distribuicao de referencia persistida no treino")

	def test_main_end_to_end_with_synthetic_artifacts_without_panels(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_paths, meta_paths = self._write_artifacts(tmp, self._all_payloads())
			out_dir = tmp / "analyze"
			out_dir.mkdir()
			with (
				patch.dict(ac.MODEL_PATHS, model_paths),
				patch.dict(ac.MODEL_META_PATHS, meta_paths),
				patch.object(ac, "OUTPUT_DIR", out_dir),
				patch.object(ac, "TIMESTAMP", "20260925_120000"),
				patch.object(ac, "tqdm", _DummyTqdm),
				patch.object(ac, "log_execution_event") as log_mock,
			):
				ac.main(logger=object())
			analysis = json.loads((out_dir / "contamination_elbow_analysis_20260925_120000.json").read_text(encoding="utf-8"))
			template = json.loads((out_dir / "contamination_decisions_template_20260925_120000.json").read_text(encoding="utf-8"))
			html = (out_dir / "contamination_elbow_report_20260925_120000.html").read_text(encoding="utf-8")
			self.assertFalse(list(out_dir.glob("scores_raw_*")))
		self.assertEqual(analysis["source"], ac.SOURCE_LABEL)
		self.assertEqual(analysis["recalibration_schema_version"], 1)
		self.assertEqual(set(analysis["models"]), set(ac.MODEL_PATHS))
		for name, block in analysis["models"].items():
			self.assertNotIn("error", block, msg=name)
			self.assertEqual(block["reference_key"], "train")
			self.assertEqual(block["scores_stats"]["n"], 20_000)
			self.assertFalse(block["requires_retrain_if_changed"])
			self.assertIn("--recalibrate", block["apply_with"])
			central = block["candidates"]["central"]
			self.assertFalse(central["fallback_used"], msg=name)
			self.assertAlmostEqual(central["contamination_suggested"], 0.01, delta=0.001, msg=name)
			self.assertEqual(template["decisions"][name]["contamination_new"], central["contamination_suggested"])
		self.assertEqual(template["_metadata"]["analysis_file"], "output/analyze/contamination_elbow_analysis_20260925_120000.json")
		self.assertIn(ac.SOURCE_LABEL, html)
		steps = [c.kwargs["process_step"] for c in log_mock.call_args_list]
		total = 5 + len(ac.MODEL_PATHS)
		self.assertEqual(len(steps), total)
		self.assertTrue(steps[-1].startswith(f"{total}/{total}"))

	def test_main_fails_with_retrain_message_when_artifact_lacks_recalibration(self):
		payloads = self._all_payloads()
		payloads["knn"] = {"model": None, "contamination": 0.01}
		payloads["lof"] = _payload({"train": np.arange(10.0)}, schema=0)
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_paths, meta_paths = self._write_artifacts(tmp, payloads)
			out_dir = tmp / "analyze"
			out_dir.mkdir()
			with (
				patch.dict(ac.MODEL_PATHS, model_paths),
				patch.dict(ac.MODEL_META_PATHS, meta_paths),
				patch.object(ac, "OUTPUT_DIR", out_dir),
				patch.object(ac, "tqdm", _DummyTqdm),
				patch.object(ac, "log_execution_event"),
			):
				with self.assertRaises(ac.RecalibrationMissingError) as ctx:
					ac.main(logger=object())
			self.assertEqual(list(out_dir.iterdir()), [])
		message = str(ctx.exception)
		self.assertIn("knn", message)
		self.assertIn("lof", message)
		self.assertIn("retreine", message)
		self.assertIn("src/models/_knn.py --train-only", message)
		self.assertIsInstance(ctx.exception, RuntimeError)

	def test_validate_inputs_requires_only_model_artifacts(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_paths, _ = self._write_artifacts(tmp, {"ecod": _payload({"train": np.arange(5.0)})})
			with patch.dict(ac.MODEL_PATHS, model_paths):
				ac._validate_inputs(["ecod"])
				with self.assertRaises(FileNotFoundError) as ctx:
					ac._validate_inputs()
		self.assertIn("knn", str(ctx.exception))
		self.assertIn("--train-only", str(ctx.exception))
		self.assertNotIn("ecod:", str(ctx.exception))

	def test_extract_recalibration_errors(self):
		good = _payload({"train": np.arange(5.0)})
		self.assertIs(ac._extract_recalibration("ecod", good), good["recalibration"])
		bad_cases = [
			{"model": None},
			_payload({"train": np.arange(5.0)}, schema=2),
			_payload({"train": np.arange(5.0)}, schema="x"),
			_payload({}),
		]
		for payload in bad_cases:
			with self.assertRaises(ac.RecalibrationMissingError) as ctx:
				ac._extract_recalibration("ecod", payload)
			self.assertIn("retreine", str(ctx.exception))
		# schema so no payload (recalibration sem schema_version) e aceito
		payload = _payload({"train": np.arange(5.0)})
		del payload["recalibration"]["schema_version"]
		ac._extract_recalibration("ecod", payload)

	def test_load_model_payload_legacy_main_symbols_ask_for_retrain(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			path = Path(tmpdir) / "eif.joblib"
			path.write_bytes(b"x")
			with patch.object(ac.joblib, "load", side_effect=AttributeError("Can't get attribute 'EIFTree' on <module '__main__'>")):
				with self.assertRaisesRegex(ac.RecalibrationMissingError, "legado"):
					ac._load_model_payload(path)
			with patch.object(ac.joblib, "load", side_effect=AttributeError("outro")):
				with self.assertRaises(AttributeError):
					ac._load_model_payload(path)
			with patch.object(ac.joblib, "load", return_value=[1, 2]):
				with self.assertRaises(ac.RecalibrationMissingError):
					ac._load_model_payload(path)

	def test_collect_reference_threshold_reproduces_quantile_of_artifact_contamination(self):
		rng = np.random.default_rng(1)
		ref = rng.gamma(2.0, size=5000).astype(np.float32)
		payload = _payload({"train": ref}, contamination=0.02, holdout={"test": rng.normal(size=300).astype(np.float32)})
		with patch.object(ac, "_load_model_meta", return_value=None):
			data = ac._collect_reference("hbos", payload=payload)
		expected = float(np.quantile(ref.astype(np.float64), 0.98))
		self.assertEqual(data["threshold_current"], expected)
		self.assertEqual(data["contamination_artifact"], 0.02)
		self.assertEqual(data["contamination_artifact_source"], "payload.contamination")
		self.assertEqual(data["scores"].dtype, np.float64)
		self.assertEqual(data["reference_keys"], {"train": 5000})
		self.assertEqual(data["holdout_keys"], {"test": 300})
		self.assertIn("quantil (1 - contamination)", data["rule"])
		self.assertIn("recalibration.reference[train]", data["score_source"])
		self.assertEqual(data["score_signal"], "maior = mais atipico")

	def test_artifact_contamination_source_order(self):
		recal = {"contamination": 0.03}
		meta = {"contamination": 0.02, "parameters": {"contamination": 0.04}}
		self.assertEqual(ac._artifact_contamination("ecod", {"contamination": 0.01}, recal, meta), (0.01, "payload.contamination"))
		self.assertEqual(ac._artifact_contamination("ecod", {}, recal, meta), (0.02, "meta.contamination"))
		self.assertEqual(ac._artifact_contamination("ecod", {}, recal, {"parameters": {"contamination": 0.04}}), (0.03, "recalibration.contamination"))
		self.assertEqual(ac._artifact_contamination("ecod", {}, {}, {"parameters": {"contamination": 0.04}}), (0.04, "meta.parameters.contamination"))
		value, source = ac._artifact_contamination("ecod", {"contamination": float("nan")}, {}, None)
		self.assertEqual(value, float(ac.CONTAMINATION_CURRENT["ecod"]))
		self.assertIn("config", source)

	def test_mismatch_between_config_and_artifact_is_flagged(self):
		ref = _planted(0.01, n=20_000)
		current = float(ac.CONTAMINATION_CURRENT["gmm"])
		with patch.object(ac, "_load_model_meta", return_value=None):
			same = ac._collect_reference("gmm", payload=_payload({"train": ref}, contamination=current))
			other = ac._collect_reference("gmm", payload=_payload({"train": ref}, contamination=current / 2))
		block_same = ac._model_analysis_block("gmm", same, ac.compute_elbow_candidates(same["scores"]))
		block_other = ac._model_analysis_block("gmm", other, ac.compute_elbow_candidates(other["scores"]))
		self.assertNotIn("artifact_config_mismatch_note", block_same)
		self.assertIn("--recalibrate", block_other["artifact_config_mismatch_note"])
		self.assertIn("Recalibrar", ac._model_notes_html(block_other))

	def test_collect_references_records_other_errors_per_model(self):
		def _fake(name):
			if name == "ecod":
				raise ValueError("arquivo corrompido")
			return {"scores": np.arange(10.0), "reference_key": "train", "contamination_artifact": 0.01}

		with patch.object(ac, "_collect_reference", side_effect=_fake), patch.object(ac, "log_execution_event"):
			all_scores, errors = ac._collect_references(["ecod", "gmm"], pbar=_DummyPbar(), logger=None, first_stage=2, total_stage_count=7)
		self.assertEqual(set(all_scores), {"gmm"})
		self.assertIn("arquivo corrompido", errors["ecod"])
		analysis = ac._compute_elbow_analysis(all_scores=all_scores, errors=errors, timestamp="t")
		self.assertIn("arquivo corrompido", analysis["models"]["ecod"]["error"])
		self.assertEqual(analysis["models"]["knn"]["error"], "model not processed")


class TestSelectReference(unittest.TestCase):
	def test_single_distribution(self):
		arr, info = ac._select_reference("ecod", {"reference": {"decision_scores": np.arange(4.0)}}, 0.01)
		self.assertEqual(info["reference_key"], "decision_scores")
		self.assertEqual(info["reference_selection"], "unica distribuicao em reference")
		np.testing.assert_array_equal(arr, np.arange(4.0))

	def test_explicit_hint_wins(self):
		recal = {"reference": {"a": np.arange(3.0), "b": np.arange(5.0)}, "primary_reference": "b"}
		arr, info = ac._select_reference("kdeadaptive", recal, 0.01)
		self.assertEqual(info["reference_key"], "b")
		self.assertEqual(arr.size, 5)
		self.assertEqual(info["reference_keys"], {"a": 3, "b": 5})

	@staticmethod
	def _kde_recal(n_holdout_with_model: int, n_holdout_fallback: int = 5) -> dict:
		rng = np.random.default_rng(2)
		holdout = rng.gamma(2.0, size=n_holdout_with_model + n_holdout_fallback)
		holdout[0] = np.nan
		loo = rng.gamma(3.0, size=300)
		return {
			"reference": {"holdout_score_raw": holdout, "loo_score_raw": loo},
			"holdout_is_fallback": np.r_[np.zeros(n_holdout_with_model, dtype=bool), np.ones(n_holdout_fallback, dtype=bool)],
			"loo_is_fallback": np.r_[np.zeros(250, dtype=bool), np.ones(50, dtype=bool)],
			"holdout_final_n_obs": np.ones(n_holdout_with_model + n_holdout_fallback, dtype=np.int64),
		}

	def test_kdeadaptive_uses_holdout_units_with_own_model(self):
		"""threshold do KDE = quantil das unidades com modelo proprio do painel_test (>= min_groups)."""
		n = int(ac.KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS) + 40
		recal = self._kde_recal(n)
		arr, info = ac._select_reference("kdeadaptive", recal, 0.01)
		holdout = recal["reference"]["holdout_score_raw"]
		expected = holdout[:n][np.isfinite(holdout[:n])]
		np.testing.assert_array_equal(arr, expected)
		self.assertIn("holdout_painel_test", info["reference_selection"])
		self.assertEqual(info["reference_keys"], {"holdout_score_raw": n + 5, "loo_score_raw": 300})

	def test_kdeadaptive_falls_back_to_loo_with_few_holdout_units(self):
		recal = self._kde_recal(int(ac.KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS) - 1)
		arr, info = ac._select_reference("kdeadaptive", recal, 0.01)
		np.testing.assert_array_equal(arr, recal["reference"]["loo_score_raw"][:250])
		self.assertIn("loo_in_sample", info["reference_selection"])
		# sem nenhuma unidade com modelo no leave-one-out: todas as finitas
		recal["loo_is_fallback"] = np.ones(300, dtype=bool)
		arr, _ = ac._select_reference("kdeadaptive", recal, 0.01)
		self.assertEqual(arr.size, 300)

	def test_benfordregression_uses_final_degree_when_persisted(self):
		recal = {"reference": {"mad_1d": np.arange(4.0), "mad_2d": np.arange(4.0), "final": np.arange(9.0)}}
		arr, info = ac._select_reference("benfordregression", recal, 0.01)
		self.assertEqual(info["reference_key"], "final")
		self.assertEqual(arr.size, 9)

	def test_benfordregression_rebuilds_final_degree_from_1d_2d(self):
		from models._benfordregression import _combined_degree, _quantile_threshold

		rng = np.random.default_rng(4)
		mad_1d = rng.gamma(2.0, size=400)
		mad_2d = rng.gamma(3.0, size=400)
		recal = {"reference": {"mad_1d": mad_1d.astype(np.float32), "mad_2d": mad_2d.astype(np.float32)}}
		arr, info = ac._select_reference("benfordregression", recal, 0.05)
		m1 = mad_1d.astype(np.float32).astype(np.float64)
		m2 = mad_2d.astype(np.float32).astype(np.float64)
		expected = _combined_degree(m1, m2, _quantile_threshold(m1, 0.05), _quantile_threshold(m2, 0.05))
		np.testing.assert_array_equal(arr, np.asarray(expected, dtype=np.float64))
		self.assertIn("mad_1d", info["reference_key"])
		self.assertIn("threshold_final", info["reference_selection"])

	def test_unknown_multiple_keys_fall_back_to_first(self):
		recal = {"reference": {"x": np.arange(2.0), "y": np.arange(3.0)}}
		arr, info = ac._select_reference("ecod", recal, 0.01)
		self.assertEqual(info["reference_key"], "x")
		self.assertIn("primeira chave", info["reference_selection"])

	def test_non_numeric_reference_asks_for_retrain(self):
		with self.assertRaises(ac.RecalibrationMissingError):
			ac._select_reference("ecod", {"reference": {"x": ["a", "b"]}}, 0.01)
		with self.assertRaises(ac.RecalibrationMissingError):
			ac._select_reference("ecod", {"reference": {"x": None}}, 0.01)


class TestElbow(unittest.TestCase):
	@staticmethod
	def _synthetic_tail_scores() -> np.ndarray:
		rng = np.random.default_rng(7)
		body = rng.normal(0.0, 1.0, 20000)
		tail = rng.normal(9.0, 0.5, 120)
		return np.concatenate([body, tail]).astype(np.float64)

	def test_compute_elbow_candidates_empty_and_nonempty(self):
		empty = ac.compute_elbow_candidates(np.array([], dtype=np.float64))
		self.assertEqual(empty["scores_stats"]["n"], 0)
		self.assertIsNone(empty["candidates"]["central"]["contamination_suggested"])

		nonempty = ac.compute_elbow_candidates(np.array([0.1, 0.2, 0.3, 10.0, 20.0], dtype=np.float64))
		self.assertEqual(nonempty["scores_stats"]["n"], 5)
		for label in ("conservador", "central", "agressivo"):
			self.assertIsNotNone(nonempty["candidates"][label]["contamination_suggested"])

	def test_compute_elbow_candidates_invariant_to_shift_and_scale(self):
		scores = self._synthetic_tail_scores()
		base = ac.compute_elbow_candidates(scores)
		for transformed in (scores + 5.0, scores - 3.0, scores * 40.0 - 100.0):
			other = ac.compute_elbow_candidates(transformed)
			for label in ("conservador", "central", "agressivo"):
				self.assertEqual(
					other["candidates"][label]["contamination_suggested"],
					base["candidates"][label]["contamination_suggested"],
					msg=label,
				)
				self.assertEqual(other["candidates"][label]["fallback_used"], base["candidates"][label]["fallback_used"])
			self.assertAlmostEqual(other["delta_stats"]["noise_log_delta"], base["delta_stats"]["noise_log_delta"], places=6)

	def test_compute_elbow_candidates_detects_synthetic_jump(self):
		scores = self._synthetic_tail_scores()
		out = ac.compute_elbow_candidates(scores)
		central = out["candidates"]["central"]
		self.assertFalse(central["fallback_used"])
		self.assertAlmostEqual(central["contamination_suggested"], 120 / scores.size, delta=0.0001)
		self.assertGreater(central["peak_prominence"], central["threshold_prominence"])
		self.assertEqual(len(out["curve"]["percentiles"]), len(out["curve"]["scores_at_pct"]))

	def test_compute_elbow_candidates_uniform_marks_fallback(self):
		rng = np.random.default_rng(3)
		out = ac.compute_elbow_candidates(rng.uniform(0.0, 1.0, 5000))
		self.assertTrue(out["candidates"]["conservador"]["fallback_used"])
		self.assertIsNotNone(out["candidates"]["conservador"]["contamination_suggested"])

	def test_elbow_pure_normal_has_no_robust_candidate(self):
		for seed in (0, 1):
			out = ac.compute_elbow_candidates(_planted(0.0, n=200_000, seed=seed))
			for label in ("conservador", "central", "agressivo"):
				self.assertTrue(out["candidates"][label]["fallback_used"], msg=(seed, label))
		tpl = ac._build_decisions_template({"models": {"knn": out}}, analysis_file_path="x.json")
		self.assertIsNone(tpl["decisions"]["knn"]["contamination_new"])

	def test_elbow_planted_one_percent(self):
		for seed in (0, 1):
			central = ac.compute_elbow_candidates(_planted(0.01, n=200_000, seed=seed))["candidates"]["central"]
			self.assertFalse(central["fallback_used"])
			# Borda inferior do intervalo do salto: exatamente 1% (antes 0.99%, um passo dentro do grupo).
			self.assertAlmostEqual(central["contamination_suggested"], 0.01, delta=0.00011)

	def test_elbow_planted_zero_point_three_percent(self):
		for seed in (0, 1):
			central = ac.compute_elbow_candidates(_planted(0.003, n=200_000, seed=seed))["candidates"]["central"]
			self.assertFalse(central["fallback_used"])
			self.assertAlmostEqual(central["contamination_suggested"], 0.003, delta=0.00011)

	def test_elbow_threshold_flags_whole_planted_group(self):
		"""elbow_bias.py / elbow_fix2.py: o cotovelo ficava 1 passo (0.01 p.p.) abaixo e o limite
		grau > quantil(1 - c) caia dentro do grupo (0.2% de 200 mil sinalizava 380 de 400)."""
		for frac in (0.002, 0.003, 0.01):
			for seed in (0, 1):
				arr = _planted(frac, n=200_000, seed=seed)
				central = ac.compute_elbow_candidates(arr)["candidates"]["central"]
				self.assertFalse(central["fallback_used"], msg=(frac, seed))
				c = central["contamination_suggested"]
				flagged = int((arr > np.quantile(arr, 1.0 - c)).sum())
				self.assertEqual(flagged, int(round(200_000 * frac)), msg=(frac, seed, c))
				self.assertAlmostEqual(central["elbow_percentile"], 100.0 - frac * 100.0, places=6)

	def test_elbow_heavily_tied_scores_fall_back(self):
		rng = np.random.default_rng(0)
		out = ac.compute_elbow_candidates(np.round(rng.normal(size=100_000), 1))
		self.assertTrue(out["delta_stats"]["degenerate_ties"])
		self.assertTrue(out["candidates"]["central"]["fallback_used"])


class TestOutputs(unittest.TestCase):
	def test_save_analysis_json_uses_timestamp(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			with patch.object(ac, "OUTPUT_DIR", Path(tmpdir)):
				out_path = ac._save_analysis_json({"generated_at": "x", "models": {}}, "20260922_101010")
				loaded = json.loads(out_path.read_text(encoding="utf-8"))
		self.assertEqual(out_path.name, "contamination_elbow_analysis_20260922_101010.json")
		self.assertEqual(loaded["generated_at"], "x")

	def test_build_decisions_template_uses_central_candidate_or_none(self):
		analysis = {
			"models": {
				"isoforest": {"candidates": {"central": {"contamination_suggested": 0.005}}},
				"eif": {"candidates": {"central": {"contamination_suggested": None}}},
				"knn": {"candidates": {"central": {"contamination_suggested": 0.02, "fallback_used": True}}},
			}
		}
		tpl = ac._build_decisions_template(analysis, analysis_file_path="analyze/a.json")
		self.assertEqual(tpl["_metadata"]["analysis_file"], "analyze/a.json")
		self.assertFalse(tpl["_metadata"]["approved"])
		self.assertEqual(set(tpl["decisions"]), set(ac.MODEL_PATHS))
		self.assertEqual(tpl["decisions"]["isoforest"]["candidate_used"], "central")
		self.assertEqual(tpl["decisions"]["isoforest"]["contamination_new"], 0.005)
		self.assertEqual(tpl["decisions"]["eif"]["candidate_used"], "none")
		self.assertIsNone(tpl["decisions"]["eif"]["contamination_new"])
		self.assertIsNone(tpl["decisions"]["knn"]["contamination_new"])
		self.assertTrue(tpl["decisions"]["knn"]["fallback_used"])
		self.assertIn("note", tpl["decisions"]["knn"])
		for name, decision in tpl["decisions"].items():
			self.assertEqual(decision["contamination_current"], float(ac.CONTAMINATION_CURRENT[name]))

	def test_save_decisions_template_writes_file(self):
		analysis = {"models": {"isoforest": {"candidates": {"central": {"contamination_suggested": 0.005}}}}}
		with tempfile.TemporaryDirectory() as tmpdir:
			with patch.object(ac, "OUTPUT_DIR", Path(tmpdir)):
				out_path = ac._save_decisions_template(analysis, "20260314_120000")
				payload = json.loads(out_path.read_text(encoding="utf-8"))
		self.assertEqual(payload["_metadata"]["analysis_file"], "output/analyze/contamination_elbow_analysis_20260314_120000.json")

	def test_generate_html_report_covers_panels_and_errors(self):
		all_scores: dict[str, dict[str, Any]] = {}
		for name in ac.MODEL_PATHS:
			data = {
				"scores": np.array([0.1, 0.2, 0.9], dtype=np.float64),
				"reference_key": "train",
				"reference_keys": {"train": 3},
				"rule": "regra <mock>",
				"contamination_artifact": 0.01,
				"threshold_current": 0.5,
			}
			all_scores[name] = data
		all_scores.pop("knn")
		analysis = ac._compute_elbow_analysis(all_scores=all_scores, errors={"knn": "falha mock"}, timestamp="t")
		with tempfile.TemporaryDirectory() as tmpdir:
			with (
				patch.object(ac, "OUTPUT_DIR", Path(tmpdir)),
				patch.object(ac, "_plot_model_panel", return_value="dummy_b64"),
			):
				out = ac._generate_html_report(analysis, all_scores, timestamp="20260101_000000")
				html = out.read_text(encoding="utf-8")
		self.assertIn("Contamination Calibration", html)
		self.assertIn("falha mock", html)
		self.assertIn("regra &lt;mock&gt;", html)
		self.assertIn(ac.SOURCE_LABEL, html)
		self.assertIn("--recalibrate", html)

	def test_build_top_percentiles_table_no_data(self):
		self.assertIn("No data", ac._build_top_percentiles_table(np.array([], dtype=np.float64)))

	def test_plot_model_panel_handles_empty_and_threshold(self):
		self.assertGreater(len(ac._plot_model_panel("ecod", np.array([], dtype=np.float64), 0.01, model_analysis={})), 10)
		scores = TestElbow._synthetic_tail_scores()
		elbow = ac.compute_elbow_candidates(scores)
		img = ac._plot_model_panel("knn", scores, 0.01, model_analysis=elbow, current_threshold=8.0, curve=elbow["curve"])
		self.assertGreater(len(img), 10)
		self.assertIn("delta_norm_prev", ac._build_top_percentiles_table(scores, top_n=5, curve=elbow["curve"]))

	def test_analysis_json_is_strict_json(self):
		with patch.object(ac, "_load_model_meta", return_value=None):
			data = ac._collect_reference("mcd", payload=_payload({"train": _planted(0.01, n=20_000)}))
		analysis = ac._compute_elbow_analysis(all_scores={"mcd": data}, errors={}, timestamp="t")
		text = json.dumps(analysis, allow_nan=False)
		self.assertIn(ac.SOURCE_LABEL, text)
		self.assertEqual(analysis["models"]["mcd"]["reference_key"], "train")


if __name__ == "__main__":
	unittest.main()
