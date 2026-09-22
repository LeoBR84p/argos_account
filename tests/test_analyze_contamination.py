import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

import analyze_contamination as ac


class _DummyModel:
	def __init__(self, result):
		self._result = np.asarray(result, dtype=np.float64)

	def decision_function(self, X):
		_ = X
		return self._result


class _DummyScaler:
	def __init__(self):
		self.called = False

	def transform(self, X):
		self.called = True
		return np.zeros_like(X, dtype=np.float64)


class _DummyPbar:
	def __init__(self):
		self.updated = 0
		self.last_postfix = ""

	def update(self, n):
		self.updated += int(n)

	def set_postfix_str(self, text):
		self.last_postfix = str(text)


class TestAnalyzeContamination(unittest.TestCase):
	def test_main_happy_path_with_mocked_pipeline(self):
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

		score_df = ac._prepare_reference_keys(self._build_score_df())
		all_scores = {
			"ecod": {
				"scores": np.array([0.1, 0.2, 0.3], dtype=np.float64),
				"aligned": True,
				"score_source": "mock",
				"score_signal": "mock",
			}
		}
		analysis = {
			"generated_at": "2026-01-01T12:00:00",
			"models": {
				"ecod": {
					"contamination_current": 0.01,
					"candidates": {
						"conservador": {"contamination_suggested": 0.02},
						"central": {"contamination_suggested": 0.03},
						"agressivo": {"contamination_suggested": 0.04},
					},
				}
			},
		}

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with (
				patch.object(ac, "OUTPUT_DIR", tmp),
				patch.object(ac, "tqdm", _DummyTqdm),
				patch.object(ac, "_validate_inputs"),
				patch.object(ac, "_load_panel", return_value=score_df),
				patch.object(ac, "_prepare_reference_keys", side_effect=lambda x: x),
				patch.object(ac, "_load_embedding_dict", return_value={"embedding_dim": 2, "category_to_vector": {"OOV": [0, 0], "AUTO": [0, 0]}}),
				patch.object(ac, "_load_or_build_precomputed_matrices", return_value=({}, "cache mocked")),
				patch.object(ac, "_collect_scores_by_group", return_value=(all_scores, {}, {"enabled": False})),
				patch.object(ac, "_build_scores_frame", return_value=score_df.copy()),
				patch.object(ac, "_save_scores_parquet", return_value=tmp / "scores.parquet"),
				patch.object(ac, "_compute_elbow_analysis", return_value=analysis),
				patch.object(ac, "_save_analysis_json", return_value=tmp / "analysis.json"),
				patch.object(ac, "_save_decisions_template", return_value=tmp / "template.json"),
				patch.object(ac, "_generate_html_report", return_value=tmp / "report.html"),
				patch.object(ac, "log_execution_event"),
			):
				ac.main(logger=object())

	def _build_score_df(self) -> pd.DataFrame:
		return pd.DataFrame(
			{
				"id": ["1", "2", "3"],
				"no_conta_5d": ["10000", "10000", "20000"],
				"area_depto": ["ADM", None, "FIN"],
				"data_lancto": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
				"mont_mi_wz": [0.1, 0.2, 0.3],
				"tipo_doc_hot": [0, 1, 1],
				"sin_data": [0.0, 0.5, 0.8],
				"cos_data": [1.0, 0.9, 0.6],
				"dias_ultimo": [1.0, 2.0, 3.0],
				"e_primeiro": [1, 0, 0],
				"log1p_var_median_3m": [0.1, 0.2, 0.3],
			}
		)

	def _embedding_dict(self) -> dict[str, object]:
		return {
			"embedding_dim": 2,
			"category_to_vector": {
				ac.OOV_TOKEN: [0.0, 0.0],
				ac.AUTO_TOKEN: [0.0, 0.0],
				"10000": [1.0, 0.0],
				"20000": [0.0, 1.0],
				"ADM": [0.5, 0.5],
				"FIN": [0.1, 0.9],
			},
		}

	def test_prepare_reference_keys_normalizes_and_adds_columns(self):
		df = self._build_score_df().drop(columns=["id"])
		out = ac._prepare_reference_keys(df)
		self.assertIn("id", out.columns)
		self.assertIn("no_conta_1d", out.columns)
		self.assertEqual(out.loc[1, "area_depto"], ac.AUTO_TOKEN)
		self.assertEqual(out.loc[0, "no_conta_1d"], "1")

	def test_prepare_scalar_matrix_uses_mont_mi_wz_fallback(self):
		df = self._build_score_df()
		matrix = ac._prepare_scalar_matrix(df)
		self.assertEqual(matrix.shape, (3, 7))
		self.assertEqual(matrix.dtype, np.float32)

	def test_compute_elbow_candidates_empty_and_nonempty(self):
		empty = ac.compute_elbow_candidates(np.array([], dtype=np.float64))
		self.assertEqual(empty["scores_stats"]["n"], 0)
		self.assertIsNone(empty["candidates"]["central"]["contamination_suggested"])

		nonempty = ac.compute_elbow_candidates(np.array([0.1, 0.2, 0.3, 10.0, 20.0], dtype=np.float64))
		self.assertEqual(nonempty["scores_stats"]["n"], 5)
		self.assertIn("central", nonempty["candidates"])
		self.assertIsNotNone(nonempty["candidates"]["conservador"]["contamination_suggested"])
		self.assertIsNotNone(nonempty["candidates"]["central"]["contamination_suggested"])
		self.assertIsNotNone(nonempty["candidates"]["agressivo"]["contamination_suggested"])

	def test_score_group_b_negates_isoforest_and_eif(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		payload = {"model": _DummyModel([1.0, 2.0, 3.0])}
		emb = self._embedding_dict()
		out_if = ac._score_group_b("isoforest", payload, score_df, emb, emb)
		out_eif = ac._score_group_b("eif", payload, score_df, emb, emb)
		self.assertTrue(np.allclose(out_if, np.array([-1.0, -2.0, -3.0], dtype=np.float64)))
		self.assertTrue(np.allclose(out_eif, np.array([-1.0, -2.0, -3.0], dtype=np.float64)))

	def test_score_group_b_lof_uses_scaler_from_payload(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		scaler = _DummyScaler()

		class Model:
			def decision_function(self, X):
				return np.asarray(X[:, 6], dtype=np.float64)

		payload = {"model": Model(), "scaler": scaler}
		emb = self._embedding_dict()
		out = ac._score_group_b("lof", payload, score_df, emb, emb)
		self.assertTrue(scaler.called)
		self.assertTrue(np.allclose(out, np.zeros((len(score_df),), dtype=np.float64)))

	def test_score_group_a_hbos_legacy_active_features_mapping(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		payload = {
			"model": _DummyModel([0.7, 0.8, 0.9]),
			"active_mask": [True, True, True, True],
			"active_features": ["mont_mi_z", "log1p_var_median_3m", "dias_ultimo", "tipo_doc_hot"],
		}
		out = ac._score_group_a("hbos", payload, score_df)
		self.assertTrue(np.allclose(out, np.array([0.7, 0.8, 0.9], dtype=np.float64)))

	def test_score_copod_reads_decision_scores(self):
		payload = {"model": SimpleNamespace(decision_scores_=np.array([0.4, 0.8, 1.2]))}
		out = ac._score_copod(payload)
		self.assertTrue(np.allclose(out, np.array([0.4, 0.8, 1.2], dtype=np.float64)))

	def test_build_scores_frame_excludes_unaligned(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		all_scores = {
			"ecod": {"aligned": True, "scores": np.array([1.0, 2.0, 3.0], dtype=np.float64)},
			"copod": {"aligned": False, "scores": np.array([9.0, 10.0], dtype=np.float64)},
		}
		out = ac._build_scores_frame(score_df, all_scores)
		self.assertIn("score_ecod", out.columns)
		self.assertNotIn("score_copod", out.columns)

	def test_compute_elbow_analysis_marks_copod_option_a(self):
		all_scores = {
			"copod": {
				"scores": np.array([0.2, 0.3, 0.9], dtype=np.float64),
				"aligned": False,
				"score_source": "decision_scores_ do treino (proxy)",
				"score_signal": "normalizado: maior = mais anomalo",
				"copod_proxy": True,
				"copod_proxy_note": "proxy note",
			},
			"ecod": {
				"scores": np.array([0.1, 0.2, 0.3], dtype=np.float64),
				"aligned": True,
				"score_source": "decision_function(painel_score)",
				"score_signal": "normalizado: maior = mais anomalo",
			},
		}
		errors = {name: "not collected" for name in ac.MODEL_PATHS if name not in all_scores}
		analysis = ac._compute_elbow_analysis(
			all_scores=all_scores,
			errors=errors,
			timestamp="20260314_120000",
			n_records_scored=3,
			prefilter_summary={"enabled": True, "candidate_count": 2, "candidate_fraction": 2 / 3},
		)
		copod = analysis["models"]["copod"]
		self.assertTrue(bool(copod["copod_proxy"]))
		self.assertFalse(bool(copod["included_in_scores_parquet"]))
		self.assertIn("candidates", copod)
		self.assertTrue(bool(analysis["prefilter"]["enabled"]))

	def test_save_analysis_json_writes_file(self):
		analysis = {"generated_at": "2026-03-14T12:00:00", "models": {}}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with patch("analyze_contamination.OUTPUT_DIR", tmp):
				out_path = ac._save_analysis_json(analysis, "20260314_120000")
				self.assertTrue(out_path.exists())
				with open(out_path, "r", encoding="utf-8-sig") as fp:
					loaded = json.load(fp)
				self.assertEqual(loaded["generated_at"], analysis["generated_at"])

	def test_build_decisions_template_uses_central_candidate_or_none(self):
		analysis = {
			"models": {
				"isoforest": {
					"candidates": {
						"central": {"contamination_suggested": 0.005}
					}
				},
				"eif": {
					"candidates": {
						"central": {"contamination_suggested": None}
					}
				},
			}
		}

		tpl = ac._build_decisions_template(
			analysis,
			analysis_file_path="analyze/contamination_elbow_analysis.json",
		)
		self.assertIn("_metadata", tpl)
		self.assertIn("decisions", tpl)
		self.assertEqual(tpl["_metadata"]["approved"], False)
		self.assertEqual(
			tpl["_metadata"]["analysis_file"],
			"analyze/contamination_elbow_analysis.json",
		)

		self.assertEqual(tpl["decisions"]["isoforest"]["candidate_used"], "central")
		self.assertEqual(tpl["decisions"]["isoforest"]["contamination_new"], 0.005)

		self.assertEqual(tpl["decisions"]["eif"]["candidate_used"], "none")
		self.assertIsNone(tpl["decisions"]["eif"]["contamination_new"])

	def test_save_decisions_template_writes_file(self):
		analysis = {
			"models": {
				"isoforest": {
					"candidates": {
						"central": {"contamination_suggested": 0.005}
					}
				}
			}
		}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with patch("analyze_contamination.OUTPUT_DIR", tmp):
				out_path = ac._save_decisions_template(analysis, "20260314_120000")
				self.assertTrue(out_path.exists())
				with open(out_path, "r", encoding="utf-8-sig") as fp:
					payload = json.load(fp)
				self.assertIn("_metadata", payload)
				self.assertIn("decisions", payload)
				self.assertEqual(payload["_metadata"]["approved"], False)
				self.assertEqual(
					payload["_metadata"]["analysis_file"],
					"output/analyze/contamination_elbow_analysis_20260314_120000.json",
				)

	def test_load_embedding_dict_accepts_utf8_bom(self):
		payload = {
			"category_to_vector": {
				ac.OOV_TOKEN: [0.0, 0.0],
				"10000": [1.0, 0.0],
			}
		}
		with tempfile.TemporaryDirectory() as tmpdir:
			path = Path(tmpdir) / "dict_bom.json"
			with open(path, "w", encoding="utf-8-sig") as fp:
				json.dump(payload, fp, ensure_ascii=True)

			loaded = ac._load_embedding_dict(path)
			self.assertEqual(loaded["embedding_dim"], 2)
			self.assertIn(ac.AUTO_TOKEN, loaded["category_to_vector"])
			self.assertIn(ac.OOV_TOKEN, loaded["category_to_vector"])

	def test_load_model_payload_retries_legacy_main_symbol_error(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			path = Path(tmpdir) / "model.joblib"
			path.write_bytes(b"dummy")

			with patch.object(
				ac,
				"_register_legacy_main_symbols",
			) as reg_mock, patch.object(ac.joblib, "load") as load_mock:
				load_mock.side_effect = [
					AttributeError("module '__main__' has no attribute 'ExtendedIsolationForest'"),
					{"model": "ok"},
				]

				loaded = ac._load_model_payload(path)

			self.assertEqual(loaded["model"], "ok")
			self.assertEqual(load_mock.call_count, 2)
			reg_mock.assert_called_once()

	def test_load_or_build_precomputed_matrices_cache_miss_then_hit(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			dummy_dict = tmp / "dummy_dict.json"
			dummy_dict.write_text("{}", encoding="utf-8")
			dummy_panel = tmp / "painel_score.parquet"
			dummy_panel.write_bytes(b"0")
			with (
				patch("analyze_contamination.OUTPUT_DIR", tmp),
				patch("analyze_contamination.PANEL_SCORE_PATH", dummy_panel),
				patch("analyze_contamination.DICT_ACCOUNT_AUTOENCODER_PATH", dummy_dict),
				patch("analyze_contamination.DICT_UNIT_AUTOENCODER_PATH", dummy_dict),
			):
				precomputed_1, status_1 = ac._load_or_build_precomputed_matrices(score_df, emb, emb)
				self.assertIn("cache miss", status_1)
				self.assertEqual(precomputed_1["scalar_matrix"].shape[0], len(score_df))
				self.assertEqual(precomputed_1["model_matrix_unscaled"].shape[0], len(score_df))

				cache_files = list(tmp.glob("matrix_cache_*.npz"))
				self.assertTrue(len(cache_files) >= 1)

				precomputed_2, status_2 = ac._load_or_build_precomputed_matrices(score_df, emb, emb)
				self.assertIn("cache hit", status_2)
				self.assertTrue(np.array_equal(precomputed_1["scalar_matrix"], precomputed_2["scalar_matrix"]))

	def test_resolve_parallel_workers_env(self):
		with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PARALLEL_WORKERS": "3"}, clear=False):
			self.assertEqual(ac._resolve_parallel_workers(), 3)

		for raw in ("auto", ""):
			with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PARALLEL_WORKERS": raw}, clear=False):
				self.assertEqual(ac._resolve_parallel_workers(), 1)

		with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PARALLEL_WORKERS": "invalid"}, clear=False):
			self.assertEqual(ac._resolve_parallel_workers(), 1)

	def test_collect_scores_by_group_collects_results_and_errors(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		precomputed = {
			"scalar_matrix": ac._prepare_scalar_matrix(score_df),
			"model_matrix_unscaled": ac._prepare_model_matrix(score_df, emb, emb, robust_scaler=None),
		}
		pbar = _DummyPbar()
		stage_map = {name: idx for idx, name in enumerate(ac._ordered_model_names(), start=5)}

		def fake_collect_scores(model_name, score_df_arg, account_dict_arg, unit_dict_arg, precomputed=None, payload=None):
			_ = score_df_arg, account_dict_arg, unit_dict_arg, precomputed
			self.assertIsNotNone(payload)
			if model_name == "gmm":
				raise RuntimeError("boom")
			return {
				"scores": np.zeros((len(score_df_arg),), dtype=np.float64),
				"aligned": model_name != "copod",
				"score_source": "mock",
				"score_signal": "mock",
			}

		with patch.dict(
			"os.environ",
			{
				"ANALYZE_CONTAMINATION_PARALLEL_WORKERS": "1",
				"ANALYZE_CONTAMINATION_PREFILTER_ENABLED": "0",
			},
			clear=False,
		), patch.object(
			ac,
			"_collect_scores",
			side_effect=fake_collect_scores,
		), patch.object(ac, "_load_model_payload", return_value={"model": object()}), patch.object(
			ac,
			"log_execution_event",
		):
			all_scores, errors, prefilter_summary = ac._collect_scores_by_group(
				score_df,
				emb,
				emb,
				precomputed,
				pbar=cast(Any, pbar),
				logger=object(),
				model_stage_map=stage_map,
			)

		self.assertIn("ecod", all_scores)
		self.assertIn("isoforest", all_scores)
		self.assertIn("copod", all_scores)
		self.assertIn("gmm", errors)
		self.assertEqual(pbar.updated, len(ac.MODEL_PATHS))
		self.assertFalse(bool(prefilter_summary["enabled"]))

	def test_build_prefilter_mask_union_topk(self):
		n_total = 10
		collected = {
			"ecod": {"scores": np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float64)},
			"gmm": {"scores": np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=np.float64)},
		}
		mask, idx = ac._build_prefilter_mask(collected, n_total=n_total, top_fraction=0.2)
		self.assertEqual(mask.shape[0], n_total)
		self.assertTrue(mask.dtype == np.bool_)
		self.assertTrue(len(idx) >= 2)

	def test_expand_candidate_scores_uses_floor_for_non_candidates(self):
		scores = np.array([2.0, 4.0], dtype=np.float64)
		candidate_idx = np.array([1, 3], dtype=np.int64)
		expanded = ac._expand_candidate_scores(scores, n_total=5, candidate_indices=candidate_idx)
		self.assertEqual(expanded.shape[0], 5)
		self.assertEqual(expanded[1], 2.0)
		self.assertEqual(expanded[3], 4.0)
		self.assertTrue(np.all(expanded[[0, 2, 4]] < 2.0))

	# ------------------------------------------------------------------
	# NEW: covering cache-disabled path, prefilter_enabled branches,
	#      resolve_prefilter_top_fraction edge cases, build_prefilter_mask
	#      fallback paths, score_floor_value, and mismatch error.
	# ------------------------------------------------------------------

	def test_load_or_build_precomputed_matrices_cache_disabled(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			dummy_dict = tmp / "dummy_dict.json"
			dummy_dict.write_text("{}", encoding="utf-8")
			dummy_panel = tmp / "painel_score.parquet"
			dummy_panel.write_bytes(b"0")
			with (
				patch("analyze_contamination.OUTPUT_DIR", tmp),
				patch("analyze_contamination.PANEL_SCORE_PATH", dummy_panel),
				patch("analyze_contamination.DICT_ACCOUNT_AUTOENCODER_PATH", dummy_dict),
				patch("analyze_contamination.DICT_UNIT_AUTOENCODER_PATH", dummy_dict),
				patch.dict("os.environ", {"ANALYZE_CONTAMINATION_DISABLE_CACHE": "1"}, clear=False),
			):
				precomputed, status = ac._load_or_build_precomputed_matrices(score_df, emb, emb)
		self.assertIn("cache disabled", status)
		self.assertEqual(precomputed["scalar_matrix"].shape[0], len(score_df))
		# No cache file should have been written
		cache_files = list(tmp.glob("matrix_cache_*.npz")) if tmp.exists() else []
		self.assertEqual(len(cache_files), 0)

	def test_prefilter_enabled_true_string_variants(self):
		for value in ("true", "yes", "on", "1"):
			with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PREFILTER_ENABLED": value}, clear=False):
				self.assertTrue(ac._prefilter_enabled(), msg=f"Expected True for '{value}'")

	def test_prefilter_enabled_false_string_variants(self):
		for value in ("0", "false", "no", "off", ""):
			with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PREFILTER_ENABLED": value}, clear=False):
				self.assertFalse(ac._prefilter_enabled(), msg=f"Expected False for '{value}'")

	def test_resolve_prefilter_top_fraction_clamps_min(self):
		with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION": "0.001"}, clear=False):
			val = ac._resolve_prefilter_top_fraction()
		self.assertEqual(val, 0.01)

	def test_resolve_prefilter_top_fraction_clamps_max(self):
		with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION": "0.99"}, clear=False):
			val = ac._resolve_prefilter_top_fraction()
		self.assertEqual(val, 0.80)

	def test_resolve_prefilter_top_fraction_invalid_uses_default(self):
		with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION": "not_a_float"}, clear=False):
			val = ac._resolve_prefilter_top_fraction()
		self.assertEqual(val, ac.PREFILTER_TOP_FRACTION)

	def test_build_prefilter_mask_no_available_full_models_returns_all_true(self):
		# collected has no PREFILTER_FULL_MODELS keys → fallback to all True
		collected_empty: dict[str, dict] = {"unknown_model": {"scores": np.ones(5)}}
		mask, idx = ac._build_prefilter_mask(collected_empty, n_total=5, top_fraction=0.2)
		self.assertTrue(np.all(mask))
		self.assertEqual(len(idx), 5)

	def test_build_prefilter_mask_scores_shape_mismatch_falls_back_to_all_true(self):
		# score length doesn't match n_total for any full model → empty mask → fallback
		collected = {
			"ecod": {"scores": np.array([1.0, 2.0], dtype=np.float64)},  # len=2, n_total=5
		}
		mask, idx = ac._build_prefilter_mask(collected, n_total=5, top_fraction=0.2)
		self.assertTrue(np.all(mask))
		self.assertEqual(len(idx), 5)

	def test_score_floor_value_empty_scores_returns_sentinel(self):
		result = ac._score_floor_value(np.array([], dtype=np.float64))
		self.assertEqual(result, -1e12)

	def test_score_floor_value_all_nonfinite_returns_sentinel(self):
		result = ac._score_floor_value(np.array([np.inf, -np.inf, np.nan], dtype=np.float64))
		self.assertEqual(result, -1e12)

	def test_score_floor_value_normal_is_below_minimum(self):
		scores = np.array([1.0, 2.0, 3.0], dtype=np.float64)
		result = ac._score_floor_value(scores)
		self.assertLess(result, 1.0)
		# eps = max(1e-6, 1e-12), so result = 1.0 - eps
		self.assertAlmostEqual(result, 1.0 - max(1e-6, 1e-12), places=10)

	def test_expand_candidate_scores_mismatch_raises_value_error(self):
		scores = np.array([1.0, 2.0, 3.0], dtype=np.float64)
		candidate_idx = np.array([0, 1], dtype=np.int64)  # len=2 != len(scores)=3
		with self.assertRaises(ValueError):
			ac._expand_candidate_scores(scores, n_total=5, candidate_indices=candidate_idx)

	def test_resolve_parallel_workers_clamps_to_max_eight(self):
		with patch.dict("os.environ", {"ANALYZE_CONTAMINATION_PARALLEL_WORKERS": "16"}, clear=False):
			val = ac._resolve_parallel_workers()
		self.assertEqual(val, 8)

	def test_collect_scores_by_group_with_prefilter_enabled(self):
		"""Covers the prefilter-enabled branch of _collect_scores_by_group."""
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		precomputed = {
			"scalar_matrix": ac._prepare_scalar_matrix(score_df),
			"model_matrix_unscaled": ac._prepare_model_matrix(score_df, emb, emb, robust_scaler=None),
		}
		pbar = _DummyPbar()
		from typing import cast
		stage_map = {name: idx for idx, name in enumerate(ac._ordered_model_names(), start=5)}

		def fake_collect_scores(model_name, score_df_arg, account_dict_arg, unit_dict_arg, precomputed=None, payload=None):
			return {
				"scores": np.zeros((len(score_df_arg),), dtype=np.float64),
				"aligned": True,
				"score_source": "mock",
				"score_signal": "mock",
			}

		with patch.dict(
			"os.environ",
			{
				"ANALYZE_CONTAMINATION_PARALLEL_WORKERS": "1",
				"ANALYZE_CONTAMINATION_PREFILTER_ENABLED": "1",
				"ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION": "0.50",
			},
			clear=False,
		), patch.object(
			ac, "_collect_scores", side_effect=fake_collect_scores
		), patch.object(
			ac, "_load_model_payload", return_value={"model": object()}
		), patch.object(ac, "log_execution_event"):
			all_scores, errors, prefilter_summary = ac._collect_scores_by_group(
				score_df,
				emb,
				emb,
				precomputed,
				pbar=cast(Any, pbar),
				logger=object(),
				model_stage_map=stage_map,
			)

		self.assertTrue(bool(prefilter_summary["enabled"]))
		# All models should eventually be collected (no errors from mock)
		self.assertGreater(len(all_scores), 0)

	def test_generate_html_report_covers_panels_and_errors(self):
		analysis = {
			"generated_at": "2026-01-01T12:00:00",
			"painel_score_path": "dummy.parquet",
			"n_records_scored": 3,
			"method": "elbow",
			"method_description": "desc",
			"method_limitations": "lim",
			"prefilter": {
				"enabled": True,
				"top_fraction": 0.1,
				"candidate_count": 2,
				"candidate_fraction": 0.2,
				"candidate_mode": "union",
				"reason": "ok",
			},
			"models": {},
		}
		all_scores: dict[str, dict[str, object]] = {}
		for name in ac.MODEL_PATHS:
			analysis["models"][name] = {
				"contamination_current": 0.0025,
				"score_source": "mock",
				"score_signal": "mock",
				"candidates": {
					"conservador": {"contamination_suggested": 0.01},
					"central": {"contamination_suggested": 0.02},
					"agressivo": {"contamination_suggested": 0.03},
				},
			}
			all_scores[name] = {"scores": np.array([0.1, 0.2, 0.9], dtype=np.float64)}
		analysis["models"]["knn"]["error"] = "falha mock"

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with (
				patch.object(ac, "OUTPUT_DIR", tmp),
				patch.object(ac, "_plot_model_panel", return_value="dummy_b64"),
				patch.object(ac, "_build_top_percentiles_table", return_value="<table></table>"),
			):
				out = ac._generate_html_report(analysis, all_scores, timestamp="20260101_000000")
			self.assertTrue(out.exists())
			html = out.read_text(encoding="utf-8")
		self.assertIn("Contamination Calibration", html)
		self.assertIn("falha mock", html)

	def test_score_group_a_invalid_mask_raises(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		payload = {
			"model": _DummyModel([1.0, 2.0, 3.0]),
			"active_mask": [True, False],
			"active_features": ["unknown", "mont_mi_z"],
		}
		with self.assertRaises(ValueError):
			ac._score_group_a("ecod", payload, score_df)

	def test_score_group_b_lof_missing_scaler_raises(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		with self.assertRaises(KeyError):
			ac._score_group_b(
				"lof",
				{"model": _DummyModel([0.1, 0.2, 0.3])},
				ac._prepare_model_matrix(score_df, emb, emb),
				emb,
				emb,
			)

	def test_score_copod_missing_attr_raises(self):
		with self.assertRaises(AttributeError):
			ac._score_copod({"model": object()})

	def test_collect_scores_unknown_model_raises(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		with self.assertRaises(KeyError):
			ac._collect_scores("unknown", score_df, emb, emb)

	def test_build_scores_frame_raises_on_length_mismatch(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		all_scores = {
			"ecod": {"aligned": True, "scores": np.array([1.0], dtype=np.float64)}
		}
		with self.assertRaises(ValueError):
			ac._build_scores_frame(score_df, all_scores)

	def test_build_top_percentiles_table_no_data(self):
		html = ac._build_top_percentiles_table(np.array([], dtype=np.float64))
		self.assertIn("No data", html)

	def test_plot_model_panel_handles_empty_scores(self):
		img = ac._plot_model_panel("ecod", np.array([], dtype=np.float64), 0.01, model_analysis={})
		self.assertTrue(isinstance(img, str))
		self.assertGreater(len(img), 10)

	# ------------------------------------------------------------------
	# Revisao 2026-09-22: polaridade do LOF, elbow invariante a deslocamento,
	# fallback propagado ao template, threshold atual do meta.json, prefilter
	# sem modelos de grupo, ordem deterministica de colunas.
	# ------------------------------------------------------------------

	def test_score_group_b_negates_lof_decision_function(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		payload = {"model": _DummyModel([1.0, 2.0, 3.0]), "scaler": _DummyScaler()}
		out = ac._score_group_b("lof", payload, score_df, emb, emb)
		self.assertTrue(np.allclose(out, np.array([-1.0, -2.0, -3.0], dtype=np.float64)))

	def test_score_group_b_prefers_score_samples_for_isoforest_and_lof(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()

		class ModelWithScoreSamples:
			offset_ = -0.5

			def decision_function(self, X):
				return self.score_samples(X) - self.offset_

			def score_samples(self, X):
				return np.array([-0.4, -0.6, -0.9], dtype=np.float64)

		payload = {"model": ModelWithScoreSamples(), "scaler": _DummyScaler()}
		out_if = ac._score_group_b("isoforest", payload, score_df, emb, emb)
		out_lof = ac._score_group_b("lof", payload, score_df, emb, emb)
		expected = np.array([0.4, 0.6, 0.9], dtype=np.float64)
		self.assertTrue(np.allclose(out_if, expected))
		self.assertTrue(np.allclose(out_lof, expected))
		# EIF continua em -decision_function (o proprio atipico_degree do modulo).
		out_eif = ac._score_group_b("eif", payload, score_df, emb, emb)
		# decision_function = score_samples - offset_ = [0.1, -0.1, -0.4] -> negado.
		self.assertTrue(np.allclose(out_eif, np.array([-0.1, 0.1, 0.4], dtype=np.float64)))

	def _synthetic_tail_scores(self) -> np.ndarray:
		rng = np.random.default_rng(7)
		body = rng.normal(0.0, 1.0, 20000)
		tail = rng.normal(9.0, 0.5, 120)
		return np.concatenate([body, tail]).astype(np.float64)

	def test_compute_elbow_candidates_invariant_to_shift_and_scale(self):
		scores = self._synthetic_tail_scores()
		self.assertLess(float(scores.min()), 0.0)
		self.assertGreater(float(scores.max()), 0.0)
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
			self.assertAlmostEqual(other["delta_stats"]["median"], base["delta_stats"]["median"], places=9)
			self.assertAlmostEqual(other["delta_stats"]["mad"], base["delta_stats"]["mad"], places=9)

	def test_compute_elbow_candidates_detects_synthetic_jump(self):
		scores = self._synthetic_tail_scores()
		out = ac.compute_elbow_candidates(scores)
		central = out["candidates"]["central"]
		self.assertFalse(central["fallback_used"])
		# A suavizacao gaussiana (sigma = 1% da janela) antecipa o salto em poucos centesimos de p.p.;
		# o candidato deve cobrir a cauda sintetica sem ficar longe dela.
		true_fraction = 120 / scores.size
		self.assertGreaterEqual(central["contamination_suggested"], true_fraction)
		self.assertLess(central["contamination_suggested"], true_fraction + 0.005)
		self.assertIn("effective_mad", out["delta_stats"])
		self.assertGreaterEqual(out["delta_stats"]["effective_mad"], out["delta_stats"]["mad"])
		self.assertIn("curve", out)
		self.assertEqual(len(out["curve"]["percentiles"]), len(out["curve"]["scores_at_pct"]))

	def test_compute_elbow_candidates_uniform_marks_fallback(self):
		rng = np.random.default_rng(3)
		scores = rng.uniform(0.0, 1.0, 5000)
		out = ac.compute_elbow_candidates(scores)
		self.assertTrue(out["candidates"]["conservador"]["fallback_used"])
		self.assertIsNotNone(out["candidates"]["conservador"]["contamination_suggested"])

	def test_build_decisions_template_leaves_new_empty_on_fallback(self):
		analysis = {
			"models": {
				"knn": {"candidates": {"central": {"contamination_suggested": 0.02, "fallback_used": True}}},
				"lof": {"candidates": {"central": {"contamination_suggested": 0.03, "fallback_used": False}}},
			}
		}
		tpl = ac._build_decisions_template(analysis, analysis_file_path="x.json")
		self.assertIsNone(tpl["decisions"]["knn"]["contamination_new"])
		self.assertEqual(tpl["decisions"]["knn"]["candidate_used"], "none")
		self.assertTrue(tpl["decisions"]["knn"]["fallback_used"])
		self.assertIn("note", tpl["decisions"]["knn"])
		self.assertEqual(tpl["decisions"]["lof"]["contamination_new"], 0.03)
		self.assertFalse(tpl["decisions"]["lof"]["fallback_used"])

	def test_save_analysis_json_uses_timestamp(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with patch("analyze_contamination.OUTPUT_DIR", tmp):
				out_path = ac._save_analysis_json({"models": {}}, "20260922_101010")
		self.assertEqual(out_path.name, "contamination_elbow_analysis_20260922_101010.json")

	def test_resolve_current_threshold_sources(self):
		meta = {"threshold_degree": 0.75}
		value, source = ac._resolve_current_threshold("ecod", {"model": object()}, meta)
		self.assertEqual(value, 0.75)
		self.assertIn("threshold_degree", source)

		value, source = ac._resolve_current_threshold("kdeadaptive", {}, {"threshold": 3.0})
		self.assertEqual(value, 1.0)

		value, source = ac._resolve_current_threshold("benfordregression", {}, None)
		self.assertEqual(value, 1.0)

		value, source = ac._resolve_current_threshold("knn", {"model": SimpleNamespace(threshold_=2.5)}, None)
		self.assertEqual(value, 2.5)
		self.assertEqual(source, "payload")

		value, source = ac._resolve_current_threshold("isoforest", {"model": SimpleNamespace(offset_=-0.6)}, None)
		self.assertAlmostEqual(value, 0.6)

		value, source = ac._resolve_current_threshold("gmm", {"model": object()}, None)
		self.assertIsNone(value)

	def test_collect_scores_attaches_threshold_from_meta(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		payload = {"model": _DummyModel([0.1, 0.2, 0.3])}
		with patch.object(ac, "_load_model_meta", return_value={"threshold_degree": 0.25}):
			out = ac._collect_scores("ecod", score_df, emb, emb, precomputed=None, payload=payload)
		self.assertEqual(out["threshold_current"], 0.25)
		self.assertIn("threshold_degree", out["threshold_current_source"])

	def test_load_model_meta_missing_returns_none(self):
		with patch.dict(ac.MODEL_META_PATHS, {"ecod": Path("/nonexistent/ecod_meta.json")}):
			self.assertIsNone(ac._load_model_meta("ecod"))

	def test_prefilter_excludes_group_scored_models(self):
		for name in ("kdeadaptive", "benfordregression"):
			self.assertNotIn(name, ac.PREFILTER_CANDIDATE_MODELS)
			self.assertNotIn(name, ac.PREFILTER_FULL_MODELS)

	def test_collect_scores_by_group_prefilter_scores_group_models_on_full_panel(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		emb = self._embedding_dict()
		precomputed = {
			"scalar_matrix": ac._prepare_scalar_matrix(score_df),
			"model_matrix_unscaled": ac._prepare_model_matrix(score_df, emb, emb, robust_scaler=None),
		}
		pbar = _DummyPbar()
		stage_map = {name: idx for idx, name in enumerate(ac._ordered_model_names(), start=5)}
		rows_seen: dict[str, int] = {}

		def fake_collect_scores(model_name, score_df_arg, account_dict_arg, unit_dict_arg, precomputed=None, payload=None):
			rows_seen[model_name] = len(score_df_arg)
			return {
				"scores": np.linspace(0.0, 1.0, len(score_df_arg)),
				"aligned": True,
				"score_source": "mock",
				"score_signal": "mock",
			}

		with patch.dict(
			"os.environ",
			{
				"ANALYZE_CONTAMINATION_PARALLEL_WORKERS": "1",
				"ANALYZE_CONTAMINATION_PREFILTER_ENABLED": "1",
				"ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION": "0.34",
			},
			clear=False,
		), patch.object(ac, "_collect_scores", side_effect=fake_collect_scores), patch.object(
			ac, "_load_model_payload", return_value={"model": object()}
		), patch.object(ac, "log_execution_event"):
			all_scores, errors, summary = ac._collect_scores_by_group(
				score_df, emb, emb, precomputed, pbar=cast(Any, pbar), logger=object(), model_stage_map=stage_map
			)

		self.assertEqual(errors, {})
		self.assertEqual(rows_seen["kdeadaptive"], len(score_df))
		self.assertEqual(rows_seen["benfordregression"], len(score_df))
		self.assertFalse(all_scores["kdeadaptive"].get("prefilter_applied", False))
		if summary["candidate_mode"] == "reduced":
			self.assertLess(rows_seen["lof"], len(score_df))

	def test_build_scores_frame_column_order_follows_model_paths(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
		all_scores = {
			"gmm": {"aligned": True, "scores": arr},
			"isoforest": {"aligned": True, "scores": arr},
			"ecod": {"aligned": True, "scores": arr},
		}
		out = ac._build_scores_frame(score_df, all_scores)
		score_cols = [c for c in out.columns if c.startswith("score_")]
		self.assertEqual(score_cols, ["score_isoforest", "score_ecod", "score_gmm"])

	def test_normalize_category_series_matches_scalar(self):
		values = [" A ", "", "   ", None, np.nan, "b", 12, pd.NA]
		series = pd.Series(values, dtype=object)
		for fill_auto in (True, False):
			expected = [ac._normalize_category(v, fill_auto) for v in values]
			got = ac._normalize_category_series(series, fill_auto).tolist()
			self.assertEqual(got, expected)
		arrow_series = pd.Series(["x", None, " y"], dtype=pd.ArrowDtype(__import__("pyarrow").string()))
		self.assertEqual(ac._normalize_category_series(arrow_series, True).tolist(), ["x", ac.AUTO_TOKEN, "y"])

	def test_score_kdeadaptive_uses_payload_thresholds_and_degree(self):
		score_df = ac._prepare_reference_keys(self._build_score_df())
		captured: dict[str, Any] = {}

		def fake_build_score_groups(df, **kwargs):
			captured.update(kwargs)
			return pd.DataFrame(
				{
					"no_conta_5d": ["10000", "20000"],
					"area_depto": ["ADM", "FIN"],
					"atipico_degree": [2.0, 0.5],
					"score_raw": [4.0, 1.0],
				}
			)

		import types as _types
		fake_module = _types.SimpleNamespace(_build_score_groups=fake_build_score_groups)
		payload = {"kde_models": {}, "global_kde": {}, "threshold": 2.0, "threshold_global": 2.0, "thresholds_by_size": None}
		with patch.dict(sys.modules, {"models._kdeadaptive": cast(Any, fake_module)}):
			out = ac._score_kdeadaptive(payload, score_df)
		self.assertEqual(captured["threshold"], 2.0)
		self.assertEqual(captured["threshold_global"], 2.0)
		self.assertTrue(np.allclose(out, np.array([2.0, 0.0, 0.5])))

	def test_plot_model_panel_accepts_meta_threshold_and_curve(self):
		scores = self._synthetic_tail_scores()
		elbow = ac.compute_elbow_candidates(scores)
		img = ac._plot_model_panel("knn", scores, 0.01, model_analysis=elbow, current_threshold=8.0, curve=elbow["curve"])
		self.assertGreater(len(img), 10)
		table = ac._build_top_percentiles_table(scores, top_n=5, curve=elbow["curve"])
		self.assertIn("delta_norm_prev", table)



if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



