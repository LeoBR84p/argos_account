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
					"output/analyze/contamination_elbow_analysis.json",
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
			with (
				patch("analyze_contamination.OUTPUT_DIR", tmp),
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


if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



