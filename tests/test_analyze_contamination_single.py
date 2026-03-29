import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

import analyze_contamination as ac
import analyze_contamination_single as acs


class TestAnalyzeContaminationSingle(unittest.TestCase):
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

		score_df = ac._prepare_reference_keys(
			ac.pd.DataFrame(
				{
					"id": ["1", "2"],
					"no_conta_5d": ["10000", "20000"],
					"area_depto": ["ADM", "FIN"],
					"data_lancto": ac.pd.to_datetime(["2026-01-01", "2026-01-02"]),
					"mont_mi_wz": [0.1, 0.2],
					"tipo_doc_hot": [0, 1],
					"sin_data": [0.1, 0.2],
					"cos_data": [0.9, 0.8],
					"dias_ultimo": [1.0, 2.0],
					"e_primeiro": [1, 0],
					"log1p_var_median_3m": [0.1, 0.2],
				}
			)
		)

		model_data = {
			"scores": np.array([0.1, 0.7], dtype=np.float64),
			"score_source": "mock",
			"score_signal": "mock",
		}

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with (
				patch.object(acs, "OUTPUT_DIR", tmp),
				patch.object(acs.ac, "tqdm", _DummyTqdm),
				patch.object(acs, "_available_models", return_value=["isoforest"]),
				patch.object(acs, "_select_model", return_value="isoforest"),
				patch.object(acs.ac, "_validate_inputs"),
				patch.object(acs.ac, "_load_panel", return_value=score_df),
				patch.object(acs.ac, "_prepare_reference_keys", side_effect=lambda x: x),
				patch.object(acs.ac, "_load_embedding_dict", return_value={"embedding_dim": 2, "category_to_vector": {"OOV": [0, 0], "AUTO": [0, 0]}}),
				patch.object(acs.ac, "_load_or_build_precomputed_matrices", return_value=({}, "cache mocked")),
				patch.object(acs.ac, "_collect_scores", return_value=model_data),
				patch.object(acs, "log_execution_event"),
			):
				acs.main(logger=object(), model_name="isoforest")

			self.assertTrue(any(p.name.endswith(".html") for p in tmp.iterdir()))
			self.assertTrue(any(p.name.endswith(".json") for p in tmp.iterdir()))
			self.assertTrue(any(p.name.endswith(".parquet") for p in tmp.iterdir()))

	def test_resolve_model_argument_accepts_name_and_index(self):
		models = ["isoforest", "kdeadaptive", "knn"]
		self.assertEqual(acs._resolve_model_argument("kdeadaptive", models), "kdeadaptive")
		self.assertEqual(acs._resolve_model_argument("2", models), "kdeadaptive")
		self.assertIsNone(acs._resolve_model_argument("999", models))
		self.assertIsNone(acs._resolve_model_argument("", models))

	def test_select_model_uses_prompt_when_cli_missing(self):
		models = ["isoforest", "kdeadaptive", "knn"]
		answers = iter(["abc", "2"])
		selected = acs._select_model(models, raw_model=None, input_fn=lambda _msg: next(answers))
		self.assertEqual(selected, "kdeadaptive")

	def test_build_single_model_analysis_prefilter_disabled(self):
		scores = np.array([0.2, 0.3, 1.2, 5.0], dtype=np.float64)
		model_data = {
			"scores": scores,
			"score_source": "decision_function(painel_score)",
			"score_signal": "normalizado: maior = mais anomalo",
		}
		out = acs._build_single_model_analysis(
			model_name="isoforest",
			model_data=model_data,
			n_records_scored=4,
			timestamp="20260315_220000",
		)
		self.assertEqual(out["selected_model"], "isoforest")
		self.assertFalse(bool(out["prefilter"]["enabled"]))
		self.assertEqual(out["prefilter"]["reason"], "single_model_no_prefilter")
		self.assertIn("isoforest", out["models"])

	def test_build_single_decisions_template_uses_central_candidate(self):
		analysis = {
			"models": {
				"kdeadaptive": {
					"candidates": {
						"central": {
							"contamination_suggested": 0.0459,
						}
					}
				}
			}
		}
		tpl = acs._build_single_decisions_template(
			analysis,
			model_name="kdeadaptive",
			analysis_file_name="analyze/contamination_elbow_analysis_single_kdeadaptive_20260315_220000.json",
		)
		self.assertIn("_metadata", tpl)
		self.assertIn("decisions", tpl)
		self.assertEqual(tpl["decisions"]["kdeadaptive"]["candidate_used"], "central")
		self.assertEqual(tpl["decisions"]["kdeadaptive"]["contamination_new"], 0.0459)

	def test_save_single_analysis_and_template_write_files(self):
		analysis = {
			"models": {
				"kdeadaptive": {
					"candidates": {
						"central": {
							"contamination_suggested": 0.0459,
						}
					}
				}
			}
		}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with patch("analyze_contamination_single.OUTPUT_DIR", tmp):
				analysis_path = acs._save_single_analysis_json(analysis, "kdeadaptive", "20260315_220000")
				self.assertTrue(analysis_path.exists())

				template_path = acs._save_single_decisions_template(analysis, "kdeadaptive", "20260315_220000")
				self.assertTrue(template_path.exists())

				payload = json.loads(template_path.read_text(encoding="utf-8-sig"))
				self.assertIn("decisions", payload)
				self.assertIn("kdeadaptive", payload["decisions"])

# ------------------------------------------------------------------
	# NEW: covering _available_models, _print_model_menu, elbow fallback,
	#      _save_single_scores_parquet, _generate_single_html_report,
	#      and _parse_args.
	# ------------------------------------------------------------------

	def test_available_models_delegates_to_ac(self):
		with patch.object(ac, "_ordered_model_names", return_value=["isoforest", "knn"]) as m:
			result = acs._available_models()
		m.assert_called_once()
		self.assertEqual(result, ["isoforest", "knn"])

	def test_print_model_menu_outputs_header_and_each_model(self):
		models = ["isoforest", "knn", "lof"]
		captured: list[str] = []
		with patch("builtins.print", side_effect=lambda *a, **kw: captured.append(str(a[0]) if a else "")):
			acs._print_model_menu(models)
		full = "\n".join(captured)
		self.assertIn("isoforest", full)
		self.assertIn("knn", full)
		self.assertIn("lof", full)

	def test_compute_elbow_with_fallback_all_candidates_already_filled(self):
		rng = np.random.default_rng(0)
		scores = np.concatenate([rng.normal(0, 1, 500), [20.0, 40.0, 60.0]])
		result = acs._compute_elbow_candidates_with_fallback(np.asarray(scores, dtype=np.float64))
		self.assertIn("candidates", result)
		for label in ("conservador", "central", "agressivo"):
			self.assertIn(label, result["candidates"])
			self.assertIsNotNone(result["candidates"][label]["contamination_suggested"])

	def test_compute_elbow_with_fallback_empty_returns_unchanged(self):
		result = acs._compute_elbow_candidates_with_fallback(np.array([], dtype=np.float64))
		self.assertEqual(result["scores_stats"]["n"], 0)
		self.assertIsNone(result["candidates"]["central"]["contamination_suggested"])

	def test_compute_elbow_with_fallback_fills_none_candidates(self):
		mock_elbow = {
			"candidates": {
				"conservador": {"contamination_suggested": None, "k_mad": 7},
				"central": {"contamination_suggested": 0.01, "k_mad": 5},
				"agressivo": {"contamination_suggested": None, "k_mad": 3},
			},
			"scores_stats": {"n": 100},
			"ratio_stats": {},
		}
		with patch.object(ac, "compute_elbow_candidates", return_value=mock_elbow):
			result = acs._compute_elbow_candidates_with_fallback(np.ones(100, dtype=np.float64))
		cands = result["candidates"]
		self.assertIsNotNone(cands["conservador"]["contamination_suggested"])
		self.assertIsNotNone(cands["agressivo"]["contamination_suggested"])
		self.assertTrue(cands["conservador"].get("fallback_used"))
		self.assertTrue(cands["agressivo"].get("fallback_used"))
		# central was already set — unchanged
		self.assertEqual(cands["central"]["contamination_suggested"], 0.01)

	def test_build_single_decisions_template_none_central(self):
		analysis = {
			"models": {
				"knn": {
					"candidates": {
						"central": {"contamination_suggested": None}
					}
				}
			}
		}
		tpl = acs._build_single_decisions_template(
			analysis,
			model_name="knn",
			analysis_file_name="analyze/contamination_elbow_analysis_single_knn_20260101_000000.json",
		)
		self.assertEqual(tpl["decisions"]["knn"]["candidate_used"], "none")
		self.assertIsNone(tpl["decisions"]["knn"]["contamination_new"])

	def test_save_single_scores_parquet_writes_file_with_score_column(self):
		import pandas as pd
		import pyarrow.parquet as pq_read

		score_df = pd.DataFrame({
			"id": ["1", "2"],
			"no_conta_5d": ["10000", "20000"],
			"area_depto": ["ADM", "FIN"],
		})
		scores = np.array([0.5, 1.5], dtype=np.float64)
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with patch("analyze_contamination_single.OUTPUT_DIR", tmp):
				out_path = acs._save_single_scores_parquet(score_df, "knn", scores, "20260101_000000")
			self.assertTrue(out_path.exists())
			loaded = pq_read.read_table(out_path).to_pandas()
		self.assertIn("score_knn", loaded.columns)
		self.assertEqual(len(loaded), 2)

	def test_generate_single_html_report_writes_html_file(self):
		model_data = {
			"scores": np.array([0.1, 0.5, 2.0], dtype=np.float64),
			"score_source": "decision_function",
			"score_signal": "normalizado",
		}
		analysis = {
			"generated_at": "2026-01-01T12:00:00",
			"painel_score_path": "/fake/painel.parquet",
			"n_records_scored": 3,
			"models": {
				"knn": {
					"contamination_current": 0.0025,
					"score_source": "decision_function",
					"score_signal": "normalizado",
					"candidates": {
						"conservador": {"contamination_suggested": 0.015},
						"central": {"contamination_suggested": 0.02},
						"agressivo": {"contamination_suggested": 0.025},
					},
				}
			},
		}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with (
				patch("analyze_contamination_single.OUTPUT_DIR", tmp),
				patch.object(ac, "_plot_model_panel", return_value="dummybase64"),
				patch.object(ac, "_build_top_percentiles_table", return_value="<table/>"),
			):
				out_path = acs._generate_single_html_report(analysis, "knn", model_data, "20260101_000000")
			self.assertTrue(out_path.exists())
			html = out_path.read_text(encoding="utf-8")
		self.assertIn("knn", html)
		self.assertIn("dummybase64", html)

	def test_parse_args_defaults_model_is_none(self):
		with patch("sys.argv", ["prog"]):
			args = acs._parse_args()
		self.assertIsNone(args.model)

	def test_parse_args_model_set_by_flag(self):
		with patch("sys.argv", ["prog", "--model", "kdeadaptive"]):
			args = acs._parse_args()
		self.assertEqual(args.model, "kdeadaptive")

if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
