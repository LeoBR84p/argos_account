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


def _source_info(n_rows: int) -> dict:
	return {
		"source": ac.FIT_DATA_LABEL,
		"source_panels": [
			{"name": "painel_train", "path": "train.parquet", "rows": n_rows, "rows_analyzed": n_rows},
			{"name": "painel_test", "path": "test.parquet", "rows": 0, "rows_analyzed": 0},
		],
		"rows_total": n_rows,
		"rows_analyzed": n_rows,
		"sampling": {"applied": False, "max_rows": 1_000_000, "seed": 67, "units_sampled": 1, "units_total": 1},
	}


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
					"mont_mi_z": [0.1, 0.2],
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
			"aligned": True,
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
				patch.object(acs.ac, "_load_fit_panel", return_value=(score_df, _source_info(len(score_df)))) as load_fit_mock,
				patch.object(acs.ac, "_load_embedding_dict", return_value={"embedding_dim": 2, "category_to_vector": {"OOV": [0, 0], "AUTO": [0, 0]}}) as load_dict_mock,
				patch.object(acs.ac, "_load_or_build_precomputed_matrices", return_value=({}, "cache mocked")),
				patch.object(acs.ac, "_collect_scores", return_value=model_data),
				patch.object(acs, "log_execution_event"),
			):
				acs.main(logger=object(), model_name="isoforest")
			# Mesmos dicionarios IK do treino (nao os do autoencoder).
			self.assertEqual(
				[c.args[0] for c in load_dict_mock.call_args_list],
				[ac.DICT_ACCOUNT_IK_PATH, ac.DICT_UNIT_IK_PATH],
			)

			load_fit_mock.assert_called_once_with()
			self.assertTrue(any(p.name.endswith(".html") for p in tmp.iterdir()))
			self.assertTrue(any(p.name.endswith(".json") for p in tmp.iterdir()))
			self.assertTrue(any(p.name.endswith(".parquet") for p in tmp.iterdir()))
			analysis_path = next(p for p in tmp.iterdir() if p.name.startswith("contamination_elbow_analysis_single_isoforest"))
			analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
			html = next(p for p in tmp.iterdir() if p.name.endswith(".html")).read_text(encoding="utf-8")
		self.assertNotIn("painel_score_path", analysis)
		self.assertEqual([p["name"] for p in analysis["source_panels"]], ["painel_train", "painel_test"])
		self.assertEqual(analysis["source_rows_analyzed"], 2)
		self.assertIn("painel_train", html)

	def test_main_copod_proxy_with_training_size_does_not_fail(self):
		"""COPOD: proxy = decision_scores_ da amostra de ajuste (1000) != linhas analisadas (3); antes -> ValueError no parquet."""
		score_df = ac.pd.DataFrame({"id": ["1", "2", "3"], "no_conta_5d": ["10000"] * 3, "area_depto": ["A", "B", "C"]})
		rng = np.random.default_rng(0)
		payload = {"model": type("M", (), {"decision_scores_": rng.normal(size=1000)})()}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with (
				patch.object(acs, "OUTPUT_DIR", tmp),
				patch.object(acs.ac, "_validate_inputs"),
				patch.object(acs.ac, "_load_fit_panel", return_value=(score_df, _source_info(len(score_df)))),
				patch.object(acs.ac, "_load_embedding_dict", return_value={"embedding_dim": 1, "category_to_vector": {"OOV": [0.0]}}),
				patch.object(acs.ac, "_load_or_build_precomputed_matrices", return_value=({}, "x")),
				patch.object(acs.ac, "_load_model_payload", return_value=payload),
				patch.object(acs.ac, "_load_model_meta", return_value=None),
				patch.object(acs, "log_execution_event"),
			):
				acs.main(logger=object(), model_name="copod")
			names = [p.name for p in tmp.iterdir()]
			self.assertFalse(any(n.endswith(".parquet") for n in names))
			analysis_path = next(p for p in tmp.iterdir() if p.name.startswith("contamination_elbow_analysis_single_copod"))
			info = json.loads(analysis_path.read_text(encoding="utf-8"))["models"]["copod"]
		self.assertFalse(info["included_in_scores_parquet"])
		self.assertEqual(info["n_scores_analyzed"], 1000)
		self.assertTrue(info["copod_proxy"])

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

	def test_build_single_model_analysis_records_fit_source(self):
		model_data = {"scores": np.array([0.2, 0.3, 1.2], dtype=np.float64), "aligned": True}
		info = _source_info(3)
		out = acs._build_single_model_analysis(model_name="knn", model_data=model_data, n_records_scored=3, timestamp="t", source_info=info)
		self.assertEqual(out["source"], ac.FIT_DATA_LABEL)
		self.assertEqual(out["source_panels"], info["source_panels"])
		self.assertEqual(out["sampling"], info["sampling"])
		self.assertNotIn("painel_score_path", out)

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
	# NEW: covering _available_models, _print_model_menu, elbow/template,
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

	def test_build_single_model_analysis_uses_shared_elbow_and_threshold(self):
		rng = np.random.default_rng(0)
		scores = np.concatenate([rng.normal(0, 1, 5000), rng.normal(9.0, 0.3, 40)])
		model_data = {
			"scores": scores,
			"score_source": "mock",
			"score_signal": "mock",
			"threshold_current": 7.5,
			"threshold_current_source": "knn_meta.json:threshold_degree",
		}
		out = acs._build_single_model_analysis(model_name="knn", model_data=model_data, n_records_scored=len(scores), timestamp="t")
		info = out["models"]["knn"]
		self.assertEqual(out["method"], ac.METHOD_NAME)
		self.assertEqual(info["threshold_current"], 7.5)
		self.assertIn("delta_stats", info)
		self.assertIn("fallback_used", info["candidates"]["central"])
		self.assertIsNotNone(model_data.get("curve"))

	def test_build_single_decisions_template_fallback_leaves_new_empty(self):
		analysis = {"models": {"knn": {"candidates": {"central": {"contamination_suggested": 0.02, "fallback_used": True}}}}}
		tpl = acs._build_single_decisions_template(analysis, model_name="knn", analysis_file_name="x.json")
		self.assertEqual(tpl["decisions"]["knn"]["candidate_used"], "none")
		self.assertIsNone(tpl["decisions"]["knn"]["contamination_new"])
		self.assertTrue(tpl["decisions"]["knn"]["fallback_used"])

	def test_dead_fallback_wrapper_removed(self):
		self.assertFalse(hasattr(acs, "_compute_elbow_candidates_with_fallback"))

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
			"source_panels": [{"name": "painel_train", "path": "/fake/painel_train.parquet", "rows": 3, "rows_analyzed": 3}],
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
		self.assertIn("/fake/painel_train.parquet", html)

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
