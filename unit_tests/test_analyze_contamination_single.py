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

import analyze_contamination_single as acs


class TestAnalyzeContaminationSingle(unittest.TestCase):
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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
