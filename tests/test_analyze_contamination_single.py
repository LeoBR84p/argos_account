import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

import analyze_contamination as ac
import analyze_contamination_single as acs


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


def _payload(reference, contamination=0.01, schema=1) -> dict:
	"""Payload sintetico com recalibration (schema 1), sem modelo real."""
	return {
		"model": None,
		"contamination": contamination,
		"recalibration_schema_version": schema,
		"recalibration": {
			"schema_version": schema,
			"degree_orientation": "maior = mais atipico",
			"reference": reference,
			"rule": "threshold = quantil (1 - contamination) de reference['train']",
			"holdout": None,
		},
	}


def _tail_scores(seed: int = 0) -> np.ndarray:
	rng = np.random.default_rng(seed)
	return np.concatenate([rng.normal(0, 1, 19_800), rng.normal(6.0, 0.7, 200)])


class TestAnalyzeContaminationSingle(unittest.TestCase):
	def _run_main(self, tmp: Path, model: str, payload: dict | None) -> Path:
		artifact = tmp / f"{model}.joblib"
		if payload is not None:
			joblib.dump(payload, artifact)
		out_dir = tmp / "analyze"
		out_dir.mkdir(exist_ok=True)
		with (
			patch.dict(ac.MODEL_PATHS, {model: artifact}),
			patch.dict(ac.MODEL_META_PATHS, {model: tmp / f"{model}_meta.json"}),
			patch.object(acs, "OUTPUT_DIR", out_dir),
			patch.object(acs.ac, "tqdm", _DummyTqdm),
			patch.object(acs, "log_execution_event"),
		):
			acs.main(logger=object(), model_name=model)
		return out_dir

	def test_main_reads_persisted_reference_without_panels(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			out_dir = self._run_main(tmp, "isoforest", _payload({"train": _tail_scores().astype(np.float32)}))
			names = sorted(p.name for p in out_dir.iterdir())
			analysis_path = next(p for p in out_dir.iterdir() if p.name.startswith("contamination_elbow_analysis_single_isoforest"))
			analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
			template_path = next(p for p in out_dir.iterdir() if p.name.startswith("contamination_decisions_template_single_isoforest"))
			template = json.loads(template_path.read_text(encoding="utf-8"))
			html = next(p for p in out_dir.iterdir() if p.name.endswith(".html")).read_text(encoding="utf-8")
		self.assertEqual(len(names), 3)
		self.assertFalse(any(n.endswith(".parquet") for n in names))
		self.assertEqual(analysis["source"], ac.SOURCE_LABEL)
		self.assertEqual(analysis["analysis_mode"], "single_model")
		self.assertNotIn("prefilter", analysis)
		info = analysis["models"]["isoforest"]
		self.assertEqual(info["reference_key"], "train")
		self.assertEqual(info["scores_stats"]["n"], 20_000)
		self.assertAlmostEqual(info["candidates"]["central"]["contamination_suggested"], 0.01, delta=0.001)
		self.assertEqual(template["decisions"]["isoforest"]["contamination_new"], info["candidates"]["central"]["contamination_suggested"])
		self.assertIn(ac.SOURCE_LABEL, html)

	def test_main_without_recalibration_asks_for_retrain(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with self.assertRaises(ac.RecalibrationMissingError) as ctx:
				self._run_main(tmp, "copod", {"model": None, "contamination": 0.01})
			self.assertEqual(list((tmp / "analyze").iterdir()), [])
		self.assertIn("retreine", str(ctx.exception))
		self.assertIn("copod", str(ctx.exception))

	def test_main_missing_artifact_raises_file_not_found(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			with self.assertRaises(FileNotFoundError):
				self._run_main(Path(tmpdir), "knn", None)

	def test_resolve_model_argument_accepts_name_and_index(self):
		models = ["isoforest", "kdeadaptive", "knn"]
		self.assertEqual(acs._resolve_model_argument("kdeadaptive", models), "kdeadaptive")
		self.assertEqual(acs._resolve_model_argument("2", models), "kdeadaptive")
		self.assertIsNone(acs._resolve_model_argument("999", models))
		self.assertIsNone(acs._resolve_model_argument("", models))
		self.assertIsNone(acs._resolve_model_argument(None, models))

	def test_select_model_uses_prompt_when_cli_missing(self):
		models = ["isoforest", "kdeadaptive", "knn"]
		answers = iter(["abc", "2"])
		selected = acs._select_model(models, raw_model=None, input_fn=lambda _msg: next(answers))
		self.assertEqual(selected, "kdeadaptive")

	def test_available_models_delegates_to_ac(self):
		self.assertEqual(acs._available_models(), ac._ordered_model_names())
		self.assertEqual(acs._available_models()[11], "kdeadaptive")

	def test_print_model_menu_outputs_each_model(self):
		captured: list[str] = []
		with patch("builtins.print", side_effect=lambda *a, **kw: captured.append(str(a[0]) if a else "")):
			acs._print_model_menu(["isoforest", "knn", "lof"])
		full = "\n".join(captured)
		for name in ("isoforest", "knn", "lof"):
			self.assertIn(name, full)

	def test_build_single_model_analysis_uses_shared_block(self):
		with patch.object(ac, "_load_model_meta", return_value=None):
			model_data = ac._collect_reference("knn", payload=_payload({"train": _tail_scores()}, contamination=0.02))
		out = acs._build_single_model_analysis(model_name="knn", model_data=model_data, timestamp="t")
		info = out["models"]["knn"]
		self.assertEqual(out["method"], ac.METHOD_NAME)
		self.assertEqual(out["source"], ac.SOURCE_LABEL)
		self.assertEqual(info["threshold_current"], float(np.quantile(_tail_scores(), 0.98)))
		self.assertEqual(info["contamination_artifact"], 0.02)
		self.assertFalse(info["requires_retrain_if_changed"])
		self.assertIsNotNone(model_data.get("curve"))
		json.dumps(out, allow_nan=False)

	def test_build_single_decisions_template_candidates(self):
		central = {"models": {"kdeadaptive": {"candidates": {"central": {"contamination_suggested": 0.0459}}}}}
		tpl = acs._build_single_decisions_template(central, model_name="kdeadaptive", analysis_file_name="a.json")
		self.assertEqual(tpl["_metadata"]["analysis_file"], "a.json")
		self.assertEqual(tpl["decisions"]["kdeadaptive"]["candidate_used"], "central")
		self.assertEqual(tpl["decisions"]["kdeadaptive"]["contamination_new"], 0.0459)
		self.assertEqual(tpl["decisions"]["kdeadaptive"]["contamination_current"], float(ac.CONTAMINATION_CURRENT["kdeadaptive"]))

		fallback = {"models": {"knn": {"candidates": {"central": {"contamination_suggested": 0.02, "fallback_used": True}}}}}
		tpl = acs._build_single_decisions_template(fallback, model_name="knn", analysis_file_name="x.json")
		self.assertEqual(tpl["decisions"]["knn"]["candidate_used"], "none")
		self.assertIsNone(tpl["decisions"]["knn"]["contamination_new"])
		self.assertIn("note", tpl["decisions"]["knn"])

		none = {"models": {"knn": {"candidates": {"central": {"contamination_suggested": None}}}}}
		tpl = acs._build_single_decisions_template(none, model_name="knn", analysis_file_name="x.json")
		self.assertIsNone(tpl["decisions"]["knn"]["contamination_new"])

	def test_save_single_analysis_and_template_write_files(self):
		analysis = {"models": {"kdeadaptive": {"candidates": {"central": {"contamination_suggested": 0.0459}}}}}
		with tempfile.TemporaryDirectory() as tmpdir:
			with patch.object(acs, "OUTPUT_DIR", Path(tmpdir)):
				analysis_path = acs._save_single_analysis_json(analysis, "kdeadaptive", "20260315_220000")
				template_path = acs._save_single_decisions_template(analysis, "kdeadaptive", "20260315_220000")
				payload = json.loads(template_path.read_text(encoding="utf-8"))
				self.assertTrue(analysis_path.exists())
		self.assertEqual(
			payload["_metadata"]["analysis_file"],
			"output/analyze/contamination_elbow_analysis_single_kdeadaptive_20260315_220000.json",
		)

	def test_generate_single_html_report_writes_html_file(self):
		with patch.object(ac, "_load_model_meta", return_value=None):
			model_data = ac._collect_reference("knn", payload=_payload({"train": np.array([0.1, 0.5, 2.0])}))
		analysis = acs._build_single_model_analysis(model_name="knn", model_data=model_data, timestamp="t")
		with tempfile.TemporaryDirectory() as tmpdir:
			with (
				patch.object(acs, "OUTPUT_DIR", Path(tmpdir)),
				patch.object(ac, "_plot_model_panel", return_value="dummybase64"),
			):
				out_path = acs._generate_single_html_report(analysis, "knn", model_data, "20260101_000000")
				html = out_path.read_text(encoding="utf-8")
		self.assertIn("dummybase64", html)
		self.assertIn("recalibration.reference[train]", html)
		self.assertIn("quantil (1 - contamination)", html)

	def test_parse_args(self):
		with patch("sys.argv", ["prog"]):
			self.assertIsNone(acs._parse_args().model)
		with patch("sys.argv", ["prog", "--model", "kdeadaptive"]):
			self.assertEqual(acs._parse_args().model, "kdeadaptive")


if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
