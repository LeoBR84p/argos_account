import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import os

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import set_contamination as app


class TestApplyContamination(unittest.TestCase):
    def _analysis_payload(self) -> dict:
        return {
            "models": {name: {"ok": True} for name in app.MODEL_TO_CONFIG_KEY},
        }

    def _decisions_payload(self, *, approved: bool = True) -> dict:
        return {
            "_metadata": {
                "analysis_file": "",
                "analyst": "analista_x",
                "decision_date": "2026-03-14",
                "justification": "calibracao revisada",
                "approved": approved,
            },
            "decisions": {
                "isoforest": {
                    "contamination_current": 0.0025,
                    "contamination_new": 0.005,
                    "candidate_used": "central",
                    "justification": "ajuste",
                },
                "eif": {
                    "contamination_current": 0.0025,
                    "justification": "sem novo informado",
                },
            },
        }

    def _config_text(self) -> str:
        lines = [
            'ISOFOR_CONTAMINATION = 0.0025  # keep comment',
            'EIF_CONTAMINATION = 0.0025',
            'LOF_CONTAMINATION = 0.0025',
            'KNN_CONTAMINATION = 0.0025',
            'ECOD_CONTAMINATION = 0.0025',
            'HBOS_CONTAMINATION = 0.0025',
            'COPOD_CONTAMINATION = 0.0025',
            'FABOD_CONTAMINATION = 0.0025',
            'MCD_CONTAMINATION = 0.0025',
            'GMM_CONTAMINATION = 0.0025',
            'KDEADAPTIVE_CONTAMINATION = 0.0025',
            'KDEADAPTIVE_SIZE_BUCKETS_ENABLED = True',
            'KDEADAPTIVE_SIZE_BUCKET_Q1 = 0.3333333333',
            'KDEADAPTIVE_SIZE_BUCKET_Q2 = 0.6666666667',
            'KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS = 20',
            'BENFORDREGRESSION_CONTAMINATION = 0.0025',
        ]
        return "\n".join(lines) + "\n"

    def test_update_config_value_preserves_inline_comment(self):
        txt = 'ISOFOR_CONTAMINATION = 0.0025  # abc\n'
        out = app.update_config_value_in_string(txt, "ISOFOR_CONTAMINATION", 0.005)
        self.assertIn('ISOFOR_CONTAMINATION = 0.005  # abc', out)

    def test_update_config_literal_handles_bool_int_float(self):
        txt = (
            "KDEADAPTIVE_SIZE_BUCKETS_ENABLED = True\n"
            "KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS = 20\n"
            "KDEADAPTIVE_SIZE_BUCKET_Q1 = 0.3333333333\n"
        )
        out = app.update_config_literal_in_string(txt, "KDEADAPTIVE_SIZE_BUCKETS_ENABLED", False)
        out = app.update_config_literal_in_string(out, "KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS", 12)
        out = app.update_config_literal_in_string(out, "KDEADAPTIVE_SIZE_BUCKET_Q1", 0.25)
        self.assertIn("KDEADAPTIVE_SIZE_BUCKETS_ENABLED = False", out)
        self.assertIn("KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS = 12", out)
        self.assertIn("KDEADAPTIVE_SIZE_BUCKET_Q1 = 0.25", out)

    def test_validate_rejects_when_not_approved(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(approved=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            analysis_path = Path(tmpdir) / "analysis.json"
            decisions_path = Path(tmpdir) / "decisions.json"
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            cfg = app._parse_config_values(self._config_text())
            errs = app._validate_all(
                analysis=analysis,
                analysis_file=analysis_path,
                decisions_doc=decisions,
                config_values=cfg,
            )
            self.assertTrue(any("approved" in e for e in errs))

    def test_apply_writes_backup_and_audit_in_audit_dir(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(approved=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.py"
            analysis_path = tmp / "analysis.json"
            decisions_path = tmp / "decisions.json"
            audit_dir = tmp / "audit"

            config_path.write_text(self._config_text(), encoding="utf-8")
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            with patch("set_contamination.CONFIG_PATH", config_path), patch("set_contamination.AUDIT_DIR", audit_dir):
                code = app.apply_contamination(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                )

            self.assertEqual(code, 0)
            self.assertIn("ISOFOR_CONTAMINATION = 0.005", config_path.read_text(encoding="utf-8"))
            backups = list(audit_dir.glob("config.py.bak_*"))
            self.assertEqual(len(backups), 1)
            audits = list(audit_dir.glob("audit_*.json"))
            self.assertEqual(len(audits), 1)

    def test_apply_real_writes_backup_audit_and_changes(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(approved=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.py"
            analysis_path = tmp / "analysis.json"
            decisions_path = tmp / "decisions.json"
            audit_dir = tmp / "audit"

            config_path.write_text(self._config_text(), encoding="utf-8")
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            with patch("set_contamination.CONFIG_PATH", config_path), patch("set_contamination.AUDIT_DIR", audit_dir):
                code = app.apply_contamination(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                )

            self.assertEqual(code, 0)
            content = config_path.read_text(encoding="utf-8")
            self.assertIn("ISOFOR_CONTAMINATION = 0.005  # keep comment", content)
            self.assertIn("EIF_CONTAMINATION = 0.0025", content)

            backups = list(audit_dir.glob("config.py.bak_*"))
            self.assertEqual(len(backups), 1)

            audits = list(audit_dir.glob("audit_*.json"))
            self.assertEqual(len(audits), 1)
            audit_payload = json.loads(audits[0].read_text(encoding="utf-8-sig"))

            self.assertTrue(any(x["model"] == "isoforest" for x in audit_payload["changes_applied"]))
            self.assertTrue(any(x["model"] == "eif" for x in audit_payload["changes_omitted"]))
            self.assertTrue(any(x["model"] == "lof" for x in audit_payload["changes_omitted"]))
            self.assertEqual(audit_payload["models_to_recalibrate"], ["isoforest"])
            self.assertNotIn("models_to_retrain", audit_payload)
            self.assertEqual(audit_payload["audit_schema_version"], 3)
            self.assertIn("--recalibrate", audit_payload["recalibrate_note"])
            self.assertIn("execution_context", audit_payload)
            self.assertIn("decisions_snapshot", audit_payload)
            self.assertEqual(audit_payload["decisions_snapshot"], decisions)
            self.assertEqual(audit_payload["execution_context"]["script_version"], app.__version__)
            self.assertTrue(bool(audit_payload["execution_context"]["hostname"]))
            self.assertTrue(bool(audit_payload["execution_context"]["user"]))
            self.assertEqual(audit_payload["execution_context"]["cwd"], os.getcwd())
            self.assertTrue(bool(audit_payload["execution_context"]["python_version"]))

    def test_apply_supports_kdeadaptive_optional_size_bucket_updates(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(approved=True)
        decisions["decisions"]["kdeadaptive"] = {
            "contamination_current": 0.0025,
            "contamination_new": 0.0025,
            "size_buckets_enabled_new": False,
            "size_bucket_q1_new": 0.25,
            "size_bucket_q2_new": 0.75,
            "size_bucket_min_groups_new": 12,
            "candidate_used": "none",
            "justification": "ajuste de buckets por tamanho",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.py"
            analysis_path = tmp / "analysis.json"
            decisions_path = tmp / "decisions.json"
            audit_dir = tmp / "audit"

            config_path.write_text(self._config_text(), encoding="utf-8")
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            with patch("set_contamination.CONFIG_PATH", config_path), patch("set_contamination.AUDIT_DIR", audit_dir):
                code = app.apply_contamination(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                )

            self.assertEqual(code, 0)
            content = config_path.read_text(encoding="utf-8")
            self.assertIn("KDEADAPTIVE_SIZE_BUCKETS_ENABLED = False", content)
            self.assertIn("KDEADAPTIVE_SIZE_BUCKET_Q1 = 0.25", content)
            self.assertIn("KDEADAPTIVE_SIZE_BUCKET_Q2 = 0.75", content)
            self.assertIn("KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS = 12", content)

            audits = list(audit_dir.glob("audit_*.json"))
            self.assertEqual(len(audits), 1)
            audit_payload = json.loads(audits[0].read_text(encoding="utf-8-sig"))
            kde_row = [x for x in audit_payload["changes_applied"] if x["model"] == "kdeadaptive"]
            self.assertEqual(len(kde_row), 1)
            self.assertIn("extra_updates", kde_row[0])
            self.assertEqual(kde_row[0]["extra_updates"]["KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS"], 12)
            self.assertIn("kdeadaptive", audit_payload["models_to_recalibrate"])

    def test_rejects_when_contamination_current_mismatch(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(approved=True)
        decisions["decisions"]["isoforest"]["contamination_current"] = 0.004

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.py"
            analysis_path = tmp / "analysis.json"
            decisions_path = tmp / "decisions.json"
            audit_dir = tmp / "audit"

            config_path.write_text(self._config_text(), encoding="utf-8")
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            with patch("set_contamination.CONFIG_PATH", config_path), patch("set_contamination.AUDIT_DIR", audit_dir):
                code = app.apply_contamination(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                )

            self.assertEqual(code, 1)
            self.assertEqual(config_path.read_text(encoding="utf-8"), self._config_text())
            self.assertEqual(list(tmp.glob("config.py.bak_*")), [])
            self.assertFalse(audit_dir.exists())

    def test_write_config_atomically_cleans_temp_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            target = tmp / "config.py"
            target.write_text("A=1\n", encoding="utf-8")

            before = {p.name for p in tmp.iterdir()}
            with patch("pathlib.Path.replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    app._write_config_atomically(target, "A=2\n")

            after = {p.name for p in tmp.iterdir()}
            self.assertEqual(before, after)
            self.assertEqual(target.read_text(encoding="utf-8"), "A=1\n")



class TestLoadJsonContamination(unittest.TestCase):
	def test_raises_when_json_root_is_list(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			p = Path(tmpdir) / "bad.json"
			p.write_text("[1, 2, 3]", encoding="utf-8")
			with self.assertRaises(ValueError):
				app._load_json(p)



class TestResolveAnalysisPath(unittest.TestCase):
	def test_absolute_path_returned_as_is(self):
		# Use a path that is truly absolute on the current OS
		p = Path.cwd() / "some_absolute_path.json"
		result = app._resolve_analysis_path_from_metadata(str(p))
		self.assertEqual(result, p)

	def test_relative_path_not_found_returns_first_candidate(self):
		result = app._resolve_analysis_path_from_metadata("nonexistent_file.json")
		self.assertIsInstance(result, Path)

	def test_relative_path_found_returns_existing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			p = Path(tmpdir) / "exists.json"
			p.write_text("{}", encoding="utf-8")
			with patch.object(app, "PROJ_DIR", Path(tmpdir)):
				result = app._resolve_analysis_path_from_metadata("exists.json")
		self.assertEqual(result, Path(tmpdir) / "exists.json")



class TestParseConfigValuesContamination(unittest.TestCase):
	def test_raises_when_key_missing(self):
		with self.assertRaises(ValueError):
			app._parse_config_values("WRONG_KEY = 0.01\n")



class TestUpdateConfigValueInString(unittest.TestCase):
	def test_raises_when_key_not_found(self):
		with self.assertRaises(ValueError):
			app.update_config_value_in_string("OTHER_KEY = 0.01\n", "MISSING_KEY", 0.05)

	def test_raises_when_key_duplicated(self):
		txt = "MY_KEY = 0.01\nMY_KEY = 0.02\n"
		with self.assertRaises(ValueError):
			app.update_config_value_in_string(txt, "MY_KEY", 0.05)



class TestUpdateConfigLiteralInString(unittest.TestCase):
	def test_raises_when_key_not_found(self):
		with self.assertRaises(ValueError):
			app.update_config_literal_in_string("OTHER_KEY = 1\n", "MISSING_KEY", True)

	def test_raises_when_key_duplicated(self):
		txt = "MY_FLAG = True\nMY_FLAG = False\n"
		with self.assertRaises(ValueError):
			app.update_config_literal_in_string(txt, "MY_FLAG", True)



class TestValidateAllMissingMetadata(unittest.TestCase):
	def _config_values(self):
		return {v: 0.0025 for v in app.MODEL_TO_CONFIG_KEY.values()}

	def test_missing_metadata_type(self):
		decisions = {"_metadata": "not_a_dict", "decisions": {}}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("_metadata" in e for e in errs))

	def test_decisions_not_dict_returns_error(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": "not_a_dict",
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("decisions must be an object" in e for e in errs))

	def test_unknown_model_in_decisions(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"unknownmodel": {"contamination_current": 0.0025, "justification": "ok"}},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("unknown model" in e for e in errs))

	def test_decision_not_dict_reports_error(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"isoforest": "not_a_dict"},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("must be an object" in e for e in errs))

	def test_analysis_models_not_dict(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {},
		}
		errs = app._validate_all(
			analysis={"models": "not_a_dict"},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("analysis.models must be an object" in e for e in errs))

	def test_contamination_current_not_numeric(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"isoforest": {"contamination_current": "bad", "justification": "ok"}},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("must be a finite number" in e for e in errs))

	def test_contamination_new_out_of_range(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"isoforest": {"contamination_current": 0.0025, "contamination_new": 0.5, "justification": "ok"}},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("0.10" in e for e in errs))

	def test_kdeadaptive_invalid_q1(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"kdeadaptive": {
				"contamination_current": 0.0025,
				"justification": "ok",
				"size_bucket_q1_new": 0.01,  # too low
			}},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("size_bucket_q1" in e for e in errs))

	def test_kdeadaptive_q2_less_than_q1(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"kdeadaptive": {
				"contamination_current": 0.0025,
				"justification": "ok",
				"size_bucket_q1_new": 0.6,
				"size_bucket_q2_new": 0.5,  # q2 <= q1
			}},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("greater than" in e for e in errs))

	def test_kdeadaptive_min_groups_less_than_one(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"kdeadaptive": {
				"contamination_current": 0.0025,
				"justification": "ok",
				"size_bucket_min_groups_new": 0,  # < 1
			}},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("min_groups" in e for e in errs))

	def test_kdeadaptive_enabled_not_bool(self):
		decisions = {
			"_metadata": {"analyst": "a", "justification": "j", "approved": True, "analysis_file": "x.json"},
			"decisions": {"kdeadaptive": {
				"contamination_current": 0.0025,
				"justification": "ok",
				"size_buckets_enabled_new": 1,  # not bool
			}},
		}
		errs = app._validate_all(
			analysis={"models": {}},
			analysis_file=None,
			decisions_doc=decisions,
			config_values=self._config_values(),
		)
		self.assertTrue(any("boolean" in e for e in errs))



class TestApplyContaminationErrors(unittest.TestCase):
	def test_returns_1_when_decisions_missing(self):
		code = app.apply_contamination(
			analysis_file=None,
			decisions_file=Path("/nonexistent/decisions.json"),
		)
		self.assertEqual(code, 1)


class TestInteractiveAndMainFlows(unittest.TestCase):
	def test_prompt_yes_no_defaults(self):
		with patch("builtins.input", return_value=""):
			self.assertTrue(app._prompt_yes_no("ok", default=True))
		with patch("builtins.input", return_value=""):
			self.assertFalse(app._prompt_yes_no("ok", default=False))

	def test_choose_file_by_index(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			p1 = Path(tmpdir) / "a.json"
			p2 = Path(tmpdir) / "b.json"
			p1.write_text("{}", encoding="utf-8")
			p2.write_text("{}", encoding="utf-8")
			with patch("builtins.input", side_effect=["2"]):
				chosen = app._choose_file("x", [p1, p2])
		self.assertEqual(chosen, p2)

	def test_run_interactive_without_decisions_returns_1(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			(tmp / "analyze").mkdir()
			with patch.object(app, "ANALYSIS_DIR", tmp / "analyze"), patch.object(app, "PROJ_DIR", tmp):
				code = app._run_interactive()
		self.assertEqual(code, 1)

	def test_run_interactive_cancelled_returns_1(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			analysis = tmp / "analyze" / "contamination_elbow_analysis_20260922_101010.json"
			dec = tmp / "analyze" / "contamination_decisions_template_20260922_101010.json"
			analysis.parent.mkdir()
			analysis.write_text("{}", encoding="utf-8")
			dec.write_text("{}", encoding="utf-8")
			with (
				patch.object(app, "ANALYSIS_DIR", analysis.parent),
				patch.object(app, "PROJ_DIR", tmp),
				patch.object(app, "_choose_file", side_effect=[analysis, dec]),
				patch.object(app, "_prompt_yes_no", return_value=False),
			):
				code = app._run_interactive()
		self.assertEqual(code, 1)

	def test_main_returns_code_and_logs(self):
		# sys.argv precisa ser neutro: o argparse de _run_cli lia os argumentos do proprio pytest.
		with (
			patch("sys.argv", ["set_contamination.py"]),
			patch.object(app, "_run_interactive", return_value=0),
			patch.object(app, "log_execution_event") as m,
		):
			code = app.main()
		self.assertEqual(code, 0)
		m.assert_called_once()

	def test_returns_1_when_config_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			decisions_path = Path(tmpdir) / "decisions.json"
			decisions_path.write_text("{\"_metadata\": {}, \"decisions\": {}}", encoding="utf-8")
			with patch("set_contamination.CONFIG_PATH", Path("/nonexistent/config.py")):
				code = app.apply_contamination(
					analysis_file=None,
					decisions_file=decisions_path,
				)
		self.assertEqual(code, 1)

	def test_returns_1_when_analysis_set_but_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			decisions_path = Path(tmpdir) / "decisions.json"
			config_path = Path(tmpdir) / "config.py"
			config_path.write_text("ISOFOR_CONTAMINATION = 0.0025\n", encoding="utf-8")
			decisions_path.write_text("{\"_metadata\": {}, \"decisions\": {}}", encoding="utf-8")
			with patch("set_contamination.CONFIG_PATH", config_path):
				code = app.apply_contamination(
					analysis_file=Path("/nonexistent/analysis.json"),
					decisions_file=decisions_path,
				)
		self.assertEqual(code, 1)



class TestPrintSummaryContamination(unittest.TestCase):
	def test_print_summary_all_empty(self):
		buf = io.StringIO()
		with redirect_stdout(buf):
			app._print_summary(
				changes_applied=[],
				changes_skipped=[],
				changes_omitted=[],
				backup_path=None,
				audit_path=None,
			)
		out = buf.getvalue()
		self.assertIn("APPLY CONTAMINATION SUMMARY", out)
		self.assertEqual(out.count("(none)"), 3)
		self.assertNotIn("Backup:", out)

	def test_print_summary_with_values(self):
		buf = io.StringIO()
		with redirect_stdout(buf):
			app._print_summary(
				changes_applied=[{"model": "isoforest", "config_key": "ISOFOR_CONTAMINATION", "before": 0.0025, "after": 0.005}],
				changes_skipped=["ecod"],
				changes_omitted=[{"model": "lof", "reason": "model_omitted_from_decisions"}],
				backup_path=Path("/tmp/backup"),
				audit_path=Path("/tmp/audit"),
			)
		out = buf.getvalue()
		self.assertIn("isoforest: ISOFOR_CONTAMINATION 0.002500 -> 0.005000", out)
		self.assertIn("  ecod", out)
		self.assertIn("lof: model_omitted_from_decisions", out)
		self.assertIn("Backup: /tmp/backup", out)





class TestRevisao20260922(unittest.TestCase):
	"""ANALYSIS_DIR = output/analyze, dry-run real, ast.parse antes de gravar, config.json regenerado."""

	def _decisions(self, analysis_path: Path) -> dict:
		return {
			"_metadata": {
				"analysis_file": str(analysis_path),
				"analyst": "analista_x",
				"decision_date": "2026-09-22",
				"justification": "calibracao revisada",
				"approved": True,
			},
			"decisions": {
				"isoforest": {
					"contamination_current": 0.0025,
					"contamination_new": 0.005,
					"candidate_used": "central",
					"justification": "ajuste",
				},
			},
		}

	def _config_text(self) -> str:
		keys = list(app.MODEL_TO_CONFIG_KEY.values())
		lines = [f"{k} = 0.0025" for k in keys]
		lines += [
			"KDEADAPTIVE_SIZE_BUCKETS_ENABLED = True",
			"KDEADAPTIVE_SIZE_BUCKET_Q1 = 0.3333333333",
			"KDEADAPTIVE_SIZE_BUCKET_Q2 = 0.6666666667",
			"KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS = 20",
		]
		return "\n".join(lines) + "\n"

	def _setup(self, tmp: Path) -> tuple[Path, Path, Path, Path]:
		config_path = tmp / "config.py"
		analysis_path = tmp / "analysis.json"
		decisions_path = tmp / "decisions.json"
		audit_dir = tmp / "audit"
		config_path.write_text(self._config_text(), encoding="utf-8")
		analysis_path.write_text(json.dumps({"models": {n: {} for n in app.MODEL_TO_CONFIG_KEY}}), encoding="utf-8")
		decisions_path.write_text(json.dumps(self._decisions(analysis_path)), encoding="utf-8")
		return config_path, analysis_path, decisions_path, audit_dir

	def test_analysis_dir_is_output_analyze(self):
		from paths import ANALYZE_DIR
		self.assertEqual(app.ANALYSIS_DIR, ANALYZE_DIR)

	def test_dry_run_validates_and_writes_nothing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			config_path, analysis_path, decisions_path, audit_dir = self._setup(tmp)
			before = config_path.read_text(encoding="utf-8")
			with patch("set_contamination.CONFIG_PATH", config_path), patch("set_contamination.AUDIT_DIR", audit_dir):
				code = app.apply_contamination(analysis_file=analysis_path, decisions_file=decisions_path, dry_run=True)
			self.assertEqual(code, 0)
			self.assertEqual(config_path.read_text(encoding="utf-8"), before)
			self.assertFalse(audit_dir.exists())
			self.assertFalse((tmp / "config.json").exists())

	def test_apply_regenerates_config_json_with_sha(self):
		import convert_config2json

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			config_path, analysis_path, decisions_path, audit_dir = self._setup(tmp)
			with patch("set_contamination.CONFIG_PATH", config_path), patch("set_contamination.AUDIT_DIR", audit_dir):
				code = app.apply_contamination(analysis_file=analysis_path, decisions_file=decisions_path)
			self.assertEqual(code, 0)
			json_path = tmp / "config.json"
			self.assertTrue(json_path.exists())
			payload = json.loads(json_path.read_text(encoding="utf-8"))
			self.assertEqual(payload["_meta"]["config_sha256"], convert_config2json.config_sha256(config_path))
			self.assertEqual(payload["models"]["isofor"]["contamination"], 0.005)
			audit = json.loads(next(audit_dir.glob("audit_*.json")).read_text(encoding="utf-8-sig"))
			self.assertEqual(audit["config_json_path"], str(json_path))
			self.assertEqual(audit["hashes"]["config_after_sha256"], payload["_meta"]["config_sha256"])
			self.assertFalse(audit["dry_run"])
			self.assertIn("timestamp", audit)

	def test_invalid_python_result_is_not_written(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			config_path, analysis_path, decisions_path, audit_dir = self._setup(tmp)
			before = config_path.read_text(encoding="utf-8")
			with (
				patch("set_contamination.CONFIG_PATH", config_path),
				patch("set_contamination.AUDIT_DIR", audit_dir),
				patch.object(app, "update_config_value_in_string", return_value="def (broken\n"),
			):
				code = app.apply_contamination(analysis_file=analysis_path, decisions_file=decisions_path)
			self.assertEqual(code, 1)
			self.assertEqual(config_path.read_text(encoding="utf-8"), before)
			self.assertFalse(audit_dir.exists())

	def test_print_summary_extras_only_does_not_print_x_to_x(self):
		captured: list[str] = []
		with patch("builtins.print", side_effect=lambda *a, **kw: captured.append(" ".join(str(x) for x in a))):
			app._print_summary(
				changes_applied=[{
					"model": "kdeadaptive",
					"config_key": "KDEADAPTIVE_CONTAMINATION",
					"before": 0.0025,
					"after": 0.0025,
					"extra_updates": {"KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS": 12},
				}],
				changes_skipped=[],
				changes_omitted=[],
				backup_path=None,
				audit_path=None,
				dry_run=True,
			)
		text = "\n".join(captured)
		self.assertIn("dry_run: True", text)
		self.assertNotIn("0.002500 -> 0.002500", text)
		self.assertIn("KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS=12", text)

	def test_cli_dry_run_flag(self):
		with (
			patch("sys.argv", ["set_contamination.py", "--decisions-file", "d.json", "--dry-run"]),
			patch.object(app, "apply_contamination", return_value=0) as apply_mock,
		):
			code = app._run_cli()
		self.assertEqual(code, 0)
		self.assertTrue(apply_mock.call_args.kwargs["dry_run"])

	def test_run_interactive_globs_only_analyze_dir(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			(tmp / "analyze").mkdir()
			(tmp / "elsewhere").mkdir()
			(tmp / "elsewhere" / "contamination_decisions_template_x.json").write_text("{}", encoding="utf-8")
			with patch.object(app, "ANALYSIS_DIR", tmp / "analyze"), patch.object(app, "PROJ_DIR", tmp):
				code = app._run_interactive()
			self.assertEqual(code, 1)


class TestRodada4SetContamination(unittest.TestCase):
    """NaN/inf rejeitados, erros em stderr + evento JSON, glob so de decisoes de contamination."""

    def _doc(self, new_value):
        return {
            "_metadata": {"analysis_file": "x", "analyst": "a", "justification": "j", "approved": True},
            "decisions": {"isoforest": {"contamination_current": 0.0054, "contamination_new": new_value, "justification": "j"}},
        }

    def test_nan_and_inf_contamination_new_rejected(self):
        values = {key: 0.0054 for key in app.MODEL_TO_CONFIG_KEY.values()}
        for raw in ("NaN", "Infinity", "-Infinity"):
            doc = json.loads(json.dumps(self._doc(0.0)).replace('"contamination_new": 0.0', f'"contamination_new": {raw}'))
            errors = app._validate_all(analysis={"models": {}}, analysis_file=None, decisions_doc=doc, config_values=values)
            self.assertTrue(any("contamination_new must be a finite number" in e for e in errors), msg=raw)
        doc = self._doc(float("nan"))
        doc["decisions"]["isoforest"]["contamination_current"] = float("inf")
        errors = app._validate_all(analysis={"models": {}}, analysis_file=None, decisions_doc=doc, config_values=values)
        self.assertTrue(any("contamination_current must be a finite number" in e for e in errors))

    def test_update_config_value_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            app.update_config_value_in_string("ISOFOR_CONTAMINATION = 0.0025\n", "ISOFOR_CONTAMINATION", float("nan"))

    def test_validation_errors_go_to_stderr_and_json_event(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dec = Path(tmpdir) / "dec.json"
            dec.write_text(json.dumps({"_metadata": {"analysis_file": "x", "analyst": "", "justification": "", "approved": False}, "decisions": {}}), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with patch.object(app, "log_execution_event") as log_mock, redirect_stdout(out), redirect_stderr(err):
                code = app.apply_contamination(analysis_file=None, decisions_file=dec, dry_run=True)
        self.assertEqual(code, 1)
        self.assertIn("ERRO: _metadata.analyst must be a non-empty string", err.getvalue())
        self.assertIn("ERRO: _metadata.approved must be true", err.getvalue())
        results = [c.kwargs["result"] for c in log_mock.call_args_list]
        self.assertIn("erro: _metadata.analyst must be a non-empty string", results)
        self.assertTrue(all(isinstance(r, str) for r in results))

    def test_interactive_lists_only_contamination_decisions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            analyze = Path(tmpdir) / "analyze"
            analyze.mkdir()
            (analyze / "embedding_decisions_20260101.json").write_text("{}", encoding="utf-8")
            (analyze / "contamination_decisions_template_20260101.json").write_text("{}", encoding="utf-8")
            (analyze / "contamination_elbow_analysis_20260101.json").write_text("{}", encoding="utf-8")
            listed: list[list[Path]] = []

            def choose(_prompt, files):
                listed.append(list(files))
                return files[0]

            with (
                patch.object(app, "ANALYSIS_DIR", analyze),
                patch.object(app, "_choose_file", side_effect=choose),
                patch.object(app, "_prompt_yes_no", return_value=False),
            ):
                app._run_interactive()
        self.assertEqual([p.name for p in listed[1]], ["contamination_decisions_template_20260101.json"])

    def test_canonical_path_keeps_case_on_case_sensitive_fs(self):
        if os.name == "nt":
            self.skipTest("Windows ignora maiusculas")
        self.assertNotEqual(app._canonical_path(Path("/tmp/A.json")), app._canonical_path(Path("/tmp/a.json")))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
