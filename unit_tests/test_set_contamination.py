import json
import sys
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
            self.assertEqual(audit_payload["models_to_retrain"], ["isoforest"])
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
            self.assertIn("kdeadaptive", audit_payload["models_to_retrain"])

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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



