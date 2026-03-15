import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import embedding_set as embs


class TestEmbeddingSet(unittest.TestCase):
    def _analysis_payload(self, *, include_recommendation: bool = True) -> dict:
        payload: dict = {"generated_at": "2026-03-15T10:00:00"}
        if include_recommendation:
            payload["recommendation"] = {"ik_embedding_dim_suggested": 15}
        return payload

    def _decisions_payload(self, *, approved: bool = True, dim=15.0) -> dict:
        return {
            "_metadata": {
                "analysis_file": "",
                "analyst": "analista_x",
                "decision_date": "2026-03-15",
                "justification": "ok",
                "approved": approved,
            },
            "ik_embedding_dim": dim,
            "justification": "definir k final",
        }

    def _config_text(self, dim: int = 10) -> str:
        return f"IK_EMBEDDING_DIM = {dim}  # comentario\nOUTRA = 1\n"

    def test_update_preserves_inline_comment(self):
        out = embs._update_config_value(self._config_text(10), embs.CONFIG_KEY, 15)
        self.assertIn("IK_EMBEDDING_DIM = 15  # comentario", out)

    def test_accepts_float_integer_and_converts(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(dim=15.0)
        decisions["_metadata"]["analysis_file"] = str(Path("analysis.json"))
        errors, warnings, curr = embs._validate_all(
            analysis=analysis,
            analysis_file=Path("analysis.json"),
            decisions_doc=decisions,
            config_text=self._config_text(10),
        )
        self.assertIsInstance(curr, int)
        self.assertEqual(curr, 10)
        self.assertFalse(errors)
        self.assertFalse(warnings)

    def test_rejects_non_integer_float(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(dim=15.3)
        errors, _, _ = embs._validate_all(
            analysis=analysis,
            analysis_file=Path("analysis.json"),
            decisions_doc=decisions,
            config_text=self._config_text(10),
        )
        self.assertTrue(any("deve ser inteiro" in msg for msg in errors))

    def test_warns_when_recommendation_missing_but_allows(self):
        analysis = self._analysis_payload(include_recommendation=False)
        decisions = self._decisions_payload(dim=15)
        decisions["_metadata"]["analysis_file"] = str(Path("analysis.json"))
        errors, warnings, _ = embs._validate_all(
            analysis=analysis,
            analysis_file=Path("analysis.json"),
            decisions_doc=decisions,
            config_text=self._config_text(10),
        )
        self.assertFalse(errors)
        self.assertTrue(any("validacao informativa" in msg for msg in warnings))

    def test_no_change_writes_audit_without_backup(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(dim=10)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.py"
            analysis_path = tmp / "analysis.json"
            decisions_path = tmp / "decisions.json"
            audit_dir = tmp / "audit"

            config_path.write_text(self._config_text(10), encoding="utf-8")
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            with patch("embedding_set.CONFIG_PATH", config_path), patch("embedding_set.AUDIT_DIR", audit_dir):
                code = embs.apply_embedding_set(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                    dry_run=False,
                    no_confirm=True,
                )

            self.assertEqual(code, 0)
            self.assertEqual(config_path.read_text(encoding="utf-8"), self._config_text(10))
            self.assertEqual(list(tmp.glob("config.py.bak_emb_*")), [])
            audits = list(audit_dir.glob("audit_emb_*.json"))
            self.assertEqual(len(audits), 1)
            payload = json.loads(audits[0].read_text(encoding="utf-8"))
            self.assertTrue(bool(payload["no_change"]))
            self.assertIsNone(payload["config_backup"])

    def test_dry_run_never_writes_files(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(dim=15)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.py"
            analysis_path = tmp / "analysis.json"
            decisions_path = tmp / "decisions.json"
            audit_dir = tmp / "audit"

            config_path.write_text(self._config_text(10), encoding="utf-8")
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            with patch("embedding_set.CONFIG_PATH", config_path), patch("embedding_set.AUDIT_DIR", audit_dir):
                code = embs.apply_embedding_set(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                    dry_run=True,
                    no_confirm=True,
                )

            self.assertEqual(code, 0)
            self.assertEqual(config_path.read_text(encoding="utf-8"), self._config_text(10))
            self.assertEqual(list(tmp.glob("config.py.bak_emb_*")), [])
            self.assertFalse(audit_dir.exists())

    def test_audit_has_execution_context_and_snapshot(self):
        analysis = self._analysis_payload()
        decisions = self._decisions_payload(dim=15)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.py"
            analysis_path = tmp / "analysis.json"
            decisions_path = tmp / "decisions.json"
            audit_dir = tmp / "audit"

            config_path.write_text(self._config_text(10), encoding="utf-8")
            analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
            decisions["_metadata"]["analysis_file"] = str(analysis_path)
            decisions_path.write_text(json.dumps(decisions), encoding="utf-8")

            with patch("embedding_set.CONFIG_PATH", config_path), patch("embedding_set.AUDIT_DIR", audit_dir):
                code = embs.apply_embedding_set(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                    dry_run=False,
                    no_confirm=True,
                )

            self.assertEqual(code, 0)
            audits = list(audit_dir.glob("audit_emb_*.json"))
            self.assertEqual(len(audits), 1)
            payload = json.loads(audits[0].read_text(encoding="utf-8"))
            self.assertIn("execution_context", payload)
            self.assertIn("decisions_snapshot", payload)
            self.assertEqual(payload["decisions_snapshot"], decisions)
            self.assertEqual(payload["execution_context"]["script_version"], embs.__version__)
            self.assertEqual(payload["execution_context"]["cwd"], os.getcwd())


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
