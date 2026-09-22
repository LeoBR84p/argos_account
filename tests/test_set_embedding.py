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

import set_embedding as embs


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

            with patch("set_embedding.CONFIG_PATH", config_path), patch("set_embedding.AUDIT_DIR", audit_dir):
                code = embs.apply_embedding_set(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                    no_confirm=True,
                )

            self.assertEqual(code, 0)
            self.assertEqual(config_path.read_text(encoding="utf-8"), self._config_text(10))
            self.assertEqual(list(tmp.glob("config.py.bak_emb_*")), [])
            audits = list(audit_dir.glob("audit_emb_*.json"))
            self.assertEqual(len(audits), 1)
            payload = json.loads(audits[0].read_text(encoding="utf-8-sig"))
            self.assertTrue(bool(payload["no_change"]))
            self.assertIsNone(payload["config_backup"])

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

            with patch("set_embedding.CONFIG_PATH", config_path), patch("set_embedding.AUDIT_DIR", audit_dir):
                code = embs.apply_embedding_set(
                    analysis_file=analysis_path,
                    decisions_file=decisions_path,
                    no_confirm=True,
                )

            self.assertEqual(code, 0)
            audits = list(audit_dir.glob("audit_emb_*.json"))
            self.assertEqual(len(audits), 1)
            payload = json.loads(audits[0].read_text(encoding="utf-8-sig"))
            self.assertIn("execution_context", payload)
            self.assertIn("decisions_snapshot", payload)
            self.assertEqual(payload["decisions_snapshot"], decisions)
            self.assertEqual(payload["execution_context"]["script_version"], embs.__version__)
            self.assertEqual(payload["execution_context"]["cwd"], os.getcwd())
            self.assertIsNotNone(payload["config_backup"])
            self.assertEqual(Path(payload["config_backup"]).parent, audit_dir)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


class TestLoadJsonEmbedding(unittest.TestCase):
	def test_raises_when_json_root_is_list(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			p = Path(tmpdir) / "bad.json"
			p.write_text("[1, 2, 3]", encoding="utf-8")
			with self.assertRaises(ValueError):
				embs._load_json(p)



class TestParseCurrentValue(unittest.TestCase):
	def test_raises_when_key_missing(self):
		with self.assertRaises(ValueError):
			embs._parse_current_value("OTHER_KEY = 10\n")

	def test_raises_when_value_not_integer(self):
		with self.assertRaises(ValueError):
			embs._parse_current_value("IK_EMBEDDING_DIM = 10.5\n")

	def test_returns_integer_value(self):
		result = embs._parse_current_value("IK_EMBEDDING_DIM = 10\n")
		self.assertEqual(result, 10)



class TestUpdateConfigValueEmbedding(unittest.TestCase):
	def test_raises_when_key_not_found(self):
		with self.assertRaises(ValueError):
			embs._update_config_value("OTHER_KEY = 10\n", "IK_EMBEDDING_DIM", 15)

	def test_raises_when_key_duplicated(self):
		txt = "IK_EMBEDDING_DIM = 10\nIK_EMBEDDING_DIM = 12\n"
		with self.assertRaises(ValueError):
			embs._update_config_value(txt, "IK_EMBEDDING_DIM", 15)



class TestValidateAllEmbeddingErrors(unittest.TestCase):
	def _analysis(self) -> dict:
		return {"recommendation": {"ik_embedding_dim_suggested": 15}}

	def _decisions(self, dim=15, approved=True) -> dict:
		return {
			"_metadata": {
				"analyst": "a",
				"justification": "j",
				"approved": approved,
				"analysis_file": str(Path("analysis.json")),
			},
			"ik_embedding_dim": dim,
			"justification": "ok",
		}

	def test_missing_metadata(self):
		decisions = {"_metadata": "bad", "ik_embedding_dim": 15, "justification": "ok"}
		errs, _, _ = embs._validate_all(
			analysis=self._analysis(),
			analysis_file=Path("analysis.json"),
			decisions_doc=decisions,
			config_text="IK_EMBEDDING_DIM = 10\n",
		)
		self.assertTrue(any("_metadata" in e for e in errs))

	def test_dim_out_of_range_low(self):
		errs, _, _ = embs._validate_all(
			analysis=self._analysis(),
			analysis_file=Path("analysis.json"),
			decisions_doc=self._decisions(dim=3),
			config_text="IK_EMBEDDING_DIM = 10\n",
		)
		self.assertTrue(any("ik_embedding_dim" in e for e in errs))

	def test_dim_out_of_range_high(self):
		errs, _, _ = embs._validate_all(
			analysis=self._analysis(),
			analysis_file=Path("analysis.json"),
			decisions_doc=self._decisions(dim=100),
			config_text="IK_EMBEDDING_DIM = 10\n",
		)
		self.assertTrue(any("ik_embedding_dim" in e for e in errs))

	def test_missing_dim_field(self):
		decisions = self._decisions()
		del decisions["ik_embedding_dim"]
		errs, _, _ = embs._validate_all(
			analysis=self._analysis(),
			analysis_file=Path("analysis.json"),
			decisions_doc=decisions,
			config_text="IK_EMBEDDING_DIM = 10\n",
		)
		self.assertTrue(any("ik_embedding_dim" in e for e in errs))

	def test_dim_not_numeric(self):
		decisions = self._decisions()
		decisions["ik_embedding_dim"] = "fifteen"
		errs, _, _ = embs._validate_all(
			analysis=self._analysis(),
			analysis_file=Path("analysis.json"),
			decisions_doc=decisions,
			config_text="IK_EMBEDDING_DIM = 10\n",
		)
		self.assertTrue(any("numerico" in e for e in errs))

	def test_not_approved(self):
		errs, _, _ = embs._validate_all(
			analysis=self._analysis(),
			analysis_file=Path("analysis.json"),
			decisions_doc=self._decisions(approved=False),
			config_text="IK_EMBEDDING_DIM = 10\n",
		)
		self.assertTrue(any("approved" in e for e in errs))



class TestApplyEmbeddingSetErrors(unittest.TestCase):
	def test_returns_1_when_analysis_missing(self):
		code = embs.apply_embedding_set(
			analysis_file=Path("/nonexistent/analysis.json"),
			decisions_file=Path("/nonexistent/decisions.json"),
			no_confirm=True,
		)
		self.assertEqual(code, 1)

	def test_returns_1_when_decisions_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			analysis_path = Path(tmpdir) / "analysis.json"
			analysis_path.write_text("{}", encoding="utf-8")
			code = embs.apply_embedding_set(
				analysis_file=analysis_path,
				decisions_file=Path("/nonexistent/decisions.json"),
				no_confirm=True,
			)
		self.assertEqual(code, 1)

	def test_returns_1_when_config_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			analysis_path = Path(tmpdir) / "analysis.json"
			decisions_path = Path(tmpdir) / "decisions.json"
			analysis_path.write_text("{}", encoding="utf-8")
			decisions_path.write_text("{}", encoding="utf-8")
			with patch("set_embedding.CONFIG_PATH", Path("/nonexistent/config.py")):
				code = embs.apply_embedding_set(
					analysis_file=analysis_path,
					decisions_file=decisions_path,
					no_confirm=True,
				)
		self.assertEqual(code, 1)

	def test_returns_1_when_validation_fails(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			analysis_path = tmp / "analysis.json"
			decisions_path = tmp / "decisions.json"
			config_path = tmp / "config.py"
			analysis_path.write_text("{}", encoding="utf-8")
			decisions_path.write_text("{\"_metadata\": {}, \"ik_embedding_dim\": 15, \"justification\": \"ok\"}", encoding="utf-8")
			config_path.write_text("IK_EMBEDDING_DIM = 10\n", encoding="utf-8")
			with patch("set_embedding.CONFIG_PATH", config_path):
				code = embs.apply_embedding_set(
					analysis_file=analysis_path,
					decisions_file=decisions_path,
					no_confirm=True,
				)
		self.assertEqual(code, 1)


class TestEmbeddingCliFlows(unittest.TestCase):
	def test_collect_decision_candidates_ignores_audit(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			(tmp / "audit").mkdir()
			good = tmp / "embedding_decisions.json"
			bad = tmp / "audit" / "embedding_decisions.json"
			good.write_text("{}", encoding="utf-8")
			bad.write_text("{}", encoding="utf-8")
			(tmp / "embedding_size_analysis_x.json").write_text("{}", encoding="utf-8")
			with patch.object(embs, "ANALYSIS_DIR", tmp):
				res = embs._collect_decision_candidates()
		self.assertEqual(res, [good])
		self.assertNotIn(bad, res)

	def test_analysis_dir_is_paths_analyze_dir(self):
		"""Verifica que o modo interativo procura em output/analyze (paths.ANALYZE_DIR)."""
		import paths

		self.assertEqual(embs.ANALYSIS_DIR, paths.ANALYZE_DIR)
		self.assertEqual(embs.ANALYSIS_DIR.name, "analyze")
		self.assertEqual(embs.ANALYSIS_DIR.parent.name, "output")

	def test_update_config_value_accepts_float_current_value(self):
		"""Verifica que valor atual float (10.0 / 1e1) e substituido por inteiro preservando comentario."""
		out = embs._update_config_value("IK_EMBEDDING_DIM = 10.0  # c\n", embs.CONFIG_KEY, 15)
		self.assertEqual(out, "IK_EMBEDDING_DIM = 15  # c\n")
		out = embs._update_config_value("IK_EMBEDDING_DIM = 1e1\n", embs.CONFIG_KEY, 12)
		self.assertEqual(out, "IK_EMBEDDING_DIM = 12\n")

	def test_run_interactive_returns_1_when_analysis_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with patch.object(embs, "ANALYSIS_DIR", tmp):
				code = embs._run_interactive()
		self.assertEqual(code, 1)

	def test_run_cli_no_args_delegates_to_interactive(self):
		with patch("sys.argv", ["prog"]), patch.object(embs, "_run_interactive", return_value=0) as m:
			code = embs._run_cli()
		self.assertEqual(code, 0)
		m.assert_called_once()

	def test_run_cli_requires_both_files(self):
		with patch("sys.argv", ["prog", "--analysis-file", "a.json"]):
			code = embs._run_cli()
		self.assertEqual(code, 1)

	def test_run_cli_with_args_calls_apply(self):
		with (
			patch("sys.argv", ["prog", "--analysis-file", "a.json", "--decisions-file", "d.json", "--no-confirm"]),
			patch.object(embs, "apply_embedding_set", return_value=0) as m,
		):
			code = embs._run_cli()
		self.assertEqual(code, 0)
		m.assert_called_once()

	def test_main_returns_nonzero_from_run_cli(self):
		with patch.object(embs, "_run_cli", return_value=1), patch.object(embs, "log_execution_event") as m:
			code = embs.main()
		self.assertEqual(code, 1)
		m.assert_called_once()



