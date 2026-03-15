import json
import logging
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import helpers


class TestHelpers(unittest.TestCase):
    def test_format_dt(self):
        """Verifica normalizacao de datetime para string e fallback para vazio."""
        self.assertEqual(helpers._format_dt(None), "")
        self.assertEqual(helpers._format_dt("x"), "x")
        self.assertIn("2024-01-01", helpers._format_dt(datetime(2024, 1, 1, 0, 0, 0)))

    def test_log_execution_event(self):
        """Verifica serializacao de evento de execucao com campos obrigatorios."""
        logger = MagicMock(spec=logging.Logger)
        with patch("helpers.getpass.getuser", return_value="u"):
            helpers.log_execution_event(
                logger,
                executed_file="abc.py",
                process_step="1/2",
                start_time=datetime(2024, 1, 1),
                end_time=datetime(2024, 1, 1, 0, 1),
                result={"ok": True},
            )
        payload = json.loads(logger.info.call_args[0][0])
        self.assertEqual(payload["arquivo"], "abc.py")
        self.assertEqual(payload["etapa"], "1/2")
        self.assertEqual(payload["user"], "u")

    def test_log_drift_event(self):
        """Verifica serializacao de evento de drift com estatisticas e extras."""
        logger = MagicMock(spec=logging.Logger)
        with patch("helpers.getpass.getuser", return_value="u"):
            helpers.log_drift_event(
                logger,
                executed_file="m.py",
                model_name="ae",
                stage="score",
                stats_all={"count": 1},
                stats_anomalies={"count": 0},
                extra={"x": 1},
            )
        payload = json.loads(logger.info.call_args[0][0])
        self.assertEqual(payload["model"], "ae")
        self.assertEqual(payload["stage"], "score")
        self.assertEqual(payload["extra"]["x"], 1)

    def test_log_test_event(self):
        """Verifica serializacao do resumo consolidado de execucao dos testes."""
        logger = MagicMock(spec=logging.Logger)
        with patch("helpers.getpass.getuser", return_value="u"):
            helpers.log_test_event(
                logger,
                executed_file="test_x.py",
                tests_run=10,
                failures=1,
                errors=0,
                skipped=2,
                duration_seconds=0.25,
            )
        payload = json.loads(logger.info.call_args[0][0])
        self.assertEqual(payload["arquivo"], "test_x.py")
        self.assertEqual(payload["suite"], "unit_tests")
        self.assertEqual(payload["tests_run"], 10)
        self.assertEqual(payload["skipped"], 2)
        self.assertFalse(payload["success"])


if __name__ == "__main__":
    helpers.run_logged_unittest_main(module_name=__name__, module_file=__file__)



