import json
import logging
import sys
import tempfile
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


class TestGetLoggers(unittest.TestCase):
    def _clear_logger(self, name: str) -> None:
        logger = logging.getLogger(name)
        for h in logger.handlers[:]:
            try:
                h.close()
            except Exception:
                pass
            logger.removeHandler(h)

    def test_get_general_logger_creates_handler_and_returns_logger(self):
        self._clear_logger("contabil")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_log = Path(tmpdir) / "test.log"
            with patch("helpers.LOG_DIR", Path(tmpdir)):
                result = helpers.get_general_logger("test.py", log_path=tmp_log)
            self.assertIsInstance(result, logging.Logger)
            self._clear_logger("contabil")

    def test_get_general_logger_returns_cached_on_second_call(self):
        self._clear_logger("contabil")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_log = Path(tmpdir) / "test.log"
            with patch("helpers.LOG_DIR", Path(tmpdir)):
                l1 = helpers.get_general_logger("test.py", log_path=tmp_log)
                l2 = helpers.get_general_logger("test.py", log_path=tmp_log)
            self.assertIs(l1, l2)
            self._clear_logger("contabil")

    def test_get_drift_logger_creates_handler(self):
        self._clear_logger("contabil.drift")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_log = Path(tmpdir) / "drift.log"
            with patch("helpers.LOG_DIR", Path(tmpdir)):
                result = helpers.get_drift_logger(log_path=tmp_log)
            self.assertIsInstance(result, logging.Logger)
            self._clear_logger("contabil.drift")

    def test_get_drift_logger_returns_cached_on_second_call(self):
        self._clear_logger("contabil.drift")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_log = Path(tmpdir) / "drift.log"
            with patch("helpers.LOG_DIR", Path(tmpdir)):
                l1 = helpers.get_drift_logger(log_path=tmp_log)
                l2 = helpers.get_drift_logger(log_path=tmp_log)
            self.assertIs(l1, l2)
            self._clear_logger("contabil.drift")

    def test_get_tests_logger_creates_handler(self):
        self._clear_logger("contabil.tests")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_log = Path(tmpdir) / "tests.log"
            with patch("helpers.LOG_DIR", Path(tmpdir)):
                result = helpers.get_tests_logger(log_path=tmp_log)
            self.assertIsInstance(result, logging.Logger)
            self._clear_logger("contabil.tests")

    def test_get_tests_logger_returns_cached_on_second_call(self):
        self._clear_logger("contabil.tests")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_log = Path(tmpdir) / "tests.log"
            with patch("helpers.LOG_DIR", Path(tmpdir)):
                l1 = helpers.get_tests_logger(log_path=tmp_log)
                l2 = helpers.get_tests_logger(log_path=tmp_log)
            self.assertIs(l1, l2)
            self._clear_logger("contabil.tests")


class TestRunLoggedUnittestMain(unittest.TestCase):
    def test_exits_zero_when_successful(self):
        mock_result = MagicMock()
        mock_result.testsRun = 3
        mock_result.failures = []
        mock_result.errors = []
        mock_result.skipped = []
        mock_result.expectedFailures = []
        mock_result.unexpectedSuccesses = []
        mock_result.wasSuccessful.return_value = True
        with (
            patch("helpers.unittest.defaultTestLoader.loadTestsFromModule"),
            patch("helpers.unittest.TextTestRunner") as runner_cls,
            patch("helpers.get_tests_logger"),
            patch("helpers.log_test_event"),
        ):
            runner_cls.return_value.run.return_value = mock_result
            with self.assertRaises(SystemExit) as ctx:
                helpers.run_logged_unittest_main(module_name="helpers")
        self.assertEqual(ctx.exception.code, 0)

    def test_exits_one_when_failures(self):
        mock_result = MagicMock()
        mock_result.testsRun = 2
        mock_result.failures = [("test", "traceback")]
        mock_result.errors = []
        mock_result.skipped = []
        mock_result.expectedFailures = []
        mock_result.unexpectedSuccesses = []
        mock_result.wasSuccessful.return_value = False
        with (
            patch("helpers.unittest.defaultTestLoader.loadTestsFromModule"),
            patch("helpers.unittest.TextTestRunner") as runner_cls,
            patch("helpers.get_tests_logger"),
            patch("helpers.log_test_event"),
        ):
            runner_cls.return_value.run.return_value = mock_result
            with self.assertRaises(SystemExit) as ctx:
                helpers.run_logged_unittest_main(module_name="helpers")
        self.assertEqual(ctx.exception.code, 1)

    def test_log_drift_event_with_no_extra(self):
        logger = MagicMock(spec=logging.Logger)
        with patch("helpers.getpass.getuser", return_value="u"):
            helpers.log_drift_event(
                logger,
                executed_file="m.py",
                model_name="ae",
                stage="train",
                stats_all={"count": 5},
                stats_anomalies={"count": 2},
            )
        payload = json.loads(logger.info.call_args[0][0])
        self.assertEqual(payload["extra"], {})


if __name__ == "__main__":
    helpers.run_logged_unittest_main(module_name=__name__, module_file=__file__)



