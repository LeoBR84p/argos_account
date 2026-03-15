import json
import logging
import importlib.util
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


RUN_ALL_LOGGED_PATH = ROOT / "unit_tests" / "run_all_logged.py"
spec = importlib.util.spec_from_file_location("run_all_logged", RUN_ALL_LOGGED_PATH)
run_all_logged = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(run_all_logged)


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


class TestRunAllLogged(unittest.TestCase):
    def _make_result(self, *, tests_run: int, failures: int = 0, errors: int = 0):
        result = MagicMock()
        result.testsRun = tests_run
        result.failures = [object()] * failures
        result.errors = [object()] * errors
        result.skipped = []
        result.expectedFailures = []
        result.unexpectedSuccesses = []
        result.wasSuccessful.return_value = failures == 0 and errors == 0
        return result

    def test_main_logs_one_line_per_test_file(self):
        logger = MagicMock(spec=logging.Logger)
        test_files = [Path("unit_tests/test_a.py"), Path("unit_tests/test_b.py")]
        modules = [("_logged_test_a", object()), ("_logged_test_b", object())]
        results = [
            self._make_result(tests_run=3),
            self._make_result(tests_run=5),
        ]

        with patch.object(run_all_logged, "get_tests_logger", return_value=logger), \
             patch.object(run_all_logged, "_iter_test_files", return_value=test_files), \
             patch.object(run_all_logged, "_load_module_from_path", side_effect=modules), \
             patch.object(
                 run_all_logged.unittest.defaultTestLoader,
                 "loadTestsFromModule",
                 side_effect=[object(), object()],
             ), \
             patch.object(run_all_logged.unittest, "TextTestRunner") as runner_cls, \
             patch.object(run_all_logged, "log_test_event") as log_test_event:
            runner_cls.return_value.run.side_effect = results

            exit_code = run_all_logged.main()

        self.assertEqual(exit_code, 0)
        self.assertEqual(log_test_event.call_count, 2)
        self.assertEqual(
            [call.kwargs["executed_file"].name for call in log_test_event.call_args_list],
            ["test_a.py", "test_b.py"],
        )
        self.assertEqual(
            [call.kwargs["tests_run"] for call in log_test_event.call_args_list],
            [3, 5],
        )

    def test_main_logs_error_for_failing_module_load(self):
        logger = MagicMock(spec=logging.Logger)
        test_file = Path("unit_tests/test_broken.py")

        with patch.object(run_all_logged, "get_tests_logger", return_value=logger), \
             patch.object(run_all_logged, "_iter_test_files", return_value=[test_file]), \
             patch.object(
                 run_all_logged,
                 "_load_module_from_path",
                 side_effect=RuntimeError("boom"),
             ), \
             patch.object(run_all_logged.traceback, "print_exc"), \
             patch.object(run_all_logged, "log_test_event") as log_test_event:
            exit_code = run_all_logged.main()

        self.assertEqual(exit_code, 1)
        log_test_event.assert_called_once()
        payload = log_test_event.call_args.kwargs
        self.assertEqual(payload["executed_file"].name, "test_broken.py")
        self.assertEqual(payload["tests_run"], 0)
        self.assertEqual(payload["errors"], 1)


if __name__ == "__main__":
    helpers.run_logged_unittest_main(module_name=__name__, module_file=__file__)



