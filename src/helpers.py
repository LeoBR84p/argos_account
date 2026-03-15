from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import getpass
import json
import logging
import sys
import time
import unittest

from paths import DRIFT_MONITOR_LOG_PATH, GENERAL_LOG_PATH, LOG_DIR, TESTS_LOG_PATH


def get_general_logger(executed_file: str | Path, log_path: Path = GENERAL_LOG_PATH) -> logging.Logger:
    """Create or retrieve a reusable file logger for project pipelines.

    The logger writes structured JSONL records and guarantees the log folder
    exists at the project root level.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("contabil")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Prevent duplicate handlers when main() is called more than once.
    if logger.handlers:
        return logger

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def get_drift_logger(log_path: Path = DRIFT_MONITOR_LOG_PATH) -> logging.Logger:
    """Create or retrieve the drift monitor JSONL logger."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("contabil.drift")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def get_tests_logger(log_path: Path = TESTS_LOG_PATH) -> logging.Logger:
    """Create or retrieve the JSONL logger dedicated to test execution summaries."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("contabil.tests")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def log_execution_event(
    logger: logging.Logger,
    *,
    executed_file: str | Path,
    process_step: str,
    start_time: datetime | str | None,
    end_time: datetime | str | None,
    result: Any,
    user: str | None = None,
) -> None:
    """Write a standardized pipeline execution log line.

    Required fields are serialized as a single-line JSON object (JSONL).
    """
    event_time = datetime.now().isoformat(timespec="seconds")
    sys_user = user or getpass.getuser()
    file_name = Path(executed_file).name
    start_text = _format_dt(start_time)
    end_text = _format_dt(end_time)
    payload = {
        "user": sys_user,
        "timestamp": event_time,
        "arquivo": file_name,
        "etapa": process_step,
        "inicio": start_text,
        "fim": end_text,
        "resultado": result,
    }
    message = json.dumps(payload, ensure_ascii=False, default=str)
    logger.info(message)


def log_drift_event(
    logger: logging.Logger,
    *,
    executed_file: str | Path,
    model_name: str,
    stage: str,
    stats_all: dict[str, Any],
    stats_anomalies: dict[str, Any],
    extra: dict[str, Any] | None = None,
    user: str | None = None,
) -> None:
    """Write score distribution statistics to the dedicated drift monitor log."""
    event_time = datetime.now().isoformat(timespec="seconds")
    sys_user = user or getpass.getuser()
    payload = {
        "user": sys_user,
        "timestamp": event_time,
        "arquivo": Path(executed_file).name,
        "model": model_name,
        "stage": stage,
        "stats_all": stats_all,
        "stats_anomalies": stats_anomalies,
        "extra": extra or {},
    }
    message = json.dumps(payload, ensure_ascii=False, default=str)
    logger.info(message)


def log_test_event(
    logger: logging.Logger,
    *,
    executed_file: str | Path,
    suite_name: str = "unit_tests",
    tests_run: int,
    failures: int,
    errors: int,
    skipped: int = 0,
    expected_failures: int = 0,
    unexpected_successes: int = 0,
    duration_seconds: float | None = None,
    extra: dict[str, Any] | None = None,
    user: str | None = None,
) -> None:
    """Write a consolidated unit test execution summary to the dedicated test log."""
    event_time = datetime.now().isoformat(timespec="seconds")
    sys_user = user or getpass.getuser()
    payload = {
        "user": sys_user,
        "timestamp": event_time,
        "arquivo": Path(executed_file).name,
        "suite": suite_name,
        "tests_run": int(tests_run),
        "failures": int(failures),
        "errors": int(errors),
        "skipped": int(skipped),
        "expected_failures": int(expected_failures),
        "unexpected_successes": int(unexpected_successes),
        "duration_seconds": None if duration_seconds is None else round(float(duration_seconds), 6),
        "success": int(failures) == 0 and int(errors) == 0,
        "extra": extra or {},
    }
    message = json.dumps(payload, ensure_ascii=False, default=str)
    logger.info(message)


def run_logged_unittest_main(*, module_name: str = "__main__", module_file: str | Path | None = None, verbosity: int = 2) -> None:
    """Run the current unittest module and persist a consolidated JSONL summary."""
    module = sys.modules[module_name]
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    started = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    duration_seconds = time.perf_counter() - started
    log_test_event(
        get_tests_logger(),
        executed_file=module_file or getattr(module, "__file__", module_name),
        tests_run=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
        skipped=len(getattr(result, "skipped", [])),
        expected_failures=len(getattr(result, "expectedFailures", [])),
        unexpected_successes=len(getattr(result, "unexpectedSuccesses", [])),
        duration_seconds=duration_seconds,
    )
    raise SystemExit(0 if result.wasSuccessful() else 1)


def _format_dt(value: datetime | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    return str(value)