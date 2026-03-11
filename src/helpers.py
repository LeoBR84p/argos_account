from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import getpass
import json
import logging

from paths import GENERAL_LOG_PATH, LOG_DIR


def get_general_logger(executed_file: str | Path, log_path: Path = GENERAL_LOG_PATH) -> logging.Logger:
    """Create or retrieve a reusable file logger for project pipelines.

    The logger writes structured JSONL records and guarantees the log folder
    exists at the project root level.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_name = Path(executed_file).name
    logger_name = f"contabil.{file_name}"
    logger = logging.getLogger(logger_name)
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


def _format_dt(value: datetime | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    return str(value)