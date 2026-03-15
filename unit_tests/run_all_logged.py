from __future__ import annotations

import importlib.util
import sys
import time
import traceback
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from helpers import get_tests_logger, log_test_event


def _iter_test_files() -> list[Path]:
    return sorted(
        path
        for path in (ROOT / "unit_tests").glob("test*.py")
        if path.name != "run_all_logged.py"
    )


def _load_module_from_path(path: Path):
    module_name = f"_logged_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Falha ao criar spec para {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        return module_name, module
    except Exception:
        sys.modules.pop(module_name, None)
        raise


def main() -> int:
    logger = get_tests_logger()
    overall_success = True

    for test_file in _iter_test_files():
        print(f"\n=== Running {test_file.name} ===")
        started = time.perf_counter()

        try:
            module_name, module = _load_module_from_path(test_file)
            suite = unittest.defaultTestLoader.loadTestsFromModule(module)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            duration_seconds = time.perf_counter() - started
            log_test_event(
                logger,
                executed_file=test_file,
                tests_run=result.testsRun,
                failures=len(result.failures),
                errors=len(result.errors),
                skipped=len(getattr(result, "skipped", [])),
                expected_failures=len(getattr(result, "expectedFailures", [])),
                unexpected_successes=len(getattr(result, "unexpectedSuccesses", [])),
                duration_seconds=duration_seconds,
            )
            overall_success = overall_success and result.wasSuccessful()
        except Exception:
            duration_seconds = time.perf_counter() - started
            traceback.print_exc()
            log_test_event(
                logger,
                executed_file=test_file,
                tests_run=0,
                failures=0,
                errors=1,
                skipped=0,
                expected_failures=0,
                unexpected_successes=0,
                duration_seconds=duration_seconds,
            )
            overall_success = False
        finally:
            if "module_name" in locals():
                sys.modules.pop(module_name, None)
                del module_name

    return 0 if overall_success else 1


if __name__ == "__main__":
    raise SystemExit(main())