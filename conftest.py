"""Configura sys.path e markers pytest para o projeto contabil."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
TESTS = ROOT / "tests"

for p in (str(SRC), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "smoke: testes de sanidade rapida (um por modulo)")
    config.addinivalue_line("markers", "e2e: testes de pipeline completo end-to-end")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Auto-marca testes smoke com base no catalogo SMOKE_TEST_BY_FILE."""
    try:
        from _config_tests import SMOKE_TEST_BY_FILE
    except ImportError:
        return

    for item in items:
        test_file = Path(item.fspath).name
        smoke_method = SMOKE_TEST_BY_FILE.get(test_file)
        if smoke_method and item.name == smoke_method:
            item.add_marker(pytest.mark.smoke)
