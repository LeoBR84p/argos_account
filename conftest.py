"""Configura sys.path, runtime root isolado, pyod real e markers pytest para o projeto contabil.

Ordem importa: este arquivo e carregado pelo pytest antes da coleta de qualquer teste, entao
- CONTABIL_RUNTIME_ROOT aponta para um diretorio temporario ANTES de qualquer import de `src`
  (paths.PROJ_DIR e resolvido no import): logs (log/pipeline_log.jsonl etc.), output/ e
  model_artifacts/ gerados pelos testes nao sujam o repositorio. src/config.py e src/config.json
  continuam em SRC_DIR (nao dependem do runtime root). Subprocessos herdam a variavel.
- o pyod real (pacote e submodulos usados pelos modelos) e importado antes da coleta: os arquivos
  de teste que instalam stubs via `sys.modules.setdefault` passam a nao ter efeito, e o resultado
  deixa de depender da ordem de coleta (ex.: test_models_main_happy_paths antes de test_gmm, ou
  test_ecod antes de test_abod_core/test_scoring_core).
"""
from __future__ import annotations

import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
TESTS = ROOT / "tests"

_RUNTIME_ROOT = Path(tempfile.mkdtemp(prefix="contabil_pytest_runtime_"))
os.environ["CONTABIL_RUNTIME_ROOT"] = str(_RUNTIME_ROOT)

for p in (str(SRC), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Submodulos do pyod importados por src/models (e pelos stubs dos testes).
_PYOD_MODULES = (
    "pyod",
    "pyod.models",
    "pyod.models.abod",
    "pyod.models.copod",
    "pyod.models.ecod",
    "pyod.models.gmm",
    "pyod.models.hbos",
    "pyod.models.knn",
    "pyod.models.mcd",
)


def _import_real_pyod() -> None:
    for name in _PYOD_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:
            # pyod ausente no ambiente: os stubs dos testes voltam a valer (sem garantia de ordem).
            return


_import_real_pyod()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "smoke: testes de sanidade rapida (um por modulo)")
    config.addinivalue_line("markers", "e2e: testes de pipeline completo end-to-end")


def pytest_unconfigure(config: pytest.Config) -> None:
    shutil.rmtree(_RUNTIME_ROOT, ignore_errors=True)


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
