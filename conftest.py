"""Configura sys.path para que pytest encontre src/ e tests/ sem instalação do pacote."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
TESTS = ROOT / "tests"

for p in (str(SRC), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)
