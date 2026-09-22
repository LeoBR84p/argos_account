"""Regressao: _format_brl_series de todos os modelos nao quebra com serie vazia ou so NaN
(execucao sem registros atipicos grava CSV vazio)."""
from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MODULES = [
    "_benfordregression", "_copod", "_ecod", "_eif", "_fastabod", "_gmm", "_hbos",
    "_isoforest", "_kdeadaptive", "_knn", "_lof", "_mcd",
]


class TestFormatBrlSeries(unittest.TestCase):
    def test_empty_all_nan_and_mixed(self) -> None:
        for name in MODULES:
            with self.subTest(module=name):
                mod = importlib.import_module(f"models.{name}")
                fmt = mod._format_brl_series
                self.assertEqual(len(fmt(pd.Series([], dtype="float64"))), 0)
                self.assertEqual(list(fmt(pd.Series([np.nan, np.nan]))), ["", ""])
                self.assertEqual(list(fmt(pd.Series([1234.5, np.nan, -0.1]))), ["1.234,50", "", "-0,10"])


if __name__ == "__main__":
    unittest.main()
