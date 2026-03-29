import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _benford as benford
class TestBenford(unittest.TestCase):
    def test_get_first_digit(self):
        """Verifica extracao do primeiro digito significativo com zero e nulo."""
        self.assertEqual(benford._get_first_digit(123.4), 1)
        self.assertEqual(benford._get_first_digit(0.045), 4)
        self.assertIsNone(benford._get_first_digit(0))

    def test_get_second_digit(self):
        """Verifica extracao do segundo digito significativo em valores positivos e negativos."""
        self.assertEqual(benford._get_second_digit(123.4), 2)
        self.assertEqual(benford._get_second_digit(-45.6), 5)
        self.assertIsNone(benford._get_second_digit(0))

    def test_get_first_two_digits(self):
        """Verifica extracao dos dois primeiros digitos significativos para valores validos."""
        self.assertEqual(benford._get_first_two_digits(123.4), 12)
        self.assertEqual(benford._get_first_two_digits(0.456), 45)
        self.assertIsNone(benford._get_first_two_digits(0))

    def test_evaluate_mad(self):
        """Verifica classificacao MAD em faixas de conformidade Benford."""
        self.assertEqual(benford._evaluate_mad(0.005, 1), "OK")
        self.assertEqual(benford._evaluate_mad(0.010, 1), "Aceit\u00e1vel")
        self.assertEqual(benford._evaluate_mad(0.014, 1), "Aten\u00e7\u00e3o")
        self.assertEqual(benford._evaluate_mad(0.5, 1), "At\u00edpico")

    def test_benford_expected_distributions_sum_to_one(self):
        first = benford._benford_first_digit_expected()
        second = benford._benford_second_digit_expected()
        first_two = benford._benford_first_second_digits_expected()

        self.assertEqual(sorted(first.keys()), list(range(1, 10)))
        self.assertEqual(sorted(second.keys()), list(range(0, 10)))
        self.assertEqual(sorted(first_two.keys()), list(range(10, 100)))

        self.assertAlmostEqual(float(sum(first.values())), 1.0, places=10)
        self.assertAlmostEqual(float(sum(second.values())), 1.0, places=10)
        self.assertAlmostEqual(float(sum(first_two.values())), 1.0, places=10)

    def test_get_digits_handles_nan_and_small_values(self):
        self.assertIsNone(benford._get_first_digit(np.nan))
        self.assertIsNone(benford._get_second_digit(np.nan))
        self.assertIsNone(benford._get_first_two_digits(np.nan))

        self.assertEqual(benford._get_first_digit(0.000045), 4)
        self.assertEqual(benford._get_second_digit(0.000045), 5)
        self.assertEqual(benford._get_first_two_digits(0.000045), 45)

    def test_evaluate_mad_boundary_is_inclusive_upper_limit(self):
        # Para tipo_teste_1, o limite superior da primeira faixa deve ser inclusivo.
        self.assertEqual(benford._evaluate_mad(0.006, 1), "OK")


class TestBenfordMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_raw_ledger_missing(self):
        with patch("models._benford.RAW_LEDGER_PATH", Path("/nonexistent/ledger.parquet")):
            with self.assertRaises(FileNotFoundError):
                benford.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



