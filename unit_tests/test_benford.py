import sys
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



