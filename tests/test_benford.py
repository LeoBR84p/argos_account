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


def _digit(position: int, value):
    """Digito significativo via _significant_digits: 0 = primeiro, 1 = segundo, 2 = dois primeiros."""
    digits = benford._significant_digits(value)
    return None if digits is None else digits[position]


class TestBenford(unittest.TestCase):
    def test_get_first_digit(self):
        """Verifica extracao do primeiro digito significativo com zero e nulo."""
        self.assertEqual(_digit(0, 123.4), 1)
        self.assertEqual(_digit(0, 0.045), 4)
        self.assertIsNone(_digit(0, 0))

    def test_get_second_digit(self):
        """Verifica extracao do segundo digito significativo em valores positivos e negativos."""
        self.assertEqual(_digit(1, 123.4), 2)
        self.assertEqual(_digit(1, -45.6), 5)
        self.assertIsNone(_digit(1, 0))

    def test_get_first_two_digits(self):
        """Verifica extracao dos dois primeiros digitos significativos para valores validos."""
        self.assertEqual(_digit(2, 123.4), 12)
        self.assertEqual(_digit(2, 0.456), 45)
        self.assertIsNone(_digit(2, 0))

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
        self.assertIsNone(_digit(0, np.nan))
        self.assertIsNone(_digit(1, np.nan))
        self.assertIsNone(_digit(2, np.nan))

        self.assertEqual(_digit(0, 0.000045), 4)
        self.assertEqual(_digit(1, 0.000045), 5)
        self.assertEqual(_digit(2, 0.000045), 45)

    def test_evaluate_mad_boundary_is_inclusive_upper_limit(self):
        # Para tipo_teste_1, o limite superior da primeira faixa deve ser inclusivo.
        self.assertEqual(benford._evaluate_mad(0.006, 1), "OK")

    def test_second_digit_expected_is_exact_marginal(self):
        """P(2o digito = d) e a marginal exata da distribuicao conjunta dos dois primeiros digitos."""
        joint = benford._benford_first_second_digits_expected()
        second = benford._benford_second_digit_expected()
        for d in range(10):
            marginal = sum(joint[10 * k + d] for k in range(1, 10))
            self.assertAlmostEqual(second[d], marginal, places=15)
        doc = benford._benford_second_digit_expected.__doc__ or ""
        self.assertNotIn("Aproxima", doc)

    def test_test_specs_are_type_first_value_and_size(self):
        """TEST_SPECS = (tipo_teste, primeiro valor do dominio, tamanho); gl = tamanho - 1."""
        self.assertEqual(benford.TEST_SPECS, [(1, 1, 9), (2, 0, 10), (12, 10, 90)])
        for tipo, first_value, size in benford.TEST_SPECS:
            expected = {1: benford._benford_first_digit_expected, 2: benford._benford_second_digit_expected, 12: benford._benford_first_second_digits_expected}[tipo]()
            self.assertEqual(sorted(expected), list(range(first_value, first_value + size)))

    def test_dead_scalar_digit_helpers_removed(self):
        for name in ("_get_first_digit", "_get_second_digit", "_get_first_two_digits"):
            self.assertFalse(hasattr(benford, name), name)

    def test_uniform_two_digit_distribution_is_nonconforming(self):
        """Distribuicao uniforme nos dois primeiros digitos (MAD ~0.006) nao pode ser OK (limites Nigrini 2012)."""
        expected = np.array([benford._benford_first_second_digits_expected()[d] for d in range(10, 100)])
        mad = float(np.mean(np.abs(np.full(90, 1.0 / 90.0) - expected)))
        self.assertEqual(benford._evaluate_mad(mad, 12, n=100_000), "At\u00edpico")


class TestBenfordDigitExtractionExact(unittest.TestCase):
	CASES = {
		0.47: (4, 7, 47),
		0.57: (5, 7, 57),
		0.83: (8, 3, 83),
		10.0: (1, 0, 10),
		1e16: (1, 0, 10),
		-45.6: (4, 5, 45),
		-0.83: (8, 3, 83),
		123.4: (1, 2, 12),
		0.001: (1, 0, 10),
		0.000045: (4, 5, 45),
		99.99: (9, 9, 99),
		1234567.89: (1, 2, 12),
	}

	def test_scalar_extraction_is_exact(self):
		for value, (d1, d2, d12) in self.CASES.items():
			self.assertEqual(_digit(0, value), d1, msg=value)
			self.assertEqual(_digit(1, value), d2, msg=value)
			self.assertEqual(_digit(2, value), d12, msg=value)
		for invalid in (0, 0.0, -0.0, np.nan, None, np.inf, -np.inf):
			self.assertIsNone(_digit(0, invalid), msg=invalid)
			self.assertIsNone(_digit(1, invalid), msg=invalid)
			self.assertIsNone(_digit(2, invalid), msg=invalid)

	def test_vectorized_matches_scalar(self):
		rng = np.random.default_rng(5)
		random_values = np.round(rng.normal(0.0, 1000.0, 2000), 2)
		fixed = np.array(list(self.CASES.keys()) + [0.0, np.nan, np.nan, 5.0, 0.5, -0.5], dtype=np.float64)
		values = np.concatenate([fixed, random_values])
		out = benford._extract_digits_vectorized(values)
		for key, position in (("first_digit", 0), ("second_digit", 1), ("first_two_digits", 2)):
			expected = np.array([(-1 if _digit(position, v) is None else _digit(position, v)) for v in values], dtype=np.int64)
			self.assertTrue(np.array_equal(out[key], expected), msg=key)
		self.assertEqual(len(benford._extract_digits_vectorized(np.array([], dtype=np.float64))["first_digit"]), 0)


class TestBenfordGroupStatistics(unittest.TestCase):
	def test_zeros_and_nan_out_of_denominator_and_n_recorded(self):
		import pandas as pd

		values = np.array([0.0, np.nan, 12.3, 15.0, 27.0, 0.0, 31.0], dtype=np.float64)
		digits = benford._extract_digits_vectorized(values)
		valid = digits["first_digit"] >= 0
		group_id = np.zeros(values.shape, dtype=np.int64)
		expected = {
			1: np.array([benford._benford_first_digit_expected()[d] for d in range(1, 10)]),
			2: np.array([benford._benford_second_digit_expected()[d] for d in range(0, 10)]),
			12: np.array([benford._benford_first_second_digits_expected()[d] for d in range(10, 100)]),
		}
		stats = benford._compute_group_statistics(group_id=group_id, digits=digits, valid=valid, n_groups=1, expected_by_test=expected)
		self.assertEqual(int(stats[1]["n"][0]), 4)
		# 4 valores validos: 1, 1, 2, 3 -> freq(1) = 0.5 (zeros/NaN fora do denominador)
		self.assertAlmostEqual(float(stats[1]["freq_real"][0, 0]), 0.5)
		self.assertAlmostEqual(float(stats[1]["freq_real"][0].sum()), 1.0)
		self.assertAlmostEqual(float(stats[12]["freq_real"][0].sum()), 1.0)
		keys_df = pd.DataFrame({"emp": ["E1"], "no_conta_1d": ["1"]})
		frame = benford._build_frequency_frame(keys_df, stats)
		self.assertEqual(list(frame.columns), ["emp", "no_conta_1d", "tipo_teste", "digito", "freq_real", "freq_esperada", "n"])
		self.assertEqual(len(frame), 9 + 10 + 90)
		self.assertEqual(frame["tipo_teste"].tolist()[:9], [1] * 9)
		self.assertTrue((frame["n"] == 4).all())
		results = benford._build_results_json(keys_df, stats)
		block = results["E1_1"][1]
		self.assertEqual(set(block.keys()), {"tipo_teste", "n", "df", "calc_x2", "x2_0.01", "x2_0.05", "mad", "mad_result"})
		self.assertEqual(block["mad_result"], "insuficiente")

	def test_group_with_only_zeros_is_not_atypical(self):
		import pandas as pd

		values = np.array([0.0, 0.0, 0.0], dtype=np.float64)
		digits = benford._extract_digits_vectorized(values)
		valid = digits["first_digit"] >= 0
		expected = {
			1: np.array([benford._benford_first_digit_expected()[d] for d in range(1, 10)]),
			2: np.array([benford._benford_second_digit_expected()[d] for d in range(0, 10)]),
			12: np.array([benford._benford_first_second_digits_expected()[d] for d in range(10, 100)]),
		}
		stats = benford._compute_group_statistics(group_id=np.zeros(3, dtype=np.int64), digits=digits, valid=valid, n_groups=1, expected_by_test=expected)
		self.assertEqual(int(stats[1]["n"][0]), 0)
		results = benford._build_results_json(pd.DataFrame({"emp": ["E"], "no_conta_1d": ["2"]}), stats)
		self.assertEqual(results["E_2"][1]["mad_result"], "insuficiente")
		self.assertNotEqual(results["E_2"][1]["mad_result"], "At\u00edpico")

	def test_evaluate_mad_insufficient_below_min_n(self):
		from config import BENFORD_MIN_N

		self.assertEqual(benford._evaluate_mad(0.5, 1, n=BENFORD_MIN_N["tipo_teste_1"] - 1), "insuficiente")
		self.assertEqual(benford._evaluate_mad(0.5, 1, n=BENFORD_MIN_N["tipo_teste_1"]), "At\u00edpico")
		# limites de Nigrini (2012) para os dois primeiros digitos: 0.0012 / 0.0018 / 0.0022
		self.assertEqual(benford._evaluate_mad(0.001, 12, n=BENFORD_MIN_N["tipo_teste_12"]), "OK")
		self.assertEqual(benford._evaluate_mad(0.005, 12, n=BENFORD_MIN_N["tipo_teste_12"]), "At\u00edpico")
		self.assertEqual(benford._evaluate_mad(0.005, 1), "OK")


class TestBenfordMainEndToEnd(unittest.TestCase):
	def test_main_writes_outputs_with_n_and_min_n_rule(self):
		import json
		import tempfile
		import pandas as pd

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			ledger = tmp / "lanc_contabeis_sap.parquet"
			rng = np.random.default_rng(1)
			n_big = 1200
			big_values = np.round(np.exp(rng.uniform(0.0, 10.0, n_big)), 2)
			df = pd.DataFrame(
				{
					"emp": ["E1"] * n_big + ["E2"] * 5 + ["E3"] * 2,
					"no_conta": ["11111"] * n_big + ["22222"] * 5 + [None, "  "],
					"data_lancto": pd.to_datetime(["2025-06-01"] * (n_big + 5) + ["2025-06-02", "2025-06-03"]),
					"mont_mi": np.concatenate([big_values, np.array([0.47, 0.0, np.nan, 10.0, -3.5]), np.array([1.0, 2.0])]),
					"extra_col": 1,
				}
			)
			df.to_parquet(ledger, index=False)
			artifacts = tmp / "model_artifacts"
			out_dir = tmp / "output"
			with (
				patch("models._benford.RAW_LEDGER_PATH", ledger),
				patch("models._benford.START_TRAIN", "2025-01-01"),
				patch("models._benford.END_SCORE", "2025-12-31"),
				patch("models._benford.OUTPUT_DIR", out_dir),
				patch("models._benford.MODEL_ARTIFACTS_DIR", artifacts),
				patch("models._benford.BENFORD_OUTPUT_CSV_PATH", out_dir / "benford.csv"),
				patch("models._benford.BENFORD_OUTPUT_PARQUET_PATH", out_dir / "benford.parquet"),
				patch("models._benford.BENFORD_RESULT_JSON_PATH", artifacts / "result_benford.json"),
				patch("models._benford.log_execution_event"),
			):
				import contextlib
				import io

				stdout = io.StringIO()
				with contextlib.redirect_stdout(stdout):
					benford.main()
			printed = [line.strip() for line in stdout.getvalue().splitlines()]
			# sem prints de depuracao (so os caminhos gravados e os resumos)
			for debug_line in ("CSV", "Parquet", "JSON", "Salvando resultados..."):
				self.assertNotIn(debug_line, printed)
			self.assertTrue(any(line.startswith("CSV: ") for line in printed))

			self.assertTrue(artifacts.is_dir())
			parquet = pd.read_parquet(out_dir / "benford.parquet")
			self.assertEqual(list(parquet.columns), ["emp", "no_conta_1d", "tipo_teste", "digito", "freq_real", "freq_esperada", "n"])
			# no_conta NA/vazio nao forma grupo: somente E1_1 e E2_2
			self.assertEqual(sorted(set(zip(parquet["emp"], parquet["no_conta_1d"]))), [("E1", "1"), ("E2", "2")])
			results = json.loads((artifacts / "result_benford.json").read_text(encoding="utf-8"))
			self.assertEqual(sorted(results.keys()), ["E1_1", "E2_2"])
			self.assertEqual(results["E2_2"]["1"]["n"], 3)  # 0.47, 10.0, -3.5 (zero e NaN excluidos)
			self.assertEqual(results["E2_2"]["1"]["mad_result"], "insuficiente")
			self.assertEqual(results["E1_1"]["1"]["n"], n_big)
			self.assertNotEqual(results["E1_1"]["1"]["mad_result"], "insuficiente")
			self.assertNotEqual(results["E1_1"]["12"]["mad_result"], "insuficiente")
			csv_text = (out_dir / "benford.csv").read_text(encoding="utf-8").splitlines()[0]
			self.assertEqual(csv_text, "emp;no_conta_1d;tipo_teste;digito;freq_real;freq_esperada;n")


class TestBenfordMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_raw_ledger_missing(self):
        with patch("models._benford.RAW_LEDGER_PATH", Path("/nonexistent/ledger.parquet")):
            with self.assertRaises(FileNotFoundError):
                benford.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



