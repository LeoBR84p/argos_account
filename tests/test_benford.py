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


def _ledger_frame(rows: list[tuple[str, str | None, str, float]]):
	import pandas as pd

	return pd.DataFrame(
		{
			"emp": [r[0] for r in rows],
			"no_conta": [r[1] for r in rows],
			"data_lancto": pd.to_datetime([r[2] for r in rows]),
			"mont_mi": np.array([r[3] for r in rows], dtype=np.float64),
			"extra_col": 1,
		}
	)


def _rows(emp: str, conta: str | None, date: str, values) -> list[tuple[str, str | None, str, float]]:
	return [(emp, conta, date, float(v)) for v in values]


class _BenfordRunMixin:
	"""Executa benford.main num diretorio isolado com janelas de treino/score configuraveis."""

	TRAIN = ("2025-01-01", "2025-12-31")
	SCORE = ("2026-04-01", "2026-04-30")

	def _paths(self, tmp: Path) -> dict[str, Path]:
		return {
			"ledger": tmp / "lanc_contabeis_sap.parquet",
			"artifacts": tmp / "model_artifacts",
			"out": tmp / "output",
		}

	def _run(self, tmp: Path, *, score=None, train=None, score_only=False, train_only=False) -> str:
		import contextlib
		import io

		paths = self._paths(tmp)
		start_train, end_train = train or self.TRAIN
		start_score, end_score = score or self.SCORE
		stdout = io.StringIO()
		with (
			patch("models._benford.RAW_LEDGER_PATH", paths["ledger"]),
			patch("models._benford.START_TRAIN", start_train),
			patch("models._benford.END_TRAIN", end_train),
			patch("models._benford.START_SCORE", start_score),
			patch("models._benford.END_SCORE", end_score),
			patch("models._benford.OUTPUT_DIR", paths["out"]),
			patch("models._benford.MODEL_ARTIFACTS_DIR", paths["artifacts"]),
			patch("models._benford.BENFORD_OUTPUT_CSV_PATH", paths["out"] / "benford.csv"),
			patch("models._benford.BENFORD_OUTPUT_PARQUET_PATH", paths["out"] / "benford.parquet"),
			patch("models._benford.BENFORD_SCORE_JSON_PATH", paths["out"] / "benford_score.json"),
			patch("models._benford.BENFORD_RESULT_JSON_PATH", paths["artifacts"] / "result_benford.json"),
			patch("models._benford.log_execution_event"),
			contextlib.redirect_stdout(stdout),
		):
			benford.main(score_only=score_only, train_only=train_only)
		return stdout.getvalue()

	def _reference(self, tmp: Path) -> dict:
		import json

		data = json.loads((self._paths(tmp)["artifacts"] / "result_benford.json").read_text(encoding="utf-8"))
		data.pop("created_at")
		return data

	@staticmethod
	def _dataset(rng_seed: int = 1, *, with_score: bool = True):
		"""Treino (2025): E1/1 grande (log-uniforme) e E2/2 pequeno; intervalo (2026-02) e score (2026-04)
		com distribuicoes diferentes. E4/4 so existe no score."""
		import pandas as pd

		rng = np.random.default_rng(rng_seed)
		big = np.round(np.exp(rng.uniform(0.0, 10.0, 1200)), 2)
		rows = _rows("E1", "11111", "2025-06-01", big)
		rows += _rows("E2", "22222", "2025-06-01", [0.47, 0.0, np.nan, 10.0, -3.5])
		rows += [("E3", None, "2025-06-02", 1.0), ("E3", "  ", "2025-06-03", 2.0)]
		if with_score:
			rows += _rows("E1", "11111", "2026-02-15", [9.1] * 500)  # entre treino e score: ignorado por ambos
			rows += _rows("E1", "11111", "2026-04-10", [7.5] * 350 + [8.25] * 50)
			rows += _rows("E2", "22222", "2026-04-11", [0.47, 10.0, -3.5])
			rows += _rows("E4", "44444", "2026-04-12", [1.0, 2.0])
		return _ledger_frame(rows)


class TestBenfordMainEndToEnd(_BenfordRunMixin, unittest.TestCase):
	def test_default_writes_train_reference_and_score_outputs(self):
		import json
		import tempfile
		import pandas as pd

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			stdout = self._run(tmp)
			printed = [line.strip() for line in stdout.splitlines()]
			for debug_line in ("CSV", "Parquet", "JSON", "Salvando resultados..."):
				self.assertNotIn(debug_line, printed)
			self.assertTrue(any(line.startswith("CSV: ") for line in printed))

			artifacts = self._paths(tmp)["artifacts"]
			out_dir = self._paths(tmp)["out"]
			reference = json.loads((artifacts / "result_benford.json").read_text(encoding="utf-8"))
			self.assertEqual(reference["score_only_schema_version"], benford.SCORE_ONLY_SCHEMA_VERSION)
			self.assertEqual(reference["train_window"], {"start": "2025-01-01", "end": "2025-12-31"})
			# no_conta NA/vazio nao forma grupo; E4 so existe no score
			self.assertEqual(sorted(reference["groups"]), ["E1_1", "E2_2"])
			self.assertEqual(reference["groups"]["E2_2"]["1"]["n"], 3)  # 0.47, 10.0, -3.5 (zero e NaN excluidos)
			self.assertEqual(reference["groups"]["E2_2"]["1"]["mad_result"], "insuficiente")
			self.assertEqual(reference["groups"]["E1_1"]["1"]["n"], 1200)
			self.assertNotEqual(reference["groups"]["E1_1"]["12"]["mad_result"], "insuficiente")
			self.assertEqual(len(reference["groups"]["E1_1"]["12"]["freq_real"]), 90)

			parquet = pd.read_parquet(out_dir / "benford.parquet")
			self.assertEqual(
				list(parquet.columns),
				["emp", "no_conta_1d", "tipo_teste", "digito", "freq_real", "freq_esperada", "n", "freq_treino", "n_treino"],
			)
			self.assertEqual(sorted(set(zip(parquet["emp"], parquet["no_conta_1d"]))), [("E1", "1"), ("E2", "2"), ("E4", "4")])
			e1 = parquet[(parquet["emp"] == "E1") & (parquet["tipo_teste"] == 1)]
			self.assertTrue((e1["n"] == 400).all())  # so o periodo de score (2026-02 fora)
			self.assertTrue((e1["n_treino"] == 1200).all())
			self.assertAlmostEqual(float(e1.loc[e1["digito"] == 7, "freq_real"].iloc[0]), 350 / 400)
			e4 = parquet[parquet["emp"] == "E4"]
			self.assertTrue(e4["freq_treino"].isna().all())
			self.assertTrue((e4["n_treino"] == 0).all())
			csv_text = (out_dir / "benford.csv").read_text(encoding="utf-8").splitlines()[0]
			self.assertEqual(csv_text, "emp;no_conta_1d;tipo_teste;digito;freq_real;freq_esperada;n;freq_treino;n_treino")

			score = json.loads((out_dir / "benford_score.json").read_text(encoding="utf-8"))
			self.assertEqual(score["score_window"], {"start": "2026-04-01", "end": "2026-04-30"})
			self.assertEqual(score["train_window"], reference["train_window"])
			g1 = score["groups"]["E1_1"]["1"]
			self.assertEqual(g1["n"], 400)
			self.assertEqual(g1["n_treino"], 1200)
			self.assertEqual(g1["mad_result"], "At\u00edpico")
			self.assertEqual(g1["mad_treino"], reference["groups"]["E1_1"]["1"]["mad"])
			self.assertAlmostEqual(g1["delta_mad"], g1["mad"] - g1["mad_treino"])
			self.assertGreater(g1["mad_vs_treino"], 0.0)
			# E2: mesmos valores validos no treino e no score -> sem mudanca vs treino
			self.assertAlmostEqual(score["groups"]["E2_2"]["1"]["mad_vs_treino"], 0.0)
			self.assertAlmostEqual(score["groups"]["E2_2"]["1"]["delta_mad"], 0.0)
			self.assertFalse(score["groups"]["E4_4"]["tem_referencia_treino"])
			self.assertIsNone(score["groups"]["E4_4"]["1"]["mad_vs_treino"])
			self.assertTrue(score["groups"]["E1_1"]["tem_referencia_treino"])

	def test_train_window_ignores_score_and_gap_data(self):
		import tempfile

		with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
			self._dataset(with_score=True).to_parquet(self._paths(Path(tmp_a))["ledger"], index=False)
			self._dataset(with_score=False).to_parquet(self._paths(Path(tmp_b))["ledger"], index=False)
			self._run(Path(tmp_a), train_only=True)
			self._run(Path(tmp_b), train_only=True)
			self.assertEqual(self._reference(Path(tmp_a)), self._reference(Path(tmp_b)))
			self.assertNotIn("E4_4", self._reference(Path(tmp_a))["groups"])

	def test_changing_score_window_does_not_change_artifact(self):
		import tempfile

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			self._run(tmp, score=("2026-04-01", "2026-04-30"))
			first = self._reference(tmp)
			self._run(tmp, score=("2026-02-01", "2026-04-30"))
			self.assertEqual(self._reference(tmp), first)
			self._run(tmp, score=("2025-06-01", "2025-06-30"))
			self.assertEqual(self._reference(tmp), first)

	def test_score_only_reproduces_default_and_never_writes_artifacts(self):
		import tempfile

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			self._run(tmp)
			out_dir = self._paths(tmp)["out"]
			names = ["benford.csv", "benford.parquet", "benford_score.json"]
			default_bytes = {name: (out_dir / name).read_bytes() for name in names}
			for name in names:
				(out_dir / name).unlink()
			artifacts = self._paths(tmp)["artifacts"]
			before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in artifacts.iterdir()}
			stdout = self._run(tmp, score_only=True)
			self.assertIn("Score (artefato:", stdout)
			after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in artifacts.iterdir()}
			self.assertEqual(before, after)
			for name in ("benford.csv", "benford_score.json"):
				self.assertEqual((out_dir / name).read_bytes(), default_bytes[name], msg=name)
			import io
			import pandas as pd

			pd.testing.assert_frame_equal(
				pd.read_parquet(out_dir / "benford.parquet"),
				pd.read_parquet(io.BytesIO(default_bytes["benford.parquet"])),
			)

	def test_score_only_with_other_score_window_uses_same_reference(self):
		import json
		import tempfile

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			self._run(tmp, train_only=True)
			self._run(tmp, score=("2026-02-01", "2026-02-28"), score_only=True)
			score = json.loads((self._paths(tmp)["out"] / "benford_score.json").read_text(encoding="utf-8"))
			self.assertEqual(sorted(score["groups"]), ["E1_1"])
			self.assertEqual(score["groups"]["E1_1"]["1"]["n"], 500)
			self.assertEqual(score["groups"]["E1_1"]["1"]["n_treino"], 1200)

	def test_train_only_writes_only_reference(self):
		import tempfile

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			self._run(tmp, train_only=True)
			self.assertTrue((self._paths(tmp)["artifacts"] / "result_benford.json").exists())
			self.assertFalse(self._paths(tmp)["out"].exists())

	def test_score_only_without_artifact_raises_runtime_error(self):
		import tempfile

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			with self.assertRaises(RuntimeError) as ctx:
				self._run(tmp, score_only=True)
			self.assertIn("Reexecute o treino", str(ctx.exception))
			self.assertFalse(self._paths(tmp)["artifacts"].exists())
			self.assertFalse(self._paths(tmp)["out"].exists())

	def test_score_only_with_old_schema_raises_runtime_error(self):
		import json
		import tempfile

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			artifacts = self._paths(tmp)["artifacts"]
			artifacts.mkdir()
			# formato antigo: JSON plano grupo -> teste, sem versao de schema
			old = {"E1_1": {"1": {"tipo_teste": 1, "n": 10, "df": 8, "calc_x2": 1.0, "x2_0.01": 20.0, "x2_0.05": 15.0, "mad": 0.1, "mad_result": "insuficiente"}}}
			(artifacts / "result_benford.json").write_text(json.dumps(old), encoding="utf-8")
			with self.assertRaises(RuntimeError) as ctx:
				self._run(tmp, score_only=True)
			self.assertIn("score_only_schema_version=0", str(ctx.exception))
			self.assertFalse(self._paths(tmp)["out"].exists())

	def test_score_only_and_train_only_are_exclusive(self):
		with self.assertRaises(ValueError):
			benford.main(score_only=True, train_only=True)

	def test_train_failure_keeps_previous_reference_json(self):
		"""Falha no meio da escrita de result_benford.json deixa a referencia anterior intacta (temporario + os.replace)."""
		import json
		import tempfile

		def _failing_dump(obj, fp, **kwargs):
			fp.write('{"score_only_schema_version": 1, "gro')
			raise OSError("simulado: processo interrompido durante a escrita da referencia")

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			self._dataset().to_parquet(self._paths(tmp)["ledger"], index=False)
			self._run(tmp, train_only=True)
			artifacts = self._paths(tmp)["artifacts"]
			before = (artifacts / "result_benford.json").read_bytes()
			with patch.object(benford.json, "dump", side_effect=_failing_dump):
				with self.assertRaises(OSError):
					self._run(tmp, train_only=True, train=("2025-01-01", "2025-06-30"))
			self.assertEqual((artifacts / "result_benford.json").read_bytes(), before)
			self.assertEqual([p.name for p in artifacts.iterdir()], ["result_benford.json"])
			json.loads(before.decode("utf-8"))
			self._run(tmp, score_only=True)


class TestBenfordRecalibrateNoop(unittest.TestCase):
    """--recalibrate e no-op por paridade (Benford nao usa contamination): mensagem + evento JSON, sem ler entradas."""

    def test_recalibrate_is_noop_without_reading_panels_or_artifacts(self):
        import contextlib
        import io
        from unittest.mock import MagicMock as _MagicMock

        forbidden = AssertionError("--recalibrate nao deve ler paineis nem artefatos")
        stdout = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("models._benford.get_general_logger", return_value=_MagicMock()))
            log_mock = stack.enter_context(patch("models._benford.log_execution_event"))
            for target in ('models._benford._run_train', 'models._benford._run_score', 'models._benford._load_reference', 'models._benford._require_ledger'):
                stack.enter_context(patch(target, side_effect=forbidden))
            stack.enter_context(patch("builtins.open", side_effect=forbidden))
            stack.enter_context(patch("pandas.read_parquet", side_effect=forbidden))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            benford.main(recalibrate=True)
        out = stdout.getvalue()
        self.assertIn("Modo: recalibrate. Benford nao usa contamination (limite: faixas de MAD", out)
        self.assertIn("nada a fazer.", out)
        self.assertEqual(log_mock.call_count, 1)
        self.assertEqual(log_mock.call_args.kwargs["process_step"], "recalibrate - sem contamination (no-op)")
        self.assertIn("nao usa contamination", log_mock.call_args.kwargs["result"])

    def test_recalibrate_is_mutually_exclusive(self):
        for kwargs in ({"score_only": True}, {"train_only": True}, {"score_only": True, "train_only": True}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                benford.main(recalibrate=True, **kwargs)

    def test_cli_recalibrate_conflicts_with_other_modes(self):
        import subprocess
        import sys

        script = Path(__file__).resolve().parents[1] / "src" / "models" / "_benford.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--recalibrate", "--score-only"], capture_output=True, text=True, timeout=300
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--recalibrate", proc.stderr)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



