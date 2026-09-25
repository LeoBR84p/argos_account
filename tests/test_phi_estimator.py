"""Testes da estimativa de phi a partir do registro de revisoes do piloto."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import phi_estimator as pe  # noqa: E402


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(["no_doc;erro;data_revisao;analista;observacao", *lines]) + "\n", encoding="utf-8")
    return path


class TestPhiEstimator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="phi_"))
        self.path = self.tmp / "revisoes.csv"

    def test_no_file_uses_prior_025(self) -> None:
        est = pe.resolve_phi(None, self.tmp / "nao_existe.csv")
        self.assertEqual(est.source, "prior")
        self.assertAlmostEqual(est.phi, 0.25)
        self.assertEqual(est.n_reviewed, 0)
        self.assertLess(est.interval_low, 0.25)
        self.assertGreater(est.interval_high, 0.25)

    def test_formula_and_interval_shrink(self) -> None:
        lines = [f"{i};{'sim' if i < 10 else 'nao'};01/05/2026;ana;" for i in range(40)]
        est = pe.resolve_phi(None, _write(self.path, lines))
        self.assertEqual((est.n_reviewed, est.n_errors), (40, 10))
        self.assertAlmostEqual(est.phi, (10 + 1) / (40 + 4))
        prior = pe.resolve_phi(None, self.tmp / "x.csv")
        self.assertLess(est.interval_high - est.interval_low, prior.interval_high - prior.interval_low)

    def test_tokens_pending_and_duplicates(self) -> None:
        lines = [
            "100;Sim;01/05/2026;ana;",
            "100.0;não;10/05/2026;bia;revisto",  # mesmo no_doc; ultima revisao (por data) vale
            "200;ERRO;02/05/2026;ana;",
            "300;legítimo;02/05/2026;ana;",
            "400;;;ana;pendente",
            "500;1;;;",
            "600;0;;;",
        ]
        reviews, pending = pe.load_reviews(_write(self.path, lines))
        got = dict(zip(reviews["no_doc"], reviews["erro"]))
        self.assertEqual(got, {"100": False, "200": True, "300": False, "500": True, "600": False})
        self.assertEqual(pending, 1)

    def test_invalid_value_raises_with_line(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            pe.load_reviews(_write(self.path, ["1;talvez;;;"]))
        self.assertIn("linha 2", str(ctx.exception))

    def test_missing_columns_raises(self) -> None:
        self.path.write_text("documento;resultado\n1;sim\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            pe.load_reviews(self.path)

    def test_cli_value_overrides(self) -> None:
        _write(self.path, ["1;sim;;;"])
        est = pe.resolve_phi(0.4, self.path)
        self.assertEqual((est.source, est.phi), ("cli", 0.4))
        self.assertIn("--phi", est.describe())

    def test_init_does_not_overwrite(self) -> None:
        target = self.tmp / "sub" / "revisoes.csv"
        self.assertTrue(pe.init_reviews_file(target))
        target.write_text(target.read_text(encoding="utf-8") + "1;sim;;;\n", encoding="utf-8")
        self.assertFalse(pe.init_reviews_file(target))
        self.assertIn("1;sim", target.read_text(encoding="utf-8"))
        self.assertEqual(list(pd.read_csv(target, sep=";").columns), pe.REVIEW_COLUMNS)

    def test_invalid_prior_raises(self) -> None:
        with self.assertRaises(ValueError):
            pe.estimate_phi(pd.DataFrame(columns=["no_doc", "erro"]), prior_errors=0.0)

    def test_main_prints_estimate(self) -> None:
        with patch("builtins.print") as mocked:
            self.assertEqual(pe.main(["--path", str(self.tmp / "vazio.csv")]), 0)
        self.assertIn("phi = 0.2500", " ".join(str(c.args[0]) for c in mocked.call_args_list))


    def test_iso_and_ddmm_dates_parsed_by_format(self) -> None:
        dates = pe._parse_review_dates(pd.Series(["2026-03-04", "04/03/2026", "2026-03-04 10:30:00", "", "lixo"]))
        self.assertEqual(dates.iloc[0], pd.Timestamp("2026-03-04"))
        self.assertEqual(dates.iloc[1], pd.Timestamp("2026-03-04"))
        self.assertEqual(dates.iloc[2], pd.Timestamp("2026-03-04 10:30:00"))
        self.assertTrue(pd.isna(dates.iloc[3]) and pd.isna(dates.iloc[4]))

    def test_latest_review_with_mixed_iso_and_ddmm(self) -> None:
        """ISO com dayfirst=True virava 2026-12-05 (ou NaT) e a revisao de 20/05 deixava de ser a ultima."""
        lines = [
            "100;sim;2026-05-12;ana;",   # 12 de maio (ISO)
            "100;nao;20/05/2026;bia;",   # 20 de maio (dd/mm): a ultima
            "200;nao;2026-05-12;ana;",
            "200;sim;01/05/2026;bia;",   # 1 de maio: anterior ao ISO
        ]
        reviews, _pending = pe.load_reviews(_write(self.path, lines))
        got = dict(zip(reviews["no_doc"], reviews["erro"]))
        self.assertEqual(got, {"100": False, "200": False})

    def test_same_no_doc_in_two_companies_counts_twice(self) -> None:
        """Auditoria (phi_emp.py): chave so no_doc fundia 0001/123 (erro) e 0002/123 (legitimo) num documento."""
        self.path.write_text(
            "emp;no_doc;erro;data_revisao;analista;observacao\n"
            "0001;123;1;2026-09-01;ana;erro real\n"
            "0002;123;0;2026-09-02;ana;legitimo\n"
            "0001;456;0;2026-09-02;ana;\n"
            "0002;456;;;ana;pendente\n",
            encoding="utf-8",
        )
        with patch("builtins.print") as mocked:
            reviews, pending = pe.load_reviews(self.path)
        mocked.assert_not_called()
        got = {(e, d): v for e, d, v in zip(reviews["emp"], reviews["no_doc"], reviews["erro"])}
        self.assertEqual(got, {("0001", "123"): True, ("0002", "123"): False, ("0001", "456"): False})
        self.assertEqual(pending, 1)  # 0002/456 pendente e distinto de 0001/456 (decidido)
        est = pe.estimate_phi(reviews, n_pending=pending)
        self.assertEqual((est.n_reviewed, est.n_errors), (3, 1))
        self.assertAlmostEqual(est.phi, 2 / 7)

    def test_legacy_register_without_emp_warns_and_keys_by_no_doc(self) -> None:
        _write(self.path, ["123;1;2026-09-01;ana;", "123;0;2026-09-02;ana;", "456;0;2026-09-02;ana;"])
        with patch("builtins.print") as mocked:
            reviews, _pending = pe.load_reviews(self.path)
        printed = " ".join(str(c.args[0]) for c in mocked.call_args_list)
        self.assertIn("sem a coluna 'emp'", printed)
        self.assertEqual(len(reviews), 2)
        self.assertEqual(set(reviews["emp"]), {""})

    def test_init_header_has_emp(self) -> None:
        target = self.tmp / "novo.csv"
        self.assertTrue(pe.init_reviews_file(target))
        self.assertEqual(target.read_text(encoding="utf-8").splitlines()[0], "emp;no_doc;erro;data_revisao;analista;observacao")

if __name__ == "__main__":
    unittest.main()
