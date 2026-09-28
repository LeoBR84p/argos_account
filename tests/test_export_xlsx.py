import io
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import export_xlsx as ex  # noqa: E402


def _make_sqlite(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute(
        "create table base(id integer, emp text, data_lancto text, data_entrada text, no_doc integer, no_conta integer,"
        " conta_contr integer, mont_mi real, tipo_doc text, usuario text, nome text, cpf text, area text,"
        " nome_lotacao text, descricao text)"
    )
    conn.executemany(
        "insert into base values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (1, "BNDE", "2026-01-10", "2026-01-12 10:00:00", 500, 2100150001, 1100100001, 1234.5, "SA", "u1", "Ana", "000",
             "AREA1", "AA/BB/CC", "Pagamento fornecedor"),
            (2, "BNDE", "2026-02-03", "2026-02-03", 500, 2100150002, None, -10.0, "KR", "u2", "Bia", "111",
             "AREA2", "AA/BB", "Estorno"),
            (3, "BNDE", "2026-02-04", "2026-02-04", 501, 2100150003, None, 5.0, "KR", "u3", "Cid", "222",
             "AREA3", "XX", "Nao exportado"),
        ],
    )
    # view com REGEXP, como a view real (a funcao precisa ser registrada na conexao)
    conn.execute(
        "create view lanctos_with_area_and_nature as select *, REGEXP('[^/]+', nome_lotacao, 0) as lot1 from base"
    )
    conn.commit()
    conn.close()


def _make_report(path: Path, ids: list[str]) -> None:
    rows = {
        "1": ("BNDE", "500", "AA/BB", "2100150001", "1100100001", 1234.5, "Motivo doc 500", "iqr, lof"),
        "2": ("BNDE", "500", "AA/BB", "2100150002", "", -10.0, "Motivo doc 500", "ecod"),
        "99": ("BNDE", "900", "ZZ", "2100159999", "", 1.0, "Sem par na view", "knn"),
    }
    df = pd.DataFrame(
        [
            {"id": i, "emp": rows[i][0], "no_doc": rows[i][1], "unidade": rows[i][2], "no_conta": rows[i][3],
             "conta_contr": rows[i][4], "mont_mi": rows[i][5], "motivo_atipicidade": rows[i][6],
             "modelos_detectaram": rows[i][7], "data_lancto": "10/01/2026"}
            for i in ids
        ]
    )
    df.to_parquet(path, index=False)


def _make_ledger(path: Path) -> None:
    pd.DataFrame(
        {
            "emp": ["BNDE", "BNDE", "BNDE"],
            "ano": ["2026", "2025", "2024"],
            "conta_do_razao": ["2100150001", "2100150002", "2100150002"],
            "no_conta_5d": ["21001", "21001", "21001"],
            "descricao": ["Fornecedores", "Provisoes 2025", "Provisoes 2024"],
        }
    ).to_parquet(path, index=False)


class TestExportXlsx(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.analyze = base / "output" / "analyze"
        self.analyze.mkdir(parents=True)
        self.output = base / "output"
        self.db = base / "x.sqlite"
        self.ledger = base / "general_ledger.parquet"
        _make_sqlite(self.db)
        _make_ledger(self.ledger)
        self.report = self.analyze / "analyze_ia_report_202601_202606.parquet"
        _make_report(self.report, ["1", "2", "99"])
        self.patches = [
            patch.object(ex, "ANALYZE_DIR", self.analyze),
            patch.object(ex, "OUTPUT_DIR", self.output),
            patch.object(ex, "GENERAL_LEDGER_PATH", self.ledger),
            patch.object(ex, "log_execution_event"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _run(self, *extra: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = ex.main(["--db", str(self.db), *extra])
        return rc, out.getvalue(), err.getvalue()

    def test_xlsx_has_requested_columns_and_values(self):
        rc, out, err = self._run()
        self.assertEqual(rc, 0)
        path = self.output / "relatorio_202601_202606.xlsx"
        self.assertTrue(path.exists())
        ws = load_workbook(path).active
        rows = list(ws.iter_rows(values_only=True))
        self.assertEqual(list(rows[0]), ex.OUTPUT_COLUMNS)
        by_id = {r[0]: dict(zip(ex.OUTPUT_COLUMNS, r)) for r in rows[1:]}
        self.assertEqual(set(by_id), {"1", "2", "99"})
        r1 = by_id["1"]
        self.assertEqual(r1["data_lancto"], datetime(2026, 1, 10))
        self.assertEqual(r1["data_entrada"], datetime(2026, 1, 12, 10, 0))
        self.assertEqual((r1["tipo_doc"], r1["user"], r1["nome_user"], r1["area"], r1["lotacao"]),
                         ("SA", "u1", "Ana", "AREA1", "AA/BB/CC"))
        self.assertEqual(r1["mont_mi"], 1234.5)
        self.assertEqual(r1["no_conta"], "2100150001")
        self.assertEqual(r1["nome_conta"], "Fornecedores")  # mesmo emp e ano
        self.assertEqual(r1["descricao"], "Pagamento fornecedor")
        self.assertEqual(r1["conta_contrapartida"], "1100100001")
        self.assertEqual(r1["motivo_atipicidade_LLM"], "Motivo doc 500")
        self.assertEqual(r1["unidade"], "AA/BB")
        self.assertEqual(r1["modelos_detectaram"], "iqr, lof")
        # sem nome em 2026 -> ano mais recente da conta (2025)
        self.assertEqual(by_id["2"]["nome_conta"], "Provisoes 2025")
        self.assertIsNone(by_id["2"]["conta_contrapartida"])
        # formatos
        self.assertEqual(ws.cell(row=2, column=ex.OUTPUT_COLUMNS.index("data_lancto") + 1).number_format, "DD/MM/YYYY")
        self.assertEqual(ws.cell(row=2, column=ex.OUTPUT_COLUMNS.index("mont_mi") + 1).number_format, "#,##0.00")
        self.assertEqual(ws.freeze_panes, "A2")
        # id sem par na view: linha mantida, aviso
        self.assertIn("1 id(s) do relatorio sem correspondencia", err)
        self.assertIsNone(by_id["99"]["user"])
        # linha nao exportada no relatorio nao entra
        self.assertNotIn("3", by_id)

    def test_missing_view_column_fails_clearly(self):
        conn = sqlite3.connect(self.db)
        conn.execute("drop view lanctos_with_area_and_nature")
        conn.execute("create view lanctos_with_area_and_nature as select id, emp from base")
        conn.commit()
        conn.close()
        with self.assertRaisesRegex(ValueError, "sem as colunas"):
            self._run()

    def test_skip_if_stale_when_input_csv_is_newer(self):
        csv = self.output / "analyze_ia_202601_202606.csv"
        csv.write_text("x", encoding="utf-8")
        later = time.time() + 10
        os.utime(csv, (later, later))
        rc, out, _ = self._run("--skip-if-stale")
        self.assertEqual(rc, 0)
        self.assertIn("export_xlsx pulado", out)
        self.assertFalse((self.output / "relatorio_202601_202606.xlsx").exists())

    def test_no_report_fails_without_skip_flag(self):
        self.report.unlink()
        rc, _, err = self._run()
        self.assertEqual(rc, 1)
        self.assertIn("nenhum relatorio", err)

    def test_splits_sheets_over_excel_limit(self):
        with patch.object(ex, "EXCEL_MAX_ROWS", 2):
            rc, out, _ = self._run()
        self.assertEqual(rc, 0)
        wb = load_workbook(self.output / "relatorio_202601_202606.xlsx")
        self.assertEqual(wb.sheetnames, ["lancamentos_1", "lancamentos_2"])
        self.assertEqual(sum(ws.max_row - 1 for ws in wb.worksheets), 3)


if __name__ == "__main__":
    unittest.main()
