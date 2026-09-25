import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import general_ledger


class TestGeneralLedger(unittest.TestCase):
    def test_ensure_project_dirs(self):
        """Verifica criacao dos diretorios principais sem IO real."""
        with patch("pathlib.Path.mkdir") as mkdir_mock:
            general_ledger.ensure_project_dirs()
        self.assertGreaterEqual(mkdir_mock.call_count, 5)

    def test_build_general_ledger_from_sqlite(self):
        """Verifica extracao chunked do SQLite com unicidade por emp/ano/conta_do_razao."""
        fake_conn = MagicMock()

        # unica chamada execute: valida objeto sqlite_master (sem COUNT(*) previo)
        fake_conn.execute.side_effect = [MagicMock(fetchone=MagicMock(return_value=(1,)))]

        chunk = pd.DataFrame(
            {
                "emp": ["BNDE", "BNDE", "BNDE"],
                "ano": ["2025", "2025", "2025"],
                "conta_do_razao": ["2100150001", "2100150001", "2600100012"],
                "no_conta_5d": ["21001", "21001", "26001"],
                "descricao": ["Conta A", "Conta A", "Conta B"],
            }
        )

        def _fake_read_sql_query(query, conn, params=None, chunksize=None):
            if chunksize is not None:
                return iter([chunk])
            return pd.DataFrame()

        with (
            patch("general_ledger.Path.exists", return_value=True),
            patch("general_ledger.sqlite3.connect", return_value=fake_conn),
            patch("general_ledger.pd.read_sql_query", side_effect=_fake_read_sql_query),
            patch("general_ledger.pq.ParquetWriter") as writer_cls,
        ):
            writer = MagicMock()
            writer_cls.return_value = writer
            out_path, rows = general_ledger.build_general_ledger_from_sqlite(
                db_name="x.sqlite",
                date_from="01/01/2024",
                date_to="31/12/2025",
                chunk_size=100,
            )

        self.assertIsInstance(out_path, Path)
        self.assertEqual(rows, 2)
        self.assertTrue(writer.write_table.called)

    def test_prepare_output_columns_and_types(self):
        """Verifica tipagem final esperada para colunas do general ledger."""
        # Esse teste usa uma chamada curta e intercepta a tabela escrita.
        fake_conn = MagicMock()
        fake_conn.execute.side_effect = [MagicMock(fetchone=MagicMock(return_value=(1,)))]

        chunk = pd.DataFrame(
            {
                "emp": ["BNDE"],
                "ano": ["2025"],
                "conta_do_razao": ["2100150001.0"],
                "no_conta_5d": ["21001"],
                "descricao": ["Conta Exemplo"],
            }
        )

        written_tables = []

        class _Writer:
            def __init__(self, *args, **kwargs):
                pass

            def write_table(self, table):
                written_tables.append(table)

            def close(self):
                pass

        def _fake_read_sql_query(query, conn, params=None, chunksize=None):
            if chunksize is not None:
                return iter([chunk])
            return pd.DataFrame()

        with (
            patch("general_ledger.Path.exists", return_value=True),
            patch("general_ledger.sqlite3.connect", return_value=fake_conn),
            patch("general_ledger.pd.read_sql_query", side_effect=_fake_read_sql_query),
            patch("general_ledger.pq.ParquetWriter", _Writer),
        ):
            _out_path, _rows = general_ledger.build_general_ledger_from_sqlite(
                db_name="x.sqlite",
                date_from="01/01/2024",
                date_to="31/12/2025",
                chunk_size=100,
            )

        self.assertEqual(len(written_tables), 1)
        df_out = written_tables[0].to_pandas()
        self.assertEqual(list(df_out.columns), ["emp", "ano", "conta_do_razao", "no_conta_5d", "descricao"])
        self.assertEqual(str(df_out["emp"].dtype), "category")
        self.assertEqual(str(df_out["ano"].dtype), "category")
        self.assertEqual(str(df_out["conta_do_razao"].dtype), "category")
        self.assertEqual(str(df_out["no_conta_5d"].dtype), "category")

    def test_build_raises_when_db_not_found(self):
        """Verifica FileNotFoundError quando o SQLite nao existe."""
        with patch("general_ledger.Path.exists", return_value=False):
            with self.assertRaises(FileNotFoundError):
                general_ledger.build_general_ledger_from_sqlite("missing.sqlite")

    def test_build_raises_when_view_not_found(self):
        """Verifica RuntimeError quando a view nao existe no SQLite."""
        fake_conn = MagicMock()
        fake_conn.execute.return_value.fetchone.return_value = None
        with (
            patch("general_ledger.Path.exists", return_value=True),
            patch("general_ledger.sqlite3.connect", return_value=fake_conn),
        ):
            with self.assertRaises(RuntimeError):
                general_ledger.build_general_ledger_from_sqlite("x.sqlite")

    def test_build_with_default_dates(self):
        """Verifica que as datas padrao (START_TRAIN..END_SCORE) sao usadas quando nao informadas."""
        fake_conn = MagicMock()
        fake_conn.execute.side_effect = [MagicMock(fetchone=MagicMock(return_value=(1,)))]

        def _fake_read_sql_query(query, conn, params=None, chunksize=None):
            if chunksize is not None:
                return iter([])
            return pd.DataFrame()

        with (
            patch("general_ledger.Path.exists", return_value=True),
            patch("general_ledger.sqlite3.connect", return_value=fake_conn),
            patch("general_ledger.pd.read_sql_query", side_effect=_fake_read_sql_query),
            patch("general_ledger.pq.ParquetWriter") as writer_cls,
        ):
            writer_cls.return_value = MagicMock()
            out_path, rows = general_ledger.build_general_ledger_from_sqlite(
                db_name="x.sqlite"
            )
        self.assertEqual(rows, 0)

    def test_canonical_account(self):
        """Verifica normalizacao de conta_do_razao (strip, sufixo .0, vazio/None)."""
        self.assertEqual(general_ledger._canonical_account(None), "")
        self.assertEqual(general_ledger._canonical_account("   "), "")
        self.assertEqual(general_ledger._canonical_account(" 2100150001.0 "), "2100150001")
        self.assertEqual(general_ledger._canonical_account("2100150001.000"), "2100150001")
        self.assertEqual(general_ledger._canonical_account(2100150001), "2100150001")
        self.assertEqual(general_ledger._canonical_account("21001.5"), "21001.5")
        self.assertEqual(general_ledger._canonical_account("ABC-1"), "ABC-1")

    def test_prepare_chunk_drops_empty_accounts_and_keeps_duplicates(self):
        """Verifica que _prepare_chunk canonicaliza, remove contas vazias e nao deduplica."""
        chunk = pd.DataFrame(
            {
                "emp": ["BNDE", "BNDE", "BNDE"],
                "ano": ["2025", "2025", "2025"],
                "conta_do_razao": ["100.0", "100", "  "],
                "descricao": ["A", "B", "C"],
            }
        )
        out = general_ledger._prepare_chunk(chunk)
        self.assertEqual(out["conta_do_razao"].tolist(), ["100", "100"])
        self.assertEqual(list(out.columns), ["emp", "ano", "conta_do_razao", "descricao"])

    def test_finalize_ledger_dedupes_across_chunks_after_canonicalization(self):
        """Verifica dedupe global por (emp, ano, conta_do_razao) com chaves colapsadas entre chunks."""
        c1 = general_ledger._prepare_chunk(
            pd.DataFrame({"emp": ["BNDE"], "ano": ["2025"], "conta_do_razao": ["100.0"], "descricao": ["A"]})
        )
        c2 = general_ledger._prepare_chunk(
            pd.DataFrame(
                {
                    "emp": ["BNDE", "BNDE"],
                    "ano": ["2025", "2024"],
                    "conta_do_razao": ["100", "2600100012"],
                    "descricao": ["B", "C"],
                }
            )
        )
        out = general_ledger._finalize_ledger([c1, c2])
        self.assertEqual(len(out), 2)
        self.assertEqual(list(out.columns), ["emp", "ano", "conta_do_razao", "no_conta_5d", "descricao"])
        first = out[out["conta_do_razao"].astype(str) == "100"].iloc[0]
        self.assertEqual(first["descricao"], "A")  # keep="first"
        self.assertEqual(out["no_conta_5d"].astype(str).tolist(), ["100", "26001"])
        for col in ("emp", "ano", "conta_do_razao", "no_conta_5d"):
            self.assertEqual(str(out[col].dtype), "category")

    def test_finalize_ledger_empty(self):
        """Verifica que sem chunks o resultado e vazio com as colunas esperadas."""
        out = general_ledger._finalize_ledger([])
        self.assertEqual(len(out), 0)
        self.assertEqual(list(out.columns), ["emp", "ano", "conta_do_razao", "no_conta_5d", "descricao"])

    def test_finalize_ledger_null_descricao_is_string(self):
        """descricao toda nula (ou resultado vazio) e gravada como string, nunca como tipo Arrow null."""
        import pyarrow as pa

        c1 = general_ledger._prepare_chunk(
            pd.DataFrame({"emp": ["BNDE"], "ano": ["2025"], "conta_do_razao": ["100"], "descricao": [None]})
        )
        for frames in ([c1], []):
            table = pa.Table.from_pandas(general_ledger._finalize_ledger(frames), preserve_index=False)
            self.assertEqual(table.schema.field("descricao").type, pa.string())

    def test_main_function(self):
        """Verifica execucao do main() com dependencias mockadas."""
        logger_mock = MagicMock()
        with (
            patch("general_ledger.get_general_logger", return_value=logger_mock),
            patch("general_ledger.ensure_project_dirs"),
            patch(
                "general_ledger.build_general_ledger_from_sqlite",
                return_value=(Path("x.parquet"), 5),
            ),
            patch("general_ledger.log_execution_event"),
        ):
            general_ledger.main()


    def test_build_from_view_with_regexp(self):
        """SQLite real com view que usa REGEXP(padrao, texto, n); sem o registro da funcao a consulta falhava."""
        import sqlite3
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            conn = sqlite3.connect(d / "x.sqlite")
            conn.execute("create table base(emp text, data_lancto text, cl text, estorno text, conta_do_razao text, texto text)")
            conn.executemany(
                "insert into base values (?,?,?,?,?,?)",
                [("BNDE", "2024-01-01", "40", None, "2100150001", "Caixa/Geral"),
                 ("BNDE", "2024-02-01", "50", None, "2100150002", "Bancos/Conta")],
            )
            conn.execute(
                "create view lanctos_with_area_and_nature as select *, REGEXP('[^/]+', texto, 0) as descricao from base"
            )
            conn.commit()
            conn.close()
            with (
                patch("general_ledger.INPUT_DIR", d),
                patch("general_ledger.GENERAL_LEDGER_PATH", d / "gl.parquet"),
                patch("general_ledger.log_execution_event"),
            ):
                out_path, rows = general_ledger.build_general_ledger_from_sqlite(
                    db_name="x.sqlite", date_from="01/01/2024", date_to="31/12/2024"
                )
            df = pd.read_parquet(out_path).sort_values("conta_do_razao")
        self.assertEqual(rows, 2)
        self.assertEqual(df["descricao"].tolist(), ["Caixa", "Bancos"])

    @staticmethod
    def _sqlite_with_dates(d: Path, dates: list) -> None:
        import sqlite3

        conn = sqlite3.connect(d / "x.sqlite")
        conn.execute(
            "create table lanctos_with_area_and_nature(emp text, data_lancto, cl text, estorno text, conta_do_razao text, descricao text)"
        )
        conn.executemany(
            "insert into lanctos_with_area_and_nature values (?,?,?,?,?,?)",
            [("BNDE", dt, "40", None, f"21001500{i:02d}", f"Conta {i}") for i, dt in enumerate(dates)],
        )
        conn.commit()
        conn.close()

    def test_build_fails_on_dates_unknown_to_sqlite_instead_of_silent_drop(self):
        """Item 15: date(data_lancto) NULL (dd/mm/aaaa, epoch, nula) e contado e falha com exemplos (antes: descartado sem aviso)."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._sqlite_with_dates(d, ["2024-03-05", "2024-03-05 10:00:00", "05/03/2024", 1709596800, None, "05/03/2024"])
            with (
                patch("general_ledger.INPUT_DIR", d),
                patch("general_ledger.GENERAL_LEDGER_PATH", d / "gl.parquet"),
                patch("general_ledger.log_execution_event") as log_mock,
                patch("sys.stderr"),
            ):
                with self.assertRaisesRegex(ValueError, r"em 4 lancamento\(s\) \(4 conta\(s\)\).*'05/03/2024'.*'1709596800'"):
                    general_ledger.build_general_ledger_from_sqlite(db_name="x.sqlite", date_from="01/01/2024", date_to="31/12/2024")
            self.assertFalse((d / "gl.parquet").exists())
        self.assertIn("erro", log_mock.call_args.kwargs["result"])

    def test_build_valid_dates_unchanged(self):
        """Datas validas: mesmo resultado de antes (fora do periodo continua filtrado; colunas de controle nao vazam)."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._sqlite_with_dates(d, ["2024-03-05", "2024-03-05 10:00:00", "2023-12-31"])
            with (
                patch("general_ledger.INPUT_DIR", d),
                patch("general_ledger.GENERAL_LEDGER_PATH", d / "gl.parquet"),
                patch("general_ledger.log_execution_event"),
            ):
                out_path, rows = general_ledger.build_general_ledger_from_sqlite(
                    db_name="x.sqlite", date_from="01/01/2024", date_to="31/12/2024"
                )
            df = pd.read_parquet(out_path)
        self.assertEqual(rows, 2)
        self.assertEqual(list(df.columns), general_ledger.OUTPUT_COLUMNS)
        self.assertEqual(sorted(df["conta_do_razao"].astype(str)), ["2100150000", "2100150001"])


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
