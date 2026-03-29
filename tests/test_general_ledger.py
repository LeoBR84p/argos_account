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

        # 1a chamada execute: valida objeto sqlite_master
        # 2a chamada execute: count_query
        fake_conn.execute.side_effect = [
            MagicMock(fetchone=MagicMock(return_value=(1,))),
            MagicMock(fetchone=MagicMock(return_value=(2,))),
        ]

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
        fake_conn.execute.side_effect = [
            MagicMock(fetchone=MagicMock(return_value=(1,))),
            MagicMock(fetchone=MagicMock(return_value=(1,))),
        ]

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
        with patch("general_ledger.Path.exists", return_value=False):
            with self.assertRaises(FileNotFoundError):
                general_ledger.build_general_ledger_from_sqlite("missing.sqlite")

    def test_build_raises_when_view_not_found(self):
        fake_conn = MagicMock()
        fake_conn.execute.return_value.fetchone.return_value = None
        with (
            patch("general_ledger.Path.exists", return_value=True),
            patch("general_ledger.sqlite3.connect", return_value=fake_conn),
        ):
            with self.assertRaises(RuntimeError):
                general_ledger.build_general_ledger_from_sqlite("x.sqlite")

    def test_build_with_default_dates(self):
        """Tests that default date_from/date_to are used when not provided."""
        fake_conn = MagicMock()
        fake_conn.execute.side_effect = [
            MagicMock(fetchone=MagicMock(return_value=(1,))),
            MagicMock(fetchone=MagicMock(return_value=(0,))),
        ]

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

    def test_main_function(self):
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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
