import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import ingestion


class TestIngestion(unittest.TestCase):
    def test_ensure_project_dirs(self):
        """Verifica criacao dos diretorios principais sem depender do sistema de arquivos real."""
        with patch("pathlib.Path.mkdir") as mkdir_mock:
            ingestion.ensure_project_dirs()
        self.assertGreaterEqual(mkdir_mock.call_count, 4)

    def test_read_sqlite(self):
        """Verifica leitura em chunks do SQLite e retorno de path e contagem sem IO real."""
        fake_conn = MagicMock()
        fake_conn.execute.return_value.fetchone.return_value = (2,)
        chunk = __import__("pandas").DataFrame(
            {
                "id": [1, 2],
                "no_doc": [10, 20],
                "no_conta": [10001, 10002],
                "conta_contr": [None, None],
                "emp": ["BNDE", "BNDE"],
                "tipo_doc": ["X", "Y"],
                "no_conta_5d": ["10001", "10002"],
                "conta_contr_5d": [None, None],
                "area_depto": ["A", "B"],
                "data_lancto": ["2024-01-01", "2024-01-02"],
                "mont_mi": [1.0, 2.0],
            }
        )

        def _fake_read_sql_query(query, conn, params=None, chunksize=None):
            if "LIMIT 0" in query:
                return __import__("pandas").DataFrame(columns=chunk.columns.tolist())
            if chunksize is not None:
                return iter([chunk])
            return __import__("pandas").DataFrame()

        with patch("ingestion.Path.exists", return_value=True), patch("ingestion.sqlite3.connect", return_value=fake_conn), patch("ingestion.pd.read_sql_query", side_effect=_fake_read_sql_query), patch("ingestion.pq.ParquetWriter") as writer_cls:
            writer = MagicMock()
            writer_cls.return_value.__enter__.return_value = writer
            out_path, rows = ingestion.read_sqlite("x.sqlite", "01/01/2024", "31/01/2024", chunk_size=2)
        self.assertIsInstance(out_path, Path)
        self.assertEqual(rows, 2)

    def test_read_sqlite_raises_when_db_not_found(self):
        """Verifica que FileNotFoundError e lancada quando o SQLite nao existe."""
        with patch("ingestion.Path.exists", return_value=False):
            with self.assertRaises(FileNotFoundError):
                ingestion.read_sqlite("missing.sqlite")

    def test_read_sqlite_raises_when_view_not_found(self):
        """Verifica que RuntimeError e lancada quando a view nao existe no SQLite."""
        fake_conn = MagicMock()
        # First execute: obj_exists check → None means view not found
        fake_conn.execute.return_value.fetchone.return_value = None

        def _fake_read_sql(query, conn, **kwargs):
            return pd.DataFrame(columns=["id", "emp", "no_doc"])

        with (
            patch("ingestion.Path.exists", return_value=True),
            patch("ingestion.sqlite3.connect", return_value=fake_conn),
            patch("ingestion.pd.read_sql_query", side_effect=_fake_read_sql),
        ):
            with self.assertRaises(RuntimeError):
                ingestion.read_sqlite("x.sqlite")

    def test_read_sqlite_with_default_dates(self):
        """Verifica que as datas padrao sao usadas quando nao informadas."""
        fake_conn = MagicMock()
        fake_conn.execute.return_value.fetchone.return_value = (0,)

        def _fake_read_sql(query, conn, params=None, chunksize=None):
            if "LIMIT 0" in query:
                return pd.DataFrame(columns=["id", "emp", "no_doc", "no_conta_5d"])
            if chunksize is not None:
                return iter([])
            return pd.DataFrame()

        with (
            patch("ingestion.Path.exists", return_value=True),
            patch("ingestion.sqlite3.connect", return_value=fake_conn),
            patch("ingestion.pd.read_sql_query", side_effect=_fake_read_sql),
            patch("ingestion.pq.ParquetWriter") as writer_cls,
        ):
            writer_cls.return_value = MagicMock()
            out_path, rows = ingestion.read_sqlite("x.sqlite")
        self.assertIsInstance(out_path, Path)
        self.assertEqual(rows, 0)

    def test_main_function(self):
        """Verifica execucao do main() com todas as dependencias mockadas."""
        logger_mock = MagicMock()
        with (
            patch("ingestion.get_general_logger", return_value=logger_mock),
            patch("ingestion.ensure_project_dirs"),
            patch("ingestion.read_sqlite", return_value=(Path("x.parquet"), 10)),
            patch("ingestion.log_execution_event"),
        ):
            ingestion.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



