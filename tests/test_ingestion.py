import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import sqlite3
import tempfile

import pandas as pd
import pyarrow as pa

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

    def test_query_has_no_count_and_no_order_by(self):
        """Verifica que a extracao faz uma unica consulta de dados, sem COUNT(*) nem ORDER BY."""
        fake_conn = MagicMock()
        fake_conn.execute.return_value.fetchone.return_value = (1,)
        queries = []

        def _fake_read_sql(query, conn, params=None, chunksize=None):
            queries.append(query)
            if "LIMIT 0" in query:
                return pd.DataFrame(columns=["id", "emp", "no_conta", "nome", "data_lancto", "mont_mi"])
            return iter([])

        with (
            patch("ingestion.Path.exists", return_value=True),
            patch("ingestion.sqlite3.connect", return_value=fake_conn),
            patch("ingestion.pd.read_sql_query", side_effect=_fake_read_sql),
            patch("ingestion.pq.ParquetWriter"),
        ):
            ingestion.read_sqlite("x.sqlite", "01/01/2024", "31/01/2024")

        data_queries = [q for q in queries if "LIMIT 0" not in q]
        self.assertEqual(len(data_queries), 1)
        self.assertNotIn("ORDER BY", data_queries[0].upper())
        self.assertNotIn("COUNT(", data_queries[0].upper())
        # unica chamada a execute: validacao da view (sem count_query)
        self.assertEqual(fake_conn.execute.call_count, 1)
        # coluna excluida nao entra no SELECT; derivada entra
        self.assertNotIn("nome,", data_queries[0])
        self.assertIn("AS no_conta_5d", data_queries[0])

    def test_to_iso(self):
        """Verifica conversao DD/MM/YYYY -> YYYY-MM-DD."""
        self.assertEqual(ingestion._to_iso("05/03/2024"), "2024-03-05")

    def test_build_derived_clause(self):
        """Verifica derivacao condicional de no_conta_5d, conta_contr_5d e area_depto."""
        self.assertEqual(ingestion._build_derived_clause(["id"]), "")
        clause = ingestion._build_derived_clause(["no_conta", "conta_contr", "nome_lotacao"])
        self.assertIn("AS no_conta_5d", clause)
        self.assertIn("AS conta_contr_5d", clause)
        self.assertIn("AS area_depto", clause)
        self.assertTrue(clause.startswith(", "))

    def test_prepare_chunk_types(self):
        """Verifica tipagem do chunk: datetime, Int64 nullable, float64, category e string."""
        chunk = pd.DataFrame(
            {
                "id": ["1", "2"],
                "no_doc": [10, None],
                "no_conta": ["10001", "10002"],
                "conta_contr": [None, "20001"],
                "emp": ["BNDE", "BNDE"],
                "tipo_doc": ["X", None],
                "no_conta_5d": ["10001", "10002"],
                "area_depto": ["A", None],
                "data_lancto": ["2024-01-01", "2024-01-02 10:30:00"],
                "mont_mi": ["1.5", "x"],
                "outra": [None, 7],
            }
        )
        table = ingestion._prepare_chunk(chunk)
        df = table.to_pandas()
        self.assertEqual(str(df["data_lancto"].dtype), "datetime64[ns]")
        self.assertEqual(df["data_lancto"].tolist(), list(pd.to_datetime(["2024-01-01", "2024-01-02"])))
        self.assertEqual(str(df["id"].dtype), "Int64")
        self.assertTrue(pd.isna(df.loc[1, "no_doc"]))
        self.assertEqual(str(df["mont_mi"].dtype), "float64")
        self.assertTrue(pd.isna(df.loc[1, "mont_mi"]))
        for col in ("emp", "tipo_doc", "no_conta_5d", "area_depto"):
            self.assertEqual(str(df[col].dtype), "category")
        self.assertEqual(table.schema.field("outra").type, pa.string())
        self.assertEqual(table.schema.field("tipo_doc").type, pa.dictionary(pa.int32(), pa.string()))

    def test_prepare_chunk_all_null_untyped_column_is_string(self):
        """Coluna nao tipada toda nula no chunk vira string (nunca o tipo null)."""
        chunk = pd.DataFrame({"id": [1, 2], "data_lancto": ["2024-01-01", "2024-01-02"], "extra": [None, None]})
        table = ingestion._prepare_chunk(chunk)
        self.assertEqual(table.schema.field("extra").type, pa.string())

    def test_prepare_chunk_invalid_date_raises_with_examples(self):
        """data_lancto nao reconhecida gera ValueError com exemplos (stderr + evento JSON)."""
        chunk = pd.DataFrame({"id": [1, 2, 3], "data_lancto": ["2024-01-01", "31/12/2024", "invalida"]})
        with patch("ingestion.log_execution_event") as log_mock, patch("sys.stderr"):
            with self.assertRaisesRegex(ValueError, r"2 linha\(s\).*id=2: '31/12/2024'.*id=3: 'invalida'"):
                ingestion._prepare_chunk(chunk)
        self.assertIn("erro", log_mock.call_args.kwargs["result"])


    # ------------------------------------------------------------------
    # SQLite real (arquivo temporario): schema entre chunks, datas, historico.
    # ------------------------------------------------------------------

    @staticmethod
    def _make_sqlite(dir_path: Path, rows: list[tuple]) -> None:
        conn = sqlite3.connect(dir_path / "x.sqlite")
        conn.execute(
            "create table lanctos_with_area_and_nature(id integer, emp text, data_lancto text, no_doc integer, "
            "no_conta integer, conta_contr integer, mont_mi real, tipo_doc text, cl text, estorno text, "
            "nome_lotacao text, extra text)"
        )
        conn.executemany("insert into lanctos_with_area_and_nature values (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        conn.close()

    @staticmethod
    def _row(i: int, date: str, extra: str | None = "abc", conta_contr: int | None = 20001) -> tuple:
        return (i, "BNDE", date, i, 10001 + i, conta_contr, float(i), "AB", "40", None, "A/B/C", extra)

    def test_read_sqlite_null_text_column_in_first_chunk(self):
        """Coluna de texto nula no 1o chunk e preenchida nos seguintes nao quebra o parquet (antes: cast string->null)."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = [self._row(i, f"2024-01-0{i + 1}", None if i < 3 else "abc", None if i < 3 else 20001) for i in range(6)]
            self._make_sqlite(d, rows)
            with patch("ingestion.INPUT_DIR", d):
                out_path, n = ingestion.read_sqlite("x.sqlite", "01/01/2024", "31/12/2024", chunk_size=3)
            df = pd.read_parquet(out_path)
        self.assertEqual(n, 6)
        self.assertEqual(df["extra"].isna().tolist(), [True, True, True, False, False, False])
        self.assertEqual(df["conta_contr"].isna().sum(), 3)

    def test_read_sqlite_accepts_datetime_text(self):
        """data_lancto com horario (que o filtro SQL aceita) vira data valida, sem NaT."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._make_sqlite(d, [self._row(0, "2024-01-01"), self._row(1, "2024-01-02 00:00:00"), self._row(2, "2024-01-03 17:05:09")])
            with patch("ingestion.INPUT_DIR", d):
                out_path, _ = ingestion.read_sqlite("x.sqlite", "01/01/2024", "31/12/2024")
            df = pd.read_parquet(out_path)
        self.assertEqual(df.sort_values("id")["data_lancto"].tolist(), list(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])))

    def test_read_sqlite_invalid_date_removes_partial_parquet(self):
        """Falha de validacao no meio da extracao nao deixa parquet parcial."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = [self._row(0, "2024-01-01"), self._row(1, "2024-01-02"), self._row(2, "2460313.5")]
            self._make_sqlite(d, rows)
            with patch("ingestion.INPUT_DIR", d), patch("ingestion.log_execution_event"), patch("sys.stderr"):
                with self.assertRaisesRegex(ValueError, "id=2"):
                    ingestion.read_sqlite("x.sqlite", "01/01/2024", "31/12/2024", chunk_size=2)
            self.assertFalse((d / "x.parquet").exists())

    def test_read_sqlite_date_unknown_to_sqlite_fails_instead_of_silent_drop(self):
        """Item 15 (t07): data que date() do SQLite nao entende (dd/mm/aaaa, epoch, nula) nao some pelo BETWEEN: falha com exemplos."""
        for bad_value, pattern in (("05/03/2024", r"id=3: '05/03/2024'"), (1709596800, r"id=3: '?1709596800"), (None, r"id=3: (None|<NA>|nan)")):
            with self.subTest(bad_value=bad_value), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                rows = [self._row(1, "2024-03-05"), self._row(2, "2024-03-05 10:00:00"), self._row(3, "2024-03-06")]
                rows[2] = rows[2][:2] + (bad_value,) + rows[2][3:]
                self._make_sqlite(d, rows)
                with patch("ingestion.INPUT_DIR", d), patch("ingestion.log_execution_event"), patch("sys.stderr"):
                    with self.assertRaisesRegex(ValueError, r"1 linha\(s\).*" + pattern):
                        ingestion.read_sqlite("x.sqlite", "01/01/2023", "30/06/2026")
                self.assertFalse((d / "x.parquet").exists())

    def test_read_sqlite_valid_dates_out_of_period_still_filtered(self):
        """O OR date(...) IS NULL nao traz datas validas fora do periodo."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._make_sqlite(d, [self._row(1, "2022-12-31"), self._row(2, "2024-03-05"), self._row(3, "2027-01-01 08:00:00")])
            with patch("ingestion.INPUT_DIR", d):
                out_path, n = ingestion.read_sqlite("x.sqlite", "01/01/2023", "30/06/2026")
            df = pd.read_parquet(out_path)
        self.assertEqual((n, df["id"].tolist()), (1, [2]))

    def test_prepare_chunk_null_date_raises(self):
        """data_lancto nula tambem e invalida (antes passava como NaT e so falhava em features.py)."""
        chunk = pd.DataFrame({"id": [1, 2], "data_lancto": ["2024-01-01", None]})
        with patch("ingestion.log_execution_event"), patch("sys.stderr"):
            with self.assertRaisesRegex(ValueError, r"1 linha\(s\).*id=2"):
                ingestion._prepare_chunk(chunk)

    def test_read_sqlite_empty_period_overwrites_previous_parquet(self):
        """Periodo sem registros grava parquet vazio no mesmo schema (o parquet anterior nao sobrevive)."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._make_sqlite(d, [self._row(i, f"2024-01-0{i + 1}") for i in range(3)])
            with patch("ingestion.INPUT_DIR", d):
                ingestion.read_sqlite("x.sqlite", "01/01/2024", "31/12/2024")
                out_path, n = ingestion.read_sqlite("x.sqlite", "01/01/2030", "31/12/2030")
            df = pd.read_parquet(out_path)
        self.assertEqual((n, len(df)), (0, 0))
        self.assertIn("no_conta_5d", df.columns)

    def test_extraction_starts_before_start_train(self):
        """Ingestao extrai desde START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS (historico dos lookups)."""
        with patch("ingestion.START_TRAIN", "2024-01-01"), patch("ingestion.FEATURE_HISTORY_LOOKBACK_DAYS", 365):
            self.assertEqual(ingestion.extraction_start(), pd.Timestamp("2023-01-01"))
            with (
                patch("ingestion.get_general_logger", return_value=MagicMock()),
                patch("ingestion.ensure_project_dirs"),
                patch("ingestion.read_sqlite", return_value=(Path("x.parquet"), 1)) as read_mock,
                patch("ingestion.log_execution_event"),
            ):
                ingestion.main()
        self.assertEqual(read_mock.call_args.kwargs["date_from"], "01/01/2023")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._make_sqlite(d, [self._row(0, "2022-12-31"), self._row(1, "2023-01-01"), self._row(2, "2024-01-01")])
            with patch("ingestion.INPUT_DIR", d), patch("ingestion.START_TRAIN", "2024-01-01"), patch("ingestion.END_SCORE", "2024-12-31"):
                out_path, n = ingestion.read_sqlite("x.sqlite")
        self.assertEqual(n, 2)


    def test_read_sqlite_view_with_regexp(self):
        """A view real usa REGEXP(padrao, texto, n); sem o registro da funcao a leitura falhava ("no such function")."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            conn = sqlite3.connect(d / "x.sqlite")
            conn.execute(
                "create table base(id integer, emp text, data_lancto text, no_doc integer, no_conta integer, "
                "conta_contr integer, mont_mi real, tipo_doc text, cl text, estorno text, nome_lotacao text)"
            )
            conn.executemany(
                "insert into base values (?,?,?,?,?,?,?,?,?,?,?)",
                [(0, "BNDE", "2024-01-01", 0, 10001, 20001, 1.0, "AB", "40", None, "A/B/C"),
                 (1, "BNDE", "2024-01-02", 1, 10002, 20001, 2.0, "AB", "40", None, "X")],
            )
            conn.execute("create view lanctos_with_area_and_nature as select *, REGEXP('[^/]+', nome_lotacao, 1) as lotacao_2 from base")
            conn.commit()
            conn.close()
            with patch("ingestion.INPUT_DIR", d):
                out_path, n = ingestion.read_sqlite("x.sqlite", "01/01/2024", "31/12/2024")
            df = pd.read_parquet(out_path).sort_values("id")
        self.assertEqual(n, 2)
        self.assertEqual(df["lotacao_2"].tolist(), ["B", "None"])

    def test_sqlite_regexp_semantics(self):
        """n-esima ocorrencia (base 0) ou 'None' quando nao existe ou o texto e nulo."""
        self.assertEqual(ingestion._sqlite_regexp("[^/]+", "A/B/C", 2), "C")
        self.assertEqual(ingestion._sqlite_regexp("[^/]+", "A", 1), "None")
        self.assertEqual(ingestion._sqlite_regexp("[^/]+", None, 0), "None")


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



