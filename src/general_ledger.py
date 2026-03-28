from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from config import END_SCORE, START_TRAIN
from helpers import get_general_logger, log_execution_event
from paths import GENERAL_LEDGER_PATH, INPUT_DIR, MODELS_DIR, OUTPUT_DIR, PREPROCESSED_DIR, PROCESSED_DIR


def main() -> None:
    """Extrai um catalogo de razao geral por conta e ano a partir do SQLite."""
    logger = get_general_logger(__file__)
    total_steps = 2

    step_start = datetime.now()
    ensure_project_dirs()
    step_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"1/{total_steps} - preparar diretorios",
        start_time=step_start,
        end_time=step_end,
        result="diretorios verificados",
    )

    step_start = datetime.now()
    out_path, rows_written = build_general_ledger_from_sqlite()
    step_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"2/{total_steps} - extrair sqlite e gravar parquet",
        start_time=step_start,
        end_time=step_end,
        result=f"parquet={out_path.name}; registros_gravados={rows_written}",
    )


def ensure_project_dirs() -> None:
    """Garante que os diretorios principais do projeto existam."""
    for dir_path in (MODELS_DIR, INPUT_DIR, PROCESSED_DIR, PREPROCESSED_DIR, OUTPUT_DIR):
        dir_path.mkdir(parents=True, exist_ok=True)


def build_general_ledger_from_sqlite(
    db_name: str = "lanc_contabeis_sap.sqlite",
    date_from: str | None = None,
    date_to: str | None = None,
    chunk_size: int = 200_000,
) -> tuple[Path, int]:
    """Le o SQLite e gera um parquet de contas unicas por emp/ano/conta_do_razao.

    Regras:
    - Periodo entre START_TRAIN e END_SCORE
    - Sem filtro do primeiro digito de conta
    - Unicidade por (emp, ano, conta_do_razao)
    - no_conta_5d derivado de conta_do_razao
    """
    if date_from is None:
        date_from = pd.Timestamp(START_TRAIN).strftime("%d/%m/%Y")
    if date_to is None:
        date_to = pd.Timestamp(END_SCORE).strftime("%d/%m/%Y")

    db_path = Path(INPUT_DIR) / db_name
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite nao encontrado: {db_path}")

    conn = sqlite3.connect(db_path)

    def regexp(pattern: str, string: str | None, occurence: int) -> str:
        if string is None:
            return "None"
        list_found = re.findall(pattern, string)
        if len(list_found) > occurence:
            return list_found[occurence]
        return "None"

    conn.create_function("REGEXP", 3, regexp)

    source_name = "lanctos_with_area_and_nature"
    obj_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ? AND type IN ('table', 'view') LIMIT 1",
        (source_name,),
    ).fetchone()
    if obj_exists is None:
        conn.close()
        raise RuntimeError(
            "Fonte SQLite invalida: tabela/view 'lanctos_with_area_and_nature' nao encontrada. "
            f"Verifique o arquivo de entrada: {db_path}"
        )

    def to_iso(ddmmyyyy: str) -> str:
        d, m, y = ddmmyyyy.split("/")
        return f"{y}-{m}-{d}"

    base_query = """
        SELECT
            emp,
            strftime('%Y', date(data_lancto)) AS ano,
            CAST(conta_do_razao AS TEXT) AS conta_do_razao,
            SUBSTR(CAST(conta_do_razao AS TEXT), 1, 5) AS no_conta_5d,
            MIN(CAST(descricao AS TEXT)) AS descricao
        FROM lanctos_with_area_and_nature
        WHERE date(data_lancto) BETWEEN date(:date_from) AND date(:date_to)
          AND cl IN ('40', '50')
          AND (estorno IS NULL OR estorno = '')
          AND conta_do_razao IS NOT NULL
          AND TRIM(CAST(conta_do_razao AS TEXT)) <> ''
        GROUP BY emp, ano, conta_do_razao
    """

    query = base_query + "\n ORDER BY emp, ano, conta_do_razao"
    count_query = f"SELECT COUNT(*) FROM ({base_query}) t"

    params = {"date_from": to_iso(date_from), "date_to": to_iso(date_to)}
    total_rows = int(conn.execute(count_query, params).fetchone()[0])
    print(f"Total de registros unicos a processar: {total_rows:,}")

    out_path = GENERAL_LEDGER_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    rows_written = 0

    def upgrade_dict_indices(schema: pa.Schema) -> pa.Schema:
        """Amplia indices de dicionario para int32 para evitar overflow."""
        new_fields = []
        for field in schema:
            t = field.type
            if pa.types.is_dictionary(t) and t.index_type in (pa.int8(), pa.int16()):
                new_fields.append(field.with_type(pa.dictionary(pa.int32(), t.value_type, t.ordered)))
            else:
                new_fields.append(field)
        return pa.schema(new_fields)

    def _canonical_account(value: object) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        if not text:
            return ""
        if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
            text = re.sub(r"\.0+$", "", text)
        return text

    def prepare_chunk(chunk: pd.DataFrame) -> pa.Table:
        out = chunk.copy()
        out["emp"] = out["emp"].astype("string").astype("category")
        out["ano"] = out["ano"].astype("string").astype("category")
        out["conta_do_razao"] = out["conta_do_razao"].map(_canonical_account).astype("string")
        out = out[out["conta_do_razao"].str.strip() != ""].copy()
        out["conta_do_razao"] = out["conta_do_razao"].astype("category")
        out["no_conta_5d"] = out["conta_do_razao"].astype("string").str.slice(0, 5).astype("category")
        out["descricao"] = out["descricao"].astype(object)

        out = out.drop_duplicates(subset=["emp", "ano", "conta_do_razao"], keep="first")

        out = out[["emp", "ano", "conta_do_razao", "no_conta_5d", "descricao"]]
        return pa.Table.from_pandas(out, preserve_index=False)

    try:
        chunks = pd.read_sql_query(query, conn, params=params, chunksize=chunk_size)
        fixed_schema = None

        with tqdm(total=total_rows, unit="reg", unit_scale=True, desc="Processando") as pbar:
            for chunk in chunks:
                table = prepare_chunk(chunk)
                if writer is None:
                    fixed_schema = upgrade_dict_indices(table.schema)
                    writer = pq.ParquetWriter(out_path, fixed_schema, compression="snappy")

                table = table.cast(fixed_schema)
                writer.write_table(table)
                rows_written += len(table)
                pbar.update(len(chunk))

        print(f"Concluido: {rows_written:,} registros gravados em {out_path}")
    finally:
        if writer:
            writer.close()
        conn.close()

    return out_path, rows_written


if __name__ == "__main__":
    main()
