#%%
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
from paths import INPUT_DIR, MODELS_DIR, OUTPUT_DIR, PROCESSED_DIR


def main():
    """Lê o banco SQLite, filtra os registros e salva em parquet.

    Grava o parquet com colunas base e derivadas (no_conta_5d, conta_contr_5d
    e area_depto) calculadas diretamente no SQL. A winsorização é aplicada
    posteriormente por features.build_train, restrita ao período de treino.
    """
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

    db_name = "lanc_contabeis_sap.sqlite"
    start_train = pd.Timestamp(START_TRAIN).strftime("%d/%m/%Y")
    end_score = pd.Timestamp(END_SCORE).strftime("%d/%m/%Y")

    step_start = datetime.now()
    out_path, rows_written = read_sqlite(db_name, date_from=start_train, date_to=end_score)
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
    """Garante que os diretórios principais do projeto existam."""
    for dir_path in (MODELS_DIR, INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR):
        dir_path.mkdir(parents=True, exist_ok=True)


def read_sqlite(
    db_name: str,
    date_from: str | None = None,
    date_to: str | None = None,
    chunk_size: int = 200_000,
) -> tuple[Path, int]:
    """Lê um banco/view SQLite, filtra os registros e salva em parquet.

    A ordenação e a exclusão de colunas são delegadas ao SQLite para que o Python
    nunca carregue o dataset inteiro na memória (leitura em chunks).

    Args:
        db_name:    Nome do arquivo SQLite em INPUT_DIR.
        date_from:  Data inicial inclusiva, formato DD/MM/YYYY.
        date_to:    Data final inclusiva, formato DD/MM/YYYY.
        chunk_size: Número de linhas por chunk lido do SQLite.

    Returns:
        Path do arquivo parquet gerado.
    """

    if date_from is None:
        date_from = pd.Timestamp(START_TRAIN).strftime("%d/%m/%Y")
    if date_to is None:
        date_to = pd.Timestamp(END_SCORE).strftime("%d/%m/%Y")

    EXCLUDE_COLS = {
        "data_doc", "data_entrada", "tipo_mov", "nome", "cpf",
        "nome_cargo", "area", "depto", "gerencia", "conta_do_razao", "descricao",
        "cl", "estorno", "usuario", "natureza", "nome_lotacao",
    }

    SORT_COLS = ["natureza", "no_conta", "nome_lotacao", "cl", "data_lancto", "mont_mi"]

    db_path = Path(INPUT_DIR) / db_name

    if not db_path.exists():
        raise FileNotFoundError(f"SQLite nao encontrado: {db_path}")

    conn = sqlite3.connect(db_path)

    def regexp(pattern, string, occurence):
        if string is None:
            return 'None'
        list_found = re.findall(pattern, string)
        if len(list_found) > occurence:
            return list_found[occurence]
        else:
            return 'None'

    conn.create_function("REGEXP", 3, regexp)

    # Valida a fonte para falhar com mensagem explicita quando o SQLite estiver vazio
    # ou sem a view esperada.
    obj_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ? AND type IN ('table', 'view') LIMIT 1",
        ("lanctos_with_area_and_nature",),
    ).fetchone()
    if obj_exists is None:
        conn.close()
        raise RuntimeError(
            "Fonte SQLite invalida: tabela/view 'lanctos_with_area_and_nature' nao encontrada. "
            f"Verifique o arquivo de entrada: {db_path}"
        )

    # Descobre as colunas disponíveis sem trazer dados para memória
    all_cols = pd.read_sql_query("SELECT * FROM lanctos_with_area_and_nature LIMIT 0", conn).columns.tolist()
    select_cols = [c for c in all_cols if c not in EXCLUDE_COLS]
    # Ordenação pode usar colunas fora da seleção final.
    sort_by = [c for c in SORT_COLS if c in all_cols]

    select_clause = ", ".join(select_cols)
    order_clause  = ", ".join(sort_by)

    # Colunas derivadas calculadas diretamente no SQLite para evitar pós-processamento em Python
    derived_cols = []
    if "no_conta" in all_cols:
        derived_cols.append("SUBSTR(CAST(no_conta AS TEXT), 1, 5) AS no_conta_5d")
    if "conta_contr" in all_cols:
        derived_cols.append(
            "CASE WHEN conta_contr IS NOT NULL"
            " THEN SUBSTR(CAST(conta_contr AS TEXT), 1, 5) ELSE NULL END AS conta_contr_5d"
        )
    if "nome_lotacao" in all_cols:
        derived_cols.append(
            "CASE"
            " WHEN INSTR(nome_lotacao, '/') = 0 THEN nome_lotacao"
            " WHEN INSTR(SUBSTR(nome_lotacao, INSTR(nome_lotacao, '/') + 1), '/') = 0 THEN nome_lotacao"
            " ELSE SUBSTR(nome_lotacao, 1, INSTR(nome_lotacao, '/') + INSTR(SUBSTR(nome_lotacao, INSTR(nome_lotacao, '/') + 1), '/') - 1)"
            " END AS area_depto"
        )
    derived_clause = (", " + ", ".join(derived_cols)) if derived_cols else ""

    # data_lancto já está em YYYY-MM-DD na view — converte apenas os parâmetros de entrada (DD/MM/YYYY)
    def to_iso(ddmmyyyy: str) -> str:
        d, m, y = ddmmyyyy.split("/")
        return f"{y}-{m}-{d}"

    # Ordenação, seleção e derivação de colunas delegadas ao SQLite
    query = f"""
        SELECT {select_clause}{derived_clause}
        FROM lanctos_with_area_and_nature
        WHERE emp = 'BNDE'
          AND date(data_lancto)
              BETWEEN date(:date_from)
                  AND date(:date_to)
          AND SUBSTR(no_conta, 1, 1) IN ('1', '2', '3', '4')
          AND cl IN ('40', '50')
          AND (estorno IS NULL OR estorno = '')
        ORDER BY {order_clause}
    """

    out_path = Path(INPUT_DIR) / Path(db_name).with_suffix(".parquet").name

    # Conta total de registros para exibir progresso
    count_query = f"""
        SELECT COUNT(*)
        FROM lanctos_with_area_and_nature
        WHERE emp = 'BNDE'
          AND date(data_lancto)
              BETWEEN date(:date_from)
                  AND date(:date_to)
          AND SUBSTR(no_conta, 1, 1) IN ('1', '2', '3', '4')
          AND cl IN ('40', '50')
          AND (estorno IS NULL OR estorno = '')
    """
    cur = conn.execute(count_query, {"date_from": to_iso(date_from), "date_to": to_iso(date_to)})
    total_rows = cur.fetchone()[0]
    print(f"Total de registros a processar: {total_rows:,}")

    # Leitura em chunks + escrita incremental no parquet
    writer = None
    try:
        chunks = pd.read_sql_query(
            query, conn,
            params={"date_from": to_iso(date_from), "date_to": to_iso(date_to)},
            chunksize=chunk_size,
        )
        CATEGORY_COLS = {
            "emp", "tipo_doc",
            "no_conta_5d", "conta_contr_5d", "area_depto",
        }

        fixed_schema = None

        def upgrade_dict_indices(schema: pa.Schema) -> pa.Schema:
            """Amplia índices de dicionário int8/int16 para int32 para evitar overflow."""
            new_fields = []
            for field in schema:
                t = field.type
                if pa.types.is_dictionary(t) and t.index_type in (pa.int8(), pa.int16()):
                    new_fields.append(field.with_type(pa.dictionary(pa.int32(), t.value_type, t.ordered)))
                else:
                    new_fields.append(field)
            return pa.schema(new_fields)

        def prepare_chunk(chunk: pd.DataFrame) -> pa.Table:
            # data em datetime64
            chunk["data_lancto"] = pd.to_datetime(chunk["data_lancto"], format="%Y-%m-%d", errors="coerce")
            # inteiros nullable (Int64) para suportar NaN
            for col in ("id", "no_doc", "no_conta", "conta_contr"):
                if col in chunk.columns:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("Int64")
            # valor monetário em float64
            if "mont_mi" in chunk.columns:
                chunk["mont_mi"] = pd.to_numeric(chunk["mont_mi"], errors="coerce").astype("float64")
            # category — converte para string antes para garantir tipo de dicionário consistente
            for col in CATEGORY_COLS:
                if col in chunk.columns:
                    chunk[col] = chunk[col].astype("string").astype("category")
            return pa.Table.from_pandas(chunk, preserve_index=False)

        rows_written = 0

        with tqdm(total=total_rows, unit="reg", unit_scale=True, desc="Processando") as pbar:
            for chunk in chunks:
                table = prepare_chunk(chunk)
                if writer is None:
                    fixed_schema = upgrade_dict_indices(table.schema)
                    writer = pq.ParquetWriter(out_path, fixed_schema,
                                              compression="snappy")
                # Garante schema idêntico ao do arquivo (cast tipos compatíveis)
                table = table.cast(fixed_schema)
                writer.write_table(table)
                rows_written += len(table)
                pbar.update(len(table))

        print(f"Concluído: {rows_written:,} registros gravados em {out_path}")
    finally:
        if writer:
            writer.close()
        conn.close()

    return out_path, rows_written


if __name__ == "__main__":
    main()