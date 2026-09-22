#%%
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

SOURCE_NAME = "lanctos_with_area_and_nature"

EXCLUDE_COLS = {
    "data_doc", "data_entrada", "tipo_mov", "nome", "cpf",
    "nome_cargo", "area", "depto", "gerencia", "conta_do_razao", "descricao",
    "cl", "estorno", "usuario", "natureza", "nome_lotacao",
}

CATEGORY_COLS = {
    "emp", "tipo_doc",
    "no_conta_5d", "conta_contr_5d", "area_depto",
}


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


def _to_iso(ddmmyyyy: str) -> str:
    """Converte DD/MM/YYYY para YYYY-MM-DD (formato de data_lancto na view)."""
    d, m, y = ddmmyyyy.split("/")
    return f"{y}-{m}-{d}"


def _upgrade_dict_indices(schema: pa.Schema) -> pa.Schema:
    """Amplia índices de dicionário int8/int16 para int32 para evitar overflow."""
    new_fields = []
    for field in schema:
        t = field.type
        if pa.types.is_dictionary(t) and t.index_type in (pa.int8(), pa.int16()):
            new_fields.append(field.with_type(pa.dictionary(pa.int32(), t.value_type, t.ordered)))
        else:
            new_fields.append(field)
    return pa.schema(new_fields)


def _prepare_chunk(chunk: pd.DataFrame) -> pa.Table:
    """Converte tipos de um chunk lido do SQLite e devolve uma tabela Arrow."""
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


def _build_derived_clause(all_cols: list[str]) -> str:
    """Colunas derivadas calculadas diretamente no SQLite para evitar pós-processamento em Python."""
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
    return (", " + ", ".join(derived_cols)) if derived_cols else ""


def read_sqlite(
    db_name: str,
    date_from: str | None = None,
    date_to: str | None = None,
    chunk_size: int = 1_000_000,
) -> tuple[Path, int]:
    """Lê um banco/view SQLite, filtra os registros e salva em parquet.

    A seleção/derivação de colunas e os filtros são delegados ao SQLite; a leitura
    é feita em chunks para que o Python nunca carregue o dataset inteiro na memória.
    A consulta NAO tem ORDER BY nem COUNT(*) previo: a ordem do parquet e a ordem de
    leitura do SQLite (features.py reordena por grupo/data onde a ordem importa e
    _benford.py nao depende de ordem), e o progresso e exibido sem total, evitando
    um segundo full-scan da view.

    Args:
        db_name:    Nome do arquivo SQLite em INPUT_DIR.
        date_from:  Data inicial inclusiva, formato DD/MM/YYYY.
        date_to:    Data final inclusiva, formato DD/MM/YYYY.
        chunk_size: Número de linhas por chunk lido do SQLite.

    Returns:
        Tupla (path do parquet gerado, numero de registros gravados).
    """

    if date_from is None:
        date_from = pd.Timestamp(START_TRAIN).strftime("%d/%m/%Y")
    if date_to is None:
        date_to = pd.Timestamp(END_SCORE).strftime("%d/%m/%Y")

    db_path = Path(INPUT_DIR) / db_name

    if not db_path.exists():
        raise FileNotFoundError(f"SQLite nao encontrado: {db_path}")

    conn = sqlite3.connect(db_path)

    # Valida a fonte para falhar com mensagem explicita quando o SQLite estiver vazio
    # ou sem a view esperada.
    obj_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ? AND type IN ('table', 'view') LIMIT 1",
        (SOURCE_NAME,),
    ).fetchone()
    if obj_exists is None:
        conn.close()
        raise RuntimeError(
            f"Fonte SQLite invalida: tabela/view '{SOURCE_NAME}' nao encontrada. "
            f"Verifique o arquivo de entrada: {db_path}"
        )

    # Descobre as colunas disponíveis sem trazer dados para memória
    all_cols = pd.read_sql_query(f"SELECT * FROM {SOURCE_NAME} LIMIT 0", conn).columns.tolist()
    select_cols = [c for c in all_cols if c not in EXCLUDE_COLS]

    select_clause = ", ".join(select_cols)
    derived_clause = _build_derived_clause(all_cols)

    # data_lancto já está em YYYY-MM-DD na view — converte apenas os parâmetros de entrada (DD/MM/YYYY)
    params = {"date_from": _to_iso(date_from), "date_to": _to_iso(date_to)}

    # Seleção, filtros e derivação de colunas delegadas ao SQLite (sem ORDER BY)
    query = f"""
        SELECT {select_clause}{derived_clause}
        FROM {SOURCE_NAME}
        WHERE emp = 'BNDE'
          AND date(data_lancto)
              BETWEEN date(:date_from)
                  AND date(:date_to)
          AND SUBSTR(no_conta, 1, 1) IN ('1', '2', '3', '4')
          AND cl IN ('40', '50')
          AND (estorno IS NULL OR estorno = '')
    """

    out_path = Path(INPUT_DIR) / Path(db_name).with_suffix(".parquet").name

    # Leitura em chunks + escrita incremental no parquet
    writer = None
    try:
        chunks = pd.read_sql_query(
            query, conn,
            params=params,
            chunksize=chunk_size,
        )

        fixed_schema = None
        rows_written = 0

        with tqdm(unit="reg", unit_scale=True, desc="Processando") as pbar:
            for chunk in chunks:
                table = _prepare_chunk(chunk)
                if writer is None:
                    fixed_schema = _upgrade_dict_indices(table.schema)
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
