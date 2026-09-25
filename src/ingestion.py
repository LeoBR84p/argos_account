#%%
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from config import END_SCORE, FEATURE_HISTORY_LOOKBACK_DAYS, START_TRAIN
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
INT_COLS = ("id", "no_doc", "no_conta", "conta_contr")
FLOAT_COLS = ("mont_mi",)
DATE_COL = "data_lancto"

# Numero maximo de exemplos citados nas mensagens de validacao.
MAX_ERROR_EXAMPLES = 5

# data_lancto em texto: "YYYY-MM-DD" ou "YYYY-MM-DD HH:MM[:SS[.fff]]" (grupo 1 = data).
DATE_TEXT_PATTERN = r"^(\d{4}-\d{2}-\d{2})(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"


def extraction_start() -> pd.Timestamp:
    """Inicio da extracao: START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS.

    O historico anterior a START_TRAIN alimenta so os lookups de features.py (dias_ultimo, e_primeiro,
    log1p_var_median_3m), evitando a censura a esquerda; essas linhas nao entram em nenhum painel.
    """
    return pd.Timestamp(START_TRAIN) - pd.Timedelta(days=int(FEATURE_HISTORY_LOOKBACK_DAYS))


def main():
    """Lê o banco SQLite, filtra os registros e salva em parquet.

    Grava o parquet com colunas base e derivadas (no_conta_5d, conta_contr_5d
    e area_depto) calculadas diretamente no SQL, de START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS
    ate END_SCORE (historico extra so para os lookups de features.py).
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
    date_from = extraction_start().strftime("%d/%m/%Y")
    end_score = pd.Timestamp(END_SCORE).strftime("%d/%m/%Y")

    step_start = datetime.now()
    out_path, rows_written = read_sqlite(db_name, date_from=date_from, date_to=end_score)
    step_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"2/{total_steps} - extrair sqlite e gravar parquet",
        start_time=step_start,
        end_time=step_end,
        result={
            "parquet": out_path.name,
            "registros_gravados": rows_written,
            "data_inicial": date_from,
            "data_final": end_score,
            "historico_dias": int(FEATURE_HISTORY_LOOKBACK_DAYS),
        },
    )


def _fail(process_step: str, message: str) -> None:
    """Erro de validacao: print no stderr, evento JSON no pipeline_log.jsonl e ValueError."""
    print(f"ERRO: {message}", file=sys.stderr)
    now = datetime.now()
    log_execution_event(
        get_general_logger(__file__),
        executed_file=__file__,
        process_step=process_step,
        start_time=now,
        end_time=now,
        result={"erro": message},
    )
    raise ValueError(message)


def ensure_project_dirs() -> None:
    """Garante que os diretórios principais do projeto existam."""
    for dir_path in (MODELS_DIR, INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR):
        dir_path.mkdir(parents=True, exist_ok=True)


def _to_iso(ddmmyyyy: str) -> str:
    """Converte DD/MM/YYYY para YYYY-MM-DD (formato de data_lancto na view)."""
    d, m, y = ddmmyyyy.split("/")
    return f"{y}-{m}-{d}"


def _arrow_schema(columns: list[str]) -> pa.Schema:
    """Schema Arrow explicito do parquet (independe do conteudo do 1o chunk).

    Colunas tipadas: data_lancto timestamp, INT_COLS int64 (nullable), mont_mi float64 e
    CATEGORY_COLS dicionario int32 de string; qualquer outra coluna vira string. Assim uma coluna
    que chega toda nula no 1o chunk nao fixa o tipo `null` (o que quebraria os chunks seguintes).
    """
    fields = []
    for col in columns:
        if col == DATE_COL:
            typ = pa.timestamp("ns")
        elif col in INT_COLS:
            typ = pa.int64()
        elif col in FLOAT_COLS:
            typ = pa.float64()
        elif col in CATEGORY_COLS:
            typ = pa.dictionary(pa.int32(), pa.string())
        else:
            typ = pa.string()
        fields.append(pa.field(col, typ))
    return pa.schema(fields)


def _parse_dates(values: pd.Series) -> pd.Series:
    """Converte data_lancto aceitando "YYYY-MM-DD" e "YYYY-MM-DD HH:MM:SS" (misturados).

    Separador espaco ou T, segundos e fracao opcionais; o horario e descartado, como no filtro
    date(...) do SQL. Outros formatos que o SQLite aceita (fuso horario, dia juliano) viram NaT.
    """
    date_part = values.astype("string").str.strip().str.extract(DATE_TEXT_PATTERN, expand=False)
    return pd.to_datetime(date_part, format="%Y-%m-%d", errors="coerce")


def _prepare_chunk(chunk: pd.DataFrame) -> pa.Table:
    """Converte tipos de um chunk lido do SQLite e devolve uma tabela Arrow no schema explicito.

    data_lancto que nao converte (NaT), inclusive nula, gera ValueError com exemplos. O filtro SQL
    deixa passar as linhas em que date(data_lancto) e NULL (formato que o SQLite nao entende, ex.:
    dd/mm/aaaa ou epoch, ou data nula) justamente para que caiam aqui em vez de sumirem sem aviso.
    """
    if DATE_COL in chunk.columns:
        raw = chunk[DATE_COL]
        parsed = _parse_dates(raw)
        invalid = parsed.isna().to_numpy()
        if invalid.any():
            idx = invalid.nonzero()[0][:MAX_ERROR_EXAMPLES]
            ids = chunk["id"].iloc[idx].tolist() if "id" in chunk.columns else [None] * len(idx)
            examples = "; ".join(f"id={i}: {v!r}" for i, v in zip(ids, raw.iloc[idx].tolist()))
            _fail(
                "validacao - data_lancto",
                f"data_lancto em formato nao reconhecido em {int(invalid.sum())} linha(s) do chunk; "
                f"exemplos: {examples}. Formatos aceitos: YYYY-MM-DD e YYYY-MM-DD HH:MM:SS (data nula nao e aceita). "
                "Corrija a fonte e rode a ingestao novamente.",
            )
        chunk[DATE_COL] = parsed
    # inteiros nullable (Int64) para suportar NaN
    for col in INT_COLS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("Int64")
    for col in FLOAT_COLS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("float64")
    for col in chunk.columns:
        if col in CATEGORY_COLS:
            # category de string: dicionario consistente entre chunks
            chunk[col] = chunk[col].astype("string").astype("category")
        elif col != DATE_COL and col not in INT_COLS and col not in FLOAT_COLS:
            chunk[col] = chunk[col].astype("string")
    return pa.Table.from_pandas(chunk, schema=_arrow_schema(list(chunk.columns)), preserve_index=False)


def _derived_names(all_cols: list[str]) -> list[str]:
    """Nomes das colunas derivadas geradas por _build_derived_clause (mesma ordem)."""
    names = []
    if "no_conta" in all_cols:
        names.append("no_conta_5d")
    if "conta_contr" in all_cols:
        names.append("conta_contr_5d")
    if "nome_lotacao" in all_cols:
        names.append("area_depto")
    return names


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


def _sqlite_regexp(pattern, string, occurrence):
    """REGEXP(pattern, texto, n) usada pela view lanctos_with_area_and_nature: n-esima ocorrencia ou 'None'.

    SQLite nao tem REGEXP nativa; sem este registro a view falha com "no such function: REGEXP".
    """
    if string is None:
        return "None"
    found = re.findall(pattern, string)
    return found[occurrence] if len(found) > occurrence else "None"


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
        date_from:  Data inicial inclusiva, formato DD/MM/YYYY (default: START_TRAIN -
                    FEATURE_HISTORY_LOOKBACK_DAYS).
        date_to:    Data final inclusiva, formato DD/MM/YYYY.
        chunk_size: Número de linhas por chunk lido do SQLite.

    Returns:
        Tupla (path do parquet gerado, numero de registros gravados).
    """

    if date_from is None:
        date_from = extraction_start().strftime("%d/%m/%Y")
    if date_to is None:
        date_to = pd.Timestamp(END_SCORE).strftime("%d/%m/%Y")

    db_path = Path(INPUT_DIR) / db_name

    if not db_path.exists():
        raise FileNotFoundError(f"SQLite nao encontrado: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.create_function("REGEXP", 3, _sqlite_regexp)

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

    # O filtro usa date(data_lancto) (aceita data com ou sem horario); os parametros chegam em DD/MM/YYYY.
    # date(data_lancto) IS NULL (formato que o SQLite nao entende ou data nula) tambem passa: essas linhas
    # nao podem sumir em silencio pelo BETWEEN; _prepare_chunk falha com exemplos.
    params = {"date_from": _to_iso(date_from), "date_to": _to_iso(date_to)}

    # Seleção, filtros e derivação de colunas delegadas ao SQLite (sem ORDER BY)
    query = f"""
        SELECT {select_clause}{derived_clause}
        FROM {SOURCE_NAME}
        WHERE emp = 'BNDE'
          AND (
                date(data_lancto) BETWEEN date(:date_from) AND date(:date_to)
                OR date(data_lancto) IS NULL
              )
          AND SUBSTR(no_conta, 1, 1) IN ('1', '2', '3', '4')
          AND cl IN ('40', '50')
          AND (estorno IS NULL OR estorno = '')
    """

    out_path = Path(INPUT_DIR) / Path(db_name).with_suffix(".parquet").name

    # Leitura em chunks + escrita incremental no parquet, com schema explicito (ver _arrow_schema).
    # O tipo de cada coluna depende so do nome, logo o schema e o mesmo em todos os chunks.
    out_columns = list(dict.fromkeys(select_cols + _derived_names(all_cols)))
    writer = None
    rows_written = 0
    try:
        chunks = pd.read_sql_query(
            query, conn,
            params=params,
            chunksize=chunk_size,
        )

        with tqdm(unit="reg", unit_scale=True, desc="Processando") as pbar:
            for chunk in chunks:
                table = _prepare_chunk(chunk)
                if writer is None:
                    writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
                writer.write_table(table)
                rows_written += len(table)
                pbar.update(len(table))

        if writer is None:
            # Periodo sem registros: grava parquet vazio no mesmo schema (nao deixa o arquivo anterior).
            empty = _prepare_chunk(pd.DataFrame({c: pd.Series(dtype=object) for c in out_columns}))
            writer = pq.ParquetWriter(out_path, empty.schema, compression="snappy")
            writer.write_table(empty)

        print(f"Concluído: {rows_written:,} registros gravados em {out_path}")
    except BaseException:
        # Falha no meio da extracao: nao deixa parquet parcial para as etapas seguintes.
        if writer:
            writer.close()
            writer = None
            out_path.unlink(missing_ok=True)
        raise
    finally:
        if writer:
            writer.close()
        conn.close()

    return out_path, rows_written


if __name__ == "__main__":
    main()
