from __future__ import annotations

import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from config import END_SCORE, START_TRAIN
from helpers import get_general_logger, log_execution_event
from paths import GENERAL_LEDGER_PATH, INPUT_DIR, MODELS_DIR, OUTPUT_DIR, PREPROCESSED_DIR, PROCESSED_DIR

SOURCE_NAME = "lanctos_with_area_and_nature"


def _sqlite_regexp(pattern, string, occurrence):
    """REGEXP(pattern, texto, n) usada pela view lanctos_with_area_and_nature: n-esima ocorrencia ou 'None'.

    SQLite nao tem REGEXP nativa; sem este registro a view falha com "no such function: REGEXP".
    """
    if string is None:
        return "None"
    found = re.findall(pattern, string)
    return found[occurrence] if len(found) > occurrence else "None"


OUTPUT_COLUMNS = ["emp", "ano", "conta_do_razao", "no_conta_5d", "descricao"]
UNIQUE_KEYS = ["emp", "ano", "conta_do_razao"]

# Numero maximo de exemplos citados nas mensagens de validacao (mesmo limite da ingestao).
MAX_ERROR_EXAMPLES = 5


def _fail(process_step: str, message: str) -> None:
    """Erro de validacao: print no stderr, evento JSON no pipeline_log.jsonl e ValueError (como na ingestao)."""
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


def _check_invalid_dates(frames: list[pd.DataFrame]) -> None:
    """Falha com contagem e exemplos quando ha lancamentos com date(data_lancto) NULL.

    A consulta deixa passar essas linhas (ano NULL, n_lancamentos e exemplo_data por grupo) para que nao
    sumam em silencio pelo BETWEEN: formato que o SQLite nao entende (dd/mm/aaaa, epoch) ou data nula.
    Mesma regra da ingestao (_prepare_chunk falha com exemplos).
    """
    bad = [f.loc[f["ano"].isna()] for f in frames if "ano" in f.columns]
    bad = [f for f in bad if len(f)]
    if not bad:
        return
    invalid = pd.concat(bad, axis=0, ignore_index=True)
    n_rows = int(pd.to_numeric(invalid["n_lancamentos"], errors="coerce").fillna(0).sum())
    examples = "; ".join(
        f"conta_do_razao={c}: {v!r}"
        for c, v in zip(
            invalid["conta_do_razao"].head(MAX_ERROR_EXAMPLES).tolist(),
            invalid["exemplo_data"].head(MAX_ERROR_EXAMPLES).tolist(),
        )
    )
    _fail(
        "validacao - data_lancto",
        f"data_lancto em formato nao reconhecido pelo SQLite (ou nula) em {n_rows} lancamento(s) "
        f"({len(invalid)} conta(s)); exemplos: {examples}. Motivo da falha: o filtro de periodo usa "
        "date(data_lancto) e essas linhas seriam descartadas sem aviso (inclusive de empresas/contas que a "
        "ingestao ignora). Formatos aceitos: YYYY-MM-DD e YYYY-MM-DD HH:MM:SS. Corrija a fonte e rode novamente.",
    )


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


def _to_iso(ddmmyyyy: str) -> str:
    """Converte DD/MM/YYYY para YYYY-MM-DD."""
    d, m, y = ddmmyyyy.split("/")
    return f"{y}-{m}-{d}"


def _upgrade_dict_indices(schema: pa.Schema) -> pa.Schema:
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
    """Normaliza conta_do_razao: strip e remocao de sufixo decimal nulo ('123.0' -> '123')."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
        text = re.sub(r"\.0+$", "", text)
    return text


def _prepare_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Canonicaliza conta_do_razao e remove contas vazias (sem dedupe; feito ao final)."""
    out = chunk.copy()
    out = out[out["ano"].notna()] if "ano" in out.columns else out
    out["conta_do_razao"] = out["conta_do_razao"].map(_canonical_account).astype("string")
    out = out[out["conta_do_razao"] != ""]
    return out[["emp", "ano", "conta_do_razao", "descricao"]]


def _finalize_ledger(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatena os chunks, deduplica por (emp, ano, conta_do_razao) apos a canonicalizacao
    (chaves distintas no SQL podem colapsar, ex.: '123' e '123.0') e tipa as colunas.

    descricao e string explicita: toda nula (ou resultado vazio) nao vira o tipo Arrow `null`.
    """
    if frames:
        out = pd.concat(frames, axis=0, ignore_index=True)
    else:
        out = pd.DataFrame({"emp": pd.Series(dtype="string"), "ano": pd.Series(dtype="string"),
                            "conta_do_razao": pd.Series(dtype="string"), "descricao": pd.Series(dtype="string")})
    out = out.drop_duplicates(subset=UNIQUE_KEYS, keep="first").reset_index(drop=True)
    out["emp"] = out["emp"].astype("string").astype("category")
    out["ano"] = out["ano"].astype("string").astype("category")
    out["conta_do_razao"] = out["conta_do_razao"].astype("string").astype("category")
    out["no_conta_5d"] = out["conta_do_razao"].astype("string").str.slice(0, 5).astype("category")
    out["descricao"] = out["descricao"].astype("string")
    return out[OUTPUT_COLUMNS]


def build_general_ledger_from_sqlite(
    db_name: str = "lanc_contabeis_sap.sqlite",
    date_from: str | None = None,
    date_to: str | None = None,
    chunk_size: int = 1_000_000,
) -> tuple[Path, int]:
    """Le o SQLite e gera um parquet de contas unicas por emp/ano/conta_do_razao.

    Regras:
    - Periodo entre START_TRAIN e END_SCORE
    - Sem filtro do primeiro digito de conta
    - Unicidade por (emp, ano, conta_do_razao), garantida apos a canonicalizacao
      da conta sobre o resultado completo (nao por chunk)
    - no_conta_5d derivado de conta_do_razao

    - Lancamentos com date(data_lancto) NULL (formato que o SQLite nao entende ou data nula) nao
      somem pelo BETWEEN: sao contados na mesma consulta (grupo com ano NULL) e geram ValueError
      com exemplos, como na ingestao

    Sem COUNT(*) previo (evita um segundo full-scan); o progresso e exibido sem total.
    O resultado agregado (GROUP BY) e pequeno e cabe em memoria: o parquet e gravado
    de uma vez ao final.
    """
    if date_from is None:
        date_from = pd.Timestamp(START_TRAIN).strftime("%d/%m/%Y")
    if date_to is None:
        date_to = pd.Timestamp(END_SCORE).strftime("%d/%m/%Y")

    db_path = Path(INPUT_DIR) / db_name
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite nao encontrado: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.create_function("REGEXP", 3, _sqlite_regexp)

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

    query = f"""
        SELECT
            emp,
            strftime('%Y', date(data_lancto)) AS ano,
            CAST(conta_do_razao AS TEXT) AS conta_do_razao,
            MIN(CAST(descricao AS TEXT)) AS descricao,
            COUNT(*) AS n_lancamentos,
            MIN(CAST(data_lancto AS TEXT)) AS exemplo_data
        FROM {SOURCE_NAME}
        WHERE (
                date(data_lancto) BETWEEN date(:date_from) AND date(:date_to)
                OR date(data_lancto) IS NULL
              )
          AND cl IN ('40', '50')
          AND (estorno IS NULL OR estorno = '')
          AND conta_do_razao IS NOT NULL
          AND TRIM(CAST(conta_do_razao AS TEXT)) <> ''
        GROUP BY emp, ano, conta_do_razao
        ORDER BY emp, ano, conta_do_razao
    """

    params = {"date_from": _to_iso(date_from), "date_to": _to_iso(date_to)}

    out_path = GENERAL_LEDGER_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    rows_written = 0

    try:
        chunks = pd.read_sql_query(query, conn, params=params, chunksize=chunk_size)
        frames: list[pd.DataFrame] = []
        raw_frames: list[pd.DataFrame] = []

        with tqdm(unit="reg", unit_scale=True, desc="Processando") as pbar:
            for chunk in chunks:
                raw_frames.append(chunk.loc[chunk["ano"].isna()] if "ano" in chunk.columns else chunk.iloc[0:0])
                frames.append(_prepare_chunk(chunk))
                pbar.update(len(chunk))

        _check_invalid_dates(raw_frames)
        ledger = _finalize_ledger(frames)
        table = pa.Table.from_pandas(ledger, preserve_index=False)
        fixed_schema = _upgrade_dict_indices(table.schema)
        writer = pq.ParquetWriter(out_path, fixed_schema, compression="snappy")
        writer.write_table(table.cast(fixed_schema))
        rows_written = len(table)

        print(f"Concluido: {rows_written:,} registros gravados em {out_path}")
    finally:
        if writer:
            writer.close()
        conn.close()

    return out_path, rows_written


if __name__ == "__main__":
    main()
