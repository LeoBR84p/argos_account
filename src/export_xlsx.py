"""Relatorio xlsx dos lancamentos analisados pelo analyze_ia, com os dados cadastrais do razao.

Entrada: o relatorio do analyze_ia (output/analyze/analyze_ia_report_<periodo>.parquet, o mais recente ou
--input), com uma linha por lancamento (id) e o motivo da LLM por documento. Os campos que a ingestao descarta
(data_entrada, usuario, nome, area, nome_lotacao, descricao) sao lidos da view do SQLite pelos ids do relatorio;
o nome da conta vem do plano de contas (input/preprocessed/general_ledger.parquet) por (emp, ano do lancamento,
no_conta completo = conta_do_razao), com o ano mais recente da conta como alternativa.

Saida: output/relatorio_<periodo>.xlsx (uma aba por bloco de ate 1.048.575 linhas).

Uso:
    python src/export_xlsx.py                       # relatorio mais recente do analyze_ia
    python src/export_xlsx.py --input <parquet>     # relatorio especifico
    python src/export_xlsx.py --skip-if-stale       # (run_pipeline) nao faz nada se o relatorio do analyze_ia
                                                    # for mais antigo que o CSV de entrada mais recente
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.cell import WriteOnlyCell  # noqa: E402
from openpyxl.styles import Font  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from helpers import get_general_logger, log_execution_event  # noqa: E402
from ingestion import _sqlite_regexp  # noqa: E402
from paths import ANALYZE_DIR, GENERAL_LEDGER_PATH, INPUT_DIR, OUTPUT_DIR  # noqa: E402

DB_NAME = "lanc_contabeis_sap.sqlite"  # mesmo arquivo da ingestao
SOURCE_NAME = "lanctos_with_area_and_nature"
REPORT_GLOB = "analyze_ia_report_*.parquet"
INPUT_CSV_GLOB = "analyze_ia_*.csv"
# Colunas lidas da view (so as que a ingestao descarta ou que o relatorio nao traz com o tipo original).
VIEW_COLUMNS = ["id", "data_lancto", "data_entrada", "tipo_doc", "usuario", "nome", "area", "nome_lotacao",
                "descricao", "no_conta", "conta_contr", "mont_mi"]
OUTPUT_COLUMNS = [
    "id", "emp", "no_doc", "data_lancto", "data_entrada", "unidade", "tipo_doc", "mont_mi",
    "motivo_atipicidade_LLM", "user", "nome_user", "area", "lotacao", "no_conta", "nome_conta", "descricao",
    "conta_contrapartida", "modelos_detectaram",
]
DATE_COLUMNS = {"data_lancto", "data_entrada"}
EXCEL_MAX_ROWS = 1_048_575  # linhas de dados por aba (1.048.576 menos o cabecalho)
COLUMN_WIDTHS = {"motivo_atipicidade_LLM": 80, "descricao": 40, "nome_conta": 40, "lotacao": 30, "nome_user": 30,
                 "modelos_detectaram": 40}
_NUMBER_RE = re.compile(r"[-+]?\d+(\.0+)?")


def _canonical_code(series: pd.Series) -> pd.Series:
    """Codigos (id, no_conta, conta_contr, no_doc) como texto: '123.0' -> '123'; nulo -> ''."""
    text = series.astype("string").str.strip().fillna("")
    numeric_like = text.str.fullmatch(_NUMBER_RE.pattern).fillna(False).astype(bool)
    return text.mask(numeric_like, text.str.replace(r"\.0+$", "", regex=True)).astype(str)


def _latest(directory: Path, pattern: str) -> Path | None:
    files = [p for p in directory.glob(pattern) if p.is_file()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def _period_from_report(path: Path) -> str:
    stem = path.stem
    return stem[len("analyze_ia_report_"):] if stem.startswith("analyze_ia_report_") else stem


def _read_report(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in ("id", "emp", "no_doc", "unidade", "mont_mi", "motivo_atipicidade", "modelos_detectaram")
               if c not in df.columns]
    if missing:
        raise ValueError(f"Relatorio do analyze_ia {path} sem as colunas {missing}; rode o analyze_ia novamente.")
    df = df.copy()
    df["id"] = _canonical_code(df["id"])
    return df


def _fetch_view_fields(ids: list[str], db_path: Path) -> pd.DataFrame:
    """Campos da view para os ids pedidos (uma varredura da view, juncao por id em tabela temporaria)."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite nao encontrado: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.create_function("REGEXP", 3, _sqlite_regexp)
    try:
        available = [r[1] for r in conn.execute(f"PRAGMA table_info({SOURCE_NAME})").fetchall()]
        if not available:
            raise RuntimeError(f"Fonte SQLite invalida: view '{SOURCE_NAME}' nao encontrada em {db_path}.")
        missing = [c for c in VIEW_COLUMNS if c not in available]
        if missing:
            raise ValueError(f"View '{SOURCE_NAME}' sem as colunas {missing} (disponiveis: {available}).")
        conn.execute("CREATE TEMP TABLE export_ids (id TEXT PRIMARY KEY)")
        conn.executemany("INSERT OR IGNORE INTO export_ids (id) VALUES (?)", [(i,) for i in ids])
        cols = ", ".join(f"v.{c}" for c in VIEW_COLUMNS if c != "id")
        # CAST(v.id AS TEXT) para casar com o id canonico do relatorio (texto sem ".0").
        query = (
            f"SELECT CAST(v.id AS TEXT) AS id, {cols} FROM {SOURCE_NAME} v "
            "JOIN export_ids e ON CAST(v.id AS TEXT) = e.id"
        )
        out = pd.read_sql_query(query, conn)
    finally:
        conn.close()
    out["id"] = _canonical_code(out["id"])
    return out.drop_duplicates(subset="id", keep="first")


def _account_names(ledger_path: Path) -> pd.DataFrame:
    if not ledger_path.exists():
        raise FileNotFoundError(f"Plano de contas nao encontrado: {ledger_path}. Rode python src/general_ledger.py.")
    gl = pd.read_parquet(ledger_path, columns=["emp", "ano", "conta_do_razao", "descricao"])
    gl = gl.assign(
        emp=gl["emp"].astype("string").str.strip().fillna(""),
        ano=pd.to_numeric(gl["ano"], errors="coerce"),
        conta=_canonical_code(gl["conta_do_razao"]),
        nome_conta=gl["descricao"].astype("string"),
    )
    return gl[["emp", "ano", "conta", "nome_conta"]]


def _attach_account_names(df: pd.DataFrame, names: pd.DataFrame) -> pd.Series:
    """Nome da conta por (emp, ano do lancamento, conta); sem match no ano, o ano mais recente da conta."""
    key = pd.DataFrame({
        "emp": df["emp"].astype("string").str.strip().fillna(""),
        "ano": pd.to_datetime(df["data_lancto"], errors="coerce").dt.year,
        "conta": df["no_conta"],
    })
    same_year = key.merge(names.dropna(subset=["ano"]), on=["emp", "ano", "conta"], how="left")["nome_conta"]
    latest = (names.sort_values("ano").drop_duplicates(subset=["emp", "conta"], keep="last")
              .set_index(["emp", "conta"])["nome_conta"])
    fallback = pd.Series(
        latest.reindex(pd.MultiIndex.from_frame(key[["emp", "conta"]])).to_numpy(), index=df.index
    )
    result = pd.Series(same_year.to_numpy(), index=df.index)
    return result.fillna(fallback).fillna("")


def build_export_frame(report: pd.DataFrame, view: pd.DataFrame, names: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Monta as colunas do xlsx; devolve (frame, ids do relatorio sem correspondencia na view)."""
    merged = report.merge(view, on="id", how="left", suffixes=("_rel", ""), validate="many_to_one")
    n_missing = int((~report["id"].isin(view["id"])).sum())
    no_conta = _canonical_code(merged["no_conta"]).where(merged["no_conta"].notna(), _canonical_code(merged["no_conta_rel"]))
    contr = _canonical_code(merged["conta_contr"]).where(merged["conta_contr"].notna(), _canonical_code(merged["conta_contr_rel"]))
    mont = pd.to_numeric(merged["mont_mi_rel"], errors="coerce").fillna(pd.to_numeric(merged["mont_mi"], errors="coerce"))
    out = pd.DataFrame({
        "id": merged["id"],
        "emp": merged["emp"].astype("string"),
        "no_doc": _canonical_code(merged["no_doc"]),
        "data_lancto": pd.to_datetime(merged["data_lancto"], errors="coerce"),
        "data_entrada": pd.to_datetime(merged["data_entrada"], errors="coerce"),
        "unidade": merged["unidade"].astype("string"),
        "tipo_doc": merged["tipo_doc"].astype("string"),
        "mont_mi": mont,
        "motivo_atipicidade_LLM": merged["motivo_atipicidade"].astype("string"),
        "user": merged["usuario"].astype("string"),
        "nome_user": merged["nome"].astype("string"),
        "area": merged["area"].astype("string"),
        "lotacao": merged["nome_lotacao"].astype("string"),
        "no_conta": no_conta,
        "descricao": merged["descricao"].astype("string"),
        "conta_contrapartida": contr,
        "modelos_detectaram": merged["modelos_detectaram"].astype("string"),
    })
    out["nome_conta"] = _attach_account_names(out, names)
    return out[OUTPUT_COLUMNS], n_missing


def write_xlsx(df: pd.DataFrame, path: Path) -> int:
    """Grava o xlsx (write-only): cabecalho em negrito congelado, filtro, datas dd/mm/aaaa, valor com 2 casas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    n_sheets = max(1, -(-len(df) // EXCEL_MAX_ROWS))
    last_col = get_column_letter(len(OUTPUT_COLUMNS))
    for s in range(n_sheets):
        chunk = df.iloc[s * EXCEL_MAX_ROWS:(s + 1) * EXCEL_MAX_ROWS]
        ws = wb.create_sheet(title="lancamentos" if n_sheets == 1 else f"lancamentos_{s + 1}")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{last_col}{len(chunk) + 1}"
        for idx, col in enumerate(OUTPUT_COLUMNS):
            ws.column_dimensions[get_column_letter(idx + 1)].width = COLUMN_WIDTHS.get(col, 16)
        header = []
        for col in OUTPUT_COLUMNS:
            cell = WriteOnlyCell(ws, value=col)
            cell.font = Font(bold=True)
            header.append(cell)
        ws.append(header)
        for row in chunk.itertuples(index=False, name=None):
            cells = []
            for col, value in zip(OUTPUT_COLUMNS, row):
                if value is None or (not isinstance(value, str) and pd.isna(value)):
                    cells.append(None)
                    continue
                if col in DATE_COLUMNS:
                    cell = WriteOnlyCell(ws, value=pd.Timestamp(value).to_pydatetime())
                    cell.number_format = "DD/MM/YYYY"
                elif col == "mont_mi":
                    cell = WriteOnlyCell(ws, value=float(value))
                    cell.number_format = "#,##0.00"
                else:
                    cell = WriteOnlyCell(ws, value=str(value))
                cells.append(cell)
            ws.append(cells)
    tmp = path.with_name(path.name + ".tmp")
    wb.save(tmp)
    tmp.replace(path)
    return n_sheets


def _is_stale(report: Path) -> bool:
    """Relatorio mais antigo que o CSV de entrada mais recente (outcome_reader rodou depois do analyze_ia)."""
    latest_csv = _latest(OUTPUT_DIR, INPUT_CSV_GLOB)
    return latest_csv is not None and latest_csv.stat().st_mtime > report.stat().st_mtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera o xlsx dos lancamentos analisados pelo analyze_ia.")
    parser.add_argument("--input", type=Path, default=None, help=f"Relatorio do analyze_ia (padrao: {REPORT_GLOB} mais recente).")
    parser.add_argument("--db", type=Path, default=INPUT_DIR / DB_NAME, help="SQLite de origem (padrao: o da ingestao).")
    parser.add_argument("--output", type=Path, default=None, help="Arquivo xlsx (padrao: output/relatorio_<periodo>.xlsx).")
    parser.add_argument("--skip-if-stale", action="store_true",
                        help="Nao faz nada (exit 0) se nao houver relatorio ou se ele for anterior ao CSV do outcome_reader.")
    args = parser.parse_args(argv)
    logger = get_general_logger(__file__)
    start = datetime.now()

    report_path = args.input or _latest(ANALYZE_DIR, REPORT_GLOB)
    if report_path is None or (args.skip_if_stale and _is_stale(report_path)):
        reason = "nenhum relatorio do analyze_ia" if report_path is None else f"{report_path.name} anterior ao ultimo analyze_ia_*.csv"
        if args.skip_if_stale:
            print(f"export_xlsx pulado: {reason}. Rode python src/proxy.py --run \"python src/analyze_ia.py\" e depois este script.")
            log_execution_event(logger, executed_file=__file__, process_step="export_xlsx", start_time=start, end_time=datetime.now(), result=f"pulado: {reason}")
            return 0
        print(f"ERRO: {reason} em {ANALYZE_DIR}. Rode o analyze_ia antes.", file=sys.stderr)
        return 1

    report = _read_report(report_path)
    view = _fetch_view_fields(report["id"].unique().tolist(), args.db)
    names = _account_names(GENERAL_LEDGER_PATH)
    export_df, n_missing = build_export_frame(report, view, names)
    if n_missing:
        print(f"AVISO: {n_missing} id(s) do relatorio sem correspondencia na view do SQLite (campos do razao vazios).", file=sys.stderr)
    no_name = int((export_df["nome_conta"] == "").sum())
    if no_name:
        print(f"AVISO: {no_name} linha(s) sem nome_conta no plano de contas (general_ledger).", file=sys.stderr)

    out_path = args.output or OUTPUT_DIR / f"relatorio_{_period_from_report(report_path)}.xlsx"
    n_sheets = write_xlsx(export_df, out_path)
    print(f"xlsx: {out_path} ({len(export_df):,} linha(s), {n_sheets} aba(s); fonte: {report_path.name})")
    log_execution_event(
        logger, executed_file=__file__, process_step="export_xlsx", start_time=start, end_time=datetime.now(),
        result=f"linhas={len(export_df)}; abas={n_sheets}; ids_sem_view={n_missing}; sem_nome_conta={no_name}; saida={out_path.name}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
