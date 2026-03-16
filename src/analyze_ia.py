from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import boto3
import pandas as pd
from botocore.exceptions import ProxyConnectionError
import proxy as proxy_helper
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event

from paths import ANALYZE_DIR, AWS_KEY_PATH, OUTPUT_DIR, PANEL_SCORE_PATH, RAW_LEDGER_PATH

DEFAULT_MODEL_ID = "qwen.qwen3-next-80b-a3b"
DEFAULT_REGION = "sa-east-1"

THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parent
ANALYZE_OUTPUT_DIR = ANALYZE_DIR


@dataclass
class LLMOutput:
    motivo: str
    confianca: float | None
    bruto: str


def main() -> None:
    logger = get_general_logger(__file__)
    total_steps = 7

    def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"{step_idx}/{total_steps} - {step_name}",
            start_time=step_start,
            end_time=datetime.now(),
            result=result,
        )

    args = parse_args()

    with tqdm(total=total_steps, desc="Pipeline Analyze IA", unit="etapa") as pbar:
        step_start = datetime.now()
        csv_path = _resolve_input_csv_path(args.csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV nao encontrado: {csv_path}")

        parquet_path = _make_input_parquet_path(csv_path, args.parquet)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet nao encontrado: {parquet_path}")

        output_html, output_csv, output_parquet = _resolve_output_paths(csv_path, args.output_stem)
        _log_step(1, "resolver caminhos", step_start, f"csv={csv_path.name}; parquet={parquet_path.name}")
        pbar.update(1)

        step_start = datetime.now()
        input_df = _load_input_csv(csv_path)
        analysis_df = _load_analysis_parquet(parquet_path)
        _log_step(2, "carregar csv e parquet", step_start, f"csv_rows={len(input_df)}; parquet_rows={len(analysis_df)}")
        pbar.update(1)

        step_start = datetime.now()
        matched = analysis_df.merge(
            input_df[["csv_row", "emp_key", "no_doc_key", "data_lancto_key"]],
            on=["emp_key", "no_doc_key", "data_lancto_key"],
            how="inner",
        )
        if args.limit is not None and args.limit > 0:
            matched = matched.head(args.limit).copy()
        _log_step(3, "filtrar registros alvo", step_start, f"matched_rows={len(matched)}")
        pbar.update(1)

        if matched.empty:
            step_start = datetime.now()
            html = _render_html([], csv_path.name, parquet_path.name)
            _save_outputs(
                html=html,
                rows=[],
                html_path=output_html,
                csv_path=output_csv,
                parquet_path=output_parquet,
            )
            _log_step(4, "persistir saida vazia", step_start, "sem_registros")
            pbar.update(4)
            print(f"Nenhum registro encontrado para as chaves do CSV.")
            print(f"HTML: {output_html}")
            print(f"CSV: {output_csv}")
            print(f"Parquet: {output_parquet}")
            return

        step_start = datetime.now()
        target_keys = matched[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates().copy()
        painel_subset = _load_painel_score_subset(target_keys)
        matched = _attach_ids(matched, painel_subset)

        ledger_subset = _load_ledger_by_ids(matched["id"])
        enriched = matched.merge(ledger_subset, on="id", how="left", suffixes=("", "_ledger"))
        if "mont_mi_ledger" in enriched.columns:
            enriched["mont_mi_original"] = enriched["mont_mi_ledger"]
        else:
            enriched["mont_mi_original"] = enriched["mont_mi"]
        _log_step(4, "enriquecer com ids e ledger", step_start, f"enriched_rows={len(enriched)}")
        pbar.update(1)

        step_start = datetime.now()
        bedrock_client = None
        if not args.dry_run:
            _ensure_proxy_configured_for_bedrock()
            token_file = Path(args.aws_token_file) if args.aws_token_file else AWS_KEY_PATH
            _prepare_token(token_file)
            bedrock_client = _build_bedrock_client(args.region)
            mode_result = f"llm_on; model_id={args.model_id}; region={args.region}"
        else:
            mode_result = "dry_run"
        _log_step(5, "preparar acesso llm", step_start, mode_result)
        pbar.update(1)

        step_start = datetime.now()
        rows: list[dict[str, Any]] = []
        llm_ok_count = 0
        llm_error_count = 0
        first_non_proxy_error_logged = False
        group_cols = ["emp", "no_doc", "data_lancto"]
        grouped_records = list(enriched.groupby(group_cols, dropna=False, sort=False))
        total_groups = len(grouped_records)

        for (emp_key, no_doc_key, data_key), group_df in tqdm(
            grouped_records,
            total=total_groups,
            desc="Gerando explicacoes IA (por grupo)",
            unit="grupo",
        ):
            group_items: list[dict[str, Any]] = []
            models_union: set[str] = set()
            data_lancto_fmt = ""

            for row_dict in group_df.to_dict(orient="records"):
                row_s = pd.Series(row_dict)
                modelos = _extract_signaled_models(row_s)
                models_union.update(modelos)

                data_lancto_ts = pd.to_datetime(pd.Series([row_s.get("data_lancto")]), errors="coerce").iloc[0]
                if not data_lancto_fmt and pd.notna(data_lancto_ts):
                    data_lancto_fmt = data_lancto_ts.strftime("%d/%m/%Y")

                group_items.append(
                    {
                        "area_depto": row_s.get("area_depto"),
                        "id": row_s.get("id"),
                        "no_conta": row_s.get("no_conta"),
                        "conta_contr": row_s.get("conta_contr"),
                        "mont_mi": _safe_float(row_s.get("mont_mi_original")),
                        "n_modelos_sinalizado": len(modelos),
                        "modelos_detectaram": modelos,
                        "media": _safe_float(row_s.get("avg")),
                        "mediana": _safe_float(row_s.get("median")),
                        "lower_bound": _safe_float(row_s.get("lower_bound")),
                        "upper_bound": _safe_float(row_s.get("upper_bound")),
                        "features_context": _extract_feature_context(row_s),
                    }
                )

            llm_payload = {
                "emp": emp_key,
                "no_doc": no_doc_key,
                "data_lancto": data_lancto_fmt,
                "n_registros_grupo": int(len(group_items)),
                "n_modelos_sinalizado": int(len(models_union)),
                "modelos_detectaram": sorted(models_union),
                "registros_grupo": group_items,
            }

            if args.dry_run:
                llm = LLMOutput(
                    motivo="DRY-RUN: sem chamada LLM. Validacao estrutural concluida.",
                    confianca=None,
                    bruto="",
                )
                llm_ok_count += 1
            else:
                llm = _call_llm_reason(
                    bedrock_client,
                    model_id=args.model_id,
                    record_payload=llm_payload,
                )
                if llm.bruto.startswith("LLM_ERROR:"):
                    llm_error_count += 1
                    if not first_non_proxy_error_logged:
                        print("Aviso: falha nao-proxy na LLM detectada; mantendo envio 1 a 1 por grupo.")
                        print(f"Detalhe da falha LLM: {llm.bruto[:500]}")
                        first_non_proxy_error_logged = True
                else:
                    llm_ok_count += 1

            for row_dict in group_df.to_dict(orient="records"):
                row_s = pd.Series(row_dict)
                modelos = _extract_signaled_models(row_s)
                row_data_lancto_fmt = ""
                row_data_lancto_ts = pd.to_datetime(pd.Series([row_s.get("data_lancto")]), errors="coerce").iloc[0]
                if pd.notna(row_data_lancto_ts):
                    row_data_lancto_fmt = row_data_lancto_ts.strftime("%d/%m/%Y")

                rows.append(
                    {
                        "csv_row": int(pd.to_numeric(pd.Series([row_s.get("csv_row")]), errors="coerce").fillna(0).iloc[0]),
                        "emp": row_s.get("emp"),
                        "no_doc": row_s.get("no_doc"),
                        "data_lancto_fmt": row_data_lancto_fmt,
                        "area_depto": row_s.get("area_depto"),
                        "id": row_s.get("id", ""),
                        "no_conta": row_s.get("no_conta", ""),
                        "conta_contr": row_s.get("conta_contr", ""),
                        "mont_mi_original": _safe_float(row_s.get("mont_mi_original")),
                        "mont_mi_original_fmt": _format_brl(row_s.get("mont_mi_original"), decimals=2),
                        "n_modelos_sinalizado": len(modelos),
                        "modelos_detectaram": modelos,
                        "avg": _safe_float(row_s.get("avg")),
                        "median": _safe_float(row_s.get("median")),
                        "lower_bound": _safe_float(row_s.get("lower_bound")),
                        "upper_bound": _safe_float(row_s.get("upper_bound")),
                        "avg_fmt": _format_brl(row_s.get("avg"), decimals=2),
                        "median_fmt": _format_brl(row_s.get("median"), decimals=2),
                        "lower_bound_fmt": _format_brl(row_s.get("lower_bound"), decimals=2),
                        "upper_bound_fmt": _format_brl(row_s.get("upper_bound"), decimals=2),
                        "features_context": _extract_feature_context(row_s),
                        "motivo_atipicidade": llm.motivo,
                        "confianca_ia": llm.confianca,
                        "llm_bruto": llm.bruto,
                    }
                )
        _log_step(
            6,
            "gerar explicacoes llm",
            step_start,
            (
                f"rows_processadas={len(rows)}; grupos_processados={total_groups}; "
                f"envios_llm_ok={llm_ok_count}; envios_llm_fallback_non_proxy={llm_error_count}"
            ),
        )
        pbar.update(1)

        step_start = datetime.now()
        html = _render_html(rows, csv_path.name, parquet_path.name)
        _save_outputs(
            html=html,
            rows=rows,
            html_path=output_html,
            csv_path=output_csv,
            parquet_path=output_parquet,
        )
        _log_step(7, "persistir saidas", step_start, f"rows={len(rows)}; html={output_html.name}")
        pbar.update(1)

    print(f"HTML: {output_html}")
    print(f"CSV: {output_csv}")
    print(f"Parquet: {output_parquet}")
    print(f"Registros analisados: {len(rows)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Enriquece registros do analyze_ia_[period].csv com dados deterministas em Python "
            "e usa LLM na AWS apenas para inferir motivo de atipicidade e confianca."
        )
    )
    parser.add_argument(
        "--csv",
        default=None,
        help=(
            "Caminho do arquivo analyze_ia_[period].csv. "
            "Se omitido, seleciona automaticamente o arquivo mais recente em output/."
        ),
    )
    parser.add_argument("--parquet", default=None, help="Caminho opcional para analise_[period].parquet")
    parser.add_argument("--output-stem", default=None, help="Prefixo opcional para os arquivos de saida")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help=f"Model ID Bedrock (padrao: {DEFAULT_MODEL_ID})")
    parser.add_argument("--region", default=DEFAULT_REGION, help=f"Regiao AWS (padrao: {DEFAULT_REGION})")
    parser.add_argument(
        "--aws-token-file",
        default=None,
        help=f"Arquivo de chave AWS. Se omitido, usa {AWS_KEY_PATH.name} no root.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limita quantidade de registros analisados")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nao chama LLM; preenche motivo/confianca com placeholders para validar pipeline.",
    )
    return parser.parse_args()


def _infer_period_from_csv_name(path: Path) -> str:
    patterns = [r"^analyze_ia_(.+)\.csv$", r"^analyse_ia_(.+)\.csv$"]
    for pattern in patterns:
        m = re.match(pattern, path.name, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    raise ValueError(
        "Nome do CSV deve seguir o padrao analyze_ia_[period].csv para inferir o parquet automaticamente."
    )


def _resolve_input_csv_path(explicit_csv: str | None) -> Path:
    if explicit_csv:
        candidate = Path(explicit_csv)
        if candidate.exists():
            return candidate
        fallback = OUTPUT_DIR / explicit_csv
        return fallback

    candidates = sorted(
        list(OUTPUT_DIR.glob("analyze_ia_*.csv")) + list(OUTPUT_DIR.glob("analyse_ia_*.csv")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("Nenhum arquivo analyze_ia_*.csv encontrado em output/.")
    return candidates[0]


def _parse_brl_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    cleaned = text.replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _format_brl(value: Any, decimals: int = 2) -> str:
    num = _parse_brl_number(value)
    if num is None:
        return ""
    us = f"{num:,.{max(int(decimals), 0)}f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


def _norm_emp(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.upper()


def _norm_no_doc(series: pd.Series) -> pd.Series:
    as_str = series.astype("string").str.strip()
    numeric_mask = as_str.str.fullmatch(r"[-+]?\d+(\.0+)?", na=False)
    out = as_str.copy()
    out.loc[numeric_mask] = out.loc[numeric_mask].str.replace(r"\.0+$", "", regex=True)
    return out


def _norm_date_ddmmyyyy(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format="%d/%m/%Y", errors="coerce", dayfirst=True)
    fallback = pd.to_datetime(series, errors="coerce", dayfirst=True)
    out = parsed.fillna(fallback)
    return out.dt.normalize()


def _norm_date_any(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", dayfirst=True).dt.normalize()


def _load_input_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str)
    expected = {"emp", "no_doc", "data_lancto"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"CSV sem colunas obrigatorias: {sorted(missing)}")

    out = df.copy()
    out["csv_row"] = range(1, len(out) + 1)
    out["emp_key"] = _norm_emp(out["emp"])
    out["no_doc_key"] = _norm_no_doc(out["no_doc"])
    out["data_lancto_key"] = _norm_date_ddmmyyyy(out["data_lancto"])
    out = out.dropna(subset=["data_lancto_key"]).copy()
    return out


def _load_analysis_parquet(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    required = {"emp", "no_doc", "data_lancto", "no_conta_5d", "area_depto", "mont_mi"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Parquet sem colunas obrigatorias: {sorted(missing)}")

    out = df.copy()
    out["emp_key"] = _norm_emp(out["emp"])
    out["no_doc_key"] = _norm_no_doc(out["no_doc"])
    out["data_lancto_key"] = _norm_date_any(out["data_lancto"])
    out = out.dropna(subset=["data_lancto_key"]).copy()
    return out


def _load_painel_score_subset(target_keys: pd.DataFrame) -> pd.DataFrame:
    cols = ["id", "emp", "no_doc", "data_lancto", "no_conta_5d", "area_depto", "mont_mi"]
    painel = pd.read_parquet(PANEL_SCORE_PATH, columns=cols, engine="pyarrow")
    painel["emp_key"] = _norm_emp(painel["emp"])
    painel["no_doc_key"] = _norm_no_doc(painel["no_doc"])
    painel["data_lancto_key"] = _norm_date_any(painel["data_lancto"])

    key_df = target_keys[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates()
    return painel.merge(key_df, on=["emp_key", "no_doc_key", "data_lancto_key"], how="inner")


def _attach_ids(analysis_df: pd.DataFrame, painel_df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["emp_key", "no_doc_key", "data_lancto_key", "no_conta_5d", "area_depto"]
    working = analysis_df.copy()
    painel = painel_df.copy()

    working["mont_mi"] = pd.to_numeric(working["mont_mi"], errors="coerce")
    painel["mont_mi"] = pd.to_numeric(painel["mont_mi"], errors="coerce")

    grouped: dict[tuple[Any, ...], pd.DataFrame] = {
        key: grp.loc[:, ["id", "mont_mi"]].reset_index(drop=True)
        for key, grp in painel.groupby(key_cols, dropna=False, observed=False)
    }

    ids: list[Any] = []
    for row in working.itertuples(index=False):
        key = (row.emp_key, row.no_doc_key, row.data_lancto_key, row.no_conta_5d, row.area_depto)
        cand = grouped.get(key)
        if cand is None or cand.empty:
            ids.append(pd.NA)
            continue
        if len(cand) == 1:
            ids.append(cand.iloc[0]["id"])
            continue

        if pd.isna(row.mont_mi):
            ids.append(cand.iloc[0]["id"])
            continue

        row_mont = _safe_float(row.mont_mi)
        if row_mont is None:
            ids.append(cand.iloc[0]["id"])
            continue

        deltas = (cand["mont_mi"] - row_mont).abs()
        pick_idx = int(deltas.fillna(float("inf")).idxmin())
        ids.append(cand.loc[pick_idx, "id"])

    working["id"] = ids
    return working


def _load_ledger_by_ids(ids: pd.Series) -> pd.DataFrame:
    valid_ids = pd.Series(ids.dropna().unique())
    if valid_ids.empty:
        return pd.DataFrame(columns=["id", "no_conta", "conta_contr", "mont_mi"])

    ledger = pd.read_parquet(RAW_LEDGER_PATH, columns=["id", "no_conta", "conta_contr", "mont_mi"], engine="pyarrow")
    ledger = ledger[ledger["id"].isin(valid_ids)].copy()
    return ledger.drop_duplicates(subset=["id"], keep="first")


def _extract_signaled_models(row: pd.Series) -> list[str]:
    models: list[str] = []
    for col in row.index:
        if not col.startswith("atipico_"):
            continue
        if col.startswith("atipico_degree_"):
            continue
        if col == "atipico":
            continue
        value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
        if pd.notna(value) and int(value) == 1:
            models.append(col.replace("atipico_", ""))
    return sorted(models)


def _extract_feature_context(row: pd.Series) -> dict[str, Any]:
    blacklist = {
        "csv_row",
        "emp",
        "no_doc",
        "data_lancto",
        "emp_key",
        "no_doc_key",
        "data_lancto_key",
        "id",
        "no_conta",
        "conta_contr",
        "motivo_atipicidade",
        "confianca_ia",
    }

    out: dict[str, Any] = {}
    for col in row.index:
        if col in blacklist:
            continue
        if col.startswith("atipico_"):
            continue
        value = row[col]
        if pd.isna(value):
            continue
        out[col] = value
    return out


def _safe_float(value: Any) -> float | None:
    num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(num):
        return None
    return float(num)


def _models_context_for_prompt() -> str:
    return (
        "Modelos utilizados (nomes iguais aos enviados em modelos_detectaram):\n"
        "- iqr: regra robusta de dispersao por intervalo interquartil; procura valores muito fora da faixa esperada.\n"
        "- isoforest: isolamento por particoes aleatorias; procura pontos raros e facilmente isolaveis no espaco de features.\n"
        "- lof: densidade local comparada a vizinhos; procura amostras com densidade local anormal.\n"
        "- autoencoder: reconstrucao neural de padroes usuais; procura alto erro de reconstrucao em comportamento incomum.\n"
        "- tcnautoencoder: autoencoder temporal convolucional; procura desvios na dinamica/estrutura temporal dos sinais.\n"
        "- ecod: caudas extremas por distribuicao empirica; procura observacoes em regioes de baixa probabilidade.\n"
        "- hbos: histogramas por feature; procura bins raros e combinacoes improvaveis entre variaveis.\n"
        "- copod: deteccao por copulas empiricas e caudas; procura dependencia atipica entre variaveis e extremos multivariados.\n"
        "- benfordregression: aderencia de frequencias de digitos com regressao; procura padroes numericos inconsistentes com Benford esperado no contexto.\n"
        "- kdeadaptive: densidade por KDE adaptativo; procura regioes de baixa densidade com threshold calibrado.\n"
        "- eif: isolation forest estendido (hiperplanos); procura anomalias multivariadas com fronteiras de isolamento mais flexiveis.\n"
        "- knn: distancia a vizinhos mais proximos; procura pontos distantes de sua vizinhanca natural.\n"
        "- fastabod: variacao angular entre vizinhos; procura inconsistencias de perspectiva local/geomentria angular.\n"
        "- mcd: covariancia robusta (minimum covariance determinant); procura alta distancia de Mahalanobis robusta.\n"
        "- gmm: mistura gaussiana; procura baixa verossimilhanca sob componentes gaussianos ajustados.\n"
    )


def _features_context_for_prompt() -> str:
    return (
        "Campos e features informados no caso (com significado):\n"
        "- emp: empresa/codigo da entidade contabilem que o lancamento ocorreu.\n"
        "- no_doc: numero do documento contabil analisado.\n"
        "- data_lancto: data do lancamento no formato dd/mm/aaaa.\n"
        "- unidade: unidade organizacional (area_depto).\n"
        "- id: identificador tecnico do registro no dataset bruto.\n"
        "- no_conta: conta contabil detalhada do registro.\n"
        "- conta_contr: conta de contrapartida associada ao lancamento.\n"
        "- mont_mi: valor monetario do lancamento para analise.\n"
        "- n_modelos_sinalizado: quantidade de modelos que marcaram o caso como atipico.\n"
        "- modelos_detectaram: lista nominal dos modelos que sinalizaram atipicidade.\n"
        "- media: media historica/esperada no contexto comparativo do caso.\n"
        "- mediana: mediana historica/esperada no contexto comparativo do caso.\n"
        "- lower_bound: limite inferior de referencia para faixa esperada.\n"
        "- upper_bound: limite superior de referencia para faixa esperada.\n"
        "- features_context: dicionario com features deterministicas adicionais do pipeline (por exemplo, sinais, escalas, variaveis de frequencia e temporalidade).\n"
        "Interpretacao de features_context:\n"
        "- as chaves podem variar por registro e por modelo, entao use apenas as presentes no caso;\n"
        "- nao assuma semantica para chaves ausentes;\n"
        "- trate os valores como calculos deterministas ja validados no pipeline.\n"
    )


def prompts_aws(record: dict[str, Any]) -> tuple[str, str]:
    prompt_system = (
        "Voce e um analista de anomalias contabil com foco em explicabilidade. "
        "Seu papel aqui NAO e recalcular sinais e NAO e inventar dados. "
        "Use apenas o contexto fornecido e responda em JSON estrito."
    )

    prompt_user = (
        "Contexto do projeto:\n"
        "- Projeto de identificacao de registros atipicos por modelos estatisticos e de aprendizagem de maquina.\n"
        "- As informacoes numericas e cadastrais abaixo foram calculadas em Python e devem ser tratadas como fonte da verdade.\n"
        "- Sua tarefa e inferir APENAS o motivo de atipicidade, com foco causal e objetivo, sem alucinacao.\n\n"
        + _models_context_for_prompt()
        + "\n"
        + _features_context_for_prompt()
        + "\n"
        "Regras:\n"
        "1) Nao invente campos, regras ou valores.\n"
        "2) Se evidencias forem insuficientes, diga explicitamente isso no motivo.\n"
        "3) Confianca deve ser numero de 0 a 100.\n"
        "4) Responda SOMENTE JSON no formato:\n"
        "{\"motivo_atipicidade\": \"...\", \"confianca_ia\": 0}\n\n"
        f"Caso:\n{json.dumps(record, ensure_ascii=False, default=str, indent=2)}"
    )

    return prompt_system, prompt_user


def _extract_text_from_bedrock_response(response: dict[str, Any]) -> str:
    content = response.get("output", {}).get("message", {}).get("content", [])
    if not content:
        return ""
    part = content[0]
    if isinstance(part, dict):
        if "text" in part:
            return str(part["text"])
        if "reasoningContent" in part:
            return str(part.get("reasoningContent", {}).get("reasoningText", {}).get("text", ""))
    return str(part)


def _parse_llm_json(raw_text: str) -> LLMOutput:
    text = (raw_text or "").strip()
    if not text:
        return LLMOutput(motivo="Sem resposta da LLM.", confianca=None, bruto="")

    json_candidate = text
    if not text.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            json_candidate = match.group(0)

    try:
        payload = json.loads(json_candidate)
        motivo = str(payload.get("motivo_atipicidade", "")).strip() or "Motivo nao informado pela LLM."
        conf = payload.get("confianca_ia")
        conf_num = None
        if conf is not None:
            try:
                conf_num = max(0.0, min(100.0, float(conf)))
            except Exception:
                conf_num = None
        return LLMOutput(motivo=motivo, confianca=conf_num, bruto=text)
    except Exception:
        return LLMOutput(motivo=text[:2000], confianca=None, bruto=text)


def _call_llm_reason(bedrock_client: Any, *, model_id: str, record_payload: dict[str, Any]) -> LLMOutput:
    prompt_system, prompt_user = prompts_aws(record_payload)
    messages = [
        {
            "role": "user",
            "content": [{"text": prompt_system + "\n\n" + prompt_user}],
        }
    ]

    try:
        response = bedrock_client.converse(
            modelId=model_id,
            messages=messages,
            inferenceConfig={"temperature": 0.1, "topP": 0.9, "maxTokens": 500},
        )
        raw_text = _extract_text_from_bedrock_response(response)
        return _parse_llm_json(raw_text)
    except ProxyConnectionError as exc:
        raise RuntimeError(
            "Falha de conexao com proxy durante chamada LLM. "
            "Verifique credenciais/formato de usuario do proxy e conectividade de tunel HTTPS. "
            f"Detalhe: {exc}"
        ) from exc
    except Exception as exc:
        err_name = type(exc).__name__
        err_text = str(exc).strip()
        motivo = (
            "LLM indisponivel (falha de conexao/rede). "
            "Analise manteve campos deterministas; motivo IA em fallback."
        )
        bruto = f"LLM_ERROR: {err_name}: {err_text}"[:2000]
        return LLMOutput(motivo=motivo, confianca=None, bruto=bruto)


def _prepare_token(token_file: Path | None) -> None:
    env_token = os.getenv("AWS_BEARER_TOKEN_BEDROCK", "").strip()
    if env_token:
        return

    if token_file is None or not token_file.exists():
        raise FileNotFoundError(
            "Chave AWS nao encontrada. Defina AWS_BEARER_TOKEN_BEDROCK ou crie o arquivo aws.key na raiz do projeto."
        )

    token_value = token_file.read_text(encoding="utf-8").strip()
    if not token_value:
        raise ValueError(f"Arquivo de chave vazio: {token_file}")
    os.environ["AWS_BEARER_TOKEN_BEDROCK"] = token_value


def _build_bedrock_client(region: str) -> Any:
    return boto3.client("bedrock-runtime", region_name=region)


def _ensure_proxy_configured_for_bedrock() -> None:
    proxy_keys = ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]
    proxy_values = [str(os.getenv(key, "")).strip() for key in proxy_keys]
    proxy_values = [value for value in proxy_values if value]

    def _looks_loopback_proxy(url: str) -> bool:
        value = url.lower()
        return "127.0.0.1" in value or "localhost" in value or "0.0.0.0" in value

    has_non_loopback_proxy = any(not _looks_loopback_proxy(value) for value in proxy_values)
    if has_non_loopback_proxy:
        return

    if proxy_values:
        print("Proxy atual aponta para loopback/localhost; solicitando configuracao valida para Bedrock.")

    env_user = os.getenv("PROXY_USER", "").strip()
    env_pass = os.getenv("PROXY_PASSWORD", "").strip()
    if env_user and env_pass:
        proxy_url = proxy_helper.configure_proxy(user_id=env_user, password=env_pass)
        print(f"Proxy configurado automaticamente via PROXY_USER/PROXY_PASSWORD: {proxy_helper._mask_proxy_url(proxy_url)}")
        return

    if not sys.stdin.isatty():
        raise RuntimeError(
            "Proxy nao configurado e execucao nao-interativa detectada. "
            "Defina HTTP_PROXY/HTTPS_PROXY ou PROXY_USER/PROXY_PASSWORD."
        )

    print("Proxy nao detectado. Iniciando configuracao interativa via proxy.py...")
    proxy_helper.configure_proxy_interactive()


def _make_input_parquet_path(csv_path: Path, explicit_parquet: str | None) -> Path:
    if explicit_parquet:
        return Path(explicit_parquet)
    period = _infer_period_from_csv_name(csv_path)
    return OUTPUT_DIR / f"analise_{period}.parquet"


def _resolve_output_paths(csv_path: Path, output_stem: str | None) -> tuple[Path, Path, Path]:
    ANALYZE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if output_stem:
        stem = output_stem.strip()
    else:
        period = _infer_period_from_csv_name(csv_path)
        stem = f"analyze_ia_report_{period}"
    base = ANALYZE_OUTPUT_DIR / stem
    return base.with_suffix(".html"), base.with_suffix(".csv"), base.with_suffix(".parquet")


def _render_html(rows: list[dict[str, Any]], csv_name: str, parquet_name: str) -> str:
    cards: list[str] = []
    for row in rows:
        modelos_text = ", ".join(row["modelos_detectaram"]) if row["modelos_detectaram"] else "(nenhum)"
        conf_text = "" if row["confianca_ia"] is None else f"{row['confianca_ia']:.1f}%"
        features = row.get("features_context", {})
        features_html = "<br>".join(
            f"<span class='k'>{escape(str(k))}</span>: <span class='v'>{escape(str(v))}</span>"
            for k, v in features.items()
        )
        if not features_html:
            features_html = "(sem features adicionais)"

        cards.append(
            "<section class='card'>"
            f"<div class='l1'>[{row['csv_row']}] emp: {escape(str(row['emp']))} | no_doc: {escape(str(row['no_doc']))} | "
            f"data_lancto: {escape(str(row['data_lancto_fmt']))} | Unidade: {escape(str(row.get('area_depto', '')))}</div>"
            f"<div class='l2'>id: {escape(str(row.get('id', '')))} | no_conta: {escape(str(row.get('no_conta', '')))} | "
            f"conta_contr: {escape(str(row.get('conta_contr', '')))} | mont_mi: {escape(str(row.get('mont_mi_original_fmt', '')))} | "
            f"n modelos sinalizado: {int(row.get('n_modelos_sinalizado', 0))}</div>"
            "<div class='ctx-title'>Contexto</div>"
            f"<div class='l3'>media: {escape(str(row.get('avg_fmt', '')))} | mediana: {escape(str(row.get('median_fmt', '')))} | "
            f"lower_bound: {escape(str(row.get('lower_bound_fmt', '')))} | upper_bound: {escape(str(row.get('upper_bound_fmt', '')))}</div>"
            "<div class='ctx-title'>Nome dos modelos que detectaram</div>"
            f"<div class='l4'>{escape(modelos_text)}</div>"
            "<div class='ctx-title'>Features e parametros (deterministico)</div>"
            f"<div class='l5'>{features_html}</div>"
            "<div class='ctx-title'>Motivo de atipicidade (LLM)</div>"
            f"<div class='l6'>{escape(str(row.get('motivo_atipicidade', '')))}</div>"
            f"<div class='l7'>Grau de confianca da IA: {escape(conf_text)}</div>"
            "</section>"
        )

    generated_at = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    body = "\n".join(cards)

    return f"""<!DOCTYPE html>
<html lang=\"pt-BR\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Relatorio Analyze IA</title>
  <style>
    :root {{ --bg:#f5f1ea; --ink:#1f2328; --card:#ffffff; --line:#d9cdbf; --accent:#874f1d; --muted:#5f6a76; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: Georgia, 'Times New Roman', serif; color:var(--ink); background:radial-gradient(circle at 20% 0%, #e9dccf 0%, transparent 35%), radial-gradient(circle at 100% 10%, #efe3d7 0%, transparent 40%), var(--bg); padding:24px; }}
    .wrap {{ max-width:1200px; margin:0 auto; }}
    h1 {{ margin:0 0 8px 0; color:#44240a; }}
    .meta {{ color:var(--muted); margin-bottom:16px; }}
    .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin:0 0 14px 0; box-shadow:0 10px 28px rgba(44,22,2,.08); }}
    .ctx-title {{ margin:10px 0 4px 0; color:var(--accent); font-weight:700; }}
    .l1,.l2,.l3,.l4,.l5,.l6,.l7 {{ line-height:1.45; }}
    .k {{ color:#4b2d12; font-weight:700; }}
    @media (max-width:800px) {{ body {{ padding:14px; }} .card {{ padding:12px; }} }}
  </style>
</head>
<body>
  <div class=\"wrap\">
    <h1>Analyze IA - Motivos de Atipicidade</h1>
    <div class=\"meta\">Gerado em: {escape(generated_at)} | CSV: {escape(csv_name)} | Parquet: {escape(parquet_name)} | Registros: {len(rows)}</div>
    {body}
  </div>
</body>
</html>
"""


def _to_export_dataframe(records_out: list[dict[str, Any]]) -> pd.DataFrame:
    if not records_out:
        return pd.DataFrame(
            columns=[
                "csv_row",
                "emp",
                "no_doc",
                "data_lancto",
                "unidade",
                "id",
                "no_conta",
                "conta_contr",
                "mont_mi",
                "n_modelos_sinalizado",
                "media",
                "mediana",
                "lower_bound",
                "upper_bound",
                "modelos_detectaram",
                "motivo_atipicidade",
                "confianca_ia",
                "llm_bruto",
                "features_context_json",
            ]
        )

    df = pd.DataFrame(records_out)
    out = pd.DataFrame()
    out["csv_row"] = pd.to_numeric(df["csv_row"], errors="coerce").fillna(0).astype("int64")
    out["emp"] = df["emp"].astype("string")
    out["no_doc"] = df["no_doc"].astype("string")
    out["data_lancto"] = df["data_lancto_fmt"].astype("string")
    out["unidade"] = df["area_depto"].astype("string")
    out["id"] = df["id"].astype("string")
    out["no_conta"] = df["no_conta"].astype("string")
    out["conta_contr"] = df["conta_contr"].astype("string")
    out["mont_mi"] = pd.to_numeric(df["mont_mi_original"], errors="coerce")
    out["n_modelos_sinalizado"] = pd.to_numeric(df["n_modelos_sinalizado"], errors="coerce").fillna(0).astype("int64")
    out["media"] = pd.to_numeric(df["avg"], errors="coerce")
    out["mediana"] = pd.to_numeric(df["median"], errors="coerce")
    out["lower_bound"] = pd.to_numeric(df["lower_bound"], errors="coerce")
    out["upper_bound"] = pd.to_numeric(df["upper_bound"], errors="coerce")
    out["modelos_detectaram"] = df["modelos_detectaram"].apply(lambda x: ", ".join(x) if isinstance(x, list) else "")
    out["motivo_atipicidade"] = df["motivo_atipicidade"].astype("string")
    out["confianca_ia"] = pd.to_numeric(df["confianca_ia"], errors="coerce")
    out["llm_bruto"] = df["llm_bruto"].astype("string")
    out["features_context_json"] = df["features_context"].apply(lambda d: json.dumps(d, ensure_ascii=False, default=str))
    return out


def _to_brazilian_csv_frame(parquet_like_df: pd.DataFrame) -> pd.DataFrame:
    out = parquet_like_df.copy()
    out["mont_mi"] = out["mont_mi"].apply(lambda v: _format_brl(v, decimals=2))
    out["media"] = out["media"].apply(lambda v: _format_brl(v, decimals=2))
    out["mediana"] = out["mediana"].apply(lambda v: _format_brl(v, decimals=2))
    out["lower_bound"] = out["lower_bound"].apply(lambda v: _format_brl(v, decimals=2))
    out["upper_bound"] = out["upper_bound"].apply(lambda v: _format_brl(v, decimals=2))
    out["confianca_ia"] = out["confianca_ia"].apply(lambda v: _format_brl(v, decimals=1))
    return out


def _save_outputs(
    *,
    html: str,
    rows: list[dict[str, Any]],
    html_path: Path,
    csv_path: Path,
    parquet_path: Path,
) -> None:
    html_path.write_text(html, encoding="utf-8")

    parquet_df = _to_export_dataframe(rows)
    parquet_df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="zstd")

    csv_df = _to_brazilian_csv_frame(parquet_df)
    csv_df.to_csv(csv_path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
    main()