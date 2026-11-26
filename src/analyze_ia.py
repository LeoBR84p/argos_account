from __future__ import annotations

import argparse
import json
import math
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

from paths import ANALYZE_DIR, OUTPUT_DIR, PANEL_SCORE_PATH, PROJ_DIR, RAW_LEDGER_PATH

DEFAULT_MODEL_ID = "mistral.mistral-large-3-675b-instruct"
DEFAULT_REGION = "sa-east-1"

THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parent
ANALYZE_OUTPUT_DIR = ANALYZE_DIR
ENV_LOCAL_PATH = PROJ_DIR / ".env.local"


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
        csv_path = _resolve_input_csv_path(args.csv, non_interactive=bool(args.non_interactive))
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV nao encontrado: {csv_path}")

        parquet_path = _make_input_parquet_path(csv_path, args.parquet)
        use_score_fallback = not parquet_path.exists()

        output_html, output_csv, output_parquet = _resolve_output_paths(csv_path, args.output_stem)
        analysis_source_label = parquet_path.name if not use_score_fallback else f"{PANEL_SCORE_PATH.name} (fallback)"
        _log_step(1, "resolver caminhos", step_start, f"csv={csv_path.name}; parquet={analysis_source_label}")
        pbar.update(1)

        step_start = datetime.now()
        input_df = _load_input_csv(csv_path)
        if use_score_fallback:
            analysis_df = _load_analysis_from_score_panel(PANEL_SCORE_PATH, input_df)
        else:
            analysis_df = _load_analysis_parquet(parquet_path)
        _log_step(2, "carregar csv e parquet", step_start, f"csv_rows={len(input_df)}; parquet_rows={len(analysis_df)}")
        pbar.update(1)

        step_start = datetime.now()
        matched = analysis_df.merge(
            input_df[["csv_row", "emp_key", "no_doc_key", "data_lancto_key", "score_r_pct"]],
            on=["emp_key", "no_doc_key", "data_lancto_key"],
            how="inner",
        )
        if args.limit is not None and args.limit > 0:
            matched = matched.head(args.limit).copy()
        _log_step(3, "filtrar registros alvo", step_start, f"matched_rows={len(matched)}")
        pbar.update(1)

        if matched.empty:
            step_start = datetime.now()
            html = _render_html([], csv_path.name, analysis_source_label)
            _save_outputs(
                html=html,
                rows=[],
                html_path=output_html,
                csv_path=output_csv,
                parquet_path=output_parquet,
            )
            _log_step(4, "persistir saida vazia", step_start, "sem_registros")
            pbar.update(4)
            print("Nenhum registro encontrado para as chaves do CSV.")
            print(f"HTML: {output_html}")
            print(f"CSV: {output_csv}")
            print(f"Parquet: {output_parquet}")
            return

        step_start = datetime.now()
        target_keys = matched[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates().copy()
        id_lookup = _build_id_lookup_from_analysis(analysis_df, target_keys)
        matched = _attach_ids(matched, id_lookup)
        matched["id"] = matched["id"].apply(_canonical_doc_number)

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
        inference_profile_id = (args.inference_profile_id or os.getenv("AWS_BEDROCK_INFERENCE_PROFILE_ID", "").strip()) or None
        if not args.dry_run:
            _ensure_proxy_configured_for_bedrock(
                non_interactive=bool(args.non_interactive),
                skip_proxy_setup=bool(args.skip_proxy_setup),
            )
            _prepare_token()
            bedrock_client = _build_bedrock_client(args.region)
            invoke_target = inference_profile_id or args.model_id
            mode_result = f"llm_on; invoke_target={invoke_target}; region={args.region}"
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

                item_payload = {
                    "area_depto": row_s.get("area_depto"),
                    "id": _canonical_doc_number(row_s.get("id")),
                    "no_conta": _canonical_doc_number(row_s.get("no_conta")),
                    "conta_contr": _canonical_doc_number(row_s.get("conta_contr")),
                    "mont_mi": _round_2(row_s.get("mont_mi_original")),
                    "n_modelos_sinalizado": len(modelos),
                    "features_context": _extract_feature_context(row_s),
                }
                group_items.append(_prune_empty_dict(item_payload))

            llm_payload = {
                "emp": emp_key,
                "no_doc": no_doc_key,
                "data_lancto": data_lancto_fmt,
                "n_registros_grupo": int(len(group_items)),
                "n_modelos_sinalizado": int(len(models_union)),
                "modelos_detectaram": sorted(models_union),
                "registros_grupo": group_items,
            }
            llm_payload = _prune_empty_dict(llm_payload)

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
                    inference_profile_id=inference_profile_id,
                    record_payload=llm_payload,
                )
                if llm.bruto.startswith("LLM_ERROR:"):
                    llm_error_count += 1
                    if not first_non_proxy_error_logged:
                        _log_note(
                            logger,
                            f"Falha nao-proxy na LLM detectada; mantendo envio 1 a 1 por grupo. Detalhe: {llm.bruto[:500]}",
                        )
                        first_non_proxy_error_logged = True
                else:
                    llm_ok_count += 1

            for row_dict in group_df.to_dict(orient="records"):
                row_s = pd.Series(row_dict)
                row_data_lancto_fmt = ""
                row_data_lancto_ts = pd.to_datetime(pd.Series([row_s.get("data_lancto")]), errors="coerce").iloc[0]
                if pd.notna(row_data_lancto_ts):
                    row_data_lancto_fmt = row_data_lancto_ts.strftime("%d/%m/%Y")

                rows.append(
                    {
                        "csv_row": _safe_int(row_s.get("csv_row"), default=0),
                        "emp": row_s.get("emp"),
                        "no_doc": row_s.get("no_doc"),
                        "data_lancto_fmt": row_data_lancto_fmt,
                        "area_depto": row_s.get("area_depto"),
                        "id": _canonical_doc_number(row_s.get("id", "")),
                        "no_conta": _canonical_doc_number(row_s.get("no_conta", "")),
                        "conta_contr": _canonical_doc_number(row_s.get("conta_contr", "")),
                        "mont_mi_original": _safe_float(row_s.get("mont_mi_original")),
                        "mont_mi_original_fmt": _format_brl(row_s.get("mont_mi_original"), decimals=2),
                        "score_r_pct": _safe_float(row_s.get("score_r_pct")),
                        "n_modelos_sinalizado": len(models_union),
                        "modelos_detectaram": sorted(models_union),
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
        html = _render_html(rows, csv_path.name, analysis_source_label)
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
    
    # Count unique documents (emp+no_doc)
    unique_docs = len(pd.DataFrame(rows)[["emp", "no_doc"]].drop_duplicates()) if rows else 0
    print(f"Registros analisados: {len(rows)} ({unique_docs} documento(s) único(s))")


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
    parser.add_argument(
        "--inference-profile-id",
        default=None,
        help=(
            "ID ou ARN de Inference Profile Bedrock. "
            "Necessario para modelos sem on-demand throughput (ex.: Claude Sonnet 4.6). "
            "Nao necessario para Mistral Large 3. "
            "Se omitido, usa AWS_BEDROCK_INFERENCE_PROFILE_ID quando definido."
        ),
    )
    parser.add_argument(
        "--region",
        default=DEFAULT_REGION,
        help=(
            f"Regiao AWS (padrao: {DEFAULT_REGION}). "
            "Para Mistral Large 3, use regiao com In-Region habilitado (ex.: sa-east-1)."
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="Limita quantidade de registros analisados")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nao chama LLM; preenche motivo/confianca com placeholders para validar pipeline.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Desativa qualquer prompt interativo (selecao de CSV e setup de proxy).",
    )
    parser.add_argument(
        "--skip-proxy-setup",
        action="store_true",
        help=(
            "Nao tenta configurar proxy automaticamente. "
            "Use quando o ambiente ja possui proxy valido configurado."
        ),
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


def _resolve_input_csv_path(explicit_csv: str | None, *, non_interactive: bool = False) -> Path:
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

    if non_interactive or not sys.stdin.isatty():
        return candidates[0]

    print("Arquivos de entrada encontrados (padrao analyze_ia_[periodo].csv):")
    for idx, path in enumerate(candidates, start=1):
        modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%d/%m/%Y %H:%M:%S")
        print(f"  {idx:2d}) {path.name}  (modificado em {modified})")

    while True:
        answer = input(f"Selecione o numero do CSV para processar [1-{len(candidates)}] (Enter=1): ").strip()
        if answer == "":
            return candidates[0]
        if answer.isdigit():
            selected = int(answer)
            if 1 <= selected <= len(candidates):
                return candidates[selected - 1]
        print("Selecao invalida. Informe um numero da lista.")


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


def _canonical_doc_number(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
        text = re.sub(r"\.0+$", "", text)
    return text


def _round_2(value: Any) -> float | int | None:
    num = _safe_float(value)
    if num is None:
        return None
    rounded = round(num, 2)
    if abs(rounded) < 1e-12:
        return None
    if float(rounded).is_integer():
        return int(rounded)
    return float(rounded)


def _normalize_prompt_value(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        num = _parse_brl_number(stripped)
        if num is not None:
            return _round_2(num)
        return stripped

    if isinstance(value, (int, float)):
        return _round_2(value)

    return value


def _prune_empty_dict(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, list) and not value:
            continue
        if isinstance(value, dict):
            cleaned = _prune_empty_dict(value)
            if not cleaned:
                continue
            out[key] = cleaned
            continue
        out[key] = value
    return out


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
    if "score_r_pct" not in out.columns:
        out["score_r_pct"] = None
    out["score_r_pct"] = out["score_r_pct"].apply(_normalize_score_r_pct)
    out = out.dropna(subset=["data_lancto_key"]).copy()
    return out


_AE_SHAP_COLS: list[str] = [
    "shap_mont_mi_z", "shap_tipo_doc_hot", "shap_sin_data", "shap_cos_data",
    "shap_dias_ultimo", "shap_e_primeiro", "shap_log1p_var_median_3m",
]
_TCN_SHAP_COLS: list[str] = [
    "shap_peak_timestep", "shap_peak_contribution", "shap_mont_mi_z",
    "shap_tipo_doc_hot", "shap_sin_data", "shap_cos_data",
    "shap_dias_ultimo", "shap_e_primeiro", "shap_log1p_var_median_3m",
]
_ENSEMBLE_MODELS: list[str] = [
    "isoforest", "lof", "autoencoder", "tcnautoencoder", "ecod", "hbos", "copod",
    "benfordregression", "kdeadaptive", "eif", "knn", "fastabod", "mcd", "gmm",
]


def _load_model_for_ensemble(
    path: Path,
    target_ids: set[str],
    extra_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Load a model output parquet filtered to *target_ids*.

    Returns ``(filtered_df, max_atipico_degree)``.  The returned DataFrame has
    an ``_id_key`` column added and is deduplicated on it.  When the file is
    missing or unreadable, returns ``(empty_df, 1.0)``.
    """
    if not path.exists():
        return pd.DataFrame(), 1.0
    try:
        df = pd.read_parquet(path, engine="pyarrow")
    except Exception:
        return pd.DataFrame(), 1.0

    max_deg = 1.0
    if "atipico_degree" in df.columns:
        raw_max = float(df["atipico_degree"].abs().max())
        if raw_max > 0:
            max_deg = raw_max

    want = ["id"]
    for c in (["atipico", "atipico_degree"] + (extra_cols or [])):
        if c in df.columns and c not in want:
            want.append(c)

    df = df[want].copy()
    df["_id_key"] = df["id"].apply(_canonical_doc_number)
    df = df[df["_id_key"].isin(target_ids)].drop_duplicates(subset=["_id_key"]).copy()
    return df, max_deg


def _load_analysis_from_score_panel(panel_score_path: Path, input_df: pd.DataFrame) -> pd.DataFrame:
    """Build analysis_df from painel_score + all model output parquets.

    Assembles on-the-fly the same dataset that ``analise_[period].parquet``
    provides, using only the artifacts already present in ``output/`` and
    ``input/processed/``.  Falls back gracefully when individual model files
    are absent.
    """
    if not panel_score_path.exists():
        raise FileNotFoundError(
            f"Parquet de analise nao encontrado e painel_score tambem ausente: {panel_score_path}"
        )

    # -- 1. Load painel_score filtered to keys from the input CSV -------------------------
    _BASE_COLS = [
        "id", "emp", "data_lancto", "no_doc", "no_conta_5d", "mont_mi",
        "tipo_doc", "tipo_doc_hot", "area_depto", "dias_ultimo", "e_primeiro",
    ]
    score_df = pd.read_parquet(panel_score_path, engine="pyarrow", columns=_BASE_COLS)
    score_df["emp_key"] = _norm_emp(score_df["emp"])
    score_df["no_doc_key"] = _norm_no_doc(score_df["no_doc"])
    score_df["data_lancto_key"] = _norm_date_any(score_df["data_lancto"])
    score_df = score_df.dropna(subset=["data_lancto_key"]).copy()

    keys = input_df[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates()
    out = score_df.merge(keys, on=["emp_key", "no_doc_key", "data_lancto_key"], how="inner").copy()
    if out.empty:
        return out

    out["_id_key"] = out["id"].apply(_canonical_doc_number)
    target_ids: set[str] = set(out["_id_key"])

    # -- 2. IQR: upper_bound, lower_bound, avg, median, signal, atipico_iqr ---------------
    iqr_df, _ = _load_model_for_ensemble(
        OUTPUT_DIR / "iqr.parquet", target_ids,
        extra_cols=["upper_bound", "lower_bound", "avg", "median"],
    )
    if not iqr_df.empty:
        iqr_df = iqr_df.rename(columns={"atipico": "atipico_iqr"})
        iqr_df["signal"] = iqr_df["atipico_iqr"]
        iqr_merge = [c for c in ["_id_key", "upper_bound", "lower_bound", "avg", "median", "signal", "atipico_iqr"] if c in iqr_df.columns]
        out = out.merge(iqr_df[iqr_merge], on="_id_key", how="left")
    else:
        for c in ["upper_bound", "lower_bound", "avg", "median"]:
            out[c] = None
        out["signal"] = 0
        out["atipico_iqr"] = 0
    out["atipico_iqr"] = pd.to_numeric(out["atipico_iqr"], errors="coerce").fillna(0).astype("int8")
    out["signal"] = pd.to_numeric(out["signal"], errors="coerce").fillna(0).astype("int8")
    out["atipico_degree_iqr"] = 0.0
    out["atipico_degree_iqr_pct"] = 0.0

    # -- 3. All other models: atipico flag, degree, and SHAP where available --------------
    for model in _ENSEMBLE_MODELS:
        extra: list[str] = (
            _AE_SHAP_COLS if model == "autoencoder"
            else (_TCN_SHAP_COLS if model == "tcnautoencoder" else [])
        )
        m_df, max_deg = _load_model_for_ensemble(OUTPUT_DIR / f"{model}.parquet", target_ids, extra)

        atipico_col = f"atipico_{model}"
        degree_col = f"atipico_degree_{model}"
        pct_col = f"atipico_degree_{model}_pct"

        if not m_df.empty:
            rename_map: dict[str, str] = {}
            if "atipico" in m_df.columns:
                rename_map["atipico"] = atipico_col
            if "atipico_degree" in m_df.columns:
                rename_map["atipico_degree"] = degree_col
            # TCN SHAP: rename shap_X → shap_tcn_X
            if model == "tcnautoencoder":
                for c in _TCN_SHAP_COLS:
                    if c in m_df.columns:
                        rename_map[c] = "shap_tcn_" + c[5:]
            m_df = m_df.rename(columns=rename_map)
            if degree_col in m_df.columns:
                m_df[pct_col] = (m_df[degree_col].abs() / max_deg).clip(0, 1)

            keep = ["_id_key"]
            for c in [atipico_col, degree_col, pct_col]:
                if c in m_df.columns:
                    keep.append(c)
            if model == "autoencoder":
                keep += [c for c in _AE_SHAP_COLS if c in m_df.columns]
            elif model == "tcnautoencoder":
                keep += [f"shap_tcn_{c[5:]}" for c in _TCN_SHAP_COLS if f"shap_tcn_{c[5:]}" in m_df.columns]
            out = out.merge(m_df[keep], on="_id_key", how="left")

        # Ensure columns exist and nulls are filled
        if atipico_col not in out.columns:
            out[atipico_col] = 0
        if degree_col not in out.columns:
            out[degree_col] = 0.0
        if pct_col not in out.columns:
            out[pct_col] = 0.0
        out[atipico_col] = pd.to_numeric(out[atipico_col], errors="coerce").fillna(0).astype("int8")
        out[degree_col] = pd.to_numeric(out[degree_col], errors="coerce").fillna(0.0)
        out[pct_col] = pd.to_numeric(out[pct_col], errors="coerce").fillna(0.0)

    out = out.drop(columns=["_id_key"])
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


def _build_id_lookup_from_analysis(analysis_df: pd.DataFrame, target_keys: pd.DataFrame) -> pd.DataFrame:
    cols = ["id", "emp_key", "no_doc_key", "data_lancto_key", "no_conta_5d", "area_depto", "mont_mi"]
    missing = [col for col in cols if col not in analysis_df.columns]
    if missing:
        raise ValueError(f"Parquet de analise sem colunas necessarias para lookup de id: {missing}")

    key_df = target_keys[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates()
    lookup = analysis_df[cols].copy()
    out = lookup.merge(key_df, on=["emp_key", "no_doc_key", "data_lancto_key"], how="inner")
    out["id"] = out["id"].apply(_canonical_doc_number)
    return out


def _attach_ids(analysis_df: pd.DataFrame, painel_df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["emp_key", "no_doc_key", "data_lancto_key", "no_conta_5d", "area_depto"]
    working = analysis_df.copy()
    painel = painel_df.copy()

    if "id" in working.columns:
        working = working.rename(columns={"id": "id_src"})
    else:
        working["id_src"] = pd.NA

    working["mont_mi"] = pd.to_numeric(working["mont_mi"], errors="coerce")
    painel["mont_mi"] = pd.to_numeric(painel["mont_mi"], errors="coerce")

    working["__row_id"] = range(len(working))

    candidates = painel[key_cols + ["id", "mont_mi"]].copy()
    candidates["__cand_order"] = (
        candidates.groupby(key_cols, dropna=False, observed=False).cumcount()
    )

    group_sizes = (
        candidates.groupby(key_cols, dropna=False, observed=False)
        .size()
        .rename("__cand_count")
        .reset_index()
    )

    single_keys = group_sizes[group_sizes["__cand_count"] == 1][key_cols]
    single_candidates = candidates.merge(single_keys, on=key_cols, how="inner")
    single_map = (
        single_candidates[key_cols + ["id"]]
        .drop_duplicates(subset=key_cols, keep="first")
        .rename(columns={"id": "id_single"})
    )

    working = working.merge(single_map, on=key_cols, how="left")
    if "id_single" not in working.columns:
        raise ValueError("Falha interna em _attach_ids: merge de candidato unico nao retornou coluna id_single.")

    working["id"] = working["id_src"].where(working["id_src"].notna(), working["id_single"])
    if "id" not in working.columns:
        raise ValueError("Falha interna em _attach_ids: coluna id canônica nao foi criada apos merge inicial.")

    unresolved = working[working["id"].isna()].copy()
    if not unresolved.empty:
        multi_keys = group_sizes[group_sizes["__cand_count"] > 1][key_cols]
        multi_candidates = candidates.merge(multi_keys, on=key_cols, how="inner")

        candidate_pairs = unresolved[
            key_cols + ["__row_id", "mont_mi"]
        ].merge(
            multi_candidates,
            on=key_cols,
            how="left",
            suffixes=("_row", "_cand"),
        )

        candidate_pairs = candidate_pairs[candidate_pairs["id"].notna()].copy()
        if not candidate_pairs.empty:
            candidate_pairs["__abs_delta"] = (
                candidate_pairs["mont_mi_cand"] - candidate_pairs["mont_mi_row"]
            ).abs()
            candidate_pairs["__abs_delta"] = candidate_pairs["__abs_delta"].fillna(float("inf"))

            picked = (
                candidate_pairs.sort_values(["__row_id", "__abs_delta", "__cand_order"])
                .drop_duplicates(subset=["__row_id"], keep="first")[["__row_id", "id"]]
            )
            working = working.merge(
                picked.rename(columns={"id": "id_multi"}),
                on="__row_id",
                how="left",
            )
            if "id_multi" not in working.columns:
                raise ValueError("Falha interna em _attach_ids: merge de candidato multiplo nao retornou coluna id_multi.")
            working["id"] = working["id"].where(working["id"].notna(), working["id_multi"])
            working = working.drop(columns=["id_multi"])

    working["id"] = working["id"].apply(_canonical_doc_number)
    working = working.drop(columns=["__row_id", "id_src", "id_single"], errors="ignore")
    return working


def _load_ledger_by_ids(ids: pd.Series) -> pd.DataFrame:
    valid_ids = pd.Series(ids.dropna().unique()).apply(_canonical_doc_number)
    valid_ids = valid_ids[valid_ids != ""]
    if valid_ids.empty:
        return pd.DataFrame(columns=["id", "no_conta", "conta_contr", "mont_mi"])

    ledger = pd.read_parquet(RAW_LEDGER_PATH, columns=["id", "no_conta", "conta_contr", "mont_mi"], engine="pyarrow")
    ledger = ledger.copy()
    ledger["id"] = ledger["id"].apply(_canonical_doc_number)
    ledger["no_conta"] = ledger["no_conta"].apply(_canonical_doc_number)
    ledger["conta_contr"] = ledger["conta_contr"].apply(_canonical_doc_number)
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
        try:
            value = float(row[col])
        except (TypeError, ValueError):
            continue
        if math.isnan(value):
            continue
        if int(value) == 1:
            models.append(col.replace("atipico_", ""))
    return sorted(models)


def _extract_feature_context(row: pd.Series) -> dict[str, Any]:
    categorical_always_keep = {"e_primeiro", "tipo_doc_hot"}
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

        # Keep key categorical flags even when value is zero.
        if col in categorical_always_keep:
            if pd.isna(value):
                out[col] = 0
                continue

            normalized_keep = _normalize_prompt_value(value)
            if normalized_keep is None:
                num = _parse_brl_number(value)
                out[col] = int(num) if num is not None else 0
            else:
                out[col] = normalized_keep
            continue

        if pd.isna(value):
            continue
        normalized = _normalize_prompt_value(value)
        if normalized is None:
            continue
        out[col] = normalized
    return out


def _safe_float(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num):
        return None
    return num


def _safe_int(value: Any, *, default: int = 0) -> int:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(num):
        return default
    return int(num)


def _parse_score_r_pct(value: Any) -> float | None:
    """score_r_pct do CSV do outcome_reader: numero com PONTO decimal, em pontos percentuais (ex.: "18.75").

    Nao e BRL: "0.25" e 0,25% (o parse BRL removia o ponto e lia 25). Texto com virgula (CSV antigo ou
    editado em planilha, ex.: "18,75") e aceito como decimal BRL. Nao ha reescala de [0, 1] para %.
    """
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
    if "," in text:
        return _parse_brl_number(text)
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_score_r_pct(value: Any) -> float | None:
    num = _parse_score_r_pct(value)
    if num is None or math.isnan(num):
        return None
    return max(0.0, min(100.0, float(num)))


def _models_context_for_prompt() -> str:
    return (
        "Modelos detectores (nomes iguais aos enviados em modelos_detectaram):\n"
        "- iqr: desvio por faixa interquartil.\n"
        "- isoforest/eif: isolamento de pontos raros.\n"
        "- lof/knn: anomalia por vizinhanca e densidade local.\n"
        "- hbos/ecod/copod/kdeadaptive: baixa densidade, caudas e dependencia incomum.\n"
        "- gmm: baixa verossimilhanca no padrao gaussiano.\n"
        "- autoencoder/tcnautoencoder: erro de reconstrucao (padrao geral e temporal).\n"
        "- benfordregression: padrao numerico inconsistente com Benford.\n"
        "- fastabod: geometria local angular atipica.\n"
        "- mcd: distancia robusta de Mahalanobis.\n"
    )


def _features_context_for_prompt() -> str:
    return (
        "Campos relevantes do caso:\n"
        "- emp, no_doc, data_lancto, area_depto, id, no_conta, conta_contr, mont_mi.\n"
        "- n_modelos_sinalizado, modelos_detectaram.\n"
        "- media, mediana, lower_bound, upper_bound.\n"
        "- features_context (somente chaves presentes).\n"
        "Semantica adicional obrigatoria:\n"
        "- area_depto=AUTO: lancamentos automatizados por sistemas.\n"
        "- tipo_doc_hot: 0=manual, 1=automatico.\n"
        "Uso de features_context:\n"
        "- use apenas chaves presentes;\n"
        "- nao assuma significado para chaves ausentes;\n"
        "- valores sao deterministas do pipeline.\n"
    )


def _analysis_heuristics_for_prompt() -> str:
    return (
        "Heuristicas de interpretacao (usar somente com evidencia):\n"
        "1) Inconsistencia manual x automatico:\n"
        "- area_depto=AUTO com tipo_doc_hot=0 indica incoerencia operacional;\n"
        "- reforcar com shap_tipo_doc_hot ou shap_tcn_tipo_doc_hot relevantes.\n"
        "2) Recencia incomum:\n"
        "- dias_ultimo alto com shap_dias_ultimo ou shap_tcn_dias_ultimo altos indica longa ausencia de ocorrencia.\n"
        "3) Valor fora do padrao historico:\n"
        "- mont_mi fora de lower_bound/upper_bound ou distante de media/mediana;\n"
        "- reforcar com shap_log1p_var_median_3m, shap_mont_mi_z, shap_tcn_log1p_var_median_3m ou shap_tcn_mont_mi_z.\n"
        "4) Novo padrao:\n"
        "- e_primeiro=1 com shap_e_primeiro ou shap_tcn_e_primeiro relevantes indica novo tipo de lancamento.\n"
        "5) Nivel de analise:\n"
        "- priorize motivo no nivel do grupo no_doc (contexto completo), citando ids quando necessario.\n"
    )


def prompts_aws(record: dict[str, Any]) -> tuple[str, str]:
    prompt_system = (
        "Voce e um analista de anomalias contabil com foco em explicabilidade. "
        "Seu papel aqui NAO e recalcular sinais e NAO e inventar dados. "
        "Use apenas o contexto fornecido e responda em JSON estrito."
    )

    prompt_user = (
        "Contexto:\n"
        "- Projeto de identificacao de registros atipicos por modelos estatisticos e de aprendizagem de maquina.\n"
        "- As informacoes numericas e cadastrais abaixo foram calculadas em Python e devem ser tratadas como fonte da verdade.\n"
        "- Objetivo: inferir apenas o motivo de atipicidade do grupo (documento contabil com seus registros).\n\n"
        + _models_context_for_prompt()
        + "\n"
        + _features_context_for_prompt()
        + "\n"
        + _analysis_heuristics_for_prompt()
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


def _call_llm_reason(
    bedrock_client: Any,
    *,
    model_id: str,
    record_payload: dict[str, Any],
    inference_profile_id: str | None = None,
) -> LLMOutput:
    prompt_system, prompt_user = prompts_aws(record_payload)
    messages = [
        {
            "role": "user",
            "content": [{"text": prompt_system + "\n\n" + prompt_user}],
        }
    ]
    invoke_target = (inference_profile_id or "").strip() or model_id

    try:
        response = bedrock_client.converse(
            modelId=invoke_target,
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

        low = err_text.lower()
        if "inference profile" in low and "on-demand throughput" in low:
            motivo = (
                "LLM indisponivel para on-demand neste modelo. "
                "Configure um Inference Profile Bedrock e tente novamente."
            )
            guidance = (
                " Use --inference-profile-id <ID/ARN> ou defina AWS_BEDROCK_INFERENCE_PROFILE_ID."
            )
            bruto = f"LLM_ERROR: {err_name}: {err_text}{guidance}"[:2000]
            return LLMOutput(motivo=motivo, confianca=None, bruto=bruto)

        motivo = (
            "LLM indisponivel (falha de conexao/rede). "
            "Analise manteve campos deterministas; motivo IA em fallback."
        )
        bruto = f"LLM_ERROR: {err_name}: {err_text}"[:2000]
        return LLMOutput(motivo=motivo, confianca=None, bruto=bruto)


def _load_env_local(path: Path = ENV_LOCAL_PATH) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if not key:
            continue
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value


def _prepare_token() -> None:
    _load_env_local()

    token_bedroc = os.getenv("AWS_BEARER_TOKEN_BEDROC", "").strip()
    token_bedrock = os.getenv("AWS_BEARER_TOKEN_BEDROCK", "").strip()
    token = token_bedroc or token_bedrock

    if not token:
        raise FileNotFoundError(
            "Token AWS nao encontrado. Defina AWS_BEARER_TOKEN_BEDROC em .env.local no root do projeto."
        )

    os.environ["AWS_BEARER_TOKEN_BEDROC"] = token
    os.environ["AWS_BEARER_TOKEN_BEDROCK"] = token


def _build_bedrock_client(region: str) -> Any:
    return boto3.client("bedrock-runtime", region_name=region)


def _log_note(logger: Any, message: str, *, level: str = "aviso") -> None:
    """Mensagem ao usuario (stderr) e evento JSON no pipeline_log (nunca texto puro no JSONL)."""
    print(f"{level.upper()}: {message}", file=sys.stderr)
    now = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="analyze_ia - proxy/llm",
        start_time=now,
        end_time=now,
        result=f"{level}: {message}",
    )


def _ensure_proxy_configured_for_bedrock(*, non_interactive: bool = False, skip_proxy_setup: bool = False) -> None:
    logger = get_general_logger(__file__)
    if skip_proxy_setup or os.getenv("ANALYZE_IA_SKIP_PROXY_SETUP", "").strip().lower() in {"1", "true", "yes", "y"}:
        _log_note(logger, "Proxy setup pulado por configuracao explicita.", level="info")
        return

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
        _log_note(logger, "Proxy atual aponta para loopback/localhost; solicitando configuracao valida para Bedrock.")

    env_user = os.getenv("PROXY_USER", "").strip()
    env_pass = os.getenv("PROXY_PASSWORD", "").strip()
    if env_user and env_pass:
        proxy_url = proxy_helper.configure_proxy(user_id=env_user, password=env_pass)
        _log_note(
            logger,
            f"Proxy configurado automaticamente via PROXY_USER/PROXY_PASSWORD: {proxy_helper._mask_proxy_url(proxy_url)}",
            level="info",
        )
        return

    if non_interactive or not sys.stdin.isatty():
        raise RuntimeError(
            "Proxy nao configurado e execucao nao-interativa detectada. "
            "Defina HTTP_PROXY/HTTPS_PROXY ou PROXY_USER/PROXY_PASSWORD."
        )

    _log_note(logger, "Proxy nao detectado. Iniciando configuracao interativa via proxy.py...", level="info")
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
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row.get("emp", "")), str(row.get("no_doc", "")), str(row.get("data_lancto_fmt", "")))
        grouped.setdefault(key, []).append(row)

    for idx, ((emp, no_doc, data_lancto), group_rows) in enumerate(grouped.items(), start=1):
        unidade = str(group_rows[0].get("area_depto", ""))
        motivo = str(group_rows[0].get("motivo_atipicidade", ""))
        confianca = group_rows[0].get("confianca_ia")
        conf_text = "" if confianca is None else f"{float(confianca):.1f}%"
        score_r_val = _normalize_score_r_pct(group_rows[0].get("score_r_pct"))
        score_r_text = "" if score_r_val is None else f"{score_r_val:.2f}%"

        modelos_set: set[str] = set()
        for item in group_rows:
            for model in item.get("modelos_detectaram", []):
                modelos_set.add(str(model))
        modelos_text = ", ".join(sorted(modelos_set)) if modelos_set else "(nenhum)"

        table_rows: list[str] = []
        for item in group_rows:
            features = item.get("features_context", {}) if isinstance(item.get("features_context", {}), dict) else {}
            features_html = "<br>".join(
                f"<span class='k'>{escape(str(k))}</span>: <span class='v'>{escape(str(v))}</span>"
                for k, v in features.items()
            )
            if not features_html:
                features_html = "-"

            table_rows.append(
                "<tr>"
                f"<td>{escape(_canonical_doc_number(item.get('id', '')))}</td>"
                f"<td>{escape(_canonical_doc_number(item.get('no_conta', '')))}</td>"
                f"<td>{escape(_canonical_doc_number(item.get('conta_contr', '')))}</td>"
                f"<td>{escape(str(item.get('mont_mi_original_fmt', '')))}</td>"
                f"<td>{int(item.get('n_modelos_sinalizado', 0) or 0)}</td>"
                f"<td>{features_html}</td>"
                "</tr>"
            )

        cards.append(
            "<section class='card'>"
            f"<div class='l1'>[{idx}] emp: {escape(emp)} | no_doc: {escape(no_doc)} | data_lancto: {escape(data_lancto)} | Unidade: {escape(unidade)} | Registros: {len(group_rows)} | ScoreR: {escape(score_r_text)}</div>"
            "<div class='ctx-title'>Modelos que detectaram (grupo no_doc)</div>"
            f"<div class='l4'>{escape(modelos_text)}</div>"
            "<table class='tbl'>"
            "<thead><tr><th>id</th><th>no_conta</th><th>conta_contr</th><th>mont_mi</th><th>n modelos</th><th>features</th></tr></thead>"
            f"<tbody>{''.join(table_rows)}</tbody>"
            "</table>"
            "<div class='ctx-title'>Motivo de atipicidade (LLM)</div>"
            f"<div class='l6'>{escape(motivo)}</div>"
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
        .ctx-title {{ margin:10px 0 6px 0; color:var(--accent); font-weight:700; }}
        .l1,.l4,.l6,.l7 {{ line-height:1.45; }}
        .k {{ color:#4b2d12; font-weight:700; }}
        .tbl {{ width:100%; border-collapse:collapse; margin:8px 0 10px 0; font-size:14px; }}
        .tbl th,.tbl td {{ border:1px solid var(--line); padding:7px 8px; vertical-align:top; text-align:left; }}
        .tbl th {{ background:#f7eee4; color:#4b2d12; }}
        @media (max-width:800px) {{ body {{ padding:14px; }} .card {{ padding:12px; }} }}
    </style>
</head>
<body>
    <div class=\"wrap\">
        <h1>Analyze IA - Motivos de Atipicidade</h1>
        <div class=\"meta\">Gerado em: {escape(generated_at)} | CSV: {escape(csv_name)} | Parquet: {escape(parquet_name)} | Registros: {len(rows)} | Grupos no_doc: {len(grouped)}</div>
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
                "score_r_pct",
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
    score_r_col = df["score_r_pct"] if "score_r_pct" in df.columns else pd.Series([None] * len(df))
    out["score_r_pct"] = score_r_col.apply(_normalize_score_r_pct)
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
    out["score_r_pct"] = out["score_r_pct"].apply(lambda v: _format_brl(v, decimals=2))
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
    parquet_df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")

    csv_df = _to_brazilian_csv_frame(parquet_df)
    csv_df.to_csv(csv_path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
    main()