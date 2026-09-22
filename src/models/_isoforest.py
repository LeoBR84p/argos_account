from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from tqdm import tqdm

from config import (
    AUTO_TOKEN,
    FEATURE_ABS_CLIP,
    ISOFOR_BOOTSTRAP,
    ISOFOR_CONTAMINATION,
    ISOFOR_FEATURE_COLUMNS,
    ISOFOR_MAX_SAMPLES,
    ISOFOR_N_ESTIMATORS,
    ISOFOR_N_JOBS,
    ISOFOR_RANDOM_STATE,
    ISOFOR_SCORE_BATCH_SIZE,
    ISOFOR_TRAINING_ROWS_CAP,
    OOV_TOKEN,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
    DICT_ACCOUNT_IK_PATH,
    DICT_IQR_PATH,
    DICT_UNIT_IK_PATH,
    ISOFOREST_META_PATH,
    ISOFOREST_MODEL_PATH,
    ISOFOREST_OUTPUT_CSV_PATH,
    ISOFOREST_OUTPUT_PARQUET_PATH,
    MODEL_ARTIFACTS_DIR,
    OUTPUT_DIR,
    PANEL_SCORE_PATH,
    PANEL_TEST_PATH,
    PANEL_TRAIN_PATH,
)

TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = ISOFOREST_MODEL_PATH
MODEL_META_PATH = ISOFOREST_META_PATH
OUTPUT_CSV_PATH = ISOFOREST_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = ISOFOREST_OUTPUT_PARQUET_PATH
SCORE_ONLY_SCHEMA_VERSION = 1
RETRAIN_HINT = "Reexecute o treino: python src/models/_isoforest.py"

SCALAR_FEATURES = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]
CATEGORY_FEATURES = ["no_conta_5d", "area_depto"]
OUTPUT_COLUMNS = [
    "id",
    "emp",
    "no_doc",
    "tipo_doc",
    "no_conta_5d",
    "area_depto",
    "data_lancto",
    "mont_mi",
    "mont_mi_z",
    "atipico",
    "atipico_degree",
    "avg",
    "median",
]
LOAD_COLUMNS = sorted(
    set(
        OUTPUT_COLUMNS
        + [
            "tipo_doc_hot",
            "sin_data",
            "cos_data",
            "dias_ultimo",
            "e_primeiro",
            "log1p_var_median_3m",
            "mont_mi_w",
            "mont_mi_wz",
            "sign",
            "no_conta_1d",
        ]
    )
)


def main(score_only: bool = False) -> None:
    """Ponto de entrada: treino + score (padrao) ou apenas score com o artefato salvo."""
    if score_only:
        score_pipeline()
        return
    train_pipeline()


def train_pipeline() -> None:
    """Treina Isolation Forest com train+test e aplica no score.

    Estrategia alinhada ao embedding IK:
    - usa log1p_var_median_3m
    - usa embeddings salvos em dict_account_ik.json/dict_unit_ik.json
    - considera area_depto vazio/nan como AUTO
    - sem match mapeia para OOV
    """
    logger = get_general_logger(__file__)
    drift_logger = get_drift_logger()
    total_steps = 9

    def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"{step_idx}/{total_steps} - {step_name}",
            start_time=step_start,
            end_time=datetime.now(),
            result=result,
        )

    with tqdm(total=total_steps, desc="Pipeline IsoForest", unit="etapa") as pbar:
        step_start = datetime.now()
        train_df, test_df, score_df = _load_panels()
        _log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}; score={len(score_df)}")
        pbar.set_postfix_str(
            f"train={len(train_df):,} test={len(test_df):,} score={len(score_df):,}"
        )
        pbar.update(1)

        step_start = datetime.now()
        _validate_required_columns(train_df, "painel_train")
        _validate_required_columns(test_df, "painel_test")
        _validate_required_columns(score_df, "painel_score")
        _log_step(2, "validar colunas obrigatorias", step_start, "validacao_ok")
        pbar.update(1)

        step_start = datetime.now()
        account_dict = _load_embedding_dictionary(DICT_ACCOUNT_IK_PATH, "no_conta_5d")
        unit_dict = _load_embedding_dictionary(DICT_UNIT_IK_PATH, "area_depto")
        embedding_meta = {
            "account_dim": int(account_dict["embedding_dim"]),
            "unit_dim": int(unit_dict["embedding_dim"]),
            "account_categories": int(account_dict["total_categories"]),
            "unit_categories": int(unit_dict["total_categories"]),
        }
        pbar.set_postfix_str(
            f"emb_account_dim={embedding_meta['account_dim']} emb_unit_dim={embedding_meta['unit_dim']}"
        )
        _log_step(3, "carregar dicionarios de embedding ik", step_start, f"account_dim={embedding_meta['account_dim']}; unit_dim={embedding_meta['unit_dim']}")
        pbar.update(1)

        step_start = datetime.now()
        train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
        train_full = _prepare_reference_keys(train_full)
        score_df = _prepare_reference_keys(score_df)
        training_meta = _collect_training_metadata(train_full)
        train_fit_df = _downsample_training_frame(train_full)
        del train_df
        del test_df
        del train_full
        pbar.set_postfix_str(
            f"treino_total={training_meta['training_rows_total']:,} ajuste={len(train_fit_df):,}"
        )
        _log_step(4, "preparar base de treino", step_start, f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}")
        pbar.update(1)

        step_start = datetime.now()
        X_train, feature_names, embedding_sizes = _prepare_model_matrix(train_fit_df, account_dict, unit_dict)
        del train_fit_df
        _log_step(5, "montar matriz de treino", step_start, f"features={len(feature_names)}")
        pbar.set_postfix_str(f"features={len(feature_names):,}")
        pbar.update(1)

        step_start = datetime.now()
        model, resolved_max_samples = _fit_isolation_forest(X_train)
        del X_train
        _log_step(6, "treinar isolation forest", step_start, f"max_samples_resolvido={resolved_max_samples}")
        pbar.update(1)

        step_start = datetime.now()
        result_df, threshold_degree = _predict_isolation_forest(model, score_df, account_dict, unit_dict)
        all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
        anomaly_stats = _compute_degree_stats(
            result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
        )
        log_drift_event(
            drift_logger,
            executed_file=__file__,
            model_name="isoforest",
            stage="score",
            stats_all=all_stats,
            stats_anomalies=anomaly_stats,
            extra={
                "threshold_degree": threshold_degree,
                "contamination": float(ISOFOR_CONTAMINATION),
                "score_rows": int(len(result_df)),
                "anomaly_rows": int((result_df["atipico"] == 1).sum()),
            },
        )
        _log_step(
            7,
            "pontuar score",
            step_start,
            (
                f"atipicos={int(result_df['atipico'].sum())}; "
                f"threshold_degree={threshold_degree:.6f}; "
                f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
                f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
            ),
        )
        pbar.set_postfix_str(f"atipicos={int(result_df['atipico'].sum()):,}")
        pbar.update(1)

        step_start = datetime.now()
        dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
        result_df = _enrich_with_reference_stats(
            result_df,
            dict_pair_df,
            dict_1d_df,
            training_meta["global_avg"],
            training_meta["global_median"],
        )
        result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
        _log_step(8, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
        pbar.set_postfix_str(f"saida={len(result_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        _persist_model(
            model,
            feature_names,
            embedding_sizes,
            training_meta,
            resolved_max_samples,
            embedding_meta,
        )
        _save_outputs(result_df)
        _log_step(9, "persistir modelo e saidas", step_start, f"parquet_registros={len(result_df)}")
        pbar.update(1)

    print(f"CSV salvo: {OUTPUT_CSV_PATH}")
    print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
    print(f"Modelo salvo: {MODEL_PATH}")
    print(f"Metadados salvos: {MODEL_META_PATH}")
    print(f"Total de registros atipicos: {len(result_df):,}")


def score_pipeline() -> None:
    """Pontua apenas painel_score com o artefato treinado em model_artifacts/, sem treinar.

    Nao altera nenhum artefato: grava somente output/isoforest.csv|.parquet e logs.
    Threshold, media e mediana globais vem do artefato (nunca recalculados).
    """
    logger = get_general_logger(__file__)
    drift_logger = get_drift_logger()
    total_steps = 6

    def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"score-only {step_idx}/{total_steps} - {step_name}",
            start_time=step_start,
            end_time=datetime.now(),
            result=result,
        )

    with tqdm(total=total_steps, desc="Pipeline IsoForest (score-only)", unit="etapa") as pbar:
        step_start = datetime.now()
        _check_score_only_files()
        meta = _load_score_meta()
        payload = _load_model_payload(MODEL_PATH)
        model = payload["model"]
        threshold_degree = float(payload.get("threshold_degree", meta["threshold_degree"]))
        _log_step(
            1,
            "carregar artefato",
            step_start,
            f"modelo={MODEL_PATH}; treinado_em={meta.get('created_at')}; threshold_degree={threshold_degree:.6f}",
        )
        pbar.update(1)

        step_start = datetime.now()
        score_df = _load_score_panel()
        _validate_required_columns(score_df, "painel_score")
        score_df = _prepare_reference_keys(score_df)
        _log_step(2, "carregar painel_score", step_start, f"score={len(score_df)}")
        pbar.set_postfix_str(f"score={len(score_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        account_dict = _load_embedding_dictionary(DICT_ACCOUNT_IK_PATH, "no_conta_5d")
        unit_dict = _load_embedding_dictionary(DICT_UNIT_IK_PATH, "area_depto")
        _validate_score_payload(payload, score_df, account_dict, unit_dict)
        _log_step(3, "validar compatibilidade do artefato", step_start, f"features={len(payload['feature_names'])}")
        pbar.update(1)

        step_start = datetime.now()
        result_df, threshold_degree = _predict_isolation_forest(
            model,
            score_df,
            account_dict,
            unit_dict,
            threshold_degree=threshold_degree,
        )
        all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
        anomaly_stats = _compute_degree_stats(
            result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
        )
        log_drift_event(
            drift_logger,
            executed_file=__file__,
            model_name="isoforest",
            stage="score_only",
            stats_all=all_stats,
            stats_anomalies=anomaly_stats,
            extra={
                "threshold_degree": threshold_degree,
                "contamination": float(ISOFOR_CONTAMINATION),
                "score_rows": int(len(result_df)),
                "anomaly_rows": int((result_df["atipico"] == 1).sum()),
                "model_created_at": meta.get("created_at"),
            },
        )
        _log_step(
            4,
            "pontuar score",
            step_start,
            (
                f"atipicos={int(result_df['atipico'].sum())}; "
                f"threshold_degree={threshold_degree:.6f}; "
                f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
                f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
            ),
        )
        pbar.set_postfix_str(f"atipicos={int(result_df['atipico'].sum()):,}")
        pbar.update(1)

        step_start = datetime.now()
        dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
        result_df = _enrich_with_reference_stats(
            result_df,
            dict_pair_df,
            dict_1d_df,
            float(meta["global_avg"]),
            float(meta["global_median"]),
        )
        result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
        _log_step(5, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
        pbar.set_postfix_str(f"saida={len(result_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        _save_outputs(result_df)
        _log_step(6, "salvar saidas", step_start, f"parquet_registros={len(result_df)}")
        pbar.update(1)

    print(f"CSV salvo: {OUTPUT_CSV_PATH}")
    print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
    print(f"Total de registros atipicos: {len(result_df):,}")
    print(f"Modo: score-only (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH, DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

    train_df = _read_panel(TRAIN_PATH)
    test_df = _read_panel(TEST_PATH)
    score_df = _read_panel(SCORE_PATH)
    return train_df, test_df, score_df


def _check_score_only_files() -> None:
    for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH, DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo nao encontrado: {path}")


def _load_score_panel() -> pd.DataFrame:
    if not SCORE_PATH.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {SCORE_PATH}")
    return _read_panel(SCORE_PATH)


def _load_score_meta() -> dict[str, Any]:
    with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
        meta = json.load(fp)
    schema_version = int(meta.get("score_only_schema_version", 0) or 0)
    if schema_version < SCORE_ONLY_SCHEMA_VERSION:
        raise RuntimeError(
            f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente). {RETRAIN_HINT}"
        )
    missing = [key for key in ("global_avg", "global_median", "threshold_degree") if meta.get(key) is None]
    if missing:
        raise RuntimeError(
            f"Artefato {MODEL_META_PATH} sem suporte a score-only (chaves ausentes: {missing}). {RETRAIN_HINT}"
        )
    return meta


def _load_model_payload(path: Path) -> dict[str, Any]:
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"Payload invalido em {path}: esperado dict com chave 'model'. {RETRAIN_HINT}")
    return payload


def _validate_score_payload(
    payload: dict[str, Any],
    score_df: pd.DataFrame,
    account_dict: dict[str, Any],
    unit_dict: dict[str, Any],
) -> None:
    _, feature_names, embedding_sizes = _prepare_model_matrix(score_df.iloc[:1], account_dict, unit_dict)
    if list(payload.get("feature_names", [])) != feature_names:
        raise ValueError(
            "feature_names do artefato divergem das features geradas para painel_score "
            f"({len(payload.get('feature_names', []))} vs {len(feature_names)}). {RETRAIN_HINT}"
        )
    if dict(payload.get("embedding_sizes", {})) != embedding_sizes:
        raise ValueError(
            f"embedding_sizes do artefato {payload.get('embedding_sizes')} divergem dos dicionarios atuais {embedding_sizes}. {RETRAIN_HINT}"
        )
    if list(payload.get("scalar_features", [])) != list(SCALAR_FEATURES):
        raise ValueError(
            f"scalar_features do artefato {payload.get('scalar_features')} divergem de SCALAR_FEATURES {SCALAR_FEATURES}. {RETRAIN_HINT}"
        )


def _read_panel(path: Path) -> pd.DataFrame:
    available_columns = set(pq.ParquetFile(path).schema_arrow.names)
    selected_columns = [column for column in LOAD_COLUMNS if column in available_columns]
    return pd.read_parquet(path, engine="pyarrow", columns=selected_columns)


def _validate_required_columns(df: pd.DataFrame, label: str) -> None:
    required = [
        "id",
        "emp",
        "no_doc",
        "tipo_doc",
        "no_conta_5d",
        "area_depto",
        "data_lancto",
        "log1p_var_median_3m",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")

    if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
        raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")


def _normalize_category(value: Any, fill_auto: bool) -> str:
    if pd.isna(value):
        return AUTO_TOKEN if fill_auto else OOV_TOKEN
    text = str(value).strip()
    if not text:
        return AUTO_TOKEN if fill_auto else OOV_TOKEN
    return text


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["no_conta_5d"] = df["no_conta_5d"].astype(str)
    df["no_conta_1d"] = df["no_conta_5d"].str[0]
    df["area_depto"] = df["area_depto"].map(lambda x: _normalize_category(x, fill_auto=True))
    base_col = "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"
    if base_col not in df.columns:
        raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
    df["mont_mi"] = pd.to_numeric(df[base_col], errors="coerce")
    df["sign"] = np.where(df["mont_mi"].ge(0) & df["mont_mi"].notna(), "positive", "negative")
    return df


def _collect_training_metadata(train_full: pd.DataFrame) -> dict[str, Any]:
    train_start = pd.to_datetime(train_full["data_lancto"], errors="coerce").min()
    train_end = pd.to_datetime(train_full["data_lancto"], errors="coerce").max()
    global_avg, global_median = _build_global_reference_stats(train_full)
    return {
        "training_rows_total": int(len(train_full)),
        "training_period_start": None if pd.isna(train_start) else train_start.strftime("%Y-%m-%d"),
        "training_period_end": None if pd.isna(train_end) else train_end.strftime("%Y-%m-%d"),
        "global_avg": global_avg,
        "global_median": global_median,
        "reference_base_column": _reference_base_column(train_full),
    }


def _downsample_training_frame(train_full: pd.DataFrame) -> pd.DataFrame:
    if ISOFOR_TRAINING_ROWS_CAP <= 0 or len(train_full) <= ISOFOR_TRAINING_ROWS_CAP:
        return train_full

    # Fallback to simple sampling only if required stratification columns are unavailable.
    if "data_lancto" not in train_full.columns or "no_conta_5d" not in train_full.columns:
        print(
            "Treino muito grande para ajuste integral; "
            f"amostrando {ISOFOR_TRAINING_ROWS_CAP:,} de {len(train_full):,} linhas."
        )
        return (
            train_full.sample(n=ISOFOR_TRAINING_ROWS_CAP, random_state=ISOFOR_RANDOM_STATE)
            .sort_index(kind="stable")
            .reset_index(drop=True)
        )

    work = train_full.copy()
    work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
    work["period_ym"] = work["data_lancto"].dt.to_period("M").astype(str)
    work["no_conta_1d"] = work["no_conta_5d"].astype(str).str[0]
    work["stratum"] = work["period_ym"].fillna("unknown") + "|" + work["no_conta_1d"].fillna("?")

    total_rows = len(work)
    if total_rows == 0:
        return work

    by_stratum = work.groupby("stratum", sort=False).size().reset_index(name="n")
    target = int(ISOFOR_TRAINING_ROWS_CAP)
    by_stratum["quota_float"] = by_stratum["n"] * (target / total_rows)
    by_stratum["quota"] = np.floor(by_stratum["quota_float"]).astype(int)
    by_stratum["quota"] = by_stratum[["quota", "n"]].min(axis=1)

    allocated = int(by_stratum["quota"].sum())
    remainder = max(target - allocated, 0)

    if remainder > 0:
        by_stratum["frac"] = by_stratum["quota_float"] - np.floor(by_stratum["quota_float"])
        by_stratum = by_stratum.sort_values(by=["frac", "n"], ascending=[False, False], kind="stable").reset_index(drop=True)
        quota_arr = by_stratum["quota"].to_numpy(dtype=np.int64, copy=True)
        n_arr = by_stratum["n"].to_numpy(dtype=np.int64, copy=False)
        for i in range(len(quota_arr)):
            if remainder <= 0:
                break
            if quota_arr[i] < n_arr[i]:
                quota_arr[i] += 1
                remainder -= 1
        by_stratum["quota"] = quota_arr

    quota_map = dict(
        zip(
            by_stratum["stratum"].astype(str).tolist(),
            by_stratum["quota"].to_numpy(dtype=np.int64, copy=False).tolist(),
        )
    )
    parts: list[pd.DataFrame] = []
    for stratum, grp in work.groupby("stratum", sort=False):
        n_take = quota_map.get(str(stratum), 0)
        if n_take <= 0:
            continue
        if n_take >= len(grp):
            parts.append(grp)
        else:
            parts.append(grp.sample(n=n_take, random_state=ISOFOR_RANDOM_STATE))

    sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=ISOFOR_RANDOM_STATE)
    sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
    sampled = sampled.drop(columns=["period_ym", "stratum"], errors="ignore")

    print(
        "Treino muito grande para ajuste integral; "
        f"amostrando {len(sampled):,} de {len(train_full):,} linhas "
        "com estratificacao proporcional por periodo e no_conta_1d."
    )
    return sampled


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return values.astype(np.float32, copy=False)


def _extract_embedding_matrix(
    series: pd.Series,
    category_to_vector: dict[str, list[float]],
    embedding_dim: int,
    fill_auto: bool,
) -> np.ndarray:
    fallback_oov = np.asarray(category_to_vector[OOV_TOKEN], dtype=np.float32)
    if fallback_oov.shape[0] != embedding_dim:
        raise ValueError(
            f"Dimensao de embedding invalida para token='{OOV_TOKEN}': esperado {embedding_dim}, recebido {fallback_oov.shape[0]}"
        )

    normalized = series.map(lambda raw: _normalize_category(raw, fill_auto=fill_auto)).astype(str)
    mapped = normalized.map(category_to_vector)
    values = mapped.to_numpy(dtype=object)
    missing_mask = mapped.isna().to_numpy()

    rows = np.empty((len(series), embedding_dim), dtype=np.float32)
    rows[missing_mask] = fallback_oov

    if (~missing_mask).any():
        valid_vectors = values[~missing_mask]
        stacked = np.vstack([np.asarray(v, dtype=np.float32) for v in valid_vectors.tolist()]).astype(np.float32, copy=False)
        if stacked.shape[1] != embedding_dim:
            raise ValueError(
                f"Dimensao de embedding invalida em mapeamento vetorizado: esperado {embedding_dim}, recebido {stacked.shape[1]}"
            )
        rows[~missing_mask] = stacked

    return rows


def _prepare_model_matrix(
    df: pd.DataFrame,
    account_dict: dict[str, Any],
    unit_dict: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
    base = np.column_stack(
        [
            _to_float32_feature(df[mont_z_col], fill_value=0.0),
            _to_float32_feature(df["tipo_doc_hot"], fill_value=0.0),
            _to_float32_feature(df["sin_data"], fill_value=0.0),
            _to_float32_feature(df["cos_data"], fill_value=0.0),
            _to_float32_feature(df["dias_ultimo"], fill_value=-1.0),
            _to_float32_feature(df["e_primeiro"], fill_value=0.0),
            _to_float32_feature(df["log1p_var_median_3m"], fill_value=0.0),
        ]
    )

    account_dim = int(account_dict["embedding_dim"])
    unit_dim = int(unit_dict["embedding_dim"])
    account_embeddings = _extract_embedding_matrix(
        df["no_conta_5d"],
        account_dict["category_to_vector"],
        account_dim,
        fill_auto=False,
    )
    unit_embeddings = _extract_embedding_matrix(
        df["area_depto"],
        unit_dict["category_to_vector"],
        unit_dim,
        fill_auto=True,
    )

    matrix = np.concatenate([base, account_embeddings, unit_embeddings], axis=1).astype(np.float32, copy=False)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)

    feature_names = list(SCALAR_FEATURES)
    feature_names.extend([f"no_conta_5d_emb_{idx}" for idx in range(account_dim)])
    feature_names.extend([f"area_depto_emb_{idx}" for idx in range(unit_dim)])

    embedding_sizes = {
        "no_conta_5d": account_dim,
        "area_depto": unit_dim,
    }
    return matrix, feature_names, embedding_sizes


def _fit_isolation_forest(X_train: np.ndarray) -> tuple[IsolationForest, int]:
    model = IsolationForest(
        n_estimators=ISOFOR_N_ESTIMATORS,
        contamination=ISOFOR_CONTAMINATION,
        max_samples=ISOFOR_MAX_SAMPLES,
        bootstrap=ISOFOR_BOOTSTRAP,
        random_state=ISOFOR_RANDOM_STATE,
        n_jobs=ISOFOR_N_JOBS,
    )
    model.fit(X_train)
    return model, int(model.max_samples_)


def _predict_isolation_forest(
    model: IsolationForest,
    score_df: pd.DataFrame,
    account_dict: dict[str, Any],
    unit_dict: dict[str, Any],
    threshold_degree: float | None = None,
) -> tuple[pd.DataFrame, float]:
    predictions = np.empty(len(score_df), dtype=np.int8)
    atipico_degree = np.empty(len(score_df), dtype=np.float32)
    # No score-only o threshold vem do artefato; no treino e derivado do offset_ do modelo.
    threshold_degree = float(-model.offset_) if threshold_degree is None else float(threshold_degree)

    for start in tqdm(range(0, len(score_df), ISOFOR_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
        stop = min(start + ISOFOR_SCORE_BATCH_SIZE, len(score_df))
        chunk = score_df.iloc[start:stop]
        X_chunk, _, _ = _prepare_model_matrix(chunk, account_dict, unit_dict)
        chunk_degree = (-model.score_samples(X_chunk)).astype(np.float32)
        atipico_degree[start:stop] = chunk_degree
        predictions[start:stop] = (chunk_degree > threshold_degree).astype(np.int8)

    score_df["atipico"] = predictions
    score_df["atipico_degree"] = atipico_degree
    return score_df, threshold_degree


def _compute_degree_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    percentiles = np.percentile(arr, [50, 90, 95, 99])
    return {
        "count": float(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "p50": float(percentiles[0]),
        "p90": float(percentiles[1]),
        "p95": float(percentiles[2]),
        "p99": float(percentiles[3]),
        "max": float(arr.max()),
    }


def _load_embedding_dictionary(path: Path, field_name: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)

    if "category_to_vector" in payload:
        category_to_vector_raw = payload["category_to_vector"]
    else:
        raise KeyError(
            f"Formato de dicionario invalido em {path}: esperado 'category_to_vector'. Rode train_embedding_ik.py antes do isoforest."
        )

    category_to_vector: dict[str, list[float]] = {}
    for token, vec in category_to_vector_raw.items():
        if not isinstance(vec, list):
            raise TypeError(f"Vetor invalido para token='{token}' em {path}: esperado lista.")
        category_to_vector[str(token)] = [float(x) for x in vec]

    if OOV_TOKEN not in category_to_vector:
        raise KeyError(f"Token obrigatorio '{OOV_TOKEN}' ausente em {path}.")
    if AUTO_TOKEN not in category_to_vector:
        category_to_vector[AUTO_TOKEN] = list(category_to_vector[OOV_TOKEN])

    embedding_dim = len(category_to_vector[OOV_TOKEN])
    if embedding_dim <= 0:
        raise ValueError(f"Dimensao de embedding invalida em {path}: {embedding_dim}")

    for token, vec in category_to_vector.items():
        if len(vec) != embedding_dim:
            raise ValueError(
                f"Dimensoes inconsistentes em {path}: token='{token}' tem {len(vec)}, esperado {embedding_dim}."
            )

    return {
        "field": field_name,
        "embedding_dim": embedding_dim,
        "total_categories": len(category_to_vector),
        "category_to_vector": category_to_vector,
    }


def _load_iqr_dictionary(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)

    dict_pair_df = pd.DataFrame(payload.get("rows", []))
    dict_1d_df = pd.DataFrame(payload.get("rows_no_conta_1d", []))

    required_pair = ["no_conta_5d", "area_depto", "sign", "avg", "median"]
    required_1d = ["no_conta_1d", "sign", "avg", "median"]
    missing_pair = [col for col in required_pair if col not in dict_pair_df.columns]
    missing_1d = [col for col in required_1d if col not in dict_1d_df.columns]
    if missing_pair:
        raise KeyError(f"Colunas obrigatorias ausentes no dict_iqr nivel par: {missing_pair}")
    if missing_1d:
        raise KeyError(f"Colunas obrigatorias ausentes no dict_iqr nivel 1d: {missing_1d}")

    dict_pair_df = dict_pair_df[["no_conta_5d", "area_depto", "sign", "avg", "median"]].copy()
    dict_1d_df = dict_1d_df[["no_conta_1d", "sign", "avg", "median"]].copy()
    dict_pair_df["no_conta_5d"] = dict_pair_df["no_conta_5d"].astype(str)
    dict_pair_df["area_depto"] = dict_pair_df["area_depto"].astype(str)
    dict_pair_df["sign"] = dict_pair_df["sign"].astype(str)
    dict_1d_df["no_conta_1d"] = dict_1d_df["no_conta_1d"].astype(str)
    dict_1d_df["sign"] = dict_1d_df["sign"].astype(str)
    for col in ["avg", "median"]:
        dict_pair_df[col] = pd.to_numeric(dict_pair_df[col], errors="coerce")
        dict_1d_df[col] = pd.to_numeric(dict_1d_df[col], errors="coerce")
    return dict_pair_df, dict_1d_df


def _enrich_with_reference_stats(
    result_df: pd.DataFrame,
    dict_pair_df: pd.DataFrame,
    dict_1d_df: pd.DataFrame,
    global_avg: float,
    global_median: float,
) -> pd.DataFrame:
    pair_stats = dict_pair_df.rename(columns={"avg": "avg_pair", "median": "median_pair"})
    global_stats = dict_1d_df.rename(columns={"avg": "avg_1d", "median": "median_1d"})

    enriched = result_df.merge(
        pair_stats,
        on=["no_conta_5d", "area_depto", "sign"],
        how="left",
        validate="many_to_one",
    )
    enriched = enriched.merge(
        global_stats,
        on=["no_conta_1d", "sign"],
        how="left",
        validate="many_to_one",
    )

    enriched["avg"] = enriched["avg_pair"].combine_first(enriched["avg_1d"]).fillna(global_avg)
    enriched["median"] = enriched["median_pair"].combine_first(enriched["median_1d"]).fillna(global_median)
    return enriched


def _reference_base_column(df: pd.DataFrame) -> str:
    return "mont_mi_w" if "mont_mi_w" in df.columns else "mont_mi"


def _build_global_reference_stats(train_full: pd.DataFrame) -> tuple[float, float]:
    base_col = _reference_base_column(train_full)
    series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
    if series.empty:
        return 0.0, 0.0
    return float(series.mean()), float(series.median())


def _persist_model(
    model: IsolationForest,
    feature_names: list[str],
    embedding_sizes: dict[str, int],
    training_meta: dict[str, Any],
    resolved_max_samples: int,
    embedding_meta: dict[str, Any],
) -> None:
    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    threshold_degree = float(-model.offset_)
    global_avg = float(training_meta["global_avg"])
    global_median = float(training_meta["global_median"])
    reference_base_column = str(training_meta["reference_base_column"])
    payload = {
        "score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
        "model": model,
        "threshold_degree": threshold_degree,
        "global_avg": global_avg,
        "global_median": global_median,
        "reference_base_column": reference_base_column,
        "feature_names": feature_names,
        "scalar_features": SCALAR_FEATURES,
        "category_features": CATEGORY_FEATURES,
        "embedding_sizes": embedding_sizes,
        "embedding_source": {
            "dict_account": str(DICT_ACCOUNT_IK_PATH),
            "dict_unit": str(DICT_UNIT_IK_PATH),
            "account_dim": embedding_meta["account_dim"],
            "unit_dim": embedding_meta["unit_dim"],
        },
        "fill_values": {
            "mont_mi_z": 0.0,
            "tipo_doc_hot": 0,
            "sin_data": 0.0,
            "cos_data": 0.0,
            "dias_ultimo": -1.0,
            "e_primeiro": 0,
            "log1p_var_median_3m": 0.0,
            "oov_token": OOV_TOKEN,
            "auto_token": AUTO_TOKEN,
        },
    }
    joblib.dump(payload, MODEL_PATH, compress="lz4")  # type: ignore[arg-type]

    meta = {
        "model_type": "IsolationForest",
        "score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_files": {
            "train": str(TRAIN_PATH),
            "test": str(TEST_PATH),
            "score": str(SCORE_PATH),
            "dict_iqr": str(DICT_IQR_PATH),
            "dict_account": str(DICT_ACCOUNT_IK_PATH),
            "dict_unit": str(DICT_UNIT_IK_PATH),
        },
        "output_files": {
            "model": str(MODEL_PATH),
            "meta": str(MODEL_META_PATH),
            "csv": str(OUTPUT_CSV_PATH),
            "parquet": str(OUTPUT_PARQUET_PATH),
        },
        "parameters": {
            "n_estimators": ISOFOR_N_ESTIMATORS,
            "contamination": ISOFOR_CONTAMINATION,
            "max_samples": ISOFOR_MAX_SAMPLES,
            "resolved_max_samples": resolved_max_samples,
            "bootstrap": ISOFOR_BOOTSTRAP,
            "random_state": ISOFOR_RANDOM_STATE,
            "n_jobs": ISOFOR_N_JOBS,
        },
        "configured_features": ISOFOR_FEATURE_COLUMNS,
        "feature_names": feature_names,
        "scalar_features": SCALAR_FEATURES,
        "category_features": CATEGORY_FEATURES,
        "embedding_sizes": embedding_sizes,
        "embedding_source": {
            "account_dim": embedding_meta["account_dim"],
            "unit_dim": embedding_meta["unit_dim"],
            "account_categories": embedding_meta["account_categories"],
            "unit_categories": embedding_meta["unit_categories"],
            "oov_token": OOV_TOKEN,
            "auto_token": AUTO_TOKEN,
        },
        "training_rows": training_meta["training_rows_total"],
        "training_rows_fit": min(training_meta["training_rows_total"], ISOFOR_TRAINING_ROWS_CAP),
        "training_period": {
            "start": training_meta["training_period_start"],
            "end": training_meta["training_period_end"],
        },
        "threshold_degree": threshold_degree,
        "global_avg": global_avg,
        "global_median": global_median,
        "reference_base_column": reference_base_column,
        "reference_stats_source": "dict_iqr.json com fallback para no_conta_1d e media/mediana global do treino",
        "anomaly_degree_definition": "-score_samples",
        "output_filter": "apenas registros com atipico = 1",
    }
    with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=True, indent=2)


def _save_outputs(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _save_parquet(df, OUTPUT_PARQUET_PATH)
    _save_csv_brl(df, OUTPUT_CSV_PATH)


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="snappy")


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
    csv_df = df.copy()
    csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
    for col in tqdm(["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"], desc="Formatando CSV BRL", unit="coluna", leave=False):
        csv_df[col] = csv_df[col].apply(_format_brl_number)
    csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_number(value: Any) -> str:
    if pd.isna(value):
        return ""
    num = float(value)
    us = f"{num:,.2f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Isolation Forest: treino + score (padrao) ou apenas score com --score-only.")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
    )
    args = parser.parse_args()
    main(score_only=args.score_only)
