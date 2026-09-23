from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import hashlib
import json
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from tqdm import tqdm

from config import (
    ISOFOR_THRESHOLD_STABILITY_ALERT,
    AUTO_TOKEN,
    FEATURE_ABS_CLIP,
    HOLDOUT_DIAGNOSTICS,
    ISOFOR_BOOTSTRAP,
    ISOFOR_CONTAMINATION,
    ISOFOR_FEATURE_COLUMNS,
    ISOFOR_MAX_SAMPLES,
    ISOFOR_N_ESTIMATORS,
    ISOFOR_N_JOBS,
    ISOFOR_RANDOM_STATE,
    ISOFOR_SCORE_BATCH_SIZE,
    ISOFOR_SCORE_MAX_BATCH_ROWS,
    ISOFOR_TRAINING_ROWS_CAP,
    OOV_TOKEN,
    TEST_HOLDOUT_MONTHS,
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
# 2: mont_mi_z em treino e score, sha256 dos dicionarios IK, contamination no payload e diagnostico fora da amostra.
SCORE_ONLY_SCHEMA_VERSION = 2
RETRAIN_HINT = "Reexecute o treino: python src/models/_isoforest.py"
HOLDOUT_METHOD = "modelo auxiliar ajustado so no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses"

SCALAR_FEATURES = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]
# Preenchimento de NaN/inf (log1p_var_median_3m e NaN sem historico na janela -> 0.0). Sem padronizacao:
# os cortes do Isolation Forest sao por eixo, invariantes a escala de cada feature.
SCALAR_FILL_VALUES = {
    "mont_mi_z": 0.0,
    "tipo_doc_hot": 0.0,
    "sin_data": 0.0,
    "cos_data": 0.0,
    "dias_ultimo": -1.0,
    "e_primeiro": 0.0,
    "log1p_var_median_3m": 0.0,
}
CATEGORY_FEATURES = ["no_conta_5d", "area_depto"]
REFERENCE_BASE_COLUMN = "mont_mi"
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
REQUIRED_COLUMNS = ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "mont_mi", *SCALAR_FEATURES]
LOAD_COLUMNS = sorted(set(OUTPUT_COLUMNS + SCALAR_FEATURES))


def main(score_only: bool = False) -> None:
    """Ponto de entrada: treino + score (padrao) ou apenas score com o artefato salvo."""
    if score_only:
        score_pipeline()
        return
    train_pipeline()


def _warn(logger: Any, process_step: str, message: str) -> None:
    """Aviso visivel no console e registrado como evento JSON no pipeline_log."""
    print(f"AVISO: {message}")
    log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=None, end_time=datetime.now(), result=f"AVISO: {message}")


def _report_error(logger: Any, process_step: str, exc: BaseException) -> None:
    """Erro de validacao em stderr e como evento JSON no pipeline_log (a excecao e relancada por quem chama)."""
    print(f"ERRO: {exc}", file=sys.stderr)
    log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=None, end_time=datetime.now(), result=f"ERRO: {exc}")


def train_pipeline() -> None:
    """Treina Isolation Forest com train+test e aplica no score.

    - 7 escalares (mont_mi_z = montante bruto padronizado pela regua, mesma coluna no treino e no score)
      + embeddings IK de dict_account_ik.json/dict_unit_ik.json;
    - area_depto vazio/nulo -> AUTO; categoria sem match -> OOV;
    - diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS): floresta auxiliar so no painel_train, medida no painel_test.
    """
    logger = get_general_logger(__file__)
    drift_logger = get_drift_logger()
    total_steps = 10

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
        try:
            _validate_required_columns(train_df, "painel_train")
            _validate_required_columns(test_df, "painel_test")
            _validate_required_columns(score_df, "painel_score")
        except KeyError as exc:
            _report_error(logger, f"2/{total_steps} - validar colunas obrigatorias", exc)
            raise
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
        embedding_hashes = _embedding_hashes(account_dict, unit_dict)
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
        training_meta["training_rows_fit"] = int(len(train_fit_df))
        del train_full
        pbar.set_postfix_str(
            f"treino_total={training_meta['training_rows_total']:,} ajuste={len(train_fit_df):,}"
        )
        _log_step(4, "preparar base de treino", step_start, f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}")
        pbar.update(1)

        # Antes do ajuste final: a floresta auxiliar e descartada aqui, entao nunca ha duas florestas em memoria.
        step_start = datetime.now()
        if HOLDOUT_DIAGNOSTICS:
            holdout = _compute_holdout_diagnostics(
                _prepare_reference_keys(train_df),
                _prepare_reference_keys(test_df),
                account_dict,
                unit_dict,
            )
            if holdout.get("skipped_reason"):
                _warn(logger, f"5/{total_steps} - diagnosticos fora da amostra", str(holdout["skipped_reason"]))
            holdout_result = _format_holdout_log(holdout)
        else:
            holdout = _holdout_diagnostics_block(enabled=False)
            holdout_result = "diagnosticos desativados (HOLDOUT_DIAGNOSTICS=False)"
        del train_df
        del test_df
        _log_step(5, "diagnosticos fora da amostra (isolation forest auxiliar so no painel_train)", step_start, holdout_result)
        pbar.update(1)

        step_start = datetime.now()
        X_train, feature_names, embedding_sizes = _prepare_model_matrix(train_fit_df, account_dict, unit_dict)
        del train_fit_df
        _log_step(6, "montar matriz de treino", step_start, f"features={len(feature_names)}")
        pbar.set_postfix_str(f"features={len(feature_names):,}")
        pbar.update(1)

        step_start = datetime.now()
        model, resolved_max_samples = _fit_isolation_forest(X_train)
        del X_train
        _log_step(7, "treinar isolation forest", step_start, f"max_samples_resolvido={resolved_max_samples}")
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
                "holdout_diagnostics_enabled": bool(holdout["enabled"]),
                "holdout_skipped_reason": holdout.get("skipped_reason"),
                "threshold_train_only": holdout["threshold_train_only"],
                "threshold_test_calibrated": holdout["threshold_test_calibrated"],
                "anomaly_rate_test": holdout["anomaly_rate_test"],
                "threshold_delta_rel": holdout["threshold_delta_rel"],
                "threshold_stability_warning": holdout["threshold_stability_warning"],
                "n_test": holdout["n_test"],
                "score_rows": int(len(result_df)),
                "anomaly_rows": int((result_df["atipico"] == 1).sum()),
            },
        )
        _log_step(
            8,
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
        # Filtra antes dos merges (left many_to_one nao altera a contagem de linhas).
        result_df = result_df.loc[result_df["atipico"] == 1].copy()
        result_df = _enrich_with_reference_stats(
            result_df,
            dict_pair_df,
            dict_1d_df,
            training_meta["global_avg"],
            training_meta["global_median"],
        )[OUTPUT_COLUMNS]
        _log_step(9, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
        pbar.set_postfix_str(f"saida={len(result_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        _persist_model(
            model=model,
            feature_names=feature_names,
            embedding_sizes=embedding_sizes,
            training_meta=training_meta,
            resolved_max_samples=resolved_max_samples,
            embedding_meta=embedding_meta,
            embedding_hashes=embedding_hashes,
            holdout_diagnostics=holdout,
        )
        _save_outputs(result_df)
        _log_step(10, "persistir modelo e saidas", step_start, f"parquet_registros={len(result_df)}")
        pbar.update(1)

    print(f"CSV salvo: {OUTPUT_CSV_PATH}")
    print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
    print(f"Modelo salvo: {MODEL_PATH}")
    print(f"Metadados salvos: {MODEL_META_PATH}")
    print(f"Total de registros atipicos: {len(result_df):,}")


def score_pipeline() -> None:
    """Pontua apenas painel_score com o artefato treinado em model_artifacts/, sem treinar.

    Nao altera nenhum artefato: grava somente output/isoforest.csv|.parquet e logs.
    Threshold, contamination, media e mediana globais vem do artefato (nunca recalculados).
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
        try:
            meta = _load_score_meta()
            payload = _load_model_payload(MODEL_PATH)
        except (RuntimeError, ValueError) as exc:
            _report_error(logger, f"score-only 1/{total_steps} - carregar artefato", exc)
            raise
        model = payload["model"]
        threshold_degree = float(payload["threshold_degree"])
        artifact_contamination = float(payload["contamination"])
        if artifact_contamination != float(ISOFOR_CONTAMINATION):
            _warn(
                logger,
                f"score-only 1/{total_steps} - contamination",
                (
                    f"ISOFOR_CONTAMINATION do config ({float(ISOFOR_CONTAMINATION)}) difere da contamination do artefato "
                    f"({artifact_contamination}); o threshold do artefato (calibrado com {artifact_contamination}) sera usado. "
                    f"Para aplicar o valor do config: {RETRAIN_HINT}"
                ),
            )
        _log_step(
            1,
            "carregar artefato",
            step_start,
            f"modelo={MODEL_PATH}; treinado_em={meta.get('created_at')}; threshold_degree={threshold_degree:.6f}",
        )
        pbar.update(1)

        step_start = datetime.now()
        score_df = _load_score_panel()
        try:
            _validate_required_columns(score_df, "painel_score")
        except KeyError as exc:
            _report_error(logger, f"score-only 2/{total_steps} - validar painel_score", exc)
            raise
        score_df = _prepare_reference_keys(score_df)
        _log_step(2, "carregar painel_score", step_start, f"score={len(score_df)}")
        pbar.set_postfix_str(f"score={len(score_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        account_dict = _load_embedding_dictionary(DICT_ACCOUNT_IK_PATH, "no_conta_5d")
        unit_dict = _load_embedding_dictionary(DICT_UNIT_IK_PATH, "area_depto")
        try:
            _validate_score_payload(payload, account_dict, unit_dict)
        except (RuntimeError, ValueError) as exc:
            _report_error(logger, f"score-only 3/{total_steps} - validar compatibilidade do artefato", exc)
            raise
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
                "contamination": artifact_contamination,
                "config_contamination": float(ISOFOR_CONTAMINATION),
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
        result_df = result_df.loc[result_df["atipico"] == 1].copy()
        result_df = _enrich_with_reference_stats(
            result_df,
            dict_pair_df,
            dict_1d_df,
            float(meta["global_avg"]),
            float(meta["global_median"]),
        )[OUTPUT_COLUMNS]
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
            f"Artefato {MODEL_META_PATH} sem suporte a score-only na versao atual "
            f"(score_only_schema_version={schema_version}, exigido >= {SCORE_ONLY_SCHEMA_VERSION}). {RETRAIN_HINT}"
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
    missing = [key for key in ("embedding_dict_sha256", "threshold_degree", "contamination") if key not in payload]
    if missing:
        raise RuntimeError(f"Artefato {path} sem chaves obrigatorias para score-only: {missing}. {RETRAIN_HINT}")
    return payload


def _embedding_hashes(account_dict: dict[str, Any], unit_dict: dict[str, Any]) -> dict[str, str]:
    return {"dict_account_ik": str(account_dict["sha256"]), "dict_unit_ik": str(unit_dict["sha256"])}


def _validate_embedding_hashes(payload: dict[str, Any], account_dict: dict[str, Any], unit_dict: dict[str, Any]) -> None:
    """Os embeddings entram na matriz do modelo: dicionario IK diferente do usado no treino invalida o artefato."""
    expected = dict(payload.get("embedding_dict_sha256") or {})
    current = _embedding_hashes(account_dict, unit_dict)
    changed = [name for name, digest in current.items() if expected.get(name) != digest]
    if changed:
        raise RuntimeError(
            f"Dicionario(s) IK alterado(s) desde o treino: {changed} (sha256 do arquivo atual difere do registrado no artefato "
            f"{MODEL_PATH}). Os embeddings mudaram e o modelo/threshold nao correspondem mais a eles. {RETRAIN_HINT}"
        )


def _validate_score_payload(
    payload: dict[str, Any],
    account_dict: dict[str, Any],
    unit_dict: dict[str, Any],
) -> None:
    """Compatibilidade artefato x dicionarios atuais, sem montar matriz (painel de score pode estar vazio)."""
    _validate_embedding_hashes(payload, account_dict, unit_dict)
    if not np.isfinite(float(payload["threshold_degree"])):
        raise ValueError(f"threshold_degree nao finito no artefato {MODEL_PATH}. {RETRAIN_HINT}")
    embedding_sizes = {"no_conta_5d": int(account_dict["embedding_dim"]), "area_depto": int(unit_dict["embedding_dim"])}
    feature_names = _build_feature_names(embedding_sizes["no_conta_5d"], embedding_sizes["area_depto"])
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
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(
            f"Colunas obrigatorias ausentes em {label}: {missing}. O modelo usa mont_mi_z (montante bruto padronizado pela "
            "regua do painel_train, mesma coluna no treino e no score) e mont_mi (bruto); reexecute features.py."
        )


def _normalize_category_series(series: pd.Series, fill_auto: bool) -> pd.Series:
    """strip; NaN/vazio -> AUTO (fill_auto) ou OOV."""
    fill = AUTO_TOKEN if fill_auto else OOV_TOKEN
    text = series.astype("string").str.strip()
    mask = text.isna() | (text == "")
    return text.mask(mask, fill).astype(object)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Chaves do dict_iqr: no_conta_5d/no_conta_1d (nulo continua nulo), area_depto normalizada e sign de mont_mi.

    mont_mi nulo gera sign nulo (sem match no dict_iqr -> media/mediana globais); no_conta_5d nulo nao vira texto.
    """
    df = df.copy()
    if REFERENCE_BASE_COLUMN not in df.columns:
        raise KeyError(f"Coluna obrigatoria ausente para inferencia de sinal: {REFERENCE_BASE_COLUMN}")
    conta = df["no_conta_5d"].astype("string").str.strip()
    conta = conta.mask(conta == "")
    df["no_conta_5d"] = conta.astype(object).where(conta.notna(), None)
    df["no_conta_1d"] = conta.str[0].astype(object).where(conta.notna(), None)
    df["area_depto"] = _normalize_category_series(df["area_depto"], fill_auto=True)
    df["mont_mi"] = pd.to_numeric(df[REFERENCE_BASE_COLUMN], errors="coerce")
    sign = pd.Series(np.where(df["mont_mi"] >= 0, "positive", "negative"), index=df.index, dtype=object)
    df["sign"] = sign.where(df["mont_mi"].notna(), None)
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

    positions = _stratified_sample_positions(train_full, int(ISOFOR_TRAINING_ROWS_CAP), int(ISOFOR_RANDOM_STATE))
    sampled = train_full.iloc[positions].sort_index(kind="stable").reset_index(drop=True)
    print(
        "Treino muito grande para ajuste integral; "
        f"amostrando {len(sampled):,} de {len(train_full):,} linhas "
        "com estratificacao proporcional por periodo e no_conta_1d."
    )
    return sampled


def _stratified_sample_positions(train_full: pd.DataFrame, target: int, random_state: int) -> np.ndarray:
    """Posicoes amostradas por estrato (periodo|no_conta_1d; data invalida -> 'unknown', conta nula -> '?').

    Reproduz exatamente a amostragem anterior: estratos em ordem de primeira aparicao, quota
    proporcional com distribuicao do resto por fracao/tamanho, e RandomState(random_state).choice
    por estrato (o mesmo que DataFrame.sample(n, random_state) sobre o grupo).
    """
    period_ym = pd.to_datetime(train_full["data_lancto"], errors="coerce").dt.strftime("%Y-%m").fillna("unknown")
    no_conta_1d = train_full["no_conta_5d"].astype("string").str[0].fillna("?")
    stratum = (period_ym.astype(str) + "|" + no_conta_1d.astype(str)).to_numpy(dtype=object)
    total_rows = int(stratum.size)
    if total_rows == 0:
        return np.empty((0,), dtype=np.int64)

    codes, uniques = pd.factorize(stratum, sort=False)
    n_strata = int(len(uniques))
    counts = np.bincount(codes, minlength=n_strata).astype(np.int64)

    by_stratum = pd.DataFrame({"code": np.arange(n_strata, dtype=np.int64), "n": counts})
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

    quota_by_code = np.zeros((n_strata,), dtype=np.int64)
    quota_by_code[by_stratum["code"].to_numpy(dtype=np.int64)] = by_stratum["quota"].to_numpy(dtype=np.int64)

    order = np.argsort(codes, kind="stable")
    ends = np.cumsum(counts)
    starts = ends - counts
    parts: list[np.ndarray] = []
    for code in range(n_strata):
        pos = order[starts[code]:ends[code]]
        n_take = int(quota_by_code[code])
        if n_take <= 0:
            continue
        if n_take >= pos.size:
            parts.append(pos)
        else:
            chosen = np.random.RandomState(random_state).choice(pos.size, size=n_take, replace=False)
            parts.append(pos[chosen])

    sampled = np.concatenate(parts) if parts else np.empty((0,), dtype=np.int64)
    if sampled.size > target:
        chosen = np.random.RandomState(random_state).choice(sampled.size, size=target, replace=False)
        sampled = sampled[chosen]
    return sampled.astype(np.int64, copy=False)


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return values.astype(np.float32, copy=False)


def _build_embedding_lookup(category_to_vector: dict[str, list[float]], embedding_dim: int) -> tuple[pd.Index, np.ndarray]:
    """Tokens (pd.Index) e matriz (n_cat, dim) float32 para lookup vetorizado por get_indexer."""
    if OOV_TOKEN not in category_to_vector:
        raise KeyError(f"Token obrigatorio '{OOV_TOKEN}' ausente no dicionario de embeddings.")
    tokens = pd.Index([str(token) for token in category_to_vector.keys()], dtype=object)
    if not tokens.is_unique:
        raise ValueError("Tokens duplicados no dicionario de embeddings.")
    matrix = np.asarray([category_to_vector[token] for token in tokens], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != int(embedding_dim):
        found = matrix.shape[1] if matrix.ndim == 2 else "irregular"
        raise ValueError(f"Dimensao de embedding invalida: esperado {embedding_dim}, recebido {found}")
    return tokens, matrix


def _embedding_lookup(embedding: dict[str, Any]) -> tuple[pd.Index, np.ndarray]:
    if "tokens" in embedding and "matrix" in embedding:
        return embedding["tokens"], embedding["matrix"]
    return _build_embedding_lookup(embedding["category_to_vector"], int(embedding["embedding_dim"]))


def _extract_embedding_matrix(
    series: pd.Series,
    tokens: pd.Index,
    matrix: np.ndarray,
    fill_auto: bool,
    normalize: bool = True,
) -> np.ndarray:
    """Linhas de `matrix` para cada categoria da serie; categoria desconhecida -> vetor OOV.

    Com normalize=False a serie deve vir de _prepare_reference_keys (ja normalizada); nesse caso
    apenas valores nulos recebem o token de preenchimento (AUTO se fill_auto, senao OOV).
    """
    oov_idx = int(tokens.get_loc(OOV_TOKEN))
    fallback_token = AUTO_TOKEN if fill_auto else OOV_TOKEN
    fallback_idx = int(tokens.get_loc(fallback_token)) if fallback_token in tokens else oov_idx
    if normalize:
        values = _normalize_category_series(series, fill_auto).to_numpy(dtype=object)
        idx = tokens.get_indexer(values)
    else:
        values = series.to_numpy(dtype=object)
        idx = tokens.get_indexer(values)
        idx = np.where(pd.isna(values), fallback_idx, idx)
    idx = np.where(idx < 0, oov_idx, idx)
    return matrix[idx]


def _build_feature_names(account_dim: int, unit_dim: int) -> list[str]:
    feature_names = list(SCALAR_FEATURES)
    feature_names.extend([f"no_conta_5d_emb_{idx}" for idx in range(int(account_dim))])
    feature_names.extend([f"area_depto_emb_{idx}" for idx in range(int(unit_dim))])
    return feature_names


def _prepare_model_matrix(
    df: pd.DataFrame,
    account_dict: dict[str, Any],
    unit_dict: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    base = np.empty((len(df), len(SCALAR_FEATURES)), dtype=np.float32)
    for idx, name in enumerate(SCALAR_FEATURES):
        base[:, idx] = _to_float32_feature(df[name], fill_value=SCALAR_FILL_VALUES[name])

    account_dim = int(account_dict["embedding_dim"])
    unit_dim = int(unit_dict["embedding_dim"])
    account_tokens, account_matrix = _embedding_lookup(account_dict)
    unit_tokens, unit_matrix = _embedding_lookup(unit_dict)
    account_embeddings = _extract_embedding_matrix(df["no_conta_5d"], account_tokens, account_matrix, fill_auto=False)
    # area_depto ja vem normalizada de _prepare_reference_keys: nao normaliza duas vezes.
    unit_embeddings = _extract_embedding_matrix(df["area_depto"], unit_tokens, unit_matrix, fill_auto=True, normalize=False)

    matrix = np.concatenate([base, account_embeddings, unit_embeddings], axis=1).astype(np.float32, copy=False)
    np.nan_to_num(matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)

    feature_names = _build_feature_names(account_dim, unit_dim)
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


def _score_samples_batched(model: Any, X: np.ndarray, batch_size: int, n_jobs: int) -> np.ndarray:
    """score_samples por lotes pontuados em paralelo por threads; resultado identico ao integral (linhas independentes).

    No sklearn 1.7.2, IsolationForest.score_samples nao usa model.n_jobs (so vale no fit): percorre as arvores
    em sequencia (salvo contexto joblib externo) e fatia as linhas internamente pelo working_memory do sklearn.
    O paralelismo aqui e entre lotes (threads; tree.apply libera o GIL). Memoria transitoria por lote: ~16 bytes
    por linha (profundidades float64 acumuladas + indices de folha da arvore corrente), independente de
    n_estimators; o lote e limitado a ISOFOR_SCORE_MAX_BATCH_ROWS linhas.
    """
    n_rows = int(X.shape[0])
    if n_rows == 0:
        return np.empty((0,), dtype=np.float64)
    step = max(1, min(int(batch_size), ISOFOR_SCORE_MAX_BATCH_ROWS))
    bounds = [(start, min(start + step, n_rows)) for start in range(0, n_rows, step)]
    workers = max(1, min(int(n_jobs), len(bounds)))
    results = Parallel(n_jobs=workers, prefer="threads", return_as="generator")(
        delayed(model.score_samples)(X[start:stop]) for start, stop in bounds
    )
    chunks = list(tqdm(results, total=len(bounds), desc="Aplicando score", unit="lote", leave=False))
    return np.concatenate([np.asarray(chunk, dtype=np.float64) for chunk in chunks])


def _predict_isolation_forest(
    model: IsolationForest,
    score_df: pd.DataFrame,
    account_dict: dict[str, Any],
    unit_dict: dict[str, Any],
    threshold_degree: float | None = None,
) -> tuple[pd.DataFrame, float]:
    """Pontua score_df in place (colunas atipico/atipico_degree) e devolve (df, threshold_degree)."""
    # No score-only o threshold vem do artefato; no treino e derivado do offset_ do modelo.
    threshold_degree = float(-model.offset_) if threshold_degree is None else float(threshold_degree)
    X_score, _, _ = _prepare_model_matrix(score_df, account_dict, unit_dict)
    scores = _score_samples_batched(model, X_score, ISOFOR_SCORE_BATCH_SIZE, ISOFOR_N_JOBS)
    del X_score
    degree64 = -scores
    # Comparacao em float64 antes do cast para float32 da saida.
    score_df["atipico"] = (degree64 > threshold_degree).astype(np.int8)
    score_df["atipico_degree"] = degree64.astype(np.float32)
    return score_df, threshold_degree


def _holdout_diagnostics_block(
    *,
    enabled: bool,
    threshold_train_only: float | None = None,
    threshold_test_calibrated: float | None = None,
    anomaly_rate_test: float | None = None,
    n_test: int | None = None,
    skipped_reason: str | None = None,
) -> dict[str, Any]:
    """Bloco holdout_diagnostics do meta (escala de atipico_degree); None quando desativado, pulado ou indefinido."""
    threshold_delta_abs: float | None = None
    threshold_delta_rel: float | None = None
    threshold_stability_warning: bool | None = None
    if threshold_train_only is not None and threshold_test_calibrated is not None:
        threshold_delta_abs = float(abs(float(threshold_train_only) - float(threshold_test_calibrated)))
        denominator = abs(float(threshold_train_only))
        threshold_delta_rel = float(threshold_delta_abs / denominator) if denominator > 0.0 else 0.0
        threshold_stability_warning = bool(threshold_delta_rel > float(ISOFOR_THRESHOLD_STABILITY_ALERT))
    return {
        "enabled": bool(enabled),
        "method": HOLDOUT_METHOD,
        "holdout_months": int(TEST_HOLDOUT_MONTHS),
        "skipped_reason": skipped_reason,
        "threshold_train_only": None if threshold_train_only is None else float(threshold_train_only),
        "threshold_test_calibrated": None if threshold_test_calibrated is None else float(threshold_test_calibrated),
        "anomaly_rate_test": None if anomaly_rate_test is None else float(anomaly_rate_test),
        "contamination": float(ISOFOR_CONTAMINATION),
        "threshold_delta_abs": threshold_delta_abs,
        "threshold_delta_rel": threshold_delta_rel,
        "threshold_stability_warning": threshold_stability_warning,
        "n_test": None if n_test is None else int(n_test),
    }


def _format_holdout_log(holdout: dict[str, Any]) -> str:
    if holdout.get("skipped_reason"):
        return f"diagnostico pulado: {holdout['skipped_reason']}"
    parts = []
    for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_rel"]:
        value = holdout.get(key)
        parts.append(f"{key}={'None' if value is None else f'{float(value):.6f}'}")
    parts.append(f"threshold_stability_warning={holdout.get('threshold_stability_warning')}")
    parts.append(f"n_test={holdout.get('n_test')}")
    return "; ".join(parts)


def _summarize_holdout_scores(scored: pd.DataFrame) -> tuple[float | None, int, float | None]:
    """(quantil 1-contamination dos graus finitos, n de graus finitos, fracao com atipico = 1 entre eles)."""
    degrees = pd.to_numeric(scored["atipico_degree"], errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(degrees)
    n_test = int(finite.sum())
    if n_test == 0:
        return None, 0, None
    quantile = min(max(1.0 - float(ISOFOR_CONTAMINATION), 0.0), 1.0)
    threshold_test_calibrated = float(np.quantile(degrees[finite], q=quantile))
    flags = pd.to_numeric(scored["atipico"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    return threshold_test_calibrated, n_test, float((flags[finite] == 1).mean())


def _compute_holdout_diagnostics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    account_dict: dict[str, Any],
    unit_dict: dict[str, Any],
) -> dict[str, Any]:
    """Ajusta uma floresta auxiliar SO no painel_train (mesmos parametros, cap e preparo) e mede o painel_test.

    threshold_train_only = -offset_ da floresta auxiliar; o painel_test e pontuado por _predict_isolation_forest
    (fora da amostra). A auxiliar e descartada; o modelo final (train+test) e o threshold nao dependem dela.
    painel_train vazio: diagnostico pulado (skipped_reason), sem abortar o treino.
    """
    aux_fit_df = _downsample_training_frame(train_df)
    if len(aux_fit_df) == 0:
        return _holdout_diagnostics_block(enabled=True, skipped_reason="painel_train vazio; diagnostico fora da amostra nao calculado")
    X_aux, _, _ = _prepare_model_matrix(aux_fit_df, account_dict, unit_dict)
    del aux_fit_df
    aux_model, _ = _fit_isolation_forest(X_aux)
    del X_aux
    scored, threshold_train_only = _predict_isolation_forest(aux_model, test_df, account_dict, unit_dict)
    del aux_model
    threshold_test_calibrated, n_test, anomaly_rate_test = _summarize_holdout_scores(scored)
    return _holdout_diagnostics_block(
        enabled=True,
        threshold_train_only=threshold_train_only,
        threshold_test_calibrated=threshold_test_calibrated,
        anomaly_rate_test=anomaly_rate_test,
        n_test=n_test,
    )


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
    """Le o dicionario IK e o sha256 dos mesmos bytes (registrado no artefato e conferido no score-only)."""
    raw = Path(path).read_bytes()
    payload = json.loads(raw.decode("utf-8-sig"))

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

    tokens, matrix = _build_embedding_lookup(category_to_vector, embedding_dim)
    return {
        "field": field_name,
        "embedding_dim": embedding_dim,
        "total_categories": len(category_to_vector),
        "category_to_vector": category_to_vector,
        "tokens": tokens,
        "matrix": matrix,
        "sha256": hashlib.sha256(raw).hexdigest(),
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


def _build_global_reference_stats(train_full: pd.DataFrame) -> tuple[float, float]:
    # Mesma coluna de mont_mi/sign (montante bruto): fallback global na escala da saida.
    series = pd.to_numeric(train_full[REFERENCE_BASE_COLUMN], errors="coerce").dropna()
    if series.empty:
        return 0.0, 0.0
    return float(series.mean()), float(series.median())


def _require_finite(name: str, value: float) -> float:
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"Valor nao finito para '{name}' ({value!r}); artefato nao persistido.")
    return out


def _persist_model(
    *,
    model: IsolationForest,
    feature_names: list[str],
    embedding_sizes: dict[str, int],
    training_meta: dict[str, Any],
    resolved_max_samples: int,
    embedding_meta: dict[str, Any],
    embedding_hashes: dict[str, str],
    holdout_diagnostics: dict[str, Any],
) -> None:
    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    threshold_degree = _require_finite("threshold_degree", -model.offset_)
    global_avg = _require_finite("global_avg", training_meta["global_avg"])
    global_median = _require_finite("global_median", training_meta["global_median"])
    holdout_diagnostics = dict(holdout_diagnostics)
    for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
        if holdout_diagnostics.get(key) is not None:
            holdout_diagnostics[key] = _require_finite(f"holdout_diagnostics.{key}", holdout_diagnostics[key])
    payload = {
        "score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
        "model": model,
        "threshold_degree": threshold_degree,
        "contamination": float(ISOFOR_CONTAMINATION),
        "global_avg": global_avg,
        "global_median": global_median,
        "reference_base_column": REFERENCE_BASE_COLUMN,
        "feature_names": feature_names,
        "scalar_features": SCALAR_FEATURES,
        "category_features": CATEGORY_FEATURES,
        "embedding_sizes": embedding_sizes,
        "embedding_dict_sha256": dict(embedding_hashes),
        "embedding_source": {
            "dict_account": str(DICT_ACCOUNT_IK_PATH),
            "dict_unit": str(DICT_UNIT_IK_PATH),
            "account_dim": embedding_meta["account_dim"],
            "unit_dim": embedding_meta["unit_dim"],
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
            "score_batch_size": ISOFOR_SCORE_BATCH_SIZE,
            "score_max_batch_rows": ISOFOR_SCORE_MAX_BATCH_ROWS,
        },
        "configured_features": ISOFOR_FEATURE_COLUMNS,
        "feature_names": feature_names,
        "scalar_features": SCALAR_FEATURES,
        "scalar_fill_values": dict(SCALAR_FILL_VALUES),
        "feature_scaling": "nenhuma (cortes por eixo do Isolation Forest sao invariantes a escala de cada feature)",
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
        "embedding_dict_sha256": dict(embedding_hashes),
        "holdout_diagnostics": holdout_diagnostics,
        "training_rows": training_meta["training_rows_total"],
        "training_rows_fit": int(training_meta["training_rows_fit"]),
        "training_period": {
            "start": training_meta["training_period_start"],
            "end": training_meta["training_period_end"],
        },
        "threshold_degree": threshold_degree,
        "global_avg": global_avg,
        "global_median": global_median,
        "reference_base_column": REFERENCE_BASE_COLUMN,
        "reference_stats_source": "dict_iqr.json com fallback para no_conta_1d e media/mediana global do treino",
        "anomaly_degree_definition": "-score_samples",
        "output_filter": "apenas registros com atipico = 1",
    }
    with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=True, indent=2, allow_nan=False)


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
    for col in ["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"]:
        csv_df[col] = _format_brl_series(csv_df[col])
    csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})


def _format_brl_series(series: pd.Series) -> pd.Series:
    """Formata numeros no padrao brasileiro (1.234,56) de forma vetorizada; NaN -> ''."""
    # Serie vazia ou sem valores numericos: o acessor .str falharia em dtype nao-string.
    if not pd.to_numeric(series, errors="coerce").notna().any():
        return pd.Series("", index=series.index, dtype=object)
    values = pd.to_numeric(series, errors="coerce").astype(np.float64)
    formatted = values.map("{:,.2f}".format, na_action="ignore").str.translate(_BRL_TRANSLATION)
    return formatted.fillna("").astype(object)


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
