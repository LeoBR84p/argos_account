from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import gc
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
from sklearn.neighbors import KernelDensity
from tqdm import tqdm

from config import (
	KDEADAPTIVE_ALPHA,
	KDEADAPTIVE_CONTAMINATION,
	KDEADAPTIVE_GLOBAL_TRAIN_CAP,
	KDEADAPTIVE_H_CLIP_MAX,
	KDEADAPTIVE_H_CLIP_MIN,
	KDEADAPTIVE_H_GLOBAL_MIN,
	KDEADAPTIVE_MIN_LANCAMENTOS,
	KDEADAPTIVE_RANDOM_STATE,
	KDEADAPTIVE_SCORE_CHUNK_SIZE,
	KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
	KDEADAPTIVE_SIZE_BUCKET_Q1,
	KDEADAPTIVE_SIZE_BUCKET_Q2,
	KDEADAPTIVE_SIZE_BUCKETS_ENABLED,
	KDEADAPTIVE_SCALE_EPSILON,
	KDEADAPTIVE_THRESHOLD_STABILITY_ALERT,
	KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
	DICT_IQR_PATH,
	KDEADAPTIVE_META_PATH,
	KDEADAPTIVE_MODEL_PATH,
	KDEADAPTIVE_OUTPUT_CSV_PATH,
	KDEADAPTIVE_OUTPUT_PARQUET_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = KDEADAPTIVE_MODEL_PATH
MODEL_META_PATH = KDEADAPTIVE_META_PATH
OUTPUT_CSV_PATH = KDEADAPTIVE_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = KDEADAPTIVE_OUTPUT_PARQUET_PATH

KDE_FEATURE_COLUMNS = ["mont_mi_z", "log1p_var_median_3m", "dias_ultimo", "sin_data", "cos_data"]

SIZE_BUCKET_SMALL = "small"
SIZE_BUCKET_MEDIUM = "medium"
SIZE_BUCKET_LARGE = "large"
SIZE_BUCKETS = [SIZE_BUCKET_SMALL, SIZE_BUCKET_MEDIUM, SIZE_BUCKET_LARGE]
SIZE_BUCKET_MIN_GROUPS = int(KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS)
_GC_COLLECT_INTERVAL = 500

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
	"is_new_account",
	"avg",
	"median",
]

SCORE_GROUP_COLUMNS = [
	"no_conta_5d",
	"area_depto",
	"atipico",
	"atipico_degree",
	"score_raw",
	"n_train",
	"size_bucket",
	"threshold_used",
	"is_fallback",
	"is_new_account",
]

LOAD_COLUMNS = sorted(
	set(
		OUTPUT_COLUMNS
		+ KDE_FEATURE_COLUMNS
		+ [
			"mont_mi_w",
			"mont_mi_wz",
			"sign",
			"no_conta_1d",
		]
	)
)


def main(score_only: bool = False) -> None:
	if score_only:
		score_pipeline()
		return
	train_pipeline()


def train_pipeline() -> None:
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

	with tqdm(total=total_steps, desc="Pipeline KDEAdaptive", unit="etapa") as pbar:
		step_start = datetime.now()
		train_df, test_df, score_df = _load_panels()
		_log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}; score={len(score_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_validate_required_columns(train_df, "painel_train")
		_validate_required_columns(test_df, "painel_test")
		_validate_required_columns(score_df, "painel_score")
		_log_step(2, "validar colunas obrigatorias", step_start, "validacao_ok")
		pbar.update(1)

		step_start = datetime.now()
		train_df = _prepare_reference_keys(train_df)
		test_df = _prepare_reference_keys(test_df)
		score_df = _prepare_reference_keys(score_df)
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		del train_df
		gc.collect()
		train_rows_total = int(len(train_full))
		_log_step(3, "preparar chaves de referencia", step_start, f"train_rows_total={train_rows_total}")
		pbar.update(1)

		step_start = datetime.now()
		kde_models, global_kde, train_stats = _train_kde_models(train_full)
		_log_step(
			4,
			"treinar kdes por conta e global",
			step_start,
			(
				f"kde_models={train_stats['kde_models_trained']}; "
				f"fallback_train_groups={train_stats['train_groups_fallback']}; "
				f"global_cap={KDEADAPTIVE_GLOBAL_TRAIN_CAP}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		_stream_scores, _stream_is_fallback, _stream_n_train = _stream_group_scores(
			train_full, kde_models=kde_models, global_kde=global_kde
		)
		individual_scores = _stream_scores[~_stream_is_fallback]
		individual_scores = individual_scores[np.isfinite(individual_scores)]
		global_scores = _stream_scores[_stream_is_fallback]
		global_scores = global_scores[np.isfinite(global_scores)]
		all_scores = _stream_scores[np.isfinite(_stream_scores)]

		threshold = _quantile_threshold(individual_scores if individual_scores.size > 0 else all_scores, KDEADAPTIVE_CONTAMINATION)
		threshold_global = _quantile_threshold(global_scores if global_scores.size > 0 else all_scores, KDEADAPTIVE_CONTAMINATION)
		thresholds_by_size = _compute_thresholds_by_size_from_arrays(
			_stream_scores, _stream_is_fallback, _stream_n_train, KDEADAPTIVE_CONTAMINATION
		)
		train_groups_count = int(len(_stream_scores))
		del _stream_scores, _stream_is_fallback, _stream_n_train
		gc.collect()
		_log_step(
			5,
			"calcular thresholds",
			step_start,
			(
				f"threshold={threshold:.6f}; "
				f"threshold_global={threshold_global:.6f}; "
				f"size_thresholds_enabled={bool(thresholds_by_size.get('enabled', False))}; "
				f"train_groups={train_groups_count}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		test_groups_scored = _build_score_groups(
			test_df,
			kde_models=kde_models,
			global_kde=global_kde,
			threshold=threshold,
			threshold_global=threshold_global,
			thresholds_by_size=thresholds_by_size,
		)
		threshold_test_calibrated = _quantile_threshold(
			pd.to_numeric(test_groups_scored["score_raw"], errors="coerce").to_numpy(dtype=np.float64, copy=False),
			KDEADAPTIVE_CONTAMINATION,
		)
		threshold_delta_abs = abs(threshold - threshold_test_calibrated)
		threshold_delta_rel = threshold_delta_abs / threshold if abs(threshold) > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(KDEADAPTIVE_THRESHOLD_STABILITY_ALERT))
		_log_step(
			6,
			"calibrar threshold no painel_test",
			step_start,
			(
				f"threshold_test_calibrated={threshold_test_calibrated:.6f}; "
				f"threshold_delta_abs={threshold_delta_abs:.6f}; "
				f"threshold_delta_rel={threshold_delta_rel:.6f}; "
				f"threshold_stability_warning={threshold_stability_warning}"
			),
		)
		del test_df
		gc.collect()
		pbar.update(1)

		step_start = datetime.now()
		score_groups_df = _build_score_groups(
			score_df,
			kde_models=kde_models,
			global_kde=global_kde,
			threshold=threshold,
			threshold_global=threshold_global,
			thresholds_by_size=thresholds_by_size,
		)
		score_groups = int(len(score_groups_df))
		score_groups_fallback = int(score_groups_df["is_fallback"].sum()) if score_groups > 0 else 0
		n_kde_models_trained = int((~score_groups_df["is_fallback"]).sum()) if score_groups > 0 else 0
		score_groups_individual = int(n_kde_models_trained)
		n_kde_models_fallback = int(score_groups_fallback)
		_log_step(
			7,
			"pontuar score por grupos",
			step_start,
			(
				f"score_groups={score_groups}; "
				f"score_groups_fallback={score_groups_fallback}; "
				f"atipico_groups={int((score_groups_df['atipico'] == 1).sum())}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		merge_cols = ["no_conta_5d", "area_depto", "atipico", "atipico_degree", "is_new_account", "is_fallback", "score_raw"]
		result_df = score_df.merge(
			score_groups_df[merge_cols],
			on=["no_conta_5d", "area_depto"],
			how="left",
			validate="many_to_one",
		)
		score_rows_after_merge = int(len(result_df))
		if score_rows_after_merge != int(len(score_df)):
			raise ValueError(
				"Integridade violada no merge de score por grupo: "
				f"score_rows={len(score_df)}; score_rows_after_merge={score_rows_after_merge}"
			)

		result_df["atipico"] = pd.to_numeric(result_df["atipico"], errors="coerce").fillna(0).astype(np.int8)
		result_df["atipico_degree"] = pd.to_numeric(result_df["atipico_degree"], errors="coerce").fillna(0.0)
		result_df["is_new_account"] = result_df["is_new_account"].fillna(True).astype(bool)
		result_df["is_fallback"] = result_df["is_fallback"].fillna(True).astype(bool)

		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		training_meta = _collect_training_metadata(train_full)
		global_avg = float(training_meta["global_avg"])
		global_median = float(training_meta["global_median"])
		result_df = _enrich_with_reference_stats(result_df, dict_pair_df, dict_1d_df, global_avg, global_median)

		anomaly_rows_before_filter = int((result_df["atipico"] == 1).sum())
		anomaly_groups = int(score_groups_df.loc[score_groups_df["atipico"] == 1, ["no_conta_5d", "area_depto"]].drop_duplicates().shape[0])
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
		_log_step(8, "propagar scores, enriquecer e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		all_stats = _compute_degree_stats(pd.to_numeric(score_groups_df["atipico_degree"], errors="coerce").to_numpy(dtype=np.float64, copy=False))
		anomaly_stats = _compute_degree_stats(
			score_groups_df.loc[score_groups_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float64, copy=False)
		)

		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="kdeadaptive",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold": threshold,
				"threshold_global": threshold_global,
				"thresholds_by_size_enabled": bool(thresholds_by_size.get("enabled", False)),
				"thresholds_by_size": thresholds_by_size.get("thresholds", {}),
				"size_bucket_cuts": thresholds_by_size.get("cuts", {}),
				"threshold_test_calibrated": threshold_test_calibrated,
				"score_rows": int(len(score_df)),
				"anomaly_rows": anomaly_rows_before_filter,
				"score_groups": score_groups,
				"score_groups_fallback": score_groups_fallback,
			},
		)

		_persist_model(
			kde_models=kde_models,
			global_kde=global_kde,
			feature_names=KDE_FEATURE_COLUMNS,
			threshold=threshold,
			threshold_global=threshold_global,
			thresholds_by_size=thresholds_by_size,
			threshold_test_calibrated=threshold_test_calibrated,
			threshold_delta_abs=threshold_delta_abs,
			threshold_delta_rel=threshold_delta_rel,
			threshold_stability_warning=threshold_stability_warning,
			n_kde_models_trained=n_kde_models_trained,
			n_kde_models_fallback=n_kde_models_fallback,
			score_groups_individual=score_groups_individual,
			n_train_distribution=train_stats["n_train_distribution"],
			score_groups=score_groups,
			score_groups_fallback=score_groups_fallback,
			score_rows=int(len(score_df)),
			score_rows_after_merge=score_rows_after_merge,
			anomaly_rows=anomaly_rows_before_filter,
			anomaly_groups=anomaly_groups,
			train_rows_total=train_rows_total,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
			training_meta=training_meta,
		)
		_save_outputs(result_df)
		_log_step(9, "persistir modelo e saidas", step_start, f"modelo={MODEL_PATH.name}; meta={MODEL_META_PATH.name}; parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


def score_pipeline() -> None:
	"""Pontua apenas painel_score com o artefato treinado; nao altera nada em model_artifacts/."""
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
	total_steps = 5

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"score-only {step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	with tqdm(total=total_steps, desc="Pipeline KDEAdaptive (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		payload, meta = _load_score_artifacts()
		kde_models = payload["kde_models"]
		global_kde = payload["global_kde"]
		threshold = float(payload["threshold"])
		threshold_global = float(payload["threshold_global"])
		thresholds_by_size = payload.get("thresholds_by_size")
		_log_step(
			1,
			"carregar artefato treinado",
			step_start,
			(
				f"modelo={MODEL_PATH.name}; kde_models={len(kde_models)}; "
				f"threshold={threshold:.6f}; threshold_global={threshold_global:.6f}; "
				f"size_thresholds_enabled={bool((thresholds_by_size or {}).get('enabled', False))}; "
				f"treinado_em={meta.get('created_at')}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		score_df = _load_score_panel()
		_validate_required_columns(score_df, "painel_score")
		score_df = _prepare_reference_keys(score_df)
		_log_step(2, "carregar e preparar painel_score", step_start, f"score={len(score_df)}")
		pbar.update(1)

		step_start = datetime.now()
		score_groups_df = _build_score_groups(
			score_df,
			kde_models=kde_models,
			global_kde=global_kde,
			threshold=threshold,
			threshold_global=threshold_global,
			thresholds_by_size=thresholds_by_size,
		)
		score_groups = int(len(score_groups_df))
		score_groups_fallback = int(score_groups_df["is_fallback"].sum()) if score_groups > 0 else 0
		_log_step(
			3,
			"pontuar score por grupos",
			step_start,
			(
				f"score_groups={score_groups}; "
				f"score_groups_fallback={score_groups_fallback}; "
				f"atipico_groups={int((score_groups_df['atipico'] == 1).sum())}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		merge_cols = ["no_conta_5d", "area_depto", "atipico", "atipico_degree", "is_new_account", "is_fallback", "score_raw"]
		result_df = score_df.merge(
			score_groups_df[merge_cols],
			on=["no_conta_5d", "area_depto"],
			how="left",
			validate="many_to_one",
		)
		score_rows_after_merge = int(len(result_df))
		if score_rows_after_merge != int(len(score_df)):
			raise ValueError(
				"Integridade violada no merge de score por grupo: "
				f"score_rows={len(score_df)}; score_rows_after_merge={score_rows_after_merge}"
			)

		result_df["atipico"] = pd.to_numeric(result_df["atipico"], errors="coerce").fillna(0).astype(np.int8)
		result_df["atipico_degree"] = pd.to_numeric(result_df["atipico_degree"], errors="coerce").fillna(0.0)
		result_df["is_new_account"] = result_df["is_new_account"].fillna(True).astype(bool)
		result_df["is_fallback"] = result_df["is_fallback"].fillna(True).astype(bool)

		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			float(meta["global_avg"]),
			float(meta["global_median"]),
		)

		anomaly_rows_before_filter = int((result_df["atipico"] == 1).sum())
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
		_log_step(4, "propagar scores, enriquecer e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		all_stats = _compute_degree_stats(pd.to_numeric(score_groups_df["atipico_degree"], errors="coerce").to_numpy(dtype=np.float64, copy=False))
		anomaly_stats = _compute_degree_stats(
			score_groups_df.loc[score_groups_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float64, copy=False)
		)

		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="kdeadaptive",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold": threshold,
				"threshold_global": threshold_global,
				"thresholds_by_size_enabled": bool((thresholds_by_size or {}).get("enabled", False)),
				"thresholds_by_size": (thresholds_by_size or {}).get("thresholds", {}),
				"size_bucket_cuts": (thresholds_by_size or {}).get("cuts", {}),
				"score_rows": int(len(score_df)),
				"anomaly_rows": anomaly_rows_before_filter,
				"score_groups": score_groups,
				"score_groups_fallback": score_groups_fallback,
				"artifact_created_at": meta.get("created_at"),
			},
		)

		_save_outputs(result_df)
		_log_step(5, "salvar saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")
	print(f"Modo: score-only (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def _load_score_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
	"""Carrega payload e meta do artefato treinado, validando suporte a score-only."""
	for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)

	try:
		schema_version = int(meta.get("score_only_schema_version", 0))
	except (TypeError, ValueError):
		schema_version = 0
	missing_meta = [key for key in ["global_avg", "global_median", "threshold"] if key not in meta]
	if schema_version < 1 or missing_meta:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente). "
			"Reexecute o treino: python src/models/_kdeadaptive.py"
		)

	payload = joblib.load(MODEL_PATH)
	required_payload = ["kde_models", "global_kde", "feature_names", "threshold", "threshold_global"]
	missing_payload = [key for key in required_payload if key not in payload]
	if missing_payload:
		raise ValueError(
			f"Artefato {MODEL_PATH} sem chaves obrigatorias {missing_payload}. "
			"Reexecute o treino: python src/models/_kdeadaptive.py"
		)
	feature_names = [str(name) for name in (payload.get("feature_names") or [])]
	if feature_names != list(KDE_FEATURE_COLUMNS):
		raise ValueError(
			f"feature_names do artefato {feature_names} divergem das features do modulo {KDE_FEATURE_COLUMNS}. "
			"Reexecute o treino: python src/models/_kdeadaptive.py"
		)
	return payload, meta


def _load_score_panel() -> pd.DataFrame:
	for path in [SCORE_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(SCORE_PATH)


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH), _read_panel(SCORE_PATH)


def _read_panel(path: Path) -> pd.DataFrame:
	available_columns = set(pq.ParquetFile(path).schema_arrow.names)
	selected_columns = [column for column in LOAD_COLUMNS if column in available_columns]
	return pd.read_parquet(path, engine="pyarrow", columns=selected_columns)


def _validate_required_columns(df: pd.DataFrame, label: str) -> None:
	required = ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto"] + KDE_FEATURE_COLUMNS
	missing = [col for col in required if col not in df.columns and not (col == "mont_mi_z" and "mont_mi_wz" in df.columns)]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")
	if "mont_mi" not in df.columns and "mont_mi_w" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi' ou 'mont_mi_w'")


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	work = df.copy()
	work["no_conta_5d"] = work["no_conta_5d"].astype(str)
	work["no_conta_1d"] = work["no_conta_5d"].str[0]
	work["area_depto"] = work["area_depto"].fillna("AUTO").astype(str).str.strip().replace("", "AUTO")
	base_col = "mont_mi" if "mont_mi" in work.columns else "mont_mi_w"
	if base_col not in work.columns:
		raise KeyError("Coluna obrigatoria ausente para calculo monetario: mont_mi ou mont_mi_w")
	work["mont_mi"] = pd.to_numeric(work[base_col], errors="coerce")
	if "mont_mi_z" not in work.columns and "mont_mi_wz" in work.columns:
		work["mont_mi_z"] = pd.to_numeric(work["mont_mi_wz"], errors="coerce")
	if "mont_mi_z" in work.columns:
		work["mont_mi_z"] = pd.to_numeric(work["mont_mi_z"], errors="coerce")
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	work["sign"] = np.where(work["mont_mi"].ge(0) & work["mont_mi"].notna(), "positive", "negative")
	return work


def _resolve_feature_series(df: pd.DataFrame, feature_name: str) -> pd.Series:
	if feature_name == "mont_mi_z":
		source_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	else:
		source_col = feature_name
	if source_col not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente para KDEAdaptive: {source_col}")
	return df[source_col]


def _extract_kde_features(df: pd.DataFrame, feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
	columns: list[np.ndarray] = []
	for feature_name in feature_names:
		series = _resolve_feature_series(df, feature_name)
		columns.append(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False))

	if not columns:
		empty = np.empty((len(df), 0), dtype=np.float64)
		return empty, np.ones((len(df),), dtype=bool)

	matrix = np.column_stack(columns).astype(np.float64, copy=False)
	valid_mask = np.all(np.isfinite(matrix), axis=1)
	matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
	return matrix, valid_mask


def _sample_group_indices(
	indices: np.ndarray,
	data_lancto_series: pd.Series,
	sign_series: pd.Series,
	cap: int,
	random_state: int,
) -> np.ndarray:
	idx = np.asarray(indices, dtype=np.int64)
	if cap <= 0 or idx.size <= int(cap):
		return idx.copy()

	rng = np.random.default_rng(int(random_state))

	data_lancto_arr = pd.to_datetime(data_lancto_series, errors="coerce").to_numpy(copy=False)
	sign_arr = sign_series.fillna("unknown").astype(str).to_numpy(copy=False)

	dates_sub = data_lancto_arr[idx]
	months = dates_sub.astype("datetime64[M]")
	months_code = months.astype(np.int64, copy=False)
	sign_code = np.where(sign_arr[idx] == "positive", 1, 0).astype(np.int64, copy=False)
	stratum_code = (months_code * 3) + sign_code

	_, inverse, counts = np.unique(stratum_code, return_inverse=True, return_counts=True)
	total_rows = int(idx.size)
	quota_float = counts.astype(np.float64) * (float(cap) / float(total_rows))
	quota = np.floor(quota_float).astype(np.int64)
	quota = np.minimum(quota, counts)

	allocated = int(quota.sum())
	remainder = max(int(cap) - allocated, 0)
	if remainder > 0:
		frac = quota_float - np.floor(quota_float)
		order = np.lexsort((-counts, -frac))
		for i in order:
			if remainder <= 0:
				break
			if quota[i] < counts[i]:
				quota[i] += 1
				remainder -= 1

	parts: list[np.ndarray] = []
	for stratum_i in range(len(counts)):
		n_take = int(quota[stratum_i])
		if n_take <= 0:
			continue
		members = idx[inverse == stratum_i]
		if n_take >= members.size:
			parts.append(members)
		else:
			pick = rng.choice(members.size, size=n_take, replace=False)
			parts.append(members[pick])

	if not parts:
		return np.empty((0,), dtype=np.int64)

	selected = np.concatenate(parts).astype(np.int64, copy=False)
	if selected.size > int(cap):
		pick = rng.choice(selected.size, size=int(cap), replace=False)
		selected = selected[pick]

	selected.sort(kind="stable")
	return selected


def _fit_kde_account(X_train: np.ndarray, alpha: float, h_clip_min: float, h_clip_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
	if X_train.ndim != 2 or X_train.shape[0] == 0:
		raise ValueError("X_train invalido para _fit_kde_account")

	scaler_mean = X_train.mean(axis=0).astype(np.float64, copy=False)
	scaler_scale = X_train.std(axis=0, ddof=0).astype(np.float64, copy=False)
	scaler_scale = np.where(scaler_scale < float(KDEADAPTIVE_SCALE_EPSILON), 1.0, scaler_scale)
	X_scaled = ((X_train - scaler_mean) / scaler_scale).astype(np.float64, copy=False)

	n_train, n_features = X_scaled.shape
	std_per_feature = np.std(X_scaled, axis=0, ddof=0).astype(np.float64, copy=False)
	std_mean = float(np.mean(std_per_feature)) if std_per_feature.size > 0 else 1.0
	h_global = float(std_mean * (float(n_train) ** (-1.0 / float(n_features + 4))))
	if not np.isfinite(h_global):
		h_global = float(KDEADAPTIVE_H_GLOBAL_MIN)
	h_global = max(float(h_global), float(KDEADAPTIVE_H_GLOBAL_MIN))

	pilot = KernelDensity(kernel="gaussian", bandwidth=h_global)
	pilot.fit(X_scaled)
	log_f_pilot = pilot.score_samples(X_scaled).astype(np.float64, copy=False)
	log_g = float(np.mean(log_f_pilot))
	lambda_local = np.exp(-float(alpha) * (log_f_pilot - log_g))

	h_local = h_global * lambda_local
	h_local_floor = max(h_global * float(h_clip_min), float(KDEADAPTIVE_H_GLOBAL_MIN))
	h_local = np.clip(
		h_local,
		h_local_floor,
		h_global * float(h_clip_max),
	).astype(np.float64, copy=False)
	return X_scaled.astype(np.float32, copy=False), h_local.astype(np.float32, copy=False), scaler_mean, scaler_scale, h_global


def _score_adaptive_kde(
	X_new_scaled: np.ndarray,
	X_train_scaled: np.ndarray,
	h_local: np.ndarray,
	chunk_size: int = KDEADAPTIVE_SCORE_CHUNK_SIZE,
) -> np.ndarray:
	if X_new_scaled.ndim != 2 or X_train_scaled.ndim != 2:
		raise ValueError("Entradas invalidas para _score_adaptive_kde")
	if X_new_scaled.shape[1] != X_train_scaled.shape[1]:
		raise ValueError("Dimensao de features incompatível entre score e treino")
	if X_train_scaled.shape[0] == 0:
		return np.zeros((X_new_scaled.shape[0],), dtype=np.float64)

	n_train = int(X_train_scaled.shape[0])
	n_features = int(X_train_scaled.shape[1])
	log_norm_const = -0.5 * float(n_features) * np.log(2.0 * np.pi)
	log_n = np.log(float(n_train))
	h_local_arr = np.asarray(h_local, dtype=np.float64).reshape(-1)
	if h_local_arr.shape[0] != n_train:
		raise ValueError("Tamanho de h_local incompatível com n_train")
	log_h = np.log(h_local_arr.reshape(1, -1))
	inv_h_sq = (1.0 / (h_local_arr * h_local_arr)).reshape(1, -1)

	# Limit memory pressure: avoid large temporary matrices that can freeze the system.
	bytes_per_float64 = 8
	target_working_bytes = 256 * 1024 * 1024
	chunk_cap_by_memory = max(1, target_working_bytes // max(n_train * bytes_per_float64 * 6, 1))
	chunk_step = max(1, min(int(chunk_size), int(chunk_cap_by_memory)))

	x_train_sq_norm = np.sum(X_train_scaled * X_train_scaled, axis=1, dtype=np.float64).reshape(1, -1)

	out = np.empty((X_new_scaled.shape[0],), dtype=np.float64)
	for start_idx in range(0, X_new_scaled.shape[0], chunk_step):
		end_idx = min(start_idx + chunk_step, X_new_scaled.shape[0])
		chunk = X_new_scaled[start_idx:end_idx, :].astype(np.float64, copy=False)
		chunk_sq_norm = np.sum(chunk * chunk, axis=1, dtype=np.float64).reshape(-1, 1)
		dot = chunk @ X_train_scaled.T
		sq_dist_base = chunk_sq_norm + x_train_sq_norm - (2.0 * dot)
		sq_dist_base = np.maximum(sq_dist_base, 0.0)
		sq_dist = sq_dist_base * inv_h_sq
		log_kernel = -0.5 * sq_dist + log_norm_const - float(n_features) * log_h
		log_contrib = log_kernel - log_n
		max_contrib = np.max(log_contrib, axis=1, keepdims=True)
		sum_exp = np.sum(np.exp(log_contrib - max_contrib), axis=1)
		out[start_idx:end_idx] = np.log(sum_exp) + max_contrib.ravel()
	return out


def _score_group(X_score_raw: np.ndarray, kde_entry: dict[str, Any]) -> float:
	mean = np.asarray(kde_entry["scaler_mean"], dtype=np.float64)
	scale = np.asarray(kde_entry["scaler_scale"], dtype=np.float64)
	X_train_scaled = np.asarray(kde_entry["X_train_scaled"], dtype=np.float64)
	h_local = np.asarray(kde_entry["h_local"], dtype=np.float64)
	X_score_scaled = (X_score_raw - mean) / scale
	log_density = _score_adaptive_kde(X_score_scaled, X_train_scaled, h_local)
	neg_log_density = -log_density
	finite = np.isfinite(neg_log_density)
	if not np.any(finite):
		return 0.0
	return float(np.mean(neg_log_density[finite]))


def _train_global_kde(train_full: pd.DataFrame, feature_names: list[str], global_cap: int, alpha: float, h_clip_min: float, h_clip_max: float, random_state: int) -> dict[str, Any]:
	X_raw, valid_mask = _extract_kde_features(train_full, feature_names)
	valid_idx = np.flatnonzero(valid_mask).astype(np.int64, copy=False)
	if valid_idx.size == 0:
		raise ValueError("Nao foi possivel treinar KDE global: nenhuma linha valida.")

	sampled_idx = _sample_group_indices(
		valid_idx,
		data_lancto_series=train_full["data_lancto"],
		sign_series=train_full["sign"],
		cap=int(global_cap),
		random_state=int(random_state),
	)
	X_sample = X_raw[sampled_idx, :]
	X_scaled, h_local, scaler_mean, scaler_scale, h_global = _fit_kde_account(
		X_sample,
		alpha=float(alpha),
		h_clip_min=float(h_clip_min),
		h_clip_max=float(h_clip_max),
	)
	return {
		"X_train_scaled": X_scaled,
		"h_local": h_local,
		"scaler_mean": scaler_mean,
		"scaler_scale": scaler_scale,
		"n_train": int(X_sample.shape[0]),
		"h_global": float(h_global),
	}


def _train_kde_models(train_full: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
	kde_models: dict[str, dict[str, Any]] = {}
	n_train_values: list[int] = []
	train_groups_fallback = 0
	work = train_full.reset_index(drop=True)
	X_all_raw, valid_all = _extract_kde_features(work, KDE_FEATURE_COLUMNS)

	for (no_conta_5d, area_depto), grp in work.groupby(["no_conta_5d", "area_depto"], sort=False):
		grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
		grp_valid_mask = valid_all[grp_idx]
		grp_valid_idx = grp_idx[grp_valid_mask]
		if grp_valid_idx.size < int(KDEADAPTIVE_MIN_LANCAMENTOS):
			train_groups_fallback += 1
			continue

		sampled_idx = _sample_group_indices(
			grp_valid_idx,
			data_lancto_series=work["data_lancto"],
			sign_series=work["sign"],
			cap=int(KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT),
			random_state=int(KDEADAPTIVE_RANDOM_STATE),
		)
		X_sample = X_all_raw[sampled_idx, :]

		X_scaled, h_local, scaler_mean, scaler_scale, h_global = _fit_kde_account(
			X_sample,
			alpha=float(KDEADAPTIVE_ALPHA),
			h_clip_min=float(KDEADAPTIVE_H_CLIP_MIN),
			h_clip_max=float(KDEADAPTIVE_H_CLIP_MAX),
		)
		key = f"{str(no_conta_5d)}|{str(area_depto)}"
		kde_models[key] = {
			"X_train_scaled": X_scaled,
			"h_local": h_local,
			"scaler_mean": scaler_mean,
			"scaler_scale": scaler_scale,
			"n_train": int(X_sample.shape[0]),
			"h_global": float(h_global),
		}
		n_train_values.append(int(X_sample.shape[0]))

	global_kde = _train_global_kde(
		train_full,
		feature_names=KDE_FEATURE_COLUMNS,
		global_cap=int(KDEADAPTIVE_GLOBAL_TRAIN_CAP),
		alpha=float(KDEADAPTIVE_ALPHA),
		h_clip_min=float(KDEADAPTIVE_H_CLIP_MIN),
		h_clip_max=float(KDEADAPTIVE_H_CLIP_MAX),
		random_state=int(KDEADAPTIVE_RANDOM_STATE),
	)

	stats = {
		"kde_models_trained": int(len(kde_models)),
		"train_groups_fallback": int(train_groups_fallback),
		"n_train_distribution": _compute_n_train_distribution(np.asarray(n_train_values, dtype=np.float64)),
	}
	return kde_models, global_kde, stats


def _stream_group_scores(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Itera sobre grupos e retorna (score_raw, is_fallback, n_train) sem materializar DataFrame de saida."""
	score_raw_list: list[float] = []
	is_fallback_list: list[bool] = []
	n_train_list: list[int] = []
	work = df.reset_index(drop=True)
	X_all_raw, valid_all = _extract_kde_features(work, KDE_FEATURE_COLUMNS)
	for _grp_counter, ((no_conta_5d, area_depto), grp) in enumerate(
		work.groupby(["no_conta_5d", "area_depto"], sort=False)
	):
		if _grp_counter > 0 and _grp_counter % _GC_COLLECT_INTERVAL == 0:
			gc.collect()
		grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
		X_grp_raw = X_all_raw[grp_idx, :]
		grp_valid_mask = valid_all[grp_idx]
		X_score = X_grp_raw[grp_valid_mask, :] if np.any(grp_valid_mask) else X_grp_raw
		key = f"{str(no_conta_5d)}|{str(area_depto)}"
		is_fallback = key not in kde_models
		kde_entry = kde_models.get(key, global_kde)
		n_train = int(kde_entry.get("n_train", 0)) if isinstance(kde_entry, dict) else 0
		raw_score = _score_group(X_score, kde_entry)
		score_raw_list.append(float(raw_score))
		is_fallback_list.append(bool(is_fallback))
		n_train_list.append(int(n_train))
	return (
		np.array(score_raw_list, dtype=np.float64),
		np.array(is_fallback_list, dtype=bool),
		np.array(n_train_list, dtype=np.int64),
	)


def _build_score_groups(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any] | None = None,
) -> pd.DataFrame:
	rows: list[dict[str, Any]] = []
	work = df.reset_index(drop=True)
	X_all_raw, valid_all = _extract_kde_features(work, KDE_FEATURE_COLUMNS)
	for _grp_counter, ((no_conta_5d, area_depto), grp) in enumerate(
		work.groupby(["no_conta_5d", "area_depto"], sort=False)
	):
		if _grp_counter > 0 and _grp_counter % _GC_COLLECT_INTERVAL == 0:
			gc.collect()
		grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
		X_grp_raw = X_all_raw[grp_idx, :]
		grp_valid_mask = valid_all[grp_idx]
		X_score = X_grp_raw[grp_valid_mask, :] if np.any(grp_valid_mask) else X_grp_raw

		key = f"{str(no_conta_5d)}|{str(area_depto)}"
		is_new_account = bool(key not in kde_models)
		is_fallback = is_new_account
		kde_entry = kde_models.get(key, global_kde)
		n_train = int(kde_entry.get("n_train", 0)) if isinstance(kde_entry, dict) else 0
		size_bucket = _size_bucket_for_n_train(n_train, thresholds_by_size)
		raw_score = _score_group(X_score, kde_entry)
		if is_fallback:
			threshold_used = float(threshold_global)
		else:
			threshold_used = float(_threshold_for_size_bucket(size_bucket, threshold, thresholds_by_size))
		atipico_degree = float(raw_score / max(threshold_used, 1e-12))
		atipico = int(atipico_degree > 1.0)
		rows.append(
			{
				"no_conta_5d": str(no_conta_5d),
				"area_depto": str(area_depto),
				"atipico": atipico,
				"atipico_degree": atipico_degree,
				"score_raw": float(raw_score),
				"n_train": int(n_train),
				"size_bucket": str(size_bucket),
				"threshold_used": float(threshold_used),
				"is_fallback": bool(is_fallback),
				"is_new_account": bool(is_new_account),
			}
		)
	return pd.DataFrame(rows, columns=SCORE_GROUP_COLUMNS)


def _size_bucket_for_n_train(n_train: int, thresholds_by_size: dict[str, Any] | None) -> str:
	if not isinstance(thresholds_by_size, dict) or not bool(thresholds_by_size.get("enabled", False)):
		return SIZE_BUCKET_MEDIUM

	cuts = thresholds_by_size.get("cuts", {})
	if not isinstance(cuts, dict):
		return SIZE_BUCKET_MEDIUM

	small_max = int(cuts.get("small_max", 0) or 0)
	medium_max = int(cuts.get("medium_max", 0) or 0)
	if n_train <= small_max:
		return SIZE_BUCKET_SMALL
	if n_train <= medium_max:
		return SIZE_BUCKET_MEDIUM
	return SIZE_BUCKET_LARGE


def _threshold_for_size_bucket(size_bucket: str, threshold_default: float, thresholds_by_size: dict[str, Any] | None) -> float:
	if not isinstance(thresholds_by_size, dict) or not bool(thresholds_by_size.get("enabled", False)):
		return float(threshold_default)

	thresholds = thresholds_by_size.get("thresholds", {})
	if not isinstance(thresholds, dict):
		return float(threshold_default)

	try:
		raw_value = thresholds.get(size_bucket)
		if raw_value is None:
			return float(threshold_default)
		value = float(raw_value)
		if np.isfinite(value) and value > 0.0:
			return value
	except (TypeError, ValueError):
		pass
	return float(threshold_default)


def _compute_thresholds_by_size_from_arrays(
	score_raw_arr: np.ndarray,
	is_fallback_arr: np.ndarray,
	n_train_arr: np.ndarray,
	contamination: float,
) -> dict[str, Any]:
	"""Versao sem DataFrame de _compute_thresholds_by_size para uso na etapa de threshold."""
	indiv_mask = ~is_fallback_arr
	scores_indiv = score_raw_arr[indiv_mask].astype(np.float64, copy=False)
	n_train_indiv = n_train_arr[indiv_mask].astype(np.int64, copy=False)
	valid_mask = np.isfinite(scores_indiv)
	scores_indiv = scores_indiv[valid_mask]
	n_train_indiv = n_train_indiv[valid_mask]

	if scores_indiv.size == 0:
		return {
			"enabled": False,
			"reason": "no_individual_groups",
			"cuts": {"small_max": 0, "medium_max": 0},
			"thresholds": {},
			"counts": {},
		}

	q1 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q1), 0.05), 0.90)
	q2 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q2), q1 + 0.01), 0.99)
	small_max = int(np.quantile(n_train_indiv.astype(np.float64), q1))
	medium_max = int(np.quantile(n_train_indiv.astype(np.float64), q2))

	size_bucket = np.full(scores_indiv.shape, SIZE_BUCKET_LARGE, dtype=object)
	size_bucket[n_train_indiv <= small_max] = SIZE_BUCKET_SMALL
	size_bucket[(n_train_indiv > small_max) & (n_train_indiv <= medium_max)] = SIZE_BUCKET_MEDIUM

	thresholds: dict[str, float] = {}
	counts: dict[str, int] = {}
	base_threshold = _quantile_threshold(scores_indiv, contamination)
	for bucket in SIZE_BUCKETS:
		arr = scores_indiv[size_bucket == bucket]
		counts[bucket] = int(arr.size)
		if arr.size >= SIZE_BUCKET_MIN_GROUPS:
			thresholds[bucket] = float(_quantile_threshold(arr, contamination))
		else:
			thresholds[bucket] = float(base_threshold)

	return {
		"enabled": bool(KDEADAPTIVE_SIZE_BUCKETS_ENABLED),
		"reason": "quantile_by_n_train_bucket",
		"quantiles": {"q1": float(q1), "q2": float(q2)},
		"min_groups_per_bucket": int(SIZE_BUCKET_MIN_GROUPS),
		"cuts": {"small_max": int(small_max), "medium_max": int(medium_max)},
		"thresholds": thresholds,
		"counts": counts,
	}


def _compute_thresholds_by_size(train_groups_scored: pd.DataFrame, contamination: float) -> dict[str, Any]:
	work = train_groups_scored.loc[~train_groups_scored["is_fallback"], ["score_raw", "n_train"]].copy()
	work["score_raw"] = pd.to_numeric(work["score_raw"], errors="coerce")
	work["n_train"] = pd.to_numeric(work["n_train"], errors="coerce").fillna(0).astype(int)
	work = work.dropna(subset=["score_raw"])

	if work.empty:
		return {
			"enabled": False,
			"reason": "no_individual_groups",
			"cuts": {"small_max": 0, "medium_max": 0},
			"thresholds": {},
			"counts": {},
		}

	q1 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q1), 0.05), 0.90)
	q2 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q2), q1 + 0.01), 0.99)
	small_max = int(np.quantile(work["n_train"].to_numpy(dtype=np.float64), q1))
	medium_max = int(np.quantile(work["n_train"].to_numpy(dtype=np.float64), q2))
	work["size_bucket"] = SIZE_BUCKET_LARGE
	work.loc[work["n_train"] <= small_max, "size_bucket"] = SIZE_BUCKET_SMALL
	work.loc[(work["n_train"] > small_max) & (work["n_train"] <= medium_max), "size_bucket"] = SIZE_BUCKET_MEDIUM

	thresholds: dict[str, float] = {}
	counts: dict[str, int] = {}
	for bucket in SIZE_BUCKETS:
		arr = work.loc[work["size_bucket"] == bucket, "score_raw"].to_numpy(dtype=np.float64, copy=False)
		arr = arr[np.isfinite(arr)]
		counts[bucket] = int(arr.size)

	base_threshold = _quantile_threshold(work["score_raw"].to_numpy(dtype=np.float64, copy=False), contamination)
	for bucket in SIZE_BUCKETS:
		arr = work.loc[work["size_bucket"] == bucket, "score_raw"].to_numpy(dtype=np.float64, copy=False)
		arr = arr[np.isfinite(arr)]
		if arr.size >= SIZE_BUCKET_MIN_GROUPS:
			thresholds[bucket] = float(_quantile_threshold(arr, contamination))
		else:
			thresholds[bucket] = float(base_threshold)

	return {
		"enabled": bool(KDEADAPTIVE_SIZE_BUCKETS_ENABLED),
		"reason": "quantile_by_n_train_bucket",
		"quantiles": {"q1": float(q1), "q2": float(q2)},
		"min_groups_per_bucket": int(SIZE_BUCKET_MIN_GROUPS),
		"cuts": {"small_max": int(small_max), "medium_max": int(medium_max)},
		"thresholds": thresholds,
		"counts": counts,
	}


def _compute_n_train_distribution(values: np.ndarray) -> dict[str, float]:
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return {"p25": 0.0, "p50": 0.0, "p75": 0.0, "max": 0.0}
	p25, p50, p75 = np.percentile(arr, [25, 50, 75])
	return {"p25": float(p25), "p50": float(p50), "p75": float(p75), "max": float(arr.max())}


def _quantile_threshold(values: np.ndarray, contamination: float) -> float:
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return 0.0
	q = min(max(1.0 - float(contamination), 0.0), 1.0)
	return float(np.quantile(arr, q=q))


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
	base_col = "mont_mi_w" if "mont_mi_w" in train_full.columns else "mont_mi"
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _collect_training_metadata(train_full: pd.DataFrame) -> dict[str, Any]:
	"""Estatisticas do treino que o score-only precisa; persistidas no payload e no meta."""
	if "data_lancto" in train_full.columns:
		train_dates = pd.to_datetime(train_full["data_lancto"], errors="coerce")
		train_start = train_dates.min()
		train_end = train_dates.max()
	else:
		train_start = pd.NaT
		train_end = pd.NaT
	global_avg, global_median = _build_global_reference_stats(train_full)
	return {
		"training_rows_total": int(len(train_full)),
		"training_period_start": None if pd.isna(train_start) else train_start.strftime("%Y-%m-%d"),
		"training_period_end": None if pd.isna(train_end) else train_end.strftime("%Y-%m-%d"),
		"global_avg": float(global_avg),
		"global_median": float(global_median),
		"reference_base_column": "mont_mi_w" if "mont_mi_w" in train_full.columns else "mont_mi",
	}


def _persist_model(
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	feature_names: list[str],
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any],
	threshold_test_calibrated: float,
	threshold_delta_abs: float,
	threshold_delta_rel: float,
	threshold_stability_warning: bool,
	n_kde_models_trained: int,
	n_kde_models_fallback: int,
	score_groups_individual: int,
	n_train_distribution: dict[str, float],
	score_groups: int,
	score_groups_fallback: int,
	score_rows: int,
	score_rows_after_merge: int,
	anomaly_rows: int,
	anomaly_groups: int,
	train_rows_total: int,
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
	training_meta: dict[str, Any],
) -> None:
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	joblib.dump(
		{
			"kde_models": kde_models,
			"global_kde": global_kde,
			"feature_names": feature_names,
			"threshold": threshold,
			"threshold_global": threshold_global,
			"thresholds_by_size": thresholds_by_size,
			"threshold_degree": float(threshold),
			"score_only_schema_version": 1,
			"global_avg": float(training_meta["global_avg"]),
			"global_median": float(training_meta["global_median"]),
			"reference_base_column": str(training_meta["reference_base_column"]),
		},
		MODEL_PATH,
		compress="lz4",  # type: ignore[arg-type]
	)

	meta = {
		"model_type": "KDEAdaptive",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
			"score": str(SCORE_PATH),
			"dict_iqr": str(DICT_IQR_PATH),
		},
		"output_files": {
			"model": str(MODEL_PATH),
			"meta": str(MODEL_META_PATH),
			"csv": str(OUTPUT_CSV_PATH),
			"parquet": str(OUTPUT_PARQUET_PATH),
		},
		"parameters": {
			"contamination": KDEADAPTIVE_CONTAMINATION,
			"min_lancamentos": KDEADAPTIVE_MIN_LANCAMENTOS,
			"train_cap_per_account": KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT,
			"global_train_cap": KDEADAPTIVE_GLOBAL_TRAIN_CAP,
			"alpha": KDEADAPTIVE_ALPHA,
			"h_clip_min": KDEADAPTIVE_H_CLIP_MIN,
			"h_clip_max": KDEADAPTIVE_H_CLIP_MAX,
			"h_global_min": KDEADAPTIVE_H_GLOBAL_MIN,
			"size_buckets_enabled": KDEADAPTIVE_SIZE_BUCKETS_ENABLED,
			"size_bucket_q1": KDEADAPTIVE_SIZE_BUCKET_Q1,
			"size_bucket_q2": KDEADAPTIVE_SIZE_BUCKET_Q2,
			"size_bucket_min_groups": KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
		},
		"feature_names": feature_names,
		"n_kde_models_trained": int(n_kde_models_trained),
		"n_kde_models_fallback": int(n_kde_models_fallback),
		"score_groups_individual": int(score_groups_individual),
		"n_train_distribution": n_train_distribution,
		"threshold": float(threshold),
		"threshold_global": float(threshold_global),
		"thresholds_by_size": thresholds_by_size,
		"threshold_degree": float(threshold),
		"threshold_test_calibrated": float(threshold_test_calibrated),
		"threshold_delta_abs": float(threshold_delta_abs),
		"threshold_delta_rel": float(threshold_delta_rel),
		"threshold_stability_warning": bool(threshold_stability_warning),
		"score_groups": int(score_groups),
		"score_groups_fallback": int(score_groups_fallback),
		"score_rows": int(score_rows),
		"score_rows_after_merge": int(score_rows_after_merge),
		"anomaly_rows": int(anomaly_rows),
		"anomaly_groups": int(anomaly_groups),
		"train_rows_total": int(train_rows_total),
		"drift_stats_all": drift_stats_all,
		"drift_stats_anomalies": drift_stats_anomalies,
		"score_only_schema_version": 1,
		"global_avg": float(training_meta["global_avg"]),
		"global_median": float(training_meta["global_median"]),
		"reference_base_column": str(training_meta["reference_base_column"]),
		"training_period": {
			"start": training_meta.get("training_period_start"),
			"end": training_meta.get("training_period_end"),
		},
		"scoring_granularity": "por_conta_depto_score_completo",
		"score_definition": "mean(-log_density_adaptativa) / threshold_por_faixa_n_train",
		"bandwidth_strategy": "pilot_kde_scott + local_bandwidth_alpha_0.5",
		"normalization": "StandardScaler por conta+depto, scale=1 para variance=0",
		"freq_postprocessing": "nao_aplicavel_kde_nao_usa_predicao_de_frequencias",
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
	for col in ["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"]:
		if col in csv_df.columns:
			csv_df[col] = _format_brl_series(csv_df[col])
	if "atipico" in csv_df.columns:
		csv_df["atipico"] = pd.to_numeric(csv_df["atipico"], errors="coerce").fillna(0).astype(np.int8)
	if "is_new_account" in csv_df.columns:
		csv_df["is_new_account"] = csv_df["is_new_account"].astype(np.int8)
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_series(series: pd.Series) -> pd.Series:
	arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	out = np.full(arr.shape, "", dtype=object)
	finite_mask = np.isfinite(arr)
	if not np.any(finite_mask):
		return pd.Series(out, index=series.index, dtype=object)

	vals = arr[finite_mask]
	scaled = np.rint(np.abs(vals) * 100.0).astype(np.int64)
	int_part = scaled // 100
	dec_part = scaled % 100

	int_str = pd.Series(int_part, dtype="int64").astype(str).str.replace(r"(?<=\d)(?=(\d{3})+$)", ".", regex=True)
	dec_str = pd.Series(dec_part, dtype="int64").astype(str).str.zfill(2)
	sign_str = pd.Series(np.where((vals < 0.0) & (scaled != 0), "-", ""), dtype=object)
	formatted = (sign_str + int_str + "," + dec_str).to_numpy(dtype=object, copy=False)

	out[np.flatnonzero(finite_mask)] = formatted
	return pd.Series(out, index=series.index, dtype=object)


def _format_brl_number(value: Any) -> str:
	if pd.isna(value):
		return ""
	num = float(value)
	us = f"{num:,.2f}"
	return us.replace(",", "_").replace(".", ",").replace("_", ".")


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description='Pipeline KDEAdaptive: treino + score (padrao) ou apenas score com --score-only.')
	parser.add_argument("--score-only", action="store_true", help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.")
	args = parser.parse_args()
	main(score_only=args.score_only)
