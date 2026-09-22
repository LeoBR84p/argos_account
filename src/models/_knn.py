from __future__ import annotations

from contextlib import nullcontext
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
from pyod.models.knn import KNN
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
	AUTO_TOKEN,
	FEATURE_ABS_CLIP,
	HOLDOUT_DIAGNOSTICS,
	KNN_ALGORITHM,
	KNN_CONTAMINATION,
	KNN_LEAF_SIZE,
	KNN_METHOD,
	KNN_N_JOBS,
	KNN_N_NEIGHBORS,
	KNN_RANDOM_STATE,
	KNN_SCORE_BATCH_SIZE,
	KNN_THRESHOLD_STABILITY_ALERT,
	KNN_TRAINING_ROWS_CAP,
	OOV_TOKEN,
	TEST_HOLDOUT_MONTHS,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
	DICT_ACCOUNT_IK_PATH,
	DICT_IQR_PATH,
	DICT_UNIT_IK_PATH,
	KNN_META_PATH,
	KNN_MODEL_PATH,
	KNN_OUTPUT_CSV_PATH,
	KNN_OUTPUT_PARQUET_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = KNN_MODEL_PATH
MODEL_META_PATH = KNN_META_PATH
OUTPUT_CSV_PATH = KNN_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = KNN_OUTPUT_PARQUET_PATH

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
		]
	)
)
_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})
HOLDOUT_METHOD = "modelo auxiliar ajustado so no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses"


def main(score_only: bool = False) -> None:
	if score_only:
		score_pipeline()
	else:
		train_pipeline()


def train_pipeline() -> None:
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
	total_steps = 8

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"{step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	with tqdm(total=total_steps, desc="Pipeline kNN", unit="etapa") as pbar:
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
		account_dict = _load_embedding_dictionary(DICT_ACCOUNT_IK_PATH, "no_conta_5d")
		unit_dict = _load_embedding_dictionary(DICT_UNIT_IK_PATH, "area_depto")
		embedding_meta = {
			"account_dim": int(account_dict["embedding_dim"]),
			"unit_dim": int(unit_dict["embedding_dim"]),
			"account_categories": int(account_dict["total_categories"]),
			"unit_categories": int(unit_dict["total_categories"]),
		}
		_log_step(
			3,
			"carregar dicionarios de embedding ik",
			step_start,
			f"account_dim={embedding_meta['account_dim']}; unit_dim={embedding_meta['unit_dim']}",
		)
		pbar.update(1)

		step_start = datetime.now()
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		train_full = _prepare_reference_keys(train_full)
		score_df = _prepare_reference_keys(score_df)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		training_meta["training_rows_fit"] = int(len(train_fit_df))
		del train_full
		_log_step(
			4,
			"preparar base de treino",
			step_start,
			f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}",
		)
		pbar.update(1)

		# Antes do ajuste final: o auxiliar e descartado aqui, entao nunca ha dois modelos em memoria.
		step_start = datetime.now()
		if HOLDOUT_DIAGNOSTICS:
			holdout = _compute_holdout_diagnostics(
				_prepare_reference_keys(train_df),
				_prepare_reference_keys(test_df),
				account_dict,
				unit_dict,
			)
			holdout_result = _format_holdout_log(holdout)
		else:
			holdout = _holdout_diagnostics_block(enabled=False)
			holdout_result = "diagnosticos desativados (HOLDOUT_DIAGNOSTICS=False)"
		del train_df
		del test_df
		_log_step(5, "diagnosticos fora da amostra (knn auxiliar so no painel_train)", step_start, holdout_result)
		pbar.update(1)

		step_start = datetime.now()
		X_train, feature_names, embedding_sizes = _prepare_model_matrix(train_fit_df, account_dict, unit_dict)
		del train_fit_df
		model = _fit_knn(X_train)
		del X_train
		train_scores = np.asarray(model.decision_scores_, dtype=np.float64)
		threshold_train_model = float(getattr(model, "threshold_", 0.0))
		anomaly_rate_train = float((train_scores > threshold_train_model).mean()) if train_scores.size > 0 else 0.0
		_log_step(
			6,
			"treinar knn final (train+test)",
			step_start,
			(
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"anomaly_rate_train={anomaly_rate_train:.6f}; "
				f"n_neighbors={KNN_N_NEIGHBORS}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df = _predict_knn(
			model=model,
			score_df=score_df,
			account_dict=account_dict,
			unit_dict=unit_dict,
			threshold_train_model=threshold_train_model,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="knn",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_train_model": threshold_train_model,
				"contamination": float(KNN_CONTAMINATION),
				"anomaly_rate_train": anomaly_rate_train,
				"holdout_diagnostics_enabled": bool(holdout["enabled"]),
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
			7,
			"pontuar score",
			step_start,
			(
				f"atipicos={int(result_df['atipico'].sum())}; "
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"p95={all_stats['p95']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		anomaly_rows = int((result_df["atipico"] == 1).sum())
		result_df = result_df.loc[result_df["atipico"] == 1].copy()
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			training_meta["global_avg"],
			training_meta["global_median"],
		)
		result_df = result_df.loc[:, OUTPUT_COLUMNS].copy()
		_persist_model(
			model=model,
			feature_names=feature_names,
			embedding_sizes=embedding_sizes,
			embedding_meta=embedding_meta,
			training_meta=training_meta,
			threshold_train_model=threshold_train_model,
			anomaly_rate_train=anomaly_rate_train,
			holdout_diagnostics=holdout,
			score_rows=int(len(score_df)),
			anomaly_rows=anomaly_rows,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
		)
		_save_outputs(result_df)
		_log_step(8, "persistir modelo e saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


def score_pipeline() -> None:
	"""Pontua apenas painel_score com o artefato treinado; nao grava nada em model_artifacts/."""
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

	with tqdm(total=total_steps, desc="Pipeline kNN (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		payload, meta = _load_score_artifact()
		model = payload["model"]
		threshold_train_model = float(payload["threshold_degree"])
		_log_step(1, "carregar artefato", step_start, f"modelo={MODEL_PATH}; treinado_em={meta.get('created_at')}; threshold_train_model={threshold_train_model:.6f}")
		pbar.update(1)

		step_start = datetime.now()
		score_df = _load_score_panel()
		_validate_required_columns(score_df, "painel_score")
		score_df = _prepare_reference_keys(score_df)
		_log_step(2, "carregar e validar painel_score", step_start, f"score={len(score_df)}")
		pbar.update(1)

		step_start = datetime.now()
		account_dict = _load_embedding_dictionary(DICT_ACCOUNT_IK_PATH, "no_conta_5d")
		unit_dict = _load_embedding_dictionary(DICT_UNIT_IK_PATH, "area_depto")
		_validate_score_artifact(payload, score_df, account_dict, unit_dict)
		_log_step(3, "carregar dicionarios de embedding ik e validar artefato", step_start, f"features={len(payload['feature_names'])}")
		pbar.update(1)

		step_start = datetime.now()
		result_df = _predict_knn(
			model=model,
			score_df=score_df,
			account_dict=account_dict,
			unit_dict=unit_dict,
			threshold_train_model=threshold_train_model,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="knn",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_train_model": threshold_train_model,
				"contamination": float(KNN_CONTAMINATION),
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
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"p95={all_stats['p95']:.6f}; max={all_stats['max']:.6f}"
			),
		)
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
		)
		result_df = result_df.loc[:, OUTPUT_COLUMNS].copy()
		_log_step(5, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_save_outputs(result_df)
		_log_step(6, "persistir saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")
	print(f"Modo: score-only (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH, DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH), _read_panel(SCORE_PATH)


def _check_score_only_inputs() -> None:
	for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH, DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")


def _load_score_panel() -> pd.DataFrame:
	_check_score_only_inputs()
	return _read_panel(SCORE_PATH)


def _load_score_artifact() -> tuple[dict[str, Any], dict[str, Any]]:
	_check_score_only_inputs()
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)

	required_meta = ["global_avg", "global_median", "threshold_degree"]
	if int(meta.get("score_only_schema_version", 0)) < 1 or any(key not in meta for key in required_meta):
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente). "
			"Reexecute o treino: python src/models/_knn.py"
		)

	payload = joblib.load(MODEL_PATH)
	required_payload = ["model", "feature_names", "scalar_features", "embedding_sizes", "threshold_degree"]
	missing_payload = [key for key in required_payload if key not in payload]
	if missing_payload:
		raise RuntimeError(
			f"Artefato {MODEL_PATH} sem chaves obrigatorias para score-only: {missing_payload}. "
			"Reexecute o treino: python src/models/_knn.py"
		)
	return payload, meta


def _validate_score_artifact(
	payload: dict[str, Any],
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> None:
	if list(payload["scalar_features"]) != list(SCALAR_FEATURES):
		raise ValueError(
			f"scalar_features do artefato {list(payload['scalar_features'])} difere de SCALAR_FEATURES {SCALAR_FEATURES}. "
			"Reexecute o treino: python src/models/_knn.py"
		)
	_, feature_names, embedding_sizes = _prepare_model_matrix(score_df.head(1), account_dict, unit_dict)
	if not np.isfinite(float(payload["threshold_degree"])):
		raise ValueError(f"threshold_degree nao finito no artefato {MODEL_PATH}. Reexecute o treino: python src/models/_knn.py")
	if list(payload["feature_names"]) != feature_names:
		raise ValueError(
			f"feature_names do artefato ({len(payload['feature_names'])}) difere das features do painel_score ({len(feature_names)}). "
			"Reexecute o treino: python src/models/_knn.py"
		)
	if {k: int(v) for k, v in payload["embedding_sizes"].items()} != embedding_sizes:
		raise ValueError(
			f"embedding_sizes do artefato {payload['embedding_sizes']} difere dos dicionarios de embedding {embedding_sizes}. "
			"Reexecute o treino: python src/models/_knn.py"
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
		"tipo_doc_hot",
		"sin_data",
		"cos_data",
		"dias_ultimo",
		"e_primeiro",
		"log1p_var_median_3m",
	]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")
	if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")
	if "mont_mi" not in df.columns and "mont_mi_w" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi' ou 'mont_mi_w'")


def _normalize_category(value: Any, fill_auto: bool) -> str:
	if pd.isna(value):
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = str(value).strip()
	if not text:
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	return text


def _normalize_category_series(series: pd.Series, fill_auto: bool) -> pd.Series:
	"""Versao vetorizada de _normalize_category (mesma semantica: NaN/vazio -> AUTO ou OOV)."""
	fill_token = AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = series.astype("string").str.strip()
	empty_mask = text.isna() | (text == "")
	return text.mask(empty_mask, fill_token).astype(str)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = _normalize_category_series(df["area_depto"], fill_auto=True)
	base_col = _reference_base_column(df)
	if base_col not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
	df["mont_mi"] = pd.to_numeric(df[base_col], errors="coerce")
	df["sign"] = np.where(df["mont_mi"].ge(0) & df["mont_mi"].notna(), "positive", "negative")
	return df


def _reference_base_column(df: pd.DataFrame) -> str:
	"""Coluna base de mont_mi/sign e das estatisticas globais: mont_mi se existir, senao mont_mi_w."""
	return "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"


def _collect_training_metadata(train_full: pd.DataFrame) -> dict[str, Any]:
	train_start = pd.to_datetime(train_full["data_lancto"], errors="coerce").min()
	train_end = pd.to_datetime(train_full["data_lancto"], errors="coerce").max()
	global_avg, global_median = _build_global_reference_stats(train_full)
	reference_base_column = _reference_base_column(train_full)
	return {
		"training_rows_total": int(len(train_full)),
		"training_period_start": None if pd.isna(train_start) else train_start.strftime("%Y-%m-%d"),
		"training_period_end": None if pd.isna(train_end) else train_end.strftime("%Y-%m-%d"),
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": reference_base_column,
	}


def _downsample_training_frame(train_full: pd.DataFrame) -> pd.DataFrame:
	if KNN_TRAINING_ROWS_CAP <= 0 or len(train_full) <= KNN_TRAINING_ROWS_CAP:
		return train_full

	total_rows = len(train_full)
	if total_rows == 0:
		return train_full

	# Estrato calculado como Series (sem copiar o painel): periodo YYYY-MM + no_conta_1d.
	period_ym = pd.to_datetime(train_full["data_lancto"], errors="coerce").dt.to_period("M").astype(str)
	no_conta_1d = train_full["no_conta_5d"].astype(str).str[0]
	stratum = period_ym.fillna("unknown") + "|" + no_conta_1d.fillna("?")
	stratum.name = "stratum"

	by_stratum = train_full.groupby(stratum, sort=False).size().reset_index(name="n")
	target = int(KNN_TRAINING_ROWS_CAP)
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

	quota_map = dict(zip(by_stratum["stratum"].astype(str).tolist(), by_stratum["quota"].astype(int).tolist()))
	# Mesma amostragem de grp.sample(n, random_state) por estrato, sem materializar sub-DataFrames.
	parts: list[pd.DataFrame] = []
	for stratum_key, positions in train_full.groupby(stratum, sort=False).indices.items():
		n_take = int(quota_map.get(str(stratum_key), 0))
		if n_take <= 0:
			continue
		grp = train_full.iloc[positions]
		if n_take >= len(positions):
			parts.append(grp)
		else:
			parts.append(grp.sample(n=n_take, random_state=KNN_RANDOM_STATE))

	sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else train_full.iloc[0:0].copy()
	if len(sampled) > target:
		sampled = sampled.sample(n=target, random_state=KNN_RANDOM_STATE)
	return sampled.sort_index(kind="stable").reset_index(drop=True)


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _build_embedding_index(category_to_vector: dict[str, list[float]], embedding_dim: int) -> tuple[pd.Index, np.ndarray, int]:
	"""Tokens (pd.Index), matriz (n_cat, dim) float32 e posicao do OOV, para lookup vetorizado."""
	tokens = pd.Index([str(token) for token in category_to_vector.keys()], dtype=object)
	if OOV_TOKEN not in category_to_vector:
		raise KeyError(f"Token obrigatorio '{OOV_TOKEN}' ausente no dicionario de embedding.")
	fallback_oov = np.asarray(category_to_vector[OOV_TOKEN], dtype=np.float32)
	if fallback_oov.shape[0] != embedding_dim:
		raise ValueError(
			f"Dimensao de embedding invalida para token='{OOV_TOKEN}': esperado {embedding_dim}, recebido {fallback_oov.shape[0]}"
		)
	matrix = np.asarray([category_to_vector[token] for token in tokens], dtype=np.float32)
	if matrix.ndim != 2 or matrix.shape[1] != embedding_dim:
		raise ValueError(
			f"Dimensao de embedding invalida em mapeamento vetorizado: esperado {embedding_dim}, recebido {matrix.shape[-1] if matrix.ndim == 2 else 'irregular'}"
		)
	return tokens, matrix, int(tokens.get_loc(OOV_TOKEN))


def _embedding_lookup(embedding: dict[str, Any]) -> tuple[pd.Index, np.ndarray, int]:
	"""Recupera (tokens, matrix, oov_index) do dicionario carregado; constroi e cacheia se ausente."""
	if "tokens" not in embedding or "matrix" not in embedding:
		tokens, matrix, oov_index = _build_embedding_index(embedding["category_to_vector"], int(embedding["embedding_dim"]))
		embedding["tokens"] = tokens
		embedding["matrix"] = matrix
		embedding["oov_index"] = oov_index
	return embedding["tokens"], embedding["matrix"], int(embedding["oov_index"])


def _extract_embedding_matrix(
	series: pd.Series,
	embedding: dict[str, Any],
	fill_auto: bool,
	normalize: bool = True,
) -> np.ndarray:
	"""Lookup vetorizado: tokens.get_indexer + fancy indexing; nao mapeado -> vetor OOV.

	`normalize=False` assume que a serie ja passou por _normalize_category_series
	(caso de area_depto apos _prepare_reference_keys) e evita normalizar duas vezes.
	"""
	tokens, matrix, oov_index = _embedding_lookup(embedding)
	if normalize:
		keys = _normalize_category_series(series, fill_auto=fill_auto)
	else:
		keys = series.astype(str)
	positions = tokens.get_indexer(keys.to_numpy(dtype=object))
	positions[positions < 0] = oov_index
	return matrix[positions]


def _prepare_model_matrix(
	df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, int]]:
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	account_dim = int(account_dict["embedding_dim"])
	unit_dim = int(unit_dict["embedding_dim"])
	n_scalar = len(SCALAR_FEATURES)

	matrix = np.empty((len(df), n_scalar + account_dim + unit_dim), dtype=np.float32)
	matrix[:, 0] = _to_float32_feature(df[mont_z_col], fill_value=0.0)
	matrix[:, 1] = _to_float32_feature(df["tipo_doc_hot"], fill_value=0.0)
	matrix[:, 2] = _to_float32_feature(df["sin_data"], fill_value=0.0)
	matrix[:, 3] = _to_float32_feature(df["cos_data"], fill_value=0.0)
	matrix[:, 4] = _to_float32_feature(df["dias_ultimo"], fill_value=-1.0)
	matrix[:, 5] = _to_float32_feature(df["e_primeiro"], fill_value=0.0)
	matrix[:, 6] = _to_float32_feature(df["log1p_var_median_3m"], fill_value=0.0)

	# no_conta_5d: normaliza (strip/vazio -> OOV); area_depto ja vem normalizada de _prepare_reference_keys.
	matrix[:, n_scalar : n_scalar + account_dim] = _extract_embedding_matrix(df["no_conta_5d"], account_dict, fill_auto=False)
	matrix[:, n_scalar + account_dim :] = _extract_embedding_matrix(df["area_depto"], unit_dict, fill_auto=True, normalize=False)

	np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)

	feature_names = list(SCALAR_FEATURES)
	feature_names.extend([f"no_conta_5d_emb_{idx}" for idx in range(account_dim)])
	feature_names.extend([f"area_depto_emb_{idx}" for idx in range(unit_dim)])
	embedding_sizes = {"no_conta_5d": account_dim, "area_depto": unit_dim}
	return matrix, feature_names, embedding_sizes


def _thread_limits():
	"""Limita threads OpenMP/BLAS (ArgKmin do brute) a KNN_N_JOBS; sem limite quando <= 0."""
	n_threads = int(KNN_N_JOBS)
	return threadpool_limits(limits=n_threads) if n_threads > 0 else nullcontext()


def _fit_knn(X_train: np.ndarray) -> KNN:
	model = KNN(
		n_neighbors=int(KNN_N_NEIGHBORS),
		contamination=float(KNN_CONTAMINATION),
		method=str(KNN_METHOD),
		algorithm=str(KNN_ALGORITHM),
		n_jobs=int(KNN_N_JOBS),
		leaf_size=int(KNN_LEAF_SIZE),
	)
	with _thread_limits():
		model.fit(X_train)
	return model


def _decision_function_batched(model: Any, X: np.ndarray) -> np.ndarray:
	"""decision_function em lotes de KNN_SCORE_BATCH_SIZE (float64), validando o tamanho do retorno."""
	n_rows = int(X.shape[0])
	scores = np.empty(n_rows, dtype=np.float64)
	with _thread_limits():
		for start in tqdm(range(0, n_rows, KNN_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
			stop = min(start + KNN_SCORE_BATCH_SIZE, n_rows)
			chunk = np.asarray(model.decision_function(X[start:stop]), dtype=np.float64).reshape(-1)
			if chunk.shape[0] != stop - start:
				raise ValueError(f"decision_function devolveu {chunk.shape[0]} valores para lote de {stop - start} linhas.")
			scores[start:stop] = chunk
	return scores


def _predict_knn(
	*,
	model: Any,
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	threshold_train_model: float,
) -> pd.DataFrame:
	# Matriz montada uma vez e fatiada por lote; comparacao com o threshold em float64; colunas in place.
	X_score, _, _ = _prepare_model_matrix(score_df, account_dict, unit_dict)
	decision = _decision_function_batched(model, X_score)
	del X_score
	score_df["atipico"] = (decision > float(threshold_train_model)).astype(np.int8)
	score_df["atipico_degree"] = decision.astype(np.float32)
	return score_df


def _holdout_diagnostics_block(
	*,
	enabled: bool,
	threshold_train_only: float | None = None,
	threshold_test_calibrated: float | None = None,
	anomaly_rate_test: float | None = None,
	n_test: int | None = None,
) -> dict[str, Any]:
	"""Bloco holdout_diagnostics do meta; campos de diagnostico ficam None quando desativados ou indefinidos."""
	threshold_delta_abs: float | None = None
	threshold_delta_rel: float | None = None
	threshold_stability_warning: bool | None = None
	if threshold_train_only is not None and threshold_test_calibrated is not None:
		threshold_delta_abs = float(abs(float(threshold_train_only) - float(threshold_test_calibrated)))
		denominator = abs(float(threshold_train_only))
		threshold_delta_rel = float(threshold_delta_abs / denominator) if denominator > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(KNN_THRESHOLD_STABILITY_ALERT))
	return {
		"enabled": bool(enabled),
		"method": HOLDOUT_METHOD,
		"holdout_months": int(TEST_HOLDOUT_MONTHS),
		"threshold_train_only": None if threshold_train_only is None else float(threshold_train_only),
		"threshold_test_calibrated": None if threshold_test_calibrated is None else float(threshold_test_calibrated),
		"anomaly_rate_test": None if anomaly_rate_test is None else float(anomaly_rate_test),
		"contamination": float(KNN_CONTAMINATION),
		"threshold_delta_abs": threshold_delta_abs,
		"threshold_delta_rel": threshold_delta_rel,
		"threshold_stability_warning": threshold_stability_warning,
		"n_test": None if n_test is None else int(n_test),
	}


def _format_holdout_log(holdout: dict[str, Any]) -> str:
	parts = []
	for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_rel"]:
		value = holdout.get(key)
		parts.append(f"{key}={'None' if value is None else f'{float(value):.6f}'}")
	parts.append(f"threshold_stability_warning={holdout.get('threshold_stability_warning')}")
	parts.append(f"n_test={holdout.get('n_test')}")
	return "; ".join(parts)


def _evaluate_holdout_panel(
	model: Any,
	test_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	threshold_reference: float,
) -> tuple[float | None, int, float | None]:
	"""Graus do painel_test pelo modelo auxiliar (mesma funcao de score do modulo).

	Retorna (quantil 1-contamination dos graus, n de graus finitos, fracao com grau > threshold_reference).
	"""
	if len(test_df) == 0:
		return None, 0, None
	scored = _predict_knn(
		model=model,
		score_df=test_df,
		account_dict=account_dict,
		unit_dict=unit_dict,
		threshold_train_model=float(threshold_reference),
	)
	degrees = pd.to_numeric(scored["atipico_degree"], errors="coerce").to_numpy(dtype=np.float64)
	finite = np.isfinite(degrees)
	n_test = int(finite.sum())
	if n_test == 0:
		return None, 0, None
	quantile = min(max(1.0 - float(KNN_CONTAMINATION), 0.0), 1.0)
	threshold_test_calibrated = float(np.quantile(degrees[finite], q=quantile))
	flags = pd.to_numeric(scored["atipico"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
	anomaly_rate_test = float((flags[finite] == 1).mean())
	return threshold_test_calibrated, n_test, anomaly_rate_test


def _compute_holdout_diagnostics(
	train_df: pd.DataFrame,
	test_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> dict[str, Any]:
	"""Ajusta um kNN auxiliar SO no painel_train (mesmos parametros, cap e preparo) e mede o painel_test fora da amostra.

	O auxiliar e descartado ao final; o modelo final (train+test) e o threshold de decisao nao dependem dele.
	"""
	aux_fit_df = _downsample_training_frame(train_df)
	X_aux, _, _ = _prepare_model_matrix(aux_fit_df, account_dict, unit_dict)
	del aux_fit_df
	aux_model = _fit_knn(X_aux)
	del X_aux
	threshold_train_only = float(getattr(aux_model, "threshold_", 0.0))
	threshold_test_calibrated, n_test, anomaly_rate_test = _evaluate_holdout_panel(
		aux_model, test_df, account_dict, unit_dict, threshold_train_only
	)
	del aux_model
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
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)
	if "category_to_vector" not in payload:
		raise KeyError(f"Formato de dicionario invalido em {path}: esperado 'category_to_vector'.")

	category_to_vector_raw = payload["category_to_vector"]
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

	tokens, matrix, oov_index = _build_embedding_index(category_to_vector, embedding_dim)
	return {
		"field": field_name,
		"embedding_dim": embedding_dim,
		"total_categories": len(category_to_vector),
		"category_to_vector": category_to_vector,
		"tokens": tokens,
		"matrix": matrix,
		"oov_index": oov_index,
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

	dict_pair_df = dict_pair_df[required_pair].copy()
	dict_1d_df = dict_1d_df[required_1d].copy()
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
	# Mesma coluna que _prepare_reference_keys usa para mont_mi/sign: fallback global na escala da saida.
	base_col = _reference_base_column(train_full)
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	*,
	model: Any,
	feature_names: list[str],
	embedding_sizes: dict[str, int],
	embedding_meta: dict[str, int],
	training_meta: dict[str, Any],
	threshold_train_model: float,
	anomaly_rate_train: float,
	holdout_diagnostics: dict[str, Any],
	score_rows: int,
	anomaly_rows: int,
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
) -> None:
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	threshold_degree = float(model.threshold_)
	global_avg = float(training_meta["global_avg"])
	global_median = float(training_meta["global_median"])
	reference_base_column = str(training_meta["reference_base_column"])
	for name, value in (
		("threshold_degree", threshold_degree),
		("threshold_train_model", threshold_train_model),
		("global_avg", global_avg),
		("global_median", global_median),
		*[
			(f"holdout_diagnostics.{key}", holdout_diagnostics.get(key))
			for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]
			if holdout_diagnostics.get(key) is not None
		],
	):
		if not np.isfinite(float(value)):
			raise ValueError(f"Valor nao finito em {name}={value}; artefato nao persistido.")
	payload = {
		"model": model,
		"score_only_schema_version": 1,
		"threshold_degree": threshold_degree,
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": reference_base_column,
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"category_features": CATEGORY_FEATURES,
		"embedding_sizes": embedding_sizes,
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
	joblib.dump(payload, MODEL_PATH, compress=("lz4", 3))  # type: ignore[arg-type]

	meta = {
		"model_type": "kNN",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"score_only_schema_version": 1,
		"threshold_degree": threshold_degree,
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": reference_base_column,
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
			"n_neighbors": int(KNN_N_NEIGHBORS),
			"contamination": float(KNN_CONTAMINATION),
			"method": str(KNN_METHOD),
			"algorithm": str(KNN_ALGORITHM),
			"n_jobs": int(KNN_N_JOBS),
			"leaf_size": int(KNN_LEAF_SIZE),
			"score_batch_size": int(KNN_SCORE_BATCH_SIZE),
			"training_rows_cap": int(KNN_TRAINING_ROWS_CAP),
			"random_state": int(KNN_RANDOM_STATE),
		},
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"embedding_sizes": embedding_sizes,
		"embedding_source": {
			"account_dim": embedding_meta["account_dim"],
			"unit_dim": embedding_meta["unit_dim"],
			"account_categories": embedding_meta["account_categories"],
			"unit_categories": embedding_meta["unit_categories"],
		},
		"threshold_train_model": float(threshold_train_model),
		"anomaly_rate_train": float(anomaly_rate_train),
		"holdout_diagnostics": dict(holdout_diagnostics),
		# Chaves top-level mantidas por compatibilidade (mesmos valores de holdout_diagnostics; None se desativado).
		"threshold_test_calibrated": holdout_diagnostics.get("threshold_test_calibrated"),
		"n_test_calibrated": holdout_diagnostics.get("n_test"),
		"anomaly_rate_test": holdout_diagnostics.get("anomaly_rate_test"),
		"threshold_delta_abs": holdout_diagnostics.get("threshold_delta_abs"),
		"threshold_delta_rel": holdout_diagnostics.get("threshold_delta_rel"),
		"threshold_stability_warning": holdout_diagnostics.get("threshold_stability_warning"),
		"threshold_test_note": (
			"threshold_test_calibrated = quantil 1-contamination dos graus do painel_test pelo kNN auxiliar ajustado so "
			"no painel_train (fora da amostra); a decisao usa threshold_degree do modelo final (train+test)"
		),
		"training_rows": int(training_meta["training_rows_total"]),
		"training_rows_fit": int(training_meta["training_rows_fit"]),
		"training_period": {
			"start": training_meta.get("training_period_start"),
			"end": training_meta.get("training_period_end"),
		},
		"score_rows": int(score_rows),
		"anomaly_rows": int(anomaly_rows),
		"drift_stats_all": drift_stats_all,
		"drift_stats_anomalies": drift_stats_anomalies,
		"score_definition": "atipico_degree = decision_function(x); maior = mais anomalo; sem negar",
		"signal_note": "MAIOR = MAIS ANOMALO - mesmo sinal do LOF, oposto ao IF e EIF",
		"embedding_dicts_required": ["dict_account_ik.json", "dict_unit_ik.json"],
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


def _format_brl_series(series: pd.Series) -> pd.Series:
	"""Formata numeros no padrao brasileiro (1.234,56) de forma vetorizada; NaN -> ''."""
	# Serie vazia ou sem valores numericos: o acessor .str falharia em dtype nao-string.
	if not pd.to_numeric(series, errors="coerce").notna().any():
		return pd.Series("", index=series.index, dtype=object)
	values = pd.to_numeric(series, errors="coerce").astype(np.float64)
	formatted = pd.Series("", index=series.index, dtype=object)
	valid = values.notna()
	formatted[valid] = values[valid].map("{:,.2f}".format).str.translate(_BRL_TRANSLATION)
	return formatted


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Pipeline kNN: treino + score (padrao) ou apenas score com artefato existente.")
	parser.add_argument(
		"--score-only",
		action="store_true",
		help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only)
