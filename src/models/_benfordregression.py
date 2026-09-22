from __future__ import annotations

from datetime import datetime
from decimal import Decimal, InvalidOperation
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from tqdm import tqdm

from config import (
	BENFORDREGRESSION_CONTAMINATION,
	BENFORDREGRESSION_MIN_LANCAMENTOS,
	BENFORDREGRESSION_RANDOM_STATE,
	BENFORDREGRESSION_RF_MAX_DEPTH,
	BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF,
	BENFORDREGRESSION_RF_N_ESTIMATORS,
	BENFORDREGRESSION_RIDGE_ALPHA,
	BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT,
	N_JOBS,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
	BENFORDREGRESSION_META_PATH,
	BENFORDREGRESSION_MODEL_PATH,
	BENFORDREGRESSION_OUTPUT_CSV_PATH,
	BENFORDREGRESSION_OUTPUT_PARQUET_PATH,
	DICT_IQR_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = BENFORDREGRESSION_MODEL_PATH
MODEL_META_PATH = BENFORDREGRESSION_META_PATH
OUTPUT_CSV_PATH = BENFORDREGRESSION_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = BENFORDREGRESSION_OUTPUT_PARQUET_PATH

OOV_ENCODER_VALUE = -1
UNIFORM_1D = np.full(9, 1.0 / 9.0, dtype=np.float64)
UNIFORM_2D = np.full(10, 1.0 / 10.0, dtype=np.float64)
BENFORD_UNIVERSAL_1D = np.array([np.log10(1.0 + (1.0 / float(d))) for d in range(1, 10)], dtype=np.float64)
BENFORD_UNIVERSAL_2D = np.array(
	[
		sum(np.log10(1.0 + (1.0 / float((10 * d1) + d2))) for d1 in range(1, 10))
		for d2 in range(0, 10)
	],
	dtype=np.float64,
)

# Features numericas base; area_depto e no_conta_1d entram como one-hot (categorias fixadas no treino,
# ver _build_feature_names). O nome FEATURE_NAMES e mantido para compatibilidade.
BASE_FEATURE_NAMES = [
	"log_n_lancamentos",
	"pct_tipo_doc_auto",
	"media_mont_mi_z",
	"sin_mes",
	"cos_mes",
	"n_periodos_historico",
]
FEATURE_NAMES = BASE_FEATURE_NAMES
_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})

KEY_COLUMNS = [
	"no_conta_5d",
	"area_depto",
	"ano_mes",
	"no_conta_1d",
	"total_validos",
]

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
# sign e no_conta_1d sao recalculados em _prepare_reference_keys; nao sao lidos do parquet.
LOAD_COLUMNS = sorted(
	set(
		OUTPUT_COLUMNS
		+ [
			"tipo_doc_hot",
			"mont_mi_w",
			"mont_mi_wz",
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

	with tqdm(total=total_steps, desc="Pipeline BenfordRegression", unit="etapa") as pbar:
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
		train_rows_total = int(len(train_df) + len(test_df))
		_log_step(3, "preparar chaves de referencia", step_start, f"train_rows_total={train_rows_total}")
		pbar.update(1)

		step_start = datetime.now()
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		del train_df
		area_encoder, no_conta_1d_map = _build_label_encoders(train_full)
		periods_map = _build_periods_history_map(train_full)

		train_dataset = _build_regression_dataset(
			train_full,
			area_encoder=area_encoder,
			no_conta_1d_map=no_conta_1d_map,
			periods_map=periods_map,
			min_lancamentos=int(BENFORDREGRESSION_MIN_LANCAMENTOS),
			aggregate_monthly=True,
		)
		test_dataset = _build_regression_dataset(
			test_df,
			area_encoder=area_encoder,
			no_conta_1d_map=no_conta_1d_map,
			periods_map=periods_map,
			min_lancamentos=int(BENFORDREGRESSION_MIN_LANCAMENTOS),
			aggregate_monthly=True,
		)

		if len(train_dataset["X_df"]) == 0:
			raise ValueError("Dataset de regressao de treino vazio apos filtro de min_lancamentos.")

		fallback_dict = _build_fallback_dict(train_dataset["keys_df"], train_dataset["y_1d"], train_dataset["y_2d"])
		training_meta = _collect_training_metadata(train_full)
		del train_full, test_df
		_log_step(
			4,
			"construir datasets de regressao",
			step_start,
			(
				f"train_groups={len(train_dataset['X_df'])}; test_groups={len(test_dataset['X_df'])}; "
				f"train_accounts_deptos={train_dataset['keys_df'][['no_conta_5d', 'area_depto']].drop_duplicates().shape[0]}; "
				f"test_accounts_deptos={test_dataset['keys_df'][['no_conta_5d', 'area_depto']].drop_duplicates().shape[0]}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		feature_names = [str(col) for col in train_dataset["X_df"].columns]
		_validate_dataset_columns(test_dataset, feature_names, "painel_test")
		X_train = train_dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
		y_train_1d = train_dataset["y_1d"]
		y_train_2d = train_dataset["y_2d"]

		X_test = test_dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
		y_test_1d = test_dataset["y_1d"]
		y_test_2d = test_dataset["y_2d"]

		model_1d, model_1d_name, r2_1d_ridge, r2_1d_rf = _train_and_select(X_train, y_train_1d, X_test, y_test_1d)
		model_2d, model_2d_name, r2_2d_ridge, r2_2d_rf = _train_and_select(X_train, y_train_2d, X_test, y_test_2d)

		mad_train_1d = _compute_residual_mad(
			model=model_1d,
			model_name=model_1d_name,
			X=X_train,
			y_true=y_train_1d,
			keys_df=train_dataset["keys_df"],
			fallback_dict=fallback_dict,
			test_name="1d",
		)
		mad_train_2d = _compute_residual_mad(
			model=model_2d,
			model_name=model_2d_name,
			X=X_train,
			y_true=y_train_2d,
			keys_df=train_dataset["keys_df"],
			fallback_dict=fallback_dict,
			test_name="2d",
		)

		threshold_1d = _quantile_threshold(mad_train_1d, BENFORDREGRESSION_CONTAMINATION)
		threshold_2d = _quantile_threshold(mad_train_2d, BENFORDREGRESSION_CONTAMINATION)
		_log_step(
			5,
			"treinar modelos 1d e 2d",
			step_start,
			(
				f"model_1d={model_1d_name}; model_2d={model_2d_name}; "
				f"r2_1d_ridge={r2_1d_ridge:.6f}; r2_1d_rf={r2_1d_rf:.6f}; "
				f"r2_2d_ridge={r2_2d_ridge:.6f}; r2_2d_rf={r2_2d_rf:.6f}; "
				f"threshold_1d={threshold_1d:.6f}; threshold_2d={threshold_2d:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		mad_test_1d = _compute_residual_mad(
			model=model_1d,
			model_name=model_1d_name,
			X=X_test,
			y_true=y_test_1d,
			keys_df=test_dataset["keys_df"],
			fallback_dict=fallback_dict,
			test_name="1d",
		)
		mad_test_2d = _compute_residual_mad(
			model=model_2d,
			model_name=model_2d_name,
			X=X_test,
			y_true=y_test_2d,
			keys_df=test_dataset["keys_df"],
			fallback_dict=fallback_dict,
			test_name="2d",
		)

		threshold_test_calibrated_1d = _quantile_threshold(mad_test_1d, BENFORDREGRESSION_CONTAMINATION)
		threshold_test_calibrated_2d = _quantile_threshold(mad_test_2d, BENFORDREGRESSION_CONTAMINATION)
		threshold_delta_abs_1d = abs(threshold_1d - threshold_test_calibrated_1d)
		threshold_delta_abs_2d = abs(threshold_2d - threshold_test_calibrated_2d)
		threshold_delta_rel_1d = threshold_delta_abs_1d / threshold_1d if abs(threshold_1d) > 0.0 else 0.0
		threshold_delta_rel_2d = threshold_delta_abs_2d / threshold_2d if abs(threshold_2d) > 0.0 else 0.0
		threshold_stability_warning = bool(
			threshold_delta_rel_1d > float(BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT)
			or threshold_delta_rel_2d > float(BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT)
		)
		_log_step(
			6,
			"calibrar thresholds",
			step_start,
			(
				f"threshold_test_calibrated_1d={threshold_test_calibrated_1d:.6f}; "
				f"threshold_test_calibrated_2d={threshold_test_calibrated_2d:.6f}; "
				f"delta_rel_1d={threshold_delta_rel_1d:.6f}; delta_rel_2d={threshold_delta_rel_2d:.6f}; "
				f"threshold_stability_warning={threshold_stability_warning}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		score_groups_dataset = _build_regression_dataset(
			score_df,
			area_encoder=area_encoder,
			no_conta_1d_map=no_conta_1d_map,
			periods_map=periods_map,
			min_lancamentos=0,
			aggregate_monthly=False,
		)
		_validate_dataset_columns(score_groups_dataset, feature_names, "painel_score")
		score_groups_df = _score_groups(
			score_groups_dataset=score_groups_dataset,
			model_1d=model_1d,
			model_1d_name=model_1d_name,
			model_2d=model_2d,
			model_2d_name=model_2d_name,
			threshold_1d=threshold_1d,
			threshold_2d=threshold_2d,
			fallback_dict=fallback_dict,
			min_lancamentos=int(BENFORDREGRESSION_MIN_LANCAMENTOS),
		)
		score_groups_fallback = int(score_groups_df["is_fallback"].sum()) if len(score_groups_df) > 0 else 0
		score_groups_zero_validos, score_groups_below_min = _count_unscored_groups(
			score_groups_dataset["keys_df"], int(BENFORDREGRESSION_MIN_LANCAMENTOS)
		)
		exceedance_rate_1d = float((score_groups_df["mad_1d_norm"] > 1.0).mean()) if len(score_groups_df) > 0 else 0.0
		exceedance_rate_2d = float((score_groups_df["mad_2d_norm"] > 1.0).mean()) if len(score_groups_df) > 0 else 0.0
		stats_groups = _compute_degree_stats(score_groups_df["atipico_degree"].to_numpy(dtype=np.float64, copy=False))
		_log_step(
			7,
			"construir dataset de score e calcular MAD",
			step_start,
			(
				f"score_groups={len(score_groups_df)}; score_groups_fallback={score_groups_fallback}; "
				f"score_groups_zero_validos={score_groups_zero_validos}; score_groups_below_min={score_groups_below_min}; "
				f"atipico_degree_p95={stats_groups['p95']:.6f}; atipico_degree_p99={stats_groups['p99']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		merge_cols = [
			"no_conta_5d",
			"area_depto",
			"atipico",
			"atipico_degree",
			"mad_1d",
			"mad_2d",
			"mad_1d_norm",
			"mad_2d_norm",
			"is_fallback",
			"is_new_account",
		]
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
		result_df["mad_1d"] = pd.to_numeric(result_df["mad_1d"], errors="coerce").fillna(0.0)
		result_df["mad_2d"] = pd.to_numeric(result_df["mad_2d"], errors="coerce").fillna(0.0)
		result_df["mad_1d_norm"] = pd.to_numeric(result_df["mad_1d_norm"], errors="coerce").fillna(0.0)
		result_df["mad_2d_norm"] = pd.to_numeric(result_df["mad_2d_norm"], errors="coerce").fillna(0.0)
		result_df["is_fallback"] = result_df["is_fallback"].fillna(True).astype(bool)
		result_df["is_new_account"] = result_df["is_new_account"].fillna(False).astype(bool)
		_log_step(
			8,
			"propagar scores para lancamentos",
			step_start,
			f"score_rows_after_merge={score_rows_after_merge}; atipicos_antes_enriquecimento={int(result_df['atipico'].sum())}",
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			global_avg=float(training_meta["global_avg"]),
			global_median=float(training_meta["global_median"]),
		)
		anomaly_rows_before_filter = int((result_df["atipico"] == 1).sum())
		anomaly_groups = int(score_groups_df.loc[score_groups_df["atipico"] == 1, ["no_conta_5d", "area_depto"]].drop_duplicates().shape[0])
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
		_log_step(9, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		all_stats = _compute_degree_stats(pd.to_numeric(score_groups_df["atipico_degree"], errors="coerce").to_numpy(dtype=np.float64, copy=False))
		anomaly_stats = _compute_degree_stats(
			score_groups_df.loc[score_groups_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float64, copy=False)
		)

		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="benfordregression",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_1d": threshold_1d,
				"threshold_2d": threshold_2d,
				"score_rows": int(len(score_df)),
				"anomaly_rows": anomaly_rows_before_filter,
				"score_groups": int(len(score_groups_df)),
				"score_groups_fallback": score_groups_fallback,
				"score_groups_zero_validos": score_groups_zero_validos,
				"score_groups_below_min": score_groups_below_min,
			},
		)

		_persist_model(
			model_1d=model_1d,
			model_2d=model_2d,
			model_1d_selected=model_1d_name,
			model_2d_selected=model_2d_name,
			r2_1d_ridge=r2_1d_ridge,
			r2_1d_rf=r2_1d_rf,
			r2_2d_ridge=r2_2d_ridge,
			r2_2d_rf=r2_2d_rf,
			threshold_1d=threshold_1d,
			threshold_2d=threshold_2d,
			threshold_test_calibrated_1d=threshold_test_calibrated_1d,
			threshold_test_calibrated_2d=threshold_test_calibrated_2d,
			threshold_delta_abs_1d=threshold_delta_abs_1d,
			threshold_delta_rel_1d=threshold_delta_rel_1d,
			threshold_delta_abs_2d=threshold_delta_abs_2d,
			threshold_delta_rel_2d=threshold_delta_rel_2d,
			threshold_stability_warning=threshold_stability_warning,
			train_groups=int(len(train_dataset["X_df"])),
			test_groups=int(len(test_dataset["X_df"])),
			score_groups=int(len(score_groups_df)),
			score_groups_fallback=score_groups_fallback,
			score_groups_zero_validos=score_groups_zero_validos,
			score_rows=int(len(score_df)),
			score_rows_after_merge=score_rows_after_merge,
			anomaly_rows=anomaly_rows_before_filter,
			anomaly_groups=anomaly_groups,
			train_rows_total=train_rows_total,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
			feature_names=feature_names,
			score_groups_below_min=score_groups_below_min,
			area_encoder=area_encoder,
			no_conta_1d_map=no_conta_1d_map,
			periods_map=periods_map,
			fallback_dict=fallback_dict,
			exceedance_rate_1d=exceedance_rate_1d,
			exceedance_rate_2d=exceedance_rate_2d,
			training_meta=training_meta,
		)
		_save_outputs(result_df)
		_log_step(10, "persistir modelo e saidas", step_start, f"modelo={MODEL_PATH.name}; meta={MODEL_META_PATH.name}; parquet_registros={len(result_df)}")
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

	with tqdm(total=total_steps, desc="Pipeline BenfordRegression (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		payload, meta = _load_score_artifacts()
		model_1d = payload["model_1d"]
		model_2d = payload["model_2d"]
		model_1d_name = str(payload["model_1d_selected"])
		model_2d_name = str(payload["model_2d_selected"])
		threshold_1d = float(payload["threshold_1d"])
		threshold_2d = float(payload["threshold_2d"])
		area_encoder = payload["area_encoder"]
		no_conta_1d_map = payload["no_conta_1d_map"]
		periods_map = payload["periods_map"]
		fallback_dict = payload["fallback_dict"]
		feature_names = [str(col) for col in payload["feature_names"]]
		_log_step(
			1,
			"carregar artefato treinado",
			step_start,
			(
				f"modelo={MODEL_PATH.name}; model_1d={model_1d_name}; model_2d={model_2d_name}; "
				f"threshold_1d={threshold_1d:.6f}; threshold_2d={threshold_2d:.6f}; "
				f"periods_map={len(periods_map)}; treinado_em={meta.get('created_at')}"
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
		score_groups_dataset = _build_regression_dataset(
			score_df,
			area_encoder=area_encoder,
			no_conta_1d_map=no_conta_1d_map,
			periods_map=periods_map,
			min_lancamentos=0,
			aggregate_monthly=False,
		)
		_validate_dataset_columns(score_groups_dataset, feature_names, "painel_score")
		score_groups_df = _score_groups(
			score_groups_dataset=score_groups_dataset,
			model_1d=model_1d,
			model_1d_name=model_1d_name,
			model_2d=model_2d,
			model_2d_name=model_2d_name,
			threshold_1d=threshold_1d,
			threshold_2d=threshold_2d,
			fallback_dict=fallback_dict,
			min_lancamentos=int(BENFORDREGRESSION_MIN_LANCAMENTOS),
		)
		score_groups_fallback = int(score_groups_df["is_fallback"].sum()) if len(score_groups_df) > 0 else 0
		score_groups_zero_validos, score_groups_below_min = _count_unscored_groups(
			score_groups_dataset["keys_df"], int(BENFORDREGRESSION_MIN_LANCAMENTOS)
		)
		stats_groups = _compute_degree_stats(score_groups_df["atipico_degree"].to_numpy(dtype=np.float64, copy=False))
		_log_step(
			3,
			"construir dataset de score e calcular MAD",
			step_start,
			(
				f"score_groups={len(score_groups_df)}; score_groups_fallback={score_groups_fallback}; "
				f"score_groups_zero_validos={score_groups_zero_validos}; score_groups_below_min={score_groups_below_min}; "
				f"atipico_degree_p95={stats_groups['p95']:.6f}; atipico_degree_p99={stats_groups['p99']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		merge_cols = [
			"no_conta_5d",
			"area_depto",
			"atipico",
			"atipico_degree",
			"mad_1d",
			"mad_2d",
			"mad_1d_norm",
			"mad_2d_norm",
			"is_fallback",
			"is_new_account",
		]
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
		result_df["mad_1d"] = pd.to_numeric(result_df["mad_1d"], errors="coerce").fillna(0.0)
		result_df["mad_2d"] = pd.to_numeric(result_df["mad_2d"], errors="coerce").fillna(0.0)
		result_df["mad_1d_norm"] = pd.to_numeric(result_df["mad_1d_norm"], errors="coerce").fillna(0.0)
		result_df["mad_2d_norm"] = pd.to_numeric(result_df["mad_2d_norm"], errors="coerce").fillna(0.0)
		result_df["is_fallback"] = result_df["is_fallback"].fillna(True).astype(bool)
		result_df["is_new_account"] = result_df["is_new_account"].fillna(False).astype(bool)

		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			global_avg=float(meta["global_avg"]),
			global_median=float(meta["global_median"]),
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
			model_name="benfordregression",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_1d": threshold_1d,
				"threshold_2d": threshold_2d,
				"score_rows": int(len(score_df)),
				"anomaly_rows": anomaly_rows_before_filter,
				"score_groups": int(len(score_groups_df)),
				"score_groups_fallback": score_groups_fallback,
				"score_groups_zero_validos": score_groups_zero_validos,
				"score_groups_below_min": score_groups_below_min,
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
	"""Carrega payload e meta do artefato treinado, validando suporte a score-only.

	Converte `periods_map` de "conta|area" (formato persistido) para a tupla (conta, area)
	esperada por `_build_regression_dataset`.
	"""
	for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)

	try:
		schema_version = int(meta.get("score_only_schema_version", 0))
	except (TypeError, ValueError):
		schema_version = 0
	missing_meta = [key for key in ["global_avg", "global_median", "threshold_1d", "threshold_2d"] if key not in meta]
	if schema_version < 1 or missing_meta:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente). "
			"Reexecute o treino: python src/models/_benfordregression.py"
		)

	payload = dict(joblib.load(MODEL_PATH))
	required_payload = [
		"model_1d",
		"model_2d",
		"model_1d_selected",
		"model_2d_selected",
		"threshold_1d",
		"threshold_2d",
		"feature_names",
		"area_encoder",
		"no_conta_1d_map",
		"periods_map",
		"fallback_dict",
	]
	missing_payload = [key for key in required_payload if key not in payload]
	if missing_payload:
		raise ValueError(
			f"Artefato {MODEL_PATH} sem chaves obrigatorias {missing_payload}. "
			"Reexecute o treino: python src/models/_benfordregression.py"
		)
	periods_map: dict[tuple[str, str], int] = {}
	for key, value in (payload.get("periods_map") or {}).items():
		if isinstance(key, tuple):
			conta, area = str(key[0]), str(key[1])
		else:
			conta, _, area = str(key).partition("|")
		periods_map[(conta, area)] = int(value)
	payload["periods_map"] = periods_map
	payload["area_encoder"] = {str(k): int(v) for k, v in (payload.get("area_encoder") or {}).items()}
	payload["no_conta_1d_map"] = {str(k): int(v) for k, v in (payload.get("no_conta_1d_map") or {}).items()}

	feature_names = [str(name) for name in (payload.get("feature_names") or [])]
	expected_names = _build_feature_names(payload["area_encoder"], payload["no_conta_1d_map"])
	if feature_names != expected_names:
		raise ValueError(
			f"feature_names do artefato {feature_names} divergem das features geradas pelos encoders persistidos {expected_names}. "
			"Reexecute o treino: python src/models/_benfordregression.py"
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
	required = ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "tipo_doc_hot"]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")
	if "mont_mi" not in df.columns and "mont_mi_w" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi' ou 'mont_mi_w'")
	if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")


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


def _build_label_encoders(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
	areas = sorted(train_df["area_depto"].dropna().astype(str).unique().tolist())
	area_encoder = {area: idx for idx, area in enumerate(areas)}
	no_conta_1d_map = {str(d): (d - 1) for d in range(1, 10)}
	return area_encoder, no_conta_1d_map


def _build_periods_history_map(df: pd.DataFrame) -> dict[tuple[str, str], int]:
	work = df.loc[df["data_lancto"].notna(), ["no_conta_5d", "area_depto", "data_lancto"]]
	ano_mes = work["data_lancto"].dt.to_period("M").astype(str)
	grouped = ano_mes.groupby([work["no_conta_5d"], work["area_depto"]], sort=False, dropna=False).nunique()
	return {(str(key[0]), str(key[1])): int(value) for key, value in grouped.items()}


def _build_feature_names(area_encoder: dict[str, int], no_conta_1d_map: dict[str, int]) -> list[str]:
	"""Nomes das features: base numerica + one-hot de area_depto e no_conta_1d na ordem dos encoders."""
	area_cols = [f"area_depto={area}" for area, _ in sorted(area_encoder.items(), key=lambda kv: (int(kv[1]), str(kv[0])))]
	digit_cols = [f"no_conta_1d={digit}" for digit, _ in sorted(no_conta_1d_map.items(), key=lambda kv: (int(kv[1]), str(kv[0])))]
	return list(BASE_FEATURE_NAMES) + area_cols + digit_cols


def _validate_dataset_columns(dataset: dict[str, Any], feature_names: list[str], label: str) -> None:
	columns = [str(col) for col in dataset["X_df"].columns]
	if columns != list(feature_names):
		raise ValueError(
			f"Colunas do dataset de regressao de {label} {columns} divergem das features do treino {list(feature_names)}. "
			"Reexecute o treino: python src/models/_benfordregression.py"
		)


def _count_unscored_groups(keys_df: pd.DataFrame, min_lancamentos: int) -> tuple[int, int]:
	"""(grupos com total_validos == 0, grupos com 0 < total_validos < min_lancamentos)."""
	if len(keys_df) == 0:
		return 0, 0
	total = pd.to_numeric(keys_df["total_validos"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
	zero = int((total == 0).sum())
	below = int(((total > 0) & (total < int(min_lancamentos))).sum())
	return zero, below


def _extract_digits(value: float) -> tuple[int | None, int | None]:
	if pd.isna(value):
		return None, None
	try:
		dec = Decimal(str(value))
	except (InvalidOperation, ValueError):
		return None, None
	if not dec.is_finite() or dec == 0:
		return None, None
	if dec < 0:
		dec = -dec
	text = format(dec, "f")
	text = text.replace("-", "").replace(".", "").lstrip("0")
	if len(text) == 0:
		return None, None
	first = int(text[0])
	second = int(text[1]) if len(text) > 1 else 0
	return first, second


def _extract_leading_digits(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Primeiro e segundo digitos significativos de cada valor, vetorizado e exato.

	Usa a representacao decimal mais curta (a mesma de str(float), como em _extract_digits/Decimal):
	a sequencia de digitos significativos e a mantissa sem ponto e sem zeros a esquerda; o expoente
	nao altera os digitos. Invalidos (NaN, inf, zero) recebem -1 nas duas posicoes.
	"""
	vals = np.asarray(values, dtype=np.float64).reshape(-1)
	if vals.size == 0:
		return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
	finite = np.isfinite(vals)
	text = np.where(finite, np.abs(vals), 0.0).astype(str)
	mantissa = np.char.partition(text, "e")[:, 0]
	mantissa = np.char.replace(mantissa, ".", "")
	mantissa = np.char.lstrip(mantissa, "0")
	mantissa = np.char.ljust(mantissa, 2, "0")
	first_two = np.ascontiguousarray(mantissa.astype("U2"))
	codes = first_two.view(np.uint32).reshape(-1, 2).astype(np.int64) - ord("0")
	d1 = codes[:, 0]
	d2 = codes[:, 1]
	valid = finite & (d1 >= 1) & (d1 <= 9) & (d2 >= 0) & (d2 <= 9)
	d1 = np.where(valid, d1, -1)
	d2 = np.where(valid, d2, -1)
	return d1, d2


def _extract_digit_frequencies(values: np.ndarray, digit_position: int) -> tuple[np.ndarray, int]:
	if digit_position not in (1, 2):
		raise ValueError("digit_position deve ser 1 ou 2")
	d1, d2 = _extract_leading_digits(np.asarray(values, dtype=np.float64))
	valid = d1 >= 0
	if digit_position == 1:
		bins = np.bincount(d1[valid] - 1, minlength=9).astype(np.float64)
	else:
		bins = np.bincount(d2[valid], minlength=10).astype(np.float64)

	total = int(bins.sum())
	if total <= 0:
		return bins * 0.0, 0
	return (bins / float(total)).astype(np.float64), total


def _postprocess_freq(pred: np.ndarray, expected_dim: int) -> np.ndarray:
	arr = np.asarray(pred, dtype=np.float64)
	if arr.ndim == 1:
		arr = arr.reshape(1, -1)
	if arr.shape[1] != int(expected_dim):
		raise ValueError(f"Predicao com dimensao invalida: esperado {expected_dim}, recebido {arr.shape[1]}")

	arr = np.clip(arr, 0.0, 1.0)
	row_sums = arr.sum(axis=1)
	uniform = UNIFORM_1D if expected_dim == 9 else UNIFORM_2D
	bad_rows = (row_sums <= 0.0) | ~np.isfinite(row_sums)
	safe_sums = np.where(bad_rows, 1.0, row_sums).reshape(-1, 1)
	out = arr / safe_sums
	out[bad_rows, :] = uniform
	return out


def _build_regression_dataset(
	df: pd.DataFrame,
	*,
	area_encoder: dict[str, int],
	no_conta_1d_map: dict[str, int],
	periods_map: dict[tuple[str, str], int],
	min_lancamentos: int,
	aggregate_monthly: bool,
) -> dict[str, Any]:
	"""Dataset de regressao por grupo (conta, area[, ano_mes]) totalmente vetorizado.

	- digitos extraidos UMA vez para o painel (`_extract_leading_digits`), frequencias por grupo via bincount;
	- `log_n_lancamentos` usa total_validos (lancamentos com digito valido);
	- area_depto e no_conta_1d entram como one-hot com categorias fixadas pelos encoders do treino
	  (categoria desconhecida -> vetor nulo).
	"""
	feature_names = _build_feature_names(area_encoder, no_conta_1d_map)
	keep = df["no_conta_5d"].notna() & df["area_depto"].notna()
	if aggregate_monthly:
		keep &= df["data_lancto"].notna()
	work = df.loc[keep]

	conta_arr = work["no_conta_5d"].astype(str).to_numpy()
	area_arr = work["area_depto"].astype(str).to_numpy()
	if aggregate_monthly:
		ano_mes_arr = work["data_lancto"].dt.to_period("M").astype(str).to_numpy()
		group_frame = pd.DataFrame({"no_conta_5d": conta_arr, "area_depto": area_arr, "ano_mes": ano_mes_arr})
		group_cols = ["no_conta_5d", "area_depto", "ano_mes"]
	else:
		ano_mes_arr = np.full((len(work),), "score_full", dtype=object)
		group_frame = pd.DataFrame({"no_conta_5d": conta_arr, "area_depto": area_arr})
		group_cols = ["no_conta_5d", "area_depto"]

	empty = {
		"X_df": pd.DataFrame(columns=feature_names),
		"y_1d": np.empty((0, 9), dtype=np.float64),
		"y_2d": np.empty((0, 10), dtype=np.float64),
		"keys_df": pd.DataFrame(columns=KEY_COLUMNS),
	}
	if len(work) == 0:
		return empty

	codes = group_frame.groupby(group_cols, sort=False).ngroup().to_numpy(dtype=np.int64, copy=False)
	n_groups = int(codes.max()) + 1
	_, first_pos = np.unique(codes, return_index=True)
	rows_per_group = np.bincount(codes, minlength=n_groups)

	mont_values = pd.to_numeric(work["mont_mi"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
	d1, d2 = _extract_leading_digits(mont_values)
	valid = d1 >= 0
	total_validos = np.bincount(codes[valid], minlength=n_groups).astype(np.int64)
	counts_1d = np.bincount(codes[valid] * 9 + (d1[valid] - 1), minlength=n_groups * 9).reshape(n_groups, 9).astype(np.float64)
	counts_2d = np.bincount(codes[valid] * 10 + d2[valid], minlength=n_groups * 10).reshape(n_groups, 10).astype(np.float64)
	safe_total = np.where(total_validos > 0, total_validos, 1).astype(np.float64).reshape(-1, 1)
	y_1d = np.where(total_validos.reshape(-1, 1) > 0, counts_1d / safe_total, 0.0).astype(np.float64)
	y_2d = np.where(total_validos.reshape(-1, 1) > 0, counts_2d / safe_total, 0.0).astype(np.float64)

	if aggregate_monthly:
		keep_group = total_validos > 0
		if int(min_lancamentos) > 0:
			keep_group &= total_validos >= int(min_lancamentos)
		month_num = np.array([int(str(m).split("-")[1]) for m in ano_mes_arr[first_pos]], dtype=np.int64)
	else:
		keep_group = np.ones((n_groups,), dtype=bool)
		month_series = work["data_lancto"].dt.month.to_numpy(dtype=np.float64, na_value=np.nan)
		month_median = pd.Series(month_series).groupby(codes).median().reindex(range(n_groups))
		month_num = month_median.fillna(1.0).to_numpy(dtype=np.float64).astype(np.int64)

	tipo_doc_hot = (
		pd.to_numeric(work["tipo_doc_hot"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
		if "tipo_doc_hot" in work.columns
		else np.zeros((len(work),), dtype=np.float64)
	)
	mont_mi_z = (
		pd.to_numeric(work["mont_mi_z"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
		if "mont_mi_z" in work.columns
		else np.zeros((len(work),), dtype=np.float64)
	)
	rows_float = rows_per_group.astype(np.float64)
	pct_tipo_doc_auto = np.bincount(codes, weights=tipo_doc_hot, minlength=n_groups) / rows_float
	media_mont_mi_z = np.bincount(codes, weights=mont_mi_z, minlength=n_groups) / rows_float

	key_conta = conta_arr[first_pos]
	key_area = area_arr[first_pos]
	key_ano_mes = ano_mes_arr[first_pos]
	key_conta_1d = np.array([c[0] if len(c) > 0 else "0" for c in key_conta], dtype=object)

	n_area = len(area_encoder)
	area_onehot = np.zeros((n_groups, n_area), dtype=np.float64)
	area_codes = pd.Series(key_area).map(area_encoder).to_numpy(dtype=np.float64, na_value=np.nan)
	known_area = np.isfinite(area_codes)
	area_onehot[np.flatnonzero(known_area), area_codes[known_area].astype(np.int64)] = 1.0

	n_digit = len(no_conta_1d_map)
	digit_onehot = np.zeros((n_groups, n_digit), dtype=np.float64)
	digit_codes = pd.Series(key_conta_1d).map(no_conta_1d_map).to_numpy(dtype=np.float64, na_value=np.nan)
	known_digit = np.isfinite(digit_codes)
	digit_onehot[np.flatnonzero(known_digit), digit_codes[known_digit].astype(np.int64)] = 1.0

	n_periodos = np.array([float(periods_map.get((c, a), 0)) for c, a in zip(key_conta, key_area)], dtype=np.float64)
	angle = (2.0 * np.pi * month_num.astype(np.float64)) / 12.0
	X = np.column_stack(
		[
			np.log1p(total_validos.astype(np.float64)),
			pct_tipo_doc_auto,
			media_mont_mi_z,
			np.sin(angle),
			np.cos(angle),
			n_periodos,
			area_onehot,
			digit_onehot,
		]
	).astype(np.float64, copy=False)

	if not np.any(keep_group):
		return empty
	sel = np.flatnonzero(keep_group)
	X_df = pd.DataFrame(X[sel, :], columns=feature_names)
	keys_df = pd.DataFrame(
		{
			"no_conta_5d": key_conta[sel].astype(object),
			"area_depto": key_area[sel].astype(object),
			"ano_mes": np.asarray(key_ano_mes, dtype=object)[sel],
			"no_conta_1d": key_conta_1d[sel],
			"total_validos": total_validos[sel].astype(np.int64),
		},
		columns=KEY_COLUMNS,
	)
	return {
		"X_df": X_df,
		"y_1d": y_1d[sel, :],
		"y_2d": y_2d[sel, :],
		"keys_df": keys_df,
	}


def _train_and_select(
	X_train: np.ndarray,
	y_train: np.ndarray,
	X_test: np.ndarray,
	y_test: np.ndarray,
) -> tuple[Ridge | RandomForestRegressor | None, str, float, float]:
	ridge = Ridge(alpha=float(BENFORDREGRESSION_RIDGE_ALPHA), fit_intercept=True)
	rf = RandomForestRegressor(
		n_estimators=int(BENFORDREGRESSION_RF_N_ESTIMATORS),
		max_depth=int(BENFORDREGRESSION_RF_MAX_DEPTH),
		min_samples_leaf=int(BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF),
		random_state=int(BENFORDREGRESSION_RANDOM_STATE),
		n_jobs=int(N_JOBS),
	)

	ridge.fit(X_train, y_train)
	rf.fit(X_train, y_train)

	if X_test.shape[0] == 0 or y_test.shape[0] == 0:
		r2_ridge = -1.0
		r2_rf = -1.0
	else:
		pred_ridge = _postprocess_freq(ridge.predict(X_test), expected_dim=y_train.shape[1])
		pred_rf = _postprocess_freq(rf.predict(X_test), expected_dim=y_train.shape[1])
		r2_ridge = float(r2_score(y_test, pred_ridge, multioutput="uniform_average"))
		r2_rf = float(r2_score(y_test, pred_rf, multioutput="uniform_average"))

	if r2_rf >= r2_ridge and r2_rf >= 0.0:
		return rf, "random_forest", r2_ridge, r2_rf
	if r2_ridge > r2_rf and r2_ridge >= 0.0:
		return ridge, "ridge", r2_ridge, r2_rf
	return None, "fallback_mean", r2_ridge, r2_rf


def _predict_fallback_freq(
	*,
	no_conta_5d: str,
	area_depto: str,
	no_conta_1d: str,
	fallback_dict: dict[str, Any],
	test_name: str,
) -> np.ndarray:
	key = f"{no_conta_5d}|{area_depto}"
	if key in fallback_dict["account_dept"]:
		return np.asarray(fallback_dict["account_dept"][key][test_name], dtype=np.float64)
	if no_conta_1d in fallback_dict["account_1d"]:
		return np.asarray(fallback_dict["account_1d"][no_conta_1d][test_name], dtype=np.float64)
	return np.asarray(fallback_dict["global"][test_name], dtype=np.float64)


def _fallback_predictions(keys_df: pd.DataFrame, fallback_dict: dict[str, Any], test_name: str) -> np.ndarray:
	"""Frequencias de fallback (conta+area -> conta_1d -> global) para cada linha de keys_df, sem iterrows."""
	dim = 9 if test_name == "1d" else 10
	if len(keys_df) == 0:
		return np.empty((0, dim), dtype=np.float64)
	conta = keys_df["no_conta_5d"].astype(str).to_numpy()
	area = keys_df["area_depto"].astype(str).to_numpy()
	conta_1d = keys_df["no_conta_1d"].astype(str).to_numpy()
	rows = [
		_predict_fallback_freq(
			no_conta_5d=c,
			area_depto=a,
			no_conta_1d=d,
			fallback_dict=fallback_dict,
			test_name=test_name,
		)
		for c, a, d in zip(conta, area, conta_1d)
	]
	return np.vstack(rows).astype(np.float64, copy=False)


def _compute_residual_mad(
	*,
	model: Ridge | RandomForestRegressor | None,
	model_name: str,
	X: np.ndarray,
	y_true: np.ndarray,
	keys_df: pd.DataFrame,
	fallback_dict: dict[str, Any],
	test_name: str,
) -> np.ndarray:
	if y_true.shape[0] == 0:
		return np.empty((0,), dtype=np.float64)

	if model is not None and model_name in {"ridge", "random_forest"}:
		y_pred = _postprocess_freq(model.predict(X), expected_dim=y_true.shape[1])
	else:
		y_pred = _fallback_predictions(keys_df, fallback_dict, test_name)

	return np.mean(np.abs(y_true - y_pred), axis=1).astype(np.float64, copy=False)


def _quantile_threshold(values: np.ndarray, contamination: float) -> float:
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return 0.0
	q = min(max(1.0 - float(contamination), 0.0), 1.0)
	return float(np.quantile(arr, q=q))


def _build_fallback_dict(keys_df: pd.DataFrame, y_1d: np.ndarray, y_2d: np.ndarray) -> dict[str, Any]:
	work = keys_df.copy()
	work["freq_1d"] = pd.Series(
		[y_1d[idx, :].astype(np.float64, copy=False) for idx in range(len(work))],
		index=work.index,
		dtype=object,
	)
	work["freq_2d"] = pd.Series(
		[y_2d[idx, :].astype(np.float64, copy=False) for idx in range(len(work))],
		index=work.index,
		dtype=object,
	)

	account_dept: dict[str, dict[str, list[float]]] = {}
	for (no_conta_5d, area_depto), grp in work.groupby(["no_conta_5d", "area_depto"], sort=False):
		freq_1d_mean = np.mean(np.vstack(grp["freq_1d"].tolist()), axis=0)
		freq_2d_mean = np.mean(np.vstack(grp["freq_2d"].tolist()), axis=0)
		freq_1d_mean = _postprocess_freq(freq_1d_mean.reshape(1, -1), expected_dim=9)[0]
		freq_2d_mean = _postprocess_freq(freq_2d_mean.reshape(1, -1), expected_dim=10)[0]
		account_dept[f"{no_conta_5d}|{area_depto}"] = {
			"1d": freq_1d_mean.astype(np.float64).tolist(),
			"2d": freq_2d_mean.astype(np.float64).tolist(),
		}

	account_1d: dict[str, dict[str, list[float]]] = {}
	for no_conta_1d, grp in work.groupby("no_conta_1d", sort=False):
		freq_1d_mean = np.mean(np.vstack(grp["freq_1d"].tolist()), axis=0)
		freq_2d_mean = np.mean(np.vstack(grp["freq_2d"].tolist()), axis=0)
		freq_1d_mean = _postprocess_freq(freq_1d_mean.reshape(1, -1), expected_dim=9)[0]
		freq_2d_mean = _postprocess_freq(freq_2d_mean.reshape(1, -1), expected_dim=10)[0]
		account_1d[str(no_conta_1d)] = {
			"1d": freq_1d_mean.astype(np.float64).tolist(),
			"2d": freq_2d_mean.astype(np.float64).tolist(),
		}

	return {
		"account_dept": account_dept,
		"account_1d": account_1d,
		"global": {
			"1d": BENFORD_UNIVERSAL_1D.astype(np.float64).tolist(),
			"2d": BENFORD_UNIVERSAL_2D.astype(np.float64).tolist(),
		},
	}


def _score_groups(
	*,
	score_groups_dataset: dict[str, Any],
	model_1d: Any | None,
	model_1d_name: str,
	model_2d: Any | None,
	model_2d_name: str,
	threshold_1d: float,
	threshold_2d: float,
	fallback_dict: dict[str, Any],
	min_lancamentos: int = 0,
) -> pd.DataFrame:
	"""Score por grupo, vetorizado.

	Grupos com total_validos == 0 ou total_validos < min_lancamentos nao sao pontuados
	(atipico=0, atipico_degree=0, is_fallback=True): os thresholds sao calibrados em grupos
	com pelo menos BENFORDREGRESSION_MIN_LANCAMENTOS lancamentos validos.
	"""
	columns = [
		"no_conta_5d",
		"area_depto",
		"atipico",
		"atipico_degree",
		"mad_1d",
		"mad_2d",
		"mad_1d_norm",
		"mad_2d_norm",
		"is_fallback",
		"is_new_account",
	]
	if len(score_groups_dataset["X_df"]) == 0:
		return pd.DataFrame(columns=columns)

	X_score = score_groups_dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
	keys_df = score_groups_dataset["keys_df"].reset_index(drop=True)
	y_obs_1d = np.asarray(score_groups_dataset["y_1d"], dtype=np.float64)
	y_obs_2d = np.asarray(score_groups_dataset["y_2d"], dtype=np.float64)

	conta = keys_df["no_conta_5d"].astype(str).to_numpy()
	area = keys_df["area_depto"].astype(str).to_numpy()
	total_validos = pd.to_numeric(keys_df["total_validos"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
	account_dept = fallback_dict["account_dept"]
	is_new_account = np.array([f"{c}|{a}" not in account_dept for c, a in zip(conta, area)], dtype=bool)

	use_fallback_1d = not (model_1d is not None and model_1d_name in {"ridge", "random_forest"})
	use_fallback_2d = not (model_2d is not None and model_2d_name in {"ridge", "random_forest"})
	pred_1d = _fallback_predictions(keys_df, fallback_dict, "1d") if use_fallback_1d else _postprocess_freq(model_1d.predict(X_score), expected_dim=9)
	pred_2d = _fallback_predictions(keys_df, fallback_dict, "2d") if use_fallback_2d else _postprocess_freq(model_2d.predict(X_score), expected_dim=10)

	mad_1d = np.mean(np.abs(y_obs_1d - pred_1d), axis=1)
	mad_2d = np.mean(np.abs(y_obs_2d - pred_2d), axis=1)
	mad_1d_norm = mad_1d / max(float(threshold_1d), 1e-12)
	mad_2d_norm = mad_2d / max(float(threshold_2d), 1e-12)
	atipico_degree = (mad_1d_norm + mad_2d_norm) / 2.0

	unscored = (total_validos == 0) | (total_validos < int(min_lancamentos))
	for arr in (mad_1d, mad_2d, mad_1d_norm, mad_2d_norm, atipico_degree):
		arr[unscored] = 0.0
	atipico = (atipico_degree > 1.0).astype(np.int64)
	is_fallback = np.where(unscored, True, bool(use_fallback_1d or use_fallback_2d))

	return pd.DataFrame(
		{
			"no_conta_5d": conta.astype(object),
			"area_depto": area.astype(object),
			"atipico": atipico,
			"atipico_degree": atipico_degree.astype(np.float64),
			"mad_1d": mad_1d.astype(np.float64),
			"mad_2d": mad_2d.astype(np.float64),
			"mad_1d_norm": mad_1d_norm.astype(np.float64),
			"mad_2d_norm": mad_2d_norm.astype(np.float64),
			"is_fallback": is_fallback.astype(bool),
			"is_new_account": is_new_account,
		},
		columns=columns,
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
	"""Media e mediana globais de mont_mi do treino (mesma regra usada antes inline no enriquecimento)."""
	if len(train_full) == 0:
		return 0.0, 0.0
	series = pd.to_numeric(train_full["mont_mi"], errors="coerce")
	return float(series.mean(skipna=True)), float(series.median(skipna=True))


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
		"reference_base_column": "mont_mi",
	}


def _persist_model(
	*,
	model_1d: Ridge | RandomForestRegressor | None,
	model_2d: Ridge | RandomForestRegressor | None,
	model_1d_selected: str,
	model_2d_selected: str,
	r2_1d_ridge: float,
	r2_1d_rf: float,
	r2_2d_ridge: float,
	r2_2d_rf: float,
	threshold_1d: float,
	threshold_2d: float,
	threshold_test_calibrated_1d: float,
	threshold_test_calibrated_2d: float,
	threshold_delta_abs_1d: float,
	threshold_delta_rel_1d: float,
	threshold_delta_abs_2d: float,
	threshold_delta_rel_2d: float,
	threshold_stability_warning: bool,
	train_groups: int,
	test_groups: int,
	score_groups: int,
	score_groups_fallback: int,
	score_groups_zero_validos: int,
	score_rows: int,
	score_rows_after_merge: int,
	anomaly_rows: int,
	anomaly_groups: int,
	train_rows_total: int,
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
	feature_names: list[str],
	score_groups_below_min: int,
	area_encoder: dict[str, int],
	no_conta_1d_map: dict[str, int],
	periods_map: dict[tuple[str, str], int],
	fallback_dict: dict[str, Any],
	exceedance_rate_1d: float,
	exceedance_rate_2d: float,
	training_meta: dict[str, Any],
) -> None:
	_require_finite(
		{
			"threshold_1d": threshold_1d,
			"threshold_2d": threshold_2d,
			"threshold_test_calibrated_1d": threshold_test_calibrated_1d,
			"threshold_test_calibrated_2d": threshold_test_calibrated_2d,
			"global_avg": training_meta["global_avg"],
			"global_median": training_meta["global_median"],
		}
	)
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	payload = {
		"model_1d": model_1d,
		"model_2d": model_2d,
		"model_1d_selected": model_1d_selected,
		"model_2d_selected": model_2d_selected,
		"threshold_1d": threshold_1d,
		"threshold_2d": threshold_2d,
		"feature_names": list(feature_names),
		"area_encoder": area_encoder,
		"no_conta_1d_map": no_conta_1d_map,
		"periods_map": {f"{k[0]}|{k[1]}": int(v) for k, v in periods_map.items()},
		"fallback_dict": fallback_dict,
		"benford_universal_1d": BENFORD_UNIVERSAL_1D.astype(np.float64).tolist(),
		"benford_universal_2d": BENFORD_UNIVERSAL_2D.astype(np.float64).tolist(),
		"score_only_schema_version": 1,
		"global_avg": float(training_meta["global_avg"]),
		"global_median": float(training_meta["global_median"]),
		"reference_base_column": str(training_meta["reference_base_column"]),
	}
	joblib.dump(payload, MODEL_PATH, compress="lz4")  # type: ignore[arg-type]

	meta = {
		"model_type": "BenfordRegression",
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
			"contamination": BENFORDREGRESSION_CONTAMINATION,
			"min_lancamentos": BENFORDREGRESSION_MIN_LANCAMENTOS,
			"ridge_alpha": BENFORDREGRESSION_RIDGE_ALPHA,
			"rf_n_estimators": BENFORDREGRESSION_RF_N_ESTIMATORS,
			"rf_max_depth": BENFORDREGRESSION_RF_MAX_DEPTH,
			"rf_min_samples_leaf": BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF,
			"random_state": BENFORDREGRESSION_RANDOM_STATE,
			"min_lancamentos_score": BENFORDREGRESSION_MIN_LANCAMENTOS,
			"n_jobs": int(N_JOBS),
		},
		"model_1d_selected": model_1d_selected,
		"model_2d_selected": model_2d_selected,
		"r2_1d_ridge": r2_1d_ridge,
		"r2_1d_rf": r2_1d_rf,
		"r2_2d_ridge": r2_2d_ridge,
		"r2_2d_rf": r2_2d_rf,
		"threshold_1d": threshold_1d,
		"threshold_2d": threshold_2d,
		"threshold_test_calibrated_1d": threshold_test_calibrated_1d,
		"threshold_test_calibrated_2d": threshold_test_calibrated_2d,
		"threshold_delta_abs_1d": threshold_delta_abs_1d,
		"threshold_delta_rel_1d": threshold_delta_rel_1d,
		"threshold_delta_abs_2d": threshold_delta_abs_2d,
		"threshold_delta_rel_2d": threshold_delta_rel_2d,
		"threshold_stability_warning": bool(threshold_stability_warning),
		"train_groups": int(train_groups),
		"test_groups": int(test_groups),
		"score_groups": int(score_groups),
		"score_groups_fallback": int(score_groups_fallback),
		"score_groups_zero_validos": int(score_groups_zero_validos),
		"score_groups_below_min": int(score_groups_below_min),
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
		"scoring_granularity": "treino por (conta, area, ano_mes); score por (conta, area) sobre o painel_score completo",
		"score_combination": "mean(mad_1d_norm, mad_2d_norm)",
		"unscored_groups_policy": (
			f"grupos do score com total_validos == 0 ou < {int(BENFORDREGRESSION_MIN_LANCAMENTOS)} nao sao pontuados "
			"(atipico=0, atipico_degree=0, is_fallback=True); contagens em score_groups_zero_validos/score_groups_below_min"
		),
		"freq_postprocessing": "clip[0,1]_renormalize_row_uniform_on_non_positive_or_non_finite_sum",
		"feature_names": list(feature_names),
		"feature_encoding": "one-hot de area_depto e no_conta_1d com categorias fixadas no treino (desconhecida -> vetor nulo); vetores Benford universais no payload/fallback_dict",
		"exceedance_rate_1d": float(exceedance_rate_1d),
		"exceedance_rate_2d": float(exceedance_rate_2d),
		"exceedance_note": (
			"Se exceedance_rate_1d >> exceedance_rate_2d, pode indicar splitting de valores "
			"mais do que ruido geral de distribuicao"
		),
	}

	with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
		json.dump(meta, fp, ensure_ascii=True, indent=2, allow_nan=False)


def _require_finite(values: dict[str, Any]) -> None:
	"""Falha se algum threshold/estatistica a persistir nao for finito (nunca gravar NaN/Infinity no meta)."""
	bad = [name for name, value in values.items() if not np.isfinite(float(value))]
	if bad:
		raise ValueError(f"Valores nao finitos nao podem ser persistidos no meta do BenfordRegression: {bad}")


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
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_series(series: pd.Series) -> pd.Series:
	"""Formata numeros no padrao BRL (1.234,56) de forma vetorizada; NaN vira string vazia."""
	numeric = pd.to_numeric(series, errors="coerce")
	out = pd.Series("", index=series.index, dtype=object)
	mask = numeric.notna()
	if bool(mask.any()):
		out[mask] = numeric[mask].astype(np.float64).map("{:,.2f}".format).str.translate(_BRL_TRANSLATION)
	return out


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description='Pipeline BenfordRegression: treino + score (padrao) ou apenas score com --score-only.')
	parser.add_argument("--score-only", action="store_true", help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.")
	args = parser.parse_args()
	main(score_only=args.score_only)
