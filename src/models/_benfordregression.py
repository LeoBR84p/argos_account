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

FEATURE_NAMES = [
	"log_n_lancamentos",
	"pct_tipo_doc_auto",
	"media_mont_mi_z",
	"sin_mes",
	"cos_mes",
	"no_conta_1d_enc",
	"area_depto_enc",
	"n_periodos_historico",
]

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
LOAD_COLUMNS = sorted(
	set(
		OUTPUT_COLUMNS
		+ [
			"tipo_doc_hot",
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
		X_train = train_dataset["X_df"][FEATURE_NAMES].to_numpy(dtype=np.float64, copy=False)
		y_train_1d = train_dataset["y_1d"]
		y_train_2d = train_dataset["y_2d"]

		X_test = test_dataset["X_df"][FEATURE_NAMES].to_numpy(dtype=np.float64, copy=False)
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
		score_groups_df = _score_groups(
			score_groups_dataset=score_groups_dataset,
			model_1d=model_1d,
			model_1d_name=model_1d_name,
			model_2d=model_2d,
			model_2d_name=model_2d_name,
			threshold_1d=threshold_1d,
			threshold_2d=threshold_2d,
			fallback_dict=fallback_dict,
		)
		score_groups_fallback = int(score_groups_df["is_fallback"].sum()) if len(score_groups_df) > 0 else 0
		score_groups_zero_validos = (
			int((score_groups_dataset["keys_df"]["total_validos"] == 0).sum())
			if len(score_groups_dataset["keys_df"]) > 0
			else 0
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
				f"score_groups_zero_validos={score_groups_zero_validos}; "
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
		training_meta = _collect_training_metadata(train_full)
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
			feature_names=FEATURE_NAMES,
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
		score_groups_df = _score_groups(
			score_groups_dataset=score_groups_dataset,
			model_1d=model_1d,
			model_1d_name=model_1d_name,
			model_2d=model_2d,
			model_2d_name=model_2d_name,
			threshold_1d=threshold_1d,
			threshold_2d=threshold_2d,
			fallback_dict=fallback_dict,
		)
		score_groups_fallback = int(score_groups_df["is_fallback"].sum()) if len(score_groups_df) > 0 else 0
		score_groups_zero_validos = (
			int((score_groups_dataset["keys_df"]["total_validos"] == 0).sum())
			if len(score_groups_dataset["keys_df"]) > 0
			else 0
		)
		stats_groups = _compute_degree_stats(score_groups_df["atipico_degree"].to_numpy(dtype=np.float64, copy=False))
		_log_step(
			3,
			"construir dataset de score e calcular MAD",
			step_start,
			(
				f"score_groups={len(score_groups_df)}; score_groups_fallback={score_groups_fallback}; "
				f"score_groups_zero_validos={score_groups_zero_validos}; "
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
	feature_names = [str(name) for name in (payload.get("feature_names") or [])]
	if feature_names != list(FEATURE_NAMES):
		raise ValueError(
			f"feature_names do artefato {feature_names} divergem das features do modulo {FEATURE_NAMES}. "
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
	work = df.loc[df["data_lancto"].notna(), ["no_conta_5d", "area_depto", "data_lancto"]].copy()
	work["ano_mes"] = work["data_lancto"].dt.to_period("M").astype(str)
	grouped = work.groupby(["no_conta_5d", "area_depto"], as_index=False, dropna=False).agg(
		ano_mes=("ano_mes", "nunique")
	)
	return {
		(str(row["no_conta_5d"]), str(row["area_depto"])): int(row["ano_mes"])
		for _, row in grouped.iterrows()
	}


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


def _extract_digit_frequencies(values: np.ndarray, digit_position: int) -> tuple[np.ndarray, int]:
	if digit_position == 1:
		bins = np.zeros(9, dtype=np.float64)
		for value in values:
			d1, _ = _extract_digits(value)
			if d1 is None:
				continue
			if 1 <= d1 <= 9:
				bins[d1 - 1] += 1.0
	elif digit_position == 2:
		bins = np.zeros(10, dtype=np.float64)
		for value in values:
			_, d2 = _extract_digits(value)
			if d2 is None:
				continue
			if 0 <= d2 <= 9:
				bins[d2] += 1.0
	else:
		raise ValueError("digit_position deve ser 1 ou 2")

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
	row_sums = arr.sum(axis=1, keepdims=True)
	uniform = UNIFORM_1D if expected_dim == 9 else UNIFORM_2D
	for idx in range(arr.shape[0]):
		if row_sums[idx, 0] <= 0.0 or not np.isfinite(row_sums[idx, 0]):
			arr[idx, :] = uniform
		else:
			arr[idx, :] = arr[idx, :] / row_sums[idx, 0]
	return arr


def _build_regression_dataset(
	df: pd.DataFrame,
	*,
	area_encoder: dict[str, int],
	no_conta_1d_map: dict[str, int],
	periods_map: dict[tuple[str, str], int],
	min_lancamentos: int,
	aggregate_monthly: bool,
) -> dict[str, Any]:
	work = df.copy()
	work = work.loc[work["no_conta_5d"].notna() & work["area_depto"].notna()]

	if aggregate_monthly:
		work = work.loc[work["data_lancto"].notna()].copy()
		work["ano_mes"] = work["data_lancto"].dt.to_period("M").astype(str)
		group_cols = ["no_conta_5d", "area_depto", "ano_mes"]
	else:
		work["ano_mes"] = "score_full"
		group_cols = ["no_conta_5d", "area_depto"]

	feature_rows: list[dict[str, Any]] = []
	y_1d_list: list[np.ndarray] = []
	y_2d_list: list[np.ndarray] = []
	keys_rows: list[dict[str, Any]] = []

	for group_key, grp in work.groupby(group_cols, sort=False):
		if aggregate_monthly:
			no_conta_5d, area_depto, ano_mes = group_key
		else:
			no_conta_5d, area_depto = group_key
			ano_mes = "score_full"

		mont_values = pd.to_numeric(grp["mont_mi"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
		freq_1d, total_valid_1d = _extract_digit_frequencies(mont_values, digit_position=1)
		freq_2d, total_valid_2d = _extract_digit_frequencies(mont_values, digit_position=2)
		total_validos = min(total_valid_1d, total_valid_2d)

		if aggregate_monthly and int(min_lancamentos) > 0 and total_validos < int(min_lancamentos):
			continue

		if aggregate_monthly and total_validos == 0:
			continue

		if aggregate_monthly:
			month_num = int(str(ano_mes).split("-")[1])
		else:
			month_series = grp["data_lancto"].dt.month.dropna().to_numpy(dtype=np.int64, copy=False)
			month_num = int(np.median(month_series)) if month_series.size > 0 else 1

		no_conta_1d = str(no_conta_5d)[0] if len(str(no_conta_5d)) > 0 else "0"
		period_key = (str(no_conta_5d), str(area_depto))

		tipo_doc_hot_series = (
			pd.to_numeric(grp["tipo_doc_hot"], errors="coerce")
			if "tipo_doc_hot" in grp.columns
			else pd.Series(0.0, index=grp.index, dtype=np.float64)
		)
		mont_mi_z_series = (
			pd.to_numeric(grp["mont_mi_z"], errors="coerce")
			if "mont_mi_z" in grp.columns
			else pd.Series(0.0, index=grp.index, dtype=np.float64)
		)

		feature_rows.append(
			{
				"log_n_lancamentos": float(np.log1p(len(grp))),
				"pct_tipo_doc_auto": float(tipo_doc_hot_series.fillna(0.0).mean()),
				"media_mont_mi_z": float(mont_mi_z_series.fillna(0.0).mean()),
				"sin_mes": float(np.sin((2.0 * np.pi * float(month_num)) / 12.0)),
				"cos_mes": float(np.cos((2.0 * np.pi * float(month_num)) / 12.0)),
				"no_conta_1d_enc": float(no_conta_1d_map.get(no_conta_1d, OOV_ENCODER_VALUE)),
				"area_depto_enc": float(area_encoder.get(str(area_depto), OOV_ENCODER_VALUE)),
				"n_periodos_historico": float(periods_map.get(period_key, 0)),
			}
		)
		y_1d_list.append(freq_1d.astype(np.float64, copy=False))
		y_2d_list.append(freq_2d.astype(np.float64, copy=False))
		keys_rows.append(
			{
				"no_conta_5d": str(no_conta_5d),
				"area_depto": str(area_depto),
				"ano_mes": str(ano_mes),
				"no_conta_1d": str(no_conta_1d),
				"total_validos": int(total_validos),
			}
		)

	X_df = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
	keys_df = pd.DataFrame(keys_rows, columns=KEY_COLUMNS)
	y_1d = np.vstack(y_1d_list).astype(np.float64, copy=False) if y_1d_list else np.empty((0, 9), dtype=np.float64)
	y_2d = np.vstack(y_2d_list).astype(np.float64, copy=False) if y_2d_list else np.empty((0, 10), dtype=np.float64)
	return {
		"X_df": X_df,
		"y_1d": y_1d,
		"y_2d": y_2d,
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
		n_jobs=-1,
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
		pred_rows = []
		for _, row in keys_df.iterrows():
			pred_rows.append(
				_predict_fallback_freq(
					no_conta_5d=str(row["no_conta_5d"]),
					area_depto=str(row["area_depto"]),
					no_conta_1d=str(row["no_conta_1d"]),
					fallback_dict=fallback_dict,
					test_name=test_name,
				)
			)
		y_pred = np.vstack(pred_rows).astype(np.float64, copy=False) if pred_rows else np.empty_like(y_true)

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
) -> pd.DataFrame:
	if len(score_groups_dataset["X_df"]) == 0:
		return pd.DataFrame(
			columns=[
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
		)

	X_score = score_groups_dataset["X_df"][FEATURE_NAMES].to_numpy(dtype=np.float64, copy=False)
	keys_df = score_groups_dataset["keys_df"].reset_index(drop=True)
	y_obs_1d = score_groups_dataset["y_1d"]
	y_obs_2d = score_groups_dataset["y_2d"]

	pred_1d_model = None
	if model_1d is not None and model_1d_name in {"ridge", "random_forest"}:
		pred_1d_model = _postprocess_freq(model_1d.predict(X_score), expected_dim=9)

	pred_2d_model = None
	if model_2d is not None and model_2d_name in {"ridge", "random_forest"}:
		pred_2d_model = _postprocess_freq(model_2d.predict(X_score), expected_dim=10)

	rows: list[dict[str, Any]] = []
	for idx in range(len(keys_df)):
		row = keys_df.iloc[idx]
		no_conta_5d = str(row["no_conta_5d"])
		area_depto = str(row["area_depto"])
		no_conta_1d = str(row["no_conta_1d"])
		total_validos = int(row["total_validos"])
		fallback_available_for_key = f"{no_conta_5d}|{area_depto}" in fallback_dict["account_dept"]
		is_new_account = bool(not fallback_available_for_key)

		if total_validos == 0:
			rows.append(
				{
					"no_conta_5d": no_conta_5d,
					"area_depto": area_depto,
					"atipico": 0,
					"atipico_degree": 0.0,
					"mad_1d": 0.0,
					"mad_2d": 0.0,
					"mad_1d_norm": 0.0,
					"mad_2d_norm": 0.0,
					"is_fallback": True,
					"is_new_account": is_new_account,
				}
			)
			continue

		use_fallback_1d = pred_1d_model is None
		use_fallback_2d = pred_2d_model is None

		if use_fallback_1d:
			pred_1d = _predict_fallback_freq(
				no_conta_5d=no_conta_5d,
				area_depto=area_depto,
				no_conta_1d=no_conta_1d,
				fallback_dict=fallback_dict,
				test_name="1d",
			)
		else:
			pred_1d = pred_1d_model[idx, :]

		if use_fallback_2d:
			pred_2d = _predict_fallback_freq(
				no_conta_5d=no_conta_5d,
				area_depto=area_depto,
				no_conta_1d=no_conta_1d,
				fallback_dict=fallback_dict,
				test_name="2d",
			)
		else:
			pred_2d = pred_2d_model[idx, :]

		obs_1d = y_obs_1d[idx, :]
		obs_2d = y_obs_2d[idx, :]
		mad_1d = float(np.mean(np.abs(obs_1d - pred_1d)))
		mad_2d = float(np.mean(np.abs(obs_2d - pred_2d)))
		mad_1d_norm = mad_1d / max(float(threshold_1d), 1e-12)
		mad_2d_norm = mad_2d / max(float(threshold_2d), 1e-12)
		atipico_degree = (mad_1d_norm + mad_2d_norm) / 2.0
		atipico = int(atipico_degree > 1.0)

		rows.append(
			{
				"no_conta_5d": no_conta_5d,
				"area_depto": area_depto,
				"atipico": atipico,
				"atipico_degree": float(atipico_degree),
				"mad_1d": mad_1d,
				"mad_2d": mad_2d,
				"mad_1d_norm": float(mad_1d_norm),
				"mad_2d_norm": float(mad_2d_norm),
				"is_fallback": bool(use_fallback_1d or use_fallback_2d),
				"is_new_account": is_new_account,
			}
		)

	return pd.DataFrame(rows)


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
	area_encoder: dict[str, int],
	no_conta_1d_map: dict[str, int],
	periods_map: dict[tuple[str, str], int],
	fallback_dict: dict[str, Any],
	exceedance_rate_1d: float,
	exceedance_rate_2d: float,
	training_meta: dict[str, Any],
) -> None:
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	payload = {
		"model_1d": model_1d,
		"model_2d": model_2d,
		"model_1d_selected": model_1d_selected,
		"model_2d_selected": model_2d_selected,
		"threshold_1d": threshold_1d,
		"threshold_2d": threshold_2d,
		"threshold_combined": 1.0,
		"feature_names": feature_names,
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
		"scoring_granularity": "por_conta_depto_periodo_score_completo",
		"score_combination": "mean(mad_1d_norm, mad_2d_norm)",
		"freq_postprocessing": "clip[0,1]_renormalize_row_uniform_on_non_positive_or_non_finite_sum",
		"threshold_combined": 1.0,
		"feature_names": feature_names,
		"benford_universal_1d": BENFORD_UNIVERSAL_1D.astype(np.float64).tolist(),
		"benford_universal_2d": BENFORD_UNIVERSAL_2D.astype(np.float64).tolist(),
		"exceedance_rate_1d": float(exceedance_rate_1d),
		"exceedance_rate_2d": float(exceedance_rate_2d),
		"exceedance_note": (
			"Se exceedance_rate_1d >> exceedance_rate_2d, pode indicar splitting de valores "
			"mais do que ruido geral de distribuicao"
		),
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

	parser = argparse.ArgumentParser(description='Pipeline BenfordRegression: treino + score (padrao) ou apenas score com --score-only.')
	parser.add_argument("--score-only", action="store_true", help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.")
	args = parser.parse_args()
	main(score_only=args.score_only)
