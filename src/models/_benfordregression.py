from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json
import os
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
from sklearn.model_selection import KFold, cross_val_predict
from tqdm import tqdm

from config import (
	BENFORDREGRESSION_CONTAMINATION,
	BENFORDREGRESSION_DIGIT_BATCH_ROWS,
	BENFORDREGRESSION_MIN_LANCAMENTOS,
	BENFORDREGRESSION_RANDOM_STATE,
	BENFORDREGRESSION_RF_MAX_DEPTH,
	BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF,
	BENFORDREGRESSION_RF_N_ESTIMATORS,
	BENFORDREGRESSION_RIDGE_ALPHA,
	BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT,
	HOLDOUT_DIAGNOSTICS,
	N_JOBS,
	TEST_HOLDOUT_MONTHS,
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
# ver _build_feature_names).
BASE_FEATURE_NAMES = [
	"log_n_lancamentos",
	"pct_tipo_doc_auto",
	"media_mont_mi_z",
	"sin_mes",
	"cos_mes",
	"n_periodos_historico",
]
# E0[MAD | n, p_Benford] = media_d sqrt(2 p_d (1 - p_d) / (pi n)) = MAD_NULL_CONST / sqrt(n): valor esperado do MAD
# de um grupo com n digitos validos sob a hipotese nula (frequencias multinomiais com p = Benford; |f_d - p_d|
# ~ meia-normal). Validado por simulacao (erro < 0,5% para n >= 30, 1d e 2d). O MAD bruto cai com 1/sqrt(n):
# comparado a um quantil unico so marcaria grupos pequenos; a razao MAD / E0 tem a mesma escala para qualquer n.
MAD_NULL_CONST = {
	"1d": float(np.mean(np.sqrt(2.0 * BENFORD_UNIVERSAL_1D * (1.0 - BENFORD_UNIVERSAL_1D) / np.pi))),
	"2d": float(np.mean(np.sqrt(2.0 * BENFORD_UNIVERSAL_2D * (1.0 - BENFORD_UNIVERSAL_2D) / np.pi))),
}
# Faixas de total_validos (limites superiores inclusivos) so para o diagnostico da taxa K-fold por tamanho no meta.
N_BAND_EDGES_DIAGNOSTIC = (50, 100, 200, 500, 1000, 5000)
# Numero de folds do K-fold que gera os residuos fora da amostra usados nos thresholds (fixo por desenho:
# K=5; com menos grupos que K, K = numero de grupos).
OOF_N_SPLITS = 5
# Versao do contrato do artefato para o score-only. 2: threshold_final (quantil do degree OOF), thresholds
# 1d/2d de residuos K-fold, score por (conta, area, ano_mes) e digitos sempre de mont_mi bruto.
# 3: thresholds 1d/2d sobre a razao MAD / E0[MAD | n, p_Benford] (nao mais o MAD bruto); artefatos da versao 2
# (thresholds e recalibration.reference em MAD bruto) exigem retreino, tambem no --recalibrate.
SCORE_ONLY_SCHEMA_VERSION = 3
_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})
HOLDOUT_METHOD = "modelo auxiliar ajustado so no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses"
RETRAIN_HINT = "Reexecute o treino: python src/models/_benfordregression.py"
# MADs por grupo persistidos para --recalibrate (recalcula threshold_1d/2d/final sem retreino).
RECALIBRATION_SCHEMA_VERSION = 1
RECALIBRATION_RULE = (
	"t1 = quantil 1-contamination de reference['mad_ratio_1d'], t2 = idem de reference['mad_ratio_2d'] (razao "
	"MAD / E0[MAD | total_validos, p_Benford] dos residuos K-fold do dataset de ajuste; dentro da amostra se oof = "
	"False); threshold_final = quantil 1-contamination de mean(mad_ratio_1d / t1, mad_ratio_2d / t2); "
	"atipico_degree = degree / threshold_final; maior = mais atipico"
)
REGRESSOR_NAMES = ("ridge", "random_forest")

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
LOAD_COLUMNS = sorted(set(OUTPUT_COLUMNS + ["tipo_doc_hot"]))
# Digitos significativos (1o e 2o) de mont_mi, extraidos UMA vez por linha em _prepare_reference_keys (int8; -1 =
# invalido) e reaproveitados pelos datasets de treino, selecao e score (train_full herda os de train/test no concat).
DIGIT_COLUMNS = ("_benford_d1", "_benford_d2")
# Colunas lidas por _build_regression_dataset (o df.loc do filtro copia so estas).
DATASET_SOURCE_COLUMNS = ("no_conta_5d", "area_depto", "data_lancto", "mont_mi", "mont_mi_z", "tipo_doc_hot") + DIGIT_COLUMNS
# Colunas de cada grupo (conta, area, ano_mes) pontuado.
SCORE_GROUP_COLUMNS = [
	"no_conta_5d",
	"area_depto",
	"ano_mes",
	"total_validos",
	"atipico",
	"atipico_degree",
	"mad_1d",
	"mad_2d",
	"mad_1d_norm",
	"mad_2d_norm",
	"is_fallback",
	"is_new_account",
]


def main(score_only: bool = False, train_only: bool = False, recalibrate: bool = False) -> None:
	"""Padrao: treino (painel_train + painel_test) e depois score do painel_score.

	`score_only` pontua com o artefato existente; `train_only` so treina e persiste o artefato (nao le
	painel_score). `train_only` seguido de `score_only` equivale a execucao padrao. `recalibrate` recalcula os
	thresholds do artefato com a contamination do config (sem retreino, sem ler paineis).
	"""
	if sum(bool(flag) for flag in (score_only, train_only, recalibrate)) > 1:
		raise ValueError("score_only, train_only e recalibrate sao mutuamente exclusivos")
	if recalibrate:
		recalibrate_pipeline()
		return
	if score_only:
		score_pipeline()
		return
	train_pipeline()
	if train_only:
		return
	score_pipeline()


def train_pipeline() -> None:
	"""Treina em painel_train + painel_test e persiste o artefato; nao le painel_score (score em score_pipeline)."""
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

	with tqdm(total=total_steps, desc="Pipeline BenfordRegression", unit="etapa") as pbar:
		step_start = datetime.now()
		train_df, test_df = _load_panels()
		_log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_validate_required_columns(train_df, "painel_train")
		_validate_required_columns(test_df, "painel_test")
		_log_step(2, "validar colunas obrigatorias", step_start, "validacao_ok")
		pbar.update(1)

		step_start = datetime.now()
		train_df = _prepare_reference_keys(train_df)
		test_df = _prepare_reference_keys(test_df)
		train_rows_total = int(len(train_df) + len(test_df))
		_log_step(3, "preparar chaves de referencia", step_start, f"train_rows_total={train_rows_total}")
		pbar.update(1)

		step_start = datetime.now()
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		area_encoder, no_conta_1d_map = _build_label_encoders(train_full)
		periods_map = _build_periods_history_map(train_full)

		# Dataset do modelo final (train+test), com encoders e historico de periodos do treino completo.
		train_dataset = _build_regression_dataset(
			train_full,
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
		del train_full

		# Datasets da selecao fora da amostra: encoders e historico SO do painel_train (o painel_test e
		# featurizado como o score e featurizado pelo modelo final: historico conhecido antes do periodo).
		selection_train_dataset, selection_test_dataset = _build_selection_datasets(train_df, test_df)
		del train_df, test_df
		_log_step(
			4,
			"construir datasets de regressao",
			step_start,
			(
				f"train_full_groups={len(train_dataset['X_df'])}; "
				f"selection_train_groups={len(selection_train_dataset['X_df'])}; "
				f"selection_test_groups={len(selection_test_dataset['X_df'])}; "
				f"train_accounts_deptos={train_dataset['keys_df'][['no_conta_5d', 'area_depto']].drop_duplicates().shape[0]}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		feature_names = [str(col) for col in train_dataset["X_df"].columns]
		X_train = train_dataset["X_df"].to_numpy(dtype=np.float64, copy=False)

		# Selecao Ridge vs RF fora da amostra: ambos ajustados so no painel_train, R2 no painel_test.
		X_sel_train = selection_train_dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
		X_sel_test = selection_test_dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
		aux_1d, model_1d_name, r2_1d_ridge, r2_1d_rf = _train_and_select(
			X_sel_train, selection_train_dataset["y_1d"], X_sel_test, selection_test_dataset["y_1d"]
		)
		aux_2d, model_2d_name, r2_2d_ridge, r2_2d_rf = _train_and_select(
			X_sel_train, selection_train_dataset["y_2d"], X_sel_test, selection_test_dataset["y_2d"]
		)

		# Modelo final: o tipo escolhido e reajustado em train+test.
		model_1d = _fit_regressor(model_1d_name, X_train, train_dataset["y_1d"])
		model_2d = _fit_regressor(model_2d_name, X_train, train_dataset["y_2d"])

		# Thresholds a partir de residuos FORA DA AMOSTRA (K-fold com o tipo de modelo escolhido).
		thresholds = _compute_decision_thresholds(
			train_dataset,
			model_1d=model_1d,
			model_1d_name=model_1d_name,
			model_2d=model_2d,
			model_2d_name=model_2d_name,
			fallback_dict=fallback_dict,
		)
		threshold_1d = float(thresholds["threshold_1d"])
		threshold_2d = float(thresholds["threshold_2d"])
		threshold_final = float(thresholds["threshold_final"])
		if not thresholds["oof"]:
			_report_problem(
				(
					"AVISO BenfordRegression: menos de 2 grupos no dataset de treino; thresholds calculados com residuos "
					"dentro da amostra (sem K-fold)."
				),
				process_step="aviso - thresholds dentro da amostra",
				is_error=False,
			)
		_log_step(
			5,
			"selecionar (fora da amostra), reajustar em train+test e calibrar thresholds com residuos k-fold",
			step_start,
			(
				f"model_1d={model_1d_name}; model_2d={model_2d_name}; "
				f"r2_1d_ridge_holdout={r2_1d_ridge:.6f}; r2_1d_rf_holdout={r2_1d_rf:.6f}; "
				f"r2_2d_ridge_holdout={r2_2d_ridge:.6f}; r2_2d_rf_holdout={r2_2d_rf:.6f}; "
				f"threshold_1d={threshold_1d:.6f}; threshold_2d={threshold_2d:.6f}; threshold_final={threshold_final:.6f}; "
				f"oof_n_splits={thresholds['n_splits']}; oof_anomaly_rate={thresholds['oof_anomaly_rate']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		holdout_mads: dict[str, np.ndarray] | None = None
		if HOLDOUT_DIAGNOSTICS:
			holdout, holdout_mads = _compute_holdout_diagnostics(
				aux_1d=aux_1d,
				aux_1d_name=model_1d_name,
				aux_2d=aux_2d,
				aux_2d_name=model_2d_name,
				selection_train_dataset=selection_train_dataset,
				selection_test_dataset=selection_test_dataset,
			)
			holdout_result = _format_holdout_log(holdout)
		else:
			holdout = _holdout_diagnostics_block(enabled=False)
			holdout_result = "diagnosticos desativados (HOLDOUT_DIAGNOSTICS=False)"
		selection_train_groups = int(len(selection_train_dataset["X_df"]))
		selection_test_groups = int(len(selection_test_dataset["X_df"]))
		del aux_1d, aux_2d, selection_train_dataset, selection_test_dataset
		_log_step(6, "diagnosticos fora da amostra (modelos da selecao, so painel_train)", step_start, holdout_result)
		pbar.update(1)

		step_start = datetime.now()
		_persist_model(
			model_1d=model_1d,
			model_2d=model_2d,
			model_1d_selected=model_1d_name,
			model_2d_selected=model_2d_name,
			r2_1d_ridge=r2_1d_ridge,
			r2_1d_rf=r2_1d_rf,
			r2_2d_ridge=r2_2d_ridge,
			r2_2d_rf=r2_2d_rf,
			thresholds=thresholds,
			holdout_diagnostics=holdout,
			train_groups=int(len(train_dataset["X_df"])),
			selection_train_groups=selection_train_groups,
			test_groups=selection_test_groups,
			train_rows_total=train_rows_total,
			feature_names=feature_names,
			area_encoder=area_encoder,
			no_conta_1d_map=no_conta_1d_map,
			periods_map=periods_map,
			fallback_dict=fallback_dict,
			training_meta=training_meta,
			recalibration=_build_recalibration(thresholds, holdout_mads),
		)
		_log_step(7, "persistir modelo", step_start, f"modelo={MODEL_PATH.name}; meta={MODEL_META_PATH.name}")
		pbar.update(1)

	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")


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
		threshold_1d = float(payload["threshold_1d"])
		threshold_2d = float(payload["threshold_2d"])
		threshold_final = float(payload["threshold_final"])
		_log_step(
			1,
			"carregar artefato treinado",
			step_start,
			(
				f"modelo={MODEL_PATH.name}; model_1d={payload['model_1d_selected']}; model_2d={payload['model_2d_selected']}; "
				f"threshold_1d={threshold_1d:.6f}; threshold_2d={threshold_2d:.6f}; threshold_final={threshold_final:.6f}; "
				f"periods_map={len(payload['periods_map'])}; treinado_em={meta.get('created_at')}"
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
		score_groups_df, score_counts = _score_panel_from_payload(score_df, payload)
		stats_groups = _compute_degree_stats(score_groups_df["atipico_degree"].to_numpy(dtype=np.float64, copy=False))
		_log_step(
			3,
			"construir dataset de score por (conta, area, mes) e calcular MAD",
			step_start,
			_format_counts(score_counts) + f"; atipico_degree_p95={stats_groups['p95']:.6f}; atipico_degree_p99={stats_groups['p99']:.6f}",
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df, score_rows_after_merge = _merge_group_scores(score_df, score_groups_df)
		anomaly_rows_before_filter = int((result_df["atipico"] == 1).sum())
		# So as linhas atipicas sao enriquecidas (o merge com o dict_iqr e por linha; mesma saida, sem copiar o painel).
		result_df = result_df.loc[result_df["atipico"] == 1]
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			global_avg=float(meta["global_avg"]),
			global_median=float(meta["global_median"]),
		)
		result_df = result_df[OUTPUT_COLUMNS].copy()
		_log_step(4, "propagar scores, enriquecer e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		all_stats = _compute_degree_stats(pd.to_numeric(score_groups_df["atipico_degree"], errors="coerce").to_numpy(dtype=np.float64, copy=False))
		anomaly_stats = _compute_degree_stats(
			score_groups_df.loc[score_groups_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float64, copy=False)
		)
		scored_mask = score_groups_df["total_validos"].to_numpy(dtype=np.int64) >= int(BENFORDREGRESSION_MIN_LANCAMENTOS) if len(score_groups_df) > 0 else np.zeros((0,), dtype=bool)
		exceedance_rate_1d = float((score_groups_df.loc[scored_mask, "mad_1d_norm"] > 1.0).mean()) if bool(np.any(scored_mask)) else 0.0
		exceedance_rate_2d = float((score_groups_df.loc[scored_mask, "mad_2d_norm"] > 1.0).mean()) if bool(np.any(scored_mask)) else 0.0
		anomaly_groups = int((score_groups_df["atipico"] == 1).sum()) if len(score_groups_df) > 0 else 0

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
				"threshold_final": threshold_final,
				"score_rows": int(len(score_df)),
				"score_rows_after_merge": int(score_rows_after_merge),
				"anomaly_rows": anomaly_rows_before_filter,
				"anomaly_groups": anomaly_groups,
				"exceedance_rate_1d": exceedance_rate_1d,
				"exceedance_rate_2d": exceedance_rate_2d,
				**score_counts,
				"artifact_created_at": meta.get("created_at"),
			},
		)

		_save_outputs(result_df)
		_log_step(5, "salvar saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")
	print(f"Score (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def recalibrate_pipeline() -> None:
	"""Recalcula threshold_1d/2d/final (e o bloco holdout) com a BENFORDREGRESSION_CONTAMINATION do config, sem retreinar.

	Le so o artefato (payload + meta; nenhum painel), aplica _thresholds_from_ratios as razoes MAD / E0 por grupo
	persistidas no treino e regrava payload e meta atomicamente. Contamination igual a do artefato: no-op. Artefato
	anterior a SCORE_ONLY_SCHEMA_VERSION (reference em MAD bruto): RuntimeError pedindo retreino.
	"""
	logger = get_general_logger(__file__)
	step_start = datetime.now()
	process_step = "recalibrate - recalcular thresholds com a contamination do config"
	for path in [MODEL_PATH, MODEL_META_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	payload = dict(joblib.load(MODEL_PATH))
	recalibration = payload.get("recalibration")
	if not isinstance(recalibration, dict) or recalibration.get("schema_version") != RECALIBRATION_SCHEMA_VERSION:
		found = recalibration.get("schema_version") if isinstance(recalibration, dict) else None
		message = (
			f"Artefato {MODEL_PATH} sem dados de recalibracao (recalibration.schema_version={found}, exigido "
			f"{RECALIBRATION_SCHEMA_VERSION}). {RETRAIN_HINT}"
		)
		_report_problem(f"ERRO: {message}", process_step=process_step, is_error=True)
		raise RuntimeError(message)
	try:
		artifact_version = int(payload.get("score_only_schema_version", 0))
	except (TypeError, ValueError):
		artifact_version = 0
	if artifact_version < SCORE_ONLY_SCHEMA_VERSION:
		message = (
			f"Artefato {MODEL_PATH} com score_only_schema_version={artifact_version} (exigido >= {SCORE_ONLY_SCHEMA_VERSION}): "
			f"thresholds sobre o MAD bruto, sem a normalizacao por E0[MAD | n]. {RETRAIN_HINT}"
		)
		_report_problem(f"ERRO: {message}", process_step=process_step, is_error=True)
		raise RuntimeError(message)
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)
	old_contamination = float(payload["contamination"])
	new_contamination = float(BENFORDREGRESSION_CONTAMINATION)
	old_threshold = float(payload["threshold_final"])
	if new_contamination == old_contamination:
		print(
			f"Recalibracao: contamination do config ({new_contamination}) igual a do artefato; nada a recalibrar "
			f"(threshold_final={old_threshold:.6f})"
		)
		log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=step_start, end_time=datetime.now(), result={"status": "no-op", "contamination": new_contamination, "threshold_final": old_threshold})
		return

	reference = recalibration["reference"]
	thresholds = {
		**_thresholds_from_ratios(
			reference["mad_ratio_1d"], reference["mad_ratio_2d"], new_contamination, total_validos=recalibration.get("total_validos")
		),
		"oof": bool(recalibration["oof"]),
		"n_splits": int(recalibration["n_splits"]),
	}
	if recalibration.get("holdout") is not None:
		holdout = _holdout_from_ratios(recalibration["holdout"], new_contamination)
	else:
		holdout = {**dict(meta.get("holdout_diagnostics") or {}), "contamination": new_contamination}
	_require_finite(
		{
			"threshold_1d": thresholds["threshold_1d"],
			"threshold_2d": thresholds["threshold_2d"],
			"threshold_final": thresholds["threshold_final"],
			**_holdout_finite_values(holdout),
		}
	)
	payload["threshold_1d"] = float(thresholds["threshold_1d"])
	payload["threshold_2d"] = float(thresholds["threshold_2d"])
	payload["threshold_final"] = float(thresholds["threshold_final"])
	payload["contamination"] = new_contamination
	recalibrated_at = datetime.now().isoformat(timespec="seconds")
	meta.update(_threshold_meta(thresholds, holdout))
	meta.setdefault("parameters", {})["contamination"] = new_contamination
	meta["recalibrated_at"] = recalibrated_at
	meta["recalibration_history"] = list(meta.get("recalibration_history") or []) + [
		{
			"at": recalibrated_at,
			"contamination_anterior": old_contamination,
			"threshold_anterior": old_threshold,
			"contamination_nova": new_contamination,
			"threshold_novo": float(thresholds["threshold_final"]),
			"threshold_1d_novo": float(thresholds["threshold_1d"]),
			"threshold_2d_novo": float(thresholds["threshold_2d"]),
		}
	]
	_atomic_write_artifacts(payload, meta)
	result = {
		"status": "recalibrado",
		"contamination_anterior": old_contamination,
		"contamination_nova": new_contamination,
		"threshold_anterior": old_threshold,
		"threshold_novo": float(thresholds["threshold_final"]),
		"threshold_1d_novo": float(thresholds["threshold_1d"]),
		"threshold_2d_novo": float(thresholds["threshold_2d"]),
		"holdout_recalculado": recalibration.get("holdout") is not None,
	}
	log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=step_start, end_time=datetime.now(), result=result)
	print(
		f"Recalibrado: contamination {old_contamination} -> {new_contamination}; threshold_final {old_threshold:.6f} -> "
		f"{thresholds['threshold_final']:.6f}; threshold_1d={thresholds['threshold_1d']:.6f}; "
		f"threshold_2d={thresholds['threshold_2d']:.6f} ({MODEL_PATH})"
	)


def _atomic_write_artifacts(payload: dict[str, Any], meta: dict[str, Any]) -> None:
	"""Regrava payload e meta via arquivo temporario + os.replace (nunca deixa arquivo parcial)."""
	tmp_model = MODEL_PATH.with_name(MODEL_PATH.name + ".tmp")
	tmp_meta = MODEL_META_PATH.with_name(MODEL_META_PATH.name + ".tmp")
	try:
		joblib.dump(payload, tmp_model, compress="lz4")  # type: ignore[arg-type]
		with open(tmp_meta, "w", encoding="utf-8") as fp:
			json.dump(meta, fp, ensure_ascii=True, indent=2, allow_nan=False)
		os.replace(tmp_model, MODEL_PATH)
		os.replace(tmp_meta, MODEL_META_PATH)
	finally:
		for tmp in (tmp_model, tmp_meta):
			if tmp.exists():
				tmp.unlink()


def _report_problem(message: str, *, process_step: str, is_error: bool) -> None:
	"""Erro de validacao (stderr) ou aviso (stdout) impresso e registrado como evento JSON no log de execucao."""
	print(message, file=sys.stderr if is_error else sys.stdout)
	now = datetime.now()
	log_execution_event(
		get_general_logger(__file__),
		executed_file=__file__,
		process_step=process_step,
		start_time=now,
		end_time=now,
		result=message,
	)


def _format_counts(counts: dict[str, int]) -> str:
	return "; ".join(f"{key}={int(value)}" for key, value in counts.items())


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
	missing_meta = [key for key in ["global_avg", "global_median", "threshold_1d", "threshold_2d", "threshold_final"] if key not in meta]
	if schema_version < SCORE_ONLY_SCHEMA_VERSION or missing_meta:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only nesta versao "
			f"(score_only_schema_version={schema_version}; exigido >= {SCORE_ONLY_SCHEMA_VERSION}; ausentes={missing_meta}). "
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
		"threshold_final",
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
	payload["periods_map"] = _normalize_periods_map(payload.get("periods_map") or {})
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


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Paineis do treino (painel_train, painel_test); o painel_score so e lido no score_pipeline."""
	for path in [TRAIN_PATH, TEST_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH)


def _read_panel(path: Path) -> pd.DataFrame:
	available_columns = set(pq.ParquetFile(path).schema_arrow.names)
	selected_columns = [column for column in LOAD_COLUMNS if column in available_columns]
	return pd.read_parquet(path, engine="pyarrow", columns=selected_columns)


def _validate_required_columns(df: pd.DataFrame, label: str) -> None:
	"""Contrato de features: mont_mi BRUTO (fonte dos digitos) e mont_mi_z nos tres paineis, sem fallback."""
	required = ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "tipo_doc_hot", "mont_mi", "mont_mi_z"]
	missing = [col for col in required if col not in df.columns]
	if missing:
		message = (
			f"Colunas obrigatorias ausentes em {label}: {missing}. "
			"O BenfordRegression extrai os digitos de mont_mi BRUTO (nunca do winsorizado) e usa mont_mi_z "
			"(valor bruto na regua do treino); regenere os paineis com src/features.py."
		)
		_report_problem(message, process_step=f"validar colunas obrigatorias ({label})", is_error=True)
		raise KeyError(message)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	work = df.copy()
	work["no_conta_5d"] = work["no_conta_5d"].astype(str)
	work["no_conta_1d"] = work["no_conta_5d"].str[0]
	work["area_depto"] = work["area_depto"].fillna("AUTO").astype(str).str.strip().replace("", "AUTO")
	if "mont_mi" not in work.columns:
		raise KeyError("Coluna obrigatoria ausente para os digitos de Benford: mont_mi (bruto)")
	work["mont_mi"] = pd.to_numeric(work["mont_mi"], errors="coerce")
	if "mont_mi_z" in work.columns:
		work["mont_mi_z"] = pd.to_numeric(work["mont_mi_z"], errors="coerce")
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	# mont_mi NaN -> sign ausente (nao "negative"): sem enriquecimento por sinal.
	sign = np.where(work["mont_mi"].ge(0), "positive", "negative").astype(object)
	sign[work["mont_mi"].isna().to_numpy()] = None
	work["sign"] = sign
	d1, d2 = _extract_leading_digits(work["mont_mi"].to_numpy(dtype=np.float64, na_value=np.nan))
	work[DIGIT_COLUMNS[0]] = d1.astype(np.int8)
	work[DIGIT_COLUMNS[1]] = d2.astype(np.int8)
	return work


def _month_codes(data_lancto: pd.Series) -> tuple[np.ndarray, np.ndarray]:
	"""(codigo inteiro do mes-calendario, mascara NaT); codigo = meses desde 1970-01 (datetime64[M])."""
	dates = pd.to_datetime(data_lancto, errors="coerce").to_numpy(dtype="datetime64[ns]")
	nat = np.isnat(dates)
	return dates.astype("datetime64[M]").astype(np.int64), nat


def _month_code_labels(codes: np.ndarray) -> np.ndarray:
	"""Rotulo "AAAA-MM" (o mesmo de Period("M").astype(str)) de cada codigo, formatado so para os meses unicos."""
	codes = np.asarray(codes, dtype=np.int64).reshape(-1)
	if codes.size == 0:
		return np.empty((0,), dtype=object)
	uniq, inverse = np.unique(codes, return_inverse=True)
	labels = np.array([str(np.datetime64(int(code), "M")) for code in uniq], dtype=object)
	return labels[inverse.reshape(-1)]


def _ano_mes(data_lancto: pd.Series) -> pd.Series:
	"""Mes do lancamento (AAAA-MM), a mesma chave de grupo do dataset de regressao; NaT -> None."""
	codes, nat = _month_codes(data_lancto)
	labels = _month_code_labels(codes)
	labels[nat] = None
	return pd.Series(labels, index=data_lancto.index, dtype=object)


def _build_label_encoders(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
	areas = sorted(train_df["area_depto"].dropna().astype(str).unique().tolist())
	area_encoder = {area: idx for idx, area in enumerate(areas)}
	no_conta_1d_map = {str(d): (d - 1) for d in range(1, 10)}
	return area_encoder, no_conta_1d_map


def _build_periods_history_map(df: pd.DataFrame) -> dict[tuple[str, str], int]:
	work = df.loc[df["data_lancto"].notna(), ["no_conta_5d", "area_depto", "data_lancto"]]
	month_code = pd.Series(_month_codes(work["data_lancto"])[0], index=work.index)
	grouped = month_code.groupby([work["no_conta_5d"], work["area_depto"]], sort=False, dropna=False).nunique()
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


def _extract_leading_digits(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Primeiro e segundo digitos significativos de cada valor, vetorizado e exato.

	Usa a representacao decimal mais curta de cada float (a mesma de str(float)): a sequencia de digitos
	significativos e a mantissa sem ponto e sem zeros a esquerda; o expoente nao altera os digitos. O sinal
	e ignorado. Valor com um unico digito significativo tem segundo digito 0 (ex.: 5 -> (5, 0); 0.0045 ->
	(4, 5)). Invalidos (NaN, inf, zero) recebem -1 nas duas posicoes.

	Em lotes de BENFORDREGRESSION_DIGIT_BATCH_ROWS linhas quando o valor e positivo e menor que o numero de
	valores; BENFORDREGRESSION_DIGIT_BATCH_ROWS <= 0 desativa os lotes (passada unica). O resultado nao depende
	do lote (cada valor e processado de forma independente).
	"""
	vals = np.asarray(values, dtype=np.float64).reshape(-1)
	if vals.size == 0:
		return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
	# Em lotes: as strings intermediarias ocupam ~170 bytes/linha (20M linhas -> >3 GB de uma vez).
	batch = int(BENFORDREGRESSION_DIGIT_BATCH_ROWS)
	if batch > 0 and vals.size > batch:
		d1 = np.empty(vals.size, dtype=np.int64)
		d2 = np.empty(vals.size, dtype=np.int64)
		for start in range(0, vals.size, batch):
			stop = min(start + batch, vals.size)
			d1[start:stop], d2[start:stop] = _extract_leading_digits(vals[start:stop])
		return d1, d2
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

	- digitos de mont_mi BRUTO: as colunas DIGIT_COLUMNS de _prepare_reference_keys (extraidos uma vez por linha);
	  sem elas, `_extract_leading_digits` aqui; frequencias por grupo via bincount;
	- mes como codigo inteiro (datetime64[M]); o rotulo AAAA-MM e formatado so para os grupos;
	- `log_n_lancamentos` usa total_validos (lancamentos com digito valido);
	- area_depto e no_conta_1d entram como one-hot com categorias fixadas pelos encoders do treino
	  (categoria desconhecida -> vetor nulo);
	- aggregate_monthly=True (treino e score do modulo): grupos (conta, area, ano_mes), linhas sem data
	  descartadas; min_lancamentos > 0 mantem so grupos com total_validos >= min_lancamentos, e
	  min_lancamentos = 0 mantem todos (inclusive sem digito valido, para contagem dos nao pontuados);
	- aggregate_monthly=False: um grupo (conta, area) sobre o painel inteiro, com ano_mes = "score_full"
	  (modo do score antigo; o pipeline do modulo nao usa mais, mantido para consumidores externos).
	"""
	feature_names = _build_feature_names(area_encoder, no_conta_1d_map)
	keep = df["no_conta_5d"].notna() & df["area_depto"].notna()
	if aggregate_monthly:
		keep &= df["data_lancto"].notna()
	work = df.loc[keep, [col for col in DATASET_SOURCE_COLUMNS if col in df.columns]]

	conta_arr = work["no_conta_5d"].astype(str).to_numpy()
	area_arr = work["area_depto"].astype(str).to_numpy()
	if aggregate_monthly:
		month_code_arr = _month_codes(work["data_lancto"])[0]
		group_frame = pd.DataFrame({"no_conta_5d": conta_arr, "area_depto": area_arr, "ano_mes": month_code_arr})
		group_cols = ["no_conta_5d", "area_depto", "ano_mes"]
	else:
		month_code_arr = None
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

	if all(col in work.columns for col in DIGIT_COLUMNS):
		d1 = work[DIGIT_COLUMNS[0]].to_numpy(dtype=np.int64)
		d2 = work[DIGIT_COLUMNS[1]].to_numpy(dtype=np.int64)
	else:
		d1, d2 = _extract_leading_digits(pd.to_numeric(work["mont_mi"], errors="coerce").to_numpy(dtype=np.float64, copy=False))
	valid = d1 >= 0
	total_validos = np.bincount(codes[valid], minlength=n_groups).astype(np.int64)
	counts_1d = np.bincount(codes[valid] * 9 + (d1[valid] - 1), minlength=n_groups * 9).reshape(n_groups, 9).astype(np.float64)
	counts_2d = np.bincount(codes[valid] * 10 + d2[valid], minlength=n_groups * 10).reshape(n_groups, 10).astype(np.float64)
	safe_total = np.where(total_validos > 0, total_validos, 1).astype(np.float64).reshape(-1, 1)
	y_1d = np.where(total_validos.reshape(-1, 1) > 0, counts_1d / safe_total, 0.0).astype(np.float64)
	y_2d = np.where(total_validos.reshape(-1, 1) > 0, counts_2d / safe_total, 0.0).astype(np.float64)

	if aggregate_monthly:
		keep_group = total_validos >= int(min_lancamentos) if int(min_lancamentos) > 0 else np.ones((n_groups,), dtype=bool)
		month_num = (month_code_arr[first_pos] % 12) + 1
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
	key_ano_mes = _month_code_labels(month_code_arr[first_pos]) if aggregate_monthly else np.full((n_groups,), "score_full", dtype=object)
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


def _build_regressor(model_name: str) -> Ridge | RandomForestRegressor:
	if model_name == "ridge":
		return Ridge(alpha=float(BENFORDREGRESSION_RIDGE_ALPHA), fit_intercept=True)
	if model_name == "random_forest":
		return RandomForestRegressor(
			n_estimators=int(BENFORDREGRESSION_RF_N_ESTIMATORS),
			max_depth=int(BENFORDREGRESSION_RF_MAX_DEPTH),
			min_samples_leaf=int(BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF),
			random_state=int(BENFORDREGRESSION_RANDOM_STATE),
			n_jobs=int(N_JOBS),
		)
	raise ValueError(f"Regressor desconhecido: {model_name}")


def _fit_regressor(model_name: str, X: np.ndarray, y: np.ndarray) -> Ridge | RandomForestRegressor | None:
	"""Ajusta o regressor do tipo informado (mesmos hiperparametros na selecao e no modelo final).

	"fallback_mean" (ou qualquer nome fora de REGRESSOR_NAMES) nao ajusta nada e devolve None.
	"""
	if model_name not in REGRESSOR_NAMES:
		return None
	model = _build_regressor(model_name)
	model.fit(X, y)
	return model


def _train_and_select(
	X_train: np.ndarray,
	y_train: np.ndarray,
	X_test: np.ndarray,
	y_test: np.ndarray,
) -> tuple[Ridge | RandomForestRegressor | None, str, float, float]:
	"""Selecao fora da amostra: Ridge e RF ajustados em (X_train, y_train), R2 em (X_test, y_test).

	Devolve o modelo escolhido AJUSTADO SO NO TREINO (o pipeline reajusta o tipo escolhido em train+test).
	Sem linhas de treino ou de teste nao ha evidencia fora da amostra: fallback_mean com R2 = -1.
	"""
	if X_train.shape[0] == 0 or y_train.shape[0] == 0:
		return None, "fallback_mean", -1.0, -1.0

	ridge = _fit_regressor("ridge", X_train, y_train)
	rf = _fit_regressor("random_forest", X_train, y_train)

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


def _build_selection_datasets(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
	"""Datasets (painel_train, painel_test) da selecao fora da amostra, com encoders/historico SO do painel_train."""
	area_encoder, no_conta_1d_map = _build_label_encoders(train_df)
	periods_map = _build_periods_history_map(train_df)
	datasets = []
	for df, label in ((train_df, "painel_train"), (test_df, "painel_test")):
		dataset = _build_regression_dataset(
			df,
			area_encoder=area_encoder,
			no_conta_1d_map=no_conta_1d_map,
			periods_map=periods_map,
			min_lancamentos=int(BENFORDREGRESSION_MIN_LANCAMENTOS),
			aggregate_monthly=True,
		)
		datasets.append(dataset)
	feature_names = [str(col) for col in datasets[0]["X_df"].columns]
	_validate_dataset_columns(datasets[1], feature_names, "painel_test")
	return datasets[0], datasets[1]


def _holdout_diagnostics_block(
	*,
	enabled: bool,
	threshold_train_only: dict[str, float] | None = None,
	threshold_test_calibrated: dict[str, float] | None = None,
	anomaly_rate_test: float | None = None,
	n_test: int | None = None,
) -> dict[str, Any]:
	"""Bloco holdout_diagnostics do meta; thresholds por teste ({"1d", "2d", "final"}); None quando desativado/indefinido."""
	threshold_delta_abs: dict[str, float] | None = None
	threshold_delta_rel: dict[str, float] | None = None
	threshold_stability_warning: bool | None = None
	if threshold_train_only is not None and threshold_test_calibrated is not None:
		threshold_delta_abs = {}
		threshold_delta_rel = {}
		for test_name in threshold_train_only:
			if test_name not in threshold_test_calibrated:
				continue
			reference = float(threshold_train_only[test_name])
			delta_abs = float(abs(reference - float(threshold_test_calibrated[test_name])))
			threshold_delta_abs[test_name] = delta_abs
			threshold_delta_rel[test_name] = float(delta_abs / abs(reference)) if abs(reference) > 0.0 else 0.0
		threshold_stability_warning = bool(
			any(value > float(BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT) for value in threshold_delta_rel.values())
		)
	return {
		"enabled": bool(enabled),
		"method": HOLDOUT_METHOD,
		"holdout_months": int(TEST_HOLDOUT_MONTHS),
		"threshold_train_only": None if threshold_train_only is None else {k: float(v) for k, v in threshold_train_only.items()},
		"threshold_test_calibrated": None if threshold_test_calibrated is None else {k: float(v) for k, v in threshold_test_calibrated.items()},
		"anomaly_rate_test": None if anomaly_rate_test is None else float(anomaly_rate_test),
		"contamination": float(BENFORDREGRESSION_CONTAMINATION),
		"threshold_delta_abs": threshold_delta_abs,
		"threshold_delta_rel": threshold_delta_rel,
		"threshold_stability_warning": threshold_stability_warning,
		"n_test": None if n_test is None else int(n_test),
		"granularity": (
			"grupos (no_conta_5d, area_depto, ano_mes) do painel_test com total_validos >= min_lancamentos; "
			"threshold_train_only = thresholds do auxiliar (1d/2d: quantil 1-contamination da razao MAD / E0[MAD | n] de "
			"residuos K-fold no painel_train; final: quantil do degree K-fold); threshold_test_calibrated = mesmos quantis no "
			"painel_test (final com os thresholds 1d/2d do auxiliar); anomaly_rate_test = fracao de grupos do painel_test com "
			"mean(r_1d / t1, r_2d / t2) > threshold_final do auxiliar"
		),
	}


def _format_holdout_log(holdout: dict[str, Any]) -> str:
	def _fmt(value: Any) -> str:
		if value is None:
			return "None"
		if isinstance(value, dict):
			return "/".join(f"{k}:{float(v):.6f}" for k, v in value.items())
		return f"{float(value):.6f}"

	parts = [f"{key}={_fmt(holdout.get(key))}" for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_rel"]]
	parts.append(f"threshold_stability_warning={holdout.get('threshold_stability_warning')}")
	parts.append(f"n_test={holdout.get('n_test')}")
	return "; ".join(parts)


def _oof_residual_mads(
	dataset: dict[str, Any],
	*,
	model_1d_name: str,
	model_2d_name: str,
) -> tuple[np.ndarray, np.ndarray, int] | None:
	"""MAD dos residuos de cada grupo com predicoes FORA DA AMOSTRA (K-fold, K = OOF_N_SPLITS).

	Regressor escolhido (ridge/random_forest): cross_val_predict com um regressor novo do MESMO tipo e
	hiperparametros. fallback_mean: frequencias de fallback construidas so com os folds de ajuste. Os mesmos
	folds (KFold embaralhado, semente BENFORDREGRESSION_RANDOM_STATE) servem aos testes 1d e 2d. Com menos de
	2 grupos nao ha K-fold possivel: devolve None.
	"""
	X = dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
	y_1d = np.asarray(dataset["y_1d"], dtype=np.float64)
	y_2d = np.asarray(dataset["y_2d"], dtype=np.float64)
	keys_df = dataset["keys_df"].reset_index(drop=True)
	n_splits = min(int(OOF_N_SPLITS), int(X.shape[0]))
	if n_splits < 2:
		return None
	cv = KFold(n_splits=n_splits, shuffle=True, random_state=int(BENFORDREGRESSION_RANDOM_STATE))
	mads: dict[str, np.ndarray] = {}
	for test_name, model_name, y_true in (("1d", model_1d_name, y_1d), ("2d", model_2d_name, y_2d)):
		if model_name in REGRESSOR_NAMES:
			pred = _postprocess_freq(cross_val_predict(_build_regressor(model_name), X, y_true, cv=cv), expected_dim=y_true.shape[1])
		else:
			pred = np.empty_like(y_true)
			for fit_idx, oof_idx in cv.split(X):
				fold_fallback = _build_fallback_dict(keys_df.iloc[fit_idx].reset_index(drop=True), y_1d[fit_idx], y_2d[fit_idx])
				pred[oof_idx] = _fallback_predictions(keys_df.iloc[oof_idx].reset_index(drop=True), fold_fallback, test_name)
		mads[test_name] = np.mean(np.abs(y_true - pred), axis=1).astype(np.float64, copy=False)
	return mads["1d"], mads["2d"], n_splits


def _combined_degree(mad_1d: np.ndarray, mad_2d: np.ndarray, threshold_1d: float, threshold_2d: float) -> np.ndarray:
	"""degree = mean(r_1d / t1, r_2d / t2) (piso 1e-12 nos thresholds); r = razao MAD / E0 de cada teste (_mad_ratio)."""
	return (np.asarray(mad_1d, dtype=np.float64) / max(float(threshold_1d), 1e-12) + np.asarray(mad_2d, dtype=np.float64) / max(float(threshold_2d), 1e-12)) / 2.0


def _compute_decision_thresholds(
	dataset: dict[str, Any],
	*,
	model_1d: Ridge | RandomForestRegressor | None,
	model_1d_name: str,
	model_2d: Ridge | RandomForestRegressor | None,
	model_2d_name: str,
	fallback_dict: dict[str, Any],
) -> dict[str, Any]:
	"""Thresholds de decisao a partir de residuos FORA DA AMOSTRA do dataset de ajuste.

	Cada MAD e normalizado pelo seu valor esperado sob a nula, r = MAD / E0[MAD | total_validos, p_Benford]
	(_mad_ratio): o MAD bruto cai com 1/sqrt(n) e um quantil unico so marcaria grupos pequenos.
	t1, t2 = quantil (1 - contamination) da razao K-fold de cada teste; degree_oof = mean(r_1d/t1, r_2d/t2);
	threshold_final = quantil (1 - contamination) de degree_oof. A regra do score e degree > threshold_final
	(atipico_degree = degree / threshold_final > 1), logo a taxa de grupos atipicos fora da amostra bate com
	contamination (oof_anomaly_rate). Com menos de 2 grupos (sem K-fold), usa os residuos dentro da amostra
	do modelo final (oof = False).
	"""
	oof = _oof_residual_mads(dataset, model_1d_name=model_1d_name, model_2d_name=model_2d_name)
	if oof is not None:
		mad_1d, mad_2d, n_splits = oof
	else:
		n_splits = 0
		X = dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
		mad_1d, mad_2d = (
			_compute_residual_mad(
				model=model,
				model_name=model_name,
				X=X,
				y_true=dataset[f"y_{test_name}"],
				keys_df=dataset["keys_df"],
				fallback_dict=fallback_dict,
				test_name=test_name,
			)
			for test_name, model, model_name in (("1d", model_1d, model_1d_name), ("2d", model_2d, model_2d_name))
		)
	total_validos = _dataset_total_validos(dataset)
	ratio_1d = _mad_ratio(mad_1d, total_validos, "1d")
	ratio_2d = _mad_ratio(mad_2d, total_validos, "2d")
	return {
		**_thresholds_from_ratios(ratio_1d, ratio_2d, BENFORDREGRESSION_CONTAMINATION, total_validos=total_validos),
		"oof": oof is not None,
		"n_splits": int(n_splits),
		# Razoes MAD / E0 por grupo de onde saem os thresholds (persistidas no bloco recalibration do payload).
		"mad_ratio_1d": ratio_1d,
		"mad_ratio_2d": ratio_2d,
		"total_validos": total_validos,
	}


def _dataset_total_validos(dataset: dict[str, Any]) -> np.ndarray:
	"""total_validos (digitos validos) de cada grupo do dataset de regressao, na ordem das linhas."""
	return pd.to_numeric(dataset["keys_df"]["total_validos"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)


def _expected_null_mad(total_validos: np.ndarray, test_name: str) -> np.ndarray:
	"""E0[MAD | n, p_Benford] = MAD_NULL_CONST[test] / sqrt(n) (n < 1 tratado como 1: grupo nao pontuado)."""
	n = np.maximum(np.asarray(total_validos, dtype=np.float64), 1.0)
	return float(MAD_NULL_CONST[test_name]) / np.sqrt(n)


def _mad_ratio(mad: np.ndarray, total_validos: np.ndarray, test_name: str) -> np.ndarray:
	"""Razao MAD / E0[MAD | n, p_Benford]: ~1 sob a nula para qualquer n; > 1 = desvio alem do ruido amostral."""
	return (np.asarray(mad, dtype=np.float64) / _expected_null_mad(total_validos, test_name)).astype(np.float64, copy=False)


def _thresholds_from_ratios(
	ratio_1d: np.ndarray,
	ratio_2d: np.ndarray,
	contamination: float,
	*,
	total_validos: np.ndarray | None = None,
) -> dict[str, Any]:
	"""threshold_1d/2d/final, n_groups e oof_anomaly_rate a partir das razoes MAD / E0 por grupo (treino e
	--recalibrate). Com total_validos, tambem a taxa K-fold por faixa de tamanho (oof_anomaly_rate_by_n, diagnostico)."""
	threshold_1d = _quantile_threshold(ratio_1d, contamination)
	threshold_2d = _quantile_threshold(ratio_2d, contamination)
	degree = _combined_degree(ratio_1d, ratio_2d, threshold_1d, threshold_2d)
	threshold_final = _quantile_threshold(degree, contamination)
	finite = np.isfinite(degree)
	flagged = degree > max(threshold_final, 1e-12)
	oof_anomaly_rate = float(flagged[finite].mean()) if np.any(finite) else 0.0
	out = {
		"threshold_1d": float(threshold_1d),
		"threshold_2d": float(threshold_2d),
		"threshold_final": float(threshold_final),
		"n_groups": int(len(degree)),
		"oof_anomaly_rate": oof_anomaly_rate,
	}
	if total_validos is not None:
		out["oof_anomaly_rate_by_n"] = _rate_by_n_band(flagged, finite, np.asarray(total_validos, dtype=np.int64))
	return out


def _rate_by_n_band(flagged: np.ndarray, finite: np.ndarray, total_validos: np.ndarray) -> dict[str, dict[str, float]]:
	"""{faixa de total_validos: {groups, anomaly_rate}} (faixas N_BAND_EDGES_DIAGNOSTIC; vazias omitidas)."""
	if total_validos.shape != flagged.shape:
		return {}
	edges = list(N_BAND_EDGES_DIAGNOSTIC)
	band = np.searchsorted(np.asarray(edges, dtype=np.int64), total_validos, side="left")
	out: dict[str, dict[str, float]] = {}
	for b in range(len(edges) + 1):
		mask = (band == b) & finite
		if not np.any(mask):
			continue
		label = f"<={edges[b]}" if b == 0 else (f"{edges[b - 1] + 1}-{edges[b]}" if b < len(edges) else f">{edges[-1]}")
		out[label] = {"groups": int(mask.sum()), "anomaly_rate": float(flagged[mask].mean())}
	return out


def _compute_holdout_diagnostics(
	*,
	aux_1d: Ridge | RandomForestRegressor | None,
	aux_1d_name: str,
	aux_2d: Ridge | RandomForestRegressor | None,
	aux_2d_name: str,
	selection_train_dataset: dict[str, Any],
	selection_test_dataset: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
	"""Diagnostico fora da amostra com os modelos da selecao (tipo escolhido, ajustado SO no painel_train).

	Os thresholds do auxiliar seguem a mesma regra do modelo final (_compute_decision_thresholds: K-fold no
	painel_train); o painel_test e pontuado pelos auxiliares (sem ajuste extra de regressores). Com
	fallback_mean, as frequencias de fallback vem so do painel_train. Os auxiliares sao descartados pelo pipeline.
	Devolve (bloco, razoes MAD / E0 do auxiliar para o --recalibrate: aux_ratio_1d/2d K-fold no painel_train e
	test_ratio_1d/2d no painel_test; None se o painel_train nao tem grupos).
	"""
	if len(selection_train_dataset["X_df"]) == 0:
		return _holdout_diagnostics_block(enabled=True, n_test=int(len(selection_test_dataset["X_df"]))), None
	fallback_train_only = _build_fallback_dict(selection_train_dataset["keys_df"], selection_train_dataset["y_1d"], selection_train_dataset["y_2d"])
	aux = _compute_decision_thresholds(
		selection_train_dataset,
		model_1d=aux_1d,
		model_1d_name=aux_1d_name,
		model_2d=aux_2d,
		model_2d_name=aux_2d_name,
		fallback_dict=fallback_train_only,
	)
	models = {"1d": (aux_1d, aux_1d_name), "2d": (aux_2d, aux_2d_name)}
	mad_test = {
		test_name: np.asarray(
			_compute_residual_mad(
				model=models[test_name][0],
				model_name=models[test_name][1],
				X=selection_test_dataset["X_df"].to_numpy(dtype=np.float64, copy=False),
				y_true=selection_test_dataset[f"y_{test_name}"],
				keys_df=selection_test_dataset["keys_df"],
				fallback_dict=fallback_train_only,
				test_name=test_name,
			),
			dtype=np.float64,
		)
		for test_name in ("1d", "2d")
	}
	test_total_validos = _dataset_total_validos(selection_test_dataset)
	holdout_ratios = {
		"aux_ratio_1d": np.asarray(aux["mad_ratio_1d"], dtype=np.float64),
		"aux_ratio_2d": np.asarray(aux["mad_ratio_2d"], dtype=np.float64),
		"test_ratio_1d": _mad_ratio(mad_test["1d"], test_total_validos, "1d"),
		"test_ratio_2d": _mad_ratio(mad_test["2d"], test_total_validos, "2d"),
	}
	return _holdout_from_ratios(holdout_ratios, BENFORDREGRESSION_CONTAMINATION), holdout_ratios


def _holdout_from_ratios(holdout_ratios: dict[str, np.ndarray], contamination: float) -> dict[str, Any]:
	"""Bloco holdout_diagnostics a partir das razoes MAD / E0 do auxiliar (treino e --recalibrate usam esta funcao)."""
	aux = _thresholds_from_ratios(holdout_ratios["aux_ratio_1d"], holdout_ratios["aux_ratio_2d"], contamination)
	threshold_train_only = {"1d": aux["threshold_1d"], "2d": aux["threshold_2d"], "final": aux["threshold_final"]}
	mad_test = {"1d": np.asarray(holdout_ratios["test_ratio_1d"], dtype=np.float64), "2d": np.asarray(holdout_ratios["test_ratio_2d"], dtype=np.float64)}
	n_test = int(len(mad_test["1d"]))
	if n_test == 0:
		return _holdout_diagnostics_block(enabled=True, threshold_train_only=threshold_train_only, n_test=0)
	# Mesma regra de decisao de _score_groups: mean(r_1d/t1, r_2d/t2) > threshold_final.
	degree_test = _combined_degree(mad_test["1d"], mad_test["2d"], aux["threshold_1d"], aux["threshold_2d"])
	threshold_test_calibrated = {
		"1d": _quantile_threshold(mad_test["1d"], contamination),
		"2d": _quantile_threshold(mad_test["2d"], contamination),
		"final": _quantile_threshold(degree_test, contamination),
	}
	finite = np.isfinite(degree_test)
	anomaly_rate_test = float((degree_test[finite] > max(aux["threshold_final"], 1e-12)).mean()) if np.any(finite) else None
	return _holdout_diagnostics_block(
		enabled=True,
		threshold_train_only=threshold_train_only,
		threshold_test_calibrated=threshold_test_calibrated,
		anomaly_rate_test=anomaly_rate_test,
		n_test=n_test,
	)


def _build_recalibration(thresholds: dict[str, Any], holdout_ratios: dict[str, np.ndarray] | None) -> dict[str, Any]:
	"""Bloco `recalibration` do payload: razoes MAD / E0 por grupo (float64) de onde saem threshold_1d/2d/final e o holdout.

	reference tem so as duas distribuicoes (mad_ratio_1d, mad_ratio_2d): analyze_contamination reconstroi o degree
	com _combined_degree/_quantile_threshold deste modulo. total_validos (fora de reference) so alimenta o
	diagnostico da taxa por faixa de tamanho.
	"""
	return {
		"schema_version": RECALIBRATION_SCHEMA_VERSION,
		"degree_orientation": "maior = mais atipico",
		"reference": {
			"mad_ratio_1d": np.asarray(thresholds["mad_ratio_1d"], dtype=np.float64),
			"mad_ratio_2d": np.asarray(thresholds["mad_ratio_2d"], dtype=np.float64),
		},
		"total_validos": np.asarray(thresholds["total_validos"], dtype=np.int64),
		"mad_null_const": dict(MAD_NULL_CONST),
		"rule": RECALIBRATION_RULE,
		"holdout": None if holdout_ratios is None else {key: np.asarray(value, dtype=np.float64) for key, value in holdout_ratios.items()},
		"oof": bool(thresholds["oof"]),
		"n_splits": int(thresholds["n_splits"]),
	}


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
	threshold_final: float = 1.0,
) -> pd.DataFrame:
	"""Score por grupo, vetorizado.

	r = MAD / E0[MAD | total_validos, p_Benford] de cada teste (_mad_ratio); mad_*_norm = r / threshold_*;
	degree = mean(mad_1d_norm, mad_2d_norm); atipico_degree = degree / threshold_final e
	atipico = atipico_degree > 1 (equivale a degree > threshold_final). threshold_final = 1.0 reproduz a regra
	sem o quantil final (so para chamadas que nao o informam).
	Grupos com total_validos == 0 ou total_validos < min_lancamentos nao sao pontuados
	(atipico=0, atipico_degree=0, is_fallback=True): os thresholds sao calibrados em grupos
	com pelo menos BENFORDREGRESSION_MIN_LANCAMENTOS lancamentos validos.
	is_new_account: par (conta, area) sem grupo mensal no treino (fora do fallback_dict por conta+area).
	"""
	if len(score_groups_dataset["X_df"]) == 0:
		return pd.DataFrame(columns=SCORE_GROUP_COLUMNS)

	X_score = score_groups_dataset["X_df"].to_numpy(dtype=np.float64, copy=False)
	keys_df = score_groups_dataset["keys_df"].reset_index(drop=True)
	y_obs_1d = np.asarray(score_groups_dataset["y_1d"], dtype=np.float64)
	y_obs_2d = np.asarray(score_groups_dataset["y_2d"], dtype=np.float64)

	conta = keys_df["no_conta_5d"].astype(str).to_numpy()
	area = keys_df["area_depto"].astype(str).to_numpy()
	total_validos = pd.to_numeric(keys_df["total_validos"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
	account_dept = fallback_dict["account_dept"]
	is_new_account = np.array([f"{c}|{a}" not in account_dept for c, a in zip(conta, area)], dtype=bool)

	use_fallback_1d = not (model_1d is not None and model_1d_name in REGRESSOR_NAMES)
	use_fallback_2d = not (model_2d is not None and model_2d_name in REGRESSOR_NAMES)
	pred_1d = _fallback_predictions(keys_df, fallback_dict, "1d") if use_fallback_1d else _postprocess_freq(model_1d.predict(X_score), expected_dim=9)
	pred_2d = _fallback_predictions(keys_df, fallback_dict, "2d") if use_fallback_2d else _postprocess_freq(model_2d.predict(X_score), expected_dim=10)

	mad_1d = np.mean(np.abs(y_obs_1d - pred_1d), axis=1)
	mad_2d = np.mean(np.abs(y_obs_2d - pred_2d), axis=1)
	mad_1d_norm = _mad_ratio(mad_1d, total_validos, "1d") / max(float(threshold_1d), 1e-12)
	mad_2d_norm = _mad_ratio(mad_2d, total_validos, "2d") / max(float(threshold_2d), 1e-12)
	atipico_degree = ((mad_1d_norm + mad_2d_norm) / 2.0) / max(float(threshold_final), 1e-12)

	unscored = (total_validos == 0) | (total_validos < int(min_lancamentos))
	for arr in (mad_1d, mad_2d, mad_1d_norm, mad_2d_norm, atipico_degree):
		arr[unscored] = 0.0
	atipico = (atipico_degree > 1.0).astype(np.int64)
	is_fallback = np.where(unscored, True, bool(use_fallback_1d or use_fallback_2d))

	return pd.DataFrame(
		{
			"no_conta_5d": conta.astype(object),
			"area_depto": area.astype(object),
			"ano_mes": keys_df["ano_mes"].astype(object).to_numpy(),
			"total_validos": total_validos,
			"atipico": atipico,
			"atipico_degree": atipico_degree.astype(np.float64),
			"mad_1d": mad_1d.astype(np.float64),
			"mad_2d": mad_2d.astype(np.float64),
			"mad_1d_norm": mad_1d_norm.astype(np.float64),
			"mad_2d_norm": mad_2d_norm.astype(np.float64),
			"is_fallback": is_fallback.astype(bool),
			"is_new_account": is_new_account,
		},
		columns=SCORE_GROUP_COLUMNS,
	)


def _score_panel(
	score_df: pd.DataFrame,
	*,
	model_1d: Any | None,
	model_1d_name: str,
	model_2d: Any | None,
	model_2d_name: str,
	threshold_1d: float,
	threshold_2d: float,
	threshold_final: float,
	fallback_dict: dict[str, Any],
	area_encoder: dict[str, int],
	no_conta_1d_map: dict[str, int],
	periods_map: dict[tuple[str, str], int],
	feature_names: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
	"""Pontua o painel (ja preparado) por (conta, area, ano_mes), como no treino, e devolve (grupos, contagens)."""
	dataset = _build_regression_dataset(
		score_df,
		area_encoder=area_encoder,
		no_conta_1d_map=no_conta_1d_map,
		periods_map=periods_map,
		min_lancamentos=0,
		aggregate_monthly=True,
	)
	_validate_dataset_columns(dataset, feature_names, "painel_score")
	groups_df = _score_groups(
		score_groups_dataset=dataset,
		model_1d=model_1d,
		model_1d_name=model_1d_name,
		model_2d=model_2d,
		model_2d_name=model_2d_name,
		threshold_1d=threshold_1d,
		threshold_2d=threshold_2d,
		fallback_dict=fallback_dict,
		min_lancamentos=int(BENFORDREGRESSION_MIN_LANCAMENTOS),
		threshold_final=threshold_final,
	)
	zero_validos, below_min = _count_unscored_groups(dataset["keys_df"], int(BENFORDREGRESSION_MIN_LANCAMENTOS))
	n_groups = int(len(groups_df))
	scored = n_groups - zero_validos - below_min
	rows_no_date = int(pd.to_datetime(score_df["data_lancto"], errors="coerce").isna().sum()) if len(score_df) > 0 else 0
	counts = {
		"score_groups": n_groups,
		"score_groups_scored": int(scored),
		"score_groups_fallback": int(groups_df["is_fallback"].sum()) if n_groups > 0 else 0,
		"score_groups_zero_validos": int(zero_validos),
		"score_groups_below_min": int(below_min),
		"score_groups_new_account": int(groups_df["is_new_account"].sum()) if n_groups > 0 else 0,
		"score_rows_no_date": rows_no_date,
		"atipico_groups": int((groups_df["atipico"] == 1).sum()) if n_groups > 0 else 0,
	}
	return groups_df, counts


def _score_panel_from_payload(score_df: pd.DataFrame, payload: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
	"""_score_panel com os objetos do artefato (payload ja normalizado por _load_score_artifacts)."""
	return _score_panel(
		score_df,
		model_1d=payload["model_1d"],
		model_1d_name=str(payload["model_1d_selected"]),
		model_2d=payload["model_2d"],
		model_2d_name=str(payload["model_2d_selected"]),
		threshold_1d=float(payload["threshold_1d"]),
		threshold_2d=float(payload["threshold_2d"]),
		threshold_final=float(payload["threshold_final"]),
		fallback_dict=payload["fallback_dict"],
		area_encoder=payload["area_encoder"],
		no_conta_1d_map=payload["no_conta_1d_map"],
		periods_map=payload["periods_map"],
		feature_names=[str(col) for col in payload["feature_names"]],
	)


def _merge_group_scores(score_df: pd.DataFrame, score_groups_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
	"""Cada lancamento herda o score do grupo (conta, area, ano_mes) do SEU mes; sem data ou grupo nao pontuado -> 0."""
	merge_cols = [
		"no_conta_5d",
		"area_depto",
		"ano_mes",
		"atipico",
		"atipico_degree",
		"mad_1d",
		"mad_2d",
		"mad_1d_norm",
		"mad_2d_norm",
		"is_fallback",
		"is_new_account",
	]
	work = score_df.copy()
	work["ano_mes"] = _ano_mes(work["data_lancto"])
	result_df = work.merge(
		score_groups_df[merge_cols],
		on=["no_conta_5d", "area_depto", "ano_mes"],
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
	for col in ["atipico_degree", "mad_1d", "mad_2d", "mad_1d_norm", "mad_2d_norm"]:
		result_df[col] = pd.to_numeric(result_df[col], errors="coerce").fillna(0.0)
	result_df["is_fallback"] = result_df["is_fallback"].astype("boolean").fillna(True).astype(bool)
	result_df["is_new_account"] = result_df["is_new_account"].astype("boolean").fillna(False).astype(bool)
	return result_df, score_rows_after_merge


def score_rows_atipico_degree(score_df: pd.DataFrame, payload: dict[str, Any]) -> np.ndarray:
	"""atipico_degree de cada linha de score_df (mesma ordem), como no pipeline: grupo (conta, area, ano_mes).

	Para consumidores externos (ex.: analyze_contamination) com o payload do joblib: aceita periods_map em
	"conta|area" ou tupla. Linhas sem data ou de grupos nao pontuados recebem 0.0.
	"""
	normalized = dict(payload)
	normalized["periods_map"] = _normalize_periods_map(payload.get("periods_map") or {})
	normalized["area_encoder"] = {str(k): int(v) for k, v in (payload.get("area_encoder") or {}).items()}
	normalized["no_conta_1d_map"] = {str(k): int(v) for k, v in (payload.get("no_conta_1d_map") or {}).items()}
	prepared = _prepare_reference_keys(score_df.reset_index(drop=True))
	groups_df, _ = _score_panel_from_payload(prepared, normalized)
	if len(groups_df) == 0:
		return np.zeros((len(prepared),), dtype=np.float64)
	merged, _ = _merge_group_scores(prepared, groups_df)
	return merged["atipico_degree"].to_numpy(dtype=np.float64, copy=True)


def _normalize_periods_map(raw: dict[Any, Any]) -> dict[tuple[str, str], int]:
	"""periods_map persistido como "conta|area" (ou ja em tupla) -> {(conta, area): n_periodos}."""
	periods_map: dict[tuple[str, str], int] = {}
	for key, value in raw.items():
		if isinstance(key, tuple):
			conta, area = str(key[0]), str(key[1])
		else:
			conta, _, area = str(key).partition("|")
		periods_map[(conta, area)] = int(value)
	return periods_map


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
	thresholds: dict[str, Any],
	holdout_diagnostics: dict[str, Any],
	train_groups: int,
	test_groups: int,
	selection_train_groups: int | None = None,
	train_rows_total: int,
	feature_names: list[str],
	area_encoder: dict[str, int],
	no_conta_1d_map: dict[str, int],
	periods_map: dict[tuple[str, str], int],
	fallback_dict: dict[str, Any],
	training_meta: dict[str, Any],
	recalibration: dict[str, Any] | None = None,
) -> None:
	threshold_1d = float(thresholds["threshold_1d"])
	threshold_2d = float(thresholds["threshold_2d"])
	threshold_final = float(thresholds["threshold_final"])
	_require_finite(
		{
			"threshold_1d": threshold_1d,
			"threshold_2d": threshold_2d,
			"threshold_final": threshold_final,
			"r2_1d_ridge_holdout": r2_1d_ridge,
			"r2_1d_rf_holdout": r2_1d_rf,
			"r2_2d_ridge_holdout": r2_2d_ridge,
			"r2_2d_rf_holdout": r2_2d_rf,
			**_holdout_finite_values(holdout_diagnostics),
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
		"threshold_final": threshold_final,
		"feature_names": list(feature_names),
		"area_encoder": area_encoder,
		"no_conta_1d_map": no_conta_1d_map,
		"periods_map": {f"{k[0]}|{k[1]}": int(v) for k, v in periods_map.items()},
		"fallback_dict": fallback_dict,
		"benford_universal_1d": BENFORD_UNIVERSAL_1D.astype(np.float64).tolist(),
		"benford_universal_2d": BENFORD_UNIVERSAL_2D.astype(np.float64).tolist(),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": float(training_meta["global_avg"]),
		"global_median": float(training_meta["global_median"]),
		"reference_base_column": str(training_meta["reference_base_column"]),
		"contamination": float(BENFORDREGRESSION_CONTAMINATION),
	}
	if recalibration is not None:
		payload["recalibration"] = recalibration
		payload["recalibration_schema_version"] = RECALIBRATION_SCHEMA_VERSION

	meta = {
		"model_type": "BenfordRegression",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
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
			"oof_n_splits": int(OOF_N_SPLITS),
			"n_jobs": int(N_JOBS),
		},
		"digits_source": "mont_mi BRUTO (nunca o winsorizado); mont_mi_z entra so na feature media_mont_mi_z",
		"model_1d_selected": model_1d_selected,
		"model_2d_selected": model_2d_selected,
		"model_selection": (
			"Ridge e RandomForest ajustados so no dataset do painel_train (encoders e historico do painel_train), "
			"R2 no dataset do painel_test (fora da amostra); o tipo escolhido e reajustado em train+test (modelo final). "
			"R2 < 0 nos dois -> fallback_mean"
		),
		"r2_1d_ridge_holdout": r2_1d_ridge,
		"r2_1d_rf_holdout": r2_1d_rf,
		"r2_2d_ridge_holdout": r2_2d_ridge,
		"r2_2d_rf_holdout": r2_2d_rf,
		# Chaves antigas de R2 mantidas por compatibilidade (mesmos valores, agora fora da amostra).
		"r2_1d_ridge": r2_1d_ridge,
		"r2_1d_rf": r2_1d_rf,
		"r2_2d_ridge": r2_2d_ridge,
		"r2_2d_rf": r2_2d_rf,
		**_threshold_meta(thresholds, holdout_diagnostics),
		"train_groups": int(train_groups),
		"selection_train_groups": None if selection_train_groups is None else int(selection_train_groups),
		"test_groups": int(test_groups),
		"train_rows_total": int(train_rows_total),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": float(training_meta["global_avg"]),
		"global_median": float(training_meta["global_median"]),
		"reference_base_column": str(training_meta["reference_base_column"]),
		"training_period": {
			"start": training_meta.get("training_period_start"),
			"end": training_meta.get("training_period_end"),
		},
		"scoring_granularity": (
			"treino e score por (conta, area, ano_mes); cada lancamento do painel_score herda o grupo do seu mes "
			"(lancamento sem data nao e pontuado: score_rows_no_date)"
		),
		"score_combination": (
			"atipico_degree = mean(r_1d / threshold_1d, r_2d / threshold_2d) / threshold_final, r = MAD / E0[MAD | total_validos, "
			"p_Benford]"
		),
		"mad_normalization": {
			"rule": (
				"r = MAD / E0[MAD | n, p_Benford]; E0 = media_d sqrt(2 p_d (1 - p_d) / (pi n)) = mad_null_const / sqrt(n), "
				"n = total_validos do grupo, p = Benford universal do teste (1d: 9 digitos, 2d: 10); validado por simulacao "
				"(erro < 0,5% para n >= 30). O MAD bruto cai com 1/sqrt(n) (so grupos pequenos passariam de um quantil unico); "
				"a razao tem a mesma escala para qualquer n"
			),
			"mad_null_const": dict(MAD_NULL_CONST),
			"caveat": (
				"E0 cobre so o ruido amostral do grupo; o erro da predicao (ex.: fallback_mean com historico curto) nao entra: "
				"grupo muito maior no score do que no seu historico mensal tende a ficar acima da taxa nominal "
				"(threshold_calibration.oof_anomaly_rate_by_n mostra a taxa K-fold por faixa de total_validos)"
			),
		},
		"unscored_groups_policy": (
			f"grupos do score com total_validos == 0 ou < {int(BENFORDREGRESSION_MIN_LANCAMENTOS)} nao sao pontuados "
			"(atipico=0, atipico_degree=0, is_fallback=True); contagens em score_groups_zero_validos/score_groups_below_min "
			"no log de drift do score"
		),
		"freq_postprocessing": "clip[0,1]_renormalize_row_uniform_on_non_positive_or_non_finite_sum",
		"feature_names": list(feature_names),
		"feature_encoding": "one-hot de area_depto e no_conta_1d com categorias fixadas no treino (desconhecida -> vetor nulo); vetores Benford universais no payload/fallback_dict",
		"exceedance_note": (
			"exceedance_rate_1d/2d (log de drift do score) = fracao dos grupos pontuados do score com mad_1d_norm > 1 / "
			"mad_2d_norm > 1 (mad_*_norm = (MAD / E0[MAD | n]) / threshold_*); se exceedance_rate_1d >> exceedance_rate_2d, pode indicar splitting de valores mais do "
			"que ruido geral de distribuicao"
		),
	}
	if recalibration is not None:
		meta["recalibration_schema_version"] = RECALIBRATION_SCHEMA_VERSION
		meta["recalibration_rule"] = RECALIBRATION_RULE

	# Payload e meta via temporario + os.replace: uma falha no meio nunca deixa artefato parcial/inconsistente.
	_atomic_write_artifacts(payload, meta)


def _threshold_meta(thresholds: dict[str, Any], holdout_diagnostics: dict[str, Any]) -> dict[str, Any]:
	"""Chaves do meta derivadas da contamination (thresholds, calibracao e holdout); treino e --recalibrate."""
	return {
		"contamination": float(BENFORDREGRESSION_CONTAMINATION),
		"threshold_1d": float(thresholds["threshold_1d"]),
		"threshold_2d": float(thresholds["threshold_2d"]),
		"threshold_final": float(thresholds["threshold_final"]),
		"threshold_calibration": {
			"source": "residuos_kfold_fora_da_amostra" if bool(thresholds["oof"]) else "residuos_dentro_da_amostra_menos_de_2_grupos",
			"n_splits": int(thresholds["n_splits"]),
			"n_groups": int(thresholds["n_groups"]),
			"oof_anomaly_rate": float(thresholds["oof_anomaly_rate"]),
			"oof_anomaly_rate_by_n": thresholds.get("oof_anomaly_rate_by_n"),
			"rule": (
				"r = MAD / E0[MAD | total_validos, p_Benford] de cada teste; t1, t2 = quantil (1 - contamination) da razao "
				"K-fold (cross_val_predict com o tipo de modelo escolhido; fallback_mean com frequencias dos folds de ajuste); "
				"degree = mean(r_1d / t1, r_2d / t2); "
				"threshold_final = quantil (1 - contamination) do degree K-fold; atipico_degree = degree / threshold_final; "
				"atipico = atipico_degree > 1"
			),
		},
		"holdout_diagnostics": holdout_diagnostics,
		# Chaves top-level mantidas por compatibilidade (mesmos valores de holdout_diagnostics; None se desativado).
		"threshold_test_calibrated_1d": _holdout_value(holdout_diagnostics, "threshold_test_calibrated", "1d"),
		"threshold_test_calibrated_2d": _holdout_value(holdout_diagnostics, "threshold_test_calibrated", "2d"),
		"threshold_delta_abs_1d": _holdout_value(holdout_diagnostics, "threshold_delta_abs", "1d"),
		"threshold_delta_rel_1d": _holdout_value(holdout_diagnostics, "threshold_delta_rel", "1d"),
		"threshold_delta_abs_2d": _holdout_value(holdout_diagnostics, "threshold_delta_abs", "2d"),
		"threshold_delta_rel_2d": _holdout_value(holdout_diagnostics, "threshold_delta_rel", "2d"),
		"threshold_stability_warning": holdout_diagnostics.get("threshold_stability_warning"),
	}


def _holdout_value(holdout_diagnostics: dict[str, Any], key: str, test_name: str) -> float | None:
	value = holdout_diagnostics.get(key)
	if not isinstance(value, dict) or value.get(test_name) is None:
		return None
	return float(value[test_name])


def _holdout_finite_values(holdout_diagnostics: dict[str, Any]) -> dict[str, float]:
	"""Valores numericos presentes em holdout_diagnostics (achatados), para a checagem de finitude."""
	values: dict[str, float] = {}
	for key in ["threshold_train_only", "threshold_test_calibrated", "threshold_delta_abs", "threshold_delta_rel", "anomaly_rate_test"]:
		value = holdout_diagnostics.get(key)
		if isinstance(value, dict):
			values.update({f"holdout_diagnostics.{key}.{k}": v for k, v in value.items() if v is not None})
		elif value is not None:
			values[f"holdout_diagnostics.{key}"] = value
	return values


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
	"""CSV operacional no formato dos demais modelos: ';', data dd/mm/aaaa e numeros em BRL."""
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
	for col in ["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"]:
		if col in csv_df.columns:
			csv_df[col] = _format_brl_series(csv_df[col])
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_series(series: pd.Series) -> pd.Series:
	"""Numeros no padrao BRL (1.234,56), como nos demais modelos; NaN/inf viram string vazia."""
	values = pd.to_numeric(series, errors="coerce").astype(np.float64)
	mask = np.isfinite(values.to_numpy(dtype=np.float64, copy=False))
	out = pd.Series("", index=series.index, dtype=object)
	if bool(mask.any()):
		out[mask] = values[mask].map("{:,.2f}".format).str.translate(_BRL_TRANSLATION)
	return out


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description='Pipeline BenfordRegression: treino + score (padrao), apenas treino com --train-only, apenas score com --score-only ou recalibracao dos thresholds com --recalibrate.')
	mode = parser.add_mutually_exclusive_group()
	mode.add_argument(
		"--score-only",
		action="store_true",
		help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
	)
	mode.add_argument(
		"--train-only",
		action="store_true",
		help="Apenas treina e persiste o artefato (painel_train + painel_test); nao le painel_score.",
	)
	mode.add_argument(
		"--recalibrate",
		action="store_true",
		help="Recalcula threshold_1d/2d/final do artefato com BENFORDREGRESSION_CONTAMINATION do config, sem retreinar nem ler paineis.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)
