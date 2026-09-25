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
from joblib import Parallel, delayed
from sklearn.neighbors import KernelDensity
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
	HOLDOUT_DIAGNOSTICS,
	KDEADAPTIVE_ALPHA,
	KDEADAPTIVE_CONTAMINATION,
	KDEADAPTIVE_GLOBAL_TRAIN_CAP,
	KDEADAPTIVE_H_CLIP_MAX,
	KDEADAPTIVE_H_CLIP_MIN,
	KDEADAPTIVE_H_GLOBAL_MIN,
	KDEADAPTIVE_MIN_LANCAMENTOS,
	KDEADAPTIVE_PARALLEL_BATCH_GROUPS,
	KDEADAPTIVE_RANDOM_STATE,
	KDEADAPTIVE_SCORE_CHUNK_SIZE,
	KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
	KDEADAPTIVE_SIZE_BUCKETS_ENABLED,
	KDEADAPTIVE_SCALE_EPSILON,
	KDEADAPTIVE_SCALE_FLOOR_FRAC,
	KDEADAPTIVE_THRESHOLD_STABILITY_ALERT,
	KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT,
	N_JOBS,
	TEST_HOLDOUT_MONTHS,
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

# Minimo de unidades com modelo proprio no painel_test para calibrar fora da amostra (senao leave-one-out).
SIZE_BUCKET_MIN_GROUPS = int(KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS)
# Faixas de tamanho da UNIDADE (grupo, mes) para os thresholds por faixa: limites superiores (inclusivos) de
# n_rows_valid (linhas da unidade com features finitas). O score_raw e a media de -log densidade dessas linhas e a
# sua dispersao cai com o numero de linhas: com um quantil unico, unidades pequenas eram marcadas
# desproporcionalmente (auditoria: <= 5 linhas 9,2%, > 300 linhas 0%). Constante local (candidata ao config como
# KDEADAPTIVE_UNIT_ROWS_BAND_EDGES); KDEADAPTIVE_SIZE_BUCKETS_ENABLED continua ligando/desligando as faixas.
UNIT_ROWS_BAND_EDGES = (1, 2, 3, 5, 10, 20, 50, 100, 300)
# Minimo de unidades de referencia por faixa: faixas com menos unidades sao fundidas com a seguinte (a sobra do topo,
# com a ultima faixa fechada). Com contamination 0,044 deixa ~9 unidades acima do quantil em cada faixa. Constante
# local (candidata ao config como KDEADAPTIVE_UNIT_ROWS_BAND_MIN_UNITS).
UNIT_ROWS_BAND_MIN_UNITS = 200
# Versao do contrato do artefato para o score-only. 2: kde_entry com n_obs, global_kde com
# train_groups_n_obs (is_new_account/is_small_group), faixas por n_obs e thresholds leave-one-out.
# 3: unidade de decisao (no_conta_5d, area_depto, mes-calendario de data_lancto) na calibracao E no score;
# thresholds calibrados nessa unidade (artefatos da versao 2 usavam janelas do periodo de score: retreino).
# 4: escala por feature com piso (KDEADAPTIVE_SCALE_FLOOR_FRAC x desvio global) e thresholds por faixa de
# n_rows_valid da unidade (tambem para as unidades em fallback); recalibration com *_n_rows_valid (retreino,
# inclusive para o --recalibrate).
SCORE_ONLY_SCHEMA_VERSION = 4
_INT64_MIN = int(np.iinfo(np.int64).min)
# Codigo de mes reservado para data_lancto NaT (estrato "unknown" na amostragem estratificada).
_STRATUM_UNKNOWN_MONTH = _INT64_MIN
# Unidade de decisao: (grupo, mes-calendario de data_lancto). Fixa e independente do periodo de score: pontuar
# N meses de uma vez e o mesmo que concatenar N scores mensais. Linhas sem data (NaT) formam a unidade
# (grupo, UNIT_NO_DATE): no score sao pontuadas e decididas como qualquer unidade (contadas e avisadas); na
# calibracao (painel_test e leave-one-out) ficam fora dos quantis, porque nao sao um mes-calendario.
CALIBRATION_UNIT = "grupo_mes"
UNIT_MONTH_COLUMN = "mes_lancto"
UNIT_NO_DATE = "sem_data"
HOLDOUT_METHOD = "modelo auxiliar ajustado so no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses"
RETRAIN_HINT = "Reexecute o treino: python src/models/_kdeadaptive.py"
# Scores por unidade persistidos para --recalibrate (recalcula todos os thresholds sem retreino).
RECALIBRATION_SCHEMA_VERSION = 1
RECALIBRATION_RULE = (
	"holdout_painel_test (>= min_groups unidades com modelo proprio no auxiliar): threshold = quantil 1-contamination "
	"de reference['holdout_score_raw'] das unidades com modelo (~holdout_is_fallback); thresholds_by_size = idem por "
	"faixa de holdout_n_rows_valid (linhas da unidade; faixas UNIT_ROWS_BAND_EDGES fundidas ate min_units_per_band); "
	"threshold_global e thresholds_by_size['fallback'] = idem nas unidades em fallback se >= min_groups, senao o "
	"leave-one-out; loo_in_sample (menos de min_groups): mesmos quantis de reference['loo_score_raw'] (loo_is_fallback, "
	"loo_n_rows_valid) do modelo final. Mesma funcao (_thresholds_from_recalibration) no treino e no --recalibrate; "
	"a decisao de cada unidade usa o threshold da sua faixa de n_rows_valid; score_raw: maior = mais atipico"
)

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
	"is_small_group",
	"avg",
	"median",
]

# Uma linha por unidade (no_conta_5d, area_depto, mes_lancto); n_rows_group/n_rows_valid sao linhas da unidade.
SCORE_GROUP_COLUMNS = [
	"no_conta_5d",
	"area_depto",
	UNIT_MONTH_COLUMN,
	"atipico",
	"atipico_degree",
	"score_raw",
	"n_train",
	"n_obs",
	"size_bucket",
	"threshold_used",
	"is_fallback",
	"is_new_account",
	"is_small_group",
	"n_rows_group",
	"n_rows_valid",
]

# sign e no_conta_1d sao recalculados em _prepare_reference_keys; nao sao lidos do parquet.
# is_small_group e colunas de saida calculadas (nao existem no painel; _read_panel ignora as ausentes).
LOAD_COLUMNS = sorted(set(OUTPUT_COLUMNS + KDE_FEATURE_COLUMNS))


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

	with tqdm(total=total_steps, desc="Pipeline KDEAdaptive", unit="etapa") as pbar:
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

		# Antes do ajuste final: os KDEs auxiliares sao descartados aqui (nunca ha dois conjuntos em memoria).
		# Sempre ajustados: os scores do painel_test calibram os thresholds de decisao (nao so diagnostico).
		step_start = datetime.now()
		calibration = _compute_holdout_calibration(train_df, test_df, diagnostics=bool(HOLDOUT_DIAGNOSTICS))
		holdout = calibration["holdout"]
		holdout_result = (
			_format_holdout_log(holdout) if HOLDOUT_DIAGNOSTICS else "diagnosticos desativados (HOLDOUT_DIAGNOSTICS=False)"
		) + (
			f"; unidades_grupo_mes_painel_test={len(calibration['keys'])}; meses_painel_test={calibration.get('n_months')}; "
			f"unidades_sem_data_excluidas={calibration.get('units_no_date_excluded')}"
		)
		# train_full so depois da calibracao: os KDEs auxiliares e train_full nunca coexistem em memoria.
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		del train_df, test_df
		_log_step(4, "calibracao fora da amostra (kdes auxiliares so no painel_train, unidades (grupo, mes) do painel_test)", step_start, holdout_result)
		pbar.update(1)

		step_start = datetime.now()
		# Plano de amostragem calculado uma vez: ajuste final e leave-one-out usam as mesmas amostras de kernels.
		plan = _sampling_plan(train_full)
		kde_models, global_kde, train_stats = _train_kde_models(train_full, plan=plan)
		_log_step(
			5,
			"treinar kdes por conta e global (train+test)",
			step_start,
			(
				f"kde_models={train_stats['kde_models_trained']}; "
				f"fallback_train_groups={train_stats['train_groups_fallback']}; "
				f"global_cap={KDEADAPTIVE_GLOBAL_TRAIN_CAP}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		loo_units = _loo_unit_arrays(train_full, kde_models=kde_models, global_kde=global_kde, plan=plan)
		del plan
		train_groups_count = int(len(loo_units["score_raw"]))
		recalibration = _build_recalibration(calibration, loo_units)
		del calibration, loo_units
		threshold, threshold_global, thresholds_by_size, calibration_info = _thresholds_from_recalibration(
			recalibration, KDEADAPTIVE_CONTAMINATION
		)
		threshold_loo = float(calibration_info["threshold_loo"])
		_warn_if_loo_fallback(calibration_info)
		_warn_if_size_buckets_disabled(thresholds_by_size)
		_log_step(
			6,
			"calcular thresholds (painel_test sob o auxiliar; leave-one-out do modelo final como referencia/fallback)",
			step_start,
			(
				f"threshold={threshold:.6f}; "
				f"threshold_global={threshold_global:.6f}; "
				f"threshold_source={calibration_info['threshold_source']}; "
				f"threshold_global_source={calibration_info['threshold_global_source']}; "
				f"threshold_loo={threshold_loo:.6f}; "
				f"size_thresholds_enabled={bool(thresholds_by_size.get('enabled', False))}; "
				f"size_thresholds_reason={thresholds_by_size.get('reason')}; "
				f"size_bands={thresholds_by_size.get('labels')}; "
				f"train_units_grupo_mes={train_groups_count}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		training_meta = _collect_training_metadata(train_full)
		_persist_model(
			kde_models=kde_models,
			global_kde=global_kde,
			feature_names=KDE_FEATURE_COLUMNS,
			threshold=threshold,
			threshold_global=threshold_global,
			thresholds_by_size=thresholds_by_size,
			calibration_info=calibration_info,
			holdout_diagnostics=holdout,
			kde_models_trained=int(train_stats["kde_models_trained"]),
			train_groups_fallback=int(train_stats["train_groups_fallback"]),
			n_train_distribution=train_stats["n_train_distribution"],
			train_rows_total=train_rows_total,
			training_meta=training_meta,
			recalibration=recalibration,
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
		counts = _score_group_counts(score_groups_df)
		_warn_if_no_date_units(counts)
		_log_step(3, "pontuar score por unidades (grupo, mes)", step_start, _format_group_counts(counts))
		pbar.update(1)

		step_start = datetime.now()
		result_df, score_rows_after_merge = _merge_group_scores(score_df, score_groups_df)
		anomaly_rows_before_filter = int((result_df["atipico"] == 1).sum())
		anomaly_groups = int(score_groups_df.loc[score_groups_df["atipico"] == 1, ["no_conta_5d", "area_depto"]].drop_duplicates().shape[0])
		# So as linhas atipicas sao enriquecidas (o merge com o dict_iqr e por linha; mesma saida, sem copiar o painel).
		result_df = result_df.loc[result_df["atipico"] == 1]
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			float(meta["global_avg"]),
			float(meta["global_median"]),
		)
		result_df = result_df[OUTPUT_COLUMNS].copy()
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
				"thresholds_by_size_fallback": ((thresholds_by_size or {}).get("fallback") or {}).get("thresholds", {}),
				"size_band_max_rows": (thresholds_by_size or {}).get("band_max_rows"),
				"score_rows": int(len(score_df)),
				"score_rows_after_merge": int(score_rows_after_merge),
				"anomaly_rows": anomaly_rows_before_filter,
				"anomaly_groups": anomaly_groups,
				**counts,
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
	"""Recalcula TODOS os thresholds (threshold, thresholds_by_size, threshold_global, fallback leave-one-out e
	threshold_source) e o bloco holdout com a KDEADAPTIVE_CONTAMINATION do config, sem retreinar.

	Le so o artefato (payload + meta; nenhum painel), aplica _thresholds_from_recalibration aos arrays por unidade
	persistidos no treino e regrava payload e meta atomicamente. Contamination igual a do artefato: no-op.
	"""
	logger = get_general_logger(__file__)
	step_start = datetime.now()
	process_step = "recalibrate - recalcular thresholds com a contamination do config"
	for path in [MODEL_PATH, MODEL_META_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	payload = joblib.load(MODEL_PATH)
	recalibration = payload.get("recalibration") if isinstance(payload, dict) else None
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
			f"sem piso de escala nem thresholds por faixa de n_rows_valid. {RETRAIN_HINT}"
		)
		_report_problem(f"ERRO: {message}", process_step=process_step, is_error=True)
		raise RuntimeError(message)
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)
	old_contamination = float(payload["contamination"])
	new_contamination = float(KDEADAPTIVE_CONTAMINATION)
	old_threshold = float(payload["threshold"])
	if new_contamination == old_contamination:
		print(
			f"Recalibracao: contamination do config ({new_contamination}) igual a do artefato; nada a recalibrar "
			f"(threshold={old_threshold:.6f})"
		)
		log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=step_start, end_time=datetime.now(), result={"status": "no-op", "contamination": new_contamination, "threshold": old_threshold})
		return

	threshold, threshold_global, thresholds_by_size, calibration_info = _thresholds_from_recalibration(recalibration, new_contamination)
	holdout = _recalibrated_holdout(recalibration, new_contamination)
	if holdout is None:
		holdout = {**dict(meta.get("holdout_diagnostics") or {}), "contamination": new_contamination}
	_require_finite(
		{
			"threshold": threshold,
			"threshold_global": threshold_global,
			**{
				f"holdout_diagnostics.{key}": holdout.get(key)
				for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]
				if holdout.get(key) is not None
			},
			**_size_threshold_values(thresholds_by_size),
		}
	)
	_warn_if_loo_fallback(calibration_info)
	_warn_if_size_buckets_disabled(thresholds_by_size)
	payload.update(
		{
			"threshold": threshold,
			"threshold_global": threshold_global,
			"thresholds_by_size": thresholds_by_size,
			"threshold_degree": float(threshold),
			"contamination": new_contamination,
		}
	)
	recalibrated_at = datetime.now().isoformat(timespec="seconds")
	meta.update(_threshold_meta(threshold, threshold_global, thresholds_by_size, calibration_info, holdout))
	meta.setdefault("parameters", {})["contamination"] = new_contamination
	meta["recalibrated_at"] = recalibrated_at
	meta["recalibration_history"] = list(meta.get("recalibration_history") or []) + [
		{
			"at": recalibrated_at,
			"contamination_anterior": old_contamination,
			"threshold_anterior": old_threshold,
			"contamination_nova": new_contamination,
			"threshold_novo": float(threshold),
			"threshold_global_novo": float(threshold_global),
			"threshold_source": str(calibration_info["threshold_source"]),
		}
	]
	_atomic_write_artifacts(payload, meta)
	result = {
		"status": "recalibrado",
		"contamination_anterior": old_contamination,
		"contamination_nova": new_contamination,
		"threshold_anterior": old_threshold,
		"threshold_novo": float(threshold),
		"threshold_global_novo": float(threshold_global),
		"threshold_source": str(calibration_info["threshold_source"]),
		"threshold_global_source": str(calibration_info["threshold_global_source"]),
		"size_thresholds_enabled": bool(thresholds_by_size.get("enabled", False)),
		"holdout_recalculado": recalibration.get("holdout") is not None,
	}
	log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=step_start, end_time=datetime.now(), result=result)
	print(
		f"Recalibrado: contamination {old_contamination} -> {new_contamination}; threshold {old_threshold:.6f} -> {threshold:.6f}; "
		f"threshold_global={threshold_global:.6f}; threshold_source={calibration_info['threshold_source']} ({MODEL_PATH})"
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


def _warn_if_size_buckets_disabled(thresholds_by_size: dict[str, Any]) -> None:
	"""Aviso quando as faixas de n_rows_valid colapsaram numa so (poucas unidades de referencia, nao configuracao)."""
	if str(thresholds_by_size.get("reason")) != "single_band":
		return
	_report_problem(
		(
			"AVISO KDEAdaptive: thresholds por faixa de n_rows_valid desativados (apenas "
			f"{thresholds_by_size.get('units')} unidades com modelo proprio na referencia; minimo de "
			f"{thresholds_by_size.get('min_units_per_band')} por faixa). Usando threshold unico: unidades com poucas linhas "
			"tendem a ser marcadas acima de contamination."
		),
		process_step="aviso - faixas de tamanho",
		is_error=False,
	)


def _merge_group_scores(score_df: pd.DataFrame, score_groups_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
	"""Propaga o score de cada unidade (no_conta_5d, area_depto, mes_lancto) para as suas linhas, validando a cardinalidade.

	mes_lancto de cada linha vem de data_lancto (_unit_month_labels); linha sem data recebe a unidade UNIT_NO_DATE.
	"""
	unit_keys = ["no_conta_5d", "area_depto", UNIT_MONTH_COLUMN]
	merge_cols = unit_keys + ["atipico", "atipico_degree", "is_new_account", "is_small_group", "is_fallback", "score_raw"]
	left = score_df.copy()
	left[UNIT_MONTH_COLUMN] = _unit_month_labels(left["data_lancto"])
	result_df = left.merge(
		score_groups_df[merge_cols],
		on=unit_keys,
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
	result_df["is_new_account"] = result_df["is_new_account"].astype("boolean").fillna(True).astype(bool)
	result_df["is_small_group"] = result_df["is_small_group"].astype("boolean").fillna(False).astype(bool)
	result_df["is_fallback"] = result_df["is_fallback"].astype("boolean").fillna(True).astype(bool)
	return result_df, score_rows_after_merge


def _score_group_counts(score_groups_df: pd.DataFrame) -> dict[str, int]:
	"""Contagens do painel pontuado (log, drift e meta).

	score_groups* contam UNIDADES (no_conta_5d, area_depto, mes_lancto), a unidade de decisao; score_accounts_areas
	conta os pares (no_conta_5d, area_depto) distintos; score_units_no_date/score_rows_no_date, as unidades e linhas
	sem data_lancto (unidade UNIT_NO_DATE).
	"""
	score_groups = int(len(score_groups_df))
	if score_groups == 0:
		return {
			"score_groups": 0,
			"score_accounts_areas": 0,
			"score_units_no_date": 0,
			"score_rows_no_date": 0,
			"score_groups_with_model": 0,
			"score_groups_fallback": 0,
			"score_groups_new_account": 0,
			"score_groups_small_history": 0,
			"score_groups_small": 0,
			"score_groups_no_valid_rows": 0,
			"atipico_groups": 0,
		}
	score_groups_fallback = int(score_groups_df["is_fallback"].astype(bool).sum())
	score_groups_small, score_groups_no_valid_rows = _count_small_groups(score_groups_df)
	if UNIT_MONTH_COLUMN in score_groups_df.columns:
		no_date = (score_groups_df[UNIT_MONTH_COLUMN].astype(str) == UNIT_NO_DATE).to_numpy(dtype=bool)
	else:
		no_date = np.zeros((score_groups,), dtype=bool)
	rows_unit = (
		pd.to_numeric(score_groups_df["n_rows_group"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
		if "n_rows_group" in score_groups_df.columns
		else np.zeros((score_groups,), dtype=np.int64)
	)
	return {
		"score_groups": score_groups,
		"score_accounts_areas": int(score_groups_df[["no_conta_5d", "area_depto"]].drop_duplicates().shape[0]),
		"score_units_no_date": int(no_date.sum()),
		"score_rows_no_date": int(rows_unit[no_date].sum()),
		"score_groups_with_model": int(score_groups - score_groups_fallback),
		"score_groups_fallback": score_groups_fallback,
		"score_groups_new_account": int(score_groups_df["is_new_account"].astype(bool).sum()),
		"score_groups_small_history": int(score_groups_df["is_small_group"].astype(bool).sum()),
		"score_groups_small": score_groups_small,
		"score_groups_no_valid_rows": score_groups_no_valid_rows,
		"atipico_groups": int((pd.to_numeric(score_groups_df["atipico"], errors="coerce") == 1).sum()),
	}


def _format_group_counts(counts: dict[str, int]) -> str:
	return "; ".join(f"{key}={int(value)}" for key, value in counts.items())


def _warn_if_no_date_units(counts: dict[str, int]) -> None:
	"""Aviso explicito quando o painel pontuado tem linhas sem data_lancto (unidade (grupo, sem_data))."""
	n_units = int(counts.get("score_units_no_date", 0))
	if n_units <= 0:
		return
	_report_problem(
		(
			f"AVISO KDEAdaptive: {int(counts.get('score_rows_no_date', 0))} linhas sem data_lancto em {n_units} unidades "
			f"(grupo, {UNIT_NO_DATE}); pontuadas como uma unidade propria de cada grupo com os mesmos thresholds "
			"(nao descartadas). Essas unidades nao sao um mes-calendario: a igualdade score de N meses = concatenacao "
			"de N scores mensais nao se aplica a elas."
		),
		process_step="aviso - linhas sem data_lancto",
		is_error=False,
	)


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
	if schema_version < SCORE_ONLY_SCHEMA_VERSION or missing_meta:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only nesta versao "
			f"(score_only_schema_version={schema_version}; exigido >= {SCORE_ONLY_SCHEMA_VERSION}; ausentes={missing_meta}). "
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
	"""Contrato de features: mont_mi (bruto) e mont_mi_z (bruto na regua do treino) nos tres paineis, sem fallback."""
	required = ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "mont_mi"] + KDE_FEATURE_COLUMNS
	missing = [col for col in required if col not in df.columns]
	if missing:
		message = (
			f"Colunas obrigatorias ausentes em {label}: {missing}. "
			"O KDEAdaptive usa mont_mi_z (valor bruto padronizado pela regua do treino) e mont_mi bruto; "
			"regenere os paineis com src/features.py."
		)
		_report_problem(message, process_step=f"validar colunas obrigatorias ({label})", is_error=True)
		raise KeyError(message)


def _positional(df: pd.DataFrame) -> pd.DataFrame:
	"""df com indice posicional 0..n-1; so reindexa (copia) quando o indice nao e RangeIndex(0, n).

	As funcoes de ajuste/score leem as colunas por posicao (.to_numpy) e nunca alteram o df recebido.
	"""
	index = df.index
	if isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1:
		return df
	return df.reset_index(drop=True)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	work = df.copy()
	work["no_conta_5d"] = work["no_conta_5d"].astype(str)
	work["no_conta_1d"] = work["no_conta_5d"].str[0]
	work["area_depto"] = work["area_depto"].fillna("AUTO").astype(str).str.strip().replace("", "AUTO")
	if "mont_mi" not in work.columns:
		raise KeyError("Coluna obrigatoria ausente para calculo monetario: mont_mi")
	work["mont_mi"] = pd.to_numeric(work["mont_mi"], errors="coerce")
	if "mont_mi_z" in work.columns:
		work["mont_mi_z"] = pd.to_numeric(work["mont_mi_z"], errors="coerce")
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	# mont_mi NaN -> sign ausente (nao "negative"): sem enriquecimento por sinal e estrato de sinal "unknown".
	sign = np.where(work["mont_mi"].ge(0), "positive", "negative").astype(object)
	sign[work["mont_mi"].isna().to_numpy()] = None
	work["sign"] = sign
	return work


def _resolve_feature_series(df: pd.DataFrame, feature_name: str) -> pd.Series:
	if feature_name not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente para KDEAdaptive: {feature_name}")
	return df[feature_name]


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


def _stratum_codes(data_lancto_series: pd.Series, sign_series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
	"""Codigos de estrato (mes, sinal) calculados UMA vez por painel para a amostragem estratificada.

	NaT em data_lancto recebe o codigo reservado _STRATUM_UNKNOWN_MONTH (estrato "unknown").
	"""
	dates = pd.to_datetime(data_lancto_series, errors="coerce").to_numpy(copy=False)
	nat_mask = np.isnat(dates)
	months_code = dates.astype("datetime64[M]").astype(np.int64, copy=False)
	months_code = np.where(nat_mask, _STRATUM_UNKNOWN_MONTH, months_code).astype(np.int64, copy=False)
	sign_arr = sign_series.fillna("unknown").astype(str).to_numpy(copy=False)
	sign_code = np.where(sign_arr == "positive", 1, 0).astype(np.int64, copy=False)
	return months_code, sign_code


def _month_codes(data_lancto_series: pd.Series) -> np.ndarray:
	"""Mes-calendario de cada linha (meses desde 1970-01, datetime64[M]); NaT -> _STRATUM_UNKNOWN_MONTH."""
	dates = pd.to_datetime(data_lancto_series, errors="coerce").to_numpy(dtype="datetime64[ns]")
	codes = dates.astype("datetime64[M]").astype(np.int64, copy=False)
	return np.where(np.isnat(dates), _STRATUM_UNKNOWN_MONTH, codes).astype(np.int64, copy=False)


def _month_code_labels(codes: np.ndarray) -> np.ndarray:
	"""Rotulo "AAAA-MM" de cada codigo de mes; _STRATUM_UNKNOWN_MONTH -> UNIT_NO_DATE."""
	codes = np.asarray(codes, dtype=np.int64)
	if codes.size == 0:
		return np.empty((0,), dtype=object)
	uniq, inverse = np.unique(codes, return_inverse=True)
	labels = np.array(
		[UNIT_NO_DATE if int(c) == _STRATUM_UNKNOWN_MONTH else str(np.datetime64(int(c), "M")) for c in uniq],
		dtype=object,
	)
	return labels[inverse.reshape(-1)]


def _unit_month_labels(data_lancto_series: pd.Series) -> np.ndarray:
	"""mes_lancto de cada linha ("AAAA-MM" de data_lancto; UNIT_NO_DATE sem data): chave de mes da unidade de decisao."""
	return _month_code_labels(_month_codes(data_lancto_series))


def _sample_group_indices_coded(
	indices: np.ndarray,
	months_code: np.ndarray,
	sign_code: np.ndarray,
	*,
	cap: int,
	random_state: int,
) -> np.ndarray:
	"""Amostragem estratificada por (mes, sinal) usando codigos pre-computados (mesmo rng por grupo).

	Deterministica: o mesmo painel com os mesmos parametros produz sempre a mesma amostra (usado pelo
	calculo leave-one-out dos thresholds para localizar os pontos que viraram kernels).
	"""
	idx = np.asarray(indices, dtype=np.int64)
	if cap <= 0 or idx.size <= int(cap):
		return idx.copy()

	rng = np.random.default_rng(int(random_state))

	months_sub = months_code[idx]
	sign_sub = sign_code[idx]
	unknown = months_sub == _STRATUM_UNKNOWN_MONTH
	# Estrato "unknown" (NaT) recebe o menor codigo possivel, ficando sempre primeiro na ordem dos estratos.
	stratum_code = np.where(unknown, _INT64_MIN, np.where(unknown, 0, months_sub) * 3) + sign_sub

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

	# Membros de cada estrato na ordem original de idx (argsort estavel sobre o codigo do estrato).
	member_order = np.argsort(inverse, kind="stable")
	bounds = np.concatenate([[0], np.cumsum(counts)])
	parts: list[np.ndarray] = []
	for stratum_i in range(len(counts)):
		n_take = int(quota[stratum_i])
		if n_take <= 0:
			continue
		members = idx[member_order[bounds[stratum_i]:bounds[stratum_i + 1]]]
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


def _fit_kde_account(
	X_train: np.ndarray,
	alpha: float,
	h_clip_min: float,
	h_clip_max: float,
	scale_floor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
	"""KDE adaptativo (Abramson) sobre X padronizado.

	Escala por feature com piso: scale = max(desvio do grupo, scale_floor) (scale_floor = KDEADAPTIVE_SCALE_FLOOR_FRAC x
	desvio global da feature, ver _feature_scale_floor; None = sem piso). Coluna constante ou quase constante no
	grupo recebe a mesma escala (o piso): o grau e continuo no desvio do grupo e invariante a unidade da coluna.
	Escala < KDEADAPTIVE_SCALE_EPSILON (feature constante tambem no painel inteiro, ou sem piso) -> 1.0.

	Banda piloto por Scott com dimensao efetiva continua: s_j = desvio padronizado da feature j no grupo (1 sem piso
	ativo, < 1 quando o piso vale, 0 se constante); d_eff = soma de s_j, h_global = (soma s_j^2 / d_eff) *
	n^(-1/(d_eff+4)). Sem piso ativo = Scott nas dimensoes nao constantes; dimensoes constantes nao encolhem a
	banda nem entram no expoente.
	"""
	if X_train.ndim != 2 or X_train.shape[0] == 0:
		raise ValueError("X_train invalido para _fit_kde_account")

	scaler_mean = X_train.mean(axis=0).astype(np.float64, copy=False)
	raw_std = X_train.std(axis=0, ddof=0).astype(np.float64, copy=False)
	scale = raw_std if scale_floor is None else np.maximum(raw_std, np.asarray(scale_floor, dtype=np.float64).reshape(-1))
	scaler_scale = np.where(scale >= float(KDEADAPTIVE_SCALE_EPSILON), scale, 1.0).astype(np.float64, copy=False)
	X_scaled = ((X_train - scaler_mean) / scaler_scale).astype(np.float64, copy=False)

	n_train = X_scaled.shape[0]
	scaled_std = np.std(X_scaled, axis=0, ddof=0)
	d_eff = float(np.sum(scaled_std))
	if d_eff >= float(KDEADAPTIVE_SCALE_EPSILON):
		std_mean = float(np.sum(scaled_std * scaled_std) / d_eff)
		h_global = float(std_mean * (float(n_train) ** (-1.0 / (d_eff + 4.0))))
	else:
		h_global = float(KDEADAPTIVE_H_GLOBAL_MIN)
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
	chunk_step = _chunk_rows(n_train, chunk_size)

	x_train_sq_norm = np.sum(X_train_scaled * X_train_scaled, axis=1, dtype=np.float64).reshape(1, -1)
	d_log_h = float(n_features) * log_h
	X_train_T = X_train_scaled.T

	# Um unico buffer (bloco x n_train) reutilizado in-place por etapa, na MESMA ordem de operacoes da expressao
	# -0.5 * max(|x|^2 + |y|^2 - 2 x.y, 0) / h^2 + log_norm_const - d log h - log n (resultado bit a bit identico).
	out = np.empty((X_new_scaled.shape[0],), dtype=np.float64)
	for start_idx in range(0, X_new_scaled.shape[0], chunk_step):
		end_idx = min(start_idx + chunk_step, X_new_scaled.shape[0])
		chunk = X_new_scaled[start_idx:end_idx, :].astype(np.float64, copy=False)
		chunk_sq_norm = np.sum(chunk * chunk, axis=1, dtype=np.float64).reshape(-1, 1)
		buf = chunk @ X_train_T
		np.multiply(buf, 2.0, out=buf)
		np.subtract(chunk_sq_norm + x_train_sq_norm, buf, out=buf)
		np.maximum(buf, 0.0, out=buf)
		np.multiply(buf, inv_h_sq, out=buf)
		np.multiply(buf, -0.5, out=buf)
		np.add(buf, log_norm_const, out=buf)
		np.subtract(buf, d_log_h, out=buf)
		np.subtract(buf, log_n, out=buf)
		max_contrib = np.max(buf, axis=1, keepdims=True)
		np.subtract(buf, max_contrib, out=buf)
		np.exp(buf, out=buf)
		out[start_idx:end_idx] = np.log(np.sum(buf, axis=1)) + max_contrib.ravel()
	return out


def _chunk_rows(n_train: int, chunk_size: int) -> int:
	"""Linhas por bloco de modo que as matrizes temporarias (bloco x n_train) fiquem em ~256 MB."""
	bytes_per_float64 = 8
	target_working_bytes = 256 * 1024 * 1024
	chunk_cap_by_memory = max(1, target_working_bytes // max(int(n_train) * bytes_per_float64 * 6, 1))
	return max(1, min(int(chunk_size), int(chunk_cap_by_memory)))


def _loo_log_density(
	X_train_scaled: np.ndarray,
	h_global: float,
	kernel_positions: np.ndarray,
	chunk_size: int = KDEADAPTIVE_SCORE_CHUNK_SIZE,
) -> np.ndarray:
	"""log densidade leave-one-out de kernels da propria amostra (sem auto-inclusao).

	Para cada kernel i em kernel_positions, reproduz o KDE adaptativo que teria sido ajustado SEM i:
	- o proprio kernel sai da soma e a normalizacao passa de n para n-1;
	- as densidades piloto dos demais kernels j tambem excluem i (S_j - K_piloto(x_j, x_i)), e com elas a
	  media geometrica e as bandas locais h_j (mesmos alpha e clips do ajuste).
	A banda piloto h_global e o scaler do grupo sao mantidos (efeito de segunda ordem). Sem a correcao das
	bandas, a propria linha ainda encolhe a banda dos vizinhos e a densidade fica otimista.
	Amostra com um unico kernel: -inf (sem densidade leave-one-out).
	"""
	X = np.asarray(X_train_scaled, dtype=np.float64)
	positions = np.asarray(kernel_positions, dtype=np.int64).reshape(-1)
	n_train, n_features = int(X.shape[0]), int(X.shape[1])
	out = np.full((positions.size,), -np.inf, dtype=np.float64)
	if positions.size == 0 or n_train <= 1:
		return out
	if np.any((positions < 0) | (positions >= n_train)):
		raise ValueError("kernel_positions fora da amostra de kernels")

	hg = float(h_global)
	alpha = float(KDEADAPTIVE_ALPHA)
	h_floor = max(hg * float(KDEADAPTIVE_H_CLIP_MIN), float(KDEADAPTIVE_H_GLOBAL_MIN))
	h_ceil = hg * float(KDEADAPTIVE_H_CLIP_MAX)
	log_norm_const = -0.5 * float(n_features) * np.log(2.0 * np.pi)
	log_pilot_const = log_norm_const - float(n_features) * np.log(hg) - np.log(float(n_train - 1))
	sq_norm = np.sum(X * X, axis=1)
	step = _chunk_rows(n_train, chunk_size)

	def _sq_dist(rows: np.ndarray) -> np.ndarray:
		return np.maximum(sq_norm[rows].reshape(-1, 1) + sq_norm.reshape(1, -1) - 2.0 * (X[rows, :] @ X.T), 0.0)

	# Soma piloto de cada kernel j sobre toda a amostra (inclui o proprio j, como score_samples no ajuste).
	pilot_sum = np.empty((n_train,), dtype=np.float64)
	all_rows = np.arange(n_train, dtype=np.int64)
	for start in range(0, n_train, step):
		rows = all_rows[start:start + step]
		pilot_sum[rows] = np.sum(np.exp(-0.5 * _sq_dist(rows) / (hg * hg)), axis=1)

	for start in range(0, positions.size, step):
		pos = positions[start:start + step]
		sq_dist = _sq_dist(pos)
		self_mask = np.zeros(sq_dist.shape, dtype=bool)
		self_mask[np.arange(pos.size), pos] = True
		# Densidade piloto de cada j sem o kernel i (S_j >= 1 + K(x_j, x_i), logo o termo e >= 1 para j != i).
		pilot_wo_i = np.maximum(pilot_sum.reshape(1, -1) - np.exp(-0.5 * sq_dist / (hg * hg)), 1e-300)
		log_pilot = np.log(pilot_wo_i) + log_pilot_const
		log_pilot[self_mask] = 0.0
		log_g = np.sum(log_pilot, axis=1, keepdims=True) / float(n_train - 1)
		h_loo = np.clip(hg * np.exp(-alpha * (log_pilot - log_g)), h_floor, h_ceil)
		log_kernel = -0.5 * sq_dist / (h_loo * h_loo) + log_norm_const - float(n_features) * np.log(h_loo)
		log_kernel[self_mask] = -np.inf
		max_kernel = np.max(log_kernel, axis=1, keepdims=True)
		sum_exp = np.sum(np.exp(log_kernel - max_kernel), axis=1)
		out[start:start + pos.size] = np.log(sum_exp) + max_kernel.ravel() - np.log(float(n_train - 1))
	return out


def _neg_log_density(X_raw: np.ndarray, kde_entry: dict[str, Any], self_index: np.ndarray | None = None) -> np.ndarray:
	"""-log densidade de cada linha; linhas com self_index >= 0 (kernels da propria amostra) em leave-one-out."""
	mean = np.asarray(kde_entry["scaler_mean"], dtype=np.float64)
	scale = np.asarray(kde_entry["scaler_scale"], dtype=np.float64)
	X_train_scaled = np.asarray(kde_entry["X_train_scaled"], dtype=np.float64)
	h_local = np.asarray(kde_entry["h_local"], dtype=np.float64)
	X_scaled = (np.asarray(X_raw, dtype=np.float64) - mean) / scale
	if self_index is None:
		return -_score_adaptive_kde(X_scaled, X_train_scaled, h_local)
	self_index = np.asarray(self_index, dtype=np.int64).reshape(-1)
	if self_index.shape[0] != X_scaled.shape[0]:
		raise ValueError("self_index deve ter uma posicao por linha pontuada")
	out = np.empty((X_scaled.shape[0],), dtype=np.float64)
	is_kernel = self_index >= 0
	if np.any(~is_kernel):
		out[~is_kernel] = -_score_adaptive_kde(X_scaled[~is_kernel, :], X_train_scaled, h_local)
	if np.any(is_kernel):
		out[is_kernel] = -_loo_log_density(X_train_scaled, float(kde_entry["h_global"]), self_index[is_kernel])
	return out


def _score_group(X_score_raw: np.ndarray, kde_entry: dict[str, Any], self_index: np.ndarray | None = None) -> float:
	neg_log_density = _neg_log_density(X_score_raw, kde_entry, self_index)
	finite = np.isfinite(neg_log_density)
	if not np.any(finite):
		return 0.0
	return float(np.mean(neg_log_density[finite]))


def _unit_means(values: np.ndarray, unit_local: np.ndarray, n_units: int) -> np.ndarray:
	"""Media dos valores finitos por unidade; unidade sem valor finito -> 0.0 (mesma regra de _score_group)."""
	values = np.asarray(values, dtype=np.float64)
	unit_local = np.asarray(unit_local, dtype=np.int64)
	finite = np.isfinite(values)
	sums = np.bincount(unit_local[finite], weights=values[finite], minlength=int(n_units))
	counts = np.bincount(unit_local[finite], minlength=int(n_units))
	return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def _score_units(
	X_score_raw: np.ndarray,
	kde_entry: dict[str, Any],
	self_index: np.ndarray | None,
	unit_local: np.ndarray,
	n_units: int,
) -> np.ndarray:
	"""score_raw das unidades (grupo, mes) de um grupo: densidade de cada linha uma vez, media por unidade.

	A densidade de uma linha so depende do KDE do treino (nao das outras linhas pontuadas), logo o score de uma
	unidade nao depende de quais outros meses estao no painel.
	"""
	return _unit_means(_neg_log_density(X_score_raw, kde_entry, self_index), unit_local, n_units)


def _feature_scale_floor(X_all_raw: np.ndarray, valid_all: np.ndarray) -> np.ndarray:
	"""Piso da escala por feature: KDEADAPTIVE_SCALE_FLOOR_FRAC x desvio (ddof=0) da feature nas linhas validas do painel."""
	n_features = int(X_all_raw.shape[1])
	std = np.zeros((n_features,), dtype=np.float64)
	if np.any(valid_all):
		for j in range(n_features):
			std[j] = float(np.std(X_all_raw[valid_all, j]))
	return float(KDEADAPTIVE_SCALE_FLOOR_FRAC) * std


def _kde_entry(X_sample: np.ndarray, n_obs: int, scale_floor: np.ndarray | None = None) -> dict[str, Any]:
	"""Ajusta o KDE adaptativo de uma amostra; n_train = kernels (amostra, com cap), n_obs = linhas validas reais.

	scale_floor: piso da escala por feature (_feature_scale_floor do painel de ajuste); None = sem piso.
	"""
	X_scaled, h_local, scaler_mean, scaler_scale, h_global = _fit_kde_account(
		X_sample,
		alpha=float(KDEADAPTIVE_ALPHA),
		h_clip_min=float(KDEADAPTIVE_H_CLIP_MIN),
		h_clip_max=float(KDEADAPTIVE_H_CLIP_MAX),
		scale_floor=scale_floor,
	)
	return {
		"X_train_scaled": X_scaled,
		"h_local": h_local,
		"scaler_mean": scaler_mean,
		"scaler_scale": scaler_scale,
		"n_train": int(X_sample.shape[0]),
		"n_obs": int(n_obs),
		"h_global": float(h_global),
	}


def _group_positions(work: pd.DataFrame) -> tuple[list[tuple[str, str]], list[np.ndarray]]:
	"""Chaves (no_conta_5d, area_depto) em ordem de primeira aparicao e posicoes das linhas de cada grupo.

	Equivalente a iterar `work.groupby([...], sort=False)` sem materializar sub-DataFrames.
	"""
	if len(work) == 0:
		return [], []
	codes = work.groupby(["no_conta_5d", "area_depto"], sort=False).ngroup().to_numpy(dtype=np.int64, copy=False)
	keep = codes >= 0
	if not np.any(keep):
		return [], []
	n_groups = int(codes[keep].max()) + 1
	order = np.argsort(codes, kind="stable")
	order = order[keep[order]]
	counts = np.bincount(codes[keep], minlength=n_groups)
	bounds = np.concatenate([[0], np.cumsum(counts)])
	conta_arr = work["no_conta_5d"].to_numpy(copy=False)
	area_arr = work["area_depto"].to_numpy(copy=False)
	keys: list[tuple[str, str]] = []
	positions: list[np.ndarray] = []
	for g in range(n_groups):
		pos = order[bounds[g]:bounds[g + 1]]
		keys.append((str(conta_arr[pos[0]]), str(area_arr[pos[0]])))
		positions.append(pos)
	return keys, positions


def _sampling_plan(work: pd.DataFrame) -> dict[str, Any]:
	"""Amostras de kernels do ajuste (por grupo e global), deterministicas para o painel e os parametros vigentes.

	Usado pelo treino (_train_kde_models) e pelo calculo leave-one-out dos thresholds
	(_compute_decision_thresholds), que precisa saber quais linhas do painel viraram kernels.
	"""
	X_all_raw, valid_all = _extract_kde_features(work, KDE_FEATURE_COLUMNS)
	months_code, sign_code = _stratum_codes(work["data_lancto"], work["sign"])
	group_keys, group_positions = _group_positions(work)
	group_samples: dict[str, np.ndarray] = {}
	group_n_obs: dict[str, int] = {}
	for (no_conta_5d, area_depto), grp_idx in zip(group_keys, group_positions):
		key = f"{no_conta_5d}|{area_depto}"
		grp_valid_idx = grp_idx[valid_all[grp_idx]]
		group_n_obs[key] = int(grp_valid_idx.size)
		if grp_valid_idx.size < int(KDEADAPTIVE_MIN_LANCAMENTOS):
			continue
		group_samples[key] = _sample_group_indices_coded(
			grp_valid_idx,
			months_code,
			sign_code,
			cap=int(KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT),
			random_state=int(KDEADAPTIVE_RANDOM_STATE),
		)
	valid_idx = np.flatnonzero(valid_all).astype(np.int64, copy=False)
	global_sample = _sample_group_indices_coded(
		valid_idx,
		months_code,
		sign_code,
		cap=int(KDEADAPTIVE_GLOBAL_TRAIN_CAP),
		random_state=int(KDEADAPTIVE_RANDOM_STATE),
	)
	return {
		"X_all_raw": X_all_raw,
		"valid_all": valid_all,
		"scale_floor": _feature_scale_floor(X_all_raw, valid_all),
		"group_samples": group_samples,
		"group_n_obs": group_n_obs,
		"global_sample": global_sample,
		"n_valid": int(valid_idx.size),
	}


def _train_kde_models(
	train_full: pd.DataFrame,
	plan: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
	"""KDE por grupo (grupos com >= KDEADAPTIVE_MIN_LANCAMENTOS linhas validas) e KDE global (fallback).

	global_kde["train_groups_n_obs"] guarda as linhas validas de TODOS os grupos do treino (com e sem modelo
	proprio); o score usa esse mapa para is_new_account (conta ausente do treino) e is_small_group
	(grupo com historico abaixo do minimo). plan: _sampling_plan(train_full) ja calculado (o leave-one-out
	reutiliza o mesmo); None -> calculado aqui.
	"""
	work = _positional(train_full)
	if plan is None:
		plan = _sampling_plan(work)
	X_all_raw = plan["X_all_raw"]
	kde_models: dict[str, dict[str, Any]] = {}
	scale_floor = plan["scale_floor"]
	for key, sampled_idx in plan["group_samples"].items():
		kde_models[key] = _kde_entry(X_all_raw[sampled_idx, :], n_obs=plan["group_n_obs"][key], scale_floor=scale_floor)

	if plan["n_valid"] == 0:
		raise ValueError("Nao foi possivel treinar KDE global: nenhuma linha valida.")
	global_kde = _kde_entry(X_all_raw[plan["global_sample"], :], n_obs=plan["n_valid"], scale_floor=scale_floor)
	global_kde["train_groups_n_obs"] = {key: int(n) for key, n in plan["group_n_obs"].items()}
	global_kde["scale_floor"] = np.asarray(scale_floor, dtype=np.float64)

	n_train_values = np.asarray([entry["n_train"] for entry in kde_models.values()], dtype=np.float64)
	stats = {
		"kde_models_trained": int(len(kde_models)),
		"train_groups_fallback": int(len(plan["group_n_obs"]) - len(kde_models)),
		"n_train_distribution": _compute_n_train_distribution(n_train_values),
	}
	return kde_models, global_kde, stats


def _loo_self_indices(
	work: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	plan: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Posicao de cada linha do painel de ajuste na amostra de kernels do seu grupo e na do KDE global (-1 = fora).

	Usa a amostragem deterministica do ajuste (plan do _train_kde_models, ou recalculada se None) e confere que ela
	reproduz os kernels persistidos (n_train e coordenadas); divergencia indica painel diferente do usado no
	ajuste -> ValueError.
	"""
	if plan is None:
		plan = _sampling_plan(work)
	X_all_raw = plan["X_all_raw"]
	n_rows = int(len(work))
	own_self = np.full((n_rows,), -1, dtype=np.int64)
	global_self = np.full((n_rows,), -1, dtype=np.int64)

	def _check(entry: dict[str, Any], sampled: np.ndarray, label: str) -> None:
		expected = np.asarray(entry["X_train_scaled"], dtype=np.float32)
		rebuilt = ((X_all_raw[sampled, :] - np.asarray(entry["scaler_mean"])) / np.asarray(entry["scaler_scale"])).astype(np.float32)
		if int(entry.get("n_train", -1)) != int(sampled.size) or expected.shape != rebuilt.shape or not np.array_equal(expected, rebuilt):
			raise ValueError(
				f"Leave-one-out do KDEAdaptive: a amostra de kernels de {label} nao corresponde ao painel informado "
				"(os thresholds devem ser calculados sobre o mesmo painel e parametros do ajuste)."
			)

	for key, entry in kde_models.items():
		sampled = plan["group_samples"].get(key)
		if sampled is None:
			raise ValueError(f"Leave-one-out do KDEAdaptive: grupo {key} com modelo proprio ausente do painel de ajuste.")
		_check(entry, sampled, f"grupo {key}")
		own_self[sampled] = np.arange(sampled.size, dtype=np.int64)
	if plan["n_valid"] > 0:
		_check(global_kde, plan["global_sample"], "KDE global")
		global_self[plan["global_sample"]] = np.arange(plan["global_sample"].size, dtype=np.int64)
	return own_self, global_self


_UnitTask = tuple[np.ndarray, dict[str, Any], "np.ndarray | None", np.ndarray, int]
# Linhas em fallback (KDE global, ~10 mil kernels) sao pontuadas em lotes paralelos quando ha pelo menos
# FALLBACK_PARALLEL_MIN_CHUNKS blocos internos (_chunk_rows) por worker; abaixo disso, uma chamada sequencial.
# Constante local (ajuste de desempenho, sem efeito no resultado alem do arredondamento de BLAS).
FALLBACK_PARALLEL_MIN_CHUNKS = 4


def _fallback_block(X_rows: np.ndarray, global_kde: dict[str, Any], self_index: np.ndarray | None) -> np.ndarray:
	"""-log densidade de um lote de linhas contra o KDE global, com 1 thread BLAS (worker do joblib)."""
	with threadpool_limits(limits=1):
		return _neg_log_density(X_rows, global_kde, self_index)


def _fallback_neg_log_density(
	X_rows: np.ndarray,
	global_kde: dict[str, Any],
	self_index: np.ndarray | None,
	n_jobs: int,
) -> np.ndarray:
	"""-log densidade das linhas dos grupos sem modelo proprio contra o KDE global.

	n_jobs > 1 e linhas para >= 2 lotes de FALLBACK_PARALLEL_MIN_CHUNKS blocos internos: lotes contiguos (limites
	multiplos do bloco interno de _score_adaptive_kde) em paralelo (loky), 1 thread BLAS por worker. A densidade de
	cada linha e a mesma soma; so muda o arredondamento do produto matricial (BLAS com 1 thread x multithread):
	diferenca medida <= 1.8e-15 em -log densidade (painel de 6 milhoes, 200 mil linhas), a mesma ordem da variacao
	por numero de threads que ja existia. Caso contrario, uma chamada sequencial (identica a versao anterior).
	"""
	n_rows = int(X_rows.shape[0])
	n_jobs_eff = max(int(n_jobs), 1)
	step = _chunk_rows(max(int(global_kde.get("n_train", 0)), 1), KDEADAPTIVE_SCORE_CHUNK_SIZE)
	min_block = step * int(FALLBACK_PARALLEL_MIN_CHUNKS)
	n_blocks = min(n_jobs_eff, n_rows // max(min_block, 1))
	if n_blocks <= 1:
		return _neg_log_density(X_rows, global_kde, self_index)
	block = -(-n_rows // n_blocks)
	block = -(-block // step) * step
	bounds = [(start, min(start + block, n_rows)) for start in range(0, n_rows, block)]
	parts = Parallel(n_jobs=len(bounds), backend="loky")(
		delayed(_fallback_block)(X_rows[a:b], global_kde, None if self_index is None else self_index[a:b]) for a, b in bounds
	)
	return np.concatenate(parts).astype(np.float64, copy=False)


def _score_model_group_batch(batch: list[_UnitTask]) -> list[np.ndarray]:
	"""Pontua um lote de grupos com modelo proprio (score_raw por unidade de cada grupo); 1 thread BLAS por worker."""
	with threadpool_limits(limits=1):
		return [_score_units(X_score_raw, kde_entry, self_index, unit_local, n_units) for X_score_raw, kde_entry, self_index, unit_local, n_units in batch]


def _score_model_groups(tasks: list[_UnitTask], n_jobs: int) -> list[np.ndarray]:
	"""Pontua grupos com modelo proprio em lotes; paralelo (loky) quando ha mais de um lote e n_jobs > 1.

	O resultado e identico ao sequencial: cada grupo e pontuado pela mesma funcao com 1 thread BLAS.
	"""
	batch_size = max(int(KDEADAPTIVE_PARALLEL_BATCH_GROUPS), 1)
	batches = [tasks[i:i + batch_size] for i in range(0, len(tasks), batch_size)]
	if not batches:
		return []
	n_jobs_eff = max(int(n_jobs), 1)
	if n_jobs_eff <= 1 or len(batches) <= 1:
		results = [_score_model_group_batch(batch) for batch in batches]
	else:
		results = Parallel(n_jobs=min(n_jobs_eff, len(batches)), backend="loky")(
			delayed(_score_model_group_batch)(batch) for batch in batches
		)
	return [value for batch_result in results for value in batch_result]


def _score_panel_groups(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	n_jobs: int = N_JOBS,
	self_indices: tuple[np.ndarray, np.ndarray] | None = None,
	features: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
	"""Pontua todas as unidades (no_conta_5d, area_depto, mes-calendario de data_lancto) de um painel.

	A unidade de decisao e fixa (grupo, mes), independente do periodo pontuado: o score_raw de uma unidade e a media
	de -log densidade das suas linhas sob o KDE do GRUPO, e cada linha so depende do treino. Linhas sem data formam
	a unidade (grupo, UNIT_NO_DATE) (has_date=False).
	- grupos com modelo proprio: densidade das linhas do grupo uma vez, media por unidade; lotes de grupos,
	  opcionalmente em paralelo;
	- grupos sem modelo: linhas pontuadas contra o KDE global (_fallback_neg_log_density: lotes paralelos quando ha
	  muitas linhas), agregadas por unidade (bincount);
	- linhas sem todas as features finitas nao entram no score; unidade sem nenhuma linha valida nao e pontuada
	  (score_raw=NaN, is_fallback=True);
	- self_indices (so no painel de ajuste): posicoes das linhas nas amostras de kernels (ver _loo_self_indices),
	  para densidade leave-one-out;
	- is_new_account: conta (no_conta_5d) ausente do treino; is_small_group: grupo presente no treino com
	  menos de KDEADAPTIVE_MIN_LANCAMENTOS linhas validas (sem modelo proprio); n_train/n_obs sao do grupo;
	- features: (X_all_raw, valid_all) de _extract_kde_features(df) ja calculados (ex.: o plano de amostragem do
	  painel de ajuste); None -> extraidos aqui.
	"""
	work = _positional(df)
	X_all_raw, valid_all = features if features is not None else _extract_kde_features(work, KDE_FEATURE_COLUMNS)
	group_keys, group_positions = _group_positions(work)
	n_groups = len(group_keys)
	own_self, global_self = self_indices if self_indices is not None else (None, None)

	train_groups_n_obs = dict(global_kde.get("train_groups_n_obs") or {}) if isinstance(global_kde, dict) else {}
	train_accounts = {key.split("|", 1)[0] for key in train_groups_n_obs}
	global_n_train = int(global_kde.get("n_train", 0)) if isinstance(global_kde, dict) else 0

	# Unidades (grupo, mes) em ordem de primeira aparicao das linhas.
	n_rows = int(len(work))
	month_code = _month_codes(work["data_lancto"]) if n_rows > 0 else np.empty((0,), dtype=np.int64)
	group_of_row = np.full((n_rows,), -1, dtype=np.int64)
	for g, pos in enumerate(group_positions):
		group_of_row[pos] = g
	# Linhas sem grupo (chave nula) ficam fora, como em _group_positions.
	in_group = np.flatnonzero(group_of_row >= 0)
	unit_code = np.full((n_rows,), -1, dtype=np.int64)
	if in_group.size > 0:
		unit_code[in_group] = (
			pd.DataFrame({"g": group_of_row[in_group], "m": month_code[in_group]})
			.groupby(["g", "m"], sort=False)
			.ngroup()
			.to_numpy(dtype=np.int64, copy=False)
		)
	n_units = int(unit_code[in_group].max()) + 1 if in_group.size > 0 else 0
	unit_order = in_group[np.argsort(unit_code[in_group], kind="stable")]
	n_rows_group = np.bincount(unit_code[in_group], minlength=n_units).astype(np.int64)
	in_group_valid = in_group[valid_all[in_group]]
	n_rows_valid = np.bincount(unit_code[in_group_valid], minlength=n_units).astype(np.int64)
	unit_first_row = unit_order[np.concatenate([[0], np.cumsum(n_rows_group)[:-1]])] if n_units > 0 else np.empty((0,), dtype=np.int64)
	unit_group = group_of_row[unit_first_row]
	unit_month = month_code[unit_first_row]

	# Atributos por grupo (replicados nas unidades do grupo).
	g_has_model = np.zeros((n_groups,), dtype=bool)
	g_is_new_account = np.zeros((n_groups,), dtype=bool)
	g_is_small_group = np.zeros((n_groups,), dtype=bool)
	g_n_train = np.zeros((n_groups,), dtype=np.int64)
	g_n_obs = np.zeros((n_groups,), dtype=np.int64)

	score_raw = np.full((n_units,), np.nan, dtype=np.float64)
	model_units: list[np.ndarray] = []
	model_tasks: list[_UnitTask] = []
	fallback_rows: list[np.ndarray] = []
	for g, ((no_conta_5d, area_depto), pos) in enumerate(zip(group_keys, group_positions)):
		key = f"{no_conta_5d}|{area_depto}"
		kde_entry = kde_models.get(key)
		g_has_model[g] = kde_entry is not None
		g_is_new_account[g] = str(no_conta_5d) not in train_accounts
		g_is_small_group[g] = key in train_groups_n_obs and int(train_groups_n_obs[key]) < int(KDEADAPTIVE_MIN_LANCAMENTOS)
		g_n_train[g] = int(kde_entry.get("n_train", 0)) if kde_entry is not None else global_n_train
		g_n_obs[g] = int(kde_entry.get("n_obs", kde_entry.get("n_train", 0))) if kde_entry is not None else int(train_groups_n_obs.get(key, 0))
		valid_pos = pos[valid_all[pos]]
		if valid_pos.size == 0:
			continue
		if kde_entry is not None:
			units_here, unit_local = np.unique(unit_code[valid_pos], return_inverse=True)
			model_units.append(units_here)
			model_tasks.append(
				(X_all_raw[valid_pos, :], kde_entry, None if own_self is None else own_self[valid_pos], unit_local.reshape(-1), int(units_here.size))
			)
		else:
			fallback_rows.append(valid_pos)

	if fallback_rows:
		rows = np.concatenate(fallback_rows)
		neg_log_density = _fallback_neg_log_density(
			X_all_raw[rows, :], global_kde, None if global_self is None else global_self[rows], n_jobs=n_jobs
		)
		fallback_units = np.unique(unit_code[rows])
		score_raw[fallback_units] = _unit_means(neg_log_density, unit_code[rows], n_units)[fallback_units]

	if model_tasks:
		for units_here, unit_scores in zip(model_units, _score_model_groups(model_tasks, n_jobs=n_jobs)):
			score_raw[units_here] = np.asarray(unit_scores, dtype=np.float64)

	has_model = g_has_model[unit_group]
	is_fallback = (~has_model) | (n_rows_valid == 0)
	return {
		"no_conta_5d": np.array([group_keys[g][0] for g in unit_group], dtype=object),
		"area_depto": np.array([group_keys[g][1] for g in unit_group], dtype=object),
		UNIT_MONTH_COLUMN: _month_code_labels(unit_month),
		"has_date": unit_month != _STRATUM_UNKNOWN_MONTH,
		"score_raw": score_raw,
		"is_fallback": is_fallback,
		"is_new_account": g_is_new_account[unit_group],
		"is_small_group": g_is_small_group[unit_group],
		"n_train": g_n_train[unit_group],
		"n_obs": g_n_obs[unit_group],
		"n_rows_group": n_rows_group,
		"n_rows_valid": n_rows_valid,
	}


def _build_score_groups(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any] | None = None,
	n_jobs: int = N_JOBS,
) -> pd.DataFrame:
	"""Uma linha por unidade (no_conta_5d, area_depto, mes_lancto) com score_raw, threshold aplicado e decisao."""
	scored = _score_panel_groups(df, kde_models=kde_models, global_kde=global_kde, n_jobs=n_jobs)
	return _apply_group_thresholds(scored, threshold=threshold, threshold_global=threshold_global, thresholds_by_size=thresholds_by_size)


def score_rows_atipico_degree(score_df: pd.DataFrame, payload: dict[str, Any], n_jobs: int = N_JOBS) -> np.ndarray:
	"""atipico_degree por linha de score_df (mesma ordem), como no modulo: cada linha herda o grau da sua unidade
	(no_conta_5d, area_depto, mes-calendario de data_lancto), com os thresholds do payload (limiar 1.0).

	score_df ja preparado (_prepare_reference_keys ou equivalente: chaves como str, data_lancto datetime).
	"""
	work = _positional(score_df)
	groups_df = _build_score_groups(
		work,
		kde_models=payload["kde_models"],
		global_kde=payload["global_kde"],
		threshold=float(payload["threshold"]),
		threshold_global=float(payload["threshold_global"]),
		thresholds_by_size=payload.get("thresholds_by_size"),
		n_jobs=n_jobs,
	)
	if len(groups_df) == 0:
		return np.zeros((len(work),), dtype=np.float64)
	result_df, _ = _merge_group_scores(work, groups_df)
	return result_df["atipico_degree"].to_numpy(dtype=np.float64, copy=True)


def _apply_group_thresholds(
	scored: dict[str, np.ndarray],
	*,
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any] | None,
) -> pd.DataFrame:
	"""Regra de decisao sobre os arrays de _score_panel_groups: threshold da faixa de n_rows_valid da unidade."""
	n_groups = int(scored["score_raw"].shape[0])
	if n_groups == 0:
		return pd.DataFrame(columns=SCORE_GROUP_COLUMNS)

	size_bucket, threshold_used, atipico_degree, atipico = _unit_decisions(
		scored["score_raw"],
		scored["is_fallback"],
		scored["n_rows_valid"],
		threshold=threshold,
		threshold_global=threshold_global,
		thresholds_by_size=thresholds_by_size,
	)

	return pd.DataFrame(
		{
			"no_conta_5d": scored["no_conta_5d"],
			"area_depto": scored["area_depto"],
			UNIT_MONTH_COLUMN: scored[UNIT_MONTH_COLUMN],
			"atipico": atipico,
			"atipico_degree": atipico_degree,
			"score_raw": scored["score_raw"],
			"n_train": scored["n_train"],
			"n_obs": scored["n_obs"],
			"size_bucket": size_bucket,
			"threshold_used": threshold_used,
			"is_fallback": scored["is_fallback"],
			"is_new_account": scored["is_new_account"],
			"is_small_group": scored["is_small_group"],
			"n_rows_group": scored["n_rows_group"],
			"n_rows_valid": scored["n_rows_valid"],
		},
		columns=SCORE_GROUP_COLUMNS,
	)


def _unit_decisions(
	score_raw: np.ndarray,
	is_fallback: np.ndarray,
	n_rows_valid: np.ndarray,
	*,
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""(size_bucket, threshold_used, atipico_degree, atipico) por unidade.

	threshold da faixa de n_rows_valid DA UNIDADE: tabela das unidades com modelo proprio (thresholds_by_size) ou,
	para unidades em fallback, thresholds_by_size["fallback"]; tabela desativada/ausente -> threshold (com modelo) ou
	threshold_global (fallback), com size_bucket = "all".
	"""
	is_fallback = np.asarray(is_fallback, dtype=bool)
	n_rows = np.asarray(n_rows_valid, dtype=np.int64)
	bucket_model, threshold_model = _band_lookup(n_rows, thresholds_by_size, threshold)
	fallback_table = thresholds_by_size.get("fallback") if isinstance(thresholds_by_size, dict) else None
	bucket_fallback, threshold_fallback = _band_lookup(n_rows, fallback_table, threshold_global)
	size_bucket = np.where(is_fallback, bucket_fallback, bucket_model).astype(object)
	threshold_used = np.where(is_fallback, threshold_fallback, threshold_model).astype(np.float64)
	atipico_degree = np.asarray(score_raw, dtype=np.float64) / np.maximum(threshold_used, 1e-12)
	atipico = (atipico_degree > 1.0).astype(np.int64)
	return size_bucket, threshold_used, atipico_degree, atipico


def _loo_unit_arrays(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	n_jobs: int = N_JOBS,
	plan: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
	"""score_raw leave-one-out (float64), is_fallback, n_obs (do grupo) e n_rows_valid (da unidade) das unidades
	(grupo, mes) COM data do painel de ajuste.

	plan: o _sampling_plan(df) usado no ajuste (None -> recalculado); suas features sao reutilizadas no score.
	"""
	work = _positional(df)
	if plan is None:
		plan = _sampling_plan(work)
	self_indices = _loo_self_indices(work, kde_models=kde_models, global_kde=global_kde, plan=plan)
	scored = _score_panel_groups(
		work,
		kde_models=kde_models,
		global_kde=global_kde,
		n_jobs=n_jobs,
		self_indices=self_indices,
		features=(plan["X_all_raw"], plan["valid_all"]),
	)
	dated = np.asarray(scored["has_date"], dtype=bool)
	return {
		"score_raw": np.asarray(scored["score_raw"], dtype=np.float64)[dated],
		"is_fallback": np.asarray(scored["is_fallback"], dtype=bool)[dated],
		"n_obs": np.asarray(scored["n_obs"], dtype=np.int64)[dated],
		"n_rows_valid": np.asarray(scored["n_rows_valid"], dtype=np.int64)[dated],
	}


def _decision_thresholds_from_arrays(units: dict[str, np.ndarray], contamination: float) -> tuple[float, float, dict[str, Any]]:
	"""(threshold, threshold_global, thresholds_by_size) a partir dos arrays por unidade de _loo_unit_arrays.

	threshold: quantil 1-contamination das unidades com modelo proprio (todas, se nao houver);
	threshold_global: idem para as unidades em fallback; thresholds_by_size: quantis por faixa de n_rows_valid da
	unidade (com modelo; em "fallback", as unidades em fallback).
	"""
	stream_scores = np.asarray(units["score_raw"], dtype=np.float64)
	stream_is_fallback = np.asarray(units["is_fallback"], dtype=bool)
	individual_scores = stream_scores[~stream_is_fallback]
	individual_scores = individual_scores[np.isfinite(individual_scores)]
	global_scores = stream_scores[stream_is_fallback]
	global_scores = global_scores[np.isfinite(global_scores)]
	all_scores = stream_scores[np.isfinite(stream_scores)]

	threshold = _quantile_threshold(individual_scores if individual_scores.size > 0 else all_scores, contamination)
	threshold_global = _quantile_threshold(global_scores if global_scores.size > 0 else all_scores, contamination)
	thresholds_by_size = _compute_thresholds_by_size_from_arrays(
		stream_scores, stream_is_fallback, np.asarray(units["n_rows_valid"], dtype=np.int64), contamination
	)
	return threshold, threshold_global, thresholds_by_size


def _compute_decision_thresholds(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	n_jobs: int = N_JOBS,
) -> tuple[float, float, dict[str, Any], int]:
	"""Thresholds de decisao sobre as unidades (grupo, mes) do proprio painel de ajuste (modelo final ou auxiliar).

	As densidades das linhas que sao kernels da amostra do seu grupo (ou do KDE global, para grupos em
	fallback) sao leave-one-out: sem auto-inclusao, o score de treino fica na mesma escala de um painel
	novo. Mesma unidade do score: (no_conta_5d, area_depto, mes-calendario); unidades sem data ficam fora.
	threshold: quantil 1-contamination das unidades com modelo proprio (todas, se nao houver);
	threshold_global: idem para as unidades em fallback; thresholds_by_size por faixa de n_rows_valid da unidade.
	Retorna (threshold, threshold_global, thresholds_by_size, n_unidades).
	"""
	units = _loo_unit_arrays(df, kde_models=kde_models, global_kde=global_kde, n_jobs=n_jobs)
	threshold, threshold_global, thresholds_by_size = _decision_thresholds_from_arrays(units, KDEADAPTIVE_CONTAMINATION)
	return threshold, threshold_global, thresholds_by_size, int(len(units["score_raw"]))


def _holdout_diagnostics_block(
	*,
	enabled: bool,
	threshold_train_only: float | None = None,
	threshold_test_calibrated: float | None = None,
	anomaly_rate_test: float | None = None,
	n_test: int | None = None,
) -> dict[str, Any]:
	"""Bloco holdout_diagnostics do meta (escala de score_raw, grupos); None quando desativado/indefinido."""
	threshold_delta_abs: float | None = None
	threshold_delta_rel: float | None = None
	threshold_stability_warning: bool | None = None
	if threshold_train_only is not None and threshold_test_calibrated is not None:
		threshold_delta_abs = float(abs(float(threshold_train_only) - float(threshold_test_calibrated)))
		denominator = abs(float(threshold_train_only))
		threshold_delta_rel = float(threshold_delta_abs / denominator) if denominator > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(KDEADAPTIVE_THRESHOLD_STABILITY_ALERT))
	return {
		"enabled": bool(enabled),
		"method": HOLDOUT_METHOD,
		"holdout_months": int(TEST_HOLDOUT_MONTHS),
		"threshold_train_only": None if threshold_train_only is None else float(threshold_train_only),
		"threshold_test_calibrated": None if threshold_test_calibrated is None else float(threshold_test_calibrated),
		"anomaly_rate_test": None if anomaly_rate_test is None else float(anomaly_rate_test),
		"contamination": float(KDEADAPTIVE_CONTAMINATION),
		"threshold_delta_abs": threshold_delta_abs,
		"threshold_delta_rel": threshold_delta_rel,
		"threshold_stability_warning": threshold_stability_warning,
		"n_test": None if n_test is None else int(n_test),
		"granularity": (
			"unidades (no_conta_5d, area_depto, mes-calendario de data_lancto) do painel_test, a mesma unidade do "
			"score; unidades sem data fora; thresholds na escala de score_raw; threshold_train_only = threshold leave-one-out do auxiliar no painel_train; "
			"threshold_test_calibrated = quantil das unidades com modelo proprio (o threshold de decisao pooled quando "
			"threshold_source = holdout_painel_test; as unidades sao decididas pelos thresholds da faixa de n_rows_valid); "
			"anomaly_rate_test = fracao de unidades acima dos thresholds leave-one-out do auxiliar (por faixa de n_rows_valid)"
		),
	}


def _format_holdout_log(holdout: dict[str, Any]) -> str:
	parts = []
	for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_rel"]:
		value = holdout.get(key)
		parts.append(f"{key}={'None' if value is None else f'{float(value):.6f}'}")
	parts.append(f"threshold_stability_warning={holdout.get('threshold_stability_warning')}")
	parts.append(f"n_test={holdout.get('n_test')}")
	return "; ".join(parts)


def _compute_holdout_calibration(
	train_df: pd.DataFrame,
	test_df: pd.DataFrame,
	*,
	diagnostics: bool,
	n_jobs: int = N_JOBS,
) -> dict[str, Any]:
	"""KDEs auxiliares ajustados SO no painel_train (mesmos parametros e caps) e unidades do painel_test pontuadas por eles.

	Os scores do painel_test sao fora da amostra (incluem o erro de ajuste de cada KDE, que nenhuma estatistica do
	treino observa) e calibram os thresholds de DECISAO (_holdout_decision_thresholds); por isso o auxiliar e sempre
	ajustado, independentemente de HOLDOUT_DIAGNOSTICS. A unidade de calibracao e a unidade de decisao do score:
	(no_conta_5d, area_depto, mes-calendario de data_lancto). E fixa e nao depende do periodo de score (o treino nao
	le START_SCORE/END_SCORE): o score_raw e uma media sobre as linhas da unidade e sua dispersao depende de
	quantas linhas entram, entao calibracao e score precisam da mesma unidade. Unidades sem data (NaT) sao
	pontuadas mas ficam fora dos quantis (nao sao um mes-calendario; contadas em units_no_date_excluded).
	Com diagnostics=True, mede tambem a regra leave-one-out do auxiliar nessas unidades (threshold_train_only,
	anomaly_rate_test). O auxiliar e descartado ao final; guardam-se so os arrays por unidade (inclusive os
	leave-one-out do auxiliar no painel_train, "aux_loo", para recalcular o diagnostico no --recalibrate).
	"""
	train_work = _positional(train_df)
	train_plan = _sampling_plan(train_work) if diagnostics else None
	aux_models, aux_global_kde, _ = _train_kde_models(train_work, plan=train_plan)
	scored_all = _score_panel_groups(test_df, kde_models=aux_models, global_kde=aux_global_kde, n_jobs=n_jobs)
	dated = np.asarray(scored_all["has_date"], dtype=bool)
	scored = {field: np.asarray(values)[dated] for field, values in scored_all.items()}
	score_raw = np.asarray(scored["score_raw"], dtype=np.float64)
	is_fallback = np.asarray(scored["is_fallback"], dtype=bool)
	aux_n_obs = np.asarray(scored["n_obs"], dtype=np.int64)
	n_rows_valid = np.asarray(scored["n_rows_valid"], dtype=np.int64)
	holdout = _holdout_diagnostics_block(enabled=False)
	aux_loo: dict[str, np.ndarray] | None = None
	if diagnostics:
		aux_loo = _loo_unit_arrays(train_work, kde_models=aux_models, global_kde=aux_global_kde, n_jobs=n_jobs, plan=train_plan)
		holdout = _holdout_block_from_arrays(
			aux_loo, {"score_raw": score_raw, "is_fallback": is_fallback, "n_rows_valid": n_rows_valid}, KDEADAPTIVE_CONTAMINATION
		)
	del aux_models, aux_global_kde, train_plan
	return {
		"keys": [f"{c}|{a}" for c, a in zip(scored["no_conta_5d"], scored["area_depto"])],
		"score_raw": score_raw,
		"is_fallback": is_fallback,
		"n_obs": aux_n_obs,
		"n_rows_valid": n_rows_valid,
		"n_months": int(len(np.unique(scored[UNIT_MONTH_COLUMN]))) if len(score_raw) > 0 else 0,
		"units_no_date_excluded": int((~dated).sum()),
		"holdout": holdout,
		"aux_loo": aux_loo,
	}


def _holdout_block_from_arrays(
	aux_loo: dict[str, np.ndarray],
	test_units: dict[str, np.ndarray],
	contamination: float,
) -> dict[str, Any]:
	"""Bloco holdout_diagnostics a partir dos arrays por unidade (treino e --recalibrate usam esta mesma funcao).

	aux_loo: unidades do painel_train sob o auxiliar com densidade leave-one-out (thresholds do auxiliar);
	test_units: unidades datadas do painel_test sob o auxiliar (score_raw, is_fallback, n_rows_valid da unidade).
	"""
	score_raw = np.asarray(test_units["score_raw"], dtype=np.float64)
	is_fallback = np.asarray(test_units["is_fallback"], dtype=bool)
	finite = np.isfinite(score_raw)
	individual = score_raw[finite & ~is_fallback]
	threshold_test_calibrated = _quantile_threshold(individual if individual.size > 0 else score_raw[finite], contamination)
	threshold_train_only, threshold_global_aux, thresholds_by_size_aux = _decision_thresholds_from_arrays(aux_loo, contamination)
	n_test = int(finite.sum())
	if n_test == 0:
		return _holdout_diagnostics_block(enabled=True, threshold_train_only=threshold_train_only, n_test=0)
	_, _, _, atipico = _unit_decisions(
		score_raw,
		is_fallback,
		np.asarray(test_units["n_rows_valid"], dtype=np.int64),
		threshold=threshold_train_only,
		threshold_global=threshold_global_aux,
		thresholds_by_size=thresholds_by_size_aux,
	)
	return _holdout_diagnostics_block(
		enabled=True,
		threshold_train_only=threshold_train_only,
		threshold_test_calibrated=threshold_test_calibrated,
		anomaly_rate_test=float((atipico[finite] == 1).mean()),
		n_test=n_test,
	)


def _holdout_decision_thresholds(
	calibration: dict[str, Any],
	*,
	loo_thresholds: tuple[float, float, dict[str, Any]],
	contamination: float | None = None,
) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
	"""Thresholds de DECISAO calibrados fora da amostra: unidades (grupo, mes) do painel_test sob os KDEs auxiliares.

	threshold = quantil (1 - contamination) do score_raw das unidades do painel_test com modelo proprio no auxiliar;
	thresholds_by_size = mesmos quantis por faixa de n_rows_valid da unidade (_compute_thresholds_by_size_from_arrays),
	threshold_global e thresholds_by_size["fallback"] idem com as unidades em fallback. Com menos de
	KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS unidades com modelo no painel_test, vale a calibracao leave-one-out do modelo
	final (threshold_source = "loo_in_sample", com aviso); o mesmo vale para threshold_global/fallback com poucas
	unidades em fallback. calibration: score_raw, is_fallback, n_rows_valid (+ n_months, units_no_date_excluded).
	contamination=None usa KDEADAPTIVE_CONTAMINATION. Devolve (threshold, threshold_global, thresholds_by_size, info).
	"""
	contamination = float(KDEADAPTIVE_CONTAMINATION) if contamination is None else float(contamination)
	threshold_loo, threshold_global_loo, thresholds_by_size_loo = loo_thresholds
	score_raw = np.asarray(calibration["score_raw"], dtype=np.float64)
	is_fallback = np.asarray(calibration["is_fallback"], dtype=bool)
	finite = np.isfinite(score_raw)
	with_model = finite & ~is_fallback
	in_fallback = finite & is_fallback
	min_groups = int(SIZE_BUCKET_MIN_GROUPS)
	info: dict[str, Any] = {
		"threshold_source": "holdout_painel_test",
		"threshold_global_source": "holdout_painel_test",
		"calibration_unit": CALIBRATION_UNIT,
		"calibration_unit_keys": ["no_conta_5d", "area_depto", UNIT_MONTH_COLUMN],
		"n_months": int(calibration.get("n_months", 0)),
		"units_no_date_excluded": int(calibration.get("units_no_date_excluded", 0)),
		"holdout_groups_with_model": int(with_model.sum()),
		"holdout_groups_fallback": int(in_fallback.sum()),
		"min_groups": min_groups,
		"threshold_loo": float(threshold_loo),
		"threshold_global_loo": float(threshold_global_loo),
	}
	if int(with_model.sum()) < min_groups:
		info["threshold_source"] = "loo_in_sample"
		info["threshold_global_source"] = "loo_in_sample"
		return float(threshold_loo), float(threshold_global_loo), thresholds_by_size_loo, info

	threshold = _quantile_threshold(score_raw[with_model], contamination)
	n_rows_valid = np.asarray(calibration["n_rows_valid"], dtype=np.int64)
	thresholds_by_size = _compute_thresholds_by_size_from_arrays(score_raw, is_fallback, n_rows_valid, contamination)
	if int(in_fallback.sum()) >= min_groups:
		threshold_global = _quantile_threshold(score_raw[in_fallback], contamination)
	else:
		threshold_global = float(threshold_global_loo)
		thresholds_by_size["fallback"] = dict(thresholds_by_size_loo.get("fallback") or {})
		info["threshold_global_source"] = "loo_in_sample"
	return float(threshold), float(threshold_global), thresholds_by_size, info


def _build_recalibration(calibration: dict[str, Any], loo_units: dict[str, np.ndarray]) -> dict[str, Any]:
	"""Bloco `recalibration` do payload: arrays por unidade (grupo, mes) de onde saem TODOS os thresholds.

	reference.holdout_score_raw (+ holdout_is_fallback, holdout_n_rows_valid): unidades datadas do painel_test sob o
	auxiliar; reference.loo_score_raw (+ loo_is_fallback, loo_n_rows_valid): leave-one-out do modelo final
	(train+test); holdout: leave-one-out do auxiliar no painel_train (None sem diagnostico). n_rows_valid = linhas
	validas da unidade (faixas dos thresholds). float64: os quantis precisam reproduzir os thresholds exatamente.
	"""
	aux_loo = calibration.get("aux_loo")
	empty_int = np.empty((0,), dtype=np.int64)
	return {
		"schema_version": RECALIBRATION_SCHEMA_VERSION,
		"degree_orientation": "maior = mais atipico",
		"reference": {
			"holdout_score_raw": np.asarray(calibration.get("score_raw", np.empty((0,))), dtype=np.float64),
			"loo_score_raw": np.asarray(loo_units["score_raw"], dtype=np.float64),
		},
		"rule": RECALIBRATION_RULE,
		"holdout": None
		if aux_loo is None
		else {
			"aux_loo_score_raw": np.asarray(aux_loo["score_raw"], dtype=np.float64),
			"aux_loo_is_fallback": np.asarray(aux_loo["is_fallback"], dtype=bool),
			"aux_loo_n_rows_valid": np.asarray(aux_loo["n_rows_valid"], dtype=np.int64),
		},
		"holdout_is_fallback": np.asarray(calibration.get("is_fallback", np.empty((0,), dtype=bool)), dtype=bool),
		"holdout_n_rows_valid": np.asarray(calibration.get("n_rows_valid", empty_int), dtype=np.int64),
		"loo_is_fallback": np.asarray(loo_units["is_fallback"], dtype=bool),
		"loo_n_rows_valid": np.asarray(loo_units["n_rows_valid"], dtype=np.int64),
		"n_months": int(calibration.get("n_months", 0)),
		"units_no_date_excluded": int(calibration.get("units_no_date_excluded", 0)),
	}


def _thresholds_from_recalibration(
	recalibration: dict[str, Any],
	contamination: float,
) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
	"""(threshold, threshold_global, thresholds_by_size, calibration_info) a partir do bloco `recalibration`.

	Mesma funcao no treino e no --recalibrate: leave-one-out do modelo final como referencia/fallback e unidades do
	painel_test sob o auxiliar (_holdout_decision_thresholds), inclusive a escolha de threshold_source.
	"""
	loo_thresholds = _decision_thresholds_from_arrays(
		{
			"score_raw": recalibration["reference"]["loo_score_raw"],
			"is_fallback": recalibration["loo_is_fallback"],
			"n_rows_valid": recalibration["loo_n_rows_valid"],
		},
		contamination,
	)
	calibration = {
		"score_raw": recalibration["reference"]["holdout_score_raw"],
		"is_fallback": recalibration["holdout_is_fallback"],
		"n_rows_valid": recalibration["holdout_n_rows_valid"],
		"n_months": recalibration["n_months"],
		"units_no_date_excluded": recalibration["units_no_date_excluded"],
	}
	return _holdout_decision_thresholds(calibration, loo_thresholds=loo_thresholds, contamination=contamination)


def _recalibrated_holdout(recalibration: dict[str, Any], contamination: float) -> dict[str, Any] | None:
	"""Bloco holdout_diagnostics recalculado a partir do bloco `recalibration` (None se nao houve diagnostico)."""
	holdout = recalibration.get("holdout")
	if holdout is None:
		return None
	return _holdout_block_from_arrays(
		{"score_raw": holdout["aux_loo_score_raw"], "is_fallback": holdout["aux_loo_is_fallback"], "n_rows_valid": holdout["aux_loo_n_rows_valid"]},
		{
			"score_raw": recalibration["reference"]["holdout_score_raw"],
			"is_fallback": recalibration["holdout_is_fallback"],
			"n_rows_valid": recalibration["holdout_n_rows_valid"],
		},
		contamination,
	)


def _warn_if_loo_fallback(info: dict[str, Any]) -> None:
	"""Aviso quando o threshold de decisao nao pode ser calibrado no painel_test (poucas unidades com modelo)."""
	if info.get("threshold_source") != "loo_in_sample":
		return
	_report_problem(
		(
			"AVISO KDEAdaptive: painel_test com "
			f"{info.get('holdout_groups_with_model')} unidades (grupo, mes) com modelo proprio no auxiliar (< {info.get('min_groups')}); "
			"thresholds de decisao calibrados por leave-one-out no treino (threshold_source=loo_in_sample). "
			"A taxa de atipicos fora da amostra tende a ficar ACIMA de contamination."
		),
		process_step="aviso - calibracao de thresholds",
		is_error=False,
	)


def _count_small_groups(score_groups_df: pd.DataFrame) -> tuple[int, int]:
	"""(grupos com menos de KDEADAPTIVE_MIN_LANCAMENTOS linhas validas, grupos sem linha valida)."""
	if len(score_groups_df) == 0 or "n_rows_valid" not in score_groups_df.columns:
		return 0, 0
	n_valid = pd.to_numeric(score_groups_df["n_rows_valid"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
	small = int((n_valid < int(KDEADAPTIVE_MIN_LANCAMENTOS)).sum())
	no_valid = int((n_valid == 0).sum())
	return small, no_valid


def _merge_row_bands(n_rows_valid: np.ndarray, min_units: int | None = None) -> list[int | None]:
	"""Limites superiores (inclusivos; None = sem limite) das faixas efetivas de n_rows_valid.

	Parte de UNIT_ROWS_BAND_EDGES e funde, da menor para a maior, as faixas candidatas ate cada faixa ter pelo menos
	min_units unidades de referencia; o resto incompleto do topo e fundido com a ultima faixa fechada. Depende so das
	contagens (nao da contamination nem dos scores): treino e --recalibrate produzem as mesmas faixas.
	min_units None -> UNIT_ROWS_BAND_MIN_UNITS.
	"""
	min_units = int(UNIT_ROWS_BAND_MIN_UNITS) if min_units is None else int(min_units)
	n_rows = np.asarray(n_rows_valid, dtype=np.int64).reshape(-1)
	candidates: list[int | None] = [int(edge) for edge in UNIT_ROWS_BAND_EDGES] + [None]
	counts = np.bincount(_band_index(n_rows, candidates), minlength=len(candidates)) if n_rows.size > 0 else np.zeros(len(candidates), dtype=np.int64)
	bounds: list[int | None] = []
	accumulated = 0
	for upper, count in zip(candidates[:-1], counts[:-1]):
		accumulated += int(count)
		if accumulated >= int(min_units):
			bounds.append(upper)
			accumulated = 0
	accumulated += int(counts[-1])
	if accumulated >= int(min_units) or not bounds:
		bounds.append(None)
	else:
		bounds[-1] = None
	return bounds


def _band_index(n_rows_valid: np.ndarray, bounds: list[int | None]) -> np.ndarray:
	"""Indice da faixa de cada n_rows_valid (bounds: limites superiores inclusivos, o ultimo None)."""
	finite_bounds = np.asarray([int(b) for b in bounds[:-1]], dtype=np.int64)
	return np.searchsorted(finite_bounds, np.asarray(n_rows_valid, dtype=np.int64), side="left").astype(np.int64)


def _band_labels(bounds: list[int | None]) -> list[str]:
	"""Rotulos das faixas: "<=2", "3-5", ">=101" (linhas validas da unidade)."""
	labels: list[str] = []
	lower = 0
	for upper in bounds:
		if upper is None:
			labels.append("all" if lower == 0 else f">={lower + 1}")
		elif lower == 0:
			labels.append(f"<={upper}")
		else:
			labels.append(f"{lower + 1}-{upper}" if upper > lower + 1 else str(upper))
		lower = 0 if upper is None else int(upper)
	return labels


def _band_table(scores: np.ndarray, n_rows_valid: np.ndarray, contamination: float) -> dict[str, Any]:
	"""Quantil 1-contamination do score_raw por faixa de n_rows_valid da unidade (faixas de _merge_row_bands)."""
	scores = np.asarray(scores, dtype=np.float64).reshape(-1)
	n_rows = np.asarray(n_rows_valid, dtype=np.int64).reshape(-1)
	finite = np.isfinite(scores)
	scores, n_rows = scores[finite], n_rows[finite]
	table: dict[str, Any] = {
		"basis": "n_rows_valid",
		"candidate_edges": [int(edge) for edge in UNIT_ROWS_BAND_EDGES],
		"min_units_per_band": int(UNIT_ROWS_BAND_MIN_UNITS),
		"units": int(scores.size),
	}
	if not bool(KDEADAPTIVE_SIZE_BUCKETS_ENABLED):
		return {**table, "enabled": False, "reason": "disabled_by_config", "band_max_rows": [None], "labels": ["all"], "thresholds": {}, "counts": {"all": int(scores.size)}}
	if scores.size == 0:
		return {**table, "enabled": False, "reason": "no_units", "band_max_rows": [None], "labels": ["all"], "thresholds": {}, "counts": {"all": 0}}
	bounds = _merge_row_bands(n_rows)
	labels = _band_labels(bounds)
	band = _band_index(n_rows, bounds)
	thresholds = {label: float(_quantile_threshold(scores[band == i], contamination)) for i, label in enumerate(labels)}
	counts = {label: int(np.count_nonzero(band == i)) for i, label in enumerate(labels)}
	enabled = len(bounds) > 1
	return {
		**table,
		"enabled": enabled,
		"reason": "quantile_by_unit_rows_band" if enabled else "single_band",
		"band_max_rows": bounds,
		"labels": labels,
		"thresholds": thresholds,
		"counts": counts,
	}


def _band_lookup(n_rows_valid: np.ndarray, table: dict[str, Any] | None, default_threshold: float) -> tuple[np.ndarray, np.ndarray]:
	"""(rotulo da faixa, threshold) de cada unidade pela tabela; desativada/invalida -> ("all", default_threshold)."""
	n_rows = np.asarray(n_rows_valid, dtype=np.int64).reshape(-1)
	default_labels = np.full(n_rows.shape, "all", dtype=object)
	default_thresholds = np.full(n_rows.shape, float(default_threshold), dtype=np.float64)
	if not isinstance(table, dict) or not bool(table.get("enabled", False)):
		return default_labels, default_thresholds
	bounds = table.get("band_max_rows")
	labels = table.get("labels")
	thresholds = table.get("thresholds")
	if not isinstance(bounds, list) or not isinstance(labels, list) or not isinstance(thresholds, dict) or len(bounds) != len(labels) or not bounds or bounds[-1] is not None:
		return default_labels, default_thresholds
	values = []
	for label in labels:
		try:
			value = float(thresholds.get(label))
		except (TypeError, ValueError):
			value = float("nan")
		values.append(value if np.isfinite(value) and value > 0.0 else float(default_threshold))
	band = _band_index(n_rows, bounds)
	return np.asarray(labels, dtype=object)[band], np.asarray(values, dtype=np.float64)[band]


def _compute_thresholds_by_size_from_arrays(
	score_raw_arr: np.ndarray,
	is_fallback_arr: np.ndarray,
	n_rows_valid_arr: np.ndarray,
	contamination: float,
) -> dict[str, Any]:
	"""Thresholds por faixa de n_rows_valid DA UNIDADE (grupo, mes).

	score_raw e a media de -log densidade das linhas da unidade: a dispersao cai com o numero de linhas, e um quantil
	unico marcaria desproporcionalmente as unidades pequenas (auditoria: <= 5 linhas 9,2%, > 300 linhas 0%). Um quantil
	por faixa de n_rows_valid (UNIT_ROWS_BAND_EDGES, fundidas ate UNIT_ROWS_BAND_MIN_UNITS unidades) iguala a taxa por
	tamanho. Tabela principal: unidades com modelo proprio; "fallback": unidades em fallback (KDE global).
	"""
	scores = np.asarray(score_raw_arr, dtype=np.float64)
	is_fallback = np.asarray(is_fallback_arr, dtype=bool)
	n_rows = np.asarray(n_rows_valid_arr, dtype=np.int64)
	table = _band_table(scores[~is_fallback], n_rows[~is_fallback], contamination)
	table["fallback"] = _band_table(scores[is_fallback], n_rows[is_fallback], contamination)
	return table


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
	"""Media e mediana globais de mont_mi BRUTO do treino (mesma base do dict_iqr), fallback do enriquecimento."""
	series = pd.to_numeric(train_full["mont_mi"], errors="coerce").dropna()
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
		"reference_base_column": "mont_mi",
	}


def _persist_model(
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	feature_names: list[str],
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any],
	calibration_info: dict[str, Any],
	holdout_diagnostics: dict[str, Any],
	kde_models_trained: int,
	train_groups_fallback: int,
	n_train_distribution: dict[str, float],
	train_rows_total: int,
	training_meta: dict[str, Any],
	recalibration: dict[str, Any] | None = None,
) -> None:
	_require_finite(
		{
			"threshold": threshold,
			"threshold_global": threshold_global,
			**{
				f"holdout_diagnostics.{key}": holdout_diagnostics.get(key)
				for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]
				if holdout_diagnostics.get(key) is not None
			},
			"global_avg": training_meta["global_avg"],
			"global_median": training_meta["global_median"],
			**_size_threshold_values(thresholds_by_size),
		}
	)
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	payload = {
		"kde_models": kde_models,
		"global_kde": global_kde,
		"feature_names": feature_names,
		"threshold": threshold,
		"threshold_global": threshold_global,
		"thresholds_by_size": thresholds_by_size,
		"threshold_degree": float(threshold),
		"contamination": float(KDEADAPTIVE_CONTAMINATION),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": float(training_meta["global_avg"]),
		"global_median": float(training_meta["global_median"]),
		"reference_base_column": str(training_meta["reference_base_column"]),
	}
	if recalibration is not None:
		payload["recalibration"] = recalibration
		payload["recalibration_schema_version"] = RECALIBRATION_SCHEMA_VERSION

	meta = {
		"model_type": "KDEAdaptive",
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
			"contamination": KDEADAPTIVE_CONTAMINATION,
			"min_lancamentos": KDEADAPTIVE_MIN_LANCAMENTOS,
			"train_cap_per_account": KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT,
			"global_train_cap": KDEADAPTIVE_GLOBAL_TRAIN_CAP,
			"alpha": KDEADAPTIVE_ALPHA,
			"h_clip_min": KDEADAPTIVE_H_CLIP_MIN,
			"h_clip_max": KDEADAPTIVE_H_CLIP_MAX,
			"h_global_min": KDEADAPTIVE_H_GLOBAL_MIN,
			"size_buckets_enabled": KDEADAPTIVE_SIZE_BUCKETS_ENABLED,
			"size_bucket_min_groups": KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
			"unit_rows_band_edges": [int(edge) for edge in UNIT_ROWS_BAND_EDGES],
			"unit_rows_band_min_units": int(UNIT_ROWS_BAND_MIN_UNITS),
			"scale_floor_frac": KDEADAPTIVE_SCALE_FLOOR_FRAC,
			"random_state": KDEADAPTIVE_RANDOM_STATE,
			"score_chunk_size": KDEADAPTIVE_SCORE_CHUNK_SIZE,
			"scale_epsilon": KDEADAPTIVE_SCALE_EPSILON,
			"n_jobs": int(N_JOBS),
			"parallel_batch_groups": int(KDEADAPTIVE_PARALLEL_BATCH_GROUPS),
		},
		"feature_names": feature_names,
		"amount_feature": (
			"mont_mi_z = (mont_mi - media_w) / desvio_w: valor BRUTO na regua do winsorizado do painel_train, a mesma "
			"coluna no treino e no score; o modelo ve as caudas naturais no treino e contamination fica calibrada na "
			"escala do score"
		),
		"kde_models_trained": int(kde_models_trained),
		"train_groups_fallback": int(train_groups_fallback),
		"n_train_distribution": n_train_distribution,
		**_threshold_meta(threshold, threshold_global, thresholds_by_size, calibration_info, holdout_diagnostics),
		"train_rows_total": int(train_rows_total),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": float(training_meta["global_avg"]),
		"global_median": float(training_meta["global_median"]),
		"reference_base_column": str(training_meta["reference_base_column"]),
		"training_period": {
			"start": training_meta.get("training_period_start"),
			"end": training_meta.get("training_period_end"),
		},
		"calibration_unit": CALIBRATION_UNIT,
		"scoring_granularity": "por_conta_depto_mes",
		"score_unit": (
			"(no_conta_5d, area_depto, mes-calendario de data_lancto): cada linha recebe o atipico_degree da sua unidade; "
			"pontuar N meses de uma vez = concatenar N scores mensais; score_groups* contam unidades"
		),
		"score_definition": "mean(-log_density_adaptativa sobre linhas com features finitas da unidade) / threshold_da_faixa_n_rows_valid_da_unidade",
		"no_date_policy": (
			f"linhas sem data_lancto formam a unidade (grupo, {UNIT_NO_DATE}): no score sao pontuadas e decididas com os "
			"mesmos thresholds (nao descartadas; score_units_no_date/score_rows_no_date e aviso); na calibracao "
			"(painel_test e leave-one-out) ficam fora dos quantis (units_no_date_excluded); no ajuste dos KDEs entram "
			"como kernels (estrato de mes unknown)"
		),
		"size_buckets_basis": (
			"n_rows_valid = linhas com features finitas da UNIDADE (grupo, mes), a mesma quantidade que entra na media do "
			"score_raw; faixas UNIT_ROWS_BAND_EDGES fundidas ate unit_rows_band_min_units unidades de referencia "
			"(band_max_rows/labels); thresholds_by_size = unidades com modelo proprio, thresholds_by_size.fallback = "
			"unidades em fallback; uma so faixa -> reason = single_band (threshold unico, com aviso)"
		),
		"group_flags": {
			"is_new_account": "no_conta_5d ausente do treino (train+test)",
			"is_small_group": f"grupo (no_conta_5d, area_depto) presente no treino com menos de {int(KDEADAPTIVE_MIN_LANCAMENTOS)} linhas validas (sem modelo proprio; KDE global)",
			"is_fallback": "unidade pontuada pelo KDE global (grupo sem modelo proprio) ou sem linha valida",
		},
		"small_groups_policy": (
			f"unidades do score com menos de {int(KDEADAPTIVE_MIN_LANCAMENTOS)} linhas validas sao pontuadas pela mesma media "
			"(sem guarda por tamanho); a contagem esta em score_groups_small (log de drift do score)"
		),
		"no_valid_rows_policy": "unidade sem linha com todas as features finitas: nao pontuada (score_raw=NaN, atipico=0, is_fallback=True)",
		"bandwidth_strategy": (
			f"pilot_kde_scott(dimensoes_nao_constantes) + local_bandwidth_alpha_{float(KDEADAPTIVE_ALPHA)}"
		),
		"normalization": (
			"por conta+depto: (x - media do grupo) / max(desvio do grupo, KDEADAPTIVE_SCALE_FLOOR_FRAC x desvio global da "
			"feature no painel de ajuste) (global_kde.scale_floor); coluna constante no grupo recebe o piso (continuo e "
			"invariante a unidade); escala < KDEADAPTIVE_SCALE_EPSILON -> 1. Banda piloto de Scott com dimensao efetiva "
			"continua (soma dos desvios padronizados)"
		),
		"scale_floor": [float(v) for v in np.asarray(global_kde.get("scale_floor", []), dtype=np.float64).reshape(-1)],
		"freq_postprocessing": "nao_aplicavel_kde_nao_usa_predicao_de_frequencias",
	}
	if recalibration is not None:
		meta["recalibration_schema_version"] = RECALIBRATION_SCHEMA_VERSION
		meta["recalibration_rule"] = RECALIBRATION_RULE

	# Payload e meta via temporario + os.replace: uma falha no meio nunca deixa artefato parcial/inconsistente.
	_atomic_write_artifacts(payload, meta)


def _threshold_meta(
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any],
	calibration_info: dict[str, Any],
	holdout_diagnostics: dict[str, Any],
) -> dict[str, Any]:
	"""Chaves do meta derivadas da contamination (thresholds, calibracao e holdout); treino e --recalibrate."""
	return {
		"contamination": float(KDEADAPTIVE_CONTAMINATION),
		"threshold": float(threshold),
		"threshold_global": float(threshold_global),
		"thresholds_by_size": thresholds_by_size,
		"threshold_degree": float(threshold),
		"threshold_source": str(calibration_info["threshold_source"]),
		"threshold_global_source": str(calibration_info["threshold_global_source"]),
		"threshold_calibration": {
			**{key: value for key, value in calibration_info.items() if key not in ("threshold_source", "threshold_global_source")},
			"rule": (
				"holdout_painel_test: KDEs auxiliares ajustados so no painel_train; threshold = quantil 1-contamination do "
				"score_raw das unidades (no_conta_5d, area_depto, mes-calendario) do painel_test com modelo proprio no "
				"auxiliar (fora da amostra), thresholds_by_size idem por faixa de n_rows_valid da unidade e threshold_global "
				"(e thresholds_by_size.fallback) com as unidades em fallback; "
				"loo_in_sample (menos de min_groups unidades): quantil do score_raw das unidades (grupo, mes) de train+test "
				"no modelo final com densidade leave-one-out nas linhas que sao kernels (threshold_loo/threshold_global_loo); "
				"unidades sem data fora dos quantis. O treino nao depende do periodo de score (START_SCORE/END_SCORE)"
			),
		},
		"holdout_diagnostics": dict(holdout_diagnostics),
		# Chaves top-level mantidas por compatibilidade (mesmos valores de holdout_diagnostics; None se desativado).
		"threshold_test_calibrated": holdout_diagnostics.get("threshold_test_calibrated"),
		"threshold_delta_abs": holdout_diagnostics.get("threshold_delta_abs"),
		"threshold_delta_rel": holdout_diagnostics.get("threshold_delta_rel"),
		"threshold_stability_warning": holdout_diagnostics.get("threshold_stability_warning"),
	}


def _size_threshold_values(thresholds_by_size: dict[str, Any]) -> dict[str, Any]:
	"""Thresholds por faixa (com modelo e fallback) achatados, para a checagem de finitude."""
	values = {f"thresholds_by_size.{k}": v for k, v in (thresholds_by_size.get("thresholds") or {}).items()}
	fallback = thresholds_by_size.get("fallback") or {}
	values.update({f"thresholds_by_size.fallback.{k}": v for k, v in (fallback.get("thresholds") or {}).items()})
	return values


def _require_finite(values: dict[str, Any]) -> None:
	"""Falha se algum threshold/estatistica a persistir nao for finito (nunca gravar NaN/Infinity no meta)."""
	bad = [name for name, value in values.items() if not np.isfinite(float(value))]
	if bad:
		raise ValueError(f"Valores nao finitos nao podem ser persistidos no meta do KDEAdaptive: {bad}")


def _save_outputs(df: pd.DataFrame) -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	_save_parquet(df, OUTPUT_PARQUET_PATH)
	_save_csv_brl(df, OUTPUT_CSV_PATH)


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, path, compression="snappy")


_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})


def _format_brl_series(series: pd.Series) -> pd.Series:
	"""Numeros no padrao BRL (1.234,56), como nos demais modelos; NaN/inf viram string vazia."""
	values = pd.to_numeric(series, errors="coerce").astype(np.float64)
	mask = np.isfinite(values.to_numpy(dtype=np.float64, copy=False))
	out = pd.Series("", index=series.index, dtype=object)
	if bool(mask.any()):
		out[mask] = values[mask].map("{:,.2f}".format).str.translate(_BRL_TRANSLATION)
	return out


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	"""CSV operacional no formato dos demais modelos: ';', data dd/mm/aaaa e numeros em BRL."""
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
	for col in ["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"]:
		if col in csv_df.columns:
			csv_df[col] = _format_brl_series(csv_df[col])
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description='Pipeline KDEAdaptive: treino + score (padrao), apenas treino com --train-only, apenas score com --score-only ou recalibracao dos thresholds com --recalibrate.')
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
		help="Recalcula os thresholds do artefato com KDEADAPTIVE_CONTAMINATION do config, sem retreinar nem ler paineis.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)
