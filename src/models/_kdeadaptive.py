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
	KDEADAPTIVE_SIZE_BUCKET_Q1,
	KDEADAPTIVE_SIZE_BUCKET_Q2,
	KDEADAPTIVE_SIZE_BUCKETS_ENABLED,
	KDEADAPTIVE_SCALE_EPSILON,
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

SIZE_BUCKET_SMALL = "small"
SIZE_BUCKET_MEDIUM = "medium"
SIZE_BUCKET_LARGE = "large"
SIZE_BUCKETS = [SIZE_BUCKET_SMALL, SIZE_BUCKET_MEDIUM, SIZE_BUCKET_LARGE]
SIZE_BUCKET_MIN_GROUPS = int(KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS)
# Versao do contrato do artefato para o score-only. 2: kde_entry com n_obs, global_kde com
# train_groups_n_obs (is_new_account/is_small_group), faixas por n_obs e thresholds leave-one-out.
# 3: unidade de decisao (no_conta_5d, area_depto, mes-calendario de data_lancto) na calibracao E no score;
# thresholds calibrados nessa unidade (artefatos da versao 2 usavam janelas do periodo de score: retreino).
SCORE_ONLY_SCHEMA_VERSION = 3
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
	"de reference['holdout_score_raw'] das unidades com modelo (~holdout_is_fallback); thresholds_by_size idem por faixa "
	"de holdout_final_n_obs; threshold_global = idem nas unidades em fallback se >= min_groups, senao o leave-one-out; "
	"loo_in_sample (menos de min_groups): quantis de reference['loo_score_raw'] (loo_is_fallback, loo_n_obs) do modelo "
	"final. Mesma funcao (_thresholds_from_recalibration) no treino e no --recalibrate; score_raw: maior = mais atipico"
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
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		train_rows_total = int(len(train_full))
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
		del train_df, test_df
		_log_step(4, "calibracao fora da amostra (kdes auxiliares so no painel_train, unidades (grupo, mes) do painel_test)", step_start, holdout_result)
		pbar.update(1)

		step_start = datetime.now()
		kde_models, global_kde, train_stats = _train_kde_models(train_full)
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
		loo_units = _loo_unit_arrays(train_full, kde_models=kde_models, global_kde=global_kde)
		train_groups_count = int(len(loo_units["score_raw"]))
		calibration["final_n_obs"] = _final_n_obs(calibration, kde_models)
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
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			float(meta["global_avg"]),
			float(meta["global_median"]),
		)

		anomaly_rows_before_filter = int((result_df["atipico"] == 1).sum())
		anomaly_groups = int(score_groups_df.loc[score_groups_df["atipico"] == 1, ["no_conta_5d", "area_depto"]].drop_duplicates().shape[0])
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
			**{f"thresholds_by_size.{k}": v for k, v in (thresholds_by_size.get("thresholds") or {}).items()},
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
	"""Aviso quando as faixas de tamanho foram desativadas por cortes degenerados (nao por configuracao)."""
	if str(thresholds_by_size.get("reason")) != "degenerate_cuts":
		return
	cuts = thresholds_by_size.get("cuts", {})
	_report_problem(
		(
			"AVISO KDEAdaptive: faixas de tamanho desativadas (cortes degenerados de n_obs: "
			f"small_max={cuts.get('small_max')}, medium_max={cuts.get('medium_max')}; "
			f"contagens={thresholds_by_size.get('counts')}). Usando threshold unico dos grupos com modelo proprio."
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


def _fit_kde_account(X_train: np.ndarray, alpha: float, h_clip_min: float, h_clip_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
	"""KDE adaptativo (Abramson) sobre X padronizado.

	Banda piloto por Scott usando SO as dimensoes nao constantes: d_eff = numero de features com desvio > 0
	no grupo, h_global = media dos desvios (padronizados) dessas dimensoes * n^(-1/(d_eff+4)). Dimensoes
	constantes nao contribuem para distancia e nao devem encolher a banda nem entrar no expoente.
	"""
	if X_train.ndim != 2 or X_train.shape[0] == 0:
		raise ValueError("X_train invalido para _fit_kde_account")

	scaler_mean = X_train.mean(axis=0).astype(np.float64, copy=False)
	raw_std = X_train.std(axis=0, ddof=0).astype(np.float64, copy=False)
	non_constant = raw_std >= float(KDEADAPTIVE_SCALE_EPSILON)
	scaler_scale = np.where(non_constant, raw_std, 1.0)
	X_scaled = ((X_train - scaler_mean) / scaler_scale).astype(np.float64, copy=False)

	n_train = X_scaled.shape[0]
	d_eff = int(np.count_nonzero(non_constant))
	if d_eff > 0:
		std_mean = float(np.mean(np.std(X_scaled[:, non_constant], axis=0, ddof=0)))
		h_global = float(std_mean * (float(n_train) ** (-1.0 / float(d_eff + 4))))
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


def _kde_entry(X_sample: np.ndarray, n_obs: int) -> dict[str, Any]:
	"""Ajusta o KDE adaptativo de uma amostra; n_train = kernels (amostra, com cap), n_obs = linhas validas reais."""
	X_scaled, h_local, scaler_mean, scaler_scale, h_global = _fit_kde_account(
		X_sample,
		alpha=float(KDEADAPTIVE_ALPHA),
		h_clip_min=float(KDEADAPTIVE_H_CLIP_MIN),
		h_clip_max=float(KDEADAPTIVE_H_CLIP_MAX),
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
		"group_samples": group_samples,
		"group_n_obs": group_n_obs,
		"global_sample": global_sample,
		"n_valid": int(valid_idx.size),
	}


def _train_kde_models(train_full: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
	"""KDE por grupo (grupos com >= KDEADAPTIVE_MIN_LANCAMENTOS linhas validas) e KDE global (fallback).

	global_kde["train_groups_n_obs"] guarda as linhas validas de TODOS os grupos do treino (com e sem modelo
	proprio); o score usa esse mapa para is_new_account (conta ausente do treino) e is_small_group
	(grupo com historico abaixo do minimo).
	"""
	work = train_full.reset_index(drop=True)
	plan = _sampling_plan(work)
	X_all_raw = plan["X_all_raw"]
	kde_models: dict[str, dict[str, Any]] = {}
	for key, sampled_idx in plan["group_samples"].items():
		kde_models[key] = _kde_entry(X_all_raw[sampled_idx, :], n_obs=plan["group_n_obs"][key])

	if plan["n_valid"] == 0:
		raise ValueError("Nao foi possivel treinar KDE global: nenhuma linha valida.")
	global_kde = _kde_entry(X_all_raw[plan["global_sample"], :], n_obs=plan["n_valid"])
	global_kde["train_groups_n_obs"] = {key: int(n) for key, n in plan["group_n_obs"].items()}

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
) -> tuple[np.ndarray, np.ndarray]:
	"""Posicao de cada linha do painel de ajuste na amostra de kernels do seu grupo e na do KDE global (-1 = fora).

	Reconstroi a amostragem deterministica do ajuste e confere que ela reproduz os kernels persistidos
	(n_train e coordenadas); divergencia indica painel diferente do usado no ajuste -> ValueError.
	"""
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
) -> dict[str, np.ndarray]:
	"""Pontua todas as unidades (no_conta_5d, area_depto, mes-calendario de data_lancto) de um painel.

	A unidade de decisao e fixa (grupo, mes), independente do periodo pontuado: o score_raw de uma unidade e a media
	de -log densidade das suas linhas sob o KDE do GRUPO, e cada linha so depende do treino. Linhas sem data formam
	a unidade (grupo, UNIT_NO_DATE) (has_date=False).
	- grupos com modelo proprio: densidade das linhas do grupo uma vez, media por unidade; lotes de grupos,
	  opcionalmente em paralelo;
	- grupos sem modelo: UMA chamada de _score_adaptive_kde contra o KDE global, agregada por unidade (bincount);
	- linhas sem todas as features finitas nao entram no score; unidade sem nenhuma linha valida nao e pontuada
	  (score_raw=NaN, is_fallback=True);
	- self_indices (so no painel de ajuste): posicoes das linhas nas amostras de kernels (ver _loo_self_indices),
	  para densidade leave-one-out;
	- is_new_account: conta (no_conta_5d) ausente do treino; is_small_group: grupo presente no treino com
	  menos de KDEADAPTIVE_MIN_LANCAMENTOS linhas validas (sem modelo proprio); n_train/n_obs sao do grupo.
	"""
	work = df.reset_index(drop=True)
	X_all_raw, valid_all = _extract_kde_features(work, KDE_FEATURE_COLUMNS)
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
		neg_log_density = _neg_log_density(X_all_raw[rows, :], global_kde, None if global_self is None else global_self[rows])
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
	work = score_df.reset_index(drop=True)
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
	"""Regra de decisao sobre os arrays de _score_panel_groups: threshold da faixa de n_obs ou global (fallback)."""
	n_groups = int(scored["score_raw"].shape[0])
	if n_groups == 0:
		return pd.DataFrame(columns=SCORE_GROUP_COLUMNS)

	size_bucket, threshold_used, atipico_degree, atipico = _unit_decisions(
		scored["score_raw"],
		scored["is_fallback"],
		scored["n_obs"],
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
	n_obs: np.ndarray,
	*,
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""(size_bucket, threshold_used, atipico_degree, atipico) por unidade: faixa de n_obs ou global (fallback)."""
	size_bucket = np.array([_size_bucket_for_n_obs(int(n), thresholds_by_size) for n in n_obs], dtype=object)
	threshold_by_bucket = np.array(
		[float(_threshold_for_size_bucket(str(bucket), threshold, thresholds_by_size)) for bucket in size_bucket],
		dtype=np.float64,
	)
	threshold_used = np.where(is_fallback, float(threshold_global), threshold_by_bucket)
	atipico_degree = score_raw / np.maximum(threshold_used, 1e-12)
	atipico = (atipico_degree > 1.0).astype(np.int64)
	return size_bucket, threshold_used, atipico_degree, atipico


def _loo_unit_arrays(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	n_jobs: int = N_JOBS,
) -> dict[str, np.ndarray]:
	"""score_raw leave-one-out (float64), is_fallback e n_obs das unidades (grupo, mes) COM data do painel de ajuste."""
	work = df.reset_index(drop=True)
	self_indices = _loo_self_indices(work, kde_models=kde_models, global_kde=global_kde)
	scored = _score_panel_groups(work, kde_models=kde_models, global_kde=global_kde, n_jobs=n_jobs, self_indices=self_indices)
	dated = np.asarray(scored["has_date"], dtype=bool)
	return {
		"score_raw": np.asarray(scored["score_raw"], dtype=np.float64)[dated],
		"is_fallback": np.asarray(scored["is_fallback"], dtype=bool)[dated],
		"n_obs": np.asarray(scored["n_obs"], dtype=np.int64)[dated],
	}


def _decision_thresholds_from_arrays(units: dict[str, np.ndarray], contamination: float) -> tuple[float, float, dict[str, Any]]:
	"""(threshold, threshold_global, thresholds_by_size) a partir dos arrays por unidade de _loo_unit_arrays.

	threshold: quantil 1-contamination das unidades com modelo proprio (todas, se nao houver);
	threshold_global: idem para as unidades em fallback; thresholds_by_size por faixa de n_obs do grupo.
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
		stream_scores, stream_is_fallback, np.asarray(units["n_obs"], dtype=np.int64), contamination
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
	threshold_global: idem para as unidades em fallback; thresholds_by_size por faixa de n_obs do grupo.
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
			"threshold_test_calibrated = quantil das unidades com modelo proprio (o threshold de decisao quando "
			"threshold_source = holdout_painel_test, antes da troca para o n_obs do modelo final nas faixas); "
			"anomaly_rate_test = fracao de unidades acima dos thresholds leave-one-out do auxiliar"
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
	aux_models, aux_global_kde, _ = _train_kde_models(train_df)
	scored_all = _score_panel_groups(test_df, kde_models=aux_models, global_kde=aux_global_kde, n_jobs=n_jobs)
	dated = np.asarray(scored_all["has_date"], dtype=bool)
	scored = {field: np.asarray(values)[dated] for field, values in scored_all.items()}
	score_raw = np.asarray(scored["score_raw"], dtype=np.float64)
	is_fallback = np.asarray(scored["is_fallback"], dtype=bool)
	aux_n_obs = np.asarray(scored["n_obs"], dtype=np.int64)
	holdout = _holdout_diagnostics_block(enabled=False)
	aux_loo: dict[str, np.ndarray] | None = None
	if diagnostics:
		aux_loo = _loo_unit_arrays(train_df, kde_models=aux_models, global_kde=aux_global_kde, n_jobs=n_jobs)
		holdout = _holdout_block_from_arrays(
			aux_loo, {"score_raw": score_raw, "is_fallback": is_fallback, "n_obs": aux_n_obs}, KDEADAPTIVE_CONTAMINATION
		)
	del aux_models, aux_global_kde
	return {
		"keys": [f"{c}|{a}" for c, a in zip(scored["no_conta_5d"], scored["area_depto"])],
		"score_raw": score_raw,
		"is_fallback": is_fallback,
		"n_obs": aux_n_obs,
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
	test_units: unidades datadas do painel_test sob o auxiliar (score_raw, is_fallback, n_obs do auxiliar).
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
		np.asarray(test_units["n_obs"], dtype=np.int64),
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
	kde_models: dict[str, dict[str, Any]] | None = None,
	loo_thresholds: tuple[float, float, dict[str, Any]],
	contamination: float | None = None,
) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
	"""Thresholds de DECISAO calibrados fora da amostra: grupos do painel_test sob os KDEs auxiliares.

	threshold = quantil (1 - contamination) do score_raw das unidades (grupo, mes) do painel_test com modelo
	proprio no auxiliar (mesma regra de hoje); thresholds_by_size com os mesmos scores e cortes pelo n_obs do MODELO
	FINAL de cada grupo (a escala usada no score); threshold_global = idem com as unidades em fallback. Com menos de
	KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS unidades com modelo no painel_test, vale a calibracao leave-one-out do modelo
	final (threshold_source = "loo_in_sample", com aviso); o mesmo vale para threshold_global com poucos grupos
	em fallback. O n_obs do modelo final vem de calibration["final_n_obs"] (artefato/--recalibrate) ou de kde_models.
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
	if "final_n_obs" in calibration:
		final_n_obs = np.asarray(calibration["final_n_obs"], dtype=np.int64)
	else:
		final_n_obs = _final_n_obs(calibration, kde_models or {})
	thresholds_by_size = _compute_thresholds_by_size_from_arrays(score_raw, is_fallback, final_n_obs, contamination)
	if int(in_fallback.sum()) >= min_groups:
		threshold_global = _quantile_threshold(score_raw[in_fallback], contamination)
	else:
		threshold_global = float(threshold_global_loo)
		info["threshold_global_source"] = "loo_in_sample"
	return float(threshold), float(threshold_global), thresholds_by_size, info


def _final_n_obs(calibration: dict[str, Any], kde_models: dict[str, dict[str, Any]]) -> np.ndarray:
	"""n_obs do MODELO FINAL de cada unidade do painel_test (grupo com modelo proprio); senao o n_obs do auxiliar."""
	aux_n_obs = np.asarray(calibration.get("n_obs", np.empty((0,), dtype=np.int64)), dtype=np.int64)
	return np.array(
		[int(kde_models[key].get("n_obs", n)) if key in kde_models else int(n) for key, n in zip(calibration.get("keys", []), aux_n_obs)],
		dtype=np.int64,
	)


def _build_recalibration(calibration: dict[str, Any], loo_units: dict[str, np.ndarray]) -> dict[str, Any]:
	"""Bloco `recalibration` do payload: arrays por unidade (grupo, mes) de onde saem TODOS os thresholds.

	reference.holdout_score_raw (+ holdout_is_fallback, holdout_final_n_obs): unidades datadas do painel_test sob o
	auxiliar; reference.loo_score_raw (+ loo_is_fallback, loo_n_obs): leave-one-out do modelo final (train+test);
	holdout: leave-one-out do auxiliar no painel_train + n_obs do auxiliar no painel_test (None sem diagnostico).
	float64: os quantis precisam reproduzir os thresholds exatamente.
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
			"aux_loo_n_obs": np.asarray(aux_loo["n_obs"], dtype=np.int64),
			"test_aux_n_obs": np.asarray(calibration.get("n_obs", empty_int), dtype=np.int64),
		},
		"holdout_is_fallback": np.asarray(calibration.get("is_fallback", np.empty((0,), dtype=bool)), dtype=bool),
		"holdout_final_n_obs": np.asarray(calibration.get("final_n_obs", empty_int), dtype=np.int64),
		"loo_is_fallback": np.asarray(loo_units["is_fallback"], dtype=bool),
		"loo_n_obs": np.asarray(loo_units["n_obs"], dtype=np.int64),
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
			"n_obs": recalibration["loo_n_obs"],
		},
		contamination,
	)
	calibration = {
		"score_raw": recalibration["reference"]["holdout_score_raw"],
		"is_fallback": recalibration["holdout_is_fallback"],
		"final_n_obs": recalibration["holdout_final_n_obs"],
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
		{"score_raw": holdout["aux_loo_score_raw"], "is_fallback": holdout["aux_loo_is_fallback"], "n_obs": holdout["aux_loo_n_obs"]},
		{
			"score_raw": recalibration["reference"]["holdout_score_raw"],
			"is_fallback": recalibration["holdout_is_fallback"],
			"n_obs": holdout["test_aux_n_obs"],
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


def _size_bucket_for_n_obs(n_obs: int, thresholds_by_size: dict[str, Any] | None) -> str:
	if not isinstance(thresholds_by_size, dict) or not bool(thresholds_by_size.get("enabled", False)):
		return SIZE_BUCKET_MEDIUM

	cuts = thresholds_by_size.get("cuts", {})
	if not isinstance(cuts, dict):
		return SIZE_BUCKET_MEDIUM

	small_max = int(cuts.get("small_max", 0) or 0)
	medium_max = int(cuts.get("medium_max", 0) or 0)
	if n_obs <= small_max:
		return SIZE_BUCKET_SMALL
	if n_obs <= medium_max:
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
	n_obs_arr: np.ndarray,
	contamination: float,
) -> dict[str, Any]:
	"""Thresholds por faixa de tamanho dos grupos com modelo proprio.

	As faixas usam n_obs (linhas validas reais do grupo no treino), nao n_train (kernels, limitado pelo cap
	KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT): com o cap, quase todos os grupos teriam o mesmo n_train e os
	cortes q1/q2 colapsariam. Se ainda assim os cortes degenerarem (small_max >= medium_max ou faixa
	vazia), as faixas sao desativadas (reason = "degenerate_cuts"; o pipeline avisa) e vale o threshold unico.
	"""
	indiv_mask = ~np.asarray(is_fallback_arr, dtype=bool)
	scores_indiv = np.asarray(score_raw_arr, dtype=np.float64)[indiv_mask]
	n_obs_indiv = np.asarray(n_obs_arr, dtype=np.int64)[indiv_mask]
	valid_mask = np.isfinite(scores_indiv)
	scores_indiv = scores_indiv[valid_mask]
	n_obs_indiv = n_obs_indiv[valid_mask]

	if scores_indiv.size == 0:
		return {
			"enabled": False,
			"reason": "no_individual_groups",
			"basis": "n_obs",
			"cuts": {"small_max": 0, "medium_max": 0},
			"thresholds": {},
			"counts": {},
		}

	q1 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q1), 0.05), 0.90)
	q2 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q2), q1 + 0.01), 0.99)
	small_max = int(np.quantile(n_obs_indiv.astype(np.float64), q1))
	medium_max = int(np.quantile(n_obs_indiv.astype(np.float64), q2))

	size_bucket = np.full(scores_indiv.shape, SIZE_BUCKET_LARGE, dtype=object)
	size_bucket[n_obs_indiv <= small_max] = SIZE_BUCKET_SMALL
	size_bucket[(n_obs_indiv > small_max) & (n_obs_indiv <= medium_max)] = SIZE_BUCKET_MEDIUM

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

	degenerate = small_max >= medium_max or any(count == 0 for count in counts.values())
	if not bool(KDEADAPTIVE_SIZE_BUCKETS_ENABLED):
		enabled, reason = False, "disabled_by_config"
	elif degenerate:
		enabled, reason = False, "degenerate_cuts"
	else:
		enabled, reason = True, "quantile_by_n_obs_bucket"
	return {
		"enabled": enabled,
		"reason": reason,
		"basis": "n_obs",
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
			**{f"thresholds_by_size.{k}": v for k, v in (thresholds_by_size.get("thresholds") or {}).items()},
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
	joblib.dump(payload, MODEL_PATH, compress="lz4")  # type: ignore[arg-type]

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
			"size_bucket_q1": KDEADAPTIVE_SIZE_BUCKET_Q1,
			"size_bucket_q2": KDEADAPTIVE_SIZE_BUCKET_Q2,
			"size_bucket_min_groups": KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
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
		"score_definition": "mean(-log_density_adaptativa sobre linhas com features finitas da unidade) / threshold_por_faixa_n_obs",
		"no_date_policy": (
			f"linhas sem data_lancto formam a unidade (grupo, {UNIT_NO_DATE}): no score sao pontuadas e decididas com os "
			"mesmos thresholds (nao descartadas; score_units_no_date/score_rows_no_date e aviso); na calibracao "
			"(painel_test e leave-one-out) ficam fora dos quantis (units_no_date_excluded); no ajuste dos KDEs entram "
			"como kernels (estrato de mes unknown)"
		),
		"size_buckets_basis": (
			"n_obs = linhas validas reais do grupo no treino (nao n_train, limitado pelo cap); cortes degenerados "
			"desativam as faixas (thresholds_by_size.reason = degenerate_cuts)"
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
		"normalization": "StandardScaler por conta+depto, scale=1 para variance=0",
		"freq_postprocessing": "nao_aplicavel_kde_nao_usa_predicao_de_frequencias",
	}
	if recalibration is not None:
		meta["recalibration_schema_version"] = RECALIBRATION_SCHEMA_VERSION
		meta["recalibration_rule"] = RECALIBRATION_RULE

	with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
		json.dump(meta, fp, ensure_ascii=True, indent=2, allow_nan=False)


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
				"auxiliar (fora da amostra), thresholds_by_size idem por faixa de n_obs do modelo final e threshold_global "
				"com as unidades em fallback; "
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
