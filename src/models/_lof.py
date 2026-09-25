from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any
import hashlib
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
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
	LOF_BLOCK_SEARCH,
	LOF_THRESHOLD_STABILITY_ALERT,
	AUTO_TOKEN,
	FEATURE_ABS_CLIP,
	HOLDOUT_DIAGNOSTICS,
	LOF_ALGORITHM,
	LOF_CONTAMINATION,
	LOF_HOLDOUT_TEST_SAMPLE,
	LOF_HOLDOUT_TRAIN_CAP,
	LOF_LEAF_SIZE,
	LOF_METRIC,
	LOF_N_JOBS,
	LOF_N_NEIGHBORS,
	LOF_NOVELTY,
	LOF_P,
	LOF_RANDOM_STATE,
	LOF_SCORE_BATCH_SIZE,
	LOF_TRAINING_ROWS_CAP,
	OOV_TOKEN,
	TEST_HOLDOUT_MONTHS,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from models._neighbors_core import block_search_for, lof_score_samples, unique_rows
from paths import (
	DICT_ACCOUNT_IK_PATH,
	DICT_ACCOUNT_IK_TRAIN_PATH,
	DICT_IQR_PATH,
	DICT_UNIT_IK_PATH,
	DICT_UNIT_IK_TRAIN_PATH,
	LOF_META_PATH,
	LOF_MODEL_PATH,
	LOF_OUTPUT_CSV_PATH,
	LOF_OUTPUT_PARQUET_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)

# C1: dicionarios IK ajustados SO no painel_train (train_embedding_ik.py), usados apenas pelo LOF auxiliar do
# diagnostico fora da amostra (paths.DICT_ACCOUNT_IK_TRAIN_PATH / DICT_UNIT_IK_TRAIN_PATH).
HOLDOUT_IK_DICTS_TRAIN = "train (ajustados so no painel_train)"
HOLDOUT_IK_DICTS_FULL = "train+test (otimista)"
TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = LOF_MODEL_PATH
MODEL_META_PATH = LOF_META_PATH
OUTPUT_CSV_PATH = LOF_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = LOF_OUTPUT_PARQUET_PATH
# 2: mont_mi_z em treino e score, StandardScaler das 7 escalares (no lugar do RobustScaler so em
# log1p_var_median_3m), sha256 dos dicionarios IK e contamination no payload.
SCORE_ONLY_SCHEMA_VERSION = 2
RETRAIN_HINT = "Reexecute o treino: python src/models/_lof.py"
RECALIBRATE_HINT = "Para aplicar o valor do config sem retreinar: python src/models/_lof.py --recalibrate"
# Graus de referencia persistidos para --recalibrate (recalcula offset_/threshold sem retreino).
RECALIBRATION_SCHEMA_VERSION = 1
RECALIBRATION_RULE = (
	"offset_ = np.percentile(-reference['train_degree'], 100 * contamination) em float32 (mesma formula do "
	"LocalOutlierFactor.fit do sklearn 1.7.2 sobre negative_outlier_factor_ do conjunto de ajuste); "
	"threshold_degree = -offset_; atipico = atipico_degree > threshold_degree"
)

SCALAR_FEATURES = [
	"mont_mi_z",
	"tipo_doc_hot",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"e_primeiro",
	"log1p_var_median_3m",
]
# Preenchimento de NaN/inf antes da padronizacao (log1p_var_median_3m e NaN sem historico na janela -> 0.0).
SCALAR_FILL_VALUES = {
	"mont_mi_z": 0.0,
	"tipo_doc_hot": 0.0,
	"sin_data": 0.0,
	"cos_data": 0.0,
	"dias_ultimo": -1.0,
	"e_primeiro": 0.0,
	"log1p_var_median_3m": 0.0,
}
# mont_mi_z ja chega padronizado pela regua robusta (media/desvio do painel_train winsorizado, src/features.py);
# reescala-lo pelo desvio bruto (inflado pelas caudas contabeis) comprimiria os desvios moderados do montante.
# No StandardScaler persistido essas colunas ficam como identidade (mean_=0, scale_=1, var_=1).
PASSTHROUGH_FEATURES = ["mont_mi_z"]
PASSTHROUGH_NOTE = "mont_mi_z ja padronizado pela regua winsorizada do painel_train; fora da reescala (identidade no feature_scaler)"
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
_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})
HOLDOUT_METHOD = "modelo auxiliar ajustado so no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses"
HOLDOUT_SAMPLING = (
	"amostras estratificadas proporcionais por periodo (YYYY-MM) e no_conta_1d (sampling_seed): ate "
	"LOF_HOLDOUT_TRAIN_CAP linhas do painel_train no ajuste do auxiliar e ate LOF_HOLDOUT_TEST_SAMPLE linhas "
	"do painel_test pontuadas; quantil e taxa calculados na amostra pontuada"
)
# Campos do bloco holdout_diagnostics que dependem da contamination (recalculados no --recalibrate).
HOLDOUT_CONTAMINATION_KEYS = [
	"threshold_train_only",
	"threshold_test_calibrated",
	"anomaly_rate_test",
	"contamination",
	"threshold_delta_abs",
	"threshold_delta_rel",
	"threshold_stability_warning",
	"n_test",
]
# Com menos de k+1 linhas o LOF reduz k (n_neighbors = n - 1) e o auxiliar deixa de ser comparavel ao final.
HOLDOUT_MIN_TRAIN_ROWS = int(LOF_N_NEIGHBORS) + 1


def main(score_only: bool = False, train_only: bool = False, recalibrate: bool = False) -> None:
	"""Padrao: treino (painel_train + painel_test) e depois score do painel_score.

	`score_only` pontua com o artefato existente; `train_only` so treina e persiste o artefato (nao le
	painel_score). `train_only` seguido de `score_only` equivale a execucao padrao. `recalibrate` recalcula
	offset_/threshold do artefato com a LOF_CONTAMINATION do config, sem retreinar nem ler paineis.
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


def _warn(logger: Any, process_step: str, message: str) -> None:
	"""Aviso visivel no console e registrado como evento JSON no pipeline_log."""
	print(f"AVISO: {message}")
	log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=None, end_time=datetime.now(), result=f"AVISO: {message}")


def _report_error(logger: Any, process_step: str, exc: BaseException) -> None:
	"""Erro de validacao em stderr e como evento JSON no pipeline_log (a excecao e relancada por quem chama)."""
	print(f"ERRO: {exc}", file=sys.stderr)
	log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=None, end_time=datetime.now(), result=f"ERRO: {exc}")


def train_pipeline() -> None:
	"""Treina em painel_train + painel_test e persiste o artefato; nao le painel_score (score em score_pipeline)."""
	logger = get_general_logger(__file__)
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

	with tqdm(total=total_steps, desc="Pipeline LOF", unit="etapa") as pbar:
		step_start = datetime.now()
		train_df, test_df = _load_panels()
		_log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}")
		pbar.set_postfix_str(f"train={len(train_df):,} test={len(test_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		try:
			_validate_required_columns(train_df, "painel_train")
			_validate_required_columns(test_df, "painel_test")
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
		_log_step(3, "carregar dicionarios de embedding ik", step_start, f"account_dim={embedding_meta['account_dim']}; unit_dim={embedding_meta['unit_dim']}")
		pbar.set_postfix_str(f"emb_account_dim={embedding_meta['account_dim']} emb_unit_dim={embedding_meta['unit_dim']}")
		pbar.update(1)

		step_start = datetime.now()
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		train_full = _prepare_reference_keys(train_full)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		training_meta["training_rows_fit"] = int(len(train_fit_df))
		del train_full
		_log_step(4, "preparar base de treino", step_start, f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}")
		pbar.set_postfix_str(f"treino_total={training_meta['training_rows_total']:,} ajuste={len(train_fit_df):,}")
		pbar.update(1)

		# Antes do ajuste final: o auxiliar e descartado aqui, entao nunca ha dois modelos em memoria.
		step_start = datetime.now()
		holdout_degrees: dict[str, np.ndarray] | None = None
		if HOLDOUT_DIAGNOSTICS:
			holdout_account_dict, holdout_unit_dict, holdout_ik = _load_holdout_embedding_dictionaries(account_dict, unit_dict)
			if holdout_ik["holdout_ik_dicts"] == HOLDOUT_IK_DICTS_FULL:
				_warn(logger, f"5/{total_steps} - diagnosticos fora da amostra", _holdout_ik_fallback_message())
			holdout, holdout_degrees = _compute_holdout_diagnostics(
				_prepare_reference_keys(train_df),
				_prepare_reference_keys(test_df),
				holdout_account_dict,
				holdout_unit_dict,
			)
			holdout.update(holdout_ik)
			del holdout_account_dict, holdout_unit_dict
			if holdout.get("skipped_reason"):
				_warn(logger, f"5/{total_steps} - diagnosticos fora da amostra", str(holdout["skipped_reason"]))
			holdout_result = _format_holdout_log(holdout)
		else:
			holdout = _holdout_diagnostics_block(enabled=False)
			holdout_result = "diagnosticos desativados (HOLDOUT_DIAGNOSTICS=False)"
		del train_df
		del test_df
		_log_step(5, "diagnosticos fora da amostra (lof auxiliar so no painel_train)", step_start, holdout_result)
		pbar.update(1)

		step_start = datetime.now()
		feature_scaler = _fit_feature_scaler(train_fit_df)
		X_train, feature_names, embedding_sizes = _prepare_model_matrix(train_fit_df, account_dict, unit_dict, feature_scaler)
		del train_fit_df
		_log_step(6, "montar matriz de treino", step_start, f"features={len(feature_names)}; feature_scaler=StandardScaler({len(SCALAR_FEATURES)} escalares)")
		pbar.set_postfix_str(f"features={len(feature_names):,}")
		pbar.update(1)

		step_start = datetime.now()
		model = _fit_lof(X_train)
		del X_train
		train_degree = _train_degree(model)
		_log_step(7, "treinar local outlier factor", step_start, f"novelty={LOF_NOVELTY}; algorithm={_resolve_algorithm_name()}")
		pbar.update(1)

		step_start = datetime.now()
		_persist_model(
			model=model,
			feature_scaler=feature_scaler,
			feature_names=feature_names,
			embedding_sizes=embedding_sizes,
			training_meta=training_meta,
			embedding_meta=embedding_meta,
			embedding_hashes=embedding_hashes,
			holdout_diagnostics=holdout,
			recalibration=_build_recalibration(train_degree, holdout_degrees),
		)
		_log_step(8, "persistir modelo", step_start, f"modelo={MODEL_PATH}")
		pbar.update(1)

	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")


def score_pipeline() -> None:
	"""Pontua apenas painel_score com o artefato treinado; nao grava nada em model_artifacts/.

	Painel de score vazio gera saida vazia (sobrescreve output/lof.*), sem chamar o scaler.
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

	with tqdm(total=total_steps, desc="Pipeline LOF (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		try:
			payload, meta = _load_score_artifact()
		except RuntimeError as exc:
			_report_error(logger, f"score-only 1/{total_steps} - carregar artefato", exc)
			raise
		model = payload["model"]
		feature_scaler = payload["feature_scaler"]
		threshold_degree = float(payload["threshold_degree"])
		artifact_contamination = float(payload["contamination"])
		if artifact_contamination != float(LOF_CONTAMINATION):
			_warn(
				logger,
				f"score-only 1/{total_steps} - contamination",
				(
					f"LOF_CONTAMINATION do config ({float(LOF_CONTAMINATION)}) difere da contamination do artefato "
					f"({artifact_contamination}); o threshold do artefato (calibrado com {artifact_contamination}) sera usado. "
					f"{RECALIBRATE_HINT}"
				),
			)
		_log_step(1, "carregar artefato", step_start, f"modelo={MODEL_PATH}; treinado_em={meta.get('created_at')}; threshold_degree={threshold_degree:.6f}")
		pbar.update(1)

		step_start = datetime.now()
		score_df = _load_score_panel()
		try:
			_validate_required_columns(score_df, "painel_score")
		except KeyError as exc:
			_report_error(logger, f"score-only 2/{total_steps} - validar painel_score", exc)
			raise
		score_df = _prepare_reference_keys(score_df)
		_log_step(2, "carregar e validar painel_score", step_start, f"score={len(score_df)}")
		pbar.set_postfix_str(f"score={len(score_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		account_dict = _load_embedding_dictionary(DICT_ACCOUNT_IK_PATH, "no_conta_5d")
		unit_dict = _load_embedding_dictionary(DICT_UNIT_IK_PATH, "area_depto")
		try:
			_validate_score_artifact(payload, account_dict, unit_dict)
		except (RuntimeError, ValueError) as exc:
			_report_error(logger, f"score-only 3/{total_steps} - validar artefato", exc)
			raise
		_log_step(3, "carregar dicionarios de embedding ik e validar artefato", step_start, f"features={len(payload['feature_names'])}")
		pbar.update(1)

		step_start = datetime.now()
		result_df, threshold_degree = _predict_lof(model, score_df, account_dict, unit_dict, feature_scaler, threshold_degree=threshold_degree)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="lof",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_degree": threshold_degree,
				"contamination": artifact_contamination,
				"config_contamination": float(LOF_CONTAMINATION),
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
				"model_created_at": meta.get("created_at"),
				"holdout_diagnostics": meta.get("holdout_diagnostics"),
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
		)
		result_df = result_df.loc[:, OUTPUT_COLUMNS].copy()
		_log_step(5, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.set_postfix_str(f"saida={len(result_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		_save_outputs(result_df)
		_log_step(6, "persistir saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")
	print(f"Score (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def recalibrate_pipeline() -> None:
	"""Recalcula offset_/threshold_degree (e o bloco holdout) com a LOF_CONTAMINATION do config, sem retreinar.

	Le so o artefato (payload + meta; nenhum painel), aplica _offset_from_reference aos graus de referencia
	persistidos no treino e regrava payload e meta atomicamente. Contamination igual a do artefato: no-op.
	"""
	logger = get_general_logger(__file__)
	step_start = datetime.now()
	process_step = "recalibrate - recalcular threshold com a contamination do config"
	for path in [MODEL_PATH, MODEL_META_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	payload = joblib.load(MODEL_PATH)
	try:
		recalibration = _require_recalibration(payload)
	except RuntimeError as exc:
		_report_error(logger, process_step, exc)
		raise
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)
	old_contamination = float(payload["contamination"])
	new_contamination = float(LOF_CONTAMINATION)
	old_threshold = float(payload["threshold_degree"])
	if new_contamination == old_contamination:
		message = f"contamination do config ({new_contamination}) igual a do artefato; nada a recalibrar (threshold_degree={old_threshold:.6f})"
		print(f"Recalibracao: {message}")
		log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=step_start, end_time=datetime.now(), result=f"no-op: {message}")
		return

	offset = _offset_from_reference(recalibration["reference"]["train_degree"], new_contamination)
	new_threshold = float(-offset)
	if not np.isfinite(new_threshold):
		raise ValueError(f"Valor nao finito em threshold_degree={new_threshold}; artefato nao alterado.")
	model = payload["model"]
	model.offset_ = offset
	model.set_params(contamination=new_contamination)
	payload["threshold_degree"] = new_threshold
	payload["contamination"] = new_contamination

	holdout = dict(meta.get("holdout_diagnostics") or {})
	if recalibration.get("holdout") is not None:
		recomputed = _holdout_from_degrees(recalibration["holdout"], new_contamination)
		for key in HOLDOUT_CONTAMINATION_KEYS:
			holdout[key] = recomputed[key]
	elif "contamination" in holdout:
		holdout["contamination"] = new_contamination
	for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
		if holdout.get(key) is not None and not np.isfinite(float(holdout[key])):
			raise ValueError(f"Valor nao finito em holdout_diagnostics.{key}={holdout[key]}; artefato nao alterado.")

	recalibrated_at = datetime.now().isoformat(timespec="seconds")
	meta["threshold_degree"] = new_threshold
	meta["contamination"] = new_contamination
	meta.setdefault("parameters", {})["contamination"] = new_contamination
	meta["holdout_diagnostics"] = holdout
	meta["recalibrated_at"] = recalibrated_at
	meta["recalibration_history"] = list(meta.get("recalibration_history") or []) + [
		{
			"at": recalibrated_at,
			"contamination_anterior": old_contamination,
			"threshold_anterior": old_threshold,
			"contamination_nova": new_contamination,
			"threshold_novo": new_threshold,
		}
	]
	_atomic_write_artifacts(payload, meta)
	result = (
		f"recalibrado: contamination {old_contamination} -> {new_contamination}; "
		f"threshold_degree {old_threshold:.6f} -> {new_threshold:.6f}; holdout_recalculado={recalibration.get('holdout') is not None}"
	)
	log_execution_event(logger, executed_file=__file__, process_step=process_step, start_time=step_start, end_time=datetime.now(), result=result)
	print(f"Recalibrado: contamination {old_contamination} -> {new_contamination}; threshold_degree {old_threshold:.6f} -> {new_threshold:.6f} ({MODEL_PATH})")


def _require_recalibration(payload: dict[str, Any]) -> dict[str, Any]:
	recalibration = payload.get("recalibration")
	if not isinstance(recalibration, dict) or recalibration.get("schema_version") != RECALIBRATION_SCHEMA_VERSION:
		found = recalibration.get("schema_version") if isinstance(recalibration, dict) else None
		raise RuntimeError(
			f"Artefato {MODEL_PATH} sem dados de recalibracao (recalibration.schema_version={found}, exigido "
			f"{RECALIBRATION_SCHEMA_VERSION}). {RETRAIN_HINT}"
		)
	return recalibration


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


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Paineis de treino (train, test); o painel_score e lido so no score_pipeline."""
	for path in [TRAIN_PATH, TEST_PATH, DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

	train_df = _read_panel(TRAIN_PATH)
	test_df = _read_panel(TEST_PATH)
	return train_df, test_df


def _load_holdout_embedding_dictionaries(
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
	"""Dicionarios IK do LOF auxiliar do diagnostico fora da amostra (contrato C1) e os campos do meta.

	Preferencia: DICT_ACCOUNT_IK_TRAIN_PATH/DICT_UNIT_IK_TRAIN_PATH (ajustados so no painel_train, sem ver o
	painel_test). Ausente qualquer um deles: os dicionarios completos (train+test) do modelo final, com
	holdout_ik_dicts = "train+test (otimista)" (os embeddings ja viram o periodo de teste). Devolve
	(conta, area, {"holdout_ik_dicts": ..., "holdout_ik_dicts_sha256": ...}).
	"""
	train_paths = [Path(DICT_ACCOUNT_IK_TRAIN_PATH), Path(DICT_UNIT_IK_TRAIN_PATH)]
	if all(path.exists() for path in train_paths):
		holdout_account = _load_embedding_dictionary(train_paths[0], "no_conta_5d")
		holdout_unit = _load_embedding_dictionary(train_paths[1], "area_depto")
		return holdout_account, holdout_unit, {
			"holdout_ik_dicts": HOLDOUT_IK_DICTS_TRAIN,
			"holdout_ik_dicts_sha256": _embedding_hashes(holdout_account, holdout_unit),
		}
	return account_dict, unit_dict, {"holdout_ik_dicts": HOLDOUT_IK_DICTS_FULL, "holdout_ik_dicts_sha256": _embedding_hashes(account_dict, unit_dict)}


def _holdout_ik_fallback_message() -> str:
	missing = [str(path) for path in (DICT_ACCOUNT_IK_TRAIN_PATH, DICT_UNIT_IK_TRAIN_PATH) if not Path(path).exists()]
	return (
		f"dicionarios IK so do painel_train ausentes ({missing}); o LOF auxiliar do diagnostico fora da amostra usa "
		f"os dicionarios completos (train+test): holdout_ik_dicts = '{HOLDOUT_IK_DICTS_FULL}'. Reexecute "
		"train_embedding_ik.py para gera-los."
	)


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
	schema_version = int(meta.get("score_only_schema_version", 0) or 0)
	if schema_version < SCORE_ONLY_SCHEMA_VERSION or any(key not in meta for key in required_meta):
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only na versao atual "
			f"(score_only_schema_version={schema_version}, exigido >= {SCORE_ONLY_SCHEMA_VERSION}). {RETRAIN_HINT}"
		)

	payload = joblib.load(MODEL_PATH)
	required_payload = [
		"model",
		"feature_scaler",
		"scaled_feature_names",
		"feature_names",
		"scalar_features",
		"embedding_sizes",
		"embedding_dict_sha256",
		"threshold_degree",
		"contamination",
	]
	missing_payload = [key for key in required_payload if key not in payload]
	if missing_payload:
		raise RuntimeError(f"Artefato {MODEL_PATH} sem chaves obrigatorias para score-only: {missing_payload}. {RETRAIN_HINT}")
	return payload, meta


def _validate_score_artifact(
	payload: dict[str, Any],
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> None:
	"""Compatibilidade artefato x dicionarios atuais, sem montar matriz (painel de score pode estar vazio)."""
	_validate_embedding_hashes(payload, account_dict, unit_dict)
	if list(payload["scalar_features"]) != list(SCALAR_FEATURES):
		raise ValueError(
			f"scalar_features do artefato {list(payload['scalar_features'])} difere de SCALAR_FEATURES {SCALAR_FEATURES}. {RETRAIN_HINT}"
		)
	if list(payload["scaled_feature_names"]) != list(SCALAR_FEATURES) or int(getattr(payload["feature_scaler"], "n_features_in_", -1)) != len(SCALAR_FEATURES):
		raise ValueError(f"feature_scaler do artefato incompativel com SCALAR_FEATURES {SCALAR_FEATURES}. {RETRAIN_HINT}")
	if not np.isfinite(float(payload["threshold_degree"])):
		raise ValueError(f"threshold_degree nao finito no artefato {MODEL_PATH}. {RETRAIN_HINT}")
	embedding_sizes = {"no_conta_5d": int(account_dict["embedding_dim"]), "area_depto": int(unit_dict["embedding_dim"])}
	feature_names = _build_feature_names(embedding_sizes["no_conta_5d"], embedding_sizes["area_depto"])
	if list(payload["feature_names"]) != feature_names:
		raise ValueError(
			f"feature_names do artefato ({len(payload['feature_names'])}) difere das features geradas com os dicionarios atuais ({len(feature_names)}). {RETRAIN_HINT}"
		)
	if {k: int(v) for k, v in payload["embedding_sizes"].items()} != embedding_sizes:
		raise ValueError(
			f"embedding_sizes do artefato {payload['embedding_sizes']} difere dos dicionarios de embedding {embedding_sizes}. {RETRAIN_HINT}"
		)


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
	fill_token = AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = series.astype("string").str.strip()
	empty_mask = text.isna() | (text == "")
	return text.mask(empty_mask, fill_token).astype(str)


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


def _stratum_labels(df: pd.DataFrame) -> pd.Series:
	"""Estrato periodo YYYY-MM | no_conta_1d; data invalida -> 'unknown', conta nula -> '?'."""
	period_ym = pd.to_datetime(df["data_lancto"], errors="coerce").dt.strftime("%Y-%m").fillna("unknown")
	no_conta_1d = df["no_conta_5d"].astype("string").str[0].fillna("?")
	stratum = (period_ym.astype(str) + "|" + no_conta_1d.astype(str)).astype(object)
	stratum.name = "stratum"
	return stratum


def _stratified_sample(df: pd.DataFrame, cap: int, random_state: int) -> pd.DataFrame:
	"""Amostra deterministica de ate `cap` linhas, estratificada proporcional por periodo (YYYY-MM) e no_conta_1d.

	cap <= 0 ou len(df) <= cap devolve o proprio `df` (sem copia). Cotas por floor + maiores restos; em cada
	estrato grp.sample(n, random_state). A ordem original das linhas e preservada (indice reiniciado).
	"""
	if cap <= 0 or len(df) <= cap:
		return df

	total_rows = len(df)
	# Estrato calculado como Series (sem copiar o painel): periodo YYYY-MM + no_conta_1d.
	stratum = _stratum_labels(df)

	by_stratum = df.groupby(stratum, sort=False).size().reset_index(name="n")
	target = int(cap)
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
	# Mesma amostragem de grp.sample(n, random_state) por estrato, sem materializar sub-DataFrames.
	parts: list[pd.DataFrame] = []
	for stratum_key, positions in df.groupby(stratum, sort=False).indices.items():
		n_take = quota_map.get(str(stratum_key), 0)
		if n_take <= 0:
			continue
		grp = df.iloc[positions]
		if n_take >= len(positions):
			parts.append(grp)
		else:
			parts.append(grp.sample(n=n_take, random_state=random_state))

	sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else df.iloc[0:0].copy()
	if len(sampled) > target:
		sampled = sampled.sample(n=target, random_state=random_state)
	return sampled.sort_index(kind="stable").reset_index(drop=True)


def _downsample_training_frame(train_full: pd.DataFrame) -> pd.DataFrame:
	"""Linhas de ajuste do modelo final: amostra estratificada de ate LOF_TRAINING_ROWS_CAP (LOF_RANDOM_STATE)."""
	sampled = _stratified_sample(train_full, int(LOF_TRAINING_ROWS_CAP), int(LOF_RANDOM_STATE))
	if sampled is not train_full:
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


def _scalar_matrix(df: pd.DataFrame) -> np.ndarray:
	"""7 escalares em float32 (preenchimento SCALAR_FILL_VALUES, clip FEATURE_ABS_CLIP), antes da padronizacao."""
	matrix = np.empty((len(df), len(SCALAR_FEATURES)), dtype=np.float32)
	for idx, name in enumerate(SCALAR_FEATURES):
		matrix[:, idx] = _to_float32_feature(df[name], fill_value=SCALAR_FILL_VALUES[name])
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	return matrix


def _passthrough_identity(scaler: StandardScaler) -> StandardScaler:
	"""Forca identidade (mean_=0, scale_=1, var_=1) nas colunas PASSTHROUGH_FEATURES do scaler ajustado.

	Mantem o contrato do payload (scaler com as 7 escalares), entao analyze_contamination aplica o mesmo transform.
	"""
	for name in PASSTHROUGH_FEATURES:
		idx = SCALAR_FEATURES.index(name)
		scaler.mean_[idx] = 0.0
		scaler.scale_[idx] = 1.0
		scaler.var_[idx] = 1.0
	return scaler


def _fit_feature_scaler(df: pd.DataFrame) -> StandardScaler:
	"""StandardScaler das 7 escalares ajustado nas linhas de ajuste; coluna constante fica com escala 1 (sklearn).

	Sem padronizacao a distancia euclidiana e dominada pela feature de maior amplitude (dias_ultimo, em dias).
	Os embeddings IK nao sao padronizados.
	"""
	block = _scalar_matrix(df)
	if block.shape[0] == 0:
		raise ValueError("Nenhuma linha para ajustar a padronizacao das features escalares do LOF.")
	return _passthrough_identity(StandardScaler().fit(block))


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


def _build_feature_names(account_dim: int, unit_dim: int) -> list[str]:
	feature_names = list(SCALAR_FEATURES)
	feature_names.extend([f"no_conta_5d_emb_{idx}" for idx in range(int(account_dim))])
	feature_names.extend([f"area_depto_emb_{idx}" for idx in range(int(unit_dim))])
	return feature_names


def _prepare_model_matrix(
	df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	feature_scaler: StandardScaler | None,
) -> tuple[np.ndarray, list[str], dict[str, int]]:
	"""[escalares padronizadas por feature_scaler | embedding conta | embedding area] em float32.

	feature_scaler=None mantem as escalares na escala original (uso de diagnostico/teste); com 0 linhas o
	scaler nao e chamado (o sklearn rejeita matriz vazia).
	"""
	account_dim = int(account_dict["embedding_dim"])
	unit_dim = int(unit_dict["embedding_dim"])
	n_scalar = len(SCALAR_FEATURES)

	scalar = _scalar_matrix(df)
	if feature_scaler is not None and scalar.shape[0] > 0:
		scalar = np.asarray(feature_scaler.transform(scalar), dtype=np.float32)

	matrix = np.empty((len(df), n_scalar + account_dim + unit_dim), dtype=np.float32)
	matrix[:, :n_scalar] = scalar
	# no_conta_5d: normaliza (strip/vazio -> OOV); area_depto ja vem normalizada de _prepare_reference_keys.
	matrix[:, n_scalar : n_scalar + account_dim] = _extract_embedding_matrix(df["no_conta_5d"], account_dict, fill_auto=False)
	matrix[:, n_scalar + account_dim :] = _extract_embedding_matrix(df["area_depto"], unit_dict, fill_auto=True, normalize=False)

	np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)

	embedding_sizes = {
		"no_conta_5d": account_dim,
		"area_depto": unit_dim,
	}
	return matrix, _build_feature_names(account_dim, unit_dim), embedding_sizes


def _resolve_algorithm_name() -> str:
	mapping = {1: "auto", 2: "ball_tree", 3: "brute"}
	code = int(LOF_ALGORITHM)
	if code not in mapping:
		raise ValueError(f"LOF_ALGORITHM invalido: {LOF_ALGORITHM}. Valores aceitos: 1=auto, 2=ball_tree, 3=brute.")
	return mapping[code]


def _uses_leaf_size(algorithm_name: str) -> bool:
	# leaf_size so afeta arvores (ball_tree/kd_tree; 'auto' pode escolher uma). Com brute e ignorado.
	return algorithm_name in ("auto", "ball_tree")


def _effective_algorithm(model: Any) -> str:
	"""Metodo de busca que o sklearn usou de fato no ajuste (_fit_method: 'auto' com d > 15 vira 'brute')."""
	return str(getattr(model, "_fit_method", None) or _resolve_algorithm_name())


def _thread_limits():
	"""Limita threads OpenMP/BLAS (ArgKmin do brute) a LOF_N_JOBS; sem limite quando <= 0."""
	n_threads = int(LOF_N_JOBS)
	return threadpool_limits(limits=n_threads) if n_threads > 0 else nullcontext()


def _offset_from_reference(train_degree: np.ndarray, contamination: float) -> np.floating:
	"""offset_ do LOF a partir dos graus do conjunto de ajuste (atipico_degree = -negative_outlier_factor_).

	Mesma formula do LocalOutlierFactor.fit do sklearn 1.7.2: np.percentile(negative_outlier_factor_,
	100 * contamination), no dtype original (float32); -(-x) e exato, entao reproduz o offset_ bit a bit.
	Usada no treino (modelo final e auxiliar) e no --recalibrate.
	"""
	return np.percentile(-np.asarray(train_degree), 100.0 * float(contamination))


def _train_degree(model: Any) -> np.ndarray:
	"""Graus do conjunto de ajuste na orientacao de atipico_degree (maior = mais atipico), dtype do sklearn."""
	return -np.asarray(model.negative_outlier_factor_)


def _fit_lof(X_train: np.ndarray) -> LocalOutlierFactor:
	if not bool(LOF_NOVELTY):
		raise ValueError("LOF_NOVELTY deve ser True: score_samples em painel_score exige LocalOutlierFactor(novelty=True).")
	algorithm_name = _resolve_algorithm_name()
	kwargs: dict[str, Any] = {
		"n_neighbors": int(LOF_N_NEIGHBORS),
		"contamination": float(LOF_CONTAMINATION),
		"novelty": True,
		"metric": str(LOF_METRIC),
		"p": int(LOF_P),
		"algorithm": algorithm_name,
		"n_jobs": int(LOF_N_JOBS),
	}
	if _uses_leaf_size(algorithm_name):
		kwargs["leaf_size"] = int(LOF_LEAF_SIZE)

	model = LocalOutlierFactor(**kwargs)
	with _thread_limits():
		model.fit(X_train)
	# Mesmo valor que o sklearn acabou de calcular, pela funcao compartilhada com o --recalibrate.
	model.offset_ = _offset_from_reference(_train_degree(model), float(LOF_CONTAMINATION))
	return model


def _predict_lof(
	model: LocalOutlierFactor,
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	feature_scaler: StandardScaler | None,
	threshold_degree: float | None = None,
) -> tuple[pd.DataFrame, float]:
	"""Pontua score_df in place (atipico/atipico_degree = -score_samples) e devolve (df, threshold_degree).

	No score-only o threshold vem do artefato (payload["threshold_degree"]); sem ele usa -model.offset_.
	"""
	threshold_degree = float(-model.offset_) if threshold_degree is None else float(threshold_degree)

	# Matriz montada uma vez; so as linhas distintas sao pontuadas (score por linha: identico ao integral) e o
	# resultado e expandido pelo inverso. Lotes de LOF_SCORE_BATCH_SIZE linhas distintas; threshold em float64.
	X_score, _, _ = _prepare_model_matrix(score_df, account_dict, unit_dict, feature_scaler)
	X_unique, inverse = unique_rows(X_score)
	del X_score
	n_unique = int(X_unique.shape[0])
	predictions = np.empty(n_unique, dtype=np.int8)
	atipico_degree = np.empty(n_unique, dtype=np.float32)
	with _thread_limits():
		score_fn = _score_function(model)
		for start in tqdm(range(0, n_unique, LOF_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
			stop = min(start + LOF_SCORE_BATCH_SIZE, n_unique)
			chunk_degree = -np.asarray(score_fn(X_unique[start:stop]), dtype=np.float64)
			if chunk_degree.shape[0] != stop - start:
				raise ValueError(f"score_samples devolveu {chunk_degree.shape[0]} valores para lote de {stop - start} linhas.")
			predictions[start:stop] = (chunk_degree > threshold_degree).astype(np.int8)
			atipico_degree[start:stop] = chunk_degree.astype(np.float32)
	del X_unique

	score_df["atipico"] = predictions if inverse is None else predictions[inverse]
	score_df["atipico_degree"] = atipico_degree if inverse is None else atipico_degree[inverse]
	return score_df, threshold_degree


def _score_function(model: LocalOutlierFactor) -> Any:
	"""score_samples do LOF: busca exata por blocos de embedding (LOF_BLOCK_SEARCH, modelo brute euclidiano) ou
	o score_samples do sklearn. A busca por blocos devolve os mesmos k vizinhos do brute (linhas com quase-empate
	na fronteira do k-esimo vizinho usam o brute global); diferenca medida <= 4 ulp em float32, sem mudar flags
	(ver models._neighbors_core)."""
	index = block_search_for(model, len(SCALAR_FEATURES)) if LOF_BLOCK_SEARCH else None
	if index is None:
		return model.score_samples
	return lambda X: lof_score_samples(model, X, index)


def _holdout_diagnostics_block(
	*,
	enabled: bool,
	threshold_train_only: float | None = None,
	threshold_test_calibrated: float | None = None,
	anomaly_rate_test: float | None = None,
	n_test: int | None = None,
	skipped_reason: str | None = None,
	train_rows_total: int | None = None,
	train_rows_used: int | None = None,
	test_rows_total: int | None = None,
	test_rows_scored: int | None = None,
) -> dict[str, Any]:
	"""Bloco holdout_diagnostics do meta (escala de atipico_degree); None quando desativado, pulado ou indefinido.

	train_rows_* / test_rows_*: linhas do painel_train (total / usadas no ajuste do auxiliar) e do painel_test
	(total / pontuadas na amostra). sampling_seed e os caps so sao registrados com o diagnostico ativo.
	"""
	threshold_delta_abs: float | None = None
	threshold_delta_rel: float | None = None
	threshold_stability_warning: bool | None = None
	if threshold_train_only is not None and threshold_test_calibrated is not None:
		threshold_delta_abs = float(abs(float(threshold_train_only) - float(threshold_test_calibrated)))
		denominator = abs(float(threshold_train_only))
		threshold_delta_rel = float(threshold_delta_abs / denominator) if denominator > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(LOF_THRESHOLD_STABILITY_ALERT))
	return {
		"enabled": bool(enabled),
		"method": HOLDOUT_METHOD,
		"holdout_months": int(TEST_HOLDOUT_MONTHS),
		"skipped_reason": skipped_reason,
		"threshold_train_only": None if threshold_train_only is None else float(threshold_train_only),
		"threshold_test_calibrated": None if threshold_test_calibrated is None else float(threshold_test_calibrated),
		"anomaly_rate_test": None if anomaly_rate_test is None else float(anomaly_rate_test),
		"contamination": float(LOF_CONTAMINATION),
		"threshold_delta_abs": threshold_delta_abs,
		"threshold_delta_rel": threshold_delta_rel,
		"threshold_stability_warning": threshold_stability_warning,
		"n_test": None if n_test is None else int(n_test),
		"sampling": HOLDOUT_SAMPLING if enabled else None,
		"sampling_seed": int(LOF_RANDOM_STATE) if enabled else None,
		"train_rows_cap": int(LOF_HOLDOUT_TRAIN_CAP) if enabled else None,
		"test_sample_cap": int(LOF_HOLDOUT_TEST_SAMPLE) if enabled else None,
		"train_rows_total": None if train_rows_total is None else int(train_rows_total),
		"train_rows_used": None if train_rows_used is None else int(train_rows_used),
		"test_rows_total": None if test_rows_total is None else int(test_rows_total),
		"test_rows_scored": None if test_rows_scored is None else int(test_rows_scored),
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
	parts.append(f"train_rows_used={holdout.get('train_rows_used')}/{holdout.get('train_rows_total')}")
	parts.append(f"test_rows_scored={holdout.get('test_rows_scored')}/{holdout.get('test_rows_total')}")
	return "; ".join(parts)


def _holdout_from_degrees(holdout_degrees: dict[str, np.ndarray], contamination: float, **sizes: int) -> dict[str, Any]:
	"""Bloco holdout_diagnostics a partir dos graus do auxiliar (treino e --recalibrate usam esta mesma funcao).

	threshold_train_only = -offset_ do auxiliar (_offset_from_reference sobre aux_train_degree); test_degree = graus
	da amostra do painel_test pelo auxiliar (float32, como atipico_degree): threshold_test_calibrated = quantil
	1-contamination dos finitos e anomaly_rate_test = fracao dos finitos com grau > threshold_train_only.
	`sizes` (train_rows_total, ...) vai direto para o bloco.
	"""
	threshold_train_only = float(-_offset_from_reference(holdout_degrees["aux_train_degree"], contamination))
	degrees = np.asarray(holdout_degrees["test_degree"], dtype=np.float64)
	degrees = degrees[np.isfinite(degrees)]
	n_test = int(degrees.size)
	if n_test == 0:
		return _holdout_diagnostics_block(enabled=True, threshold_train_only=threshold_train_only, n_test=0, **sizes)
	quantile = min(max(1.0 - float(contamination), 0.0), 1.0)
	return _holdout_diagnostics_block(
		enabled=True,
		threshold_train_only=threshold_train_only,
		threshold_test_calibrated=float(np.quantile(degrees, q=quantile)),
		anomaly_rate_test=float((degrees > threshold_train_only).mean()),
		n_test=n_test,
		**sizes,
	)


def _compute_holdout_diagnostics(
	train_df: pd.DataFrame,
	test_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
	"""Ajusta um LOF auxiliar SO no painel_train (mesmos parametros, padronizacao e preparo) e mede o painel_test.

	So diagnostico, com amostras estratificadas deterministicas (LOF_RANDOM_STATE): o auxiliar e ajustado em ate
	LOF_HOLDOUT_TRAIN_CAP linhas do painel_train e pontua ate LOF_HOLDOUT_TEST_SAMPLE linhas do painel_test
	(cap <= 0 = sem amostragem). threshold_train_only = -offset_ do auxiliar; threshold_test_calibrated e
	anomaly_rate_test sao calculados na amostra pontuada por _predict_lof (fora da amostra).
	O auxiliar e descartado; o modelo final (train+test), o threshold de decisao e o score nao dependem dele.
	Devolve (bloco, graus do auxiliar para o --recalibrate: aux_train_degree e test_degree, float32).
	Amostra do painel_train com menos de n_neighbors+1 linhas: diagnostico pulado (skipped_reason, graus None).
	"""
	train_rows_total = int(len(train_df))
	test_rows_total = int(len(test_df))
	aux_fit_df = _stratified_sample(train_df, int(LOF_HOLDOUT_TRAIN_CAP), int(LOF_RANDOM_STATE))
	train_rows_used = int(len(aux_fit_df))
	if train_rows_used < HOLDOUT_MIN_TRAIN_ROWS:
		return _holdout_diagnostics_block(
			enabled=True,
			skipped_reason=(
				f"painel_train com {train_rows_used} linhas (< n_neighbors + 1 = {HOLDOUT_MIN_TRAIN_ROWS}); "
				"diagnostico fora da amostra nao calculado"
			),
			train_rows_total=train_rows_total,
			train_rows_used=train_rows_used,
			test_rows_total=test_rows_total,
			test_rows_scored=0,
		), None
	aux_scaler = _fit_feature_scaler(aux_fit_df)
	X_aux, _, _ = _prepare_model_matrix(aux_fit_df, account_dict, unit_dict, aux_scaler)
	del aux_fit_df
	aux_model = _fit_lof(X_aux)
	del X_aux
	aux_train_degree = _train_degree(aux_model)
	test_sample = _stratified_sample(test_df, int(LOF_HOLDOUT_TEST_SAMPLE), int(LOF_RANDOM_STATE))
	test_rows_scored = int(len(test_sample))
	scored, _ = _predict_lof(aux_model, test_sample, account_dict, unit_dict, aux_scaler)
	del aux_model
	holdout_degrees = {
		"aux_train_degree": np.array(aux_train_degree, dtype=np.float32),
		"test_degree": pd.to_numeric(scored["atipico_degree"], errors="coerce").to_numpy(dtype=np.float32, copy=True),
	}
	del scored, test_sample
	block = _holdout_from_degrees(
		holdout_degrees,
		float(LOF_CONTAMINATION),
		train_rows_total=train_rows_total,
		train_rows_used=train_rows_used,
		test_rows_total=test_rows_total,
		test_rows_scored=test_rows_scored,
	)
	return block, holdout_degrees


def _build_recalibration(train_degree: np.ndarray, holdout_degrees: dict[str, np.ndarray] | None) -> dict[str, Any]:
	"""Bloco `recalibration` do payload: graus de referencia do ajuste final (float32, reproduzem offset_ exatamente)
	e graus do auxiliar do diagnostico (None se desativado ou pulado)."""
	return {
		"schema_version": RECALIBRATION_SCHEMA_VERSION,
		"degree_orientation": "maior = mais atipico",
		"reference": {"train_degree": np.array(train_degree, dtype=np.float32)},
		"rule": RECALIBRATION_RULE,
		"holdout": None if holdout_degrees is None else dict(holdout_degrees),
	}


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
			f"Formato de dicionario invalido em {path}: esperado 'category_to_vector'. Rode train_embedding_ik.py antes do lof."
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

	tokens, matrix, oov_index = _build_embedding_index(category_to_vector, embedding_dim)
	return {
		"field": field_name,
		"embedding_dim": embedding_dim,
		"total_categories": len(category_to_vector),
		"category_to_vector": category_to_vector,
		"tokens": tokens,
		"matrix": matrix,
		"oov_index": oov_index,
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
	# Mesma coluna de mont_mi/sign (montante bruto): fallback global na escala da saida.
	series = pd.to_numeric(train_full[REFERENCE_BASE_COLUMN], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _feature_scaling_meta(feature_scaler: StandardScaler) -> dict[str, Any]:
	return {
		"method": "StandardScaler",
		"features_scaled": [name for name in SCALAR_FEATURES if name not in PASSTHROUGH_FEATURES],
		"passthrough_features": list(PASSTHROUGH_FEATURES),
		"passthrough_note": PASSTHROUGH_NOTE,
		"fit_on": "linhas de ajuste do modelo (train+test apos o cap); embeddings IK nao padronizados",
		"mean": {name: float(value) for name, value in zip(SCALAR_FEATURES, feature_scaler.mean_)},
		"scale": {name: float(value) for name, value in zip(SCALAR_FEATURES, feature_scaler.scale_)},
	}


def _persist_model(
	*,
	model: LocalOutlierFactor,
	feature_scaler: StandardScaler,
	feature_names: list[str],
	embedding_sizes: dict[str, int],
	training_meta: dict[str, Any],
	embedding_meta: dict[str, Any],
	embedding_hashes: dict[str, str],
	holdout_diagnostics: dict[str, Any],
	recalibration: dict[str, Any] | None = None,
) -> None:
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	threshold_degree = float(-model.offset_)
	global_avg = float(training_meta["global_avg"])
	global_median = float(training_meta["global_median"])
	feature_scaling = _feature_scaling_meta(feature_scaler)
	for name, value in (
		("threshold_degree", threshold_degree),
		("global_avg", global_avg),
		("global_median", global_median),
		*[(f"feature_scaling.mean.{key}", value) for key, value in feature_scaling["mean"].items()],
		*[(f"feature_scaling.scale.{key}", value) for key, value in feature_scaling["scale"].items()],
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
		"feature_scaler": feature_scaler,
		"scaled_feature_names": list(SCALAR_FEATURES),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"threshold_degree": threshold_degree,
		"contamination": float(LOF_CONTAMINATION),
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
	if recalibration is not None:
		payload["recalibration"] = recalibration
		payload["recalibration_schema_version"] = RECALIBRATION_SCHEMA_VERSION

	algorithm_name = _resolve_algorithm_name()
	effective_algorithm = _effective_algorithm(model)
	parameters: dict[str, Any] = {
		"n_neighbors": LOF_N_NEIGHBORS,
		"contamination": LOF_CONTAMINATION,
		"novelty": LOF_NOVELTY,
		"metric": LOF_METRIC,
		"p": LOF_P,
		"algorithm_index": LOF_ALGORITHM,
		"algorithm_name": algorithm_name,
		"algorithm_effective": effective_algorithm,
		"n_jobs": LOF_N_JOBS,
		"sample_cap": LOF_TRAINING_ROWS_CAP,
		"random_state": LOF_RANDOM_STATE,
		"block_search_score": bool(LOF_BLOCK_SEARCH),
	}
	# leaf_size so quando o ajuste usou arvore de fato ('auto' com d > 15 vira brute no sklearn).
	if effective_algorithm in ("kd_tree", "ball_tree"):
		parameters["leaf_size"] = LOF_LEAF_SIZE

	meta = {
		"model_type": "LocalOutlierFactor",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"threshold_degree": threshold_degree,
		"contamination": float(LOF_CONTAMINATION),
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": REFERENCE_BASE_COLUMN,
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
			"dict_account": str(DICT_ACCOUNT_IK_PATH),
			"dict_unit": str(DICT_UNIT_IK_PATH),
		},
		"output_files": {
			"model": str(MODEL_PATH),
			"meta": str(MODEL_META_PATH),
			"csv": str(OUTPUT_CSV_PATH),
			"parquet": str(OUTPUT_PARQUET_PATH),
		},
		"parameters": parameters,
		"feature_scaling": feature_scaling,
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"scalar_fill_values": dict(SCALAR_FILL_VALUES),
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
		"holdout_diagnostics": dict(holdout_diagnostics),
		"training_rows": training_meta["training_rows_total"],
		"training_rows_fit": int(training_meta["training_rows_fit"]),
		"training_period": {
			"start": training_meta["training_period_start"],
			"end": training_meta["training_period_end"],
		},
		"fit_sampling": "estratificado proporcional por periodo (YYYY-MM) e no_conta_1d",
		"reference_stats_source": "dict_iqr.json com fallback para no_conta_1d e media/mediana global do treino",
		"anomaly_degree_definition": "-score_samples",
		"output_filter": "apenas registros com atipico = 1",
	}
	if recalibration is not None:
		meta["recalibration_schema_version"] = RECALIBRATION_SCHEMA_VERSION
		meta["recalibration_rule"] = RECALIBRATION_RULE
	# Temporario + os.replace, meta por ultimo: interrupcao nunca deixa artefato parcial nem meta novo com payload velho.
	_atomic_write_artifacts(payload, meta)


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

	parser = argparse.ArgumentParser(description="Pipeline LOF: treino e score (padrao), apenas treino com --train-only, apenas score com --score-only ou recalibracao do threshold com --recalibrate.")
	mode = parser.add_mutually_exclusive_group()
	mode.add_argument(
		"--score-only",
		action="store_true",
		help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
	)
	mode.add_argument(
		"--train-only",
		action="store_true",
		help="Treina e persiste o artefato em model_artifacts/, sem ler o painel_score nem gravar saidas.",
	)
	mode.add_argument(
		"--recalibrate",
		action="store_true",
		help="Recalcula offset_/threshold do artefato com LOF_CONTAMINATION do config, sem retreinar nem ler paineis.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)
