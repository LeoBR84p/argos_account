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
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
	FABOD_ABOD_BATCH_SIZE,
	FABOD_ALGORITHM,
	FABOD_CONTAMINATION,
	FABOD_LEAF_SIZE,
	FABOD_METHOD,
	FABOD_N_JOBS,
	FABOD_N_NEIGHBORS,
	FABOD_RANDOM_STATE,
	FABOD_SCORE_BATCH_SIZE,
	FABOD_THRESHOLD_STABILITY_ALERT,
	FABOD_TRAINING_ROWS_CAP,
	FEATURE_ABS_CLIP,
	HOLDOUT_DIAGNOSTICS,
	TEST_HOLDOUT_MONTHS,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from models._abod_core import AbodVectorized
from paths import (
	DICT_IQR_PATH,
	FABOD_META_PATH,
	FABOD_MODEL_PATH,
	FABOD_OUTPUT_CSV_PATH,
	FABOD_OUTPUT_PARQUET_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = FABOD_MODEL_PATH
MODEL_META_PATH = FABOD_META_PATH
OUTPUT_CSV_PATH = FABOD_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = FABOD_OUTPUT_PARQUET_PATH

# 2: features padronizadas por StandardScaler do treino (persistido em feature_scaler) e contrato de montante
# mont_mi_z; artefatos anteriores exigem retreino.
SCORE_ONLY_SCHEMA_VERSION = 2
# As 7 features escalares, padronizadas antes do ABOD: sem escala, dias_ultimo (dezenas/centenas de dias)
# domina a distancia aos vizinhos e os angulos, e o score passa a medir quase so essa coluna.
FEATURE_NAMES = [
	"mont_mi_z",
	"tipo_doc_hot",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"e_primeiro",
	"log1p_var_median_3m",
]
FEATURE_FILL_VALUES = {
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
AMOUNT_CONTRACT_NOTE = (
	"mont_mi_z = (mont_mi bruto - media) / desvio da regua (winsorizado do painel_train), mesma coluna no treino e "
	"no score: o modelo ve as caudas naturais no treino e contamination fica calibrada na escala do score. "
	"mont_mi bruto define sign e as referencias avg/median."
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
	"avg",
	"median",
]
# sign e no_conta_1d sao recalculados em _prepare_reference_keys; nao sao lidos do painel.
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
		]
	)
)
_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})
HOLDOUT_METHOD_NOTE = "modelo auxiliar ajustado so no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses"
# --recalibrate: chave `recalibration` do payload (graus de referencia persistidos no treino); outra versao exige retreino.
RECALIBRATION_SCHEMA_VERSION = 1
RECALIBRATION_RULE = (
	"threshold_degree = np.percentile(reference['train'], 100 * (1 - contamination)) (interpolacao linear; "
	"reference['train'] = decision_scores_ do modelo final (variancia ABOF negada do treino, features pelo "
	"feature_scaler), float64, mesma orientacao de atipico_degree). holdout: threshold_train_only = mesma regra em "
	"holdout['train'] (graus de treino do auxiliar, com o scaler proprio do auxiliar); threshold_test_calibrated = "
	"np.quantile(graus finitos de holdout['test'], 1 - contamination) (painel_test pelo auxiliar e seu scaler); "
	"anomaly_rate_test = fracao de holdout['test'] > threshold_train_only"
)


def main(score_only: bool = False, train_only: bool = False, recalibrate: bool = False) -> None:
	"""Padrao: treino (painel_train + painel_test) e depois score do painel_score.

	`score_only` pontua com o artefato existente; `train_only` so treina e persiste o artefato (nao le
	painel_score). `train_only` seguido de `score_only` equivale a execucao padrao. `recalibrate` recalcula o
	limite com a contamination atual do config, sem retreino e sem ler paineis (recalibrate_pipeline).
	"""
	if int(bool(score_only)) + int(bool(train_only)) + int(bool(recalibrate)) > 1:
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
	total_steps = 6

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"{step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	with tqdm(total=total_steps, desc="Pipeline FastABOD", unit="etapa") as pbar:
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
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		# painel_train isolado so e mantido quando o modelo auxiliar dos diagnosticos fora da amostra sera ajustado
		holdout_train_df = train_df if HOLDOUT_DIAGNOSTICS else None
		del train_df
		# sem _prepare_reference_keys no treino (so no score): sign/no_conta_1d/area_depto normalizada nao entram no
		# ajuste; metadados leem mont_mi com pd.to_numeric e a amostragem deriva no_conta_1d de no_conta_5d.
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		del train_full
		training_meta["training_rows_fit"] = int(len(train_fit_df))
		_log_step(
			3,
			"preparar base de treino",
			step_start,
			f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		X_train, feature_names = _prepare_scalar_matrix(train_fit_df)
		del train_fit_df
		scaler = _fit_feature_scaler(X_train)
		model = _fit_fabod(scaler.transform(X_train))
		del X_train
		# limite pela funcao compartilhada com o --recalibrate (mesma regra do fit: percentil dos graus do treino)
		threshold_train_model = _threshold_from_reference(model.decision_scores_, FABOD_CONTAMINATION)
		model.threshold_ = threshold_train_model
		_require_finite("threshold_train_model", threshold_train_model)
		n_duplicates_removed = int(getattr(model, "n_duplicates_removed_", 0))
		_log_step(
			4,
			"treinar fastabod",
			step_start,
			(
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"n_neighbors={int(getattr(model, 'n_neighbors_', FABOD_N_NEIGHBORS))}; "
				f"n_duplicates_removed={n_duplicates_removed}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		holdout_reference: dict[str, np.ndarray] | None = None
		if holdout_train_df is not None:
			holdout, holdout_reference = _compute_holdout_diagnostics(holdout_train_df, test_df)
		else:
			holdout = _build_holdout_diagnostics(enabled=False)
		del holdout_train_df, test_df
		_log_step(5, "diagnosticos fora da amostra (modelo auxiliar)", step_start, _format_holdout_log(holdout))
		pbar.update(1)

		step_start = datetime.now()
		_persist_model(
			model=model,
			scaler=scaler,
			feature_names=feature_names,
			training_meta=training_meta,
			holdout=holdout,
			holdout_reference=holdout_reference,
		)
		_log_step(6, "persistir modelo", step_start, f"threshold_degree={threshold_train_model:.6f}")
		pbar.update(1)

	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")


def score_pipeline() -> None:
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

	with tqdm(total=total_steps, desc="Pipeline FastABOD (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		meta, payload = _load_score_artifact()
		model = payload["model"]
		scaler = payload["feature_scaler"]
		threshold_degree = float(payload["threshold_degree"])
		_warn_contamination_divergence(meta, payload)
		_log_step(
			1,
			"carregar artefato treinado",
			step_start,
			(
				f"artefato={MODEL_PATH}; "
				f"treinado_em={meta.get('created_at')}; "
				f"threshold_degree={threshold_degree:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		score_df = _load_score_panel()
		_validate_required_columns(score_df, "painel_score")
		score_df = _prepare_reference_keys(score_df)
		_validate_score_artifact(payload, score_df)
		_log_step(2, "carregar e validar painel_score", step_start, f"score={len(score_df)}")
		pbar.update(1)

		step_start = datetime.now()
		result_df = _predict_fabod(
			model=model,
			scaler=scaler,
			score_df=score_df,
			threshold_train_model=threshold_degree,
		)
		score_nan_rows = _count_nan_scores(result_df)
		_warn_nan_scores(score_nan_rows)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="fastabod",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_degree": threshold_degree,
				"contamination": float(meta.get("parameters", {}).get("contamination", FABOD_CONTAMINATION)),
				"artifact_created_at": meta.get("created_at"),
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
				"score_nan_rows": score_nan_rows,
			},
		)
		_log_step(
			3,
			"pontuar score",
			step_start,
			(
				f"atipicos={int(result_df['atipico'].sum())}; "
				f"threshold_degree={threshold_degree:.6f}; "
				f"score_nan_rows={score_nan_rows}; "
				f"p95={all_stats['p95']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df = result_df.loc[result_df["atipico"] == 1]
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			float(meta["global_avg"]),
			float(meta["global_median"]),
		).loc[:, OUTPUT_COLUMNS]
		_log_step(4, "enriquecer com dict_iqr", step_start, f"atipicos={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_save_outputs(result_df)
		_log_step(5, "persistir saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")
	print(f"Score (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def recalibrate_pipeline() -> None:
	"""--recalibrate: recalcula threshold_degree (e holdout_diagnostics) com a contamination ATUAL do config a partir
	dos graus de referencia persistidos no treino (payload["recalibration"]), com as mesmas funcoes do treino.

	Nao retreina, nao le paineis, nao pontua e nao escreve output. Regrava payload e meta atomicamente (arquivo
	temporario + os.replace) e acrescenta a mudanca em meta["recalibration_history"]. Contamination igual a do
	artefato: nada muda (no-op com mensagem).
	"""
	logger = get_general_logger(__file__)
	start_time = datetime.now()
	meta, payload = _load_recalibration_artifacts()
	recalibration = payload["recalibration"]
	contamination_old = float(_artifact_contamination(meta, payload))
	threshold_old = float(payload["threshold_degree"])
	contamination_new = float(FABOD_CONTAMINATION)
	event: dict[str, Any] = {
		"evento": "recalibrate",
		"modelo": "fastabod",
		"contamination_anterior": contamination_old,
		"threshold_anterior": threshold_old,
		"contamination_nova": contamination_new,
	}
	if contamination_new == contamination_old:
		event.update({"evento": "recalibrate_noop", "threshold_novo": threshold_old})
		_log_recalibration(logger, start_time, event)
		print(
			f"Recalibracao FastABOD: contamination do config ({contamination_new}) igual a do artefato; nada a recalibrar "
			f"(threshold_degree={threshold_old:.6f})"
		)
		return
	if not (0.0 < contamination_new <= 0.5):
		raise ValueError(f"FABOD_CONTAMINATION fora de (0, 0.5]: {contamination_new}")

	threshold_new = _require_finite(
		"threshold_degree", _threshold_from_reference(recalibration["reference"]["train"], contamination_new)
	)
	holdout = _recalibrate_holdout(recalibration.get("holdout"), meta.get("holdout_diagnostics") or {})
	for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
		if holdout.get(key) is not None:
			holdout[key] = _require_finite(key, holdout[key])
	recalibrated_at = datetime.now().isoformat(timespec="seconds")
	model = payload["model"]
	model.threshold_ = threshold_new
	model.contamination = contamination_new
	payload["threshold_degree"] = threshold_new
	payload["contamination"] = contamination_new
	meta["threshold_degree"] = threshold_new
	meta["contamination"] = contamination_new
	meta.setdefault("parameters", {})["contamination"] = contamination_new
	meta["holdout_diagnostics"] = holdout
	meta["recalibrated_at"] = recalibrated_at
	history = list(meta.get("recalibration_history") or [])
	history.append(
		{
			"at": recalibrated_at,
			"contamination_anterior": contamination_old,
			"threshold_anterior": threshold_old,
			"contamination_nova": contamination_new,
			"threshold_novo": threshold_new,
		}
	)
	meta["recalibration_history"] = history
	_write_atomic_many(
		[
			(MODEL_PATH, lambda path: joblib.dump(payload, path, compress=("lz4", 3))),  # type: ignore[arg-type]
			(
				MODEL_META_PATH,
				lambda path: path.write_text(json.dumps(meta, ensure_ascii=True, indent=2, allow_nan=False), encoding="utf-8"),
			),
		]
	)
	event["threshold_novo"] = threshold_new
	_log_recalibration(logger, start_time, event)
	print(
		f"Recalibracao FastABOD (sem retreino): contamination {contamination_old} -> {contamination_new}; "
		f"threshold_degree {threshold_old:.6f} -> {threshold_new:.6f}"
	)
	print(f"Artefato regravado: {MODEL_PATH}; {MODEL_META_PATH}")


def _load_recalibration_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
	"""Meta e payload do artefato (sem painel_score nem dict_iqr); sem `recalibration` compativel -> RuntimeError."""
	for path in [MODEL_PATH, MODEL_META_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)
	payload = joblib.load(MODEL_PATH)
	recalibration = payload.get("recalibration") if isinstance(payload, dict) else None
	if (
		not isinstance(recalibration, dict)
		or int(recalibration.get("schema_version", 0) or 0) != RECALIBRATION_SCHEMA_VERSION
		or "train" not in (recalibration.get("reference") or {})
		or "threshold_degree" not in payload
	):
		raise RuntimeError(
			f"Artefato {MODEL_PATH} sem suporte a --recalibrate (chave recalibration ausente ou "
			f"recalibration_schema_version diferente de {RECALIBRATION_SCHEMA_VERSION}). {_retrain_hint()} --train-only"
		)
	return meta, payload


def _artifact_contamination(meta: dict[str, Any], payload: dict[str, Any]) -> float | None:
	value = payload.get("contamination")
	if value is None:
		value = (meta.get("parameters") or {}).get("contamination")
	return None if value is None else float(value)


def _warn_contamination_divergence(meta: dict[str, Any], payload: dict[str, Any]) -> None:
	"""Score-only: aviso quando a contamination do config difere da do artefato (o score usa o limite do artefato)."""
	artifact_contamination = _artifact_contamination(meta, payload)
	if artifact_contamination is None or artifact_contamination == float(FABOD_CONTAMINATION):
		return
	_warn_event(
		"contamination_divergente",
		(
			f"FABOD_CONTAMINATION do config ({float(FABOD_CONTAMINATION)}) difere da contamination do artefato "
			f"({artifact_contamination}); o score usa o threshold_degree do artefato. Recalibre sem retreino: "
			f"python src/models/{Path(__file__).name} --recalibrate"
		),
		{"contamination_config": float(FABOD_CONTAMINATION), "contamination_artefato": artifact_contamination},
	)


def _log_recalibration(logger: Any, start_time: datetime, event: dict[str, Any]) -> None:
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step="recalibrate - recalcular limite sem retreino",
		start_time=start_time,
		end_time=datetime.now(),
		result=json.dumps(event, ensure_ascii=True),
	)


def _write_atomic_many(items: list[tuple[Path, Any]]) -> None:
	"""Grava TODOS os arquivos em temporarios no mesmo diretorio e so depois troca cada um com os.replace, na ordem
	dada (meta por ultimo). Falha em qualquer gravacao (erro, disco cheio, interrupcao) deixa o par payload/meta
	anterior intacto e remove os temporarios; nunca sobra payload novo com meta antigo nem meta pela metade."""
	tmp_paths = [path.with_name(f".{path.name}.{os.getpid()}.tmp") for path, _ in items]
	try:
		for (_, writer), tmp_path in zip(items, tmp_paths):
			writer(tmp_path)
		for (path, _), tmp_path in zip(items, tmp_paths):
			os.replace(tmp_path, path)
	finally:
		for tmp_path in tmp_paths:
			tmp_path.unlink(missing_ok=True)


def _write_json(path: Path, obj: Any) -> None:
	with open(path, "w", encoding="utf-8") as fp:
		json.dump(obj, fp, ensure_ascii=True, indent=2, allow_nan=False)


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Paineis do treino (painel_train, painel_test); o painel_score so e lido no score_pipeline."""
	for path in [TRAIN_PATH, TEST_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH)


def _check_score_only_inputs() -> None:
	for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")


def _load_score_panel() -> pd.DataFrame:
	_check_score_only_inputs()
	return _read_panel(SCORE_PATH)


def _retrain_hint() -> str:
	return f"Reexecute o treino: python src/models/{Path(__file__).name}"


def _load_score_artifact() -> tuple[dict[str, Any], dict[str, Any]]:
	_check_score_only_inputs()
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)
	if int(meta.get("score_only_schema_version", 0) or 0) < SCORE_ONLY_SCHEMA_VERSION:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente ou anterior a "
			f"{SCORE_ONLY_SCHEMA_VERSION}). {_retrain_hint()}"
		)
	missing_keys = [key for key in ("global_avg", "global_median", "threshold_degree") if key not in meta]
	if missing_keys:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (chaves ausentes: {missing_keys}). {_retrain_hint()}"
		)

	payload = joblib.load(MODEL_PATH)
	if not isinstance(payload, dict) or "model" not in payload:
		raise ValueError(f"Artefato {MODEL_PATH} invalido: payload sem 'model'. {_retrain_hint()}")
	if "threshold_degree" not in payload:
		raise RuntimeError(
			f"Artefato {MODEL_PATH} sem suporte a score-only (threshold_degree ausente no payload). {_retrain_hint()}"
		)
	scaler = payload.get("feature_scaler")
	if not isinstance(scaler, StandardScaler) or list(payload.get("scaled_feature_names", [])) != list(FEATURE_NAMES):
		raise RuntimeError(
			f"Artefato {MODEL_PATH} sem feature_scaler/scaled_feature_names validos (features padronizadas pelo "
			f"treino). {_retrain_hint()}"
		)
	return meta, payload


def _validate_score_artifact(payload: dict[str, Any], score_df: pd.DataFrame) -> None:
	"""Confere o artefato contra o codigo e o painel_score REAL antes de pontuar.

	- feature_names do artefato == FEATURE_NAMES do modulo (artefato de outra versao exige retreino);
	- cada feature existe no painel e tem ao menos um valor numerico finito (coluna inteira NaN/texto
	  viraria o valor de preenchimento em todas as linhas e o score seria lixo silencioso);
	- feature constante no painel (mais de 1 linha) gera aviso: pode ser legitimo (ex.: painel de um
	  unico dia tem sin/cos constantes), mas tambem pode indicar coluna quebrada na geracao do painel.
	"""
	artifact_feature_names = list(payload.get("feature_names", []))
	if artifact_feature_names != list(FEATURE_NAMES):
		raise ValueError(
			f"feature_names do artefato {MODEL_PATH} divergem do modulo: "
			f"artefato={artifact_feature_names}; modulo={list(FEATURE_NAMES)}. {_retrain_hint()}"
		)
	missing = [name for name in FEATURE_NAMES if name not in score_df.columns]
	if missing:
		raise ValueError(f"painel_score sem as features do artefato {MODEL_PATH}: {missing}. Reexecute src/features.py")
	if len(score_df) == 0:
		return
	without_values: list[str] = []
	constant: list[str] = []
	for name in FEATURE_NAMES:
		values = pd.to_numeric(score_df[name], errors="coerce").to_numpy(dtype=np.float64)
		finite = values[np.isfinite(values)]
		if finite.size == 0:
			without_values.append(name)
		elif len(score_df) > 1 and float(finite.min()) == float(finite.max()):
			constant.append(name)
	if without_values:
		raise ValueError(
			f"painel_score com features sem nenhum valor numerico finito: {without_values}. Verifique src/features.py"
		)
	if constant:
		_warn_event(
			"score_feature_constante",
			f"features constantes no painel_score ({len(score_df)} linhas): {constant}",
			{"features": constant, "score_rows": int(len(score_df))},
		)


def _warn_event(evento: str, mensagem: str, extra: dict[str, Any] | None = None) -> None:
	"""Aviso impresso e registrado como evento JSON (log_execution_event); nunca texto puro no log."""
	print(f"AVISO [{Path(__file__).name}]: {mensagem}")
	now = datetime.now()
	result: dict[str, Any] = {"level": "WARNING", "evento": evento, "mensagem": mensagem}
	if extra:
		result.update(extra)
	log_execution_event(
		get_general_logger(__file__),
		executed_file=__file__,
		process_step=f"aviso - {evento}",
		start_time=now,
		end_time=now,
		result=json.dumps(result, ensure_ascii=True, default=str),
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
		"mont_mi",
		*FEATURE_NAMES,
	]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(
			f"Colunas obrigatorias ausentes em {label}: {missing}. O contrato de montante exige mont_mi (bruto) e "
			"mont_mi_z = (mont_mi - media) / desvio da regua do painel_train; reexecute src/features.py"
		)


def _normalize_category_series(series: pd.Series) -> pd.Series:
	text = series.astype("string").str.strip()
	text = text.mask(text.isna() | (text == ""), "AUTO")
	return text.astype(object)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = _normalize_category_series(df["area_depto"])
	if "mont_mi" not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi (valor bruto)")
	df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")
	# mont_mi NaN nao tem sinal: fica sem par no dict_iqr e recebe as referencias globais
	df["sign"] = np.where(df["mont_mi"].isna(), None, np.where(df["mont_mi"].ge(0), "positive", "negative"))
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
	if FABOD_TRAINING_ROWS_CAP <= 0 or len(train_full) <= FABOD_TRAINING_ROWS_CAP:
		return train_full

	total_rows = len(train_full)
	if total_rows == 0:
		return train_full

	# Estratificacao por (mes, primeiro digito da conta) sem copiar o painel: so Series auxiliares.
	dates = pd.to_datetime(train_full["data_lancto"], errors="coerce")
	# NaT vira o estrato "unknown" (to_period(...).astype(str) daria "NaT", que fillna nao alcanca)
	period_ym = dates.dt.to_period("M").astype(str).mask(dates.isna(), "unknown")
	no_conta_1d = train_full["no_conta_5d"].astype(str).str[0]
	stratum = (period_ym + "|" + no_conta_1d).rename("stratum")

	by_stratum = stratum.to_frame().groupby("stratum", sort=False).size().reset_index(name="n")
	target = int(FABOD_TRAINING_ROWS_CAP)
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
	# Mesma amostragem de DataFrame.sample(n, random_state=int): RandomState(seed).choice(len, n, replace=False)
	# aplicada as posicoes de cada estrato, na ordem de primeira aparicao dos estratos.
	parts: list[np.ndarray] = []
	for key, positions in train_full.groupby(stratum, sort=False).indices.items():
		n_take = int(quota_map.get(str(key), 0))
		if n_take <= 0:
			continue
		positions = np.asarray(positions, dtype=np.intp)
		if n_take >= len(positions):
			parts.append(positions)
		else:
			chosen = np.random.RandomState(FABOD_RANDOM_STATE).choice(len(positions), size=n_take, replace=False)
			parts.append(positions[chosen])

	if not parts:
		return train_full.iloc[0:0].copy()
	selected = np.concatenate(parts)
	if len(selected) > target:
		chosen = np.random.RandomState(FABOD_RANDOM_STATE).choice(len(selected), size=target, replace=False)
		selected = selected[chosen]
	return train_full.iloc[selected].sort_index(kind="stable").reset_index(drop=True)


def _to_float_feature(series: pd.Series, fill_value: float, dtype: Any = np.float64) -> np.ndarray:
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(dtype, copy=False)


def _prepare_scalar_matrix(df: pd.DataFrame, dtype: Any = np.float64) -> tuple[np.ndarray, list[str]]:
	# sem fallback para mont_mi_wz: treino e score usam a mesma coluna mont_mi_z (contrato de montante)
	missing = [name for name in FEATURE_NAMES if name not in df.columns]
	if missing:
		raise KeyError(f"Colunas de feature ausentes: {missing}")
	matrix = np.column_stack(
		[_to_float_feature(df[name], fill_value=float(FEATURE_FILL_VALUES[name]), dtype=dtype) for name in FEATURE_NAMES]
	).astype(dtype, copy=False)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	return matrix, list(FEATURE_NAMES)


def _fit_feature_scaler(X_train: np.ndarray) -> StandardScaler:
	"""StandardScaler (media 0, desvio 1 por coluna) ajustado na matriz de ajuste do treino.

	Coluna de desvio 0 recebe escala 1 (regra do sklearn), ficando apenas centrada. Com as 7 colunas de
	FEATURE_NAMES, PASSTHROUGH_FEATURES (mont_mi_z) vira identidade (mean_=0, scale_=1, var_=1): o contrato do
	payload (scaler com 7 colunas) e mantido; o score-only aplica o mesmo transform.
	"""
	X_arr = np.asarray(X_train, dtype=np.float64)
	scaler = StandardScaler().fit(X_arr)
	if X_arr.ndim == 2 and X_arr.shape[1] == len(FEATURE_NAMES):
		for name in PASSTHROUGH_FEATURES:
			idx = FEATURE_NAMES.index(name)
			scaler.mean_[idx] = 0.0
			scaler.scale_[idx] = 1.0
			scaler.var_[idx] = 1.0
	return scaler


def _scale_features(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
	return np.asarray(scaler.transform(np.asarray(X, dtype=np.float64)), dtype=np.float64)


def _warn_nan_scores(score_nan_rows: int) -> None:
	if score_nan_rows > 0:
		_warn_event(
			"fastabod_score_nan_rows",
			f"{score_nan_rows} linhas com score NaN (menos de 2 pares validos de vizinhos); atipico=0",
			{"score_nan_rows": int(score_nan_rows)},
		)


def _threshold_from_reference(reference: Any, contamination: float) -> float:
	"""Limite de decisao = percentil 100 * (1 - contamination) dos graus de referencia (mesma regra do
	fit do AbodVectorized). Formula unica do limite: modelo final e auxiliar no treino e --recalibrate."""
	return float(np.percentile(np.asarray(reference, dtype=np.float64), 100.0 * (1.0 - float(contamination))))


def _fit_fabod(X_train: np.ndarray) -> AbodVectorized:
	if str(FABOD_METHOD) != "fast":
		raise ValueError(f"FABOD_METHOD={FABOD_METHOD!r} nao suportado; AbodVectorized implementa apenas method='fast'")
	model = AbodVectorized(
		contamination=float(FABOD_CONTAMINATION),
		n_neighbors=int(FABOD_N_NEIGHBORS),
		algorithm=str(FABOD_ALGORITHM),
		leaf_size=int(FABOD_LEAF_SIZE),
		n_jobs=int(FABOD_N_JOBS),
		batch_size=int(FABOD_ABOD_BATCH_SIZE),
	)
	model.fit(X_train)
	if not np.isfinite(model.threshold_):
		raise ValueError(
			f"FastABOD: threshold_ nao finito ({model.threshold_}); ha pontos de treino com menos de 2 pares validos de vizinhos"
		)
	return model


def _count_nan_scores(result_df: pd.DataFrame) -> int:
	return int(np.isnan(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False)).sum())


def _decision_scores_batched(model: Any, X: np.ndarray, batch_size: int, *, progress: bool) -> np.ndarray:
	scores = np.empty(X.shape[0], dtype=np.float64)
	batches = range(0, X.shape[0], batch_size)
	iterator = tqdm(batches, desc="Aplicando score", unit="lote", leave=False) if progress else batches
	with threadpool_limits(limits=int(FABOD_N_JOBS)):
		for start in iterator:
			stop = min(start + batch_size, X.shape[0])
			scores[start:stop] = np.asarray(model.decision_function(X[start:stop]), dtype=np.float64)
	return scores


def _predict_fabod(
	*,
	model: Any,
	scaler: StandardScaler,
	score_df: pd.DataFrame,
	threshold_train_model: float,
) -> pd.DataFrame:
	X_raw, _ = _prepare_scalar_matrix(score_df)
	X_all = _scale_features(scaler, X_raw)
	del X_raw
	decision = _decision_scores_batched(model, X_all, int(FABOD_SCORE_BATCH_SIZE), progress=True)
	del X_all
	# comparacao em float64 (antes do cast); NaN nunca vira atipico
	score_df["atipico"] = (decision > float(threshold_train_model)).astype(np.int8)
	score_df["atipico_degree"] = decision.astype(np.float32, copy=False)
	return score_df


def _holdout_test_scores(model: Any, scaler: StandardScaler, test_df: pd.DataFrame) -> np.ndarray:
	"""Graus float64 do painel_test pelo modelo auxiliar e seu scaler (mesma funcao de score do modelo final)."""
	if len(test_df) == 0:
		return np.empty(0, dtype=np.float64)
	X_raw, _ = _prepare_scalar_matrix(test_df)
	X_test = _scale_features(scaler, X_raw)
	del X_raw
	return _decision_scores_batched(model, X_test, int(FABOD_SCORE_BATCH_SIZE), progress=False)


def _calibrate_threshold_test(scores: Any, threshold_reference: float) -> tuple[float | None, int, float | None]:
	"""Resumo dos graus do painel_test pelo modelo auxiliar; compartilhado pelo treino e pelo --recalibrate.

	Retorna (threshold_test_calibrated, n_test_scored, anomaly_rate_test): quantil (1 - contamination) dos
	graus finitos, quantidade de graus finitos e fracao do painel_test com grau > threshold_reference (threshold
	do modelo auxiliar; NaN nunca conta como atipico). Sem graus -> (None, 0, None).
	"""
	scores = np.asarray(scores, dtype=np.float64)
	if scores.size == 0:
		return None, 0, None
	# comparacao em float64, mesma regra do score; NaN > t e False
	anomaly_rate_test = float((scores > float(threshold_reference)).mean())
	finite_scores = scores[np.isfinite(scores)]
	n_test_scored = int(finite_scores.size)
	if n_test_scored == 0:
		return None, 0, anomaly_rate_test

	quantile = min(max(1.0 - float(FABOD_CONTAMINATION), 0.0), 1.0)
	threshold_test = float(np.quantile(finite_scores, q=quantile))
	return threshold_test, n_test_scored, anomaly_rate_test


def _compute_holdout_diagnostics(
	train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
	"""Ajusta um FastABOD auxiliar SO no painel_train (mesmos parametros, cap e preparo do modelo final) e mede no
	painel_test (ultimos TEST_HOLDOUT_MONTHS meses) a estabilidade do threshold e a taxa de alertas fora da
	amostra. O auxiliar e descartado; o modelo final e o threshold de decisao nao mudam.

	Devolve (bloco holdout_diagnostics, graus do auxiliar {"train", "test"} para o --recalibrate ou None). Os graus
	ja saem do auxiliar com o scaler proprio dele: o --recalibrate nao precisa de nenhum scaler.
	"""
	n_test = int(len(test_df))
	train_fit_df = _downsample_training_frame(train_df)
	X_aux, _ = _prepare_scalar_matrix(train_fit_df)
	del train_fit_df
	if X_aux.shape[0] == 0:
		return _build_holdout_diagnostics(enabled=True, n_test=n_test), None
	# scaler proprio do auxiliar, ajustado so no painel_train
	aux_scaler = _fit_feature_scaler(X_aux)
	aux_model = _fit_fabod(_scale_features(aux_scaler, X_aux))
	del X_aux
	aux_train_degree = np.asarray(aux_model.decision_scores_, dtype=np.float64)
	threshold_train_only = _threshold_from_reference(aux_train_degree, FABOD_CONTAMINATION)
	test_degree = _holdout_test_scores(aux_model, aux_scaler, test_df)
	threshold_test_calibrated, n_test_scored, anomaly_rate_test = _calibrate_threshold_test(test_degree, threshold_train_only)
	holdout = _build_holdout_diagnostics(
		enabled=True,
		threshold_train_only=threshold_train_only,
		threshold_test_calibrated=threshold_test_calibrated,
		anomaly_rate_test=anomaly_rate_test,
		n_test=n_test,
		n_test_scored=n_test_scored,
	)
	return holdout, {"train": aux_train_degree, "test": test_degree}


def _recalibrate_holdout(holdout_reference: dict[str, Any] | None, previous: dict[str, Any]) -> dict[str, Any]:
	"""Bloco holdout_diagnostics com a contamination atual, a partir dos graus persistidos do auxiliar (mesmas funcoes
	do treino). Sem graus (diagnostico desativado ou auxiliar nao ajustado) so os campos de configuracao mudam."""
	if not holdout_reference:
		return _build_holdout_diagnostics(enabled=bool(previous.get("enabled", False)), n_test=previous.get("n_test"))
	threshold_train_only = _threshold_from_reference(holdout_reference["train"], FABOD_CONTAMINATION)
	threshold_test_calibrated, n_test_scored, anomaly_rate_test = _calibrate_threshold_test(
		holdout_reference["test"], threshold_train_only
	)
	return _build_holdout_diagnostics(
		enabled=True,
		threshold_train_only=threshold_train_only,
		threshold_test_calibrated=threshold_test_calibrated,
		anomaly_rate_test=anomaly_rate_test,
		n_test=previous.get("n_test"),
		n_test_scored=n_test_scored,
	)


def _build_recalibration(reference_train: Any, holdout_reference: dict[str, Any] | None) -> dict[str, Any]:
	"""Bloco `recalibration` do payload: graus (orientacao de atipico_degree) de onde saem os limites. float64: o
	limite do treino e o percentil dos graus float64 e so assim o --recalibrate o reproduz exatamente."""
	return {
		"schema_version": RECALIBRATION_SCHEMA_VERSION,
		"degree_orientation": "maior = mais atipico",
		"reference": {"train": np.asarray(reference_train, dtype=np.float64)},
		"rule": RECALIBRATION_RULE,
		"holdout": None
		if holdout_reference is None
		else {name: np.asarray(values, dtype=np.float64) for name, values in holdout_reference.items()},
	}


def _build_holdout_diagnostics(
	*,
	enabled: bool,
	threshold_train_only: float | None = None,
	threshold_test_calibrated: float | None = None,
	anomaly_rate_test: float | None = None,
	n_test: int | None = None,
	n_test_scored: int | None = None,
) -> dict[str, Any]:
	"""Bloco holdout_diagnostics do meta. Campos ausentes/nao finitos viram None (JSON null)."""
	threshold_train_only = _finite_or_none(threshold_train_only)
	threshold_test_calibrated = _finite_or_none(threshold_test_calibrated)
	anomaly_rate_test = _finite_or_none(anomaly_rate_test)
	threshold_delta_abs: float | None = None
	threshold_delta_rel: float | None = None
	threshold_stability_warning: bool | None = None
	if threshold_train_only is not None and threshold_test_calibrated is not None:
		threshold_delta_abs, threshold_delta_rel = _compute_threshold_delta(threshold_train_only, threshold_test_calibrated)
		threshold_stability_warning = bool(threshold_delta_rel > float(FABOD_THRESHOLD_STABILITY_ALERT))
	return {
		"enabled": bool(enabled),
		"method": HOLDOUT_METHOD_NOTE,
		"holdout_months": int(TEST_HOLDOUT_MONTHS),
		"threshold_train_only": threshold_train_only,
		"threshold_test_calibrated": threshold_test_calibrated,
		"anomaly_rate_test": anomaly_rate_test,
		"contamination": float(FABOD_CONTAMINATION),
		"threshold_delta_abs": threshold_delta_abs,
		"threshold_delta_rel": threshold_delta_rel,
		"threshold_stability_warning": threshold_stability_warning,
		"stability_alert": float(FABOD_THRESHOLD_STABILITY_ALERT),
		"n_test": None if n_test is None else int(n_test),
		"n_test_scored": None if n_test_scored is None else int(n_test_scored),
	}


def _format_holdout_log(holdout: dict[str, Any]) -> str:
	if not holdout.get("enabled"):
		return "diagnosticos desativados (HOLDOUT_DIAGNOSTICS=False)"
	keys = [
		"threshold_train_only",
		"threshold_test_calibrated",
		"anomaly_rate_test",
		"contamination",
		"threshold_delta_abs",
		"threshold_delta_rel",
		"threshold_stability_warning",
		"n_test",
		"n_test_scored",
	]
	parts = []
	for key in keys:
		value = holdout.get(key)
		parts.append(f"{key}={value:.6f}" if isinstance(value, float) else f"{key}={value}")
	return "; ".join(parts)


def _compute_threshold_delta(threshold_train_model: float, threshold_test_calibrated: float) -> tuple[float, float]:
	threshold_delta_abs = abs(float(threshold_train_model) - float(threshold_test_calibrated))
	denominator = abs(float(threshold_train_model))
	threshold_delta_rel = threshold_delta_abs / denominator if denominator > 0.0 else 0.0
	return threshold_delta_abs, threshold_delta_rel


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

	dict_pair_df = dict_pair_df[required_pair].copy()
	dict_1d_df = dict_1d_df[required_1d].copy()
	dict_pair_df["no_conta_5d"] = dict_pair_df["no_conta_5d"].astype(str)
	# mesma normalizacao do painel (_prepare_reference_keys): strip; nulo/vazio -> "AUTO"
	dict_pair_df["area_depto"] = dict_pair_df["area_depto"].fillna("AUTO").astype(str).str.strip().replace("", "AUTO")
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
	series = pd.to_numeric(train_full["mont_mi"], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _require_finite(name: str, value: float) -> float:
	value = float(value)
	if not np.isfinite(value):
		raise ValueError(f"{name} nao finito ({value}); artefato nao pode ser persistido")
	return value


def _finite_or_none(value: Any) -> float | None:
	if value is None:
		return None
	value = float(value)
	return value if np.isfinite(value) else None


def _persist_model(
	*,
	model: Any,
	scaler: StandardScaler,
	feature_names: list[str],
	training_meta: dict[str, Any],
	holdout: dict[str, Any],
	holdout_reference: dict[str, np.ndarray] | None = None,
) -> None:
	"""Payload joblib + meta. `recalibration` guarda model.decision_scores_ (limite do treino) e os graus do
	auxiliar (holdout_reference, ja no scaler proprio do auxiliar) para o --recalibrate."""
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	global_avg = _require_finite("global_avg", training_meta["global_avg"])
	global_median = _require_finite("global_median", training_meta["global_median"])
	training_rows_total = int(training_meta["training_rows_total"])
	training_rows_fit = int(training_meta["training_rows_fit"])
	threshold_degree = _require_finite("threshold_degree", model.threshold_)
	# diagnosticos fora da amostra: None (nao calculado) vira null; valor nao finito e rejeitado
	holdout = dict(holdout)
	for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
		if holdout.get(key) is not None:
			holdout[key] = _require_finite(key, holdout[key])

	payload = {
		"model": model,
		"feature_names": feature_names,
		# score-only: X_modelo = feature_scaler.transform(X[:, scaled_feature_names])
		"feature_scaler": scaler,
		"scaled_feature_names": list(feature_names),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": global_avg,
		"global_median": global_median,
		"threshold_degree": threshold_degree,
		"contamination": float(FABOD_CONTAMINATION),
		"recalibration_schema_version": RECALIBRATION_SCHEMA_VERSION,
		"recalibration": _build_recalibration(model.decision_scores_, holdout_reference),
	}
	meta = {
		"model_type": "FastABOD",
		"algorithm_reference": "Kriegel, Schubert & Zimek 2008 - ABOD, variante fast (k vizinhos); reimplementacao vetorizada com a semantica do PyOD ABOD(method='fast')",
		"implementation": "AbodVectorized (models._abod_core): NearestNeighbors + einsum por lote, float64, ddof=0",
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
			"contamination": float(FABOD_CONTAMINATION),
			"n_neighbors": int(FABOD_N_NEIGHBORS),
			"method": str(FABOD_METHOD),
			"algorithm": str(FABOD_ALGORITHM),
			"n_jobs": int(FABOD_N_JOBS),
			"leaf_size": int(FABOD_LEAF_SIZE),
			"score_batch_size": int(FABOD_SCORE_BATCH_SIZE),
			"abod_batch_size": int(FABOD_ABOD_BATCH_SIZE),
			"training_rows_cap": int(FABOD_TRAINING_ROWS_CAP),
			"random_state": int(FABOD_RANDOM_STATE),
			"matrix_dtype": "float64",
		},
		"n_neighbors_effective": int(getattr(model, "n_neighbors_", FABOD_N_NEIGHBORS)),
		"n_duplicates_removed": int(getattr(model, "n_duplicates_removed_", 0)),
		"n_train_distinct": int(getattr(model, "n_train_", training_rows_fit)),
		"feature_names": feature_names,
		"feature_scaling": {
			"method": "StandardScaler ajustado na matriz de ajuste do treino (desvio 0 -> escala 1), aplicado no score e no score-only",
			"mean": {name: float(v) for name, v in zip(feature_names, np.asarray(scaler.mean_, dtype=np.float64).tolist())},
			"scale": {name: float(v) for name, v in zip(feature_names, np.asarray(scaler.scale_, dtype=np.float64).tolist())},
			"passthrough_features": list(PASSTHROUGH_FEATURES),
			"passthrough_note": PASSTHROUGH_NOTE,
		},
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"recalibration_schema_version": RECALIBRATION_SCHEMA_VERSION,
		"contamination": float(FABOD_CONTAMINATION),
		"global_avg": global_avg,
		"global_median": global_median,
		"amount_contract": AMOUNT_CONTRACT_NOTE,
		"feature_fill_values": {name: float(FEATURE_FILL_VALUES[name]) for name in FEATURE_NAMES},
		"feature_fill_note": "valores ausentes ou infinitos de cada feature sao substituidos por feature_fill_values antes do fit e do score",
		"training_period": {
			"start": training_meta.get("training_period_start"),
			"end": training_meta.get("training_period_end"),
		},
		"threshold_degree": threshold_degree,
		"holdout_diagnostics": holdout,
		"threshold_decision_note": "threshold de decisao = threshold do modelo final (painel_train + painel_test); holdout_diagnostics e apenas informativo",
		"training_rows": training_rows_total,
		"training_rows_fit": training_rows_fit,
		"anomaly_degree_definition": "-Var(wcos) sobre pares de k vizinhos",
		"signal_note": "scores sao <= 0 (variancia negada); atipico=1 quando decision_function > threshold_degree; score NaN (menos de 2 pares validos) => atipico=0 e contagem em score_nan_rows (log de drift do score)",
		"complementarity_note": "FastABOD usa a variancia angular ponderada entre os k vizinhos (mecanismo angular, distinto de distancia e densidade); usa apenas as 7 features escalares padronizadas, sem embeddings.",
		"duplicates_note": "linhas identicas do treino sao removidas antes do fit (n_duplicates_removed) para evitar pares de norma zero e scores NaN no proprio treino.",
		"embedding_dicts_required": [],
	}
	# payload e meta gravados em temporarios e trocados com os.replace (meta por ultimo): falha no meio da escrita
	# deixa o artefato anterior intacto, nunca payload novo com meta antigo/truncado.
	_write_atomic_many(
		[
			(MODEL_PATH, lambda path: joblib.dump(payload, path, compress=("lz4", 3))),  # type: ignore[arg-type]
			(MODEL_META_PATH, lambda path: _write_json(path, meta)),
		]
	)


def _save_outputs(df: pd.DataFrame) -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	_save_parquet(df, OUTPUT_PARQUET_PATH)
	_save_csv_brl(df, OUTPUT_CSV_PATH)


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, path, compression="snappy")


def _format_brl_series(series: pd.Series) -> pd.Series:
	# Serie vazia ou sem valores numericos: o acessor .str falharia em dtype nao-string.
	if not pd.to_numeric(series, errors="coerce").notna().any():
		return pd.Series("", index=series.index, dtype=object)
	values = pd.to_numeric(series, errors="coerce")
	formatted = values.map("{:,.2f}".format).str.translate(_BRL_TRANSLATION)
	return formatted.where(values.notna(), "")


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
	for col in ["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"]:
		csv_df[col] = _format_brl_series(csv_df[col])
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Pipeline FastABOD: treino + score (padrao), apenas treino (--train-only), apenas score do painel_score (--score-only) ou recalibracao do limite com a contamination do config sem retreino (--recalibrate).")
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
		help="Recalcula threshold_degree com FABOD_CONTAMINATION atual a partir dos graus de referencia do treino; nao retreina, nao le paineis, nao pontua.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)
