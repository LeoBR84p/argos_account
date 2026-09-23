from __future__ import annotations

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
from pyod.models.gmm import GMM
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
	FEATURE_ABS_CLIP,
	GMM_CONTAMINATION,
	GMM_COVARIANCE_TYPE,
	GMM_MAX_ITER,
	GMM_N_COMPONENTS_CANDIDATES,
	GMM_N_INIT,
	GMM_RANDOM_STATE,
	GMM_REG_COVAR,
	GMM_SCORE_BATCH_SIZE,
	GMM_THRESHOLD_STABILITY_ALERT,
	GMM_TOL,
	GMM_TRAINING_ROWS_CAP,
	HOLDOUT_DIAGNOSTICS,
	N_JOBS,
	TEST_HOLDOUT_MONTHS,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
	DICT_IQR_PATH,
	GMM_META_PATH,
	GMM_MODEL_PATH,
	GMM_OUTPUT_CSV_PATH,
	GMM_OUTPUT_PARQUET_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = GMM_MODEL_PATH
MODEL_META_PATH = GMM_META_PATH
OUTPUT_CSV_PATH = GMM_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = GMM_OUTPUT_PARQUET_PATH

# 2: so features continuas (binarias excluidas), contrato de montante mont_mi_z e k do auxiliar por BIC so no
# painel_train; artefatos anteriores exigem retreino.
SCORE_ONLY_SCHEMA_VERSION = 2
# Apenas as features escalares CONTINUAS. Com as binarias tipo_doc_hot/e_primeiro, cada combinacao de valores
# binarios vira um "cluster" de variancia ~0 nessas colunas: o BIC escolhe k grande so para separar as classes
# binarias (ex.: 5 gaussianas + 2 binarias independentes -> k=6; so as gaussianas -> k=1) e o k escolhido deixa
# de refletir a multimodalidade das features continuas.
FEATURE_NAMES = [
	"mont_mi_z",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"log1p_var_median_3m",
]
EXCLUDED_BINARY_FEATURES = ["tipo_doc_hot", "e_primeiro"]
FEATURE_FILL_VALUES = {
	"mont_mi_z": 0.0,
	"sin_data": 0.0,
	"cos_data": 0.0,
	"dias_ultimo": -1.0,
	"log1p_var_median_3m": 0.0,
}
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
			"sin_data",
			"cos_data",
			"dias_ultimo",
			"log1p_var_median_3m",
		]
	)
)
_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})
HOLDOUT_METHOD = (
	"modelo auxiliar ajustado so no painel_train, com k escolhido por BIC so no painel_train; "
	"painel_test = ultimos TEST_HOLDOUT_MONTHS meses"
)


def main(score_only: bool = False) -> None:
	if score_only:
		score_pipeline()
		return
	train_pipeline()


def train_pipeline() -> None:
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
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

	with tqdm(total=total_steps, desc="Pipeline GMM", unit="etapa") as pbar:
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
		X_train_only: np.ndarray | None = None
		if HOLDOUT_DIAGNOSTICS:
			# Mesmo preparo/cap do modelo final, mas so com o painel_train (diagnostico fora da amostra).
			train_only_fit_df = _downsample_training_frame(_prepare_reference_keys(train_df))
			X_train_only, _ = _prepare_scalar_matrix(train_only_fit_df)
			del train_only_fit_df
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		del train_df
		train_full = _prepare_reference_keys(train_full)
		score_df = _prepare_reference_keys(score_df)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		del train_full
		training_meta["training_rows_fit"] = int(len(train_fit_df))
		training_meta["training_rows_fit_train_only"] = None if X_train_only is None else int(X_train_only.shape[0])
		_log_step(
			3,
			"preparar base de treino",
			step_start,
			(
				f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}; "
				f"ajuste_auxiliar_train_only={training_meta['training_rows_fit_train_only']}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		X_train, feature_names = _prepare_scalar_matrix(train_fit_df)
		del train_fit_df
		# um unico ajuste EM por candidato: o modelo final reaproveita o ajuste do k escolhido na selecao por BIC
		model, selection = _fit_gmm(X_train)
		del X_train
		n_components_selected = int(selection["n_components_selected"])
		threshold_train_model = float(getattr(model, "threshold_", 0.0))
		_require_finite("threshold_train_model", threshold_train_model)
		weights = np.asarray(getattr(model, "weights_", np.asarray([], dtype=np.float64)), dtype=np.float64)
		detector = getattr(model, "detector_", None)
		if detector is None:
			raise RuntimeError("GMM treinado sem detector_ interno; fit invalido")
		converged = bool(getattr(detector, "converged_", False))
		n_iter_em = int(getattr(model, "n_iter_", 0))
		lower_bound = float(getattr(model, "lower_bound_", 0.0))
		bic = selection["bic_by_k"].get(str(n_components_selected))
		aic = selection["aic_by_k"].get(str(n_components_selected))
		if not converged:
			_warn_event(
				"gmm_em_not_converged",
				f"EM do GMM (k={n_components_selected}) nao convergiu em {int(GMM_MAX_ITER)} iteracoes",
				{"n_iter_em": n_iter_em, "max_iter": int(GMM_MAX_ITER), "lower_bound": lower_bound},
			)
		ensemble_eligible = bool(n_components_selected > 1)
		if not ensemble_eligible:
			_warn_event(
				"gmm_fora_da_votacao",
				"BIC escolheu k=1 (Mahalanobis classica, redundante com o MCD); GMM sai da votacao do ensemble",
				{"n_components_selected": n_components_selected},
			)
		_log_step(
			4,
			"selecionar k por BIC e treinar gmm",
			step_start,
			(
				f"n_components_selected={n_components_selected}; "
				f"bic_by_k={json.dumps(selection['bic_by_k'])}; "
				f"ensemble_eligible={ensemble_eligible}; "
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"n_components={weights.size}; "
				f"converged={converged}; "
				f"n_iter_em={n_iter_em}; "
				f"bic={bic}; aic={aic}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		if X_train_only is not None:
			holdout = _compute_holdout_diagnostics(X_train_only, test_df)
			del X_train_only
		else:
			holdout = _disabled_holdout_diagnostics()
		del test_df
		_log_step(5, "diagnosticos fora da amostra no painel_test", step_start, _format_holdout_log(holdout))
		pbar.update(1)

		step_start = datetime.now()
		result_df = _predict_gmm(
			model=model,
			score_df=score_df,
			threshold_train_model=threshold_train_model,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="gmm",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_train_model": threshold_train_model,
				"contamination": float(GMM_CONTAMINATION),
				"n_components_selected": n_components_selected,
				"ensemble_eligible": ensemble_eligible,
				"holdout_diagnostics_enabled": bool(holdout["enabled"]),
				"threshold_train_only": holdout["threshold_train_only"],
				"threshold_test_calibrated": holdout["threshold_test_calibrated"],
				"anomaly_rate_test": holdout["anomaly_rate_test"],
				"n_test": holdout["n_test"],
				"n_test_scored": holdout["n_test_scored"],
				"threshold_delta_rel": holdout["threshold_delta_rel"],
				"threshold_stability_warning": holdout["threshold_stability_warning"],
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
			},
		)
		_log_step(
			6,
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
		score_rows = int(len(result_df))
		result_df = result_df.loc[result_df["atipico"] == 1]
		anomaly_rows = int(len(result_df))
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			training_meta["global_avg"],
			training_meta["global_median"],
		).loc[:, OUTPUT_COLUMNS]
		_persist_model(
			model=model,
			feature_names=feature_names,
			training_meta=training_meta,
			holdout=holdout,
			selection=selection,
			converged=converged,
			n_iter_em=n_iter_em,
			lower_bound=lower_bound,
			bic=bic,
			aic=aic,
			score_rows=score_rows,
			anomaly_rows=anomaly_rows,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
		)
		_save_outputs(result_df)
		_log_step(7, "persistir modelo e saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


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

	with tqdm(total=total_steps, desc="Pipeline GMM (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		meta, payload = _load_score_artifact()
		model = payload["model"]
		threshold_degree = float(payload["threshold_degree"])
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
		result_df = _predict_gmm(
			model=model,
			score_df=score_df,
			threshold_train_model=threshold_degree,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="gmm",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_degree": threshold_degree,
				"contamination": float(meta.get("parameters", {}).get("contamination", GMM_CONTAMINATION)),
				"artifact_created_at": meta.get("created_at"),
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
			},
		)
		_log_step(
			3,
			"pontuar score",
			step_start,
			(
				f"atipicos={int(result_df['atipico'].sum())}; "
				f"threshold_degree={threshold_degree:.6f}; "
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
	print(f"Modo: score-only (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH), _read_panel(SCORE_PATH)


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
	if GMM_TRAINING_ROWS_CAP <= 0 or len(train_full) <= GMM_TRAINING_ROWS_CAP:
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
	target = int(GMM_TRAINING_ROWS_CAP)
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
			chosen = np.random.RandomState(GMM_RANDOM_STATE).choice(len(positions), size=n_take, replace=False)
			parts.append(positions[chosen])

	if not parts:
		return train_full.iloc[0:0].copy()
	selected = np.concatenate(parts)
	if len(selected) > target:
		chosen = np.random.RandomState(GMM_RANDOM_STATE).choice(len(selected), size=target, replace=False)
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


def _gmm_candidates() -> list[int]:
	candidates = sorted({int(k) for k in GMM_N_COMPONENTS_CANDIDATES})
	if not candidates or candidates[0] < 1:
		raise ValueError(f"GMM_N_COMPONENTS_CANDIDATES invalido: {GMM_N_COMPONENTS_CANDIDATES!r} (esperado inteiros >= 1)")
	return candidates


def _new_mixture(n_components: int) -> GaussianMixture:
	return GaussianMixture(
		n_components=int(n_components),
		covariance_type=GMM_COVARIANCE_TYPE,
		tol=float(GMM_TOL),
		reg_covar=float(GMM_REG_COVAR),
		max_iter=int(GMM_MAX_ITER),
		n_init=int(GMM_N_INIT),
		random_state=int(GMM_RANDOM_STATE),
	)


def _select_n_components_bic(X_train: np.ndarray) -> tuple[dict[str, Any], GaussianMixture]:
	"""Escolhe n_components pelo menor BIC entre GMM_N_COMPONENTS_CANDIDATES (desempate: menor k).

	Cada candidato e um sklearn GaussianMixture com os mesmos covariance_type/tol/reg_covar/max_iter/
	n_init/random_state do PyOD GMM, ajustado na matriz recebida. Candidatos com k > n_amostras sao
	ignorados (bic/aic = None). Devolve (resumo da selecao, mixture ajustada do k escolhido); so a
	mixture vencedora fica em memoria.
	"""
	candidates = _gmm_candidates()
	n_samples = int(X_train.shape[0])
	bic_by_k: dict[str, float | None] = {}
	aic_by_k: dict[str, float | None] = {}
	converged_by_k: dict[str, bool | None] = {}
	best_k: int | None = None
	best_bic = float("inf")
	best_mixture: GaussianMixture | None = None
	with threadpool_limits(limits=int(N_JOBS)):
		for k in candidates:
			key = str(k)
			if k > n_samples:
				bic_by_k[key] = None
				aic_by_k[key] = None
				converged_by_k[key] = None
				continue
			mixture = _new_mixture(k)
			mixture.fit(X_train)
			bic_k = float(mixture.bic(X_train))
			aic_k = float(mixture.aic(X_train))
			bic_by_k[key] = _finite_or_none(bic_k)
			aic_by_k[key] = _finite_or_none(aic_k)
			converged_by_k[key] = bool(getattr(mixture, "converged_", False))
			# candidatos em ordem crescente: "<" estrito preserva o menor k em caso de empate
			if np.isfinite(bic_k) and bic_k < best_bic:
				best_bic = bic_k
				best_k = k
				best_mixture = mixture
	if best_k is None or best_mixture is None:
		raise ValueError(
			f"Nenhum candidato de GMM_N_COMPONENTS_CANDIDATES={candidates} gerou BIC finito com {n_samples} amostras"
		)
	selection = {
		"n_components_selected": int(best_k),
		"candidates": candidates,
		"bic_by_k": bic_by_k,
		"aic_by_k": aic_by_k,
		"converged_by_k": converged_by_k,
	}
	return selection, best_mixture


def _wrap_fitted_mixture(mixture: GaussianMixture, X_train: np.ndarray) -> GMM:
	"""PyOD GMM montado sobre uma GaussianMixture ja ajustada (sem novo EM).

	Reproduz GMM.fit do PyOD: detector_ = mixture; decision_scores_ = decision_function(X_train) (= -log p(x));
	threshold_/labels_ por _process_decision_scores (quantil 1 - contamination). A mixture tem os mesmos
	hiperparametros e random_state que o PyOD usaria, logo o resultado e identico a um GMM(...).fit(X_train).
	"""
	model = GMM(
		n_components=int(mixture.n_components),
		covariance_type=GMM_COVARIANCE_TYPE,
		tol=float(GMM_TOL),
		reg_covar=float(GMM_REG_COVAR),
		max_iter=int(GMM_MAX_ITER),
		n_init=int(GMM_N_INIT),
		random_state=int(GMM_RANDOM_STATE),
		contamination=float(GMM_CONTAMINATION),
	)
	model._set_n_classes(None)
	model.detector_ = mixture
	# atributos provisorios so para o check_is_fitted do decision_function; sobrescritos logo abaixo
	model.decision_scores_ = np.empty(0, dtype=np.float64)
	model.threshold_ = 0.0
	model.labels_ = np.empty(0, dtype=np.int64)
	model.decision_scores_ = _decision_scores_batched(model, X_train, int(GMM_SCORE_BATCH_SIZE), progress=False)
	model._process_decision_scores()
	return model


def _fit_gmm(X_train: np.ndarray) -> tuple[GMM, dict[str, Any]]:
	"""Seleciona k por BIC em X_train e devolve (PyOD GMM do k escolhido, resumo da selecao).

	O GMM final reaproveita o ajuste EM feito na selecao (um unico ajuste por candidato).
	"""
	selection, mixture = _select_n_components_bic(X_train)
	return _wrap_fitted_mixture(mixture, X_train), selection


def _decision_scores_batched(model: Any, X: np.ndarray, batch_size: int, *, progress: bool) -> np.ndarray:
	scores = np.empty(X.shape[0], dtype=np.float64)
	batches = range(0, X.shape[0], batch_size)
	iterator = tqdm(batches, desc="Aplicando score", unit="lote", leave=False) if progress else batches
	with threadpool_limits(limits=int(N_JOBS)):
		for start in iterator:
			stop = min(start + batch_size, X.shape[0])
			scores[start:stop] = np.asarray(model.decision_function(X[start:stop]), dtype=np.float64)
	return scores


def _predict_gmm(
	*,
	model: Any,
	score_df: pd.DataFrame,
	threshold_train_model: float,
) -> pd.DataFrame:
	X_all, _ = _prepare_scalar_matrix(score_df)
	decision = _decision_scores_batched(model, X_all, int(GMM_SCORE_BATCH_SIZE), progress=True)
	del X_all
	# comparacao em float64 (antes do cast); NaN nunca vira atipico
	score_df["atipico"] = (decision > float(threshold_train_model)).astype(np.int8)
	score_df["atipico_degree"] = decision.astype(np.float32, copy=False)
	return score_df


def _calibrate_threshold_test(
	model: Any,
	test_df: pd.DataFrame,
	threshold_reference: float,
) -> tuple[float | None, int, float | None]:
	"""Graus do painel_test pelo modelo auxiliar (mesma funcao de score do modelo final).

	Retorna (threshold_test_calibrated, n_test_scored, anomaly_rate_test): quantil (1 - contamination) dos
	graus finitos, quantidade de graus finitos e fracao de TODAS as linhas do painel_test com grau >
	threshold_reference (threshold do auxiliar; NaN nunca conta como atipico). Painel vazio -> (None, 0, None).
	"""
	if len(test_df) == 0:
		return None, 0, None

	X_test, _ = _prepare_scalar_matrix(test_df)
	scores = _decision_scores_batched(model, X_test, int(GMM_SCORE_BATCH_SIZE), progress=False)
	del X_test
	# comparacao em float64, mesma regra do score; NaN > t e False
	anomaly_rate_test = float((scores > float(threshold_reference)).mean())
	finite_scores = scores[np.isfinite(scores)]
	n_test_scored = int(finite_scores.size)
	if n_test_scored == 0:
		return None, 0, anomaly_rate_test

	quantile = min(max(1.0 - float(GMM_CONTAMINATION), 0.0), 1.0)
	threshold_test = float(np.quantile(finite_scores, q=quantile))
	return threshold_test, n_test_scored, anomaly_rate_test


def _disabled_holdout_diagnostics() -> dict[str, Any]:
	return _build_holdout_diagnostics(enabled=False)


def _build_holdout_diagnostics(
	*,
	enabled: bool,
	n_components_selected_train_only: int | None = None,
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
		threshold_stability_warning = bool(threshold_delta_rel > float(GMM_THRESHOLD_STABILITY_ALERT))
	return {
		"enabled": bool(enabled),
		"method": HOLDOUT_METHOD,
		"holdout_months": int(TEST_HOLDOUT_MONTHS),
		"n_components_selected_train_only": None if n_components_selected_train_only is None else int(n_components_selected_train_only),
		"threshold_train_only": threshold_train_only,
		"threshold_test_calibrated": threshold_test_calibrated,
		"anomaly_rate_test": anomaly_rate_test,
		"contamination": float(GMM_CONTAMINATION),
		"threshold_delta_abs": threshold_delta_abs,
		"threshold_delta_rel": threshold_delta_rel,
		"threshold_stability_warning": threshold_stability_warning,
		"stability_alert": float(GMM_THRESHOLD_STABILITY_ALERT),
		"n_test": None if n_test is None else int(n_test),
		"n_test_scored": None if n_test_scored is None else int(n_test_scored),
	}


def _compute_holdout_diagnostics(X_train_only: np.ndarray, test_df: pd.DataFrame) -> dict[str, Any]:
	"""Diagnostico fora da amostra: GMM auxiliar ajustado SO no painel_train, com k escolhido por BIC so no
	painel_train (o painel_test nao influencia nem o ajuste nem a escolha de k do auxiliar).

	threshold_train_only = threshold do auxiliar; threshold_test_calibrated = quantil (1 - contamination)
	dos graus finitos do painel_test pelo auxiliar; anomaly_rate_test = fracao do painel_test com grau >
	threshold_train_only (comparavel a contamination); n_test = linhas do painel_test; n_test_scored =
	linhas com grau finito. O auxiliar e descartado (nao persistido).
	"""
	n_test = int(len(test_df))
	if X_train_only.shape[0] == 0:
		return _build_holdout_diagnostics(enabled=True, n_test=n_test)
	aux_model, aux_selection = _fit_gmm(X_train_only)
	threshold_train_only = _require_finite("threshold_train_only", getattr(aux_model, "threshold_", float("nan")))
	threshold_test_calibrated, n_test_scored, anomaly_rate_test = _calibrate_threshold_test(
		aux_model,
		test_df,
		threshold_reference=threshold_train_only,
	)
	del aux_model
	return _build_holdout_diagnostics(
		enabled=True,
		n_components_selected_train_only=int(aux_selection["n_components_selected"]),
		threshold_train_only=threshold_train_only,
		threshold_test_calibrated=threshold_test_calibrated,
		anomaly_rate_test=anomaly_rate_test,
		n_test=n_test,
		n_test_scored=n_test_scored,
	)


def _format_holdout_log(holdout: dict[str, Any]) -> str:
	if not holdout.get("enabled"):
		return "diagnosticos desativados (HOLDOUT_DIAGNOSTICS=False)"
	keys = [
		"n_components_selected_train_only",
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


def _compute_threshold_delta(threshold_reference: float, threshold_test_calibrated: float) -> tuple[float, float]:
	threshold_delta_abs = abs(float(threshold_reference) - float(threshold_test_calibrated))
	denominator = abs(float(threshold_reference))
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
	feature_names: list[str],
	training_meta: dict[str, Any],
	holdout: dict[str, Any],
	selection: dict[str, Any],
	converged: bool,
	n_iter_em: int,
	lower_bound: float,
	bic: float | None,
	aic: float | None,
	score_rows: int,
	anomaly_rows: int,
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
) -> None:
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
	n_components_selected = int(selection["n_components_selected"])
	ensemble_eligible = bool(n_components_selected > 1)

	payload = {
		"model": model,
		"feature_names": feature_names,
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": global_avg,
		"global_median": global_median,
		"threshold_degree": threshold_degree,
	}
	joblib.dump(payload, MODEL_PATH, compress=("lz4", 3))  # type: ignore[arg-type]

	weights = np.asarray(getattr(model, "weights_", np.asarray([], dtype=np.float64)), dtype=np.float64)
	weights_fitted = [float(v) for v in weights.tolist()]
	n_components_fitted = int(weights.size)
	if n_components_fitted <= 1:
		complementarity_note = (
			"Com n_components=1 o GMM e uma unica gaussiana: -log p(x) = 0.5 * Mahalanobis classico + constante, "
			"versao nao robusta (media/covariancia classicas) do MCD."
		)
	else:
		complementarity_note = (
			f"GMM com {n_components_fitted} componentes modela multimodalidade via mistura de gaussianas; "
			"complementar ao MCD, que modela uma unica estrutura unimodal robusta."
		)
	if ensemble_eligible:
		ensemble_note = (
			f"BIC escolheu k={n_components_selected} > 1: mistura multimodal, complementar ao MCD; "
			"o GMM participa da votacao do ensemble (outcome_reader/probability)."
		)
	else:
		ensemble_note = (
			"BIC escolheu k=1: o GMM equivale a distancia de Mahalanobis classica (versao nao robusta do MCD) "
			"e fica fora da votacao do ensemble (outcome_reader/probability o excluem); os outputs continuam gerados."
		)
	meta = {
		"model_type": "GMM",
		"algorithm_reference": "sklearn GaussianMixture via PyOD GMM",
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
			"n_components": n_components_selected,
			"n_components_candidates": [int(k) for k in selection.get("candidates", [])],
			"covariance_type": GMM_COVARIANCE_TYPE,
			"tol": float(GMM_TOL),
			"reg_covar": float(GMM_REG_COVAR),
			"max_iter": int(GMM_MAX_ITER),
			"n_init": int(GMM_N_INIT),
			"contamination": float(GMM_CONTAMINATION),
			"score_batch_size": int(GMM_SCORE_BATCH_SIZE),
			"training_rows_cap": int(GMM_TRAINING_ROWS_CAP),
			"random_state": int(GMM_RANDOM_STATE),
			"n_jobs_blas": int(N_JOBS),
			"matrix_dtype": "float64",
		},
		"feature_names": feature_names,
		"excluded_binary_features": list(EXCLUDED_BINARY_FEATURES),
		"feature_selection_note": (
			"apenas features continuas; tipo_doc_hot/e_primeiro excluidas: cada combinacao binaria vira um cluster de "
			"variancia ~0 e o BIC passaria a escolher k para separar classes binarias, nao a multimodalidade das continuas"
		),
		"n_components_selected": n_components_selected,
		"n_components_selection": "menor BIC entre GMM_N_COMPONENTS_CANDIDATES (desempate: menor k); sklearn GaussianMixture com os mesmos parametros na matriz de ajuste; o GMM final reaproveita o ajuste do k escolhido (sem segundo EM)",
		"bic_by_k": selection["bic_by_k"],
		"aic_by_k": selection["aic_by_k"],
		"converged_by_k": selection.get("converged_by_k", {}),
		"ensemble_eligible": ensemble_eligible,
		"ensemble_note": ensemble_note,
		"n_components_fitted": n_components_fitted,
		"weights_fitted": weights_fitted,
		"converged": bool(converged),
		"n_iter_em": int(n_iter_em),
		"lower_bound": _finite_or_none(lower_bound),
		"bic": _finite_or_none(bic),
		"aic": _finite_or_none(aic),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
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
		"training_rows_fit_train_only": training_meta.get("training_rows_fit_train_only"),
		"score_rows": int(score_rows),
		"anomaly_rows": int(anomaly_rows),
		"drift_stats_all": drift_stats_all,
		"drift_stats_anomalies": drift_stats_anomalies,
		"anomaly_degree_definition": "atipico_degree = -log p(x | GMM) (log-verossimilhanca negada); MAIOR = MAIS ANOMALO",
		"signal_note": "atipico=1 quando decision_function > threshold_degree; -log p(x) pode ser negativo quando p(x) > 1, portanto o sinal do threshold nao e garantido (threshold_delta_rel usa abs(threshold_train_only))",
		"complementarity_note": complementarity_note,
		"gaussian_assumption_note": "GMM assume mistura de gaussianas. Scores seguem validos para ranking mesmo em dados assimetricos, mas BIC/AIC assumem gaussianidade para selecao de k.",
		"embedding_dicts_required": [],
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

	parser = argparse.ArgumentParser(description="Pipeline GMM: treino + score (padrao) ou apenas score do painel_score.")
	parser.add_argument(
		"--score-only",
		action="store_true",
		help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only)
