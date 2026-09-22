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
from tqdm import tqdm

from config import (
	AUTO_TOKEN,
	EIF_CONTAMINATION,
	EIF_MAX_DEPTH,
	EIF_MAX_SAMPLES,
	EIF_N_ESTIMATORS,
	EIF_RANDOM_STATE,
	EIF_SCORE_BATCH_SIZE,
	EIF_THRESHOLD_STABILITY_ALERT,
	EIF_TRAINING_ROWS_CAP,
	FEATURE_ABS_CLIP,
	N_JOBS,
	OOV_TOKEN,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
# EIFTree/ExtendedIsolationForest/_c_factor sao re-exportados (analyze_contamination, artefatos e testes usam models._eif.*).
from models._eif_core import EIFTree, ExtendedIsolationForest, _c_factor, decision_function_batched
from paths import (
	DICT_ACCOUNT_IK_PATH,
	DICT_IQR_PATH,
	DICT_UNIT_IK_PATH,
	EIF_META_PATH,
	EIF_MODEL_PATH,
	EIF_OUTPUT_CSV_PATH,
	EIF_OUTPUT_PARQUET_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = EIF_MODEL_PATH
MODEL_META_PATH = EIF_META_PATH
OUTPUT_CSV_PATH = EIF_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = EIF_OUTPUT_PARQUET_PATH
SCORE_ONLY_SCHEMA_VERSION = 1
RETRAIN_HINT = "Reexecute o treino: python src/models/_eif.py"
EIF_N_JOBS = N_JOBS  # TODO(config): threads para a soma de caminhos por arvore no decision_function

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
EIF_FEATURE_COLUMNS = SCALAR_FEATURES + CATEGORY_FEATURES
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


def main(score_only: bool = False) -> None:
	"""Ponto de entrada: treino + score (padrao) ou apenas score com o artefato salvo."""
	if score_only:
		score_pipeline()
		return
	train_pipeline()


def train_pipeline() -> None:
	"""Treina EIF com train+test, calibra threshold e aplica no score."""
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

	with tqdm(total=total_steps, desc="Pipeline EIF", unit="etapa") as pbar:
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
		test_df = _prepare_reference_keys(test_df)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		training_meta["training_rows_fit"] = int(len(train_fit_df))
		del train_df
		del train_full
		_log_step(
			4,
			"preparar base de treino",
			step_start,
			f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		X_train, feature_names, embedding_sizes = _prepare_model_matrix(train_fit_df, account_dict, unit_dict)
		model = ExtendedIsolationForest(
			n_estimators=EIF_N_ESTIMATORS,
			max_samples=EIF_MAX_SAMPLES,
			max_depth=EIF_MAX_DEPTH,
			contamination=EIF_CONTAMINATION,
			random_state=EIF_RANDOM_STATE,
			n_jobs=EIF_N_JOBS,
		)
		model.fit(X_train)
		del train_fit_df
		train_scores_decision = decision_function_batched(model, X_train, EIF_SCORE_BATCH_SIZE)
		del X_train
		threshold_decision = float(np.quantile(train_scores_decision.astype(np.float64), q=float(EIF_CONTAMINATION)))
		threshold_degree = float(-threshold_decision)
		anomaly_rate_train = float((train_scores_decision < threshold_decision).mean())
		_log_step(
			5,
			"treinar eif",
			step_start,
			(
				f"max_samples_resolvido={model.max_samples_resolved}; "
				f"threshold_degree={threshold_degree:.6f}; "
				f"anomaly_rate_train={anomaly_rate_train:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		threshold_test_decision, n_test_calibrated, anomaly_rate_test = _calibrate_threshold_test(model, test_df, account_dict, unit_dict)
		del test_df
		threshold_test_calibrated_decision = float(threshold_test_decision)
		threshold_test_calibrated_degree = float(-threshold_test_decision)
		threshold_delta_abs = abs(threshold_degree - threshold_test_calibrated_degree)
		threshold_delta_rel = threshold_delta_abs / threshold_degree if abs(threshold_degree) > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(EIF_THRESHOLD_STABILITY_ALERT))
		_log_step(
			6,
			"calibrar threshold no painel_test",
			step_start,
			(
				f"threshold_test_calibrated_degree={threshold_test_calibrated_degree:.6f}; "
				f"n_test_calibrated={n_test_calibrated}; "
				f"anomaly_rate_test={anomaly_rate_test:.6f}; "
				f"threshold_delta_rel={threshold_delta_rel:.6f}; "
				f"threshold_stability_warning={threshold_stability_warning}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df = _predict_eif(
			model=model,
			score_df=score_df,
			account_dict=account_dict,
			unit_dict=unit_dict,
			threshold_degree=threshold_degree,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="eif",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_degree": threshold_degree,
				"threshold_decision": threshold_decision,
				"threshold_test_calibrated_decision": threshold_test_calibrated_decision,
				"threshold_test_calibrated_degree": threshold_test_calibrated_degree,
				"anomaly_rate_train": anomaly_rate_train,
				"anomaly_rate_test": anomaly_rate_test,
				"n_test_calibrated": n_test_calibrated,
				"contamination": float(EIF_CONTAMINATION),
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
				f"threshold_degree={threshold_degree:.6f}; "
				f"p95={all_stats['p95']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		anomaly_rows = int((result_df["atipico"] == 1).sum())
		# Filtra antes dos merges (left many_to_one nao altera a contagem de linhas).
		result_df = result_df.loc[result_df["atipico"] == 1].copy()
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			training_meta["global_avg"],
			training_meta["global_median"],
		)[OUTPUT_COLUMNS]
		_persist_model(
			model=model,
			feature_names=feature_names,
			embedding_sizes=embedding_sizes,
			embedding_meta=embedding_meta,
			training_meta=training_meta,
			threshold_degree=threshold_degree,
			threshold_decision=threshold_decision,
			threshold_test_calibrated_decision=threshold_test_calibrated_decision,
			threshold_test_calibrated_degree=threshold_test_calibrated_degree,
			threshold_delta_abs=threshold_delta_abs,
			threshold_delta_rel=threshold_delta_rel,
			threshold_stability_warning=threshold_stability_warning,
			anomaly_rate_train=anomaly_rate_train,
			anomaly_rate_test=anomaly_rate_test,
			n_test_calibrated=n_test_calibrated,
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
	"""Pontua apenas painel_score com o artefato treinado em model_artifacts/, sem treinar.

	Nao altera nenhum artefato: grava somente output/eif.csv|.parquet e logs.
	Threshold, media e mediana globais vem do artefato (nunca recalculados).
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

	with tqdm(total=total_steps, desc="Pipeline EIF (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		_check_score_only_files()
		meta = _load_score_meta()
		payload = _load_model_payload(MODEL_PATH)
		model = payload["model"]
		threshold_degree = float(payload.get("threshold_degree", meta["threshold_degree"]))
		_log_step(
			1,
			"carregar artefato",
			step_start,
			f"modelo={MODEL_PATH}; treinado_em={meta.get('created_at')}; threshold_degree={threshold_degree:.6f}",
		)
		pbar.update(1)

		step_start = datetime.now()
		score_df = _load_score_panel()
		_validate_required_columns(score_df, "painel_score")
		score_df = _prepare_reference_keys(score_df)
		_log_step(2, "carregar painel_score", step_start, f"score={len(score_df)}")
		pbar.update(1)

		step_start = datetime.now()
		account_dict = _load_embedding_dictionary(DICT_ACCOUNT_IK_PATH, "no_conta_5d")
		unit_dict = _load_embedding_dictionary(DICT_UNIT_IK_PATH, "area_depto")
		_validate_score_payload(payload, score_df, account_dict, unit_dict)
		_log_step(3, "validar compatibilidade do artefato", step_start, f"features={len(payload['feature_names'])}")
		pbar.update(1)

		step_start = datetime.now()
		result_df = _predict_eif(
			model=model,
			score_df=score_df,
			account_dict=account_dict,
			unit_dict=unit_dict,
			threshold_degree=threshold_degree,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="eif",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_degree": threshold_degree,
				"threshold_decision": float(-threshold_degree),
				"contamination": float(EIF_CONTAMINATION),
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
				f"threshold_degree={threshold_degree:.6f}; "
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
		)[OUTPUT_COLUMNS]
		_log_step(5, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_save_outputs(result_df)
		_log_step(6, "salvar saidas", step_start, f"parquet_registros={len(result_df)}")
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


def _check_score_only_files() -> None:
	for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH, DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")


def _load_score_panel() -> pd.DataFrame:
	if not SCORE_PATH.exists():
		raise FileNotFoundError(f"Arquivo nao encontrado: {SCORE_PATH}")
	return _read_panel(SCORE_PATH)


def _load_score_meta() -> dict[str, Any]:
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)
	schema_version = int(meta.get("score_only_schema_version", 0) or 0)
	if schema_version < SCORE_ONLY_SCHEMA_VERSION:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente). {RETRAIN_HINT}"
		)
	missing = [key for key in ("global_avg", "global_median", "threshold_degree") if meta.get(key) is None]
	if missing:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (chaves ausentes: {missing}). {RETRAIN_HINT}"
		)
	return meta


def _register_legacy_main_symbols() -> None:
	# Compatibilidade com payloads serializados quando as classes EIF estavam em __main__
	# (mesmo padrao de analyze_contamination._register_legacy_main_symbols).
	main_mod = sys.modules.get("__main__")
	if main_mod is None:
		return
	for name, symbol in (("EIFTree", EIFTree), ("ExtendedIsolationForest", ExtendedIsolationForest)):
		if not hasattr(main_mod, name):
			setattr(main_mod, name, symbol)


def _load_model_payload(path: Path) -> dict[str, Any]:
	try:
		payload = joblib.load(path)
	except AttributeError as exc:
		if "__main__" not in str(exc):
			raise
		_register_legacy_main_symbols()
		payload = joblib.load(path)
	if not isinstance(payload, dict) or "model" not in payload:
		raise ValueError(f"Payload invalido em {path}: esperado dict com chave 'model'. {RETRAIN_HINT}")
	return payload


def _validate_score_payload(
	payload: dict[str, Any],
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> None:
	_ = score_df
	embedding_sizes = {"no_conta_5d": int(account_dict["embedding_dim"]), "area_depto": int(unit_dict["embedding_dim"])}
	feature_names = _build_feature_names(embedding_sizes["no_conta_5d"], embedding_sizes["area_depto"])
	if list(payload.get("feature_names", [])) != feature_names:
		raise ValueError(
			"feature_names do artefato divergem das features geradas para painel_score "
			f"({len(payload.get('feature_names', []))} vs {len(feature_names)}). {RETRAIN_HINT}"
		)
	if dict(payload.get("embedding_sizes", {})) != embedding_sizes:
		raise ValueError(
			f"embedding_sizes do artefato {payload.get('embedding_sizes')} divergem dos dicionarios atuais {embedding_sizes}. {RETRAIN_HINT}"
		)
	if list(payload.get("scalar_features", [])) != list(SCALAR_FEATURES):
		raise ValueError(
			f"scalar_features do artefato {payload.get('scalar_features')} divergem de SCALAR_FEATURES {SCALAR_FEATURES}. {RETRAIN_HINT}"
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
	"""Equivalente vetorizado de aplicar _normalize_category a cada elemento (NaN/vazio -> AUTO ou OOV)."""
	fill = AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = series.astype("string").str.strip()
	mask = text.isna() | (text == "")
	return text.mask(mask, fill).astype(object)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = _normalize_category_series(df["area_depto"], fill_auto=True)
	if "mont_mi" not in df.columns and "mont_mi_w" not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
	df["mont_mi"] = pd.to_numeric(df[_reference_base_column(df)], errors="coerce")
	df["sign"] = np.where(df["mont_mi"].ge(0) & df["mont_mi"].notna(), "positive", "negative")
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
		"reference_base_column": _reference_base_column(train_full),
	}


def _downsample_training_frame(train_full: pd.DataFrame) -> pd.DataFrame:
	if EIF_TRAINING_ROWS_CAP <= 0 or len(train_full) <= EIF_TRAINING_ROWS_CAP:
		return train_full

	if "data_lancto" not in train_full.columns or "no_conta_5d" not in train_full.columns:
		return (
			train_full.sample(n=EIF_TRAINING_ROWS_CAP, random_state=EIF_RANDOM_STATE)
			.sort_index(kind="stable")
			.reset_index(drop=True)
		)

	positions = _stratified_sample_positions(train_full, int(EIF_TRAINING_ROWS_CAP), int(EIF_RANDOM_STATE))
	return train_full.iloc[positions].sort_index(kind="stable").reset_index(drop=True)


def _stratified_sample_positions(train_full: pd.DataFrame, target: int, random_state: int) -> np.ndarray:
	"""Posicoes amostradas por estrato (periodo|no_conta_1d), sem copiar o DataFrame.

	Reproduz exatamente a amostragem anterior: estratos em ordem de primeira aparicao, quota
	proporcional com distribuicao do resto por fracao/tamanho, e RandomState(random_state).choice
	por estrato (o mesmo que DataFrame.sample(n, random_state) sobre o grupo).
	"""
	dates = pd.to_datetime(train_full["data_lancto"], errors="coerce")
	period_ym = dates.dt.to_period("M").astype(str)
	no_conta_1d = train_full["no_conta_5d"].astype(str).str[0]
	stratum = (period_ym.fillna("unknown") + "|" + no_conta_1d.fillna("?")).to_numpy(dtype=object)
	total_rows = int(stratum.size)
	if total_rows == 0:
		return np.empty((0,), dtype=np.int64)

	codes, uniques = pd.factorize(stratum, sort=False)
	n_strata = int(len(uniques))
	counts = np.bincount(codes, minlength=n_strata).astype(np.int64)

	by_stratum = pd.DataFrame({"code": np.arange(n_strata, dtype=np.int64), "n": counts})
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

	quota_by_code = np.zeros((n_strata,), dtype=np.int64)
	quota_by_code[by_stratum["code"].to_numpy(dtype=np.int64)] = by_stratum["quota"].to_numpy(dtype=np.int64)

	order = np.argsort(codes, kind="stable")
	ends = np.cumsum(counts)
	starts = ends - counts
	parts: list[np.ndarray] = []
	for code in range(n_strata):
		pos = order[starts[code]:ends[code]]
		n_take = int(quota_by_code[code])
		if n_take <= 0:
			continue
		if n_take >= pos.size:
			parts.append(pos)
		else:
			chosen = np.random.RandomState(random_state).choice(pos.size, size=n_take, replace=False)
			parts.append(pos[chosen])

	sampled = np.concatenate(parts) if parts else np.empty((0,), dtype=np.int64)
	if sampled.size > target:
		chosen = np.random.RandomState(random_state).choice(sampled.size, size=target, replace=False)
		sampled = sampled[chosen]
	return sampled.astype(np.int64, copy=False)


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _build_embedding_lookup(category_to_vector: dict[str, list[float]], embedding_dim: int) -> tuple[pd.Index, np.ndarray]:
	"""Tokens (pd.Index) e matriz (n_cat, dim) float32 para lookup vetorizado por get_indexer."""
	if OOV_TOKEN not in category_to_vector:
		raise KeyError(f"Token obrigatorio '{OOV_TOKEN}' ausente no dicionario de embeddings.")
	tokens = pd.Index([str(token) for token in category_to_vector.keys()], dtype=object)
	if not tokens.is_unique:
		raise ValueError("Tokens duplicados no dicionario de embeddings.")
	matrix = np.asarray([category_to_vector[token] for token in tokens], dtype=np.float32)
	if matrix.ndim != 2 or matrix.shape[1] != int(embedding_dim):
		found = matrix.shape[1] if matrix.ndim == 2 else "irregular"
		raise ValueError(f"Dimensao de embedding invalida: esperado {embedding_dim}, recebido {found}")
	return tokens, matrix


def _embedding_lookup(embedding: dict[str, Any]) -> tuple[pd.Index, np.ndarray]:
	if "tokens" in embedding and "matrix" in embedding:
		return embedding["tokens"], embedding["matrix"]
	return _build_embedding_lookup(embedding["category_to_vector"], int(embedding["embedding_dim"]))


def _extract_embedding_matrix(
	series: pd.Series,
	tokens: pd.Index,
	matrix: np.ndarray,
	fill_auto: bool,
	normalize: bool = True,
) -> np.ndarray:
	"""Linhas de `matrix` para cada categoria da serie; categoria desconhecida -> vetor OOV.

	Com normalize=False a serie deve vir de _prepare_reference_keys (ja normalizada); nesse caso
	apenas valores nulos recebem o token de preenchimento (AUTO se fill_auto, senao OOV).
	"""
	oov_idx = int(tokens.get_loc(OOV_TOKEN))
	fallback_token = AUTO_TOKEN if fill_auto else OOV_TOKEN
	fallback_idx = int(tokens.get_loc(fallback_token)) if fallback_token in tokens else oov_idx
	if normalize:
		values = _normalize_category_series(series, fill_auto).to_numpy(dtype=object)
		idx = tokens.get_indexer(values)
	else:
		values = series.to_numpy(dtype=object)
		idx = tokens.get_indexer(values)
		idx = np.where(pd.isna(values), fallback_idx, idx)
	idx = np.where(idx < 0, oov_idx, idx)
	return matrix[idx]


def _build_feature_names(account_dim: int, unit_dim: int) -> list[str]:
	feature_names = list(SCALAR_FEATURES)
	feature_names.extend([f"no_conta_5d_emb_{idx}" for idx in range(int(account_dim))])
	feature_names.extend([f"area_depto_emb_{idx}" for idx in range(int(unit_dim))])
	return feature_names


def _prepare_model_matrix(
	df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, int]]:
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	base = np.column_stack(
		[
			_to_float32_feature(df[mont_z_col], fill_value=0.0),
			_to_float32_feature(df["tipo_doc_hot"], fill_value=0.0),
			_to_float32_feature(df["sin_data"], fill_value=0.0),
			_to_float32_feature(df["cos_data"], fill_value=0.0),
			_to_float32_feature(df["dias_ultimo"], fill_value=-1.0),
			_to_float32_feature(df["e_primeiro"], fill_value=0.0),
			_to_float32_feature(df["log1p_var_median_3m"], fill_value=0.0),
		]
	)

	account_dim = int(account_dict["embedding_dim"])
	unit_dim = int(unit_dict["embedding_dim"])
	account_tokens, account_matrix = _embedding_lookup(account_dict)
	unit_tokens, unit_matrix = _embedding_lookup(unit_dict)
	account_embeddings = _extract_embedding_matrix(df["no_conta_5d"], account_tokens, account_matrix, fill_auto=False)
	# area_depto ja vem normalizada de _prepare_reference_keys: nao normaliza duas vezes.
	unit_embeddings = _extract_embedding_matrix(df["area_depto"], unit_tokens, unit_matrix, fill_auto=True, normalize=False)

	matrix = np.concatenate([base, account_embeddings, unit_embeddings], axis=1).astype(np.float32, copy=False)
	np.nan_to_num(matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)

	feature_names = _build_feature_names(account_dim, unit_dim)
	embedding_sizes = {"no_conta_5d": account_dim, "area_depto": unit_dim}
	return matrix, feature_names, embedding_sizes


def _predict_eif(
	*,
	model: ExtendedIsolationForest,
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	threshold_degree: float,
) -> pd.DataFrame:
	"""Pontua score_df in place (colunas atipico/atipico_degree) e devolve o mesmo DataFrame."""
	n_rows = int(len(score_df))
	X_score, _, _ = _prepare_model_matrix(score_df, account_dict, unit_dict)
	predictions = np.empty(n_rows, dtype=np.int8)
	degrees = np.empty(n_rows, dtype=np.float32)
	threshold = float(threshold_degree)
	for start in tqdm(range(0, n_rows, EIF_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
		stop = min(start + EIF_SCORE_BATCH_SIZE, n_rows)
		degree64 = -model.decision_function(X_score[start:stop]).astype(np.float64)
		# Comparacao em float64 antes do cast para float32 da saida.
		predictions[start:stop] = (degree64 > threshold).astype(np.int8)
		degrees[start:stop] = degree64.astype(np.float32)
	del X_score
	score_df["atipico"] = predictions
	score_df["atipico_degree"] = degrees
	return score_df


def _calibrate_threshold_test(
	model: ExtendedIsolationForest,
	test_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> tuple[float, int, float]:
	if len(test_df) == 0:
		return 0.0, 0, 0.0
	X_test, _, _ = _prepare_model_matrix(test_df, account_dict, unit_dict)
	scores = np.asarray(decision_function_batched(model, X_test, EIF_SCORE_BATCH_SIZE), dtype=np.float64)
	del X_test
	scores = scores[np.isfinite(scores)]
	n_test_calibrated = int(len(scores))
	if n_test_calibrated == 0:
		return 0.0, 0, 0.0
	threshold_test_decision = float(np.quantile(scores, q=float(EIF_CONTAMINATION)))
	anomaly_rate_test = float((scores < threshold_test_decision).mean())
	return threshold_test_decision, n_test_calibrated, anomaly_rate_test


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

	tokens, matrix = _build_embedding_lookup(category_to_vector, embedding_dim)
	return {
		"field": field_name,
		"embedding_dim": embedding_dim,
		"total_categories": len(category_to_vector),
		"category_to_vector": category_to_vector,
		"tokens": tokens,
		"matrix": matrix,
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


def _reference_base_column(df: pd.DataFrame) -> str:
	# Mesma coluna que _prepare_reference_keys usa para mont_mi/sign: fallback global na escala da saida.
	return "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"


def _build_global_reference_stats(train_full: pd.DataFrame) -> tuple[float, float]:
	base_col = _reference_base_column(train_full)
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _require_finite(name: str, value: float) -> float:
	out = float(value)
	if not np.isfinite(out):
		raise ValueError(f"Valor nao finito para '{name}' ({value!r}); artefato nao persistido.")
	return out


def _persist_model(
	*,
	model: ExtendedIsolationForest,
	feature_names: list[str],
	embedding_sizes: dict[str, int],
	embedding_meta: dict[str, int],
	training_meta: dict[str, Any],
	threshold_degree: float,
	threshold_decision: float,
	threshold_test_calibrated_decision: float,
	threshold_test_calibrated_degree: float,
	threshold_delta_abs: float,
	threshold_delta_rel: float,
	threshold_stability_warning: bool,
	anomaly_rate_train: float,
	anomaly_rate_test: float,
	n_test_calibrated: int,
	score_rows: int,
	anomaly_rows: int,
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
) -> None:
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	threshold_degree = _require_finite("threshold_degree", threshold_degree)
	threshold_decision = _require_finite("threshold_decision", threshold_decision)
	threshold_test_calibrated_decision = _require_finite("threshold_test_calibrated_decision", threshold_test_calibrated_decision)
	threshold_test_calibrated_degree = _require_finite("threshold_test_calibrated_degree", threshold_test_calibrated_degree)
	threshold_delta_abs = _require_finite("threshold_delta_abs", threshold_delta_abs)
	threshold_delta_rel = _require_finite("threshold_delta_rel", threshold_delta_rel)
	anomaly_rate_train = _require_finite("anomaly_rate_train", anomaly_rate_train)
	anomaly_rate_test = _require_finite("anomaly_rate_test", anomaly_rate_test)
	global_avg = _require_finite("global_avg", training_meta["global_avg"])
	global_median = _require_finite("global_median", training_meta["global_median"])
	reference_base_column = str(training_meta["reference_base_column"])
	payload = {
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"model": model,
		"threshold_degree": float(threshold_degree),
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
	joblib.dump(payload, MODEL_PATH, compress="lz4")  # type: ignore[arg-type]

	meta = {
		"model_type": "EIF",
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"implementation": "EIFTree/ExtendedIsolationForest em models._eif_core (Python/NumPy puro, sem pacote eif externo)",
		"algorithm_reference": (
			"Variante de Extended Isolation Forest (Hariri, Kind e Brunner, 2019): normal gaussiana normalizada por no "
			"e intercepto uniforme em [min, max] da projecao dos pontos do no; c(n) de Liu, Ting e Zhou (2008) com c(2) = 1"
		),
		"created_at": datetime.now().isoformat(timespec="seconds"),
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
			"n_estimators": EIF_N_ESTIMATORS,
			"max_samples": EIF_MAX_SAMPLES,
			"max_depth": EIF_MAX_DEPTH,
			"contamination": EIF_CONTAMINATION,
			"score_batch_size": EIF_SCORE_BATCH_SIZE,
			"training_rows_cap": EIF_TRAINING_ROWS_CAP,
			"random_state": EIF_RANDOM_STATE,
			"n_jobs": EIF_N_JOBS,
			"max_samples_resolved": model.max_samples_resolved,
		},
		"configured_features": EIF_FEATURE_COLUMNS,
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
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
		"threshold_degree": float(threshold_degree),
		"threshold_decision": float(threshold_decision),
		"threshold_test_calibrated_decision": float(threshold_test_calibrated_decision),
		"threshold_test_calibrated_degree": float(threshold_test_calibrated_degree),
		"threshold_delta_abs": float(threshold_delta_abs),
		"threshold_delta_rel": float(threshold_delta_rel),
		"threshold_stability_warning": bool(threshold_stability_warning),
		"anomaly_rate_train": float(anomaly_rate_train),
		"anomaly_rate_test": float(anomaly_rate_test),
		"n_test_calibrated": int(n_test_calibrated),
		"training_rows": int(training_meta["training_rows_total"]),
		"training_rows_fit": int(training_meta["training_rows_fit"]),
		"training_period": {
			"start": training_meta.get("training_period_start"),
			"end": training_meta.get("training_period_end"),
		},
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": reference_base_column,
		"score_rows": int(score_rows),
		"anomaly_rows": int(anomaly_rows),
		"drift_stats_all": drift_stats_all,
		"drift_stats_anomalies": drift_stats_anomalies,
		"score_definition": "atipico_degree = -decision_function(x); maior = mais anomalo",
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


_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})


def _format_brl_series(series: pd.Series) -> pd.Series:
	"""Equivalente vetorizado de series.apply(_format_brl_number)."""
	values = pd.to_numeric(series, errors="coerce").astype(np.float64)
	formatted = values.map("{:,.2f}".format, na_action="ignore").str.translate(_BRL_TRANSLATION)
	return formatted.fillna("").astype(object)


def _format_brl_number(value: Any) -> str:
	if pd.isna(value):
		return ""
	num = float(value)
	us = f"{num:,.2f}"
	return us.replace(",", "_").replace(".", ",").replace("_", ".")


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Extended Isolation Forest: treino + score (padrao) ou apenas score com --score-only.")
	parser.add_argument(
		"--score-only",
		action="store_true",
		help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only)
