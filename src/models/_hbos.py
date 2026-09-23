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
	FEATURE_ABS_CLIP,
	HBOS_CONTAMINATION,
	HBOS_MAX_BINS,
	HBOS_MIN_BINS,
	HBOS_RANDOM_STATE,
	HBOS_SCORE_BATCH_SIZE,
	HBOS_TRAINING_ROWS_CAP,
	HBOS_ZERO_VARIANCE_EPSILON,
	HOLDOUT_DIAGNOSTICS,
	TEST_HOLDOUT_MONTHS,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from models._scoring_core import HBOSVectorized
from paths import (
	DICT_IQR_PATH,
	HBOS_META_PATH,
	HBOS_MODEL_PATH,
	HBOS_OUTPUT_CSV_PATH,
	HBOS_OUTPUT_PARQUET_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)

try:
	import pyod
except ImportError as exc:
	raise ImportError(
		"Dependencia ausente: pyod. Instale com 'pip install pyod' para executar o HBOS."
	) from exc


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = HBOS_MODEL_PATH
MODEL_META_PATH = HBOS_META_PATH
OUTPUT_CSV_PATH = HBOS_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = HBOS_OUTPUT_PARQUET_PATH

SCORE_ONLY_SCHEMA_VERSION = 1
IMPLEMENTATION_NOTE = "HBOSVectorized (pyod HBOS com decision_function vetorizada)"
BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})
# TODO(config): mover para config.py como HBOS_THRESHOLD_STABILITY_ALERT.
HBOS_THRESHOLD_STABILITY_ALERT = 0.10
HOLDOUT_METHOD_NOTE = "modelo auxiliar ajustado so no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses"

HBOS_FEATURE_COLUMNS = [
	"mont_mi_z",
	"log1p_var_median_3m",
	"dias_ultimo",
	"tipo_doc_hot",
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

FEATURE_EXCLUSION_RATIONALE = {
	"sin_data": "distribuicao uniforme - risco de FP sazonal",
	"cos_data": "distribuicao uniforme - risco de FP sazonal",
	"e_primeiro": "raridade estrutural - nao indicativa de anomalia",
}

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
			"dias_ultimo",
			"log1p_var_median_3m",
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

	with tqdm(total=total_steps, desc="Pipeline HBOS", unit="etapa") as pbar:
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
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		# painel_train isolado so e mantido quando o modelo auxiliar dos diagnosticos fora da amostra sera ajustado
		holdout_train_df = train_df if HOLDOUT_DIAGNOSTICS else None
		del train_df
		train_full = _prepare_reference_keys(train_full)
		score_df = _prepare_reference_keys(score_df)
		score_rows = int(len(score_df))
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		del train_full
		_log_step(3, "preparar base de treino", step_start, f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}")
		pbar.update(1)

		step_start = datetime.now()
		X_train_all, feature_names = _prepare_scalar_matrix(train_fit_df, selected_features=HBOS_FEATURE_COLUMNS)
		train_rows_fit = int(len(train_fit_df))
		del train_fit_df
		(
			X_train,
			active_features,
			excluded_features,
			active_mask,
			feature_variances,
		) = _select_active_features(X_train_all, feature_names)
		del X_train_all
		if X_train.shape[1] == 0:
			raise ValueError("Nenhuma feature ativa restante para o HBOS apos excluir colunas com variancia zero.")
		_log_step(
			4,
			"montar matriz de treino",
			step_start,
			(
				f"features_total={len(feature_names)}; features_ativas={len(active_features)}; "
				f"features_excluidas={len(excluded_features)}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		model, bins_strategy_applied, pyod_version = _fit_hbos(X_train)
		del X_train
		threshold_train_model = float(getattr(model, "threshold_", 0.0))
		n_bins_effective = _extract_bin_counts(model, active_features)
		bins_out_of_range_warning = {
			feat: int(n_bins)
			for feat, n_bins in n_bins_effective.items()
			if int(n_bins) < int(HBOS_MIN_BINS) or int(n_bins) > int(HBOS_MAX_BINS)
		}
		if bins_out_of_range_warning:
			logger.warning(
				json.dumps(
					{
						"level": "WARNING",
						"arquivo": Path(__file__).name,
						"etapa": f"5/{total_steps} - treinar hbos",
						"evento": "hbos_bins_out_of_range",
						"min_bins": int(HBOS_MIN_BINS),
						"max_bins": int(HBOS_MAX_BINS),
						"bins_out_of_range": bins_out_of_range_warning,
					},
					ensure_ascii=False,
				)
			)
		_log_step(
			5,
			"treinar hbos",
			step_start,
			(
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"features_ativas={len(active_features)}; "
				f"features_excluidas={len(excluded_features)}; "
				f"bins_out_of_range={len(bins_out_of_range_warning)}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		if holdout_train_df is not None:
			holdout = _compute_holdout_diagnostics(holdout_train_df, test_df)
		else:
			holdout = _build_holdout_diagnostics(enabled=False)
		del holdout_train_df, test_df
		_log_step(6, "diagnosticos fora da amostra (modelo auxiliar)", step_start, _format_holdout_log(holdout))
		pbar.update(1)

		step_start = datetime.now()
		result_df, threshold_train_model = _predict_hbos(model, score_df, active_features)
		del score_df
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		anomaly_rows = int((result_df["atipico"] == 1).sum())
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="hbos",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_train_model": threshold_train_model,
				"holdout_diagnostics_enabled": holdout["enabled"],
				"threshold_train_only": holdout["threshold_train_only"],
				"threshold_test_calibrated": holdout["threshold_test_calibrated"],
				"anomaly_rate_test": holdout["anomaly_rate_test"],
				"threshold_delta_abs": holdout["threshold_delta_abs"],
				"threshold_delta_rel": holdout["threshold_delta_rel"],
				"threshold_stability_warning": holdout["threshold_stability_warning"],
				"contamination": float(HBOS_CONTAMINATION),
				"score_rows": int(len(result_df)),
				"anomaly_rows": anomaly_rows,
				"feature_count_total": len(feature_names),
				"feature_count_active": len(active_features),
				"feature_count_excluded": len(excluded_features),
			},
		)
		_log_step(
			7,
			"pontuar score",
			step_start,
			(
				f"atipicos={anomaly_rows}; "
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
				f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df = _enrich_anomalies(result_df, training_meta["global_avg"], training_meta["global_median"])
		_log_step(8, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_persist_model(
			model=model,
			feature_names=feature_names,
			active_features=active_features,
			excluded_features=excluded_features,
			active_mask=active_mask,
			feature_variances=feature_variances,
			training_meta=training_meta,
			threshold_train_model=threshold_train_model,
			holdout=holdout,
			score_rows=score_rows,
			anomaly_rows=anomaly_rows,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
			train_rows_after_downsampling=train_rows_fit,
			n_bins_effective=n_bins_effective,
			bins_out_of_range_warning=bins_out_of_range_warning,
			bins_strategy_requested="auto",
			bins_strategy_applied=bins_strategy_applied,
			pyod_version=pyod_version,
		)
		_log_step(9, "persistir modelo e metadados", step_start, f"modelo={MODEL_PATH.name}; meta={MODEL_META_PATH.name}")
		pbar.update(1)

		step_start = datetime.now()
		_save_outputs(result_df)
		_log_step(10, "persistir saidas", step_start, f"parquet_registros={len(result_df)}")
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

	with tqdm(total=total_steps, desc="Pipeline HBOS (score-only)", unit="etapa") as pbar:
		step_start = datetime.now()
		meta, payload = _load_score_artifacts()
		model = payload["model"]
		feature_names = list(payload["feature_names"])
		active_features = list(payload["active_features"])
		excluded_features = list(payload.get("excluded_features", []))
		threshold_degree = float(payload["threshold_degree"])
		model.threshold_ = threshold_degree
		_log_step(
			1,
			"carregar artefato",
			step_start,
			(
				f"modelo={MODEL_PATH.name}; treinado_em={meta.get('created_at')}; "
				f"features_ativas={len(active_features)}; threshold_degree={threshold_degree:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		score_df = _load_score_panel()
		_validate_required_columns(score_df, "painel_score")
		score_df = _prepare_reference_keys(score_df)
		score_rows = int(len(score_df))
		_log_step(2, "carregar painel_score", step_start, f"score={score_rows}")
		pbar.update(1)

		step_start = datetime.now()
		result_df, threshold_train_model = _predict_hbos(model, score_df, active_features)
		del score_df
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		anomaly_rows = int((result_df["atipico"] == 1).sum())
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="hbos",
			stage="score_only",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_train_model": threshold_train_model,
				"threshold_degree": threshold_train_model,
				"contamination": float(meta.get("parameters", {}).get("contamination", HBOS_CONTAMINATION)),
				"score_rows": score_rows,
				"anomaly_rows": anomaly_rows,
				"feature_count_total": len(feature_names),
				"feature_count_active": len(active_features),
				"feature_count_excluded": len(excluded_features),
				"model_created_at": meta.get("created_at"),
			},
		)
		_log_step(
			3,
			"pontuar score",
			step_start,
			(
				f"atipicos={anomaly_rows}; "
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
				f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df = _enrich_anomalies(result_df, float(meta["global_avg"]), float(meta["global_median"]))
		_log_step(4, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_save_outputs(result_df)
		_log_step(5, "persistir saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")
	print(f"Modo: score-only (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def _load_score_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
	for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta = json.load(fp)
	schema_version = int(meta.get("score_only_schema_version", 0) or 0)
	required_meta = ["global_avg", "global_median", "threshold_degree"]
	if schema_version < SCORE_ONLY_SCHEMA_VERSION or any(meta.get(key) is None for key in required_meta):
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente). "
			"Reexecute o treino: python src/models/_hbos.py"
		)

	payload = joblib.load(MODEL_PATH)
	if not isinstance(payload, dict) or "model" not in payload:
		raise ValueError(f"Artefato {MODEL_PATH} invalido (payload sem 'model'). Reexecute o treino: python src/models/_hbos.py")
	if not hasattr(payload["model"], "decision_function"):
		raise ValueError(f"Artefato {MODEL_PATH} com modelo sem decision_function. Reexecute o treino: python src/models/_hbos.py")
	expected_features = list(HBOS_FEATURE_COLUMNS)
	if list(payload.get("feature_names", [])) != expected_features:
		raise ValueError(
			f"feature_names do artefato {MODEL_PATH} divergem das features configuradas para o HBOS "
			f"(artefato={payload.get('feature_names')}; esperado={expected_features}). "
			"Reexecute o treino: python src/models/_hbos.py"
		)
	active_features = list(payload.get("active_features", []))
	if not active_features or any(feature not in expected_features for feature in active_features):
		raise ValueError(
			f"active_features do artefato {MODEL_PATH} invalidas ({active_features}). "
			"Reexecute o treino: python src/models/_hbos.py"
		)
	if payload.get("threshold_degree") is None:
		payload["threshold_degree"] = float(meta["threshold_degree"])
	return meta, payload


def _load_score_panel() -> pd.DataFrame:
	if not SCORE_PATH.exists():
		raise FileNotFoundError(f"Arquivo nao encontrado: {SCORE_PATH}")
	return _read_panel(SCORE_PATH)


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

	train_df = _read_panel(TRAIN_PATH)
	test_df = _read_panel(TEST_PATH)
	score_df = _read_panel(SCORE_PATH)
	return train_df, test_df, score_df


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
		"dias_ultimo",
		"log1p_var_median_3m",
	]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")

	if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")
	if "mont_mi" not in df.columns and "mont_mi_w" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi' ou 'mont_mi_w'")


def _resolve_reference_base_column(df: pd.DataFrame) -> str:
	# mesma regra de _prepare_reference_keys para mont_mi/sign
	return "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	work = df.copy()
	work["no_conta_5d"] = work["no_conta_5d"].astype(str)
	work["no_conta_1d"] = work["no_conta_5d"].str[0]
	work["area_depto"] = work["area_depto"].fillna("AUTO").astype(str).str.strip().replace("", "AUTO")
	base_col = _resolve_reference_base_column(work)
	if base_col not in work.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
	work["mont_mi"] = pd.to_numeric(work[base_col], errors="coerce")
	work["sign"] = np.where(work["mont_mi"].ge(0) & work["mont_mi"].notna(), "positive", "negative")
	return work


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
		"reference_base_column": _resolve_reference_base_column(train_full),
	}


def _downsample_training_frame(train_full: pd.DataFrame) -> pd.DataFrame:
	# Amostragem estratificada proporcional por periodo (YYYY-MM) e no_conta_1d, sem copiar o frame:
	# mesmas linhas da implementacao original (mesmo random_state e mesma ordem de estratos).
	if HBOS_TRAINING_ROWS_CAP <= 0 or len(train_full) <= HBOS_TRAINING_ROWS_CAP:
		return train_full

	if "data_lancto" not in train_full.columns or "no_conta_5d" not in train_full.columns:
		return (
			train_full.sample(n=HBOS_TRAINING_ROWS_CAP, random_state=HBOS_RANDOM_STATE)
			.sort_index(kind="stable")
			.reset_index(drop=True)
		)

	total_rows = len(train_full)
	if total_rows == 0:
		return train_full

	period_ym = pd.to_datetime(train_full["data_lancto"], errors="coerce").dt.to_period("M").astype(str)
	no_conta_1d = train_full["no_conta_5d"].astype(str).str[0]
	stratum = (period_ym.fillna("unknown") + "|" + no_conta_1d.fillna("?")).rename("stratum")

	grouped = train_full.groupby(stratum, sort=False)
	by_stratum = grouped.size().reset_index(name="n")
	stratum_order = by_stratum["stratum"].astype(str).tolist()
	target = int(HBOS_TRAINING_ROWS_CAP)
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
		for idx in range(len(quota_arr)):
			if remainder <= 0:
				break
			if quota_arr[idx] < n_arr[idx]:
				quota_arr[idx] += 1
				remainder -= 1
		by_stratum["quota"] = quota_arr

	quota_map = dict(
		zip(
			by_stratum["stratum"].astype(str).tolist(),
			by_stratum["quota"].to_numpy(dtype=np.int64, copy=False).tolist(),
		)
	)
	group_positions = grouped.indices
	parts: list[pd.DataFrame] = []
	for key in stratum_order:
		n_take = quota_map.get(key, 0)
		if n_take <= 0:
			continue
		positions = group_positions[key]
		grp = train_full.iloc[positions]
		if n_take >= len(grp):
			parts.append(grp)
		else:
			parts.append(grp.sample(n=n_take, random_state=HBOS_RANDOM_STATE))

	sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else train_full.iloc[0:0]
	if len(sampled) > target:
		sampled = sampled.sample(n=target, random_state=HBOS_RANDOM_STATE)
	return sampled.sort_index(kind="stable").reset_index(drop=True)


def _resolve_feature_series(df: pd.DataFrame, feature_name: str) -> pd.Series:
	if feature_name == "mont_mi_z":
		source_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	else:
		source_col = feature_name
	if source_col not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente para o HBOS: {source_col}")
	return df[source_col]


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=True)
	np.nan_to_num(values, copy=False, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _prepare_scalar_matrix(df: pd.DataFrame, selected_features: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
	feature_names = list(selected_features) if selected_features is not None else list(HBOS_FEATURE_COLUMNS)
	columns: list[np.ndarray] = []
	for feature_name in feature_names:
		series = _resolve_feature_series(df, feature_name)
		columns.append(_to_float32_feature(series, fill_value=float(FEATURE_FILL_VALUES.get(feature_name, 0.0))))

	if not columns:
		return np.empty((len(df), 0), dtype=np.float32), feature_names

	matrix = np.column_stack(columns).astype(np.float32, copy=False)
	np.nan_to_num(matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	return matrix, feature_names


def _select_active_features(
	matrix: np.ndarray,
	feature_names: list[str],
	variance_epsilon: float = HBOS_ZERO_VARIANCE_EPSILON,
) -> tuple[np.ndarray, list[str], list[str], list[bool], dict[str, float]]:
	if matrix.ndim != 2:
		raise ValueError("A matriz de features do HBOS deve ser bidimensional.")
	if matrix.shape[1] != len(feature_names):
		raise ValueError("Quantidade de colunas da matriz divergente da lista de feature_names.")

	if matrix.shape[1] == 0:
		return matrix, [], [], [], {}

	variances = np.nanvar(matrix.astype(np.float64, copy=False), axis=0)
	active_mask_arr = np.isfinite(variances) & (variances > float(variance_epsilon))
	active_mask = active_mask_arr.astype(bool).tolist()
	active_features = [feature for feature, keep in zip(feature_names, active_mask) if keep]
	excluded_features = [feature for feature, keep in zip(feature_names, active_mask) if not keep]
	feature_variances = {feature: float(var) for feature, var in zip(feature_names, variances.tolist())}
	filtered = matrix[:, active_mask_arr].astype(np.float32, copy=False)
	return filtered, active_features, excluded_features, active_mask, feature_variances


def _fit_hbos(X_train: np.ndarray) -> tuple[Any, str, str]:
	pyod_version = str(getattr(pyod, "__version__", "unknown"))
	bins_strategy_applied = "auto"
	model = HBOSVectorized(contamination=HBOS_CONTAMINATION, n_bins="auto")  # type: ignore[arg-type]
	model.fit(X_train)
	return model, bins_strategy_applied, pyod_version


def _predict_hbos(model: Any, score_df: pd.DataFrame, active_features: list[str]) -> tuple[pd.DataFrame, float]:
	# Matriz montada uma vez e fatiada por lote; colunas atribuidas in place (sem copia do painel).
	n_rows = len(score_df)
	X_score, _ = _prepare_scalar_matrix(score_df, selected_features=active_features)
	threshold_train_model = float(getattr(model, "threshold_", 0.0))
	degree = np.empty(n_rows, dtype=np.float64)

	for start in tqdm(range(0, n_rows, HBOS_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
		stop = min(start + HBOS_SCORE_BATCH_SIZE, n_rows)
		degree[start:stop] = np.asarray(model.decision_function(X_score[start:stop]), dtype=np.float64)

	# comparacao em float64 antes do cast da saida para float32
	score_df["atipico"] = (degree > threshold_train_model).astype(np.int8)
	score_df["atipico_degree"] = degree.astype(np.float32)
	return score_df, threshold_train_model


def _extract_bin_counts(model: Any, active_features: list[str]) -> dict[str, int]:
	# hist_ e lista de arrays (n_bins="auto") ou array 2-D (n_bins, n_features) (n_bins inteiro).
	hist = getattr(model, "hist_", None)
	if hist is None:
		return {}

	bins_effective: dict[str, int] = {}
	if isinstance(hist, np.ndarray) and hist.ndim == 2:
		for idx, feature in enumerate(active_features):
			if idx >= hist.shape[1]:
				break
			bins_effective[feature] = int(hist.shape[0])
		return bins_effective

	for idx, feature in enumerate(active_features):
		if idx >= len(hist):
			break
		arr = np.asarray(hist[idx])
		bins_effective[feature] = int(arr.size)
	return bins_effective


def _finite_or_none(value: Any) -> float | None:
	if value is None:
		return None
	value = float(value)
	return value if np.isfinite(value) else None


def _build_holdout_diagnostics(
	*,
	enabled: bool,
	threshold_train_only: float | None = None,
	threshold_test_calibrated: float | None = None,
	anomaly_rate_test: float | None = None,
	n_test: int | None = None,
) -> dict[str, Any]:
	"""Bloco holdout_diagnostics do meta. Campos ausentes/nao finitos viram None (JSON null)."""
	threshold_train_only = _finite_or_none(threshold_train_only)
	threshold_test_calibrated = _finite_or_none(threshold_test_calibrated)
	anomaly_rate_test = _finite_or_none(anomaly_rate_test)
	threshold_delta_abs: float | None = None
	threshold_delta_rel: float | None = None
	threshold_stability_warning: bool | None = None
	if threshold_train_only is not None and threshold_test_calibrated is not None:
		threshold_delta_abs = abs(threshold_train_only - threshold_test_calibrated)
		denominator = abs(threshold_train_only)
		threshold_delta_rel = threshold_delta_abs / denominator if denominator > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(HBOS_THRESHOLD_STABILITY_ALERT))
	return {
		"enabled": bool(enabled),
		"method": HOLDOUT_METHOD_NOTE,
		"holdout_months": int(TEST_HOLDOUT_MONTHS),
		"threshold_train_only": threshold_train_only,
		"threshold_test_calibrated": threshold_test_calibrated,
		"anomaly_rate_test": anomaly_rate_test,
		"contamination": float(HBOS_CONTAMINATION),
		"threshold_delta_abs": threshold_delta_abs,
		"threshold_delta_rel": threshold_delta_rel,
		"threshold_stability_warning": threshold_stability_warning,
		"n_test": None if n_test is None else int(n_test),
	}


def _score_holdout_test(model: Any, test_df: pd.DataFrame, active_features: list[str]) -> tuple[float | None, float | None]:
	"""Graus do painel_test pelo modelo auxiliar (mesma funcao de score do modelo final).

	Retorna (threshold_test_calibrated, anomaly_rate_test): quantil (1 - contamination) dos graus finitos e
	fracao do painel_test com grau > threshold do auxiliar (NaN nunca conta como atipico).
	"""
	if len(test_df) == 0:
		return None, None
	# copia rasa: as colunas atipico/atipico_degree nao vazam para o painel_test do chamador
	scored, _ = _predict_hbos(model, test_df.copy(deep=False), active_features)
	anomaly_rate_test = float(np.mean(scored["atipico"].to_numpy(dtype=np.float64, copy=False)))
	degree = scored["atipico_degree"].to_numpy(dtype=np.float64, copy=False)
	degree = degree[np.isfinite(degree)]
	if degree.size == 0:
		return None, anomaly_rate_test
	quantile = min(max(1.0 - float(HBOS_CONTAMINATION), 0.0), 1.0)
	return float(np.quantile(degree, q=quantile)), anomaly_rate_test


def _compute_holdout_diagnostics(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
	"""Ajusta um HBOS auxiliar SO no painel_train (mesmo preparo, cap, bins e selecao de features do modelo final)
	e mede no painel_test (ultimos TEST_HOLDOUT_MONTHS meses) a estabilidade do threshold e a taxa de alertas
	fora da amostra. O auxiliar e descartado; o modelo final e o threshold de decisao nao mudam.
	"""
	n_test = int(len(test_df))
	train_prepared = _prepare_reference_keys(train_df)
	train_fit_df = _downsample_training_frame(train_prepared)
	del train_prepared
	X_all, feature_names = _prepare_scalar_matrix(train_fit_df, selected_features=HBOS_FEATURE_COLUMNS)
	del train_fit_df
	X_aux, aux_active_features, _, _, _ = _select_active_features(X_all, feature_names)
	del X_all
	if X_aux.shape[0] == 0 or X_aux.shape[1] == 0:
		return _build_holdout_diagnostics(enabled=True, n_test=n_test)
	aux_model, _, _ = _fit_hbos(X_aux)
	del X_aux
	threshold_train_only = float(getattr(aux_model, "threshold_", 0.0))
	threshold_test_calibrated, anomaly_rate_test = _score_holdout_test(aux_model, test_df, aux_active_features)
	return _build_holdout_diagnostics(
		enabled=True,
		threshold_train_only=threshold_train_only,
		threshold_test_calibrated=threshold_test_calibrated,
		anomaly_rate_test=anomaly_rate_test,
		n_test=n_test,
	)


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
	]
	parts = []
	for key in keys:
		value = holdout.get(key)
		parts.append(f"{key}={value:.6f}" if isinstance(value, float) else f"{key}={value}")
	return "; ".join(parts)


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


def _enrich_anomalies(result_df: pd.DataFrame, global_avg: float, global_median: float) -> pd.DataFrame:
	# Filtra atipico == 1 ANTES dos merges (merge left many_to_one nao altera contagem).
	anomalies = result_df.loc[result_df["atipico"] == 1]
	dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
	enriched = _enrich_with_reference_stats(anomalies, dict_pair_df, dict_1d_df, global_avg, global_median)
	return enriched.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)


def _build_global_reference_stats(train_full: pd.DataFrame) -> tuple[float, float]:
	base_col = _resolve_reference_base_column(train_full)
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _require_finite(values: dict[str, float | None]) -> None:
	# None (diagnostico nao calculado) e aceito e gravado como null
	invalid = {key: value for key, value in values.items() if value is not None and not np.isfinite(float(value))}
	if invalid:
		raise ValueError(f"Valores nao finitos nao podem ser persistidos no meta do HBOS: {invalid}")


def _persist_model(
	*,
	model: Any,
	feature_names: list[str],
	active_features: list[str],
	excluded_features: list[str],
	active_mask: list[bool],
	feature_variances: dict[str, float],
	training_meta: dict[str, Any],
	threshold_train_model: float,
	holdout: dict[str, Any],
	score_rows: int,
	anomaly_rows: int,
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
	train_rows_after_downsampling: int,
	n_bins_effective: dict[str, int],
	bins_out_of_range_warning: dict[str, int],
	bins_strategy_requested: str,
	bins_strategy_applied: str,
	pyod_version: str,
) -> None:
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	threshold_degree = float(threshold_train_model)
	holdout = dict(holdout)
	threshold_test_calibrated = holdout.get("threshold_test_calibrated")
	global_avg = float(training_meta["global_avg"])
	global_median = float(training_meta["global_median"])
	reference_base_column = str(training_meta.get("reference_base_column", "mont_mi"))
	_require_finite(
		{
			"threshold_degree": threshold_degree,
			"threshold_train_only": holdout.get("threshold_train_only"),
			"threshold_test_calibrated": threshold_test_calibrated,
			"anomaly_rate_test": holdout.get("anomaly_rate_test"),
			"threshold_delta_abs": holdout.get("threshold_delta_abs"),
			"threshold_delta_rel": holdout.get("threshold_delta_rel"),
			"global_avg": global_avg,
			"global_median": global_median,
		}
	)
	payload = {
		"model": model,
		"feature_names": feature_names,
		"active_features": active_features,
		"excluded_features": excluded_features,
		"active_mask": active_mask,
		"feature_variances": feature_variances,
		"fill_values": {name: FEATURE_FILL_VALUES[name] for name in HBOS_FEATURE_COLUMNS},
		"threshold_train_model": threshold_degree,
		"threshold_test_calibrated": threshold_test_calibrated,
		"holdout_diagnostics": holdout,
		"n_bins_effective": n_bins_effective,
		"bins_out_of_range_warning": bins_out_of_range_warning,
		"bins_strategy_requested": bins_strategy_requested,
		"bins_strategy_applied": bins_strategy_applied,
		"pyod_version": pyod_version,
		"threshold_degree": threshold_degree,
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": reference_base_column,
		"implementation": IMPLEMENTATION_NOTE,
	}
	joblib.dump(payload, MODEL_PATH, compress="lz4")  # type: ignore[arg-type]

	meta = {
		"model_type": "HBOS",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"threshold_degree": threshold_degree,
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": reference_base_column,
		"implementation": IMPLEMENTATION_NOTE,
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
			"contamination": HBOS_CONTAMINATION,
			"n_bins_strategy": "auto",
			"min_bins": HBOS_MIN_BINS,
			"max_bins": HBOS_MAX_BINS,
			"training_rows_cap": HBOS_TRAINING_ROWS_CAP,
			"score_batch_size": HBOS_SCORE_BATCH_SIZE,
			"zero_variance_epsilon": HBOS_ZERO_VARIANCE_EPSILON,
			"threshold_train_model": threshold_degree,
			"threshold_test_calibrated": threshold_test_calibrated,
		},
		"threshold_train_model": threshold_degree,
		"threshold_test_calibrated": threshold_test_calibrated,
		"threshold_delta_abs": holdout.get("threshold_delta_abs"),
		"threshold_delta_rel": holdout.get("threshold_delta_rel"),
		"threshold_stability_warning": holdout.get("threshold_stability_warning"),
		"holdout_diagnostics": holdout,
		"threshold_decision_note": "threshold de decisao = threshold do modelo final (painel_train + painel_test); holdout_diagnostics e apenas informativo",
		"configured_features": feature_names,
		"feature_exclusion_rationale": FEATURE_EXCLUSION_RATIONALE,
		"active_features": active_features,
		"excluded_features": excluded_features,
		"active_mask": active_mask,
		"feature_variances": feature_variances,
		"n_bins_effective": n_bins_effective,
		"n_bins_effective_min": min(n_bins_effective.values()) if n_bins_effective else 0,
		"n_bins_effective_max": max(n_bins_effective.values()) if n_bins_effective else 0,
		"n_bins_effective_mean": float(np.mean(list(n_bins_effective.values()))) if n_bins_effective else 0.0,
		"bins_out_of_range_warning": bins_out_of_range_warning,
		"bins_out_of_range_policy": "apenas aviso no log (min_bins/max_bins nao limitam o n_bins='auto')",
		"bins_strategy_requested": bins_strategy_requested,
		"bins_strategy_applied": bins_strategy_applied,
		"pyod_version": pyod_version,
		"training_rows": training_meta["training_rows_total"],
		"training_rows_fit": int(train_rows_after_downsampling),
		"train_rows_after_downsampling": int(train_rows_after_downsampling),
		"score_rows": int(score_rows),
		"anomaly_rows": int(anomaly_rows),
		"drift_stats_all": drift_stats_all,
		"drift_stats_anomalies": drift_stats_anomalies,
		"training_period": {
			"start": training_meta["training_period_start"],
			"end": training_meta["training_period_end"],
		},
		"fit_sampling": "estratificado proporcional por periodo (YYYY-MM) e no_conta_1d",
		"feature_selection": "exclui colunas com variancia nula ou nao finita antes do fit e do score",
		"reference_stats_source": "dict_iqr.json com fallback para no_conta_1d e media/mediana global do treino",
		"anomaly_degree_definition": "decision_function: -soma por feature de log2(densidade do bin + alpha); maior = mais anomalo",
		"output_filter": "apenas registros com atipico = 1",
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
	values = pd.to_numeric(series, errors="coerce").astype(np.float64)
	mask = values.notna()
	out = pd.Series("", index=series.index, dtype=object)
	out[mask] = values[mask].map("{:,.2f}".format).str.translate(BRL_TRANSLATION)
	return out


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
	for col in ["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"]:
		if col in csv_df.columns:
			csv_df[col] = _format_brl_series(csv_df[col])
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Treina e pontua o HBOS, ou apenas pontua painel_score com o artefato treinado.")
	parser.add_argument(
		"--score-only",
		action="store_true",
		help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only)
