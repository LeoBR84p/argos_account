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
	HBOS_FALLBACK_BINS,
	HBOS_MAX_BINS,
	HBOS_MIN_BINS,
	HBOS_RANDOM_STATE,
	HBOS_SCORE_BATCH_SIZE,
	HBOS_TRAINING_ROWS_CAP,
	HBOS_ZERO_VARIANCE_EPSILON,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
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
	from pyod.models.hbos import HBOS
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

HBOS_FEATURE_COLUMNS = [
	"mont_mi_z",
	"log1p_var_median_3m",
	"dias_ultimo",
	"tipo_doc_hot",
]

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
			"sin_data",
			"cos_data",
			"dias_ultimo",
			"e_primeiro",
			"log1p_var_median_3m",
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
		train_full = _prepare_reference_keys(train_full)
		test_df = _prepare_reference_keys(test_df)
		score_df = _prepare_reference_keys(score_df)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		_log_step(3, "preparar base de treino", step_start, f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}")
		pbar.update(1)

		step_start = datetime.now()
		X_train_all, feature_names = _prepare_scalar_matrix(train_fit_df, selected_features=HBOS_FEATURE_COLUMNS)
		(
			X_train,
			active_features,
			excluded_features,
			active_mask,
			feature_variances,
		) = _select_active_features(X_train_all, feature_names)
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
		threshold_train_model = float(getattr(model, "threshold_", 0.0))
		n_bins_effective = _extract_bin_counts(model, active_features)
		bins_out_of_range_warning = {
			feat: int(n_bins)
			for feat, n_bins in n_bins_effective.items()
			if int(n_bins) < int(HBOS_MIN_BINS) or int(n_bins) > int(HBOS_MAX_BINS)
		}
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
		threshold_test_calibrated = _calibrate_threshold_test(model, test_df, active_features)
		_log_step(6, "calibrar threshold no painel_test", step_start, f"threshold_test_calibrated={threshold_test_calibrated:.6f}")
		pbar.update(1)

		step_start = datetime.now()
		result_df, threshold_train_model = _predict_hbos(model, score_df, active_features)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="hbos",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_train_model": threshold_train_model,
				"threshold_test_calibrated": threshold_test_calibrated,
				"contamination": float(HBOS_CONTAMINATION),
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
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
				f"atipicos={int(result_df['atipico'].sum())}; "
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
				f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			training_meta["global_avg"],
			training_meta["global_median"],
		)
		anomaly_rows = int((result_df["atipico"] == 1).sum())
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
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
			threshold_test_calibrated=threshold_test_calibrated,
			score_rows=int(len(score_df)),
			anomaly_rows=anomaly_rows,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
			train_rows_after_downsampling=int(len(train_fit_df)),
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
		_log_step(2, "carregar painel_score", step_start, f"score={len(score_df)}")
		pbar.update(1)

		step_start = datetime.now()
		result_df, threshold_train_model = _predict_hbos(model, score_df, active_features)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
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
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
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
				f"atipicos={int(result_df['atipico'].sum())}; "
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
				f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			float(meta["global_avg"]),
			float(meta["global_median"]),
		)
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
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
	if schema_version < 1 or any(meta.get(key) is None for key in required_meta):
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente). "
			"Reexecute o treino: python src/models/_hbos.py"
		)

	payload = joblib.load(MODEL_PATH)
	if not isinstance(payload, dict) or "model" not in payload:
		raise ValueError(f"Artefato {MODEL_PATH} invalido (payload sem 'model'). Reexecute o treino: python src/models/_hbos.py")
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
		"log1p_var_median_3m",
	]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")

	if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	work = df.copy()
	work["no_conta_5d"] = work["no_conta_5d"].astype(str)
	work["no_conta_1d"] = work["no_conta_5d"].str[0]
	work["area_depto"] = work["area_depto"].fillna("AUTO").astype(str).str.strip().replace("", "AUTO")
	base_col = "mont_mi" if "mont_mi" in work.columns else "mont_mi_w"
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
	if HBOS_TRAINING_ROWS_CAP <= 0 or len(train_full) <= HBOS_TRAINING_ROWS_CAP:
		return train_full

	if "data_lancto" not in train_full.columns or "no_conta_5d" not in train_full.columns:
		return (
			train_full.sample(n=HBOS_TRAINING_ROWS_CAP, random_state=HBOS_RANDOM_STATE)
			.sort_index(kind="stable")
			.reset_index(drop=True)
		)

	work = train_full.copy()
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	work["period_ym"] = work["data_lancto"].dt.to_period("M").astype(str)
	work["no_conta_1d"] = work["no_conta_5d"].astype(str).str[0]
	work["stratum"] = work["period_ym"].fillna("unknown") + "|" + work["no_conta_1d"].fillna("?")

	total_rows = len(work)
	if total_rows == 0:
		return work

	by_stratum = work.groupby("stratum", sort=False).size().reset_index(name="n")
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
	parts: list[pd.DataFrame] = []
	for stratum, grp in work.groupby("stratum", sort=False):
		n_take = quota_map.get(str(stratum), 0)
		if n_take <= 0:
			continue
		if n_take >= len(grp):
			parts.append(grp)
		else:
			parts.append(grp.sample(n=n_take, random_state=HBOS_RANDOM_STATE))

	sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
	if len(sampled) > target:
		sampled = sampled.sample(n=target, random_state=HBOS_RANDOM_STATE)
	sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
	return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


def _resolve_feature_series(df: pd.DataFrame, feature_name: str) -> pd.Series:
	if feature_name == "mont_mi_z":
		source_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	else:
		source_col = feature_name
	if source_col not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente para o HBOS: {source_col}")
	return df[source_col]


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _prepare_scalar_matrix(df: pd.DataFrame, selected_features: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
	feature_names = list(selected_features) if selected_features is not None else list(HBOS_FEATURE_COLUMNS)
	columns: list[np.ndarray] = []
	fill_values = {
		"mont_mi_z": 0.0,
		"tipo_doc_hot": 0.0,
		"sin_data": 0.0,
		"cos_data": 0.0,
		"dias_ultimo": -1.0,
		"e_primeiro": 0.0,
		"log1p_var_median_3m": 0.0,
	}
	for feature_name in feature_names:
		series = _resolve_feature_series(df, feature_name)
		columns.append(_to_float32_feature(series, fill_value=float(fill_values.get(feature_name, 0.0))))

	if not columns:
		return np.empty((len(df), 0), dtype=np.float32), feature_names

	matrix = np.column_stack(columns).astype(np.float32, copy=False)
	matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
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


def _fit_hbos(X_train: np.ndarray) -> tuple[HBOS, str, str]:
	pyod_version = str(getattr(pyod, "__version__", "unknown"))
	bins_strategy_applied = "auto"
	try:
		model = HBOS(contamination=HBOS_CONTAMINATION, n_bins="auto")  # type: ignore[arg-type]
	except TypeError:
		model = HBOS(contamination=HBOS_CONTAMINATION, n_bins=int(HBOS_FALLBACK_BINS))
		bins_strategy_applied = "fallback_int"
	model.fit(X_train)
	return model, bins_strategy_applied, pyod_version


def _predict_hbos(model: HBOS, score_df: pd.DataFrame, active_features: list[str]) -> tuple[pd.DataFrame, float]:
	predictions = np.empty(len(score_df), dtype=np.int8)
	atipico_degree = np.empty(len(score_df), dtype=np.float32)
	threshold_train_model = float(getattr(model, "threshold_", 0.0))

	for start in tqdm(range(0, len(score_df), HBOS_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
		stop = min(start + HBOS_SCORE_BATCH_SIZE, len(score_df))
		chunk = score_df.iloc[start:stop]
		X_chunk, _ = _prepare_scalar_matrix(chunk, selected_features=active_features)
		chunk_degree = np.asarray(model.decision_function(X_chunk), dtype=np.float32)
		atipico_degree[start:stop] = chunk_degree
		predictions[start:stop] = (chunk_degree > threshold_train_model).astype(np.int8)

	out = score_df.copy()
	out["atipico"] = predictions
	out["atipico_degree"] = atipico_degree
	return out, threshold_train_model


def _extract_bin_counts(model: HBOS, active_features: list[str]) -> dict[str, int]:
	hist = getattr(model, "hist_", None)
	if hist is None:
		return {}

	bins_effective: dict[str, int] = {}
	for idx, feature in enumerate(active_features):
		if idx >= len(hist):
			break
		arr = np.asarray(hist[idx])
		bins_effective[feature] = int(arr.size)
	return bins_effective


def _calibrate_threshold_test(model: HBOS, test_df: pd.DataFrame, active_features: list[str]) -> float:
	if len(test_df) == 0:
		return 0.0
	X_test, _ = _prepare_scalar_matrix(test_df, selected_features=active_features)
	test_scores = np.asarray(model.decision_function(X_test), dtype=np.float64)
	test_scores = test_scores[np.isfinite(test_scores)]
	if test_scores.size == 0:
		return 0.0
	quantile = min(max(1.0 - float(HBOS_CONTAMINATION), 0.0), 1.0)
	return float(np.quantile(test_scores, q=quantile))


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


def _resolve_reference_base_column(train_full: pd.DataFrame) -> str:
	return "mont_mi_w" if "mont_mi_w" in train_full.columns else "mont_mi"


def _build_global_reference_stats(train_full: pd.DataFrame) -> tuple[float, float]:
	base_col = _resolve_reference_base_column(train_full)
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	*,
	model: HBOS,
	feature_names: list[str],
	active_features: list[str],
	excluded_features: list[str],
	active_mask: list[bool],
	feature_variances: dict[str, float],
	training_meta: dict[str, Any],
	threshold_train_model: float,
	threshold_test_calibrated: float,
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
	global_avg = float(training_meta["global_avg"])
	global_median = float(training_meta["global_median"])
	reference_base_column = str(training_meta.get("reference_base_column", "mont_mi_w"))
	payload = {
		"model": model,
		"feature_names": feature_names,
		"active_features": active_features,
		"excluded_features": excluded_features,
		"active_mask": active_mask,
		"feature_variances": feature_variances,
		"features_dropped_constant": excluded_features,
		"fill_values": {
			"mont_mi_z": 0.0,
			"tipo_doc_hot": 0.0,
			"dias_ultimo": -1.0,
			"log1p_var_median_3m": 0.0,
		},
		"threshold_train_model": threshold_train_model,
		"threshold_test_calibrated": threshold_test_calibrated,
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
			"fallback_bins": HBOS_FALLBACK_BINS,
			"training_rows_cap": HBOS_TRAINING_ROWS_CAP,
			"score_batch_size": HBOS_SCORE_BATCH_SIZE,
			"zero_variance_epsilon": HBOS_ZERO_VARIANCE_EPSILON,
			"threshold_train_model": threshold_train_model,
			"threshold_test_calibrated": threshold_test_calibrated,
		},
		"configured_features": feature_names,
		"feature_exclusion_rationale": FEATURE_EXCLUSION_RATIONALE,
		"active_features": active_features,
		"excluded_features": excluded_features,
		"active_mask": active_mask,
		"feature_variances": feature_variances,
		"features_dropped_constant": excluded_features,
		"n_bins_effective": n_bins_effective,
		"n_bins_effective_min": min(n_bins_effective.values()) if n_bins_effective else 0,
		"n_bins_effective_max": max(n_bins_effective.values()) if n_bins_effective else 0,
		"n_bins_effective_mean": float(np.mean(list(n_bins_effective.values()))) if n_bins_effective else 0.0,
		"bins_out_of_range_warning": bins_out_of_range_warning,
		"bins_strategy_requested": bins_strategy_requested,
		"bins_strategy_applied": bins_strategy_applied,
		"pyod_version": pyod_version,
		"training_rows": training_meta["training_rows_total"],
		"training_rows_fit": min(training_meta["training_rows_total"], HBOS_TRAINING_ROWS_CAP),
		"train_rows_after_downsampling": train_rows_after_downsampling,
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
		"anomaly_degree_def": "decision_function output - maior = mais anomalo",
		"output_filter": "apenas registros com atipico = 1",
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

	parser = argparse.ArgumentParser(description="Treina e pontua o HBOS, ou apenas pontua painel_score com o artefato treinado.")
	parser.add_argument(
		"--score-only",
		action="store_true",
		help="Pontua apenas painel_score usando o artefato treinado em model_artifacts/, sem treinar.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only)