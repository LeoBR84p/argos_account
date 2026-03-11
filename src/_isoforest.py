from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from tqdm import tqdm

from config import (
    ISOFOR_BOOTSTRAP,
    ISOFOR_CONTAMINATION,
    ISOFOR_FEATURE_COLUMNS,
    ISOFOR_MAX_SAMPLES,
    ISOFOR_N_ESTIMATORS,
    ISOFOR_N_JOBS,
    ISOFOR_RANDOM_STATE,
	ISOFOR_SCORE_BATCH_SIZE,
	ISOFOR_TRAINING_ROWS_CAP,
)
from paths import MODELS_DIR, OUTPUT_DIR, PROCESSED_DIR

TRAIN_PATH = PROCESSED_DIR / "painel_train.parquet"
TEST_PATH = PROCESSED_DIR / "painel_test.parquet"
SCORE_PATH = PROCESSED_DIR / "painel_score.parquet"
DICT_IQR_PATH = MODELS_DIR / "dict_iqr.json"
MODEL_PATH = MODELS_DIR / "isoforest.joblib"
MODEL_META_PATH = MODELS_DIR / "isoforest_meta.json"
OUTPUT_CSV_PATH = OUTPUT_DIR / "isoforest.csv"
OUTPUT_PARQUET_PATH = OUTPUT_DIR / "isoforest.parquet"

SCALAR_FEATURES = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "var_media_3m",
]
EMBEDDING_FEATURES = ["no_conta_5d_e", "area_depto_e"]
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
			"var_media_3m",
			"no_conta_5d_e",
			"area_depto_e",
			"mont_mi_w",
			"mont_mi_wz",
			"sign",
			"no_conta_1d",
		]
	)
)


def main() -> None:
	"""Treina Isolation Forest com train+test e aplica no score."""
	with tqdm(total=8, desc="Pipeline IsoForest", unit="etapa") as pbar:
		train_df, test_df, score_df = _load_panels()
		pbar.set_postfix_str(
			f"train={len(train_df):,} test={len(test_df):,} score={len(score_df):,}"
		)
		pbar.update(1)

		_validate_required_columns(train_df, "painel_train")
		_validate_required_columns(test_df, "painel_test")
		_validate_required_columns(score_df, "painel_score")
		pbar.update(1)

		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		train_full = _prepare_reference_keys(train_full)
		score_df = _prepare_reference_keys(score_df)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		del train_df
		del test_df
		del train_full
		pbar.set_postfix_str(
			f"treino_total={training_meta['training_rows_total']:,} ajuste={len(train_fit_df):,}"
		)
		pbar.update(1)

		X_train, feature_names, embedding_sizes = _prepare_model_matrix(train_fit_df)
		del train_fit_df
		pbar.set_postfix_str(f"features={len(feature_names):,}")
		pbar.update(1)

		model, resolved_max_samples = _fit_isolation_forest(X_train)
		del X_train
		pbar.update(1)

		result_df = _predict_isolation_forest(model, score_df)
		pbar.set_postfix_str(f"atipicos={int(result_df['atipico'].sum()):,}")
		pbar.update(1)

		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
			dict_1d_df,
			training_meta["global_avg"],
			training_meta["global_median"],
		)
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
		pbar.set_postfix_str(f"saida={len(result_df):,}")
		pbar.update(1)

		_persist_model(model, feature_names, embedding_sizes, training_meta, resolved_max_samples)
		_save_outputs(result_df)
		pbar.update(2)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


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
		"no_conta_5d_e",
		"area_depto_e",
	]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")

	if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")

	for feature in ISOFOR_FEATURE_COLUMNS:
		if feature == "mont_mi_z":
			continue
		if feature not in df.columns:
			raise KeyError(f"Feature configurada ausente em {label}: {feature}")


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = df["area_depto"].astype(str)
	base_col = "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"
	if base_col not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
	df["mont_mi"] = pd.to_numeric(df[base_col], errors="coerce")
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
	}


def _downsample_training_frame(train_full: pd.DataFrame) -> pd.DataFrame:
	if ISOFOR_TRAINING_ROWS_CAP <= 0 or len(train_full) <= ISOFOR_TRAINING_ROWS_CAP:
		return train_full

	print(
		"Treino muito grande para ajuste integral; "
		f"amostrando {ISOFOR_TRAINING_ROWS_CAP:,} de {len(train_full):,} linhas."
	)
	return (
		train_full.sample(n=ISOFOR_TRAINING_ROWS_CAP, random_state=ISOFOR_RANDOM_STATE)
		.sort_index(kind="stable")
		.reset_index(drop=True)
	)


def _prepare_model_matrix(
	df: pd.DataFrame,
) -> tuple[np.ndarray, list[str], dict[str, int]]:
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	base = np.column_stack(
		[
			pd.to_numeric(df[mont_z_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
			pd.to_numeric(df["tipo_doc_hot"], errors="coerce").fillna(0).to_numpy(dtype=np.float32),
			pd.to_numeric(df["sin_data"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
			pd.to_numeric(df["cos_data"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
			pd.to_numeric(df["dias_ultimo"], errors="coerce").fillna(-1.0).to_numpy(dtype=np.float32),
			pd.to_numeric(df["e_primeiro"], errors="coerce").fillna(0).to_numpy(dtype=np.float32),
			pd.to_numeric(df["var_media_3m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
		]
	)

	embedding_sizes: dict[str, int] = {}
	feature_names = list(SCALAR_FEATURES)
	frames = [base]

	for column in tqdm(EMBEDDING_FEATURES, desc="Expandindo embeddings", unit="coluna", leave=False):
		expanded_array, expanded_names = _expand_embedding_column(df[column], column)
		embedding_sizes[column] = len(expanded_names)
		frames.append(expanded_array)
		feature_names.extend(expanded_names)

	matrix = np.concatenate(frames, axis=1).astype(np.float32, copy=False)
	return matrix, feature_names, embedding_sizes


def _expand_embedding_column(series: pd.Series, prefix: str) -> tuple[np.ndarray, list[str]]:
	if series.empty:
		return np.empty((0, 0), dtype=np.float32), []

	max_len = 0
	for value in series:
		current_len = len(_normalize_embedding_value(value))
		if current_len > max_len:
			max_len = current_len

	if max_len == 0:
		return np.empty((len(series), 0), dtype=np.float32), []

	data = np.zeros((len(series), max_len), dtype=np.float32)
	for row_idx, value in enumerate(series):
		normalized = _normalize_embedding_value(value)
		if normalized:
			data[row_idx, : len(normalized)] = normalized

	return data, [f"{prefix}_{idx}" for idx in range(max_len)]


def _normalize_embedding_value(value: Any) -> list[float]:
	if isinstance(value, np.ndarray):
		return [float(item) for item in value.tolist()]
	if isinstance(value, list):
		return [float(item) for item in value]
	if isinstance(value, tuple):
		return [float(item) for item in value]
	if pd.isna(value):
		return []
	raise TypeError(f"Embedding invalido: esperado lista/array, recebido {type(value).__name__}")


def _fit_isolation_forest(X_train: np.ndarray) -> tuple[IsolationForest, int]:
	model = IsolationForest(
		n_estimators=ISOFOR_N_ESTIMATORS,
		contamination=ISOFOR_CONTAMINATION,
		max_samples=ISOFOR_MAX_SAMPLES,
		bootstrap=ISOFOR_BOOTSTRAP,
		random_state=ISOFOR_RANDOM_STATE,
		n_jobs=ISOFOR_N_JOBS,
	)
	model.fit(X_train)
	return model, int(model.max_samples_)


def _predict_isolation_forest(model: IsolationForest, score_df: pd.DataFrame) -> pd.DataFrame:
	result = score_df.copy()
	predictions = np.empty(len(result), dtype=np.int8)
	score_samples = np.empty(len(result), dtype=np.float32)

	for start in tqdm(range(0, len(result), ISOFOR_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
		stop = min(start + ISOFOR_SCORE_BATCH_SIZE, len(result))
		chunk = result.iloc[start:stop]
		X_chunk, _, _ = _prepare_model_matrix(chunk)
		predictions[start:stop] = np.where(model.predict(X_chunk) == -1, 1, 0).astype(np.int8)
		score_samples[start:stop] = (-model.score_samples(X_chunk)).astype(np.float32)

	result["atipico"] = predictions
	result["atipico_degree"] = score_samples
	return result


def _load_iqr_dictionary(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
	with open(path, "r", encoding="utf-8") as fp:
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
	base_col = "mont_mi_w" if "mont_mi_w" in train_full.columns else "mont_mi"
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	model: IsolationForest,
	feature_names: list[str],
	embedding_sizes: dict[str, int],
	training_meta: dict[str, Any],
	resolved_max_samples: int,
) -> None:
	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	payload = {
		"model": model,
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"embedding_features": EMBEDDING_FEATURES,
		"embedding_sizes": embedding_sizes,
		"fill_values": {
			"mont_mi_z": 0.0,
			"tipo_doc_hot": 0,
			"sin_data": 0.0,
			"cos_data": 0.0,
			"dias_ultimo": -1.0,
			"e_primeiro": 0,
			"var_media_3m": 0.0,
		},
	}
	joblib.dump(payload, MODEL_PATH)

	meta = {
		"model_type": "IsolationForest",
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
			"n_estimators": ISOFOR_N_ESTIMATORS,
			"contamination": ISOFOR_CONTAMINATION,
			"max_samples": ISOFOR_MAX_SAMPLES,
			"resolved_max_samples": resolved_max_samples,
			"bootstrap": ISOFOR_BOOTSTRAP,
			"random_state": ISOFOR_RANDOM_STATE,
			"n_jobs": ISOFOR_N_JOBS,
		},
		"configured_features": ISOFOR_FEATURE_COLUMNS,
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"embedding_features": EMBEDDING_FEATURES,
		"embedding_sizes": embedding_sizes,
		"training_rows": training_meta["training_rows_total"],
		"training_rows_fit": min(training_meta["training_rows_total"], ISOFOR_TRAINING_ROWS_CAP),
		"training_period": {
			"start": training_meta["training_period_start"],
			"end": training_meta["training_period_end"],
		},
		"reference_stats_source": "dict_iqr.json com fallback para no_conta_1d e media/mediana global do treino",
		"anomaly_degree_definition": "-score_samples",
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
	pq.write_table(table, path, compression="brotli", compression_level=11)


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
	for col in tqdm(["mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"], desc="Formatando CSV BRL", unit="coluna", leave=False):
		csv_df[col] = csv_df[col].apply(_format_brl_number)
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_number(value: Any) -> str:
	if pd.isna(value):
		return ""
	num = float(value)
	us = f"{num:,.2f}"
	return us.replace(",", "_").replace(".", ",").replace("_", ".")


if __name__ == "__main__":
	main()