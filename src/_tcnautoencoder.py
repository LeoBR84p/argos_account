from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import json
import os
import random

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import AUTO_TOKEN, EMBEDDING_DIM, FEATURE_ABS_CLIP, OOV_TOKEN, TCN_AUTOENCODER_CONFIG
from helpers import get_general_logger, log_execution_event
from paths import (
	DICT_ACCOUNT_PATH,
	DICT_IQR_PATH,
	DICT_UNIT_PATH,
	MODELS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
	TCN_AUTOENCODER_META_PATH,
	TCN_AUTOENCODER_MODEL_PATH,
	TCN_AUTOENCODER_OUTPUT_CSV_PATH,
	TCN_AUTOENCODER_OUTPUT_PARQUET_PATH,
)

try:
	import shap
except ImportError as exc:
	raise ImportError(
		"Dependencia ausente: shap. Instale com 'pip install shap' para gerar explicacoes."
	) from exc


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = TCN_AUTOENCODER_MODEL_PATH
MODEL_META_PATH = TCN_AUTOENCODER_META_PATH
OUTPUT_CSV_PATH = TCN_AUTOENCODER_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = TCN_AUTOENCODER_OUTPUT_PARQUET_PATH

SCALAR_FEATURES = [
	"mont_mi_z",
	"tipo_doc_hot",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"e_primeiro",
	"log1p_var_median_3m",
]
GROUP_COLUMNS = ["emp", "no_conta_5d", "area_depto"]
IDENTITY_COLUMNS = [
	"id",
	"emp",
	"no_doc",
	"tipo_doc",
	"no_conta_5d",
	"area_depto",
	"data_lancto",
	"mont_mi",
]
OUTPUT_BASE_COLUMNS = IDENTITY_COLUMNS + ["atipico", "atipico_degree", "avg", "median"]

LOAD_COLUMNS = sorted(
	set(
		IDENTITY_COLUMNS
		+ [
			"mont_mi_z",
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


class TemporalResidualBlock(nn.Module):
	def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
		super().__init__()
		padding = ((kernel_size - 1) * dilation) // 2
		self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation)
		self.bn1 = nn.BatchNorm1d(channels)
		self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation)
		self.bn2 = nn.BatchNorm1d(channels)
		self.dropout = nn.Dropout(dropout)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		residual = x
		out = self.conv1(x)
		out = self.bn1(out)
		out = F.relu(out)
		out = self.dropout(out)
		out = self.conv2(out)
		out = self.bn2(out)
		out = self.dropout(out)
		return F.relu(out + residual)


class TcnAutoencoder(nn.Module):
	def __init__(
		self,
		input_dim: int,
		sequence_length: int,
		bottleneck_channels: int,
		bottleneck_time: int,
		kernel_size: int,
		dropout: float,
	) -> None:
		super().__init__()
		self.input_dim = int(input_dim)
		self.sequence_length = int(sequence_length)
		self.bottleneck_channels = int(bottleneck_channels)
		self.bottleneck_time = int(bottleneck_time)

		self.stem = nn.Sequential(
			nn.Conv1d(self.input_dim, 64, kernel_size=1),
			nn.BatchNorm1d(64),
			nn.ReLU(),
		)
		self.enc_block1 = TemporalResidualBlock(64, kernel_size=kernel_size, dilation=1, dropout=dropout)
		self.down1 = nn.Conv1d(64, 64, kernel_size=kernel_size, stride=3, padding=1)
		self.enc_block2 = TemporalResidualBlock(64, kernel_size=kernel_size, dilation=2, dropout=dropout)
		self.down2 = nn.Conv1d(64, self.bottleneck_channels, kernel_size=kernel_size, stride=2, padding=1)

		self.dec_block1 = nn.Sequential(
			nn.Conv1d(self.bottleneck_channels, 64, kernel_size=kernel_size, padding=1),
			nn.BatchNorm1d(64),
			nn.ReLU(),
			nn.Dropout(dropout),
		)
		self.dec_block2 = nn.Sequential(
			nn.Conv1d(64, 64, kernel_size=kernel_size, padding=1),
			nn.BatchNorm1d(64),
			nn.ReLU(),
			nn.Dropout(dropout),
		)
		self.out_conv = nn.Conv1d(64, self.input_dim, kernel_size=1)

	def encode(self, x_seq: torch.Tensor) -> torch.Tensor:
		x = x_seq.transpose(1, 2)
		x = self.stem(x)
		x = self.enc_block1(x)
		x = self.down1(x)
		x = self.enc_block2(x)
		x = self.down2(x)
		return F.adaptive_avg_pool1d(x, self.bottleneck_time)

	def decode(self, z: torch.Tensor) -> torch.Tensor:
		mid_time = max(self.bottleneck_time * 2, self.sequence_length // 3)
		x = F.interpolate(z, size=mid_time, mode="linear", align_corners=False)
		x = self.dec_block1(x)
		x = F.interpolate(x, size=self.sequence_length, mode="linear", align_corners=False)
		x = self.dec_block2(x)
		x = self.out_conv(x)
		return x.transpose(1, 2)

	def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
		z = self.encode(x_seq)
		return self.decode(z)


class ReconstructionErrorTemporalModel(nn.Module):
	def __init__(self, model: TcnAutoencoder) -> None:
		super().__init__()
		self.model = model

	def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
		recon = self.model(x_seq)
		return ((recon - x_seq) ** 2).mean(dim=(1, 2), keepdim=True)


@dataclass(frozen=True)
class SlidingWindowSpec:
	sorted_row_idx: np.ndarray
	endpoint_sorted_pos: np.ndarray
	endpoint_row_idx: np.ndarray
	sequence_length: int

	@property
	def count(self) -> int:
		return int(self.endpoint_sorted_pos.shape[0])


@dataclass(frozen=True)
class DenseMatrixRef:
	path: Path
	shape: tuple[int, int]
	dtype: str

	@property
	def feature_dim(self) -> int:
		return int(self.shape[1])


class SlidingWindowDataset(Dataset):
	def __init__(self, dense_ref: DenseMatrixRef, window_spec: SlidingWindowSpec) -> None:
		self.dense_ref = dense_ref
		self.sorted_row_idx = window_spec.sorted_row_idx
		self.endpoint_sorted_pos = window_spec.endpoint_sorted_pos
		self.sequence_length = int(window_spec.sequence_length)
		self._window_offsets = np.arange(self.sequence_length, dtype=np.int64)
		self._dense_matrix_cache: np.ndarray | None = None

	def __len__(self) -> int:
		return int(self.endpoint_sorted_pos.shape[0])

	def __getitem__(self, index: int) -> int:
		return int(self.endpoint_sorted_pos[index])

	def __getstate__(self) -> dict[str, Any]:
		state = self.__dict__.copy()
		state["_dense_matrix_cache"] = None
		return state

	def _dense_matrix(self) -> np.ndarray:
		if self._dense_matrix_cache is None:
			self._dense_matrix_cache = np.load(self.dense_ref.path, mmap_mode="r")
		return self._dense_matrix_cache

	def materialize_by_endpoints(self, endpoint_sorted_pos: np.ndarray) -> np.ndarray:
		if len(endpoint_sorted_pos) == 0:
			return np.empty((0, self.sequence_length, self.dense_ref.feature_dim), dtype=np.float32)

		dense_matrix = self._dense_matrix()

		window_starts = endpoint_sorted_pos - (self.sequence_length - 1)
		window_sorted_pos = window_starts[:, None] + self._window_offsets[None, :]
		window_row_idx = self.sorted_row_idx[window_sorted_pos]
		return dense_matrix[window_row_idx].astype(np.float32, copy=False)

	def materialize_by_indices(self, sample_indices: np.ndarray) -> np.ndarray:
		if len(sample_indices) == 0:
			return np.empty((0, self.sequence_length, self.dense_matrix.shape[1]), dtype=np.float32)
		endpoints = self.endpoint_sorted_pos[sample_indices]
		return self.materialize_by_endpoints(endpoints)

	def collate_endpoints(self, batch_endpoints: list[int]) -> torch.Tensor:
		endpoints_np = np.asarray(batch_endpoints, dtype=np.int64)
		x_np = self.materialize_by_endpoints(endpoints_np)
		return torch.from_numpy(x_np)


def _configure_torch_threads() -> dict[str, int]:
	total_threads = max(1, int(os.cpu_count() or 1))
	torch.set_num_threads(total_threads)
	interop_threads = total_threads
	try:
		torch.set_num_interop_threads(total_threads)
	except RuntimeError:
		interop_threads = int(torch.get_num_interop_threads())

	return {
		"num_threads": int(torch.get_num_threads()),
		"num_interop_threads": int(interop_threads),
	}


def _save_dense_matrix_to_npy(name: str, matrix: np.ndarray) -> DenseMatrixRef:
	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	path = MODELS_DIR / f"{name}_dense.npy"
	np.save(path, matrix, allow_pickle=False)
	return DenseMatrixRef(path=path, shape=(int(matrix.shape[0]), int(matrix.shape[1])), dtype=str(matrix.dtype))


def main() -> None:
	cfg = TCN_AUTOENCODER_CONFIG
	thread_info = _configure_torch_threads()
	_seed_everything(cfg.random_state)
	device = torch.device(cfg.device)
	logger = get_general_logger(__file__)
	total_steps = 13

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"{step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	with tqdm(total=total_steps, desc="Pipeline TCN Autoencoder", unit="etapa") as pbar:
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
		train_df = _prepare_reference_keys(train_df)
		test_df = _prepare_reference_keys(test_df)
		score_df = _prepare_reference_keys(score_df)
		_log_step(3, "preparar chaves de referencia", step_start, "chaves_ok")
		pbar.update(1)

		step_start = datetime.now()
		account_vectors = _load_embedding_dict(DICT_ACCOUNT_PATH)
		unit_vectors = _load_embedding_dict(DICT_UNIT_PATH)
		_log_step(4, "carregar dicionarios de embeddings", step_start, f"account={len(account_vectors)}; unit={len(unit_vectors)}")
		pbar.update(1)

		step_start = datetime.now()
		dense_train, dense_feature_names = _prepare_dense_matrix(train_df, account_vectors, unit_vectors)
		dense_test, _ = _prepare_dense_matrix(test_df, account_vectors, unit_vectors)
		dense_score, _ = _prepare_dense_matrix(score_df, account_vectors, unit_vectors)
		train_dense_ref = _save_dense_matrix_to_npy("tcnautoencoder_train", dense_train)
		test_dense_ref = _save_dense_matrix_to_npy("tcnautoencoder_test", dense_test)
		score_dense_ref = _save_dense_matrix_to_npy("tcnautoencoder_score", dense_score)
		del dense_train, dense_test, dense_score
		_log_step(5, "montar matriz densa", step_start, f"features={len(dense_feature_names)}")
		pbar.update(1)

		step_start = datetime.now()
		train_windows = _build_sliding_windows(train_df, cfg.sequence_length)
		test_windows = _build_sliding_windows(test_df, cfg.sequence_length)
		score_windows = _build_sliding_windows(score_df, cfg.sequence_length)
		train_dataset = SlidingWindowDataset(train_dense_ref, train_windows)
		test_dataset = SlidingWindowDataset(test_dense_ref, test_windows)
		score_dataset = SlidingWindowDataset(score_dense_ref, score_windows)
		_log_step(
			6,
			"construir janelas temporais",
			step_start,
			f"train_windows={train_windows.count}; test_windows={test_windows.count}; score_windows={score_windows.count}",
		)
		pbar.update(1)

		if train_windows.count == 0 or test_windows.count == 0:
			raise RuntimeError("Janelas insuficientes para treino/validacao. Verifique sequence_length e cardinalidade dos grupos.")

		step_start = datetime.now()
		model = TcnAutoencoder(
			input_dim=train_dense_ref.feature_dim,
			sequence_length=cfg.sequence_length,
			bottleneck_channels=cfg.bottleneck_channels,
			bottleneck_time=cfg.bottleneck_time,
			kernel_size=cfg.kernel_size,
			dropout=cfg.dropout,
		).to(device)
		_log_step(
			7,
			"inicializar modelo",
			step_start,
			f"input_dim={train_dense_ref.feature_dim}; torch_threads={thread_info['num_threads']}; torch_interop={thread_info['num_interop_threads']}",
		)
		pbar.update(1)

		step_start = datetime.now()
		train_history = _train_model(model, train_dataset, test_dataset, cfg, device, logger, total_steps)
		_log_step(8, "treinar autoencoder temporal", step_start, f"epochs_ran={train_history['epochs_ran']}")
		pbar.update(1)

		step_start = datetime.now()
		val_errors = _compute_reconstruction_errors(model, test_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro validacao")
		threshold = _calibrate_threshold(val_errors, cfg.anomaly_significance_level)
		_log_step(9, "calibrar threshold", step_start, f"threshold={threshold:.6f}")
		pbar.update(1)

		step_start = datetime.now()
		score_errors = _compute_reconstruction_errors(model, score_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro score")
		score_window_anomaly_mask = score_errors > threshold
		row_error = np.full(len(score_df), np.nan, dtype=np.float32)
		row_error[score_windows.endpoint_row_idx] = score_errors
		row_anomaly_mask = np.zeros(len(score_df), dtype=bool)
		row_anomaly_mask[score_windows.endpoint_row_idx] = score_window_anomaly_mask
		anomaly_count = int(row_anomaly_mask.sum())
		_log_step(10, "aplicar score no painel", step_start, f"atipicos={anomaly_count}")
		pbar.update(1)

		step_start = datetime.now()
		result_df = score_df.loc[row_anomaly_mask].copy()
		result_df["atipico"] = 1
		result_df["atipico_degree"] = row_error[row_anomaly_mask]
		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		global_avg, global_median = _build_global_reference_stats(train_df)
		result_df = _enrich_with_reference_stats(result_df, dict_pair_df, dict_1d_df, global_avg, global_median)
		_log_step(11, "enriquecer referencias iqr", step_start, f"registros_saida={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		if anomaly_count > 0 and train_windows.count > 0:
			bg_idx = np.random.default_rng(cfg.random_state).choice(
				train_windows.count,
				size=min(cfg.shap_sample, train_windows.count),
				replace=False,
			)
			background_np = train_dataset.materialize_by_indices(bg_idx)
			target_idx = np.flatnonzero(score_window_anomaly_mask).astype(np.int64, copy=False)
			target_np = score_dataset.materialize_by_indices(target_idx)
			shap_values = _compute_shap_values_temporal(model, background_np, target_np, cfg.score_batch_size, device)
			for idx, feature_name in enumerate(dense_feature_names):
				result_df[f"shap_{feature_name}"] = shap_values[:, idx]
		else:
			for feature_name in dense_feature_names:
				result_df[f"shap_{feature_name}"] = pd.Series(dtype="float32")
		_log_step(12, "gerar explicabilidade shap", step_start, f"features_shap={len(dense_feature_names)}; atipicos={anomaly_count}")
		pbar.update(1)

		step_start = datetime.now()
		ordered_columns = OUTPUT_BASE_COLUMNS + [f"shap_{name}" for name in dense_feature_names]
		result_df = result_df.loc[:, [col for col in ordered_columns if col in result_df.columns]].copy()
		_persist_model(model, dense_feature_names, threshold, cfg, train_history)
		_save_outputs(result_df)
		_log_step(13, "persistir artefatos e saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH, DICT_ACCOUNT_PATH, DICT_UNIT_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH), _read_panel(SCORE_PATH)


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


def _normalize_category(value: Any, fill_auto: bool) -> str:
	if pd.isna(value):
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = str(value).strip()
	if not text:
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	return text


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = df["area_depto"].map(lambda x: _normalize_category(x, fill_auto=True))
	base_col = "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"
	if base_col not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
	df["mont_mi"] = pd.to_numeric(df[base_col], errors="coerce")
	df["sign"] = np.where(df["mont_mi"].ge(0) & df["mont_mi"].notna(), "positive", "negative")
	return df


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _prepare_scalar_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	matrix = np.column_stack(
		[
			_to_float32_feature(df[mont_z_col], fill_value=0.0),
			_to_float32_feature(df["tipo_doc_hot"], fill_value=0.0),
			_to_float32_feature(df["sin_data"], fill_value=0.0),
			_to_float32_feature(df["cos_data"], fill_value=0.0),
			_to_float32_feature(df["dias_ultimo"], fill_value=-1.0),
			_to_float32_feature(df["e_primeiro"], fill_value=0.0),
			_to_float32_feature(df["log1p_var_median_3m"], fill_value=0.0),
		]
	).astype(np.float32, copy=False)
	matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	return matrix, list(SCALAR_FEATURES)


def _load_embedding_dict(path: Path) -> dict[str, np.ndarray]:
	with open(path, "r", encoding="utf-8") as fp:
		payload = json.load(fp)
	raw_map = payload.get("category_to_vector", {})
	out: dict[str, np.ndarray] = {}
	for key, vector in raw_map.items():
		out[str(key)] = np.asarray(vector, dtype=np.float32)
	if OOV_TOKEN not in out:
		out[OOV_TOKEN] = np.zeros(EMBEDDING_DIM, dtype=np.float32)
	return out


def _map_embeddings(series: pd.Series, embedding_map: dict[str, np.ndarray], fill_auto: bool) -> np.ndarray:
	vectors: list[np.ndarray] = []
	oov_vec = embedding_map[OOV_TOKEN]
	for value in series:
		token = _normalize_category(value, fill_auto=fill_auto)
		vec = embedding_map.get(token)
		if vec is None:
			vec = oov_vec
		vectors.append(vec)
	return np.vstack(vectors).astype(np.float32, copy=False)


def _prepare_dense_matrix(
	df: pd.DataFrame,
	account_vectors: dict[str, np.ndarray],
	unit_vectors: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
	scalar_matrix, scalar_feature_names = _prepare_scalar_matrix(df)
	account_matrix = _map_embeddings(df["no_conta_5d"], account_vectors, fill_auto=False)
	unit_matrix = _map_embeddings(df["area_depto"], unit_vectors, fill_auto=True)
	dense = np.column_stack([scalar_matrix, account_matrix, unit_matrix]).astype(np.float32, copy=False)

	dense_feature_names = scalar_feature_names + [f"no_conta_5d_emb_{i}" for i in range(EMBEDDING_DIM)] + [
		f"area_depto_emb_{i}" for i in range(EMBEDDING_DIM)
	]
	return dense, dense_feature_names


def _build_sliding_windows(df: pd.DataFrame, sequence_length: int) -> SlidingWindowSpec:
	if len(df) == 0:
		return SlidingWindowSpec(
			sorted_row_idx=np.empty((0,), dtype=np.int64),
			endpoint_sorted_pos=np.empty((0,), dtype=np.int64),
			endpoint_row_idx=np.empty((0,), dtype=np.int64),
			sequence_length=int(sequence_length),
		)

	work = pl.DataFrame(
		{
			"emp": df["emp"].astype(str).tolist(),
			"no_conta_5d": df["no_conta_5d"].astype(str).tolist(),
			"area_depto": df["area_depto"].astype(str).tolist(),
			"data_lancto": pd.to_datetime(df["data_lancto"], errors="coerce").tolist(),
			"id": df["id"].astype(str).tolist(),
			"_row_idx": np.arange(len(df), dtype=np.int64),
		}
	)

	work = work.sort(["emp", "no_conta_5d", "area_depto", "data_lancto", "id"]).with_row_index("_sorted_pos")
	work = work.with_columns(pl.int_range(0, pl.len()).over(["emp", "no_conta_5d", "area_depto"]).alias("_pos_in_group"))

	endpoints = work.filter(pl.col("_pos_in_group") >= (sequence_length - 1)).select(["_sorted_pos", "_row_idx"])
	if endpoints.height == 0:
		return SlidingWindowSpec(
			sorted_row_idx=work["_row_idx"].to_numpy().astype(np.int64, copy=False),
			endpoint_sorted_pos=np.empty((0,), dtype=np.int64),
			endpoint_row_idx=np.empty((0,), dtype=np.int64),
			sequence_length=int(sequence_length),
		)

	sorted_row_idx = work["_row_idx"].to_numpy().astype(np.int64, copy=False)
	endpoint_sorted_pos = endpoints["_sorted_pos"].to_numpy().astype(np.int64, copy=False)
	endpoint_row_idx = endpoints["_row_idx"].to_numpy().astype(np.int64, copy=False)

	return SlidingWindowSpec(
		sorted_row_idx=sorted_row_idx,
		endpoint_sorted_pos=endpoint_sorted_pos,
		endpoint_row_idx=endpoint_row_idx,
		sequence_length=int(sequence_length),
	)


def _train_model(
	model: TcnAutoencoder,
	train_dataset: SlidingWindowDataset,
	val_dataset: SlidingWindowDataset,
	cfg: Any,
	device: torch.device,
	logger: Any,
	total_steps: int,
) -> dict[str, Any]:
	optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
	criterion = nn.MSELoss(reduction="mean")
	use_pin_memory = device.type != "cpu"
	use_persistent_workers = cfg.train_num_workers > 0

	train_loader = DataLoader(
		train_dataset,
		batch_size=cfg.batch_size,
		shuffle=True,
		num_workers=cfg.train_num_workers,
		pin_memory=use_pin_memory,
		persistent_workers=use_persistent_workers,
		collate_fn=train_dataset.collate_endpoints,
	)
	val_loader = DataLoader(
		val_dataset,
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=cfg.train_num_workers,
		pin_memory=use_pin_memory,
		persistent_workers=use_persistent_workers,
		collate_fn=val_dataset.collate_endpoints,
	)

	best_val = float("inf")
	best_epoch = 0
	best_state = None
	patience_counter = 0
	history: list[dict[str, float]] = []

	epoch_bar = tqdm(range(cfg.epochs), desc="Treinando TCN autoencoder", unit="epoca")
	for epoch in epoch_bar:
		epoch_start = datetime.now()

		model.train()
		train_loss_acc = 0.0
		train_batches = 0
		for x_batch in tqdm(
			train_loader,
			desc=f"Epoch {epoch + 1} treino",
			unit="batch",
			leave=False,
			disable=not cfg.batch_progress,
		):
			x_batch = x_batch.to(device, non_blocking=use_pin_memory)
			optimizer.zero_grad(set_to_none=True)
			recon = model(x_batch)
			loss = criterion(recon, x_batch)
			if not torch.isfinite(loss):
				continue
			loss.backward()
			if cfg.gradient_clip > 0:
				torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.gradient_clip))
			optimizer.step()
			train_loss_acc += float(loss.item())
			train_batches += 1
		train_loss = train_loss_acc / max(train_batches, 1)

		model.eval()
		val_loss_acc = 0.0
		val_batches = 0
		with torch.no_grad():
			for x_batch in tqdm(
				val_loader,
				desc=f"Epoch {epoch + 1} validacao",
				unit="batch",
				leave=False,
				disable=not cfg.batch_progress,
			):
				x_batch = x_batch.to(device, non_blocking=use_pin_memory)
				recon = model(x_batch)
				loss = criterion(recon, x_batch)
				if not torch.isfinite(loss):
					continue
				val_loss_acc += float(loss.item())
				val_batches += 1
		val_loss = val_loss_acc / max(val_batches, 1)

		current_lr = float(optimizer.param_groups[0]["lr"])
		epoch_bar.set_postfix_str(
			f"epoch={epoch + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={current_lr:.2e}"
		)
		if cfg.log_epoch_metrics:
			print(
				f"Epoch {epoch + 1}/{cfg.epochs} | train_loss={train_loss:.6f} | "
				f"val_loss={val_loss:.6f} | lr={current_lr:.2e}"
			)
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"8/{total_steps} - treinar autoencoder temporal - epoch {epoch + 1}/{cfg.epochs}",
			start_time=epoch_start,
			end_time=datetime.now(),
			result=f"epoch={epoch + 1}; train_loss={train_loss:.6f}; val_loss={val_loss:.6f}; lr={current_lr:.2e}",
		)

		history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

		if val_loss < best_val:
			best_val = val_loss
			best_epoch = epoch + 1
			best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			patience_counter = 0
		else:
			patience_counter += 1
			if patience_counter >= cfg.patience:
				break

	if best_state is not None:
		model.load_state_dict(best_state)

	return {
		"best_val_loss": float(best_val),
		"best_epoch": int(best_epoch),
		"epochs_ran": int(len(history)),
		"history": history,
	}


def _compute_reconstruction_errors(
	model: TcnAutoencoder,
	dataset: SlidingWindowDataset,
	batch_size: int,
	num_workers: int,
	device: torch.device,
	progress_desc: str,
) -> np.ndarray:
	if len(dataset) == 0:
		return np.empty((0,), dtype=np.float32)

	use_pin_memory = device.type != "cpu"
	use_persistent_workers = num_workers > 0
	loader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=use_pin_memory,
		persistent_workers=use_persistent_workers,
		collate_fn=dataset.collate_endpoints,
	)

	model.eval()
	errors = np.empty(len(dataset), dtype=np.float32)
	offset = 0
	with torch.no_grad():
		for x in tqdm(loader, desc=progress_desc, unit="lote", leave=False):
			x = x.to(device, non_blocking=use_pin_memory)
			recon = model(x)
			err = ((recon - x) ** 2).mean(dim=(1, 2))
			err_np = err.detach().cpu().numpy().astype(np.float32)
			batch_len = len(err_np)
			errors[offset : offset + batch_len] = err_np
			offset += batch_len
	return errors


def _calibrate_threshold(val_errors: np.ndarray, anomaly_significance_level: float) -> float:
	if len(val_errors) == 0:
		return float("inf")
	q = 1.0 - float(anomaly_significance_level)
	q = min(max(q, 0.0), 1.0)
	return float(np.quantile(val_errors, q=q))


def _compute_shap_values_temporal(
	model: TcnAutoencoder,
	background_np: np.ndarray,
	target_np: np.ndarray,
	batch_size: int,
	device: torch.device,
) -> np.ndarray:
	if len(target_np) == 0:
		return np.empty((0, background_np.shape[2]), dtype=np.float32)

	model.eval()
	wrapped = ReconstructionErrorTemporalModel(model).to(device)
	background_tensor = torch.from_numpy(background_np).to(device)
	explainer = shap.GradientExplainer(wrapped, background_tensor)

	chunks: list[np.ndarray] = []
	for start in tqdm(range(0, len(target_np), batch_size), desc="Calculando SHAP", unit="lote", leave=False):
		stop = min(start + batch_size, len(target_np))
		target_tensor = torch.from_numpy(target_np[start:stop]).to(device)
		shap_values = explainer.shap_values(target_tensor)
		arr = np.asarray(shap_values[0] if isinstance(shap_values, list) else shap_values, dtype=np.float32)

		if arr.ndim == 4 and arr.shape[-1] == 1:
			arr = arr[..., 0]
		if arr.ndim == 3:
			agg = np.mean(np.abs(arr), axis=1)
		elif arr.ndim == 4:
			agg = np.mean(np.abs(arr), axis=(1, 3))
		elif arr.ndim == 2:
			agg = np.abs(arr)
		else:
			raise RuntimeError(f"Formato inesperado de SHAP: ndim={arr.ndim}, shape={arr.shape}")

		chunks.append(agg.astype(np.float32, copy=False))

	return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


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


def _build_global_reference_stats(train_df: pd.DataFrame) -> tuple[float, float]:
	base_col = "mont_mi_w" if "mont_mi_w" in train_df.columns else "mont_mi"
	series = pd.to_numeric(train_df[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	model: TcnAutoencoder,
	feature_names: list[str],
	threshold: float,
	cfg: Any,
	train_history: dict[str, Any],
) -> None:
	MODELS_DIR.mkdir(parents=True, exist_ok=True)

	payload = {
		"state_dict": model.state_dict(),
		"feature_names": feature_names,
		"threshold": threshold,
		"config": asdict(cfg),
		"input_dim": int(model.input_dim),
		"sequence_length": int(model.sequence_length),
		"bottleneck_channels": int(model.bottleneck_channels),
		"bottleneck_time": int(model.bottleneck_time),
	}
	torch.save(payload, MODEL_PATH)

	meta = {
		"model_type": "TcnAutoencoder",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
			"score": str(SCORE_PATH),
			"dict_iqr": str(DICT_IQR_PATH),
			"dict_account": str(DICT_ACCOUNT_PATH),
			"dict_unit": str(DICT_UNIT_PATH),
		},
		"output_files": {
			"model": str(MODEL_PATH),
			"meta": str(MODEL_META_PATH),
			"csv": str(OUTPUT_CSV_PATH),
			"parquet": str(OUTPUT_PARQUET_PATH),
		},
		"config": asdict(cfg),
		"input_dim": int(model.input_dim),
		"feature_names": feature_names,
		"threshold": float(threshold),
		"threshold_source": "quantil de reconstruction error em painel_test",
		"train": train_history,
	}

	with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
		json.dump(meta, fp, ensure_ascii=True, indent=2)


def _save_outputs(df: pd.DataFrame) -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, OUTPUT_PARQUET_PATH, compression="zstd")

	csv_df = df.copy()
	if "data_lancto" in csv_df.columns:
		csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce")

	csv_df.to_csv(
		OUTPUT_CSV_PATH,
		sep=";",
		encoding="utf-8",
		index=False,
		decimal=",",
		date_format="%d/%m/%Y",
	)


def _seed_everything(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
	main()
