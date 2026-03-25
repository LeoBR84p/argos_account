from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import json
import os
import random
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import AUTO_TOKEN, EMBEDDING_DIM, FEATURE_ABS_CLIP, OOV_TOKEN, TCN_AUTOENCODER_CONFIG
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
	DICT_ACCOUNT_TCN_AUTOENCODER_PATH,
	DICT_IQR_PATH,
	DICT_UNIT_TCN_AUTOENCODER_PATH,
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
CHECKPOINT_PATH = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_checkpoint.pt")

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
		scalar_dim: int,
		account_vocab_size: int,
		unit_vocab_size: int,
		sequence_length: int,
		bottleneck_channels: int,
		bottleneck_time: int,
		kernel_size: int,
		dropout: float,
	) -> None:
		super().__init__()
		self.scalar_dim = int(scalar_dim)
		self.embedding_dim = int(EMBEDDING_DIM)
		self.account_embedding = nn.Embedding(account_vocab_size, self.embedding_dim)
		self.unit_embedding = nn.Embedding(unit_vocab_size, self.embedding_dim)
		self.input_dim = self.scalar_dim + (2 * self.embedding_dim)
		self.output_dim = self.scalar_dim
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
		self.out_conv = nn.Conv1d(64, self.output_dim, kernel_size=1)

	def compose_input(
		self,
		scalar_seq: torch.Tensor,
		account_idx_seq: torch.Tensor,
		unit_idx_seq: torch.Tensor,
	) -> torch.Tensor:
		account_vec = self.account_embedding(account_idx_seq)
		unit_vec = self.unit_embedding(unit_idx_seq)
		return torch.cat([scalar_seq, account_vec, unit_vec], dim=2)

	def encode(self, x_full_seq: torch.Tensor) -> torch.Tensor:
		x = x_full_seq.transpose(1, 2)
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

	def forward(
		self,
		scalar_seq: torch.Tensor,
		account_idx_seq: torch.Tensor,
		unit_idx_seq: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor]:
		x_full = self.compose_input(scalar_seq, account_idx_seq, unit_idx_seq)
		z = self.encode(x_full)
		recon = self.decode(z)
		return recon, scalar_seq

	def forward_dense(self, x_full_seq: torch.Tensor) -> torch.Tensor:
		z = self.encode(x_full_seq)
		return self.decode(z)


class ReconstructionErrorTemporalModel(nn.Module):
	def __init__(self, model: TcnAutoencoder) -> None:
		super().__init__()
		self.model = model

	def forward(self, x_full_seq: torch.Tensor) -> torch.Tensor:
		recon = self.model.forward_dense(x_full_seq)
		scalar_target = x_full_seq[:, :, : self.model.scalar_dim]
		return ((recon - scalar_target) ** 2).mean(dim=(1, 2), keepdim=True)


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


@dataclass(frozen=True)
class IndexVectorRef:
	path: Path
	shape: tuple[int]
	dtype: str


class SlidingWindowDataset(Dataset):
	def __init__(
		self,
		scalar_ref: DenseMatrixRef,
		account_idx_ref: IndexVectorRef,
		unit_idx_ref: IndexVectorRef,
		window_spec: SlidingWindowSpec,
	) -> None:
		self.scalar_ref = scalar_ref
		self.account_idx_ref = account_idx_ref
		self.unit_idx_ref = unit_idx_ref
		self.sorted_row_idx = window_spec.sorted_row_idx
		self.endpoint_sorted_pos = window_spec.endpoint_sorted_pos
		self.sequence_length = int(window_spec.sequence_length)
		self._window_offsets = np.arange(self.sequence_length, dtype=np.int64)
		self._scalar_matrix_cache: np.ndarray | None = None
		self._account_idx_cache: np.ndarray | None = None
		self._unit_idx_cache: np.ndarray | None = None

	def __len__(self) -> int:
		return int(self.endpoint_sorted_pos.shape[0])

	def __getitem__(self, index: int) -> int:
		return int(self.endpoint_sorted_pos[index])

	def __getstate__(self) -> dict[str, Any]:
		state = self.__dict__.copy()
		state["_scalar_matrix_cache"] = None
		state["_account_idx_cache"] = None
		state["_unit_idx_cache"] = None
		return state

	def _scalar_matrix(self) -> np.ndarray:
		if self._scalar_matrix_cache is None:
			self._scalar_matrix_cache = np.load(self.scalar_ref.path, mmap_mode="r")
		assert self._scalar_matrix_cache is not None
		return self._scalar_matrix_cache

	def _account_idx(self) -> np.ndarray:
		if self._account_idx_cache is None:
			self._account_idx_cache = np.load(self.account_idx_ref.path, mmap_mode="r")
		assert self._account_idx_cache is not None
		return self._account_idx_cache

	def _unit_idx(self) -> np.ndarray:
		if self._unit_idx_cache is None:
			self._unit_idx_cache = np.load(self.unit_idx_ref.path, mmap_mode="r")
		assert self._unit_idx_cache is not None
		return self._unit_idx_cache

	def materialize_by_endpoints(self, endpoint_sorted_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		if len(endpoint_sorted_pos) == 0:
			empty_scalar = np.empty((0, self.sequence_length, self.scalar_ref.feature_dim), dtype=np.float32)
			empty_idx = np.empty((0, self.sequence_length), dtype=np.int64)
			return empty_scalar, empty_idx, empty_idx

		scalar_matrix = self._scalar_matrix()
		account_idx = self._account_idx()
		unit_idx = self._unit_idx()

		window_starts = endpoint_sorted_pos - (self.sequence_length - 1)
		window_sorted_pos = window_starts[:, None] + self._window_offsets[None, :]
		window_row_idx = self.sorted_row_idx[window_sorted_pos]
		scalar_seq = scalar_matrix[window_row_idx].astype(np.float32, copy=False)
		account_seq = account_idx[window_row_idx].astype(np.int64, copy=False)
		unit_seq = unit_idx[window_row_idx].astype(np.int64, copy=False)
		return scalar_seq, account_seq, unit_seq

	def materialize_by_indices(self, sample_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		if len(sample_indices) == 0:
			empty_scalar = np.empty((0, self.sequence_length, self.scalar_ref.feature_dim), dtype=np.float32)
			empty_idx = np.empty((0, self.sequence_length), dtype=np.int64)
			return empty_scalar, empty_idx, empty_idx
		endpoints = self.endpoint_sorted_pos[sample_indices]
		return self.materialize_by_endpoints(endpoints)

	def collate_endpoints(self, batch_endpoints: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		endpoints_np = np.asarray(batch_endpoints, dtype=np.int64)
		scalar_np, account_np, unit_np = self.materialize_by_endpoints(endpoints_np)
		return torch.from_numpy(scalar_np), torch.from_numpy(account_np), torch.from_numpy(unit_np)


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


def _save_index_vector_to_npy(name: str, vector: np.ndarray) -> IndexVectorRef:
	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	path = MODELS_DIR / f"{name}.npy"
	np.save(path, vector, allow_pickle=False)
	return IndexVectorRef(path=path, shape=(int(vector.shape[0]),), dtype=str(vector.dtype))


def main() -> None:
	cfg = TCN_AUTOENCODER_CONFIG
	thread_info = _configure_torch_threads()
	_seed_everything(cfg.random_state)
	device = torch.device(cfg.device)
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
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
		account_vocab, unit_vocab = _build_vocabs_from_train(train_df)
		_log_step(4, "construir vocabularios", step_start, f"account_vocab={len(account_vocab)}; unit_vocab={len(unit_vocab)}")
		pbar.update(1)

		step_start = datetime.now()
		x_train_scalar, scalar_feature_names = _prepare_scalar_matrix(train_df)
		x_test_scalar, _ = _prepare_scalar_matrix(test_df)
		x_score_scalar, _ = _prepare_scalar_matrix(score_df)

		train_account_idx = _map_category_to_index(train_df["no_conta_5d"], account_vocab, fill_auto=False)
		test_account_idx = _map_category_to_index(test_df["no_conta_5d"], account_vocab, fill_auto=False)
		score_account_idx = _map_category_to_index(score_df["no_conta_5d"], account_vocab, fill_auto=False)

		train_unit_idx = _map_category_to_index(train_df["area_depto"], unit_vocab, fill_auto=True)
		test_unit_idx = _map_category_to_index(test_df["area_depto"], unit_vocab, fill_auto=True)
		score_unit_idx = _map_category_to_index(score_df["area_depto"], unit_vocab, fill_auto=True)

		train_scalar_ref = _save_dense_matrix_to_npy("tcnautoencoder_train_scalar", x_train_scalar)
		test_scalar_ref = _save_dense_matrix_to_npy("tcnautoencoder_test_scalar", x_test_scalar)
		score_scalar_ref = _save_dense_matrix_to_npy("tcnautoencoder_score_scalar", x_score_scalar)

		train_account_ref = _save_index_vector_to_npy("tcnautoencoder_train_account_idx", train_account_idx)
		test_account_ref = _save_index_vector_to_npy("tcnautoencoder_test_account_idx", test_account_idx)
		score_account_ref = _save_index_vector_to_npy("tcnautoencoder_score_account_idx", score_account_idx)

		train_unit_ref = _save_index_vector_to_npy("tcnautoencoder_train_unit_idx", train_unit_idx)
		test_unit_ref = _save_index_vector_to_npy("tcnautoencoder_test_unit_idx", test_unit_idx)
		score_unit_ref = _save_index_vector_to_npy("tcnautoencoder_score_unit_idx", score_unit_idx)

		del x_train_scalar, x_test_scalar, x_score_scalar
		del train_account_idx, test_account_idx, score_account_idx
		del train_unit_idx, test_unit_idx, score_unit_idx

		_log_step(5, "montar matrizes escalares e indices", step_start, f"features={len(scalar_feature_names)}")
		pbar.update(1)

		step_start = datetime.now()
		train_windows = _build_sliding_windows(train_df, cfg.sequence_length)
		test_windows = _build_sliding_windows(test_df, cfg.sequence_length)
		score_windows = _build_sliding_windows(score_df, cfg.sequence_length)
		score_group_sizes = score_df.groupby(["emp", "no_conta_5d", "area_depto"], dropna=False, observed=False).size()
		score_groups_total = int(score_group_sizes.shape[0])
		score_groups_excluded = int((score_group_sizes < int(cfg.sequence_length)).sum())
		train_dataset = SlidingWindowDataset(train_scalar_ref, train_account_ref, train_unit_ref, train_windows)
		test_dataset = SlidingWindowDataset(test_scalar_ref, test_account_ref, test_unit_ref, test_windows)
		score_dataset = SlidingWindowDataset(score_scalar_ref, score_account_ref, score_unit_ref, score_windows)
		_log_step(
			6,
			"construir janelas temporais",
			step_start,
			(
				f"train_windows={train_windows.count}; test_windows={test_windows.count}; score_windows={score_windows.count}; "
				f"{score_groups_excluded} contas excluidas do score TCN por sequencia insuficiente (< {cfg.sequence_length} lancamentos) "
				f"em {score_groups_total} grupos"
			),
		)
		pbar.update(1)

		if train_windows.count == 0 or test_windows.count == 0:
			raise RuntimeError("Janelas insuficientes para treino/validacao. Verifique sequence_length e cardinalidade dos grupos.")

		step_start = datetime.now()
		model = TcnAutoencoder(
			scalar_dim=train_scalar_ref.feature_dim,
			account_vocab_size=len(account_vocab),
			unit_vocab_size=len(unit_vocab),
			sequence_length=cfg.sequence_length,
			bottleneck_channels=cfg.bottleneck_channels,
			bottleneck_time=cfg.bottleneck_time,
			kernel_size=cfg.kernel_size,
			dropout=cfg.dropout,
		).to(device)
		if cfg.device == "cuda":
			try:
				model = torch.compile(model, mode="default")
			except Exception:
				pass
		_log_step(
			7,
			"inicializar modelo",
			step_start,
			f"input_dim={model.input_dim}; torch_threads={thread_info['num_threads']}; torch_interop={thread_info['num_interop_threads']}",
		)
		pbar.update(1)

		step_start = datetime.now()
		train_history = _train_model(model, train_dataset, test_dataset, cfg, device, logger, total_steps)
		_log_step(
			8,
			"treinar autoencoder temporal",
			step_start,
			(
				f"epochs_ran={train_history['epochs_ran']}; "
				f"best_epoch={train_history['best_epoch']}; "
				f"best_val_loss={train_history['best_val_loss']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		val_errors = _compute_reconstruction_errors(model, test_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro validacao")
		threshold = _calibrate_threshold(val_errors, cfg.anomaly_significance_level)
		_log_step(9, "calibrar threshold", step_start, f"threshold={threshold:.6f}")
		pbar.update(1)

		step_start = datetime.now()
		score_errors = _compute_reconstruction_errors(model, score_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro score")
		score_window_anomaly_mask = score_errors > threshold
		score_window_anomaly_count = int(score_window_anomaly_mask.sum())
		all_stats = _compute_degree_stats(score_errors)
		anomaly_stats = _compute_degree_stats(score_errors[score_window_anomaly_mask])
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="tcnautoencoder",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_degree": float(threshold),
				"score_windows": int(score_errors.shape[0]),
				"anomaly_windows": int(score_window_anomaly_count),
				"score_rows": int(len(score_df)),
				"anomaly_rows": int(score_window_anomaly_count),
			},
		)
		row_error = np.full(len(score_df), np.nan, dtype=np.float32)
		row_error[score_windows.endpoint_row_idx] = score_errors
		row_anomaly_mask = np.zeros(len(score_df), dtype=bool)
		row_anomaly_mask[score_windows.endpoint_row_idx] = score_window_anomaly_mask
		anomaly_count = int(row_anomaly_mask.sum())
		_log_step(
			10,
			"aplicar score no painel",
			step_start,
			(
				f"atipicos={anomaly_count}; "
				f"threshold_degree={threshold:.6f}; "
				f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
				f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
			),
		)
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
			shap_feature_names = list(scalar_feature_names)
			bg_idx = np.random.default_rng(cfg.random_state).choice(
				train_windows.count,
				size=min(cfg.shap_sample, train_windows.count),
				replace=False,
			)
			bg_scalar, bg_account, bg_unit = train_dataset.materialize_by_indices(bg_idx)
			target_idx = np.flatnonzero(score_window_anomaly_mask).astype(np.int64, copy=False)
			tg_scalar, tg_account, tg_unit = score_dataset.materialize_by_indices(target_idx)

			with torch.no_grad():
				bg_x_full = model.compose_input(
					torch.from_numpy(bg_scalar).to(device),
					torch.from_numpy(bg_account).to(device),
					torch.from_numpy(bg_unit).to(device),
				).detach().cpu().numpy().astype(np.float32)
				tg_x_full = model.compose_input(
					torch.from_numpy(tg_scalar).to(device),
					torch.from_numpy(tg_account).to(device),
					torch.from_numpy(tg_unit).to(device),
				).detach().cpu().numpy().astype(np.float32)
			shap_values, shap_peak_timestep, shap_peak_contribution = _compute_shap_values_temporal(
				model,
				bg_x_full,
				tg_x_full,
				cfg.score_batch_size,
				device,
			)
			shap_values = shap_values[:, : len(shap_feature_names)]
			result_df["shap_peak_timestep"] = shap_peak_timestep
			result_df["shap_peak_contribution"] = shap_peak_contribution
			for idx, feature_name in enumerate(shap_feature_names):
				result_df[f"shap_{feature_name}"] = shap_values[:, idx]
		else:
			shap_feature_names = list(scalar_feature_names)
			result_df["shap_peak_timestep"] = pd.Series(dtype="int32")
			result_df["shap_peak_contribution"] = pd.Series(dtype="float32")
			for feature_name in shap_feature_names:
				result_df[f"shap_{feature_name}"] = pd.Series(dtype="float32")
		_log_step(12, "gerar explicabilidade shap", step_start, f"features_shap={len(shap_feature_names)}; atipicos={anomaly_count}")
		pbar.update(1)

		step_start = datetime.now()
		ordered_columns = OUTPUT_BASE_COLUMNS + ["shap_peak_timestep", "shap_peak_contribution"] + [f"shap_{name}" for name in shap_feature_names]
		result_df = result_df.loc[:, [col for col in ordered_columns if col in result_df.columns]].copy()
		_save_embedding_dict(
			DICT_ACCOUNT_TCN_AUTOENCODER_PATH,
			"no_conta_5d",
			account_vocab,
			model.account_embedding.weight.detach().cpu().numpy(),
		)
		_save_embedding_dict(
			DICT_UNIT_TCN_AUTOENCODER_PATH,
			"area_depto",
			unit_vocab,
			model.unit_embedding.weight.detach().cpu().numpy(),
		)
		_persist_model(model, shap_feature_names, threshold, cfg, train_history)
		_save_outputs(result_df)
		_log_step(13, "persistir artefatos e saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH]:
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


def _build_vocabs_from_train(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
	account_tokens = train_df["no_conta_5d"].map(lambda x: _normalize_category(x, fill_auto=False)).astype(str)
	unit_tokens = train_df["area_depto"].map(lambda x: _normalize_category(x, fill_auto=True)).astype(str)

	account_unique = sorted(set(account_tokens.tolist()))
	unit_unique = sorted(set(unit_tokens.tolist()) | {AUTO_TOKEN})

	account_vocab = {OOV_TOKEN: 0}
	for idx, token in enumerate(account_unique, start=1):
		if token != OOV_TOKEN:
			account_vocab[token] = idx

	unit_vocab = {OOV_TOKEN: 0}
	for idx, token in enumerate(unit_unique, start=1):
		if token != OOV_TOKEN:
			unit_vocab[token] = idx

	return account_vocab, unit_vocab


def _map_category_to_index(series: pd.Series, vocab: dict[str, int], fill_auto: bool) -> np.ndarray:
	normalized = series.map(lambda x: _normalize_category(x, fill_auto=fill_auto)).astype(str)
	mapped = normalized.map(lambda token: vocab.get(token, vocab[OOV_TOKEN]))
	return mapped.to_numpy(dtype=np.int64, copy=False)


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
	def _capture_rng_state() -> dict[str, Any]:
		return {
			"python_random_state": random.getstate(),
			"numpy_random_state": np.random.get_state(),
			"torch_random_state": torch.get_rng_state(),
			"torch_cuda_random_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
		}

	def _restore_rng_state(rng_state: dict[str, Any] | None) -> None:
		if not rng_state:
			return
		python_state = rng_state.get("python_random_state")
		numpy_state = rng_state.get("numpy_random_state")
		torch_state = rng_state.get("torch_random_state")
		torch_cuda_state_all = rng_state.get("torch_cuda_random_state_all")
		if python_state is not None:
			random.setstate(python_state)
		if numpy_state is not None:
			np.random.set_state(numpy_state)
		if torch_state is not None:
			torch.set_rng_state(torch_state)
		if torch_cuda_state_all is not None and torch.cuda.is_available():
			torch.cuda.set_rng_state_all(torch_cuda_state_all)

	def _save_checkpoint(
		epoch_idx: int,
		best_val_loss: float,
		best_epoch_idx: int,
		patience: int,
		history_state: list[dict[str, float]],
		best_model_state: dict[str, torch.Tensor] | None,
	) -> None:
		checkpoint_payload = {
			"created_at": datetime.now().isoformat(timespec="seconds"),
			"checkpoint_version": 1,
			"epoch": int(epoch_idx),
			"epochs_target": int(cfg.epochs),
			"best_val_loss": float(best_val_loss),
			"best_epoch": int(best_epoch_idx),
			"patience_counter": int(patience),
			"model_state_dict": model.state_dict(),
			"optimizer_state_dict": optimizer.state_dict(),
			"scheduler_state_dict": scheduler.state_dict(),
			"best_state_dict": best_model_state,
			"history": history_state,
			"config": asdict(cfg),
			"device": str(device),
			"train_windows": int(len(train_dataset)),
			"val_windows": int(len(val_dataset)),
			"rng_state": _capture_rng_state(),
		}
		CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
		temp_checkpoint_path = CHECKPOINT_PATH.with_suffix(CHECKPOINT_PATH.suffix + ".tmp")
		torch.save(checkpoint_payload, temp_checkpoint_path)
		os.replace(temp_checkpoint_path, CHECKPOINT_PATH)

	optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
	scheduler = ReduceLROnPlateau(
		optimizer,
		mode="min",
		factor=float(cfg.scheduler_factor),
		patience=int(cfg.scheduler_patience),
	)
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
	best_state: dict[str, torch.Tensor] | None = None
	patience_counter = 0
	history: list[dict[str, float]] = []
	start_epoch = 0

	if CHECKPOINT_PATH.exists():
		try:
			checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
			model_state_dict = checkpoint.get("model_state_dict")
			optimizer_state_dict = checkpoint.get("optimizer_state_dict")
			scheduler_state_dict = checkpoint.get("scheduler_state_dict")
			if model_state_dict is not None and optimizer_state_dict is not None:
				model.load_state_dict(model_state_dict)
				optimizer.load_state_dict(optimizer_state_dict)
				if scheduler_state_dict is not None:
					scheduler.load_state_dict(scheduler_state_dict)
				last_epoch = int(checkpoint.get("epoch", -1))
				start_epoch = max(0, last_epoch + 1)
				best_val = float(checkpoint.get("best_val_loss", float("inf")))
				best_epoch = int(checkpoint.get("best_epoch", 0))
				best_state = checkpoint.get("best_state_dict")
				patience_counter = int(checkpoint.get("patience_counter", 0))
				history = list(checkpoint.get("history", []))
				_restore_rng_state(checkpoint.get("rng_state"))
				if start_epoch < cfg.epochs:
					print(f"Checkpoint carregado de {CHECKPOINT_PATH}. Retomando na epoca {start_epoch + 1}/{cfg.epochs}.")
				else:
					print(f"Checkpoint carregado de {CHECKPOINT_PATH}. Treino ja concluiu {start_epoch} epocas alvo.")
		except Exception as exc:
			print(f"Falha ao carregar checkpoint {CHECKPOINT_PATH}: {exc}. Iniciando treino do zero.")
			start_epoch = 0
			best_val = float("inf")
			best_epoch = 0
			best_state = None
			patience_counter = 0
			history = []

	epoch_bar = tqdm(range(start_epoch, cfg.epochs), desc="Treinando TCN autoencoder", unit="epoca")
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
			scalar_batch, account_batch, unit_batch = x_batch
			scalar_batch = scalar_batch.to(device, non_blocking=use_pin_memory)
			account_batch = account_batch.to(device, non_blocking=use_pin_memory)
			unit_batch = unit_batch.to(device, non_blocking=use_pin_memory)
			optimizer.zero_grad(set_to_none=True)
			recon, target = model(scalar_batch, account_batch, unit_batch)
			loss = criterion(recon, target)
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
				scalar_batch, account_batch, unit_batch = x_batch
				scalar_batch = scalar_batch.to(device, non_blocking=use_pin_memory)
				account_batch = account_batch.to(device, non_blocking=use_pin_memory)
				unit_batch = unit_batch.to(device, non_blocking=use_pin_memory)
				recon, target = model(scalar_batch, account_batch, unit_batch)
				loss = criterion(recon, target)
				if not torch.isfinite(loss):
					continue
				val_loss_acc += float(loss.item())
				val_batches += 1
		val_loss = val_loss_acc / max(val_batches, 1)
		scheduler.step(val_loss)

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

		_save_checkpoint(
			epoch_idx=epoch,
			best_val_loss=best_val,
			best_epoch_idx=best_epoch,
			patience=patience_counter,
			history_state=history,
			best_model_state=best_state,
		)

		if patience_counter >= cfg.patience:
			break

	if best_state is not None:
		model.load_state_dict(best_state)

	if CHECKPOINT_PATH.exists():
		try:
			CHECKPOINT_PATH.unlink()
		except OSError as exc:
			print(f"Aviso: nao foi possivel remover checkpoint {CHECKPOINT_PATH}: {exc}")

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
		for scalar_x, account_x, unit_x in tqdm(loader, desc=progress_desc, unit="lote", leave=False):
			scalar_x = scalar_x.to(device, non_blocking=use_pin_memory)
			account_x = account_x.to(device, non_blocking=use_pin_memory)
			unit_x = unit_x.to(device, non_blocking=use_pin_memory)
			recon, target = model(scalar_x, account_x, unit_x)
			err = ((recon - target) ** 2).mean(dim=(1, 2))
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


def _compute_degree_stats(values: np.ndarray) -> dict[str, float]:
	if values.size == 0:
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
	arr = np.asarray(values, dtype=np.float64)
	return {
		"count": float(arr.size),
		"mean": float(arr.mean()),
		"std": float(arr.std()),
		"p50": float(np.quantile(arr, 0.50)),
		"p90": float(np.quantile(arr, 0.90)),
		"p95": float(np.quantile(arr, 0.95)),
		"p99": float(np.quantile(arr, 0.99)),
		"max": float(arr.max()),
	}


def _compute_shap_values_temporal(
	model: TcnAutoencoder,
	background_np: np.ndarray,
	target_np: np.ndarray,
	batch_size: int,
	device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	if len(target_np) == 0:
		return (
			np.empty((0, background_np.shape[2]), dtype=np.float32),
			np.empty((0,), dtype=np.int32),
			np.empty((0,), dtype=np.float32),
		)

	model.eval()
	wrapped = ReconstructionErrorTemporalModel(model).to(device)
	background_tensor = torch.from_numpy(background_np).to(device)
	explainer = shap.GradientExplainer(wrapped, background_tensor)

	chunks: list[np.ndarray] = []
	peak_timestep_chunks: list[np.ndarray] = []
	peak_contribution_chunks: list[np.ndarray] = []
	for start in tqdm(range(0, len(target_np), batch_size), desc="Calculando SHAP", unit="lote", leave=False):
		stop = min(start + batch_size, len(target_np))
		target_tensor = torch.from_numpy(target_np[start:stop]).to(device)
		shap_values = explainer.shap_values(target_tensor)
		arr = np.asarray(shap_values[0] if isinstance(shap_values, list) else shap_values, dtype=np.float32)

		if arr.ndim == 4 and arr.shape[-1] == 1:
			arr = arr[..., 0]
		if arr.ndim == 3:
			temporal_contrib = np.mean(np.abs(arr), axis=2)
			peak_idx = np.argmax(temporal_contrib, axis=1).astype(np.int32, copy=False)
			peak_val = temporal_contrib[np.arange(temporal_contrib.shape[0]), peak_idx].astype(np.float32, copy=False)
			agg = np.mean(np.abs(arr), axis=1)
		elif arr.ndim == 4:
			temporal_contrib = np.mean(np.abs(arr), axis=(2, 3))
			peak_idx = np.argmax(temporal_contrib, axis=1).astype(np.int32, copy=False)
			peak_val = temporal_contrib[np.arange(temporal_contrib.shape[0]), peak_idx].astype(np.float32, copy=False)
			agg = np.mean(np.abs(arr), axis=(1, 3))
		elif arr.ndim == 2:
			agg = np.abs(arr)
			peak_idx = np.zeros((arr.shape[0],), dtype=np.int32)
			peak_val = np.max(np.abs(arr), axis=1).astype(np.float32, copy=False)
		else:
			raise RuntimeError(f"Formato inesperado de SHAP: ndim={arr.ndim}, shape={arr.shape}")

		chunks.append(agg.astype(np.float32, copy=False))
		peak_timestep_chunks.append(peak_idx)
		peak_contribution_chunks.append(peak_val)

	return (
		np.concatenate(chunks, axis=0).astype(np.float32, copy=False),
		np.concatenate(peak_timestep_chunks, axis=0).astype(np.int32, copy=False),
		np.concatenate(peak_contribution_chunks, axis=0).astype(np.float32, copy=False),
	)


def _vector_key(vector: np.ndarray) -> str:
	return "|".join(f"{float(v):.8f}" for v in vector.tolist())


def _save_embedding_dict(path: Path, field: str, vocab: dict[str, int], embedding_weights: np.ndarray) -> None:
	index_to_category = {int(idx): category for category, idx in vocab.items()}
	category_to_vector: dict[str, list[float]] = {}
	vector_to_category: dict[str, str] = {}

	for idx, vector in enumerate(embedding_weights):
		category = index_to_category.get(idx, OOV_TOKEN)
		vector_list = [float(x) for x in vector.tolist()]
		category_to_vector[category] = vector_list
		vector_to_category[_vector_key(vector)] = category

	payload = {
		"meta": {
			"field": field,
			"embedding_dim": int(embedding_weights.shape[1]),
			"total_categories": int(len(vocab)),
			"oov_token": OOV_TOKEN,
			"auto_token": AUTO_TOKEN,
			"created_at": datetime.now().isoformat(timespec="seconds"),
		},
		"category_to_index": vocab,
		"index_to_category": {str(idx): category for category, idx in vocab.items()},
		"category_to_vector": category_to_vector,
		"vector_to_category": vector_to_category,
	}

	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as fp:
		json.dump(payload, fp, ensure_ascii=True, indent=2)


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
		"scalar_dim": int(model.scalar_dim),
		"embedding_dim": int(model.embedding_dim),
		"input_dim": int(model.input_dim),
		"output_dim": int(model.output_dim),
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
			"dict_account": str(DICT_ACCOUNT_TCN_AUTOENCODER_PATH),
			"dict_unit": str(DICT_UNIT_TCN_AUTOENCODER_PATH),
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
