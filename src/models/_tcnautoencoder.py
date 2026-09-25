from __future__ import annotations

from dataclasses import asdict, dataclass
from dataclasses import replace as dataclass_replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import copy
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
import traceback

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from config import AUTO_TOKEN, EMBEDDING_DIM, FEATURE_ABS_CLIP, OOV_TOKEN, TCN_AUTOENCODER_CONFIG, TCN_OOV_TRAIN_RATE
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
	DICT_ACCOUNT_TCN_AUTOENCODER_PATH,
	DICT_IQR_PATH,
	DICT_UNIT_TCN_AUTOENCODER_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
	TCN_AUTOENCODER_META_PATH,
	TCN_AUTOENCODER_MODEL_PATH,
	TCN_AUTOENCODER_OUTPUT_CSV_PATH,
	TCN_AUTOENCODER_OUTPUT_PARQUET_PATH,
)

# Versao do esquema do artefato para o modo score-only (o score-only exige versao >= a atual):
#   1 = global_avg/global_median/threshold/shap_background persistidos;
#   2 = alem do esquema 1, feature_mean/feature_std (padronizacao por feature);
#   3 = montante sempre de mont_mi_z (valor bruto na regua do treino) nos tres paineis, erro por linha
#       (posicao da linha na janela) no threshold e no score, embedding OOV treinado e referencias em mont_mi bruto;
#   4 = mont_mi_z entra como sign(z)*log1p(|z|) (amount_transform="signed_log1p") e fica fora da padronizacao
#       (feature_mean=0, feature_std=1 nessa coluna).
SCORE_ONLY_SCHEMA_VERSION = 4
# Versao do checkpoint de treino: 2 = com fingerprint (dados + config de treino + esquema); checkpoints sem
# fingerprint ou com fingerprint diferente sao ignorados (treino do zero).
CHECKPOINT_SCHEMA_VERSION = 2
# Versao do cache de pre-processamento (2 = sem scalar_source_columns, com contagens de grupos curtos por painel;
# 3 = matrizes .npy com mont_mi_z em signed_log1p e fora da padronizacao;
# 4 = so train/test: fingerprint, matrizes, janelas e contagens nao dependem do painel_score).
PREPROC_CACHE_VERSION = 4
# Fracao de janelas de treino cujos indices de conta e de area (independentemente) sao trocados pelo indice OOV
# a cada lote, para o embedding OOV aprender "conta/area desconhecida" (no score, contas novas caem em OOV).
# A troca vale para a janela inteira, pois conta e area sao constantes dentro de um grupo. Gerador com semente
# fixa (random_state + 1), salvo no checkpoint. Nao se aplica a validacao nem ao score.
OOV_TRAIN_RATE = TCN_OOV_TRAIN_RATE  # config.py
OOV_INDEX = 0
# Coluna de montante usada como primeira feature escalar nos tres paineis (contrato de features): valor bruto
# padronizado pela regua do painel_train (media/desvio do winsorizado). O modelo ve as caudas naturais no treino
# e o threshold (quantil da validacao) fica na mesma escala do score.
AMOUNT_FEATURE_COLUMN = "mont_mi_z"
# mont_mi_z ja vem padronizado pela regua robusta (winsorizada) do painel_train; caudas contabeis (|z| em milhares)
# dominariam o MSE e inflariam o desvio bruto. Na entrada vira sign(z)*log1p(|z|) (monotona, preserva o sinal e
# comprime so a cauda) e fica fora de feature_mean/feature_std (identidade). Mesma transformacao no treino,
# validacao, score, score-only, background/explicacao SHAP e alvo do denoising (tudo sai de _prepare_scalar_matrix).
AMOUNT_TRANSFORM = "signed_log1p"
# Base das referencias de saida (sign, avg/median globais), a mesma do dict_iqr: montante bruto.
REFERENCE_BASE_COLUMN = "mont_mi"

# polars e shap são importados de forma lazy nas únicas funções que os utilizam
# (_build_sliding_windows e _compute_shap_values_temporal) para reduzir o tempo de
# inicialização do módulo em ambientes onde DLLs de extensão são carregados lentamente
# (ex: caminho OneDrive com varredura por antivírus).


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = TCN_AUTOENCODER_MODEL_PATH
MODEL_META_PATH = TCN_AUTOENCODER_META_PATH
OUTPUT_CSV_PATH = TCN_AUTOENCODER_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = TCN_AUTOENCODER_OUTPUT_PARQUET_PATH
CHECKPOINT_PATH = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_checkpoint.pt")
PREPROC_CACHE_PATH = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_preproc_cache.json")
TRAIN_WINDOWS_NPZ_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_train_windows.npz"
TEST_WINDOWS_NPZ_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_test_windows.npz"
# Janelas de score do cache ate a versao 3 (hoje so removidas por _save_preproc_cache; o score usa diretorio temporario).
SCORE_WINDOWS_NPZ_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_score_windows.npz"

# Canonical base names for all .npy artifact files written/read by this module.
# Using constants here ensures _load_preproc_cache existence checks and the
# main() save calls always reference the same filenames.
_TRAIN_SCALAR_NAME  = "tcnautoencoder_train_scalar"
_TEST_SCALAR_NAME   = "tcnautoencoder_test_scalar"
_SCORE_SCALAR_NAME  = "tcnautoencoder_score_scalar"
_TRAIN_ACCOUNT_NAME = "tcnautoencoder_train_account_idx"
_TEST_ACCOUNT_NAME  = "tcnautoencoder_test_account_idx"
_SCORE_ACCOUNT_NAME = "tcnautoencoder_score_account_idx"
_TRAIN_UNIT_NAME    = "tcnautoencoder_train_unit_idx"
_TEST_UNIT_NAME     = "tcnautoencoder_test_unit_idx"
_SCORE_UNIT_NAME    = "tcnautoencoder_score_unit_idx"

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
		]
	)
)


class TemporalResidualBlock(nn.Module):
	"""Bloco residual convolucional 1-D dilatado de duas camadas com normalização por batch.

	Aplica duas passagens Conv1d→BN→ReLU→Dropout com uma conexão de atalho da entrada,
	produzindo saída com o mesmo formato da entrada. O padding e simetrico
	(``(kernel_size - 1) * dilation // 2`` de cada lado), logo a convolucao NAO e causal:
	cada passo ve vizinhos passados e futuros dentro da janela. Exige ``kernel_size`` impar.

	Args:
		channels: Número de canais de entrada e saída (o bloco preserva a dimensão de canais).
		kernel_size: Tamanho do kernel para as duas camadas convolucionais.
		dilation: Fator de dilatação aplicado às duas convoluções.
		dropout: Probabilidade de dropout aplicada após cada ativação.
	"""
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
	"""Autoencoder de Rede Convolucional Temporal (TCN) para detecção de anomalias em séries temporais.

	Codifica uma janela deslizante de features escalares junto com embeddings aprendidos
	para conta contábil e unidade organizacional em um gargalo compacto, depois decodifica
	de volta para a sequência escalar. O erro de reconstrução orienta a pontuação de anomalias.

	Todas as convolucoes usam padding simetrico derivado de ``kernel_size`` (``(k - 1) // 2``),
	portanto a rede nao e causal dentro da janela. O comprimento temporal apos o encoder e
	``ceil(ceil(T / 3) / 2)`` (dois downsamplings com stride 3 e 2) e e levado a ``bottleneck_time``
	por pooling adaptativo (que expande quando ``bottleneck_time`` e maior que esse comprimento).
	O ``__init__`` executa um forward com tensor dummy para validar as formas.

	Args:
		scalar_dim: Número de features escalares de entrada por passo de tempo.
		account_vocab_size: Tamanho do vocabulário para o embedding de código de conta.
		unit_vocab_size: Tamanho do vocabulário para o embedding de unidade organizacional.
		sequence_length: Número de passos de tempo em cada janela deslizante.
		bottleneck_channels: Profundidade de canais do gargalo latente.
		bottleneck_time: Comprimento temporal do gargalo latente após pooling adaptativo.
		kernel_size: Tamanho (impar) do kernel compartilhado entre todas as camadas convolucionais.
		dropout: Probabilidade de dropout usada em toda a rede.
	"""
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
		kernel_size = int(kernel_size)
		if kernel_size < 1 or kernel_size % 2 == 0:
			raise ValueError(
				f"kernel_size deve ser impar e positivo para preservar o comprimento temporal com padding simetrico (recebido {kernel_size})."
			)
		same_padding = (kernel_size - 1) // 2
		self.scalar_dim = int(scalar_dim)
		self.embedding_dim = int(EMBEDDING_DIM)
		self.account_embedding = nn.Embedding(account_vocab_size, self.embedding_dim)
		self.unit_embedding = nn.Embedding(unit_vocab_size, self.embedding_dim)
		self.input_dim = self.scalar_dim + (2 * self.embedding_dim)
		self.output_dim = self.scalar_dim
		self.sequence_length = int(sequence_length)
		self.bottleneck_channels = int(bottleneck_channels)
		self.bottleneck_time = int(bottleneck_time)
		self.kernel_size = kernel_size

		self.stem = nn.Sequential(
			nn.Conv1d(self.input_dim, 64, kernel_size=1),
			nn.BatchNorm1d(64),
			nn.ReLU(),
		)
		self.enc_block1 = TemporalResidualBlock(64, kernel_size=kernel_size, dilation=1, dropout=dropout)
		self.down1 = nn.Conv1d(64, 64, kernel_size=kernel_size, stride=3, padding=same_padding)
		self.enc_block2 = TemporalResidualBlock(64, kernel_size=kernel_size, dilation=2, dropout=dropout)
		self.down2 = nn.Conv1d(64, self.bottleneck_channels, kernel_size=kernel_size, stride=2, padding=same_padding)

		self.dec_block1 = nn.Sequential(
			nn.Conv1d(self.bottleneck_channels, 64, kernel_size=kernel_size, padding=same_padding),
			nn.BatchNorm1d(64),
			nn.ReLU(),
			nn.Dropout(dropout),
		)
		self.dec_block2 = nn.Sequential(
			nn.Conv1d(64, 64, kernel_size=kernel_size, padding=same_padding),
			nn.BatchNorm1d(64),
			nn.ReLU(),
			nn.Dropout(dropout),
		)
		self.out_conv = nn.Conv1d(64, self.output_dim, kernel_size=1)
		self.encoder_time_steps = self._check_shapes()

	def _encode_features(self, x: torch.Tensor) -> torch.Tensor:
		"""Aplica stem e blocos do encoder a um tensor ``(B, C, T)`` e devolve ``(B, bottleneck_channels, T_enc)`` antes do pooling."""
		x = self.stem(x)
		x = self.enc_block1(x)
		x = self.down1(x)
		x = self.enc_block2(x)
		return self.down2(x)

	def _check_shapes(self) -> int:
		"""Executa um forward com tensor dummy em modo eval (sem alterar RNG nem estatisticas de BatchNorm) e valida as formas; retorna o comprimento temporal codificado."""
		was_training = self.training
		self.eval()
		try:
			with torch.no_grad():
				dummy = torch.zeros(2, self.sequence_length, self.input_dim)
				encoded = self._encode_features(dummy.transpose(1, 2))
				encoder_time_steps = int(encoded.shape[-1])
				recon = self.decode(F.adaptive_avg_pool1d(encoded, self.bottleneck_time))
		except RuntimeError as exc:
			raise ValueError(
				f"Configuracao invalida do TcnAutoencoder (kernel_size={self.kernel_size}, sequence_length={self.sequence_length}, "
				f"bottleneck_channels={self.bottleneck_channels}, bottleneck_time={self.bottleneck_time}): {exc}"
			) from exc
		finally:
			self.train(was_training)
		expected = (2, self.sequence_length, self.output_dim)
		if tuple(recon.shape) != expected:
			raise ValueError(
				f"TcnAutoencoder reconstruiu forma {tuple(recon.shape)} em vez de {expected} "
				f"(kernel_size={self.kernel_size}, sequence_length={self.sequence_length}, bottleneck_time={self.bottleneck_time})."
			)
		return encoder_time_steps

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
		x = self._encode_features(x_full_seq.transpose(1, 2))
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
	"""Wrapper que expõe o erro de reconstrução MSE por amostra como saída do forward.

	Projetado para uso com ferramentas de explicabilidade baseadas em gradiente (ex: SHAP
	``GradientExplainer``).  O ``TcnAutoencoder`` embutido é chamado via ``forward_dense``,
	que espera o tensor de entrada pré-composto completo (escalares + embedding de conta
	+ embedding de unidade concatenados ao longo do eixo de features).

	Args:
		model: Uma instância treinada de ``TcnAutoencoder``.
		position: Passo de tempo explicado. ``None`` = media sobre todos os passos; inteiro = erro so
			desse passo (o grau de uma linha e o erro da sua posicao na janela de pontuacao).

	Retorna:
		Tensor de formato ``(B, 1, 1)`` com o erro quadrático médio de reconstrução das features
		escalares (no passo ``position`` ou na janela inteira) para cada amostra do lote.
	"""
	def __init__(self, model: TcnAutoencoder, position: int | None = None) -> None:
		super().__init__()
		self.model = model
		self.position = None if position is None else int(position)

	def forward(self, x_full_seq: torch.Tensor) -> torch.Tensor:
		recon = self.model.forward_dense(x_full_seq)
		scalar_target = x_full_seq[:, :, : self.model.scalar_dim]
		if self.position is not None:
			recon = recon[:, self.position : self.position + 1, :]
			scalar_target = scalar_target[:, self.position : self.position + 1, :]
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
	"""Dataset PyTorch que materializa lotes de janelas deslizantes a partir de arquivos .npy mapeados em memória.

	As matrizes escalares e vetores de índice nunca são carregados inteiramente na RAM;
	são mapeados em memória no primeiro acesso e compartilhados entre workers do DataLoader
	via ``mmap_mode="r"``.  Os campos de cache são limpos no pickle (``__getstate__``)
	para que cada processo worker reabra seu próprio handle mmap.

	Args:
		scalar_ref: Referência à matriz escalar mapeada em memória ``(N, F)``.
		account_idx_ref: Referência ao vetor de índices de conta ``(N,)``.
		unit_idx_ref: Referência ao vetor de índices de unidade ``(N,)``.
		window_spec: Especificação pré-computada das janelas deslizantes (endpoints e índices ordenados).
	"""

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
		self.window_spec = window_spec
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

	def subset(self, sample_indices: np.ndarray) -> "SlidingWindowDataset":
		"""Retorna um novo dataset com apenas as janelas de indices ``sample_indices`` (mesmos arquivos mapeados)."""
		idx = np.asarray(sample_indices, dtype=np.int64)
		spec = dataclass_replace(
			self.window_spec,
			endpoint_sorted_pos=self.window_spec.endpoint_sorted_pos[idx],
			endpoint_row_idx=self.window_spec.endpoint_row_idx[idx],
		)
		return SlidingWindowDataset(self.scalar_ref, self.account_idx_ref, self.unit_idx_ref, spec)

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


def _compute_data_fingerprint(cfg: Any) -> str:
	"""Calcula um hash SHA-1 sobre estatísticas dos arquivos de painel de treino (painel_train/painel_test; o painel_score nao entra) e parâmetros que alteram as matrizes/janelas (versao do cache, sequence_length, FEATURE_ABS_CLIP, SCALAR_FEATURES, standardize_features, AMOUNT_TRANSFORM). Usado para validar o cache de pré-processamento."""
	parts: list[str] = [f"preproc_cache_version:{PREPROC_CACHE_VERSION}"]
	for path in (TRAIN_PATH, TEST_PATH):
		stat = path.stat()
		parts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
	parts.append(f"sequence_length:{cfg.sequence_length}")
	parts.append(f"feature_abs_clip:{float(FEATURE_ABS_CLIP)!r}")
	parts.append("scalar_features:" + ",".join(SCALAR_FEATURES))
	parts.append(f"standardize_features:{bool(getattr(cfg, 'standardize_features', False))}")
	parts.append(f"amount_transform:{AMOUNT_FEATURE_COLUMN}={AMOUNT_TRANSFORM}")
	return hashlib.sha1("|".join(parts).encode()).hexdigest()


# Campos do config que nao alteram o resultado do treino (execucao/saida); fora do fingerprint do checkpoint.
_CHECKPOINT_RUNTIME_KEYS = frozenset(
	{"device", "score_batch_size", "shap_sample", "train_num_workers", "torch_num_threads", "batch_progress", "log_epoch_metrics"}
)


def _hash_file(hasher: Any, path: Path, chunk_size: int = 8 * 1024 * 1024) -> None:
	"""Alimenta ``hasher`` com o conteudo de ``path`` em blocos (sem carregar o arquivo inteiro na RAM)."""
	with open(path, "rb") as fp:
		while True:
			chunk = fp.read(chunk_size)
			if not chunk:
				break
			hasher.update(chunk)


def _checkpoint_fingerprint(
	model: TcnAutoencoder,
	train_dataset: SlidingWindowDataset,
	val_dataset: SlidingWindowDataset,
	cfg: Any,
) -> str:
	"""SHA-256 que identifica um treino: conteudo das matrizes/indices .npy de treino e validacao (derivados dos
	paineis, com vocabulario e padronizacao), janelas, config de treino (sem campos de execucao), formas dos
	parametros do modelo, ``CHECKPOINT_SCHEMA_VERSION``, ``SCORE_ONLY_SCHEMA_VERSION`` e ``AMOUNT_TRANSFORM``.

	Um checkpoint so e retomado se o fingerprint gravado nele for igual ao da execucao corrente."""
	hasher = hashlib.sha256()
	hasher.update(f"checkpoint_schema:{CHECKPOINT_SCHEMA_VERSION}|score_only_schema:{SCORE_ONLY_SCHEMA_VERSION}|".encode())
	train_cfg = {key: value for key, value in asdict(cfg).items() if key not in _CHECKPOINT_RUNTIME_KEYS}
	hasher.update(json.dumps(train_cfg, sort_keys=True, default=str).encode())
	hasher.update(f"|oov_train_rate:{OOV_TRAIN_RATE!r}|scalar_features:{','.join(SCALAR_FEATURES)}|".encode())
	hasher.update(f"amount_transform:{AMOUNT_FEATURE_COLUMN}={AMOUNT_TRANSFORM}|".encode())
	shapes = [f"{name}:{tuple(tensor.shape)}" for name, tensor in model.state_dict().items()]
	hasher.update(";".join(shapes).encode())
	for dataset in (train_dataset, val_dataset):
		for path in (dataset.scalar_ref.path, dataset.account_idx_ref.path, dataset.unit_idx_ref.path):
			_hash_file(hasher, Path(path))
		hasher.update(np.ascontiguousarray(dataset.sorted_row_idx, dtype=np.int64).tobytes())
		hasher.update(np.ascontiguousarray(dataset.endpoint_sorted_pos, dtype=np.int64).tobytes())
	return hasher.hexdigest()


def _save_windows_npz(path: Path, spec: SlidingWindowSpec) -> None:
	"""Serializa um ``SlidingWindowSpec`` em formato .npz (sem compressao) no caminho especificado."""
	np.savez(
		path,
		sorted_row_idx=spec.sorted_row_idx,
		endpoint_sorted_pos=spec.endpoint_sorted_pos,
		endpoint_row_idx=spec.endpoint_row_idx,
	)


def _load_windows_npz(path: Path, sequence_length: int) -> SlidingWindowSpec:
	"""Carrega um ``SlidingWindowSpec`` previamente serializado de um arquivo .npz (arquivo fechado ao sair do ``with``)."""
	with np.load(path) as data:
		return SlidingWindowSpec(
			sorted_row_idx=data["sorted_row_idx"].astype(np.int64, copy=False),
			endpoint_sorted_pos=data["endpoint_sorted_pos"].astype(np.int64, copy=False),
			endpoint_row_idx=data["endpoint_row_idx"].astype(np.int64, copy=False),
			sequence_length=int(sequence_length),
		)


def _reconstruct_dense_ref(name: str) -> DenseMatrixRef:
	"""Reconstrói um ``DenseMatrixRef`` a partir de um arquivo ``<name>_dense.npy`` existente em ``MODEL_ARTIFACTS_DIR``."""
	path = MODEL_ARTIFACTS_DIR / f"{name}_dense.npy"
	arr = np.load(path, mmap_mode="r")
	return DenseMatrixRef(path=path, shape=(int(arr.shape[0]), int(arr.shape[1])), dtype=str(arr.dtype))


def _reconstruct_index_ref(name: str) -> IndexVectorRef:
	"""Reconstrói um ``IndexVectorRef`` a partir de um arquivo ``<name>.npy`` existente em ``MODEL_ARTIFACTS_DIR``."""
	path = MODEL_ARTIFACTS_DIR / f"{name}.npy"
	arr = np.load(path, mmap_mode="r")
	return IndexVectorRef(path=path, shape=(int(arr.shape[0]),), dtype=str(arr.dtype))


def _save_preproc_cache(
	fingerprint: str,
	account_vocab: dict[str, int],
	unit_vocab: dict[str, int],
	scalar_feature_names: list[str],
	short_group_stats: dict[str, dict[str, int]],
	global_avg: float,
	global_median: float,
	train_windows: SlidingWindowSpec,
	test_windows: SlidingWindowSpec,
	feature_mean: np.ndarray | None = None,
	feature_std: np.ndarray | None = None,
) -> None:
	"""Persiste vocabulários, metadados de pré-processamento (padronizacao por feature ja aplicada aos .npy e contagens de grupos curtos de ``painel_test``) e janelas NPZ de train/test em disco para reutilização na próxima execução (nada do painel_score)."""
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	n_features = len(scalar_feature_names)
	mean_arr = np.zeros(n_features, dtype=np.float32) if feature_mean is None else np.asarray(feature_mean, dtype=np.float32)
	std_arr = np.ones(n_features, dtype=np.float32) if feature_std is None else np.asarray(feature_std, dtype=np.float32)
	payload: dict[str, Any] = {
		"cache_version": PREPROC_CACHE_VERSION,
		"fingerprint": fingerprint,
		"account_vocab": account_vocab,
		"unit_vocab": unit_vocab,
		"scalar_feature_names": scalar_feature_names,
		"short_group_stats": {label: {k: int(v) for k, v in stats.items()} for label, stats in short_group_stats.items()},
		"global_avg": float(global_avg),
		"global_median": float(global_median),
		"feature_mean": [float(v) for v in mean_arr.tolist()],
		"feature_std": [float(v) for v in std_arr.tolist()],
	}
	with open(PREPROC_CACHE_PATH, "w", encoding="utf-8") as fp:
		json.dump(payload, fp, ensure_ascii=False)
	_save_windows_npz(TRAIN_WINDOWS_NPZ_PATH, train_windows)
	_save_windows_npz(TEST_WINDOWS_NPZ_PATH, test_windows)
	# Arquivos de score do cache ate a versao 3: o treino nao os gera mais (o score usa diretorio temporario).
	for stale in (
		SCORE_WINDOWS_NPZ_PATH,
		MODEL_ARTIFACTS_DIR / f"{_SCORE_SCALAR_NAME}_dense.npy",
		MODEL_ARTIFACTS_DIR / f"{_SCORE_ACCOUNT_NAME}.npy",
		MODEL_ARTIFACTS_DIR / f"{_SCORE_UNIT_NAME}.npy",
	):
		stale.unlink(missing_ok=True)


def _load_preproc_cache(fingerprint: str) -> dict[str, Any] | None:
	"""Retorna os dados de pré-processamento em cache se a impressão digital corresponder e todos os artefatos .npy/.npz existirem."""
	if not PREPROC_CACHE_PATH.exists():
		return None
	for npz_path in (TRAIN_WINDOWS_NPZ_PATH, TEST_WINDOWS_NPZ_PATH):
		if not npz_path.exists():
			return None
	for npy_name in (
		f"{_TRAIN_SCALAR_NAME}_dense",
		f"{_TEST_SCALAR_NAME}_dense",
	):
		if not (MODEL_ARTIFACTS_DIR / f"{npy_name}.npy").exists():
			return None
	for npy_name in (
		_TRAIN_ACCOUNT_NAME,
		_TEST_ACCOUNT_NAME,
		_TRAIN_UNIT_NAME,
		_TEST_UNIT_NAME,
	):
		if not (MODEL_ARTIFACTS_DIR / f"{npy_name}.npy").exists():
			return None
	try:
		with open(PREPROC_CACHE_PATH, encoding="utf-8") as fp:
			cache: dict[str, Any] = json.load(fp)
	except Exception as exc:
		print(f"AVISO: falha ao ler o cache de pre-processamento {PREPROC_CACHE_PATH}: {exc}. Pre-processamento refeito.")
		return None
	if cache.get("fingerprint") != fingerprint:
		return None
	# Cache de versoes anteriores e descartado.
	if cache.get("cache_version") != PREPROC_CACHE_VERSION:
		return None
	return cache


def _configure_torch_threads(cfg: Any) -> dict[str, int]:
	"""Fixa as threads intra-op do PyTorch em ``cfg.torch_num_threads`` e as inter-op em 1 (evita oversubscription em CPU); retorna os valores efetivos."""
	num_threads = max(1, int(getattr(cfg, "torch_num_threads", 1) or 1))
	torch.set_num_threads(num_threads)
	try:
		torch.set_num_interop_threads(1)
	except RuntimeError:
		# Ja inicializado por uma operacao paralela anterior no processo; mantem o valor corrente.
		pass
	return {
		"num_threads": int(torch.get_num_threads()),
		"num_interop_threads": int(torch.get_num_interop_threads()),
	}


def _save_npy(name: str, array: np.ndarray) -> Path:
	"""Cria o diretório de artefatos se necessário, salva *array* em ``MODEL_ARTIFACTS_DIR/<name>.npy`` e retorna o caminho."""
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	path = MODEL_ARTIFACTS_DIR / f"{name}.npy"
	np.save(path, array, allow_pickle=False)
	return path


def _save_dense_matrix_to_npy(name: str, matrix: np.ndarray) -> DenseMatrixRef:
	"""Salva uma matriz densa em ``MODEL_ARTIFACTS_DIR/<name>_dense.npy`` e retorna um ``DenseMatrixRef`` com caminho, formato e dtype."""
	path = _save_npy(f"{name}_dense", matrix)
	return DenseMatrixRef(path=path, shape=(int(matrix.shape[0]), int(matrix.shape[1])), dtype=str(matrix.dtype))


def _save_index_vector_to_npy(name: str, vector: np.ndarray) -> IndexVectorRef:
	"""Salva um vetor de índices em ``MODEL_ARTIFACTS_DIR/<name>.npy`` e retorna um ``IndexVectorRef`` com caminho, formato e dtype."""
	path = _save_npy(name, vector)
	return IndexVectorRef(path=path, shape=(int(vector.shape[0]),), dtype=str(vector.dtype))


def _prompt_checkpoint_resume() -> bool:
	"""Detecta checkpoint existente e decide se deve retoma-lo.

	Interativo (stdin com TTY e CONTABIL_NONINTERACTIVE != "1"): pergunta ao usuario.
	Nao interativo (stdin sem TTY, ex.: subprocesso de src/run_pipeline.py com stdin=DEVNULL,
	ou CONTABIL_NONINTERACTIVE=1): nao pergunta e usa CONTABIL_TCN_RESUME
	("1" = retomar do checkpoint, padrao; "0" = ignorar o checkpoint e treinar do zero).
	Retorna False quando nao ha checkpoint. Mensagens vao para stdout (nunca para o pipeline_log.jsonl).
	Retomar aqui e apenas a intencao: ``_train_model`` so usa o checkpoint se o fingerprint gravado nele
	(dados + config de treino + esquema) bater com o da execucao corrente; senao o ignora com aviso.
	"""
	if not CHECKPOINT_PATH.exists():
		return False
	try:
		chkpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
	except Exception as exc:
		print(f"AVISO: falha ao carregar checkpoint {CHECKPOINT_PATH}: {exc}")
		return False

	last_epoch = int(chkpt.get("epoch", -1))
	best_val_loss = float(chkpt.get("best_val_loss", float("nan")))
	history: list[dict] = list(chkpt.get("history", []))
	if history:
		train_loss = history[-1].get("train_loss", float("nan"))
		val_loss = history[-1].get("val_loss", float("nan"))
	else:
		train_loss = float("nan")
		val_loss = best_val_loss
	opt_state = chkpt.get("optimizer_state_dict") or {}
	param_groups = opt_state.get("param_groups", [{}])
	lr = float(param_groups[0].get("lr", float("nan"))) if param_groups else float("nan")
	created_at = chkpt.get("created_at", "")

	print("")
	print("=" * 60)
	print("  Checkpoint de treinamento encontrado")
	print(f"  Criado em  : {created_at}")
	print(f"  Ultima epoch: {last_epoch}")
	print(f"  train_loss  : {train_loss:.6f}")
	print(f"  val_loss    : {val_loss:.6f}")
	print(f"  best_val_loss: {best_val_loss:.6f}")
	print(f"  lr          : {lr:.2e}")
	print("=" * 60)

	non_interactive = os.environ.get("CONTABIL_NONINTERACTIVE", "").strip() == "1" or not sys.stdin.isatty()
	if non_interactive:
		resume_flag = os.environ.get("CONTABIL_TCN_RESUME", "1").strip() or "1"
		resume = resume_flag != "0"
		decision = "retomando do checkpoint" if resume else "ignorando checkpoint (treino do zero)"
		print(f"Execucao nao-interativa detectada. CONTABIL_TCN_RESUME={resume_flag}: {decision}.")
		return resume

	try:
		answer = input("Deseja retomar o treinamento a partir deste checkpoint? [Y/n]: ").strip().lower()
	except (EOFError, KeyboardInterrupt):
		print("")
		return True

	return answer not in ("n", "nao", "no")


def main(score_only: bool = False, train_only: bool = False, recalibrate: bool = False) -> None:
	"""Ponto de entrada do modulo: treino e depois score (padrao), apenas treino (--train-only) ou apenas score (--score-only).

	O treino nunca le o painel_score; o padrao equivale a --train-only seguido de --score-only. --recalibrate e no-op
	por paridade (o TCN nao usa contamination; o limite e o quantil 1 - anomaly_significance_level).
	"""
	if sum(bool(flag) for flag in (score_only, train_only, recalibrate)) > 1:
		raise ValueError("score_only, train_only e recalibrate sao mutuamente exclusivos")
	if recalibrate:
		_recalibrate_noop()
		return
	if score_only:
		score_pipeline()
		return
	train_pipeline()
	if train_only:
		return
	score_pipeline()


def _recalibrate_noop() -> None:
	"""--recalibrate por paridade com os modelos com contamination: TCN Autoencoder nao usa contamination, entao so
	imprime a mensagem e registra o evento JSON; nao le paineis nem artefatos e nao grava nada."""
	now = datetime.now()
	message = f"TCN Autoencoder nao usa contamination (limite: quantil 1 - anomaly_significance_level = {1.0 - float(TCN_AUTOENCODER_CONFIG.anomaly_significance_level):g} do erro por linha na validacao); nada a fazer."
	log_execution_event(
		get_general_logger(__file__),
		executed_file=__file__,
		process_step="recalibrate - sem contamination (no-op)",
		start_time=now,
		end_time=now,
		result=message,
	)
	print(f"Modo: recalibrate. {message}")


def train_pipeline() -> None:
	"""Pipeline de treino do TCN Autoencoder: carrega painel_train/painel_test, processa, treina, calibra o threshold, monta o background SHAP e persiste artefatos (nao le o painel_score; score em score_pipeline)."""
	cfg = TCN_AUTOENCODER_CONFIG
	thread_info = _configure_torch_threads(cfg)
	_seed_everything(cfg.random_state)
	device = torch.device(cfg.device)
	logger = get_general_logger(__file__)
	total_steps = 11

	resume_from_checkpoint = _prompt_checkpoint_resume()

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
		train_df, test_df = _load_panels()
		_log_step(
			1,
			"carregar paineis",
			step_start,
			f"train={len(train_df)}; test={len(test_df)}; resume_from_checkpoint={resume_from_checkpoint}",
		)
		pbar.update(1)

		# Metadado persistido no artefato para o modo score-only (calculado antes de liberar train_df).
		training_period = _build_training_period(train_df)

		fingerprint = _compute_data_fingerprint(cfg)
		preproc_cache: dict[str, Any] | None = _load_preproc_cache(fingerprint) if resume_from_checkpoint else None

		if preproc_cache is not None:
			# Steps 2-6: skip heavy preprocessing — reuse persisted .npy/.npz artifacts
			_skip_ts = datetime.now()
			_log_step(2, "validar colunas obrigatorias", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(3, "preparar chaves de referencia", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(4, "construir vocabularios", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(5, "montar matrizes escalares e indices", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(6, "construir janelas temporais", _skip_ts, "pulado (cache valido)")
			pbar.update(1)

			account_vocab: dict[str, int] = preproc_cache["account_vocab"]
			unit_vocab: dict[str, int] = preproc_cache["unit_vocab"]
			scalar_feature_names: list[str] = preproc_cache["scalar_feature_names"]
			short_group_stats: dict[str, dict[str, int]] = preproc_cache["short_group_stats"]
			global_avg: float = preproc_cache["global_avg"]
			global_median: float = preproc_cache["global_median"]
			feature_mean = np.asarray(preproc_cache["feature_mean"], dtype=np.float32)
			feature_std = np.asarray(preproc_cache["feature_std"], dtype=np.float32)

			train_scalar_ref = _reconstruct_dense_ref(_TRAIN_SCALAR_NAME)
			test_scalar_ref = _reconstruct_dense_ref(_TEST_SCALAR_NAME)
			train_account_ref = _reconstruct_index_ref(_TRAIN_ACCOUNT_NAME)
			test_account_ref = _reconstruct_index_ref(_TEST_ACCOUNT_NAME)
			train_unit_ref = _reconstruct_index_ref(_TRAIN_UNIT_NAME)
			test_unit_ref = _reconstruct_index_ref(_TEST_UNIT_NAME)

			train_windows = _load_windows_npz(TRAIN_WINDOWS_NPZ_PATH, cfg.sequence_length)
			test_windows = _load_windows_npz(TEST_WINDOWS_NPZ_PATH, cfg.sequence_length)

			del train_df, test_df

		else:
			step_start = datetime.now()
			_validate_required_columns(train_df, "painel_train")
			_validate_required_columns(test_df, "painel_test")
			_log_step(2, "validar colunas obrigatorias", step_start, "validacao_ok")
			pbar.update(1)

			step_start = datetime.now()
			train_df = _prepare_reference_keys(train_df)
			test_df = _prepare_reference_keys(test_df)
			_log_step(3, "preparar chaves de referencia", step_start, "chaves_ok")
			pbar.update(1)

			step_start = datetime.now()
			account_vocab, unit_vocab = _build_vocabs_from_train(train_df)
			_log_step(4, "construir vocabularios", step_start, f"account_vocab={len(account_vocab)}; unit_vocab={len(unit_vocab)}")
			pbar.update(1)

			step_start = datetime.now()
			# Processamento sequencial por painel: cada painel é processado e seus arrays
			# NumPy são persistidos em disco e imediatamente liberados da RAM, reduzindo o
			# pico de memória em ~2/3 comparado ao processamento paralelo.
			x_train_scalar, scalar_feature_names = _prepare_scalar_matrix(train_df)
			# Padronizacao por feature (media/desvio do treino apos fill/clip), persistida no artefato
			# e aplicada igualmente a train/test (e ao score, em score_pipeline).
			feature_mean, feature_std = _fit_feature_standardization(x_train_scalar, bool(cfg.standardize_features))
			x_train_scalar = _standardize_matrix(x_train_scalar, feature_mean, feature_std)
			train_account_idx = _map_category_to_index(train_df["no_conta_5d"], account_vocab, fill_auto=False)
			train_unit_idx = _map_category_to_index(train_df["area_depto"], unit_vocab, fill_auto=True)
			train_scalar_ref = _save_dense_matrix_to_npy(_TRAIN_SCALAR_NAME, x_train_scalar)
			train_account_ref = _save_index_vector_to_npy(_TRAIN_ACCOUNT_NAME, train_account_idx)
			train_unit_ref = _save_index_vector_to_npy(_TRAIN_UNIT_NAME, train_unit_idx)
			del x_train_scalar, train_account_idx, train_unit_idx

			x_test_scalar, _ = _prepare_scalar_matrix(test_df)
			x_test_scalar = _standardize_matrix(x_test_scalar, feature_mean, feature_std)
			test_account_idx = _map_category_to_index(test_df["no_conta_5d"], account_vocab, fill_auto=False)
			test_unit_idx = _map_category_to_index(test_df["area_depto"], unit_vocab, fill_auto=True)
			test_scalar_ref = _save_dense_matrix_to_npy(_TEST_SCALAR_NAME, x_test_scalar)
			test_account_ref = _save_index_vector_to_npy(_TEST_ACCOUNT_NAME, test_account_idx)
			test_unit_ref = _save_index_vector_to_npy(_TEST_UNIT_NAME, test_unit_idx)
			del x_test_scalar, test_account_idx, test_unit_idx

			_log_step(
				5,
				"montar matrizes escalares e indices",
				step_start,
				f"features={len(scalar_feature_names)}; standardize_features={bool(cfg.standardize_features)}; amount_feature_column={AMOUNT_FEATURE_COLUMN}",
			)
			pbar.update(1)

			step_start = datetime.now()
			# Libera cada DataFrame logo após construir suas janelas, sem aguardar os demais painéis.
			global_avg, global_median = _build_global_reference_stats(train_df)
			train_windows = _build_sliding_windows(train_df, cfg.sequence_length)
			del train_df

			short_group_stats = {"test": _short_group_stats(test_df, cfg.sequence_length)}
			test_windows = _build_sliding_windows(test_df, cfg.sequence_length)
			del test_df

			_log_step(
				6,
				"construir janelas temporais",
				step_start,
				(
					f"train_windows={train_windows.count}; test_windows={test_windows.count}; "
					f"{_format_short_group_stats(short_group_stats['test'], 'painel_test', cfg.sequence_length)}"
				),
			)
			pbar.update(1)

			_save_preproc_cache(
				fingerprint,
				account_vocab, unit_vocab, scalar_feature_names,
				short_group_stats,
				global_avg, global_median,
				train_windows, test_windows,
				feature_mean=feature_mean,
				feature_std=feature_std,
			)

		print(f"TCN: {_format_short_group_stats(short_group_stats['test'], 'painel_test', cfg.sequence_length)}.")

		train_dataset = SlidingWindowDataset(train_scalar_ref, train_account_ref, train_unit_ref, train_windows)
		test_dataset = SlidingWindowDataset(test_scalar_ref, test_account_ref, test_unit_ref, test_windows)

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
		bottleneck_warning = _bottleneck_time_warning(model)
		if bottleneck_warning is not None:
			print(f"AVISO: {bottleneck_warning}")
		_log_step(
			7,
			"inicializar modelo",
			step_start,
			(
				f"input_dim={model.input_dim}; encoder_time_steps={getattr(model, 'encoder_time_steps', None)}; "
				f"torch_threads={thread_info['num_threads']}; torch_interop={thread_info['num_interop_threads']}; "
				f"train_num_workers={cfg.train_num_workers}"
				+ (f"; aviso: {bottleneck_warning}" if bottleneck_warning is not None else "")
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		train_history = _train_model(model, train_dataset, test_dataset, cfg, device, logger, total_steps, resume_from_checkpoint=resume_from_checkpoint)
		_log_step(
			8,
			"treinar autoencoder temporal",
			step_start,
			(
				f"epochs_ran={train_history['epochs_ran']}; "
				f"best_epoch={train_history['best_epoch']}; "
				f"best_val_loss={train_history['best_val_loss']:.6f}; "
				f"val_subset_windows={train_history.get('val_subset_windows', test_windows.count)}; "
				f"train_windows_per_epoch={train_history.get('train_windows_per_epoch', train_windows.count)}; "
				f"train_windows_total={train_history.get('train_windows_total', train_windows.count)}; "
				f"nonfinite_train_batches={train_history.get('nonfinite_train_batches', 0)}; "
				f"nonfinite_val_batches={train_history.get('nonfinite_val_batches', 0)}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		# Threshold com a mesma definicao do score: erro por linha (posicao da linha na sua janela de pontuacao).
		val_row_errors = _compute_row_errors(model, test_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro validacao")
		val_scored_rows = int(np.isfinite(val_row_errors).sum())
		threshold = _calibrate_threshold(val_row_errors, cfg.anomaly_significance_level)
		if not np.isfinite(threshold):
			raise ValueError(f"Threshold nao finito ({threshold}) calibrado na validacao completa ({val_scored_rows} linhas pontuadas).")
		_log_step(9, "calibrar threshold", step_start, f"threshold={threshold:.6f}; val_rows_scored={val_scored_rows}; val_windows={test_windows.count}")
		pbar.update(1)

		step_start = datetime.now()
		shap_feature_names = list(scalar_feature_names)
		# O background SHAP e amostrado do treino sempre que houver janelas, persistido no artefato
		# e reutilizado pelo score (score_pipeline).
		bg_x_full = _build_shap_background(model, train_dataset, train_windows.count, cfg.shap_sample, device)
		_log_step(
			10,
			"montar background shap",
			step_start,
			f"features_shap={len(shap_feature_names)}; background={'indisponivel' if bg_x_full is None else len(bg_x_full)}",
		)
		pbar.update(1)

		step_start = datetime.now()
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
		_persist_model(
			model,
			shap_feature_names,
			threshold,
			cfg,
			train_history,
			training_meta={
				"global_avg": float(global_avg),
				"global_median": float(global_median),
				"training_period": training_period,
				"feature_mean": feature_mean,
				"feature_std": feature_std,
				"standardize_features": bool(cfg.standardize_features),
				"short_group_stats": short_group_stats,
				"bottleneck_time_warning": bottleneck_warning,
				"runtime": {
					"torch_num_threads": int(thread_info["num_threads"]),
					"torch_num_interop_threads": int(thread_info["num_interop_threads"]),
					"train_num_workers": int(cfg.train_num_workers),
					"encoder_time_steps": getattr(model, "encoder_time_steps", None),
					"val_subset_windows": int(train_history.get("val_subset_windows", test_windows.count)),
					"val_windows_total": int(test_windows.count),
					"train_windows_per_epoch": int(train_history.get("train_windows_per_epoch", train_windows.count)),
					"train_windows_total": int(train_history.get("train_windows_total", train_windows.count)),
					"val_rows_scored": int(val_scored_rows),
				},
			},
			shap_background=bg_x_full,
		)
		_log_step(11, "persistir artefatos", step_start, f"modelo={MODEL_PATH}")
		pbar.update(1)

	# Mensagens finais em stdout: o pipeline_log.jsonl recebe apenas eventos JSON (log_execution_event).
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")


def score_pipeline() -> None:
	"""Pontua apenas painel_score com o artefato treinado em model_artifacts/; nao grava nenhum artefato (apenas output/ e logs)."""
	cfg = TCN_AUTOENCODER_CONFIG
	thread_info = _configure_torch_threads(cfg)
	_seed_everything(cfg.random_state)
	device = torch.device(cfg.device)
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
	total_steps = 8

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"score-only {step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	# As matrizes densas do score sao gravadas em um diretorio temporario, nunca em model_artifacts/,
	# e removidas ao final da execucao.
	temp_dir = Path(tempfile.mkdtemp(prefix="tcnautoencoder_score_only_"))
	datasets: list[SlidingWindowDataset] = []
	try:
		with tqdm(total=total_steps, desc="Pipeline TCN Autoencoder (score-only)", unit="etapa") as pbar:
			step_start = datetime.now()
			payload, meta = _load_score_artifact()
			account_vocab = _load_category_to_index(DICT_ACCOUNT_TCN_AUTOENCODER_PATH)
			unit_vocab = _load_category_to_index(DICT_UNIT_TCN_AUTOENCODER_PATH)
			model = _build_model_from_payload(payload, cfg).to(device)
			model.eval()
			threshold = float(payload["threshold"])
			sequence_length = int(payload["sequence_length"])
			global_avg = float(meta["global_avg"])
			global_median = float(meta["global_median"])
			_log_step(
				1,
				"carregar artefato",
				step_start,
				(
					f"modelo={MODEL_PATH}; treinado_em={meta.get('created_at')}; threshold={threshold:.6f}; "
					f"input_dim={model.input_dim}; torch_threads={thread_info['num_threads']}; torch_interop={thread_info['num_interop_threads']}"
				),
			)
			pbar.update(1)

			step_start = datetime.now()
			score_df = _read_panel(SCORE_PATH)
			_validate_required_columns(score_df, "painel_score")
			score_df = _prepare_reference_keys(score_df)
			_log_step(2, "carregar e validar painel_score", step_start, f"score={len(score_df)}")
			pbar.update(1)

			step_start = datetime.now()
			x_score_scalar, scalar_feature_names = _prepare_scalar_matrix(score_df)
			_validate_score_artifact(payload, scalar_feature_names, int(x_score_scalar.shape[1]), account_vocab, unit_vocab)
			feature_mean, feature_std = _payload_feature_standardization(payload, int(x_score_scalar.shape[1]))
			x_score_scalar = _standardize_matrix(x_score_scalar, feature_mean, feature_std)
			score_account_idx = _map_category_to_index(score_df["no_conta_5d"], account_vocab, fill_auto=False)
			score_unit_idx = _map_category_to_index(score_df["area_depto"], unit_vocab, fill_auto=True)
			score_scalar_ref = _write_dense_matrix(temp_dir / f"{_SCORE_SCALAR_NAME}_dense.npy", x_score_scalar)
			score_account_ref = _write_index_vector(temp_dir / f"{_SCORE_ACCOUNT_NAME}.npy", score_account_idx)
			score_unit_ref = _write_index_vector(temp_dir / f"{_SCORE_UNIT_NAME}.npy", score_unit_idx)
			del x_score_scalar, score_account_idx, score_unit_idx
			_log_step(
				3,
				"montar matrizes escalares e indices",
				step_start,
				(
					f"features={len(scalar_feature_names)}; standardize_features={bool(payload.get('standardize_features', False))}; "
					f"amount_feature_column={AMOUNT_FEATURE_COLUMN}; tmp_dir={temp_dir}"
				),
			)
			pbar.update(1)

			step_start = datetime.now()
			score_short_stats = _short_group_stats(score_df, sequence_length)
			score_len = len(score_df)
			score_windows = _build_sliding_windows(score_df, sequence_length)
			score_dataset = SlidingWindowDataset(score_scalar_ref, score_account_ref, score_unit_ref, score_windows)
			datasets.append(score_dataset)
			short_msg = _format_short_group_stats(score_short_stats, "painel_score", sequence_length)
			print(f"TCN: {short_msg}.")
			_log_step(4, "construir janelas temporais", step_start, f"score_windows={score_windows.count}; {short_msg}")
			pbar.update(1)

			step_start = datetime.now()
			row_error = _compute_row_errors(model, score_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro score")
			scored_mask = np.isfinite(row_error)
			row_anomaly_mask = scored_mask & (row_error > threshold)
			anomaly_count = int(row_anomaly_mask.sum())
			all_stats = _compute_degree_stats(row_error[scored_mask])
			anomaly_stats = _compute_degree_stats(row_error[row_anomaly_mask])
			drift_extra = _score_drift_extra(threshold, score_len, int(scored_mask.sum()), anomaly_count, score_windows.count, score_short_stats)
			drift_extra["model_created_at"] = meta.get("created_at")
			log_drift_event(
				drift_logger,
				executed_file=__file__,
				model_name="tcnautoencoder",
				stage="score_only",
				stats_all=all_stats,
				stats_anomalies=anomaly_stats,
				extra=drift_extra,
			)
			_log_step(
				5,
				"aplicar score no painel",
				step_start,
				(
					f"atipicos={anomaly_count}; linhas_pontuadas={int(scored_mask.sum())}; "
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
			result_df = _enrich_with_reference_stats(result_df, dict_pair_df, dict_1d_df, global_avg, global_median)
			_log_step(6, "enriquecer referencias iqr", step_start, f"registros_saida={len(result_df)}")
			pbar.update(1)

			step_start = datetime.now()
			shap_feature_names = list(scalar_feature_names)
			shap_background = payload.get("shap_background")
			if shap_background is not None:
				shap_background = np.asarray(shap_background, dtype=np.float32)
			if anomaly_count > 0 and shap_background is not None:
				_attach_row_shap(result_df, model, score_dataset, score_windows, row_anomaly_mask, shap_background, shap_feature_names, cfg.score_batch_size, device)
			else:
				_attach_empty_shap_columns(result_df, shap_feature_names)
				if anomaly_count > 0:
					warning = f"artefato {MODEL_PATH} sem shap_background; colunas shap_* gravadas vazias (NaN). Reexecute o treino."
					print(f"AVISO: {warning}")
					_log_step(7, "gerar explicabilidade shap - aviso", step_start, f"aviso: {warning}")
			_log_step(
				7,
				"gerar explicabilidade shap",
				step_start,
				f"features_shap={len(shap_feature_names)}; atipicos={anomaly_count}; background={'artefato' if shap_background is not None else 'indisponivel'}",
			)
			pbar.update(1)

			step_start = datetime.now()
			ordered_columns = OUTPUT_BASE_COLUMNS + ["shap_peak_timestep", "shap_peak_contribution"] + [f"shap_{name}" for name in shap_feature_names]
			result_df = result_df.loc[:, [col for col in ordered_columns if col in result_df.columns]].copy()
			_save_outputs(result_df)
			_log_step(8, "persistir saidas", step_start, f"parquet_registros={len(result_df)}")
			pbar.update(1)
	finally:
		# Libera os handles mmap antes de remover o diretorio temporario (necessario no Windows).
		for dataset in datasets:
			dataset._scalar_matrix_cache = None
			dataset._account_idx_cache = None
			dataset._unit_idx_cache = None
		shutil.rmtree(temp_dir, ignore_errors=True)

	# Mensagens finais em stdout: o pipeline_log.jsonl recebe apenas eventos JSON (log_execution_event).
	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Total de registros atipicos: {len(result_df)}")
	print(f"Score (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def _bottleneck_time_warning(model: TcnAutoencoder) -> str | None:
	"""Texto de aviso quando ``bottleneck_time`` excede os passos que o encoder produz (o pooling adaptativo entao expande, nao comprime, o eixo temporal); ``None`` caso contrario."""
	encoder_steps = getattr(model, "encoder_time_steps", None)
	bottleneck_time = getattr(model, "bottleneck_time", None)
	if not isinstance(encoder_steps, int) or not isinstance(bottleneck_time, int) or bottleneck_time <= encoder_steps:
		return None
	return (
		f"bottleneck_time={bottleneck_time} maior que os {encoder_steps} passos codificados pelo encoder "
		f"(sequence_length={getattr(model, 'sequence_length', None)}): o pooling adaptativo expande o eixo temporal do gargalo "
		"em vez de comprimi-lo. Default mantido; revisar TCN_AUTOENCODER_CONFIG.bottleneck_time."
	)


def _score_drift_extra(
	threshold: float,
	score_rows: int,
	scored_rows: int,
	anomaly_rows: int,
	score_windows: int,
	short_stats: dict[str, int],
) -> dict[str, Any]:
	"""Campos extras do drift log do score (linhas pontuadas, nao pontuadas por grupo curto e atipicas)."""
	return {
		"threshold_degree": float(threshold),
		"score_rows": int(score_rows),
		"scored_rows": int(scored_rows),
		"unscored_rows": int(score_rows - scored_rows),
		"unscored_groups": int(short_stats.get("groups_excluded", 0)),
		"score_windows": int(score_windows),
		"anomaly_rows": int(anomaly_rows),
	}


def _check_score_only_inputs() -> None:
	"""Garante que todos os arquivos necessarios ao modo score-only existem; levanta ``FileNotFoundError`` com o caminho ausente."""
	for path in [
		MODEL_PATH,
		MODEL_META_PATH,
		DICT_IQR_PATH,
		SCORE_PATH,
		DICT_ACCOUNT_TCN_AUTOENCODER_PATH,
		DICT_UNIT_TCN_AUTOENCODER_PATH,
	]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")


def _load_score_artifact() -> tuple[dict[str, Any], dict[str, Any]]:
	"""Carrega meta.json e payload .pt do artefato treinado, validando o suporte a score-only."""
	_check_score_only_inputs()
	with open(MODEL_META_PATH, "r", encoding="utf-8-sig") as fp:
		meta: dict[str, Any] = json.load(fp)

	required_meta = ["global_avg", "global_median", "threshold", "feature_mean", "feature_std"]
	meta_version = int(meta.get("score_only_schema_version", 0) or 0)
	missing_meta = [key for key in required_meta if key not in meta]
	if meta_version < SCORE_ONLY_SCHEMA_VERSION or missing_meta:
		raise RuntimeError(
			f"Artefato {MODEL_META_PATH} sem suporte a score-only (score_only_schema_version ausente ou anterior a "
			f"{SCORE_ONLY_SCHEMA_VERSION}: encontrado {meta_version}"
			f"{'; chaves ausentes: ' + str(missing_meta) if missing_meta else ''}). "
			"Reexecute o treino: python src/models/_tcnautoencoder.py"
		)

	payload: dict[str, Any] = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
	required_payload = [
		"state_dict", "feature_names", "threshold", "scalar_dim", "sequence_length",
		"bottleneck_channels", "bottleneck_time", "feature_mean", "feature_std",
	]
	missing_payload = [key for key in required_payload if key not in payload]
	payload_version = int(payload.get("score_only_schema_version", 0) or 0)
	if missing_payload or payload_version < SCORE_ONLY_SCHEMA_VERSION:
		raise RuntimeError(
			f"Artefato {MODEL_PATH} sem suporte a score-only (score_only_schema_version {payload_version}, exigido "
			f">= {SCORE_ONLY_SCHEMA_VERSION}; chaves ausentes: {missing_payload}). "
			"Reexecute o treino: python src/models/_tcnautoencoder.py"
		)
	for label, found in ((str(MODEL_META_PATH), meta.get("amount_transform")), (str(MODEL_PATH), payload.get("amount_transform"))):
		if found != AMOUNT_TRANSFORM:
			raise RuntimeError(
				f"Artefato {label} com amount_transform={found!r}, exigido {AMOUNT_TRANSFORM!r}. "
				"Reexecute o treino: python src/models/_tcnautoencoder.py"
			)
	return payload, meta


def _load_category_to_index(path: Path) -> dict[str, int]:
	"""Le o vocabulario token->indice (``category_to_index``) de um dicionario de embedding persistido pelo treino."""
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)
	vocab = payload.get("category_to_index")
	if not isinstance(vocab, dict) or OOV_TOKEN not in vocab:
		raise ValueError(
			f"Dicionario de embedding {path} sem 'category_to_index' valido (com {OOV_TOKEN}). "
			"Reexecute o treino: python src/models/_tcnautoencoder.py"
		)
	return {str(token): int(idx) for token, idx in vocab.items()}


def _build_model_from_payload(payload: dict[str, Any], cfg: Any) -> TcnAutoencoder:
	"""Reconstroi o ``TcnAutoencoder`` com as dimensoes do payload e carrega os pesos (``strict=True``)."""
	state_dict = payload["state_dict"]
	config = dict(payload.get("config") or {})
	account_vocab_size = int(state_dict["account_embedding.weight"].shape[0])
	unit_vocab_size = int(state_dict["unit_embedding.weight"].shape[0])
	embedding_dim = int(state_dict["account_embedding.weight"].shape[1])
	if embedding_dim != int(EMBEDDING_DIM):
		raise ValueError(
			f"embedding_dim do artefato ({embedding_dim}) difere de EMBEDDING_DIM ({EMBEDDING_DIM}). "
			"Reexecute o treino: python src/models/_tcnautoencoder.py"
		)
	model = TcnAutoencoder(
		scalar_dim=int(payload["scalar_dim"]),
		account_vocab_size=account_vocab_size,
		unit_vocab_size=unit_vocab_size,
		sequence_length=int(payload["sequence_length"]),
		bottleneck_channels=int(payload["bottleneck_channels"]),
		bottleneck_time=int(payload["bottleneck_time"]),
		kernel_size=int(config.get("kernel_size", cfg.kernel_size)),
		dropout=float(config.get("dropout", cfg.dropout)),
	)
	model.load_state_dict(state_dict, strict=True)
	model.eval()
	return model


def _validate_score_artifact(
	payload: dict[str, Any],
	scalar_feature_names: list[str],
	scalar_dim: int,
	account_vocab: dict[str, int],
	unit_vocab: dict[str, int],
) -> None:
	"""Confere features escalares e tamanhos de vocabulario do artefato contra o painel_score e os dicionarios; divergencia exige retreino."""
	retrain = "Reexecute o treino: python src/models/_tcnautoencoder.py"
	if list(payload["feature_names"]) != list(SCALAR_FEATURES):
		raise ValueError(f"feature_names do artefato {list(payload['feature_names'])} difere de SCALAR_FEATURES {SCALAR_FEATURES}. {retrain}")
	if list(payload["feature_names"]) != list(scalar_feature_names):
		raise ValueError(f"feature_names do artefato {list(payload['feature_names'])} difere das features do painel_score {scalar_feature_names}. {retrain}")
	if int(payload["scalar_dim"]) != int(scalar_dim):
		raise ValueError(f"scalar_dim do artefato ({payload['scalar_dim']}) difere da matriz escalar do painel_score ({scalar_dim}). {retrain}")
	state_dict = payload["state_dict"]
	embedding_sizes = {
		"account": int(state_dict["account_embedding.weight"].shape[0]),
		"unit": int(state_dict["unit_embedding.weight"].shape[0]),
	}
	dict_sizes = {"account": len(account_vocab), "unit": len(unit_vocab)}
	if embedding_sizes != dict_sizes:
		raise ValueError(f"Tamanhos de embedding do artefato {embedding_sizes} diferem dos dicionarios dict_*_tcnautoencoder.json {dict_sizes}. {retrain}")


def _write_dense_matrix(path: Path, matrix: np.ndarray) -> DenseMatrixRef:
	"""Salva uma matriz densa em ``path`` (fora de model_artifacts/) e retorna o ``DenseMatrixRef`` correspondente."""
	np.save(path, matrix, allow_pickle=False)
	return DenseMatrixRef(path=path, shape=(int(matrix.shape[0]), int(matrix.shape[1])), dtype=str(matrix.dtype))


def _write_index_vector(path: Path, vector: np.ndarray) -> IndexVectorRef:
	"""Salva um vetor de indices em ``path`` (fora de model_artifacts/) e retorna o ``IndexVectorRef`` correspondente."""
	np.save(path, vector, allow_pickle=False)
	return IndexVectorRef(path=path, shape=(int(vector.shape[0]),), dtype=str(vector.dtype))


def _compose_windows_input(
	model: TcnAutoencoder,
	dataset: SlidingWindowDataset,
	sample_indices: np.ndarray,
	device: torch.device,
) -> np.ndarray:
	"""Materializa as janelas indicadas e compoe o tensor denso de entrada (escalares + embeddings) como array float32."""
	scalar_np, account_np, unit_np = dataset.materialize_by_indices(sample_indices)
	with torch.inference_mode():
		return model.compose_input(
			torch.from_numpy(scalar_np).to(device),
			torch.from_numpy(account_np).to(device),
			torch.from_numpy(unit_np).to(device),
		).detach().cpu().numpy().astype(np.float32)


def _build_shap_background(
	model: TcnAutoencoder,
	train_dataset: SlidingWindowDataset,
	train_windows_count: int,
	shap_sample: int,
	device: torch.device,
) -> np.ndarray | None:
	"""Amostra ``shap_sample`` janelas de treino via ``_RNG`` e retorna o background denso (n_bg, T, input_dim); ``None`` se nao houver janelas."""
	if int(train_windows_count) <= 0:
		return None
	bg_idx = _RNG.choice(
		int(train_windows_count),
		size=min(int(shap_sample), int(train_windows_count)),
		replace=False,
	)
	return _compose_windows_input(model, train_dataset, bg_idx, device)


def _payload_feature_standardization(payload: dict[str, Any], scalar_dim: int) -> tuple[np.ndarray, np.ndarray]:
	"""Le ``feature_mean``/``feature_std`` do payload treinado e valida a dimensao; ausencia ou divergencia exige retreino."""
	if payload.get("feature_mean") is None or payload.get("feature_std") is None:
		raise RuntimeError(
			f"Artefato {MODEL_PATH} sem feature_mean/feature_std (padronizacao por feature; score_only_schema_version "
			f"{SCORE_ONLY_SCHEMA_VERSION}). Reexecute o treino: python src/models/_tcnautoencoder.py"
		)
	feature_mean = np.asarray(payload["feature_mean"], dtype=np.float32).reshape(-1)
	feature_std = np.asarray(payload["feature_std"], dtype=np.float32).reshape(-1)
	if feature_mean.shape[0] != int(scalar_dim) or feature_std.shape[0] != int(scalar_dim):
		raise ValueError(
			f"feature_mean/feature_std do artefato {MODEL_PATH} com dimensao {feature_mean.shape[0]}/{feature_std.shape[0]} "
			f"difere de scalar_dim={scalar_dim}. Reexecute o treino: python src/models/_tcnautoencoder.py"
		)
	amount_idx = SCALAR_FEATURES.index(AMOUNT_FEATURE_COLUMN)
	if float(feature_mean[amount_idx]) != 0.0 or float(feature_std[amount_idx]) != 1.0:
		raise ValueError(
			f"feature_mean/feature_std do artefato {MODEL_PATH} padronizam {AMOUNT_FEATURE_COLUMN} (esperado 0/1: coluna fora "
			"da padronizacao). Reexecute o treino: python src/models/_tcnautoencoder.py"
		)
	return feature_mean, feature_std


def _short_group_stats(df: pd.DataFrame, sequence_length: int) -> dict[str, int]:
	"""Grupos (emp, no_conta_5d, area_depto) realmente observados e linhas/grupos nao pontuados por terem menos de ``sequence_length`` lancamentos.

	Retorna ``groups_total``, ``groups_excluded``, ``rows_total`` e ``rows_excluded``. As chaves sao convertidas
	para str antes do ``groupby(observed=True)``: com colunas categoricas, ``observed=False`` contaria o produto
	cartesiano das categorias (grupos vazios), inflando a contagem de grupos excluidos.
	"""
	if len(df) == 0:
		return {"groups_total": 0, "groups_excluded": 0, "rows_total": 0, "rows_excluded": 0}
	keys = [df[col].astype(str).rename(col) for col in GROUP_COLUMNS]
	sizes = df.groupby(keys, observed=True, sort=False, dropna=False).size()
	short = sizes < int(sequence_length)
	return {
		"groups_total": int(sizes.shape[0]),
		"groups_excluded": int(short.sum()),
		"rows_total": int(len(df)),
		"rows_excluded": int(sizes[short].sum()),
	}


def _format_short_group_stats(stats: dict[str, int], label: str, sequence_length: int) -> str:
	"""Texto padronizado (log e stdout) com as linhas e grupos nao pontuados por sequencia insuficiente."""
	return (
		f"{label}: {stats['rows_excluded']} de {stats['rows_total']} linhas em {stats['groups_excluded']} de "
		f"{stats['groups_total']} grupos (emp, no_conta_5d, area_depto) nao pontuadas pelo TCN por sequencia insuficiente "
		f"(< {int(sequence_length)} lancamentos)"
	)


def _attach_row_shap(
	result_df: pd.DataFrame,
	model: TcnAutoencoder,
	dataset: SlidingWindowDataset,
	windows: SlidingWindowSpec,
	row_anomaly_mask: np.ndarray,
	background: np.ndarray,
	shap_feature_names: list[str],
	batch_size: int,
	device: torch.device,
) -> None:
	"""SHAP das linhas atipicas: cada linha e explicada pela sua janela de pontuacao, no passo da sua posicao (mesma definicao do grau)."""
	target_rows = np.flatnonzero(row_anomaly_mask).astype(np.int64, copy=False)
	window_idx, positions = _row_window_positions(windows, target_rows)
	tg_x_full = _compose_windows_input(model, dataset, window_idx, device)
	shap_values, shap_peak_timestep, shap_peak_contribution = _compute_shap_values_temporal(
		model,
		background,
		tg_x_full,
		batch_size,
		device,
		positions=positions,
	)
	_attach_shap_columns(result_df, shap_feature_names, shap_values, shap_peak_timestep, shap_peak_contribution)


def _attach_shap_columns(
	result_df: pd.DataFrame,
	shap_feature_names: list[str],
	shap_values: np.ndarray,
	shap_peak_timestep: np.ndarray,
	shap_peak_contribution: np.ndarray,
) -> None:
	"""Adiciona ao DataFrame de resultados as colunas shap_peak_* e shap_<feature> a partir dos valores calculados."""
	shap_values = shap_values[:, : len(shap_feature_names)]
	result_df["shap_peak_timestep"] = shap_peak_timestep
	result_df["shap_peak_contribution"] = shap_peak_contribution
	for idx, feature_name in enumerate(shap_feature_names):
		result_df[f"shap_{feature_name}"] = shap_values[:, idx]


def _attach_empty_shap_columns(result_df: pd.DataFrame, shap_feature_names: list[str]) -> None:
	"""Adiciona colunas shap_* vazias (NaN) quando nao ha atipicos ou o SHAP nao pode ser calculado."""
	result_df["shap_peak_timestep"] = pd.Series(dtype="int32")
	result_df["shap_peak_contribution"] = pd.Series(dtype="float32")
	for feature_name in shap_feature_names:
		result_df[f"shap_{feature_name}"] = pd.Series(dtype="float32")


def _build_training_period(train_df: pd.DataFrame) -> dict[str, str | None]:
	"""Retorna o periodo (data minima e maxima de ``data_lancto``) do painel de treino em formato ISO."""
	if "data_lancto" not in train_df.columns:
		return {"start": None, "end": None}
	dates = pd.to_datetime(train_df["data_lancto"], errors="coerce").dropna()
	if dates.empty:
		return {"start": None, "end": None}
	return {"start": dates.min().isoformat(), "end": dates.max().isoformat()}


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Verifica a existência dos paineis de treino e retorna os DataFrames de treino e teste (o painel_score e lido so no score_pipeline)."""
	for path in [TRAIN_PATH, TEST_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH)


def _read_panel(path: Path) -> pd.DataFrame:
	"""Lê um arquivo Parquet de painel selecionando apenas as colunas presentes em ``LOAD_COLUMNS``."""
	available_columns = set(pq.ParquetFile(path).schema_arrow.names)
	selected_columns = [column for column in LOAD_COLUMNS if column in available_columns]
	return pd.read_parquet(path, engine="pyarrow", columns=selected_columns)


def _validate_required_columns(df: pd.DataFrame, label: str) -> None:
	"""Verifica se todas as colunas realmente usadas estão presentes no DataFrame (identidade, chaves de grupo, 6 features escalares, ``mont_mi`` e ``mont_mi_z``); levanta ``KeyError`` com diagnóstico."""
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
	# Contrato de features: montante bruto (sinal e referencias) e mont_mi_z (feature) nos tres paineis, sem fallback.
	missing_amount = [col for col in ("mont_mi", AMOUNT_FEATURE_COLUMN) if col not in df.columns]
	if missing_amount:
		raise KeyError(
			f"Colunas de montante ausentes em {label}: {missing_amount}. O TCN usa 'mont_mi' (valor bruto) e "
			f"'{AMOUNT_FEATURE_COLUMN}' (bruto padronizado pela regua do treino) em painel_train, painel_test e painel_score; "
			"regenere os paineis com src/features.py."
		)


def _normalize_series(series: pd.Series, fill_auto: bool) -> pd.Series:
	"""Normaliza uma Series de categorias: NaN e strings vazias viram AUTO_TOKEN (se ``fill_auto``) ou OOV_TOKEN; demais valores sao ``str(v).strip()``."""
	token = AUTO_TOKEN if fill_auto else OOV_TOKEN
	null_mask = series.isna()
	normalized = series.astype(str).str.strip()
	empty_mask = normalized == ""
	return pd.Series(
		np.where(null_mask | empty_mask, token, normalized),
		index=series.index,
		dtype=str,
	)


def _build_vocabs_from_train(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
	"""Constrói vocabulários inteiros para contas e unidades a partir do painel de treino; o índice 0 é reservado para OOV_TOKEN."""
	account_tokens = _normalize_series(train_df["no_conta_5d"], fill_auto=False)
	unit_tokens = _normalize_series(train_df["area_depto"], fill_auto=True)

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
	"""Mapeia uma Series de categorias para índices inteiros usando o vocabulário fornecido; tokens desconhecidos recebem o índice de OOV_TOKEN."""
	normalized = _normalize_series(series, fill_auto=fill_auto)
	oov = vocab[OOV_TOKEN]
	# pandas .map(dict) faz lookup vetorizado; fillna cobre tokens fora do vocabulário.
	mapped = normalized.map(vocab).fillna(oov)
	return mapped.to_numpy(dtype=np.int64, copy=False)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Adiciona colunas auxiliares de referência ao DataFrame (conta normalizada, no_conta_1d, area_depto normalizada, mont_mi numerico e sign).

	Conta ausente/vazia vira o token OOV (nunca "None"/"nan"); ``sign`` vem do ``mont_mi`` bruto (mesma base do
	dict_iqr) e fica nulo quando o montante e nulo (sem referencia de sinal no enriquecimento).
	"""
	if "mont_mi" not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi (valor bruto)")
	df = df.copy()
	df["no_conta_5d"] = _normalize_series(df["no_conta_5d"], fill_auto=False)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = _normalize_series(df["area_depto"], fill_auto=True)
	df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")
	df["sign"] = pd.Series(np.where(df["mont_mi"].ge(0), "positive", "negative"), index=df.index, dtype=object).where(df["mont_mi"].notna())
	return df


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	"""Converte uma Series para array float32, substituindo NaN e valores infinitos pelo ``fill_value`` informado."""
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _prepare_scalar_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
	"""Monta a matriz de features escalares (N × F) em float32, com clipping e tratamento de NaN; retorna a matriz e os nomes das features (sem padronizacao; ver ``_standardize_matrix``).

	O montante vem sempre de ``mont_mi_z`` (contrato de features), ja na escala de entrada sign(z)*log1p(|z|)
	(``AMOUNT_TRANSFORM``); valores nao finitos ja sao preenchidos em ``_to_float32_feature``
	(``log1p_var_median_3m`` sem historico -> 0, ``dias_ultimo`` -> -1).
	"""
	if AMOUNT_FEATURE_COLUMN not in df.columns:
		raise KeyError(f"Coluna '{AMOUNT_FEATURE_COLUMN}' ausente: o TCN nao usa outra coluna de montante como feature.")
	matrix = np.column_stack(
		[
			_to_float32_feature(df[AMOUNT_FEATURE_COLUMN], fill_value=0.0),
			_to_float32_feature(df["tipo_doc_hot"], fill_value=0.0),
			_to_float32_feature(df["sin_data"], fill_value=0.0),
			_to_float32_feature(df["cos_data"], fill_value=0.0),
			_to_float32_feature(df["dias_ultimo"], fill_value=-1.0),
			_to_float32_feature(df["e_primeiro"], fill_value=0.0),
			_to_float32_feature(df["log1p_var_median_3m"], fill_value=0.0),
		]
	).astype(np.float32, copy=False)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	_apply_amount_transform(matrix)
	return matrix, list(SCALAR_FEATURES)


def _apply_amount_transform(matrix: np.ndarray) -> np.ndarray:
	"""mont_mi_z (coluna 0) -> sign(z)*log1p(|z|) in place; devolve a propria matriz."""
	if matrix.size:
		idx = SCALAR_FEATURES.index(AMOUNT_FEATURE_COLUMN)
		matrix[:, idx] = np.sign(matrix[:, idx]) * np.log1p(np.abs(matrix[:, idx]))
	return matrix


def _fit_feature_standardization(train_matrix: np.ndarray, enabled: bool) -> tuple[np.ndarray, np.ndarray]:
	"""Media e desvio padrao (ddof=0; desvio 0 -> 1) por feature, calculados na matriz de treino ja com fill/clip; identidade (0, 1) quando desabilitado.

	A coluna de montante (mont_mi_z ja padronizado pela regua winsorizada e depois signed_log1p) fica fora da
	padronizacao: mean=0, std=1.
	"""
	n_features = int(train_matrix.shape[1])
	if not enabled or train_matrix.shape[0] == 0:
		return np.zeros(n_features, dtype=np.float32), np.ones(n_features, dtype=np.float32)
	mean = train_matrix.mean(axis=0, dtype=np.float64)
	std = train_matrix.std(axis=0, dtype=np.float64)
	std = np.where(std > 0.0, std, 1.0)
	if n_features == len(SCALAR_FEATURES):
		amount_idx = SCALAR_FEATURES.index(AMOUNT_FEATURE_COLUMN)
		mean[amount_idx] = 0.0
		std[amount_idx] = 1.0
	return mean.astype(np.float32), std.astype(np.float32)


def _standardize_matrix(matrix: np.ndarray, feature_mean: np.ndarray, feature_std: np.ndarray) -> np.ndarray:
	"""Aplica ``(x - mean) / std`` por coluna em float32 (in place quando a matriz e float32 gravavel); usada igualmente em treino, teste, score e score-only."""
	if matrix.shape[0] == 0:
		return matrix
	mean = np.asarray(feature_mean, dtype=np.float32).reshape(1, -1)
	std = np.asarray(feature_std, dtype=np.float32).reshape(1, -1)
	if mean.shape[1] != matrix.shape[1] or std.shape[1] != matrix.shape[1]:
		raise ValueError(f"Padronizacao com {mean.shape[1]}/{std.shape[1]} features nao corresponde a matriz com {matrix.shape[1]} colunas.")
	if matrix.dtype != np.float32 or not matrix.flags.writeable:
		matrix = matrix.astype(np.float32, copy=True)
	np.subtract(matrix, mean, out=matrix)
	np.divide(matrix, std, out=matrix)
	return matrix


def _build_sliding_windows(df: pd.DataFrame, sequence_length: int) -> SlidingWindowSpec:
	"""Constrói a especificação de janelas deslizantes sobre o DataFrame ordenado por grupo e data; usa Polars internamente (via Arrow, sem listas Python) para eficiência."""
	import polars as pl  # importação lazy: polars só é necessário aqui
	if len(df) == 0:
		return SlidingWindowSpec(
			sorted_row_idx=np.empty((0,), dtype=np.int64),
			endpoint_sorted_pos=np.empty((0,), dtype=np.int64),
			endpoint_row_idx=np.empty((0,), dtype=np.int64),
			sequence_length=int(sequence_length),
		)

	# Chaves como str (NaN -> "nan", como antes) e datas como datetime64 (NaT -> null); a conversao
	# pandas -> polars passa por Arrow, sem materializar listas Python por coluna.
	work_pd = pd.DataFrame(
		{
			"emp": df["emp"].astype(str).to_numpy(),
			"no_conta_5d": df["no_conta_5d"].astype(str).to_numpy(),
			"area_depto": df["area_depto"].astype(str).to_numpy(),
			"data_lancto": pd.to_datetime(df["data_lancto"], errors="coerce").to_numpy(),
			"id": df["id"].astype(str).to_numpy(),
			"_row_idx": np.arange(len(df), dtype=np.int64),
		}
	)
	work = pl.from_pandas(work_pd)
	del work_pd

	work = work.sort(GROUP_COLUMNS + ["data_lancto", "id"]).with_row_index("_sorted_pos")
	work = work.with_columns(pl.int_range(0, pl.len()).over(GROUP_COLUMNS).alias("_pos_in_group"))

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


def _select_validation_subset(val_dataset: SlidingWindowDataset, val_subset_windows: int, seed: int) -> SlidingWindowDataset:
	"""Subconjunto fixo de janelas de validacao para a avaliacao por epoca (indices sorteados uma unica vez com ``seed``); devolve o dataset completo quando ``val_subset_windows`` <= 0 ou >= total."""
	total = len(val_dataset)
	n_subset = int(val_subset_windows)
	if n_subset <= 0 or n_subset >= total:
		return val_dataset
	rng = np.random.default_rng(int(seed))
	sample_indices = np.sort(rng.choice(total, size=n_subset, replace=False))
	return val_dataset.subset(sample_indices)


def _epoch_train_sample_size(total: int, train_windows_per_epoch: int) -> int:
	"""Janelas de treino usadas por epoca: ``min(train_windows_per_epoch, total)``; ``<= 0`` usa todas."""
	total = int(total)
	per_epoch = int(train_windows_per_epoch)
	return total if per_epoch <= 0 else min(per_epoch, total)


def _epoch_train_indices(total: int, train_windows_per_epoch: int, seed: int, epoch: int) -> np.ndarray:
	"""Indices (em ordem aleatoria) das janelas de treino da epoca ``epoch`` (1-based).

	Amostra sem reposicao de ``_epoch_train_sample_size`` janelas com gerador de semente ``seed + epoch``: a mesma
	epoca produz sempre a mesma sequencia (inclusive ao retomar checkpoint) e epocas diferentes sorteiam amostras
	diferentes. Com todas as janelas, e uma permutacao de ``range(total)``. So indices; nenhuma janela e copiada."""
	total = int(total)
	n_sample = _epoch_train_sample_size(total, train_windows_per_epoch)
	rng = np.random.default_rng(int(seed) + int(epoch))
	if n_sample >= total:
		return rng.permutation(total).astype(np.int64, copy=False)
	return rng.choice(total, size=n_sample, replace=False).astype(np.int64, copy=False)


class _EpochSubsetSampler(Sampler[int]):
	"""Sampler do DataLoader de treino: a cada epoca (``set_epoch``, 1-based) percorre ``_epoch_train_indices``.

	Indexa o dataset existente (sem copia); o OOV dropout por lote continua sendo aplicado no loop de treino."""

	def __init__(self, total: int, train_windows_per_epoch: int, seed: int) -> None:
		self.total = int(total)
		self.train_windows_per_epoch = int(train_windows_per_epoch)
		self.seed = int(seed)
		self.num_samples = _epoch_train_sample_size(self.total, self.train_windows_per_epoch)
		self.epoch = 1

	def set_epoch(self, epoch: int) -> None:
		self.epoch = int(epoch)

	def __len__(self) -> int:
		return int(self.num_samples)

	def __iter__(self):
		indices = _epoch_train_indices(self.total, self.train_windows_per_epoch, self.seed, self.epoch)
		return map(int, indices)


def _train_model(
	model: TcnAutoencoder,
	train_dataset: SlidingWindowDataset,
	val_dataset: SlidingWindowDataset,
	cfg: Any,
	device: torch.device,
	logger: Any,
	total_steps: int,
	*,
	resume_from_checkpoint: bool = True,
) -> dict[str, Any]:
	"""Executa o loop de treinamento com early stopping e checkpointing por época; retorna histórico de perdas e metadados da melhor época.

	Cada epoca treina numa amostra aleatoria sem reposicao de ``min(cfg.train_windows_per_epoch, total)`` janelas de
	treino (``<= 0`` = todas), sorteada com semente ``cfg.random_state + epoca`` (epoca 1-based; ver
	``_epoch_train_indices``): deterministica e reproduzida ao retomar checkpoint.
	A validacao por epoca (early stopping e scheduler) usa um subconjunto fixo de ``cfg.val_subset_windows`` janelas,
	sorteado uma unica vez com ``cfg.random_state`` quando esse valor e positivo e menor que o total; o threshold final
	e calibrado fora daqui, na validacao completa. A cada lote de treino, ``OOV_TRAIN_RATE`` das janelas tem conta e
	(independentemente) area trocadas pelo indice OOV. O checkpoint grava o fingerprint de ``_checkpoint_fingerprint``
	e so e retomado se ele bater; senao e ignorado com aviso (stdout + evento JSON) e o treino comeca do zero.
	Mensagens de progresso vao para stdout; ``logger`` recebe apenas eventos JSON via ``log_execution_event``.
	"""
	oov_generator = torch.Generator(device="cpu")
	oov_generator.manual_seed(int(cfg.random_state) + 1)

	def _capture_rng_state() -> dict[str, Any]:
		return {
			"python_random_state": random.getstate(),
			"numpy_random_state": np.random.get_state(),
			"torch_random_state": torch.get_rng_state(),
			"torch_cuda_random_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
			"oov_generator_state": oov_generator.get_state(),
		}

	def _restore_rng_state(rng_state: dict[str, Any] | None) -> None:
		if not rng_state:
			return
		python_state = rng_state.get("python_random_state")
		numpy_state = rng_state.get("numpy_random_state")
		torch_state = rng_state.get("torch_random_state")
		torch_cuda_state_all = rng_state.get("torch_cuda_random_state_all")
		oov_state = rng_state.get("oov_generator_state")
		if oov_state is not None:
			oov_generator.set_state(oov_state)
		if python_state is not None:
			random.setstate(python_state)
		if numpy_state is not None:
			np.random.set_state(numpy_state)
		if torch_state is not None:
			torch.set_rng_state(torch_state)
		if torch_cuda_state_all is not None and torch.cuda.is_available():
			torch.cuda.set_rng_state_all(torch_cuda_state_all)

	def _build_optimizer() -> tuple[AdamW, ReduceLROnPlateau]:
		opt = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
		sched = ReduceLROnPlateau(
			opt,
			mode="min",
			factor=float(cfg.scheduler_factor),
			patience=int(cfg.scheduler_patience),
		)
		return opt, sched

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
			"checkpoint_version": CHECKPOINT_SCHEMA_VERSION,
			"fingerprint": fingerprint,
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
			"val_subset_windows": int(val_subset_windows),
			"train_windows_per_epoch": int(train_windows_per_epoch),
			"rng_state": _capture_rng_state(),
		}
		CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
		temp_checkpoint_path = CHECKPOINT_PATH.with_suffix(CHECKPOINT_PATH.suffix + ".tmp")
		torch.save(checkpoint_payload, temp_checkpoint_path)
		last_exc: PermissionError | None = None
		for attempt in range(5):
			try:
				os.replace(temp_checkpoint_path, CHECKPOINT_PATH)
				last_exc = None
				break
			except PermissionError as exc:
				last_exc = exc
				time.sleep(0.2 * float(attempt + 1))
		if last_exc is not None:
			raise last_exc

	optimizer, scheduler = _build_optimizer()
	criterion = nn.MSELoss(reduction="mean")
	use_pin_memory = device.type != "cpu"
	num_workers = int(cfg.train_num_workers)

	epoch_val_dataset = _select_validation_subset(val_dataset, int(getattr(cfg, "val_subset_windows", 0)), int(cfg.random_state))
	val_subset_windows = int(len(epoch_val_dataset))
	fingerprint = _checkpoint_fingerprint(model, train_dataset, val_dataset, cfg)

	train_windows_total = int(len(train_dataset))
	train_sampler = _EpochSubsetSampler(train_windows_total, int(getattr(cfg, "train_windows_per_epoch", 0)), int(cfg.random_state))
	train_windows_per_epoch = int(len(train_sampler))
	print(
		f"TCN: treino por epoca em {train_windows_per_epoch} de {train_windows_total} janelas de treino "
		"(amostra sem reposicao, semente random_state + epoca)."
	)
	_sample_ts = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"8/{total_steps} - amostragem de janelas de treino por epoca",
		start_time=_sample_ts,
		end_time=_sample_ts,
		result=(
			f"train_windows_per_epoch={train_windows_per_epoch}; train_windows_total={train_windows_total}; "
			f"val_subset_windows={val_subset_windows}"
		),
	)

	train_loader = DataLoader(
		train_dataset,
		batch_size=cfg.batch_size,
		sampler=train_sampler,
		num_workers=num_workers,
		pin_memory=use_pin_memory,
		collate_fn=train_dataset.collate_endpoints,
	)
	val_loader = DataLoader(
		epoch_val_dataset,
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=use_pin_memory,
		collate_fn=epoch_val_dataset.collate_endpoints,
	)

	best_val = float("inf")
	best_epoch = 0
	best_state: dict[str, torch.Tensor] | None = None
	patience_counter = 0
	history: list[dict[str, float]] = []
	start_epoch = 0
	total_nonfinite_train = 0
	total_nonfinite_val = 0

	if resume_from_checkpoint and CHECKPOINT_PATH.exists():
		initial_model_state = copy.deepcopy(model.state_dict())
		try:
			checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
			if not isinstance(checkpoint, dict) or checkpoint.get("fingerprint") != fingerprint:
				checkpoint = None
				warning = (
					f"checkpoint {CHECKPOINT_PATH} ignorado: fingerprint ausente ou diferente da execucao atual "
					"(paineis, config de treino ou esquema mudaram); treino do zero"
				)
				print(f"AVISO: {warning}.")
				_ts = datetime.now()
				log_execution_event(
					logger,
					executed_file=__file__,
					process_step=f"8/{total_steps} - checkpoint obsoleto ignorado",
					start_time=_ts,
					end_time=_ts,
					result=f"aviso: {warning}",
				)
			model_state_dict = checkpoint.get("model_state_dict") if checkpoint is not None else None
			optimizer_state_dict = checkpoint.get("optimizer_state_dict") if checkpoint is not None else None
			scheduler_state_dict = checkpoint.get("scheduler_state_dict") if checkpoint is not None else None
			if checkpoint is not None and model_state_dict is not None and optimizer_state_dict is not None:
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
				_chkpt_resume_ts = datetime.now()
				_chkpt_train_loss = history[-1]["train_loss"] if history else float("nan")
				_chkpt_val_loss = history[-1]["val_loss"] if history else float("nan")
				_chkpt_lr = optimizer.param_groups[0]["lr"]
				log_execution_event(
					logger,
					executed_file=__file__,
					process_step=f"8/{total_steps} - retomada de checkpoint",
					start_time=_chkpt_resume_ts,
					end_time=_chkpt_resume_ts + timedelta(seconds=1),
					result=(
						f"retomando treinamento com base na epoch {last_epoch}; "
						f"train_loss={_chkpt_train_loss:.6f}; "
						f"val_loss={_chkpt_val_loss:.6f}; "
						f"lr={_chkpt_lr:.2e}"
					),
				)
		except Exception as exc:
			# Nao continuar com pesos parciais: restaura o estado inicial do modelo e recria otimizador/scheduler.
			print(f"AVISO: falha ao carregar checkpoint {CHECKPOINT_PATH}: {type(exc).__name__}: {exc}. Iniciando treino do zero.")
			print(traceback.format_exc())
			model.load_state_dict(initial_model_state)
			optimizer, scheduler = _build_optimizer()
			start_epoch = 0
			best_val = float("inf")
			best_epoch = 0
			best_state = None
			patience_counter = 0
			history = []
			_fail_ts = datetime.now()
			log_execution_event(
				logger,
				executed_file=__file__,
				process_step=f"8/{total_steps} - falha ao retomar checkpoint",
				start_time=_fail_ts,
				end_time=_fail_ts,
				result=f"{type(exc).__name__}: {exc}; modelo reiniciado e treino do zero",
			)
		del initial_model_state

	epoch_bar = tqdm(range(start_epoch, cfg.epochs), desc="Treinando TCN autoencoder", unit="epoca")
	for epoch in epoch_bar:
		epoch_start = datetime.now()
		train_sampler.set_epoch(epoch + 1)

		model.train()
		train_loss_acc = 0.0
		train_batches = 0
		train_nonfinite = 0
		for x_batch in tqdm(
			train_loader,
			desc=f"Epoch {epoch + 1} treino",
			unit="batch",
			leave=False,
			disable=not cfg.batch_progress,
		):
			scalar_batch, account_batch, unit_batch = x_batch
			account_batch = _apply_oov_dropout(account_batch, OOV_TRAIN_RATE, oov_generator)
			unit_batch = _apply_oov_dropout(unit_batch, OOV_TRAIN_RATE, oov_generator)
			scalar_batch = scalar_batch.to(device, non_blocking=use_pin_memory)
			account_batch = account_batch.to(device, non_blocking=use_pin_memory)
			unit_batch = unit_batch.to(device, non_blocking=use_pin_memory)
			optimizer.zero_grad(set_to_none=True)
			recon, target = model(scalar_batch, account_batch, unit_batch)
			loss = criterion(recon, target)
			if not torch.isfinite(loss):
				train_nonfinite += 1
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
		val_nonfinite = 0
		with torch.inference_mode():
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
					val_nonfinite += 1
					continue
				val_loss_acc += float(loss.item())
				val_batches += 1
		val_loss = val_loss_acc / max(val_batches, 1)
		scheduler.step(val_loss)
		total_nonfinite_train += train_nonfinite
		total_nonfinite_val += val_nonfinite

		current_lr = float(optimizer.param_groups[0]["lr"])
		epoch_bar.set_postfix_str(
			f"epoch={epoch + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={current_lr:.2e}"
		)
		if cfg.log_epoch_metrics:
			print(f"Epoch {epoch + 1}/{cfg.epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={current_lr:.2e}")
		if train_nonfinite or val_nonfinite:
			print(
				f"AVISO: epoch {epoch + 1}: {train_nonfinite} batch(es) de treino e {val_nonfinite} de validacao "
				"com loss nao finita foram descartados."
			)
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"8/{total_steps} - treinar autoencoder temporal - epoch {epoch + 1}/{cfg.epochs}",
			start_time=epoch_start,
			end_time=datetime.now(),
			result=(
				f"epoch={epoch + 1}; train_loss={train_loss:.6f}; val_loss={val_loss:.6f}; lr={current_lr:.2e}; "
				f"train_windows={train_windows_per_epoch}; val_subset_windows={val_subset_windows}; "
				f"nonfinite_train_batches={train_nonfinite}; nonfinite_val_batches={val_nonfinite}"
			),
		)

		history.append(
			{
				"epoch": epoch + 1,
				"train_loss": train_loss,
				"val_loss": val_loss,
				"nonfinite_train_batches": int(train_nonfinite),
				"nonfinite_val_batches": int(val_nonfinite),
			}
		)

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
			print(f"AVISO: nao foi possivel remover checkpoint {CHECKPOINT_PATH}: {exc}")

	return {
		"best_val_loss": float(best_val),
		"best_epoch": int(best_epoch),
		"epochs_ran": int(len(history)),
		"history": history,
		"val_subset_windows": int(val_subset_windows),
		"val_windows_total": int(len(val_dataset)),
		"train_windows_per_epoch": int(train_windows_per_epoch),
		"train_windows_total": int(train_windows_total),
		"nonfinite_train_batches": int(total_nonfinite_train),
		"nonfinite_val_batches": int(total_nonfinite_val),
		"oov_train_rate": float(OOV_TRAIN_RATE),
		"checkpoint_fingerprint": fingerprint,
	}


def _apply_oov_dropout(index_batch: torch.Tensor, rate: float, generator: torch.Generator) -> torch.Tensor:
	"""Troca pelo indice OOV os indices de ``rate`` das janelas do lote (janela inteira: conta/area sao constantes no grupo); devolve um novo tensor."""
	if rate <= 0.0 or index_batch.numel() == 0:
		return index_batch
	window_mask = torch.rand(index_batch.shape[0], generator=generator) < float(rate)
	if not bool(window_mask.any()):
		return index_batch
	out = index_batch.clone()
	out[window_mask] = OOV_INDEX
	return out


def _group_first_window_mask(endpoint_sorted_pos: np.ndarray) -> np.ndarray:
	"""Marca as janelas que sao a primeira do seu grupo.

	Na ordem de ``_build_sliding_windows`` os endpoints de um grupo sao posicoes ordenadas consecutivas e entre
	grupos ha um salto de pelo menos ``sequence_length`` (>= 2), logo uma janela e a primeira do grupo quando o
	endpoint anterior nao e ``endpoint - 1``. Exige a especificacao completa (nao um ``subset``).
	"""
	endpoints = np.asarray(endpoint_sorted_pos, dtype=np.int64)
	mask = np.ones(endpoints.shape[0], dtype=bool)
	if endpoints.shape[0] > 1:
		mask[1:] = np.diff(endpoints) != 1
	return mask


def _row_scoring_map(spec: SlidingWindowSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Para cada linha pontuavel devolve ``(row_idx, window_idx, position)``.

	Linha na posicao >= ``sequence_length - 1`` do grupo: janela em que ela e o ultimo passo (posicao T-1).
	Primeiras ``sequence_length - 1`` linhas do grupo: primeira janela do grupo, na posicao correspondente.
	Linhas de grupos com menos de ``sequence_length`` lancamentos nao aparecem (nao pontuadas).
	"""
	seq = int(spec.sequence_length)
	n_windows = int(spec.count)
	if n_windows == 0:
		empty = np.empty((0,), dtype=np.int64)
		return empty, empty, empty
	window_ids = np.arange(n_windows, dtype=np.int64)
	rows = [np.asarray(spec.endpoint_row_idx, dtype=np.int64)]
	windows = [window_ids]
	positions = [np.full(n_windows, seq - 1, dtype=np.int64)]
	if seq > 1:
		first = np.flatnonzero(_group_first_window_mask(spec.endpoint_sorted_pos))
		offsets = np.arange(seq - 1, dtype=np.int64)
		starts = np.asarray(spec.endpoint_sorted_pos, dtype=np.int64)[first] - (seq - 1)
		rows.append(np.asarray(spec.sorted_row_idx, dtype=np.int64)[starts[:, None] + offsets[None, :]].reshape(-1))
		windows.append(np.repeat(first, seq - 1))
		positions.append(np.tile(offsets, first.shape[0]))
	return np.concatenate(rows), np.concatenate(windows), np.concatenate(positions)


def _row_window_positions(spec: SlidingWindowSpec, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Janela de pontuacao e posicao de cada linha em ``rows`` (todas devem ser pontuaveis)."""
	map_rows, map_windows, map_positions = _row_scoring_map(spec)
	lookup = np.full(len(spec.sorted_row_idx), -1, dtype=np.int64)
	lookup[map_rows] = np.arange(map_rows.shape[0], dtype=np.int64)
	k = lookup[np.asarray(rows, dtype=np.int64)]
	if (k < 0).any():
		raise ValueError("Linhas sem janela de pontuacao (grupo com menos de sequence_length lancamentos).")
	return map_windows[k], map_positions[k]


def _compute_row_errors(
	model: TcnAutoencoder,
	dataset: SlidingWindowDataset,
	batch_size: int,
	num_workers: int,
	device: torch.device,
	progress_desc: str,
) -> np.ndarray:
	"""Erro de reconstrucao POR LINHA (``torch.inference_mode``): array float32 com uma posicao por linha do painel.

	Cada linha recebe o erro do SEU passo de tempo (media sobre as features escalares padronizadas de
	``(recon - x)^2`` naquela posicao), na janela em que ela e o ultimo passo; as primeiras
	``sequence_length - 1`` linhas de cada grupo usam a primeira janela do grupo, na posicao correspondente
	(ver ``_row_scoring_map``). Assim um lancamento extremo eleva o seu proprio grau, e nao o das
	``sequence_length - 1`` linhas seguintes cujas janelas o contem. Linhas de grupos curtos ficam NaN
	(nao pontuadas). Exige o dataset completo (nao um ``subset``).
	"""
	n_rows = int(len(dataset.sorted_row_idx))
	row_errors = np.full(n_rows, np.nan, dtype=np.float32)
	if len(dataset) == 0:
		return row_errors

	seq = int(dataset.sequence_length)
	endpoints = np.asarray(dataset.endpoint_sorted_pos, dtype=np.int64)
	endpoint_rows = np.asarray(dataset.window_spec.endpoint_row_idx, dtype=np.int64)
	first_mask = _group_first_window_mask(endpoints)
	head_offsets = np.arange(seq - 1, dtype=np.int64)
	use_pin_memory = device.type != "cpu"
	loader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=int(num_workers),
		pin_memory=use_pin_memory,
		collate_fn=dataset.collate_endpoints,
	)

	model.eval()
	offset = 0
	with torch.inference_mode():
		for scalar_x, account_x, unit_x in tqdm(loader, desc=progress_desc, unit="lote", leave=False):
			scalar_x = scalar_x.to(device, non_blocking=use_pin_memory)
			account_x = account_x.to(device, non_blocking=use_pin_memory)
			unit_x = unit_x.to(device, non_blocking=use_pin_memory)
			recon, target = model(scalar_x, account_x, unit_x)
			step_err = ((recon - target) ** 2).mean(dim=2).detach().cpu().numpy().astype(np.float32, copy=False)
			batch_len = int(step_err.shape[0])
			batch_slice = slice(offset, offset + batch_len)
			row_errors[endpoint_rows[batch_slice]] = step_err[:, seq - 1]
			if seq > 1:
				batch_first = first_mask[batch_slice]
				if batch_first.any():
					starts = endpoints[batch_slice][batch_first] - (seq - 1)
					head_rows = dataset.sorted_row_idx[starts[:, None] + head_offsets[None, :]]
					row_errors[head_rows.reshape(-1)] = step_err[batch_first, : seq - 1].reshape(-1)
			offset += batch_len
	return row_errors


def _calibrate_threshold(val_errors: np.ndarray, anomaly_significance_level: float) -> float:
	"""Determina o limiar de anomalia como o quantil ``1 - anomaly_significance_level`` dos erros por linha finitos da validação (linhas nao pontuadas, NaN, ficam fora); ``inf`` sem valores."""
	val_errors = np.asarray(val_errors, dtype=np.float64)
	val_errors = val_errors[np.isfinite(val_errors)]
	if len(val_errors) == 0:
		return float("inf")
	q = 1.0 - float(anomaly_significance_level)
	q = min(max(q, 0.0), 1.0)
	return float(np.quantile(val_errors, q=q))


def _compute_degree_stats(values: np.ndarray) -> dict[str, float]:
	"""Calcula estatísticas descritivas (contagem, média, desvio padrão, percentis e máximo) dos valores finitos de um array numérico."""
	values = np.asarray(values, dtype=np.float64)
	values = values[np.isfinite(values)]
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
	positions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Calcula valores SHAP via GradientExplainer para as janelas alvo; retorna valores médios por feature, passo temporal de pico e contribuição de pico.

	Com ``positions`` (um passo por janela alvo) cada janela e explicada pelo erro do seu passo (um explainer por
	posicao distinta), a mesma definicao do grau por linha; sem ``positions``, pelo erro medio da janela.
	"""
	if len(target_np) == 0:
		return (
			np.empty((0, background_np.shape[2]), dtype=np.float32),
			np.empty((0,), dtype=np.int32),
			np.empty((0,), dtype=np.float32),
		)
	if positions is None:
		return _explain_windows(model, background_np, target_np, batch_size, device, None)

	positions = np.asarray(positions, dtype=np.int64).reshape(-1)
	if positions.shape[0] != len(target_np):
		raise ValueError(f"positions com {positions.shape[0]} valores para {len(target_np)} janelas alvo.")
	shap_out: np.ndarray | None = None
	peak_ts_out = np.empty((len(target_np),), dtype=np.int32)
	peak_val_out = np.empty((len(target_np),), dtype=np.float32)
	for position in np.unique(positions):
		idx = np.flatnonzero(positions == position)
		values, peak_ts, peak_val = _explain_windows(model, background_np, target_np[idx], batch_size, device, int(position))
		if shap_out is None:
			shap_out = np.empty((len(target_np), values.shape[1]), dtype=np.float32)
		shap_out[idx] = values
		peak_ts_out[idx] = peak_ts
		peak_val_out[idx] = peak_val
	assert shap_out is not None
	return shap_out, peak_ts_out, peak_val_out


def _explain_windows(
	model: TcnAutoencoder,
	background_np: np.ndarray,
	target_np: np.ndarray,
	batch_size: int,
	device: torch.device,
	position: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Executa o GradientExplainer sobre ``ReconstructionErrorTemporalModel(model, position)`` em lotes e agrega por feature e por passo."""
	import shap  # importação lazy: shap só é necessário aqui

	model.eval()
	wrapped = ReconstructionErrorTemporalModel(model, position).to(device)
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
	"""Gera uma chave de string determinística para um vetor de embedding, usada para lookup inverso no dicionário de embeddings."""
	return "|".join(f"{float(v):.8f}" for v in vector.tolist())


def _save_embedding_dict(path: Path, field: str, vocab: dict[str, int], embedding_weights: np.ndarray) -> None:
	"""Serializa o vocabulário e os pesos do embedding (incluindo mapeamentos bidirecional e por vetor) em um arquivo JSON."""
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

	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as fp:
		json.dump(payload, fp, ensure_ascii=True, indent=2)


def _load_iqr_dictionary(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Carrega e valida o dicionário IQR em dois níveis (par conta/unidade e conta 1d), retornando um DataFrame para cada nível."""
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
	"""Enriquece o DataFrame de resultados com estatísticas de referência IQR (avg e median), com fallback em cascata: par → 1d → global."""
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
	"""Calcula a média e a mediana globais de ``mont_mi`` bruto (mesma base do dict_iqr) sobre o painel de treino, usadas como fallback de referência IQR."""
	series = pd.to_numeric(train_df["mont_mi"], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	model: TcnAutoencoder,
	feature_names: list[str],
	threshold: float,
	cfg: Any,
	train_history: dict[str, Any],
	training_meta: dict[str, Any] | None = None,
	shap_background: np.ndarray | None = None,
) -> None:
	"""Salva os pesos do modelo (PyTorch), metadados JSON, limiar de anomalia e tudo que o modo score-only precisa (estatisticas globais, periodo de treino, padronizacao por feature e background SHAP)."""
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

	threshold = float(threshold)
	if not np.isfinite(threshold):
		raise ValueError(f"Threshold nao finito ({threshold}) nao pode ser persistido no artefato.")

	training_meta = dict(training_meta or {})
	global_avg = float(training_meta.get("global_avg", 0.0))
	global_median = float(training_meta.get("global_median", 0.0))
	if not np.isfinite(global_avg) or not np.isfinite(global_median):
		raise ValueError(f"global_avg/global_median nao finitos ({global_avg}, {global_median}) nao podem ser persistidos.")
	training_period = dict(training_meta.get("training_period") or {"start": None, "end": None})
	scalar_dim = int(model.scalar_dim)
	feature_mean_np = training_meta.get("feature_mean")
	feature_std_np = training_meta.get("feature_std")
	feature_mean_np = np.zeros(scalar_dim, dtype=np.float32) if feature_mean_np is None else np.asarray(feature_mean_np, dtype=np.float32).reshape(-1)
	feature_std_np = np.ones(scalar_dim, dtype=np.float32) if feature_std_np is None else np.asarray(feature_std_np, dtype=np.float32).reshape(-1)
	if feature_mean_np.shape[0] != scalar_dim or feature_std_np.shape[0] != scalar_dim:
		raise ValueError(f"feature_mean/feature_std com dimensao {feature_mean_np.shape[0]}/{feature_std_np.shape[0]} diferem de scalar_dim={scalar_dim}.")
	standardize_features = bool(training_meta.get("standardize_features", False))
	short_group_stats = dict(training_meta.get("short_group_stats") or {})
	bottleneck_warning = training_meta.get("bottleneck_time_warning")
	runtime_meta = dict(training_meta.get("runtime") or {})
	shap_background_np = None if shap_background is None else np.asarray(shap_background, dtype=np.float32)

	payload = {
		"state_dict": model.state_dict(),
		"feature_names": feature_names,
		"threshold": threshold,
		"config": asdict(cfg),
		"scalar_dim": scalar_dim,
		"embedding_dim": int(model.embedding_dim),
		"input_dim": int(model.input_dim),
		"output_dim": int(model.output_dim),
		"sequence_length": int(model.sequence_length),
		"bottleneck_channels": int(model.bottleneck_channels),
		"bottleneck_time": int(model.bottleneck_time),
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": REFERENCE_BASE_COLUMN,
		"amount_feature_column": AMOUNT_FEATURE_COLUMN,
		"amount_transform": AMOUNT_TRANSFORM,
		"standardize_exempt_features": [AMOUNT_FEATURE_COLUMN],
		"training_period": training_period,
		"feature_mean": feature_mean_np,
		"feature_std": feature_std_np,
		"standardize_features": standardize_features,
		"shap_background": shap_background_np,
	}
	torch.save(payload, MODEL_PATH)

	meta = {
		"model_type": "TcnAutoencoder",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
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
		"threshold": threshold,
		"threshold_source": (
			"quantil (1 - anomaly_significance_level) do erro por linha na validacao completa (painel_test), "
			"mesma definicao do score"
		),
		"row_error_definition": (
			"media sobre as features escalares de entrada (mont_mi_z em signed_log1p, demais padronizadas) de (recon - x)^2 no passo da linha: janela em que a linha e o "
			"ultimo passo; as primeiras sequence_length - 1 linhas do grupo usam a primeira janela do grupo, na posicao "
			"correspondente; grupos com menos de sequence_length linhas nao sao pontuados"
		),
		"short_group_stats": short_group_stats,
		"oov_train_rate": float(OOV_TRAIN_RATE),
		"bottleneck_time_warning": bottleneck_warning,
		"train": train_history,
		"score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
		"global_avg": global_avg,
		"global_median": global_median,
		"reference_base_column": REFERENCE_BASE_COLUMN,
		"amount_feature_column": AMOUNT_FEATURE_COLUMN,
		"amount_transform": AMOUNT_TRANSFORM,
		"standardize_exempt_features": [AMOUNT_FEATURE_COLUMN],
		"training_period": training_period,
		"feature_mean": [float(v) for v in feature_mean_np.tolist()],
		"feature_std": [float(v) for v in feature_std_np.tolist()],
		"standardize_features": standardize_features,
		"runtime": runtime_meta,
		"shap_background_rows": 0 if shap_background_np is None else int(shap_background_np.shape[0]),
		"shap_note": (
			"shap_* explicam o erro do passo da linha na sua janela de pontuacao; cobrem apenas as features escalares "
			"(embeddings de conta/unidade omitidos), no espaco de entrada do modelo (mont_mi_z em signed_log1p; demais no "
			"espaco padronizado feature_mean/feature_std); valores agregados "
			"por |SHAP| medio no tempo, nao aditivos por construcao."
		),
	}

	with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
		json.dump(meta, fp, ensure_ascii=True, indent=2, allow_nan=False)


def _save_outputs(df: pd.DataFrame) -> None:
	"""Persiste o DataFrame de resultados em Parquet (snappy) e CSV no formato BRL dos demais modelos (``;``, data dd/mm/aaaa, numeros 1.234,56)."""
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, OUTPUT_PARQUET_PATH, compression="snappy")
	_save_csv_brl(df, OUTPUT_CSV_PATH)


_BRL_TRANSLATION = str.maketrans({",": ".", ".": ","})


def _format_brl_series(series: pd.Series) -> pd.Series:
	"""Formata numeros no padrao BRL (1.234,56) de forma vetorizada; NaN vira string vazia."""
	values = pd.to_numeric(series, errors="coerce").astype(np.float64)
	out = pd.Series("", index=series.index, dtype=object)
	mask = values.notna()
	if mask.any():
		out[mask] = values[mask].map("{:,.2f}".format).str.translate(_BRL_TRANSLATION)
	return out


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	"""CSV operacional: data em dd/mm/aaaa e montante, grau e referencias em BRL (2 casas); as demais colunas numericas (shap_*) com virgula decimal e precisao completa."""
	csv_df = df.copy()
	if "data_lancto" in csv_df.columns:
		csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
	for col in ["mont_mi", "atipico_degree", "avg", "median"]:
		if col in csv_df.columns:
			csv_df[col] = _format_brl_series(csv_df[col])
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False, decimal=",")


def _seed_everything(seed: int) -> None:
	"""Configura o estado de aleatoriedade de todas as bibliotecas utilizadas (Python, NumPy legado, NumPy default_rng, PyTorch) com a semente fornecida."""
	global _RNG
	_RNG = np.random.default_rng(seed)
	random.seed(seed)
	np.random.seed(seed)   # legacy generator — kept for library compatibility
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


# Module-level RNG instance; re-seeded by _seed_everything before any sampling.
_RNG: np.random.Generator = np.random.default_rng()


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Pipeline TCN Autoencoder: treino e score (padrao), apenas treino com --train-only, apenas score com --score-only; --recalibrate e no-op.")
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
		help="No-op por paridade com os modelos com contamination: o TCN nao usa contamination (limite = quantil 1 - anomaly_significance_level); nao le paineis nem artefatos.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)
