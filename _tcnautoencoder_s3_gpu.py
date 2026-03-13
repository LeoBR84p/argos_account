from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import json
import math
import os
import random
from urllib.parse import urlparse

import boto3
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


# =========================
# Configuracao standalone
# =========================


@dataclass(frozen=True)
class RunConfig:
    s3_base_url: str = "https://decoi-ml-contabil.s3.sa-east-1.amazonaws.com/"

    # Nomes de arquivos esperados no bucket
    train_key: str = "painel_train.parquet"
    test_key: str = "painel_test.parquet"
    score_key: str = "painel_score.parquet"
    dict_account_key: str = "dict_account.json"
    dict_unit_key: str = "dict_unit.json"
    dict_iqr_key: str = "dict_iqr.json"

    # Prefixos de saida no mesmo bucket
    output_prefix: str = "output"
    model_prefix: str = "models"
    log_prefix: str = "log"

    # Runtime AWS (16 vCPUs / 200GB RAM)
    require_cuda: bool = True
    cpu_threads: int = 16
    interop_threads: int = 16
    dataloader_workers: int = 8
    prefetch_factor: int = 4
    pin_memory: bool = True
    random_state: int = 67

    # TCN
    sequence_length: int = 30
    bottleneck_channels: int = 16
    bottleneck_time: int = 5
    dropout: float = 0.10
    kernel_size: int = 3

    # Training
    batch_size: int = 1024
    score_batch_size: int = 4096
    epochs: int = 150
    learning_rate: float = 5e-4
    patience: int = 15
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    anomaly_significance_level: float = 0.005


CFG = RunConfig()


# Features iguais ao autoencoder
SCALAR_FEATURES = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]
EMBEDDING_DIM = 15
FEATURE_ABS_CLIP = 1_000_000.0
OOV_TOKEN = "OOV"
AUTO_TOKEN = "AUTO"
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


# =========================
# Infra S3 e logging
# =========================


@dataclass(frozen=True)
class S3Location:
    bucket: str
    prefix: str


def parse_s3_base_url(url: str) -> S3Location:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"URL invalida: {url}")

    host_parts = parsed.netloc.split(".")
    if len(host_parts) < 3 or host_parts[1] != "s3":
        raise ValueError(f"Host S3 nao reconhecido: {parsed.netloc}")

    bucket = host_parts[0]
    prefix = parsed.path.strip("/")
    return S3Location(bucket=bucket, prefix=prefix)


def s3_join(prefix: str, key: str) -> str:
    if not prefix:
        return key
    return f"{prefix.rstrip('/')}/{key.lstrip('/')}"


def make_local_dirs(root: Path) -> dict[str, Path]:
    dirs = {
        "root": root,
        "input": root / "input",
        "output": root / "output",
        "model": root / "models",
        "log": root / "log",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


class JsonlLogger:
    def __init__(self, path: Path, executed_file: str) -> None:
        self.path = path
        self.executed_file = executed_file
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: str, start: datetime, result: Any) -> None:
        payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "arquivo": self.executed_file,
            "etapa": step,
            "inicio": start.isoformat(timespec="seconds"),
            "fim": datetime.now().isoformat(timespec="seconds"),
            "resultado": result,
        }
        with open(self.path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, ensure_ascii=False) + "\n")


def download_file(s3: Any, bucket: str, key: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, key, str(local_path))


def upload_file(s3: Any, local_path: Path, bucket: str, key: str) -> None:
    s3.upload_file(str(local_path), bucket, key)


# =========================
# Modelo e dataset
# =========================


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


@dataclass(frozen=True)
class SlidingWindowSpec:
    sorted_row_idx: np.ndarray
    endpoint_sorted_pos: np.ndarray
    endpoint_row_idx: np.ndarray
    sequence_length: int

    @property
    def count(self) -> int:
        return int(self.endpoint_sorted_pos.shape[0])


class SlidingWindowDataset(Dataset):
    def __init__(self, dense_matrix: np.ndarray, spec: SlidingWindowSpec) -> None:
        self.dense_matrix = dense_matrix
        self.sorted_row_idx = spec.sorted_row_idx
        self.endpoint_sorted_pos = spec.endpoint_sorted_pos
        self.sequence_length = int(spec.sequence_length)
        self.offsets = np.arange(self.sequence_length, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.endpoint_sorted_pos)

    def __getitem__(self, idx: int) -> int:
        return int(self.endpoint_sorted_pos[idx])

    def collate_endpoints(self, batch_endpoints: list[int]) -> torch.Tensor:
        endpoints = np.asarray(batch_endpoints, dtype=np.int64)
        starts = endpoints - (self.sequence_length - 1)
        sorted_pos = starts[:, None] + self.offsets[None, :]
        row_idx = self.sorted_row_idx[sorted_pos]
        x = self.dense_matrix[row_idx].astype(np.float32, copy=False)
        return torch.from_numpy(x)

    def materialize_by_indices(self, sample_idx: np.ndarray) -> np.ndarray:
        if len(sample_idx) == 0:
            return np.empty((0, self.sequence_length, self.dense_matrix.shape[1]), dtype=np.float32)
        endpoints = self.endpoint_sorted_pos[sample_idx]
        starts = endpoints - (self.sequence_length - 1)
        sorted_pos = starts[:, None] + self.offsets[None, :]
        row_idx = self.sorted_row_idx[sorted_pos]
        return self.dense_matrix[row_idx].astype(np.float32, copy=False)


# =========================
# Dados
# =========================


def _normalize_category(value: Any, fill_auto: bool) -> str:
    if pd.isna(value):
        return AUTO_TOKEN if fill_auto else OOV_TOKEN
    text = str(value).strip()
    if not text:
        return AUTO_TOKEN if fill_auto else OOV_TOKEN
    return text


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


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["no_conta_5d"] = out["no_conta_5d"].astype(str)
    out["no_conta_1d"] = out["no_conta_5d"].str[0]
    out["area_depto"] = out["area_depto"].map(lambda x: _normalize_category(x, fill_auto=True))
    base_col = "mont_mi" if "mont_mi" in out.columns else "mont_mi_w"
    if base_col not in out.columns:
        raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
    out["mont_mi"] = pd.to_numeric(out[base_col], errors="coerce")
    out["sign"] = np.where(out["mont_mi"].ge(0) & out["mont_mi"].notna(), "positive", "negative")
    return out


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
        vectors.append(embedding_map.get(token, oov_vec))
    return np.vstack(vectors).astype(np.float32, copy=False)


def _prepare_dense_matrix(
    df: pd.DataFrame,
    account_vectors: dict[str, np.ndarray],
    unit_vectors: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    scalar_matrix, scalar_names = _prepare_scalar_matrix(df)
    account_matrix = _map_embeddings(df["no_conta_5d"], account_vectors, fill_auto=False)
    unit_matrix = _map_embeddings(df["area_depto"], unit_vectors, fill_auto=True)
    dense = np.column_stack([scalar_matrix, account_matrix, unit_matrix]).astype(np.float32, copy=False)

    names = scalar_names + [f"no_conta_5d_emb_{i}" for i in range(EMBEDDING_DIM)] + [
        f"area_depto_emb_{i}" for i in range(EMBEDDING_DIM)
    ]
    return dense, names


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

    return SlidingWindowSpec(
        sorted_row_idx=work["_row_idx"].to_numpy().astype(np.int64, copy=False),
        endpoint_sorted_pos=endpoints["_sorted_pos"].to_numpy().astype(np.int64, copy=False),
        endpoint_row_idx=endpoints["_row_idx"].to_numpy().astype(np.int64, copy=False),
        sequence_length=int(sequence_length),
    )


# =========================
# Treino e score
# =========================


def _configure_runtime(cfg: RunConfig) -> None:
    torch.set_num_threads(cfg.cpu_threads)
    try:
        torch.set_num_interop_threads(cfg.interop_threads)
    except RuntimeError:
        pass


@torch.no_grad()
def _compute_reconstruction_errors(
    model: TcnAutoencoder,
    dataset: SlidingWindowDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    progress_desc: str,
    pin_memory: bool,
    prefetch_factor: int,
) -> np.ndarray:
    if len(dataset) == 0:
        return np.empty((0,), dtype=np.float32)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and device.type == "cuda",
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=dataset.collate_endpoints,
    )

    model.eval()
    errors = np.empty(len(dataset), dtype=np.float32)
    offset = 0
    for x in tqdm(loader, desc=progress_desc, unit="lote", leave=False):
        x = x.to(device, non_blocking=(device.type == "cuda"))
        recon = model(x)
        err = ((recon - x) ** 2).mean(dim=(1, 2))
        err_np = err.detach().cpu().numpy().astype(np.float32)
        b = len(err_np)
        errors[offset : offset + b] = err_np
        offset += b
    return errors


def _train_model(
    model: TcnAutoencoder,
    train_dataset: SlidingWindowDataset,
    val_dataset: SlidingWindowDataset,
    cfg: RunConfig,
    device: torch.device,
    logger: JsonlLogger,
    total_steps: int,
) -> dict[str, Any]:
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = nn.MSELoss(reduction="mean")
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.dataloader_workers,
        pin_memory=cfg.pin_memory and device.type == "cuda",
        persistent_workers=cfg.dataloader_workers > 0,
        prefetch_factor=cfg.prefetch_factor if cfg.dataloader_workers > 0 else None,
        collate_fn=train_dataset.collate_endpoints,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.dataloader_workers,
        pin_memory=cfg.pin_memory and device.type == "cuda",
        persistent_workers=cfg.dataloader_workers > 0,
        prefetch_factor=cfg.prefetch_factor if cfg.dataloader_workers > 0 else None,
        collate_fn=val_dataset.collate_endpoints,
    )

    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience_counter = 0
    history: list[dict[str, float]] = []

    epoch_bar = tqdm(range(cfg.epochs), desc="Treinando TCN Autoencoder", unit="epoca")
    for epoch in epoch_bar:
        epoch_start = datetime.now()

        model.train()
        train_loss_acc = 0.0
        train_batches = 0
        for x_batch in tqdm(train_loader, desc=f"Epoch {epoch + 1} treino", unit="batch", leave=False):
            x_batch = x_batch.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                recon = model(x_batch)
                loss = criterion(recon, x_batch)
            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            if cfg.gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.gradient_clip))
            scaler.step(optimizer)
            scaler.update()

            train_loss_acc += float(loss.item())
            train_batches += 1

        train_loss = train_loss_acc / max(train_batches, 1)

        model.eval()
        val_loss_acc = 0.0
        val_batches = 0
        with torch.no_grad():
            for x_batch in tqdm(val_loader, desc=f"Epoch {epoch + 1} validacao", unit="batch", leave=False):
                x_batch = x_batch.to(device, non_blocking=(device.type == "cuda"))
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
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
        logger.log(
            step=f"8/{total_steps} - treinar autoencoder temporal - epoch {epoch + 1}/{cfg.epochs}",
            start=epoch_start,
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


def _calibrate_threshold(val_errors: np.ndarray, anomaly_significance_level: float) -> float:
    if len(val_errors) == 0:
        return float("inf")
    q = 1.0 - float(anomaly_significance_level)
    q = min(max(q, 0.0), 1.0)
    return float(np.quantile(val_errors, q=q))


# =========================
# Estatisticas IQR
# =========================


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


def _build_global_reference_stats(train_df: pd.DataFrame) -> tuple[float, float]:
    base_col = "mont_mi_w" if "mont_mi_w" in train_df.columns else "mont_mi"
    series = pd.to_numeric(train_df[base_col], errors="coerce").dropna()
    if series.empty:
        return 0.0, 0.0
    return float(series.mean()), float(series.median())


# =========================
# Main
# =========================


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _required_columns_check(df: pd.DataFrame, label: str) -> None:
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
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")

    if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
        raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")


def main() -> None:
    cfg = CFG
    _configure_runtime(cfg)
    _seed_everything(cfg.random_state)

    if cfg.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA obrigatorio por configuracao, mas GPU nao foi detectada.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s3loc = parse_s3_base_url(cfg.s3_base_url)
    s3 = boto3.client("s3")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    local_root = Path("/tmp") / f"tcnautoencoder_s3_gpu_{run_id}"
    dirs = make_local_dirs(local_root)

    logger = JsonlLogger(dirs["log"] / "tcnautoencoder_log.jsonl", executed_file=Path(__file__).name)
    total_steps = 12

    def log_step(idx: int, name: str, start: datetime, result: str) -> None:
        logger.log(step=f"{idx}/{total_steps} - {name}", start=start, result=result)

    # 1) download
    step_start = datetime.now()
    local_train = dirs["input"] / Path(cfg.train_key).name
    local_test = dirs["input"] / Path(cfg.test_key).name
    local_score = dirs["input"] / Path(cfg.score_key).name
    local_dict_account = dirs["input"] / Path(cfg.dict_account_key).name
    local_dict_unit = dirs["input"] / Path(cfg.dict_unit_key).name
    local_dict_iqr = dirs["input"] / Path(cfg.dict_iqr_key).name

    download_file(s3, s3loc.bucket, s3_join(s3loc.prefix, cfg.train_key), local_train)
    download_file(s3, s3loc.bucket, s3_join(s3loc.prefix, cfg.test_key), local_test)
    download_file(s3, s3loc.bucket, s3_join(s3loc.prefix, cfg.score_key), local_score)
    download_file(s3, s3loc.bucket, s3_join(s3loc.prefix, cfg.dict_account_key), local_dict_account)
    download_file(s3, s3loc.bucket, s3_join(s3loc.prefix, cfg.dict_unit_key), local_dict_unit)
    download_file(s3, s3loc.bucket, s3_join(s3loc.prefix, cfg.dict_iqr_key), local_dict_iqr)
    log_step(1, "baixar arquivos do S3", step_start, "download_ok")

    # 2) load
    step_start = datetime.now()
    train_df = pd.read_parquet(local_train, engine="pyarrow", columns=[c for c in LOAD_COLUMNS if c in pq.ParquetFile(local_train).schema_arrow.names])
    test_df = pd.read_parquet(local_test, engine="pyarrow", columns=[c for c in LOAD_COLUMNS if c in pq.ParquetFile(local_test).schema_arrow.names])
    score_df = pd.read_parquet(local_score, engine="pyarrow", columns=[c for c in LOAD_COLUMNS if c in pq.ParquetFile(local_score).schema_arrow.names])
    log_step(2, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}; score={len(score_df)}")

    # 3) validate/prepare
    step_start = datetime.now()
    _required_columns_check(train_df, "train")
    _required_columns_check(test_df, "test")
    _required_columns_check(score_df, "score")
    train_df = _prepare_reference_keys(train_df)
    test_df = _prepare_reference_keys(test_df)
    score_df = _prepare_reference_keys(score_df)
    log_step(3, "validar e preparar chaves", step_start, "validacao_ok")

    # 4) embeddings/dicts
    step_start = datetime.now()
    account_vectors = _load_embedding_dict(local_dict_account)
    unit_vectors = _load_embedding_dict(local_dict_unit)
    dict_pair_df, dict_1d_df = _load_iqr_dictionary(local_dict_iqr)
    log_step(4, "carregar dicionarios", step_start, f"account={len(account_vectors)}; unit={len(unit_vectors)}")

    # 5) dense
    step_start = datetime.now()
    dense_train, dense_feature_names = _prepare_dense_matrix(train_df, account_vectors, unit_vectors)
    dense_test, _ = _prepare_dense_matrix(test_df, account_vectors, unit_vectors)
    dense_score, _ = _prepare_dense_matrix(score_df, account_vectors, unit_vectors)
    log_step(5, "montar matriz densa", step_start, f"features={len(dense_feature_names)}")

    # 6) windows
    step_start = datetime.now()
    train_spec = _build_sliding_windows(train_df, cfg.sequence_length)
    test_spec = _build_sliding_windows(test_df, cfg.sequence_length)
    score_spec = _build_sliding_windows(score_df, cfg.sequence_length)
    log_step(
        6,
        "construir janelas",
        step_start,
        f"train_windows={train_spec.count}; test_windows={test_spec.count}; score_windows={score_spec.count}",
    )

    if train_spec.count == 0 or test_spec.count == 0:
        raise RuntimeError("Janelas insuficientes para treino/validacao.")

    train_ds = SlidingWindowDataset(dense_train, train_spec)
    test_ds = SlidingWindowDataset(dense_test, test_spec)
    score_ds = SlidingWindowDataset(dense_score, score_spec)

    # 7) model
    step_start = datetime.now()
    model = TcnAutoencoder(
        input_dim=dense_train.shape[1],
        sequence_length=cfg.sequence_length,
        bottleneck_channels=cfg.bottleneck_channels,
        bottleneck_time=cfg.bottleneck_time,
        kernel_size=cfg.kernel_size,
        dropout=cfg.dropout,
    ).to(device)
    log_step(7, "inicializar modelo", step_start, f"device={device.type}; input_dim={dense_train.shape[1]}")

    # 8) train
    step_start = datetime.now()
    train_history = _train_model(model, train_ds, test_ds, cfg, device, logger, total_steps)
    log_step(8, "treinar modelo", step_start, f"epochs_ran={train_history['epochs_ran']}")

    # 9) threshold
    step_start = datetime.now()
    val_errors = _compute_reconstruction_errors(
        model,
        test_ds,
        cfg.score_batch_size,
        cfg.dataloader_workers,
        device,
        "Erro validacao",
        cfg.pin_memory,
        cfg.prefetch_factor,
    )
    threshold = _calibrate_threshold(val_errors, cfg.anomaly_significance_level)
    log_step(9, "calibrar threshold", step_start, f"threshold={threshold:.6f}")

    # 10) score
    step_start = datetime.now()
    score_errors = _compute_reconstruction_errors(
        model,
        score_ds,
        cfg.score_batch_size,
        cfg.dataloader_workers,
        device,
        "Erro score",
        cfg.pin_memory,
        cfg.prefetch_factor,
    )
    score_window_anomaly_mask = score_errors > threshold
    row_error = np.full(len(score_df), np.nan, dtype=np.float32)
    row_error[score_spec.endpoint_row_idx] = score_errors
    row_anomaly_mask = np.zeros(len(score_df), dtype=bool)
    row_anomaly_mask[score_spec.endpoint_row_idx] = score_window_anomaly_mask
    anomaly_count = int(row_anomaly_mask.sum())
    log_step(10, "aplicar score", step_start, f"atipicos={anomaly_count}")

    # 11) enrich/save local
    step_start = datetime.now()
    result_df = score_df.loc[row_anomaly_mask].copy()
    result_df["atipico"] = 1
    result_df["atipico_degree"] = row_error[row_anomaly_mask]
    global_avg, global_median = _build_global_reference_stats(train_df)
    result_df = _enrich_with_reference_stats(result_df, dict_pair_df, dict_1d_df, global_avg, global_median)

    ordered_columns = OUTPUT_BASE_COLUMNS
    result_df = result_df.loc[:, [c for c in ordered_columns if c in result_df.columns]].copy()

    local_csv = dirs["output"] / "tcnautoencoder_gpu.csv"
    local_parquet = dirs["output"] / "tcnautoencoder_gpu.parquet"
    local_model = dirs["model"] / "tcnautoencoder_gpu.pt"
    local_meta = dirs["model"] / "tcnautoencoder_gpu_meta.json"

    table = pa.Table.from_pandas(result_df, preserve_index=False)
    pq.write_table(table, local_parquet, compression="zstd")

    csv_df = result_df.copy()
    if "data_lancto" in csv_df.columns:
        csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce")
    csv_df.to_csv(local_csv, sep=";", encoding="utf-8", index=False, decimal=",", date_format="%d/%m/%Y")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_names": dense_feature_names,
            "threshold": float(threshold),
            "config": asdict(cfg),
            "input_dim": int(model.input_dim),
            "sequence_length": int(model.sequence_length),
            "bottleneck_channels": int(model.bottleneck_channels),
            "bottleneck_time": int(model.bottleneck_time),
        },
        local_model,
    )

    with open(local_meta, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "model_type": "TcnAutoencoder",
                "device": device.type,
                "threshold": float(threshold),
                "train": train_history,
                "files": {
                    "csv": str(local_csv),
                    "parquet": str(local_parquet),
                    "model": str(local_model),
                },
            },
            fp,
            ensure_ascii=True,
            indent=2,
        )

    log_step(11, "gerar artefatos locais", step_start, f"parquet_registros={len(result_df)}")

    # 12) upload S3
    step_start = datetime.now()
    out_csv_key = s3_join(s3loc.prefix, f"{cfg.output_prefix}/tcnautoencoder_gpu.csv")
    out_parquet_key = s3_join(s3loc.prefix, f"{cfg.output_prefix}/tcnautoencoder_gpu.parquet")
    out_model_key = s3_join(s3loc.prefix, f"{cfg.model_prefix}/tcnautoencoder_gpu.pt")
    out_meta_key = s3_join(s3loc.prefix, f"{cfg.model_prefix}/tcnautoencoder_gpu_meta.json")
    out_log_key = s3_join(s3loc.prefix, f"{cfg.log_prefix}/tcnautoencoder_gpu_log.jsonl")

    upload_file(s3, local_csv, s3loc.bucket, out_csv_key)
    upload_file(s3, local_parquet, s3loc.bucket, out_parquet_key)
    upload_file(s3, local_model, s3loc.bucket, out_model_key)
    upload_file(s3, local_meta, s3loc.bucket, out_meta_key)
    upload_file(s3, logger.path, s3loc.bucket, out_log_key)

    log_step(12, "upload S3", step_start, "upload_ok")

    print("Execucao concluida")
    print(f"CSV S3: s3://{s3loc.bucket}/{out_csv_key}")
    print(f"Parquet S3: s3://{s3loc.bucket}/{out_parquet_key}")
    print(f"Model S3: s3://{s3loc.bucket}/{out_model_key}")
    print(f"Meta S3: s3://{s3loc.bucket}/{out_meta_key}")
    print(f"Log S3: s3://{s3loc.bucket}/{out_log_key}")


if __name__ == "__main__":
    main()
