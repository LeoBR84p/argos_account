from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
import json
import random

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config import AUTOENCODER_CONFIG
from paths import MODELS_DIR, OUTPUT_DIR, PROCESSED_DIR

try:
	import shap
except ImportError as exc:
	raise ImportError(
		"Dependencia ausente: shap. Instale com 'pip install shap' para gerar explicacoes."
	) from exc


TRAIN_PATH = PROCESSED_DIR / "painel_train.parquet"
TEST_PATH = PROCESSED_DIR / "painel_test.parquet"
SCORE_PATH = PROCESSED_DIR / "painel_score.parquet"
DICT_IQR_PATH = MODELS_DIR / "dict_iqr.json"

MODEL_PATH = MODELS_DIR / "autoencoder.pt"
MODEL_META_PATH = MODELS_DIR / "autoencoder_meta.json"
OUTPUT_CSV_PATH = OUTPUT_DIR / "autoencoder.csv"
OUTPUT_PARQUET_PATH = OUTPUT_DIR / "autoencoder.parquet"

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


class Autoencoder(nn.Module):
	def __init__(self, input_dim: int, layer_dims: list[int], bottleneck_dim: int, dropout_rate: float) -> None:
		super().__init__()
		encoder_dims = [input_dim] + layer_dims + [bottleneck_dim]
		decoder_dims = [bottleneck_dim] + list(reversed(layer_dims)) + [input_dim]

		enc_layers: list[nn.Module] = []
		for idx in range(len(encoder_dims) - 1):
			enc_layers.append(nn.Linear(encoder_dims[idx], encoder_dims[idx + 1]))
			if idx < len(encoder_dims) - 2:
				enc_layers.append(nn.ReLU())
				enc_layers.append(nn.Dropout(dropout_rate))
		self.encoder = nn.Sequential(*enc_layers)

		dec_layers: list[nn.Module] = []
		for idx in range(len(decoder_dims) - 1):
			dec_layers.append(nn.Linear(decoder_dims[idx], decoder_dims[idx + 1]))
			if idx < len(decoder_dims) - 2:
				dec_layers.append(nn.ReLU())
		self.decoder = nn.Sequential(*dec_layers)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		z = self.encoder(x)
		return self.decoder(z)


class ReconstructionErrorModel(nn.Module):
	def __init__(self, model: Autoencoder) -> None:
		super().__init__()
		self.model = model

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		recon = self.model(x)
		# Output escalar por linha para SHAP (erro de reconstrucao).
		return ((recon - x) ** 2).mean(dim=1, keepdim=True)


def main() -> None:
	cfg = AUTOENCODER_CONFIG
	_seed_everything(cfg.random_state)
	device = torch.device(cfg.device)

	with tqdm(total=11, desc="Pipeline Autoencoder", unit="etapa") as pbar:
		train_df, test_df, score_df = _load_panels()
		pbar.set_postfix_str(
			f"train={len(train_df):,} test={len(test_df):,} score={len(score_df):,}"
		)
		pbar.update(1)

		_validate_required_columns(train_df, "painel_train")
		_validate_required_columns(test_df, "painel_test")
		_validate_required_columns(score_df, "painel_score")
		pbar.update(1)

		train_df = _prepare_reference_keys(train_df)
		test_df = _prepare_reference_keys(test_df)
		score_df = _prepare_reference_keys(score_df)
		pbar.update(1)

		x_train, feature_names = _prepare_model_matrix(train_df, cfg.input_dim)
		x_test, _ = _prepare_model_matrix(test_df, cfg.input_dim)
		x_score, _ = _prepare_model_matrix(score_df, cfg.input_dim)
		pbar.set_postfix_str(f"features={len(feature_names):,}")
		pbar.update(1)

		model = Autoencoder(
			input_dim=cfg.input_dim,
			layer_dims=cfg.layer_dims,
			bottleneck_dim=cfg.bottleneck_dim,
			dropout_rate=cfg.dropout_rate,
		).to(device)

		warm_start_info = _maybe_warm_start(model, MODEL_PATH, cfg.strict_warm_start, cfg.warm_start, device)
		pbar.set_postfix_str(
			f"warm_start_used={warm_start_info['warm_start_used']}"
		)
		pbar.update(1)

		train_history = _train_autoencoder(model, x_train, x_test, cfg, device)
		pbar.update(1)

		val_errors = _compute_reconstruction_errors(model, x_test, cfg.score_batch_size, device, "Erro validacao")
		threshold = _calibrate_threshold(val_errors, cfg.anomaly_significance_level)
		pbar.set_postfix_str(f"threshold={threshold:.6f}")
		pbar.update(1)

		score_errors = _compute_reconstruction_errors(model, x_score, cfg.score_batch_size, device, "Erro score")
		anomaly_mask = score_errors > threshold
		anomaly_count = int(anomaly_mask.sum())
		pbar.set_postfix_str(f"atipicos={anomaly_count:,}")
		pbar.update(1)

		result_df = score_df.loc[anomaly_mask].copy()
		result_df["atipico"] = 1
		result_df["atipico_degree"] = score_errors[anomaly_mask]

		dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
		global_avg, global_median = _build_global_reference_stats(train_df)
		result_df = _enrich_with_reference_stats(result_df, dict_pair_df, dict_1d_df, global_avg, global_median)
		pbar.update(1)

		if anomaly_count > 0:
			rng = np.random.default_rng(cfg.random_state)
			bg_size = min(512, len(x_train))
			bg_idx = rng.choice(len(x_train), size=bg_size, replace=False)
			background_np = x_train[bg_idx]
			target_np = x_score[anomaly_mask]
			shap_values = _compute_shap_values(model, background_np, target_np, cfg.score_batch_size, device)
			for idx, feature_name in enumerate(feature_names):
				result_df[f"shap_{feature_name}"] = shap_values[:, idx]
		else:
			for feature_name in feature_names:
				result_df[f"shap_{feature_name}"] = pd.Series(dtype="float32")
		pbar.update(1)

		ordered_columns = OUTPUT_BASE_COLUMNS + [f"shap_{name}" for name in feature_names]
		result_df = result_df.loc[:, [col for col in ordered_columns if col in result_df.columns]].copy()

		_persist_model(model, feature_names, threshold, cfg, train_history, warm_start_info)
		_save_outputs(result_df)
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


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = df["area_depto"].astype(str)
	base_col = "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"
	if base_col not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
	df["mont_mi"] = pd.to_numeric(df[base_col], errors="coerce")
	df["sign"] = np.where(df["mont_mi"].ge(0) & df["mont_mi"].notna(), "positive", "negative")
	return df


def _prepare_model_matrix(df: pd.DataFrame, input_dim: int) -> tuple[np.ndarray, list[str]]:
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

	feature_names = list(SCALAR_FEATURES)
	frames = [base]

	for column in tqdm(EMBEDDING_FEATURES, desc="Expandindo embeddings", unit="coluna", leave=False):
		expanded_array, expanded_names = _expand_embedding_column(df[column], column)
		frames.append(expanded_array)
		feature_names.extend(expanded_names)

	matrix = np.concatenate(frames, axis=1).astype(np.float32, copy=False)
	matrix, feature_names = _enforce_input_dim(matrix, feature_names, input_dim)
	return matrix, feature_names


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


def _enforce_input_dim(matrix: np.ndarray, feature_names: list[str], input_dim: int) -> tuple[np.ndarray, list[str]]:
	current_dim = matrix.shape[1]
	if current_dim == input_dim:
		return matrix, feature_names

	if current_dim > input_dim:
		return matrix[:, :input_dim], feature_names[:input_dim]

	pad_dim = input_dim - current_dim
	padding = np.zeros((matrix.shape[0], pad_dim), dtype=np.float32)
	padded = np.concatenate([matrix, padding], axis=1)
	pad_names = [f"pad_{idx}" for idx in range(pad_dim)]
	return padded, feature_names + pad_names


def _maybe_warm_start(
	model: Autoencoder,
	model_path: Path,
	strict_warm_start: bool,
	warm_start: bool,
	device: torch.device,
) -> dict[str, Any]:
	info = {
		"warm_start_requested": bool(warm_start),
		"warm_start_source_found": False,
		"warm_start_used": False,
		"warm_start_fallback_reason": None,
	}
	if not warm_start:
		return info

	if not model_path.exists():
		info["warm_start_fallback_reason"] = "modelo_anterior_inexistente"
		return info

	info["warm_start_source_found"] = True
	checkpoint = torch.load(model_path, map_location=device)
	state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else checkpoint
	if state_dict is None:
		if strict_warm_start:
			raise RuntimeError("Falha no warm start: checkpoint sem state_dict.")
		info["warm_start_fallback_reason"] = "checkpoint_sem_state_dict"
		return info
	try:
		model.load_state_dict(state_dict, strict=True)
		info["warm_start_used"] = True
		return info
	except Exception as exc:  # noqa: BLE001
		if strict_warm_start:
			raise RuntimeError(f"Falha no warm start com strict_warm_start=True: {exc}") from exc
		info["warm_start_fallback_reason"] = f"incompatibilidade_pesos: {exc}"
		return info


def _train_autoencoder(
	model: Autoencoder,
	x_train: np.ndarray,
	x_val: np.ndarray,
	cfg: Any,
	device: torch.device,
) -> dict[str, Any]:
	optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
	scheduler = ReduceLROnPlateau(
		optimizer,
		mode="min",
		factor=cfg.scheduler_factor,
		patience=cfg.scheduler_patience,
	)
	criterion = nn.MSELoss(reduction="mean")

	train_clean = torch.from_numpy(x_train)
	val_clean = torch.from_numpy(x_val)
	train_loader = DataLoader(
		TensorDataset(train_clean),
		batch_size=cfg.batch_size,
		shuffle=True,
		num_workers=cfg.train_num_workers,
	)
	val_loader = DataLoader(
		TensorDataset(val_clean),
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=cfg.train_num_workers,
	)

	best_val = float("inf")
	best_epoch = 0
	best_state = None
	patience_counter = 0
	history: list[dict[str, float]] = []

	epoch_bar = tqdm(range(cfg.epochs), desc="Treinando autoencoder", unit="epoca")
	for epoch in epoch_bar:
		model.train()

		train_loss_acc = 0.0
		train_batches = 0
		train_iter = tqdm(
			train_loader,
			desc=f"Epoch {epoch + 1} treino",
			unit="batch",
			leave=False,
			disable=not cfg.batch_progress,
		)
		for (x_batch,) in train_iter:
			x_target = x_batch.to(device)
			if cfg.noise_resample_each_epoch:
				x_in = _apply_noise_on_batch(
					x_target,
					fraction=cfg.noise_fraction_train,
					noise_std=cfg.noise_std,
				)
			else:
				x_in = x_target
			optimizer.zero_grad(set_to_none=True)
			recon = model(x_in)
			loss = criterion(recon, x_target)
			loss.backward()
			optimizer.step()
			train_loss_acc += float(loss.item())
			train_batches += 1

		train_loss = train_loss_acc / max(train_batches, 1)

		model.eval()
		val_loss_acc = 0.0
		val_batches = 0
		with torch.no_grad():
			val_iter = tqdm(
				val_loader,
				desc=f"Epoch {epoch + 1} validacao",
				unit="batch",
				leave=False,
				disable=not cfg.batch_progress,
			)
			for (x_batch,) in val_iter:
				x_target = x_batch.to(device)
				recon = model(x_target)
				loss = criterion(recon, x_target)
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
		history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

		if val_loss < best_val:
			best_val = val_loss
			best_epoch = epoch + 1
			best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			patience_counter = 0
		else:
			patience_counter += 1

		if patience_counter >= cfg.early_stopping_patience:
			break

	if best_state is not None:
		model.load_state_dict(best_state)

	return {
		"best_val_loss": float(best_val),
		"best_epoch": int(best_epoch),
		"epochs_ran": int(len(history)),
		"history": history,
	}


def _apply_noise_on_batch(x_target: torch.Tensor, fraction: float, noise_std: float) -> torch.Tensor:
	x_in = x_target.clone()
	if fraction <= 0.0 or noise_std <= 0.0 or len(x_in) == 0:
		return x_in

	noise_rows = int(len(x_in) * fraction)
	if noise_rows <= 0:
		noise_rows = 1
	indices = torch.randperm(len(x_in), device=x_in.device)[:noise_rows]
	noise = torch.randn((noise_rows, x_in.shape[1]), device=x_in.device) * float(noise_std)
	x_in[indices] = x_in[indices] + noise
	return x_in


def _compute_reconstruction_errors(
	model: Autoencoder,
	matrix: np.ndarray,
	batch_size: int,
	device: torch.device,
	progress_desc: str,
) -> np.ndarray:
	model.eval()
	errors = np.empty(len(matrix), dtype=np.float32)
	with torch.no_grad():
		for start in tqdm(range(0, len(matrix), batch_size), desc=progress_desc, unit="lote", leave=False):
			stop = min(start + batch_size, len(matrix))
			x = torch.from_numpy(matrix[start:stop]).to(device)
			recon = model(x)
			err = ((recon - x) ** 2).mean(dim=1)
			errors[start:stop] = err.detach().cpu().numpy().astype(np.float32)
	return errors


def _calibrate_threshold(val_errors: np.ndarray, anomaly_significance_level: float) -> float:
	if len(val_errors) == 0:
		return float("inf")
	q = 1.0 - float(anomaly_significance_level)
	q = min(max(q, 0.0), 1.0)
	return float(np.quantile(val_errors, q=q))


def _compute_shap_values(
	model: Autoencoder,
	background_np: np.ndarray,
	target_np: np.ndarray,
	batch_size: int,
	device: torch.device,
) -> np.ndarray:
	if len(target_np) == 0:
		return np.empty((0, background_np.shape[1]), dtype=np.float32)

	model.eval()
	wrapped = ReconstructionErrorModel(model).to(device)
	background_tensor = torch.from_numpy(background_np).to(device)
	explainer = shap.GradientExplainer(wrapped, background_tensor)

	chunks: list[np.ndarray] = []
	for start in tqdm(range(0, len(target_np), batch_size), desc="Calculando SHAP", unit="lote", leave=False):
		stop = min(start + batch_size, len(target_np))
		target_tensor = torch.from_numpy(target_np[start:stop]).to(device)
		shap_values = explainer.shap_values(target_tensor)
		if isinstance(shap_values, list):
			arr = np.asarray(shap_values[0], dtype=np.float32)
		else:
			arr = np.asarray(shap_values, dtype=np.float32)
		if arr.ndim == 3:
			arr = arr[:, :, 0]
		chunks.append(arr)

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
	model: Autoencoder,
	feature_names: list[str],
	threshold: float,
	cfg: Any,
	train_history: dict[str, Any],
	warm_start_info: dict[str, Any],
) -> None:
	MODELS_DIR.mkdir(parents=True, exist_ok=True)

	payload = {
		"state_dict": model.state_dict(),
		"feature_names": feature_names,
		"threshold": threshold,
		"config": asdict(cfg),
	}
	torch.save(payload, MODEL_PATH)

	meta = {
		"model_type": "Autoencoder",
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
		"config": asdict(cfg),
		"input_dim": int(cfg.input_dim),
		"feature_names": feature_names,
		"threshold": float(threshold),
		"threshold_source": "quantil de reconstruction error em painel_test",
		"train": train_history,
		"warm_start": warm_start_info,
	}

	with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
		json.dump(meta, fp, ensure_ascii=True, indent=2)


def _save_outputs(df: pd.DataFrame) -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, OUTPUT_PARQUET_PATH, compression="brotli", compression_level=11)
	df.to_csv(OUTPUT_CSV_PATH, sep=";", encoding="utf-8", index=False)


def _seed_everything(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
	main()