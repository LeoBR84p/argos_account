from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
import hashlib
import json
import os
import random
import sys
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config import AUTOENCODER_CONFIG, AUTOENCODER_OOV_TRAIN_RATE, AUTO_TOKEN, EMBEDDING_DIM, FEATURE_ABS_CLIP, OOV_TOKEN
from helpers import get_general_logger, log_execution_event
from helpers import get_drift_logger, log_drift_event
from paths import (
    AUTOENCODER_META_PATH,
    AUTOENCODER_MODEL_PATH,
    AUTOENCODER_OUTPUT_CSV_PATH,
    AUTOENCODER_OUTPUT_PARQUET_PATH,
    DICT_ACCOUNT_AUTOENCODER_PATH,
    DICT_IQR_PATH,
    DICT_UNIT_AUTOENCODER_PATH,
    MODEL_ARTIFACTS_DIR,
    PANEL_SCORE_PATH,
    PANEL_TEST_PATH,
    PANEL_TRAIN_PATH,
    OUTPUT_DIR,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = AUTOENCODER_MODEL_PATH
MODEL_META_PATH = AUTOENCODER_META_PATH
OUTPUT_CSV_PATH = AUTOENCODER_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = AUTOENCODER_OUTPUT_PARQUET_PATH
CHECKPOINT_PATH = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_checkpoint.pt")
# Versao do esquema do artefato para o modo score-only (o score-only exige versao >= a atual):
#   2 = alem das chaves do schema 1, o artefato carrega feature_mean/feature_std (padronizacao por feature);
#   3 = montante sempre de mont_mi_z (valor bruto na regua do treino) nos tres paineis, embedding OOV treinado
#       e referencias (sign, avg/median globais) em mont_mi bruto;
#   4 = mont_mi_z entra como sign(z)*log1p(|z|) (amount_transform="signed_log1p") e fica fora da padronizacao
#       (feature_mean=0, feature_std=1 nessa coluna);
#   5 = vocabulario com indices contiguos (o token OOV do painel nao abre buraco na numeracao) e escrita atomica.
SCORE_ONLY_SCHEMA_VERSION = 5
# Versao do checkpoint de treino: 3 = com fingerprint (dados + config de treino + esquema); checkpoints sem
# fingerprint ou com fingerprint diferente sao ignorados (treino do zero).
CHECKPOINT_SCHEMA_VERSION = 3
# Fracao das linhas de cada lote de treino cujos indices de conta e de area (independentemente) sao trocados pelo
# indice OOV, para o embedding OOV aprender "conta/area desconhecida" (no score, contas novas caem em OOV).
# Gerador com semente fixa (random_state + 1), salvo no checkpoint. Nao se aplica a validacao nem ao score.
OOV_TRAIN_RATE = AUTOENCODER_OOV_TRAIN_RATE  # config.py
OOV_INDEX = 0
# Coluna de montante usada como feature nos tres paineis (contrato de features): valor bruto padronizado pela
# regua do painel_train (media/desvio do winsorizado). O modelo ve as caudas naturais no treino e o threshold
# (quantil da validacao) fica na mesma escala do score.
AMOUNT_FEATURE_COLUMN = "mont_mi_z"
# mont_mi_z ja vem padronizado pela regua robusta (winsorizada) do painel_train; caudas contabeis (|z| em milhares)
# dominariam o MSE e inflariam o desvio bruto. Na entrada vira sign(z)*log1p(|z|) (monotona, preserva o sinal e
# comprime so a cauda) e fica fora de feature_mean/feature_std (identidade). Mesma transformacao no treino,
# validacao, score, score-only, background/explicacao SHAP e alvo do denoising (tudo sai de _prepare_scalar_matrix).
AMOUNT_TRANSFORM = "signed_log1p"
# Base das referencias de saida (sign, avg/median globais), a mesma do dict_iqr: montante bruto.
REFERENCE_BASE_COLUMN = "mont_mi"
# SHAP (expected gradients, mesmo algoritmo e mesma sequencia de numeros aleatorios do shap.GradientExplainer; ver
# _expected_gradients): amostras por alvo (default do shap) e amostras por forward/backward (so desempenho).
SHAP_NSAMPLES = 200
SHAP_GRAD_BATCH_SAMPLES = 4096
SHAP_SCOPE_NOTE = (
    "shap_* cobrem apenas as 7 features escalares, no espaco de entrada do modelo: mont_mi_z como sign(z)*log1p(|z|) "
    "(fora da padronizacao), demais no espaco padronizado (feature_mean/feature_std); "
    "as contribuicoes dos embeddings de conta/area sao omitidas, logo os valores nao sao aditivos por construcao."
)

SCALAR_FEATURES = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]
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


class Autoencoder(nn.Module):
    def __init__(
        self,
        scalar_dim: int,
        account_vocab_size: int,
        unit_vocab_size: int,
        layer_dims: list[int],
        bottleneck_dim: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        self.scalar_dim = int(scalar_dim)
        self.embedding_dim = int(EMBEDDING_DIM)
        self.account_embedding = nn.Embedding(account_vocab_size, self.embedding_dim)
        self.unit_embedding = nn.Embedding(unit_vocab_size, self.embedding_dim)
        self.input_dim = self.scalar_dim + (2 * self.embedding_dim)
        self.output_dim = self.scalar_dim

        encoder_dims = [self.input_dim] + layer_dims + [bottleneck_dim]
        decoder_dims = [bottleneck_dim] + list(reversed(layer_dims)) + [self.output_dim]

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

    def compose_input(
        self,
        scalar_x: torch.Tensor,
        account_idx: torch.Tensor,
        unit_idx: torch.Tensor,
    ) -> torch.Tensor:
        account_vec = self.account_embedding(account_idx)
        unit_vec = self.unit_embedding(unit_idx)
        return torch.cat([scalar_x, account_vec, unit_vec], dim=1)

    def forward(self, scalar_x: torch.Tensor, account_idx: torch.Tensor, unit_idx: torch.Tensor) -> torch.Tensor:
        # Devolve apenas a reconstrucao; o alvo (entrada limpa) e responsabilidade de quem chama.
        x_full = self.compose_input(scalar_x, account_idx, unit_idx)
        z = self.encoder(x_full)
        return self.decoder(z)

    def forward_dense(self, x_full: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x_full)
        return self.decoder(z)


class ReconstructionErrorDenseModel(nn.Module):
    def __init__(self, model: Autoencoder) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_full: torch.Tensor) -> torch.Tensor:
        recon = self.model.forward_dense(x_full)
        scalar_target = x_full[:, : self.model.scalar_dim]
        return ((recon - scalar_target) ** 2).mean(dim=1, keepdim=True)


def main(score_only: bool = False, train_only: bool = False, recalibrate: bool = False) -> None:
    """Padrao: treino (painel_train + painel_test) e depois score do painel_score.

    `score_only` pontua com o artefato existente; `train_only` so treina e persiste o artefato (nao le
    painel_score). `train_only` seguido de `score_only` equivale a execucao padrao. `recalibrate` e no-op por
    paridade (o autoencoder nao usa contamination; o limite e o quantil 1 - anomaly_significance_level).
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
    """--recalibrate por paridade com os modelos com contamination: Autoencoder nao usa contamination, entao so
    imprime a mensagem e registra o evento JSON; nao le paineis nem artefatos e nao grava nada."""
    now = datetime.now()
    message = f"Autoencoder nao usa contamination (limite: quantil 1 - anomaly_significance_level = {1.0 - float(AUTOENCODER_CONFIG.anomaly_significance_level):g} do erro de reconstrucao na validacao); nada a fazer."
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
    """Treina em painel_train + painel_test e persiste o artefato; nao le painel_score (score em score_pipeline)."""
    cfg = AUTOENCODER_CONFIG
    _seed_everything(cfg.random_state)
    thread_info = _configure_torch_threads(cfg)
    device = torch.device(cfg.device)
    logger = get_general_logger(__file__)
    total_steps = 11

    def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"{step_idx}/{total_steps} - {step_name}",
            start_time=step_start,
            end_time=datetime.now(),
            result=result,
        )

    with tqdm(total=total_steps, desc="Pipeline Autoencoder", unit="etapa") as pbar:
        step_start = datetime.now()
        train_df, test_df = _load_panels()
        _log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}")
        pbar.set_postfix_str(f"train={len(train_df):,} test={len(test_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        _validate_required_columns(train_df, "painel_train")
        _validate_required_columns(test_df, "painel_test")
        _log_step(2, "validar colunas obrigatorias", step_start, "validacao_ok")
        pbar.update(1)

        step_start = datetime.now()
        train_df = _prepare_reference_keys(train_df)
        test_df = _prepare_reference_keys(test_df)
        _log_step(3, "preparar chaves de referencia", step_start, f"train={len(train_df)}; test={len(test_df)}")
        pbar.update(1)

        step_start = datetime.now()
        account_vocab, unit_vocab = _build_vocabs_from_train(train_df)
        _log_step(4, "construir vocabularios", step_start, f"account_vocab={len(account_vocab)}; unit_vocab={len(unit_vocab)}")
        pbar.set_postfix_str(f"account_vocab={len(account_vocab):,} unit_vocab={len(unit_vocab):,}")
        pbar.update(1)

        step_start = datetime.now()
        x_train_scalar, scalar_feature_names = _prepare_scalar_matrix(train_df)
        x_test_scalar, _ = _prepare_scalar_matrix(test_df)
        # Padronizacao por feature (media/desvio do treino, apos fill/clip), aplicada a train/test
        # e persistida no .pt para o score (score_pipeline).
        feature_mean, feature_std = _fit_feature_scaler(x_train_scalar, cfg.standardize_features)
        x_train_scalar = _apply_feature_scaler(x_train_scalar, feature_mean, feature_std)
        x_test_scalar = _apply_feature_scaler(x_test_scalar, feature_mean, feature_std)
        _log_step(
            5,
            "montar matriz de features",
            step_start,
            f"features={len(scalar_feature_names)}; standardize_features={bool(cfg.standardize_features)}",
        )
        pbar.set_postfix_str(f"scalar_features={len(scalar_feature_names):,}")
        pbar.update(1)

        step_start = datetime.now()
        train_account_idx = _map_category_to_index(train_df["no_conta_5d"], account_vocab, fill_auto=False)
        test_account_idx = _map_category_to_index(test_df["no_conta_5d"], account_vocab, fill_auto=False)

        train_unit_idx = _map_category_to_index(train_df["area_depto"], unit_vocab, fill_auto=True)
        test_unit_idx = _map_category_to_index(test_df["area_depto"], unit_vocab, fill_auto=True)
        # Estatisticas de referencia calculadas aqui para liberar os paineis de treino/teste antes do treino.
        global_avg, global_median = _build_global_reference_stats(train_df)
        training_period = _build_training_period(train_df)
        train_rows, test_rows = len(train_df), len(test_df)
        del train_df, test_df
        _log_step(6, "mapear categorias para indices", step_start, "mapeamento_ok")
        pbar.update(1)

        step_start = datetime.now()
        model = Autoencoder(
            scalar_dim=x_train_scalar.shape[1],
            account_vocab_size=len(account_vocab),
            unit_vocab_size=len(unit_vocab),
            layer_dims=cfg.layer_dims,
            bottleneck_dim=cfg.bottleneck_dim,
            dropout_rate=cfg.dropout_rate,
        ).to(device)

        warm_start_info = _maybe_warm_start(model, MODEL_PATH, cfg.strict_warm_start, cfg.warm_start, device)
        _log_step(
            7,
            "inicializar modelo",
            step_start,
            f"warm_start={warm_start_info['warm_start_used']}; torch_threads={thread_info['num_threads']}; "
            f"train_rows={train_rows}; test_rows={test_rows}",
        )
        pbar.set_postfix_str(f"warm_start_used={warm_start_info['warm_start_used']}")
        pbar.update(1)

        step_start = datetime.now()
        train_history = _train_autoencoder(
            model,
            x_train_scalar,
            train_account_idx,
            train_unit_idx,
            x_test_scalar,
            test_account_idx,
            test_unit_idx,
            cfg,
            device,
            logger,
        )
        _log_step(
            8,
            "treinar autoencoder",
            step_start,
            (
                f"epochs_ran={train_history['epochs_ran']}; "
                f"best_epoch={train_history['best_epoch']}; "
                f"best_val_loss={train_history['best_val_loss']:.6f}; "
                f"nonfinite_train_batches={train_history.get('nonfinite_train_batches', 0)}; "
                f"nonfinite_val_batches={train_history.get('nonfinite_val_batches', 0)}"
            ),
        )
        pbar.update(1)

        step_start = datetime.now()
        val_errors = _compute_reconstruction_errors(
            model,
            x_test_scalar,
            test_account_idx,
            test_unit_idx,
            cfg.score_batch_size,
            device,
            "Erro validacao",
        )
        threshold = _calibrate_threshold(val_errors, cfg.anomaly_significance_level)
        _log_step(9, "calibrar threshold", step_start, f"threshold={threshold:.6f}")
        pbar.set_postfix_str(f"threshold={threshold:.6f}")
        pbar.update(1)

        shap_feature_names = list(scalar_feature_names)

        step_start = datetime.now()
        # Background SHAP calculado no treino e persistido no artefato; o score (score_pipeline) o reutiliza
        # sem reler painel_train.
        bg_idx = np.random.default_rng(cfg.random_state).choice(
            len(x_train_scalar),
            size=min(cfg.shap_sample, len(x_train_scalar)),
            replace=False,
        )
        background_np = _compose_dense_numpy(
            model,
            x_train_scalar[bg_idx],
            train_account_idx[bg_idx],
            train_unit_idx[bg_idx],
            cfg.score_batch_size,
            device,
        )
        _log_step(10, "montar background shap", step_start, f"features_shap={len(shap_feature_names)}; background={len(background_np)}")
        pbar.update(1)

        step_start = datetime.now()
        _save_embedding_dict(DICT_ACCOUNT_AUTOENCODER_PATH, "no_conta_5d", account_vocab, model.account_embedding.weight.detach().cpu().numpy())
        _save_embedding_dict(DICT_UNIT_AUTOENCODER_PATH, "area_depto", unit_vocab, model.unit_embedding.weight.detach().cpu().numpy())
        training_meta = {
            "global_avg": float(global_avg),
            "global_median": float(global_median),
            "training_period": training_period,
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "standardize_features": bool(cfg.standardize_features),
            "shap_background": np.asarray(background_np, dtype=np.float32),
            "shap_background_indices": np.asarray(bg_idx, dtype=np.int64),
            "runtime": {"torch_threads": thread_info, "train_rows": int(train_rows), "test_rows": int(test_rows)},
        }
        _persist_model(model, shap_feature_names, threshold, cfg, train_history, warm_start_info, training_meta=training_meta)
        # Checkpoint removido so depois do artefato completo gravado (uma falha antes permite retomar sem retreinar).
        _remove_checkpoint()
        _log_step(11, "persistir artefatos", step_start, f"modelo={MODEL_PATH}")
        pbar.update(1)

    print(f"Modelo salvo: {MODEL_PATH}")
    print(f"Metadados salvos: {MODEL_META_PATH}")
    print(f"Dict account salvo: {DICT_ACCOUNT_AUTOENCODER_PATH}")
    print(f"Dict unit salvo: {DICT_UNIT_AUTOENCODER_PATH}")


def score_pipeline() -> None:
    """Pontua painel_score com o artefato treinado; nao treina nem altera model_artifacts/."""
    cfg = AUTOENCODER_CONFIG
    _seed_everything(cfg.random_state)
    thread_info = _configure_torch_threads(cfg)
    device = torch.device(cfg.device)
    logger = get_general_logger(__file__)
    drift_logger = get_drift_logger()
    total_steps = 7

    def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"score-only {step_idx}/{total_steps} - {step_name}",
            start_time=step_start,
            end_time=datetime.now(),
            result=result,
        )

    with tqdm(total=total_steps, desc="Pipeline Autoencoder (score-only)", unit="etapa") as pbar:
        step_start = datetime.now()
        for path in [MODEL_PATH, MODEL_META_PATH, DICT_IQR_PATH, SCORE_PATH, DICT_ACCOUNT_AUTOENCODER_PATH, DICT_UNIT_AUTOENCODER_PATH]:
            if not path.exists():
                raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
        meta = _load_score_only_meta(MODEL_META_PATH)
        payload = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        account_vocab = _load_embedding_vocab(DICT_ACCOUNT_AUTOENCODER_PATH)
        unit_vocab = _load_embedding_vocab(DICT_UNIT_AUTOENCODER_PATH)
        model, threshold, feature_names, feature_mean, feature_std = _restore_model_from_payload(payload, account_vocab, unit_vocab, device)
        _log_step(
            1,
            "carregar artefato",
            step_start,
            (
                f"modelo={MODEL_PATH}; threshold={threshold:.6f}; account_vocab={len(account_vocab)}; "
                f"unit_vocab={len(unit_vocab)}; torch_threads={thread_info['num_threads']}"
            ),
        )
        pbar.set_postfix_str(f"threshold={threshold:.6f}")
        pbar.update(1)

        step_start = datetime.now()
        score_df = _read_panel(SCORE_PATH)
        _validate_required_columns(score_df, "painel_score")
        score_df = _prepare_reference_keys(score_df)
        _log_step(2, "carregar painel_score", step_start, f"score={len(score_df)}")
        pbar.set_postfix_str(f"score={len(score_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        x_score_scalar, scalar_feature_names = _prepare_scalar_matrix(score_df)
        if list(scalar_feature_names) != list(feature_names):
            raise ValueError(
                f"Features do artefato {MODEL_PATH} ({feature_names}) divergem das features atuais "
                f"({scalar_feature_names}). Reexecute o treino: python src/models/_autoencoder.py"
            )
        x_score_scalar = _apply_feature_scaler(x_score_scalar, feature_mean, feature_std)
        score_account_idx = _map_category_to_index(score_df["no_conta_5d"], account_vocab, fill_auto=False)
        score_unit_idx = _map_category_to_index(score_df["area_depto"], unit_vocab, fill_auto=True)
        _log_step(3, "montar matriz de features e indices", step_start, f"features={len(scalar_feature_names)}")
        pbar.update(1)

        step_start = datetime.now()
        score_errors = _compute_reconstruction_errors(
            model,
            x_score_scalar,
            score_account_idx,
            score_unit_idx,
            cfg.score_batch_size,
            device,
            "Erro score",
        )
        anomaly_mask = score_errors > threshold
        anomaly_count = int(anomaly_mask.sum())
        all_stats = _compute_degree_stats(score_errors)
        anomaly_stats = _compute_degree_stats(score_errors[anomaly_mask])
        log_drift_event(
            drift_logger,
            executed_file=__file__,
            model_name="autoencoder",
            stage="score_only",
            stats_all=all_stats,
            stats_anomalies=anomaly_stats,
            extra={
                "threshold_degree": float(threshold),
                "score_rows": int(score_errors.shape[0]),
                "anomaly_rows": int(anomaly_count),
                "artifact_created_at": meta.get("created_at"),
            },
        )
        _log_step(
            4,
            "aplicar score no painel",
            step_start,
            (
                f"atipicos={anomaly_count}; "
                f"threshold_degree={threshold:.6f}; "
                f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
                f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
            ),
        )
        pbar.set_postfix_str(f"atipicos={anomaly_count:,}")
        pbar.update(1)

        step_start = datetime.now()
        result_df = score_df.loc[anomaly_mask].copy()
        result_df["atipico"] = 1
        result_df["atipico_degree"] = score_errors[anomaly_mask]

        dict_pair_df, dict_1d_df = _load_iqr_dictionary(DICT_IQR_PATH)
        global_avg = float(meta["global_avg"])
        global_median = float(meta["global_median"])
        result_df = _enrich_with_reference_stats(result_df, dict_pair_df, dict_1d_df, global_avg, global_median)
        _log_step(5, "enriquecer referencias iqr", step_start, f"registros_saida={len(result_df)}")
        pbar.update(1)

        shap_feature_names = list(feature_names)

        step_start = datetime.now()
        background_np, background_source = _resolve_shap_background(payload, model)
        if background_np is None:
            warning = (
                f"artefato {MODEL_PATH} sem shap_background valido; explicabilidade SHAP ignorada "
                "(colunas shap_* preenchidas com NaN). Reexecute o treino para persistir o background"
            )
            print(f"Aviso: {warning}.")
            _log_warning(logger, f"score-only 6/{total_steps} - gerar explicabilidade shap", warning)
            for feature_name in shap_feature_names:
                result_df[f"shap_{feature_name}"] = np.full(len(result_df), np.nan, dtype=np.float32)
        elif anomaly_count > 0:
            target_np = _compose_dense_numpy(
                model,
                x_score_scalar[anomaly_mask],
                score_account_idx[anomaly_mask],
                score_unit_idx[anomaly_mask],
                cfg.score_batch_size,
                device,
            )
            shap_values = _compute_shap_values_dense(model, background_np, target_np, cfg.score_batch_size, device)
            shap_values = shap_values[:, : len(shap_feature_names)]
            for idx, feature_name in enumerate(shap_feature_names):
                result_df[f"shap_{feature_name}"] = shap_values[:, idx]
        else:
            for feature_name in shap_feature_names:
                result_df[f"shap_{feature_name}"] = pd.Series(dtype="float32")
        _log_step(
            6,
            "gerar explicabilidade shap",
            step_start,
            f"features_shap={len(shap_feature_names)}; atipicos={anomaly_count}; background={background_source}",
        )
        pbar.update(1)

        ordered_columns = OUTPUT_BASE_COLUMNS + [f"shap_{name}" for name in shap_feature_names]
        result_df = result_df.loc[:, [col for col in ordered_columns if col in result_df.columns]].copy()

        step_start = datetime.now()
        _save_outputs(result_df)
        _log_step(7, "persistir saidas", step_start, f"parquet_registros={len(result_df)}")
        pbar.update(1)

    print(f"CSV salvo: {OUTPUT_CSV_PATH}")
    print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
    print(f"Total de registros atipicos: {len(result_df):,}")
    print(f"Score (artefato: {MODEL_PATH}; treinado em {meta.get('created_at')})")


def _load_score_only_meta(meta_path: Path) -> dict[str, Any]:
    with open(meta_path, "r", encoding="utf-8-sig") as fp:
        meta = json.load(fp)
    schema_version = int(meta.get("score_only_schema_version", 0) or 0)
    required = ["global_avg", "global_median", "threshold", "feature_mean", "feature_std"]
    missing = [key for key in required if meta.get(key) is None]
    if schema_version < SCORE_ONLY_SCHEMA_VERSION or missing:
        raise RuntimeError(
            f"Artefato {meta_path} sem suporte a score-only (score_only_schema_version ausente ou anterior a "
            f"{SCORE_ONLY_SCHEMA_VERSION}: encontrado {schema_version}"
            f"{'; chaves ausentes: ' + str(missing) if missing else ''}). "
            "Reexecute o treino: python src/models/_autoencoder.py"
        )
    if meta.get("amount_transform") != AMOUNT_TRANSFORM:
        raise RuntimeError(
            f"Artefato {meta_path} com amount_transform={meta.get('amount_transform')!r}, exigido {AMOUNT_TRANSFORM!r}. "
            "Reexecute o treino: python src/models/_autoencoder.py"
        )
    return meta


def _load_embedding_vocab(path: Path) -> dict[str, int]:
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)
    vocab = payload.get("category_to_index")
    if not isinstance(vocab, dict) or OOV_TOKEN not in vocab:
        raise ValueError(f"Dicionario {path} sem category_to_index valido. Reexecute o treino: python src/models/_autoencoder.py")
    return {str(token): int(idx) for token, idx in vocab.items()}


def _restore_model_from_payload(
    payload: dict[str, Any],
    account_vocab: dict[str, int],
    unit_vocab: dict[str, int],
    device: torch.device,
) -> tuple[Autoencoder, float, list[str], np.ndarray, np.ndarray]:
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Artefato {MODEL_PATH} sem state_dict. Reexecute o treino: python src/models/_autoencoder.py")
    payload_version = int(payload.get("score_only_schema_version", 0) or 0)
    if payload_version < SCORE_ONLY_SCHEMA_VERSION:
        raise RuntimeError(
            f"Artefato {MODEL_PATH} com score_only_schema_version {payload_version}, exigido >= {SCORE_ONLY_SCHEMA_VERSION}. "
            "Reexecute o treino: python src/models/_autoencoder.py"
        )
    if payload.get("amount_transform") != AMOUNT_TRANSFORM:
        raise RuntimeError(
            f"Artefato {MODEL_PATH} com amount_transform={payload.get('amount_transform')!r}, exigido {AMOUNT_TRANSFORM!r}. "
            "Reexecute o treino: python src/models/_autoencoder.py"
        )
    state_dict = payload["state_dict"]
    feature_names = [str(name) for name in payload.get("feature_names", [])]
    if feature_names != list(SCALAR_FEATURES):
        raise ValueError(
            f"feature_names do artefato {MODEL_PATH} ({feature_names}) divergem de SCALAR_FEATURES "
            f"({list(SCALAR_FEATURES)}). Reexecute o treino: python src/models/_autoencoder.py"
        )
    model_cfg = payload.get("config") or asdict(AUTOENCODER_CONFIG)
    scalar_dim = int(payload.get("scalar_dim", len(feature_names)))
    account_vocab_size = int(state_dict["account_embedding.weight"].shape[0])
    unit_vocab_size = int(state_dict["unit_embedding.weight"].shape[0])
    if account_vocab_size != len(account_vocab) or unit_vocab_size != len(unit_vocab):
        raise ValueError(
            f"Tamanho dos vocabularios ({len(account_vocab)}, {len(unit_vocab)}) diverge dos embeddings do artefato "
            f"({account_vocab_size}, {unit_vocab_size}). Reexecute o treino: python src/models/_autoencoder.py"
        )
    model = Autoencoder(
        scalar_dim=scalar_dim,
        account_vocab_size=account_vocab_size,
        unit_vocab_size=unit_vocab_size,
        layer_dims=list(model_cfg["layer_dims"]),
        bottleneck_dim=int(model_cfg["bottleneck_dim"]),
        dropout_rate=float(model_cfg["dropout_rate"]),
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    threshold = float(payload["threshold"])
    if not np.isfinite(threshold):
        raise ValueError(f"threshold nao finito no artefato {MODEL_PATH}: {threshold}. Reexecute o treino: python src/models/_autoencoder.py")
    if payload.get("feature_mean") is None or payload.get("feature_std") is None:
        raise RuntimeError(
            f"Artefato {MODEL_PATH} sem feature_mean/feature_std (padronizacao por feature; score_only_schema_version "
            f"anterior a {SCORE_ONLY_SCHEMA_VERSION}). Reexecute o treino: python src/models/_autoencoder.py"
        )
    feature_mean = np.asarray(payload["feature_mean"], dtype=np.float32).reshape(-1)
    feature_std = np.asarray(payload["feature_std"], dtype=np.float32).reshape(-1)
    if feature_mean.shape[0] != scalar_dim or feature_std.shape[0] != scalar_dim:
        raise ValueError(
            f"feature_mean/feature_std do artefato {MODEL_PATH} com dimensao {feature_mean.shape[0]}/{feature_std.shape[0]} "
            f"!= scalar_dim {scalar_dim}. Reexecute o treino: python src/models/_autoencoder.py"
        )
    if not (np.isfinite(feature_mean).all() and np.isfinite(feature_std).all() and (feature_std > 0).all()):
        raise ValueError(f"feature_mean/feature_std invalidos no artefato {MODEL_PATH}. Reexecute o treino: python src/models/_autoencoder.py")
    amount_idx = SCALAR_FEATURES.index(AMOUNT_FEATURE_COLUMN)
    if float(feature_mean[amount_idx]) != 0.0 or float(feature_std[amount_idx]) != 1.0:
        raise ValueError(
            f"feature_mean/feature_std do artefato {MODEL_PATH} padronizam {AMOUNT_FEATURE_COLUMN} (esperado 0/1: coluna fora "
            "da padronizacao). Reexecute o treino: python src/models/_autoencoder.py"
        )
    return model, threshold, feature_names, feature_mean, feature_std


def _resolve_shap_background(payload: dict[str, Any], model: Autoencoder) -> tuple[np.ndarray | None, str]:
    """Devolve (background, origem): o background SHAP persistido no .pt (schema >= 3 sempre o grava) ou (None, "ausente")."""
    persisted = payload.get("shap_background")
    if persisted is not None:
        background_np = np.asarray(persisted, dtype=np.float32)
        if background_np.ndim == 2 and background_np.shape[1] == int(model.input_dim) and len(background_np) > 0:
            return background_np, "artefato"
    return None, "ausente"


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paineis de treino (train, test); o painel_score e lido so no score_pipeline."""
    for path in [TRAIN_PATH, TEST_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

    train_df = _read_panel(TRAIN_PATH)
    test_df = _read_panel(TEST_PATH)
    return train_df, test_df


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
    # Contrato de features: montante bruto (sinal e referencias) e mont_mi_z (feature) nos tres paineis, sem fallback.
    missing_amount = [col for col in (REFERENCE_BASE_COLUMN, AMOUNT_FEATURE_COLUMN) if col not in df.columns]
    if missing_amount:
        raise KeyError(
            f"Colunas de montante ausentes em {label}: {missing_amount}. O autoencoder usa 'mont_mi' (valor bruto) e "
            f"'{AMOUNT_FEATURE_COLUMN}' (bruto padronizado pela regua do treino) em painel_train, painel_test e painel_score; "
            "regenere os paineis com src/features.py."
        )


def _normalize_category_series(series: pd.Series, fill_auto: bool) -> pd.Series:
    """Normaliza categorias: NaN/None/vazio -> AUTO (``fill_auto``) ou OOV; demais -> str().strip()."""
    token = AUTO_TOKEN if fill_auto else OOV_TOKEN
    text = series.astype("string").str.strip().fillna(token)
    text = text.mask(text == "", token)
    return pd.Series(text.to_numpy(dtype=object), index=series.index, name=series.name)


def _build_vocabs_from_train(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    account_tokens = _normalize_category_series(train_df["no_conta_5d"], fill_auto=False)
    unit_tokens = _normalize_category_series(train_df["area_depto"], fill_auto=True)

    account_unique = sorted(set(account_tokens.tolist()))
    unit_unique = sorted(set(unit_tokens.tolist()) | {AUTO_TOKEN})

    # OOV sempre no indice 0 (conta/area nao vista ou ausente); AUTO garantido no vocab de area. Indices contiguos
    # 1..n: o token OOV do painel (conta ausente) e retirado antes de numerar, sem buraco (antes, uma conta que
    # ordenava depois de "OOV" recebia indice == len(vocab) e estourava o embedding).
    account_vocab = {OOV_TOKEN: 0}
    for idx, token in enumerate([t for t in account_unique if t != OOV_TOKEN], start=1):
        account_vocab[token] = idx

    unit_vocab = {OOV_TOKEN: 0}
    for idx, token in enumerate([t for t in unit_unique if t != OOV_TOKEN], start=1):
        unit_vocab[token] = idx

    return account_vocab, unit_vocab


def _map_category_to_index(series: pd.Series, vocab: dict[str, int], fill_auto: bool) -> np.ndarray:
    normalized = _normalize_category_series(series, fill_auto=fill_auto)
    mapped = normalized.map(vocab).fillna(vocab[OOV_TOKEN])
    return mapped.to_numpy(dtype=np.int64)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Conta/area normalizadas, no_conta_1d, mont_mi numerico e sign (do mont_mi bruto; nulo quando o montante e nulo)."""
    if REFERENCE_BASE_COLUMN not in df.columns:
        raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi (valor bruto)")
    df = df.copy()
    # Conta ausente/vazia vira o token OOV (nunca a string "nan"), coerente com o vocabulario.
    df["no_conta_5d"] = _normalize_category_series(df["no_conta_5d"], fill_auto=False)
    df["no_conta_1d"] = df["no_conta_5d"].str[0]
    df["area_depto"] = _normalize_category_series(df["area_depto"], fill_auto=True)
    df["mont_mi"] = pd.to_numeric(df[REFERENCE_BASE_COLUMN], errors="coerce")
    df["sign"] = pd.Series(np.where(df["mont_mi"].ge(0), "positive", "negative"), index=df.index, dtype=object).where(df["mont_mi"].notna())
    return df


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
    # Uma unica conversao para float32 (copia propria) e um unico nan_to_num in place.
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    np.nan_to_num(values, copy=False, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return values


def _prepare_scalar_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Matriz (N x 7) float32 das features escalares com fill e clip (sem padronizacao); montante sempre de mont_mi_z,
    ja na escala de entrada sign(z)*log1p(|z|) (AMOUNT_TRANSFORM)."""
    if AMOUNT_FEATURE_COLUMN not in df.columns:
        raise KeyError(f"Coluna '{AMOUNT_FEATURE_COLUMN}' ausente: o autoencoder nao usa outra coluna de montante como feature.")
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
    # Colunas ja sao finitas (fill em _to_float32_feature); resta apenas o clip in place.
    np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
    _apply_amount_transform(matrix)
    return matrix, list(SCALAR_FEATURES)


def _apply_amount_transform(matrix: np.ndarray) -> np.ndarray:
    """mont_mi_z (coluna 0) -> sign(z)*log1p(|z|) in place; devolve a propria matriz."""
    if matrix.size:
        idx = SCALAR_FEATURES.index(AMOUNT_FEATURE_COLUMN)
        matrix[:, idx] = np.sign(matrix[:, idx]) * np.log1p(np.abs(matrix[:, idx]))
    return matrix


def _fit_feature_scaler(x_train: np.ndarray, standardize: bool) -> tuple[np.ndarray, np.ndarray]:
    """Media e desvio (ddof=0) por feature no treino apos fill/clip; desvio zero ou nao finito -> 1.

    A coluna de montante (mont_mi_z ja padronizado pela regua winsorizada e depois signed_log1p) fica fora da
    padronizacao: mean=0, std=1.
    """
    n_features = int(x_train.shape[1]) if x_train.ndim == 2 else 0
    if not standardize or len(x_train) == 0:
        return np.zeros(n_features, dtype=np.float32), np.ones(n_features, dtype=np.float32)
    mean = np.asarray(x_train, dtype=np.float64).mean(axis=0)
    std = np.asarray(x_train, dtype=np.float64).std(axis=0, ddof=0)
    std = np.where(np.isfinite(std) & (std > 0.0), std, 1.0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    if n_features == len(SCALAR_FEATURES):
        amount_idx = SCALAR_FEATURES.index(AMOUNT_FEATURE_COLUMN)
        mean[amount_idx] = 0.0
        std[amount_idx] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def _apply_feature_scaler(matrix: np.ndarray, feature_mean: np.ndarray, feature_std: np.ndarray) -> np.ndarray:
    """Aplica (x - mean) / std in place (float32) e devolve a propria matriz."""
    if matrix.size == 0:
        return matrix
    mean = np.asarray(feature_mean, dtype=np.float32).reshape(1, -1)
    std = np.asarray(feature_std, dtype=np.float32).reshape(1, -1)
    np.subtract(matrix, mean, out=matrix)
    np.divide(matrix, std, out=matrix)
    return matrix


def _configure_torch_threads(cfg: Any) -> dict[str, int]:
    """Limita threads intra-op ao config e interop a 1 (idempotente dentro do mesmo processo)."""
    num_threads = max(1, int(getattr(cfg, "torch_num_threads", 1) or 1))
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Ja definido antes neste processo (ou trabalho paralelo ja iniciado): mantem o valor vigente.
        pass
    return {"num_threads": int(torch.get_num_threads()), "num_interop_threads": int(torch.get_num_interop_threads())}


def _log_warning(logger: Any, process_step: str, message: str, detail: str | None = None) -> None:
    """Aviso estruturado no pipeline_log.jsonl (o handler grava a mensagem crua; nunca usar logger.warning direto)."""
    now = datetime.now()
    result = f"aviso: {message}"
    if detail:
        result = f"{result}; detalhe: {detail.strip()}"
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=process_step,
        start_time=now,
        end_time=now,
        result=result,
    )


def _build_fixed_noise(n_rows: int, n_features: int, fraction: float, noise_std: float, seed: int) -> torch.Tensor:
    """Ruido fixo por amostra (noise_resample_each_epoch=False): gerado uma vez com seed, zero fora das linhas sorteadas."""
    noise = torch.zeros((n_rows, n_features), dtype=torch.float32)
    if fraction <= 0.0 or noise_std <= 0.0 or n_rows == 0:
        return noise
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    noise_rows = max(1, int(n_rows * fraction))
    indices = torch.randperm(n_rows, generator=generator)[:noise_rows]
    noise[indices] = torch.randn((noise_rows, n_features), generator=generator) * float(noise_std)
    return noise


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
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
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
    train_scalar: np.ndarray,
    train_account_idx: np.ndarray,
    train_unit_idx: np.ndarray,
    val_scalar: np.ndarray,
    val_account_idx: np.ndarray,
    val_unit_idx: np.ndarray,
    cfg: Any,
    device: torch.device,
    logger: Any,
) -> dict[str, Any]:
    """Treina com early stopping, scheduler e checkpoint por epoca; devolve o historico.

    A cada lote de treino, ``OOV_TRAIN_RATE`` das linhas tem conta e (independentemente) area trocadas pelo indice
    OOV. O checkpoint grava o fingerprint de ``_checkpoint_fingerprint`` (matrizes/indices de treino e validacao,
    config de treino, formas do modelo e esquema) e so e retomado se ele bater com o da execucao corrente; senao
    e ignorado com aviso (stdout + evento JSON) e o treino comeca do zero.
    """
    shuffle_generator = torch.Generator(device="cpu")
    shuffle_generator.manual_seed(int(cfg.random_state))
    oov_generator = torch.Generator(device="cpu")
    oov_generator.manual_seed(int(cfg.random_state) + 1)
    fingerprint = _checkpoint_fingerprint(
        model, (train_scalar, train_account_idx, train_unit_idx, val_scalar, val_account_idx, val_unit_idx), cfg
    )

    def _capture_rng_state() -> dict[str, Any]:
        return {
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "torch_cuda_random_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "shuffle_generator_state": shuffle_generator.get_state(),
            "oov_generator_state": oov_generator.get_state(),
        }

    def _restore_rng_state(rng_state: dict[str, Any] | None) -> None:
        if not rng_state:
            return
        python_state = rng_state.get("python_random_state")
        numpy_state = rng_state.get("numpy_random_state")
        torch_state = rng_state.get("torch_random_state")
        torch_cuda_state_all = rng_state.get("torch_cuda_random_state_all")
        shuffle_state = rng_state.get("shuffle_generator_state")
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
        if shuffle_state is not None:
            shuffle_generator.set_state(shuffle_state)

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
            "nonfinite_train_batches": int(nonfinite_train_total),
            "nonfinite_val_batches": int(nonfinite_val_total),
            "config": asdict(cfg),
            "device": str(device),
            "train_rows": int(len(train_scalar)),
            "val_rows": int(len(val_scalar)),
            "rng_state": _capture_rng_state(),
        }
        _atomic_torch_save(checkpoint_payload, CHECKPOINT_PATH)

    def _iter_batches(tensors: tuple[torch.Tensor, ...], batch_size: int, shuffle: bool):
        """Lotes (scalar, account, unit, row_idx). Com num_workers == 0 fatia tensores residentes no proprio
        processo (sem DataLoader/IPC); a ordem de embaralhamento nao e a mesma do DataLoader(shuffle=True)."""
        n_rows = int(len(tensors[0]))
        num_workers = int(getattr(cfg, "train_num_workers", 0) or 0)
        if num_workers > 0:
            loader = DataLoader(
                TensorDataset(*tensors, torch.arange(n_rows, dtype=torch.long)),
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                generator=shuffle_generator if shuffle else None,
            )
            yield from loader
            return
        order = torch.randperm(n_rows, generator=shuffle_generator) if shuffle else None
        for start in range(0, n_rows, batch_size):
            stop = min(start + batch_size, n_rows)
            if order is None:
                yield tuple(t[start:stop] for t in tensors) + (torch.arange(start, stop, dtype=torch.long),)
            else:
                row_idx = order[start:stop]
                yield tuple(t[row_idx] for t in tensors) + (row_idx,)

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.scheduler_factor,
        patience=cfg.scheduler_patience,
    )
    criterion = nn.MSELoss(reduction="mean")

    train_tensors = (
        torch.from_numpy(train_scalar),
        torch.from_numpy(train_account_idx),
        torch.from_numpy(train_unit_idx),
    )
    val_tensors = (
        torch.from_numpy(val_scalar),
        torch.from_numpy(val_account_idx),
        torch.from_numpy(val_unit_idx),
    )

    # Denoising: ruido aditivo SO na entrada; o alvo da perda e sempre a entrada limpa.
    # noise_resample_each_epoch=True -> ruido novo por lote/epoca; False -> ruido fixo por amostra (gerado uma vez com seed).
    noise_enabled = bool(cfg.noise_fraction_train > 0 and cfg.noise_std > 0)
    fixed_noise: torch.Tensor | None = None
    if noise_enabled and not cfg.noise_resample_each_epoch:
        fixed_noise = _build_fixed_noise(
            len(train_scalar), train_scalar.shape[1], cfg.noise_fraction_train, cfg.noise_std, cfg.random_state
        )

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history: list[dict[str, float]] = []
    start_epoch = 0
    nonfinite_train_total = 0
    nonfinite_val_total = 0

    if CHECKPOINT_PATH.exists():
        try:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
            if not isinstance(checkpoint, dict) or checkpoint.get("fingerprint") != fingerprint:
                message = (
                    f"checkpoint {CHECKPOINT_PATH} ignorado: fingerprint ausente ou diferente da execucao atual "
                    "(paineis, config de treino ou esquema mudaram); treino do zero"
                )
                print(f"Aviso: {message}.")
                _log_warning(logger, "8/13 - treinar autoencoder - checkpoint obsoleto ignorado", message)
                checkpoint = {}
            model_state_dict = checkpoint.get("model_state_dict")
            optimizer_state_dict = checkpoint.get("optimizer_state_dict")
            scheduler_state_dict = checkpoint.get("scheduler_state_dict")
            if model_state_dict is not None and optimizer_state_dict is not None and scheduler_state_dict is not None:
                model.load_state_dict(model_state_dict)
                optimizer.load_state_dict(optimizer_state_dict)
                scheduler.load_state_dict(scheduler_state_dict)
                last_epoch = int(checkpoint.get("epoch", -1))
                start_epoch = max(0, last_epoch + 1)
                best_val = float(checkpoint.get("best_val_loss", float("inf")))
                best_epoch = int(checkpoint.get("best_epoch", 0))
                best_state = checkpoint.get("best_state_dict")
                patience_counter = int(checkpoint.get("patience_counter", 0))
                history = list(checkpoint.get("history", []))
                nonfinite_train_total = int(checkpoint.get("nonfinite_train_batches", 0))
                nonfinite_val_total = int(checkpoint.get("nonfinite_val_batches", 0))
                _restore_rng_state(checkpoint.get("rng_state"))
                if start_epoch < cfg.epochs:
                    print(f"Checkpoint carregado de {CHECKPOINT_PATH}. Retomando na epoca {start_epoch + 1}/{cfg.epochs}.")
                else:
                    print(f"Checkpoint carregado de {CHECKPOINT_PATH}. Treino ja concluiu {start_epoch} epocas alvo.")
        except Exception as exc:  # noqa: BLE001 - checkpoint corrompido/incompativel: registra e treina do zero
            message = f"falha ao carregar checkpoint {CHECKPOINT_PATH}: {exc}; iniciando treino do zero"
            print(f"Aviso: {message}.")
            _log_warning(logger, "8/13 - treinar autoencoder - checkpoint", message, traceback.format_exc())
            # Reinstancia otimizador/scheduler para nao continuar com estado parcial.
            optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience)
            start_epoch = 0
            best_val = float("inf")
            best_epoch = 0
            best_state = None
            patience_counter = 0
            history = []
            nonfinite_train_total = 0
            nonfinite_val_total = 0

    if start_epoch > 0 and patience_counter >= cfg.early_stopping_patience:
        # Checkpoint de um treino que ja parou por early stopping (ex.: falha depois do treino): nao treina mais epocas.
        print(
            f"Checkpoint com early stopping ja atingido (patience_counter={patience_counter} >= "
            f"early_stopping_patience={cfg.early_stopping_patience}); sem novas epocas."
        )
        start_epoch = int(cfg.epochs)

    n_train_batches = (len(train_scalar) + cfg.batch_size - 1) // cfg.batch_size
    n_val_batches = (len(val_scalar) + cfg.batch_size - 1) // cfg.batch_size
    epoch_bar = tqdm(range(start_epoch, cfg.epochs), desc="Treinando autoencoder", unit="epoca")
    for epoch in epoch_bar:
        epoch_start = datetime.now()
        model.train()
        train_loss_acc = 0.0
        train_batches = 0
        epoch_nonfinite_train = 0

        for scalar_x, account_idx, unit_idx, row_idx in tqdm(
            _iter_batches(train_tensors, cfg.batch_size, shuffle=True),
            total=n_train_batches,
            desc=f"Epoch {epoch + 1} treino",
            unit="batch",
            leave=False,
            disable=not cfg.batch_progress,
        ):
            account_idx = _apply_oov_dropout(account_idx, OOV_TRAIN_RATE, oov_generator)
            unit_idx = _apply_oov_dropout(unit_idx, OOV_TRAIN_RATE, oov_generator)
            scalar_x = scalar_x.to(device)
            account_idx = account_idx.to(device)
            unit_idx = unit_idx.to(device)

            optimizer.zero_grad(set_to_none=True)
            if fixed_noise is not None:
                noisy_scalar = scalar_x + fixed_noise[row_idx].to(device)
            elif noise_enabled:
                noisy_scalar = _apply_noise_on_batch(scalar_x, cfg.noise_fraction_train, cfg.noise_std)
            else:
                noisy_scalar = scalar_x
            recon = model(noisy_scalar, account_idx, unit_idx)
            loss = criterion(recon, scalar_x)

            if not torch.isfinite(loss):
                epoch_nonfinite_train += 1
                continue
            loss.backward()
            optimizer.step()
            train_loss_acc += float(loss.item())
            train_batches += 1

        train_loss = train_loss_acc / max(train_batches, 1)

        model.eval()
        val_loss_acc = 0.0
        val_batches = 0
        epoch_nonfinite_val = 0
        with torch.inference_mode():
            for scalar_x, account_idx, unit_idx, _row_idx in tqdm(
                _iter_batches(val_tensors, cfg.batch_size, shuffle=False),
                total=n_val_batches,
                desc=f"Epoch {epoch + 1} validacao",
                unit="batch",
                leave=False,
                disable=not cfg.batch_progress,
            ):
                scalar_x = scalar_x.to(device)
                account_idx = account_idx.to(device)
                unit_idx = unit_idx.to(device)
                recon = model(scalar_x, account_idx, unit_idx)
                loss = criterion(recon, scalar_x)
                if not torch.isfinite(loss):
                    epoch_nonfinite_val += 1
                    continue
                val_loss_acc += float(loss.item())
                val_batches += 1

        val_loss = val_loss_acc / max(val_batches, 1)
        nonfinite_train_total += epoch_nonfinite_train
        nonfinite_val_total += epoch_nonfinite_val
        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])

        epoch_bar.set_postfix_str(
            f"epoch={epoch + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={current_lr:.2e}"
        )
        if cfg.log_epoch_metrics:
            print(
                f"Epoch {epoch + 1}/{cfg.epochs} | train_loss={train_loss:.6f} | "
                f"val_loss={val_loss:.6f} | lr={current_lr:.2e}"
                + (f" | batches_nao_finitos={epoch_nonfinite_train + epoch_nonfinite_val}" if (epoch_nonfinite_train + epoch_nonfinite_val) else "")
            )
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"8/13 - treinar autoencoder - epoch {epoch + 1}/{cfg.epochs}",
            start_time=epoch_start,
            end_time=datetime.now(),
            result=(
                f"epoch={epoch + 1}; train_loss={train_loss:.6f}; val_loss={val_loss:.6f}; lr={current_lr:.2e}; "
                f"nonfinite_train_batches={epoch_nonfinite_train}; nonfinite_val_batches={epoch_nonfinite_val}"
            ),
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "nonfinite_train_batches": int(epoch_nonfinite_train),
                "nonfinite_val_batches": int(epoch_nonfinite_val),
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

        if patience_counter >= cfg.early_stopping_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # O checkpoint NAO e removido aqui: train_pipeline o remove (_remove_checkpoint) so depois de _persist_model
    # concluir, para uma falha no threshold/SHAP/persistencia poder retomar sem retreinar.
    return {
        "best_val_loss": float(best_val),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history)),
        "history": history,
        "nonfinite_train_batches": int(nonfinite_train_total),
        "nonfinite_val_batches": int(nonfinite_val_total),
        "noise_mode": (
            "desligado" if not noise_enabled else ("reamostrado_por_lote" if cfg.noise_resample_each_epoch else "fixo_por_amostra")
        ),
        "batch_iteration": "dataloader" if int(getattr(cfg, "train_num_workers", 0) or 0) > 0 else "tensores_residentes",
        "oov_train_rate": float(OOV_TRAIN_RATE),
        "checkpoint_fingerprint": fingerprint,
    }


# Campos do config que nao alteram o resultado do treino retomado (execucao/saida/inicializacao); fora do fingerprint.
_CHECKPOINT_RUNTIME_KEYS = frozenset(
    {
        "device",
        "score_batch_size",
        "shap_sample",
        "train_num_workers",
        "torch_num_threads",
        "batch_progress",
        "log_epoch_metrics",
        "warm_start",
        "strict_warm_start",
    }
)


def _checkpoint_fingerprint(model: nn.Module, arrays: tuple[np.ndarray, ...], cfg: Any) -> str:
    """SHA-256 que identifica um treino: conteudo das matrizes/indices de treino e validacao (derivados dos paineis,
    com vocabulario e padronizacao), config de treino (sem campos de execucao), formas dos parametros do modelo,
    ``CHECKPOINT_SCHEMA_VERSION``, ``SCORE_ONLY_SCHEMA_VERSION`` e ``AMOUNT_TRANSFORM``."""
    hasher = hashlib.sha256()
    hasher.update(f"checkpoint_schema:{CHECKPOINT_SCHEMA_VERSION}|score_only_schema:{SCORE_ONLY_SCHEMA_VERSION}|".encode())
    train_cfg = {key: value for key, value in asdict(cfg).items() if key not in _CHECKPOINT_RUNTIME_KEYS}
    hasher.update(json.dumps(train_cfg, sort_keys=True, default=str).encode())
    hasher.update(f"|oov_train_rate:{OOV_TRAIN_RATE!r}|scalar_features:{','.join(SCALAR_FEATURES)}|".encode())
    hasher.update(f"amount_transform:{AMOUNT_FEATURE_COLUMN}={AMOUNT_TRANSFORM}|".encode())
    hasher.update(";".join(f"{name}:{tuple(t.shape)}" for name, t in model.state_dict().items()).encode())
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        hasher.update(f"|{contiguous.dtype.str}:{contiguous.shape}|".encode())
        hasher.update(contiguous)
    return hasher.hexdigest()


def _apply_oov_dropout(index_batch: torch.Tensor, rate: float, generator: torch.Generator) -> torch.Tensor:
    """Troca pelo indice OOV uma fracao ``rate`` dos indices do lote (sorteio com ``generator``); devolve um novo tensor."""
    if rate <= 0.0 or index_batch.numel() == 0:
        return index_batch
    mask = torch.rand(index_batch.shape[0], generator=generator) < float(rate)
    if not bool(mask.any()):
        return index_batch
    out = index_batch.clone()
    out[mask] = OOV_INDEX
    return out


def _apply_noise_on_batch(x_target: torch.Tensor, fraction: float, noise_std: float) -> torch.Tensor:
    x_in = x_target.clone()
    if fraction <= 0.0 or noise_std <= 0.0 or len(x_in) == 0:
        return x_in

    noise_rows = max(1, int(len(x_in) * fraction))
    indices = torch.randperm(len(x_in), device=x_in.device)[:noise_rows]
    noise = torch.randn((noise_rows, x_in.shape[1]), device=x_in.device) * float(noise_std)
    x_in[indices] = x_in[indices] + noise
    return x_in


def _compute_reconstruction_errors(
    model: Autoencoder,
    scalar_matrix: np.ndarray,
    account_idx: np.ndarray,
    unit_idx: np.ndarray,
    batch_size: int,
    device: torch.device,
    progress_desc: str,
) -> np.ndarray:
    model.eval()
    errors = np.empty(len(scalar_matrix), dtype=np.float32)
    with torch.inference_mode():
        for start in tqdm(range(0, len(scalar_matrix), batch_size), desc=progress_desc, unit="lote", leave=False):
            stop = min(start + batch_size, len(scalar_matrix))
            scalar_x = torch.from_numpy(scalar_matrix[start:stop]).to(device)
            account = torch.from_numpy(account_idx[start:stop]).to(device)
            unit = torch.from_numpy(unit_idx[start:stop]).to(device)
            recon = model(scalar_x, account, unit)
            err = ((recon - scalar_x) ** 2).mean(dim=1)
            errors[start:stop] = err.cpu().numpy().astype(np.float32)
    return errors


def _compose_dense_numpy(
    model: Autoencoder,
    scalar_matrix: np.ndarray,
    account_idx: np.ndarray,
    unit_idx: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(scalar_matrix), batch_size):
            stop = min(start + batch_size, len(scalar_matrix))
            scalar_x = torch.from_numpy(scalar_matrix[start:stop]).to(device)
            account = torch.from_numpy(account_idx[start:stop]).to(device)
            unit = torch.from_numpy(unit_idx[start:stop]).to(device)
            dense = model.compose_input(scalar_x, account, unit)
            chunks.append(np.array(dense.cpu().numpy(), dtype=np.float32, copy=True))
    if not chunks:
        return np.empty((0, model.input_dim), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def _calibrate_threshold(val_errors: np.ndarray, anomaly_significance_level: float) -> float:
    if len(val_errors) == 0:
        return float("inf")
    q = 1.0 - float(anomaly_significance_level)
    q = min(max(q, 0.0), 1.0)
    return float(np.quantile(val_errors, q=q))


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


def _expected_gradients(
    wrapped: nn.Module,
    background: torch.Tensor,
    target_np: np.ndarray,
    device: torch.device,
    nsamples: int = SHAP_NSAMPLES,
    grad_batch_samples: int = SHAP_GRAD_BATCH_SAMPLES,
) -> np.ndarray:
    """Expected gradients de ``wrapped`` (1 saida por amostra) para os alvos ``target_np``: o mesmo calculo de
    ``shap.GradientExplainer(wrapped, background).shap_values(target)`` (PyTorch, local_smoothing=0), vetorizado.

    Mesma sequencia de numeros aleatorios do shap (uma chamada = um bloco de alvos): ``rseed = np.random.randint(0,
    1e6)``; ``np.random.seed(rseed)``; para cada alvo j e amostra k, ``rind = np.random.choice(n_bg)`` e ``t =
    np.random.uniform()``. Entrada da amostra = t*x + (1-t)*bg[rind] em float32 (t e 1-t arredondados para float32 como
    no shap, que multiplica escalares Python por tensores float32); delta = x - bg[rind]; phi_j = media_k(grad * delta)
    em float64. Os gradientes saem em lotes de ate ``grad_batch_samples`` amostras (o shap: 50 amostras por vez e um
    alvo por vez, com copias por amostra em Python). O estado final do RNG global do numpy e o mesmo do shap.
    Equivalencia: identico bit a bit ao shap 0.52 nos testes (CPU, 1 e 4 threads); tolerancia documentada <= 1e-6
    relativa ao max|phi| (lotes de tamanho diferente podem mudar o arredondamento do BLAS; o auditor mediu <= 3e-7).
    Retorna float64 com a forma de ``target_np``.
    """
    target_np = np.asarray(target_np, dtype=np.float32)
    n_targets = int(target_np.shape[0])
    out = np.zeros(target_np.shape, dtype=np.float64)
    if n_targets == 0:
        return out
    n_bg = int(background.shape[0])
    nsamples = int(nsamples)
    rseed = np.random.randint(0, 1e6)
    np.random.seed(rseed)
    rind = np.empty(n_targets * nsamples, dtype=np.int64)
    t_values = np.empty(n_targets * nsamples, dtype=np.float64)
    for i in range(n_targets * nsamples):
        rind[i] = np.random.choice(n_bg)
        t_values[i] = np.random.uniform()
    broadcast = (-1,) + (1,) * (target_np.ndim - 1)
    targets_per_batch = max(1, int(grad_batch_samples) // max(nsamples, 1))
    was_training = wrapped.training
    wrapped.eval()
    try:
        for start in range(0, n_targets, targets_per_batch):
            stop = min(n_targets, start + targets_per_batch)
            sample_slice = slice(start * nsamples, stop * nsamples)
            idx = torch.from_numpy(rind[sample_slice]).to(background.device)
            t32 = torch.from_numpy(t_values[sample_slice].astype(np.float32)).to(device).view(broadcast)
            one_minus_t32 = torch.from_numpy((1.0 - t_values[sample_slice]).astype(np.float32)).to(device).view(broadcast)
            x = torch.from_numpy(target_np[start:stop]).to(device).repeat_interleave(nsamples, dim=0)
            bg = background[idx].to(device)
            samples = (t32 * x + one_minus_t32 * bg).detach().requires_grad_()
            output = wrapped(samples)
            grad = torch.autograd.grad(output.reshape(output.shape[0], -1)[:, 0].sum(), samples)[0].detach().cpu().numpy()
            delta = (x - bg).detach().cpu().numpy().astype(np.float64)
            out[start:stop] = (grad * delta).reshape((stop - start, nsamples) + target_np.shape[1:]).mean(axis=1)
    finally:
        wrapped.train(was_training)
    return out


def _compute_shap_values_dense(
    model: Autoencoder,
    background_np: np.ndarray,
    target_np: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if len(target_np) == 0:
        return np.empty((0, background_np.shape[1]), dtype=np.float32)

    model.eval()
    wrapped = ReconstructionErrorDenseModel(model).to(device)
    background_tensor = torch.from_numpy(background_np).to(device)

    chunks: list[np.ndarray] = []
    # Um bloco de batch_size alvos = uma chamada explainer.shap_values do shap (mesma sequencia de sementes).
    for start in tqdm(range(0, len(target_np), batch_size), desc="Calculando SHAP", unit="lote", leave=False):
        stop = min(start + batch_size, len(target_np))
        shap_values = _expected_gradients(wrapped, background_tensor, target_np[start:stop], device)
        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[0], dtype=np.float32)
        else:
            arr = np.asarray(shap_values, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        chunks.append(arr)

    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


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

    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(path, payload, ensure_ascii=True, indent=2)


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
    """Media e mediana globais do mont_mi bruto do treino (mesma base do dict_iqr), fallback de avg/median."""
    series = pd.to_numeric(train_df[REFERENCE_BASE_COLUMN], errors="coerce").dropna()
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
    training_meta: dict[str, Any] | None = None,
) -> None:
    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError(f"threshold nao finito ({threshold}); artefato nao persistido. Verifique o painel_test/erros de validacao.")

    payload = {
        "state_dict": model.state_dict(),
        "feature_names": feature_names,
        "threshold": threshold,
        "config": asdict(cfg),
        "scalar_dim": int(model.scalar_dim),
        "embedding_dim": int(model.embedding_dim),
        "input_dim": int(model.input_dim),
    }

    # Chaves de suporte ao modo score-only (schema 2): tudo que o score precisa sem reler painel_train.
    score_only_keys: dict[str, Any] = {}
    shap_background: np.ndarray | None = None
    shap_background_indices: np.ndarray | None = None
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    if training_meta is not None:
        global_avg = float(training_meta["global_avg"])
        global_median = float(training_meta["global_median"])
        if not (np.isfinite(global_avg) and np.isfinite(global_median)):
            raise ValueError(f"global_avg/global_median nao finitos ({global_avg}, {global_median}); artefato nao persistido.")
        n_features = int(model.scalar_dim)
        feature_mean = np.asarray(training_meta.get("feature_mean", np.zeros(n_features)), dtype=np.float32).reshape(-1)
        feature_std = np.asarray(training_meta.get("feature_std", np.ones(n_features)), dtype=np.float32).reshape(-1)
        if feature_mean.shape[0] != n_features or feature_std.shape[0] != n_features:
            raise ValueError(f"feature_mean/feature_std com dimensao {feature_mean.shape[0]}/{feature_std.shape[0]} != scalar_dim {n_features}.")
        if not (np.isfinite(feature_mean).all() and np.isfinite(feature_std).all() and (feature_std > 0).all()):
            raise ValueError("feature_mean/feature_std invalidos (nao finitos ou desvio <= 0); artefato nao persistido.")
        score_only_keys = {
            "score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
            "global_avg": global_avg,
            "global_median": global_median,
            "reference_base_column": REFERENCE_BASE_COLUMN,
            "amount_feature_column": AMOUNT_FEATURE_COLUMN,
            "amount_transform": AMOUNT_TRANSFORM,
            "standardize_exempt_features": [AMOUNT_FEATURE_COLUMN],
            "training_period": training_meta.get("training_period", {"start": None, "end": None}),
            "standardize_features": bool(training_meta.get("standardize_features", True)),
        }
        if training_meta.get("shap_background") is not None:
            shap_background = np.asarray(training_meta["shap_background"], dtype=np.float32)
        if training_meta.get("shap_background_indices") is not None:
            shap_background_indices = np.asarray(training_meta["shap_background_indices"], dtype=np.int64)
        payload.update(score_only_keys)
        payload["feature_mean"] = feature_mean
        payload["feature_std"] = feature_std
        if shap_background is not None:
            payload["shap_background"] = shap_background
        if shap_background_indices is not None:
            payload["shap_background_indices"] = shap_background_indices
    _atomic_torch_save(payload, MODEL_PATH)

    meta = {
        "model_type": "Autoencoder",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_files": {
            "train": str(TRAIN_PATH),
            "test": str(TEST_PATH),
        },
        "output_files": {
            "model": str(MODEL_PATH),
            "meta": str(MODEL_META_PATH),
            "dict_account": str(DICT_ACCOUNT_AUTOENCODER_PATH),
            "dict_unit": str(DICT_UNIT_AUTOENCODER_PATH),
            "csv": str(OUTPUT_CSV_PATH),
            "parquet": str(OUTPUT_PARQUET_PATH),
        },
        "config": asdict(cfg),
        "input_dim": int(model.input_dim),
        "feature_names": feature_names,
        "threshold": float(threshold),
        "threshold_source": "quantil de reconstruction error em painel_test",
        "loss": (
            "MSE(recon, entrada limpa) nas features escalares de entrada (mont_mi_z como sign(z)*log1p(|z|), demais "
            "padronizadas); ruido aditivo so na entrada (denoising)"
        ),
        "oov_train_rate": float(OOV_TRAIN_RATE),
        "train": train_history,
        "warm_start": warm_start_info,
    }
    if training_meta is not None:
        meta.update(score_only_keys)
        meta["feature_mean"] = [float(v) for v in feature_mean.tolist()] if feature_mean is not None else None
        meta["feature_std"] = [float(v) for v in feature_std.tolist()] if feature_std is not None else None
        meta["shap_background_rows"] = int(shap_background.shape[0]) if shap_background is not None else 0
        meta["shap_scope"] = SHAP_SCOPE_NOTE
        if training_meta.get("runtime") is not None:
            meta["runtime"] = training_meta["runtime"]

    # Nunca gravar NaN/Infinity no JSON: valores nao finitos do historico viram null; chaves criticas ja foram validadas.
    _atomic_write_json(MODEL_META_PATH, _json_safe(meta), ensure_ascii=True, indent=2, allow_nan=False)


def _atomic_replace(temp_path: Path, path: Path) -> None:
    """``os.replace(temp_path, path)`` com ate 5 tentativas em ``PermissionError`` (arquivo aberto por outro processo no Windows)."""
    last_exc: PermissionError | None = None
    for attempt in range(5):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.2 * float(attempt + 1))
    assert last_exc is not None
    raise last_exc


def _atomic_write_json(path: Path, obj: Any, **dump_kwargs: Any) -> None:
    """Grava JSON de forma atomica: arquivo temporario ao lado (``<nome>.tmp``) e ``os.replace``; uma falha no meio nunca deixa ``path`` truncado."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as fp:
            json.dump(obj, fp, **dump_kwargs)
        _atomic_replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """``torch.save`` atomico (temporario + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(obj, temp_path)
        _atomic_replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _remove_checkpoint() -> None:
    """Remove o checkpoint de treino. Chamado so depois de ``_persist_model`` concluir: se a persistencia falhar, o
    checkpoint continua disponivel para retomar sem retreinar."""
    if CHECKPOINT_PATH.exists():
        try:
            CHECKPOINT_PATH.unlink()
        except OSError as exc:
            print(f"Aviso: nao foi possivel remover checkpoint {CHECKPOINT_PATH}: {exc}")


def _json_safe(value: Any) -> Any:
    """Converte numpy/float nao finito em tipos JSON validos (nao finito -> None)."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _build_training_period(train_df: pd.DataFrame) -> dict[str, str | None]:
    if "data_lancto" not in train_df.columns:
        return {"start": None, "end": None}
    dates = pd.to_datetime(train_df["data_lancto"], errors="coerce").dropna()
    if dates.empty:
        return {"start": None, "end": None}
    return {"start": dates.min().strftime("%Y-%m-%d"), "end": dates.max().strftime("%Y-%m-%d")}


def _save_outputs(df: pd.DataFrame) -> None:
    """Parquet (snappy) e CSV no formato BRL dos demais modelos (``;``, data dd/mm/aaaa, numeros 1.234,56)."""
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Autoencoder para deteccao de lancamentos atipicos (treino e score, --train-only, --score-only ou --recalibrate no-op).")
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
        help="No-op por paridade com os modelos com contamination: o autoencoder nao usa contamination (limite = quantil 1 - anomaly_significance_level); nao le paineis nem artefatos.",
    )
    args = parser.parse_args()
    main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)