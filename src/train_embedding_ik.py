"""
train_embedding_ik.py
Gera os dicionários IK (Isolation Kernel) para contas e áreas.
Substitui dict_account_autoencoder.json e dict_unit_autoencoder.json
para os detectores IF, EIF, kNN e LOF.
AE e TCN-AE continuam usando os dicts do autoencoder — não são afetados.
"""
from __future__ import annotations

import getpass
import json
import socket
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from config import (
    AUTO_TOKEN,
    FEATURE_ABS_CLIP,
    IK_EMBEDDING_DIM,
    IK_MIN_LANCAMENTOS,
    IK_N_ESTIMATORS,
    IK_PSI,
    IK_RANDOM_STATE,
    OOV_TOKEN,
)
from helpers import get_general_logger, log_execution_event
from paths import (
    DICT_ACCOUNT_IK_PATH as IK_ACCOUNT_DICT_PATH,
    DICT_UNIT_IK_PATH    as IK_UNIT_DICT_PATH,
    IK_META_PATH,
    MODELS_DIR,
    PANEL_TRAIN_PATH,
)

__version__ = "1.0.0"

SCALAR_FEATURES = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]

# Politica de NaN por feature, igual a dos modelos consumidores (dias_ultimo -> -1.0; demais 0.0).
FILL_VALUES: dict[str, float] = {
    "mont_mi_z": 0.0,
    "tipo_doc_hot": 0.0,
    "sin_data": 0.0,
    "cos_data": 0.0,
    "dias_ultimo": -1.0,
    "e_primeiro": 0.0,
    "log1p_var_median_3m": 0.0,
}

# Thresholds de aceitação da qualidade dos embeddings
CUMVAR_MIN = 0.55
OVERLAP_MIN = 0.40
KNN_QUALITY_SAMPLE = 2_000
KNN_QUALITY_NEIGHBORS = 10

# O feature map e centralizado (media por coluna) antes do TruncatedSVD, o que
# equivale a uma PCA (sem centralizacao a 1a componente absorve o offset).
SVD_CENTERED = True


def _resolve_psi(psi_value: float | int, n_entities: int) -> int:
    """Converte IK_PSI para tamanho de amostra inteiro e válido.

    Regras:
    - psi >= 1: interpretado como valor absoluto.
    - 0 < psi < 1: interpretado como fração de n_entities.
    - psi <= 0: inválido.
    """
    psi_float = float(psi_value)
    if psi_float <= 0:
        raise ValueError(f"IK_PSI deve ser > 0; recebido {psi_value}")
    if psi_float < 1.0:
        return max(1, int(round(psi_float * max(1, n_entities))))
    return int(round(psi_float))



# ---------------------------------------------------------------------------
# Pipeline principal — 7 etapas
# ---------------------------------------------------------------------------

def main() -> None:
    total_steps = 7
    with tqdm(total=total_steps, desc="Pipeline IK Embeddings", unit="etapa") as pbar:
        # [1/7] Validar inputs
        if not PANEL_TRAIN_PATH.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {PANEL_TRAIN_PATH}")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        pbar.set_postfix_str("inputs_ok")
        pbar.update(1)

        # [2/7] Carregar e preparar painel
        df = _load_panel()
        df = _prepare_reference_keys(df)
        n_lancamentos = len(df)
        pbar.set_postfix_str(f"n_lancamentos={n_lancamentos:,}")
        pbar.update(1)

        # [3/7] Calcular perfis de conta e área
        profiles_acc, ids_acc, excl_acc = _compute_entity_profiles(
            df, "no_conta_5d", SCALAR_FEATURES, IK_MIN_LANCAMENTOS
        )
        profiles_unit, ids_unit, excl_unit = _compute_entity_profiles(
            df, "area_depto", SCALAR_FEATURES, IK_MIN_LANCAMENTOS
        )
        pbar.set_postfix_str(
            f"contas={len(ids_acc):,} areas={len(ids_unit):,}"
        )
        pbar.update(1)

        if len(ids_acc) == 0:
            raise RuntimeError(
                "Nenhuma conta elegível para embeddings IK. "
                "Verifique IK_MIN_LANCAMENTOS e o conteúdo do painel_train."
            )

        # psi resolvido por tipo de entidade (fracao do n de contas / do n de areas)
        psi_acc = _resolve_psi(IK_PSI, len(ids_acc))
        psi_unit = _resolve_psi(IK_PSI, len(ids_unit))

        # [4/7] Construir feature maps IK
        fm_acc, parts_acc = _build_ik_feature_map(profiles_acc, IK_N_ESTIMATORS, psi_acc, IK_RANDOM_STATE)
        fm_unit, parts_unit = _build_ik_feature_map(profiles_unit, IK_N_ESTIMATORS, psi_unit, IK_RANDOM_STATE)

        deg_acc = sum(1 for _, _, s in parts_acc if int(s) == -1)
        deg_unit = sum(1 for _, _, s in parts_unit if int(s) == -1)
        pbar.set_postfix_str(
            f"deg_contas={deg_acc}/{IK_N_ESTIMATORS} deg_areas={deg_unit}/{IK_N_ESTIMATORS} "
            f"psi_contas={psi_acc} psi_areas={psi_unit}"
        )
        pbar.update(1)

        if deg_acc / IK_N_ESTIMATORS > 0.10:
            print("WARNING [contas]: >10% de partições degeneradas; perfis com baixa diversidade")
        if len(ids_unit) > 0 and deg_unit / IK_N_ESTIMATORS > 0.10:
            print("WARNING [areas]: >10% de partições degeneradas; perfis com baixa diversidade")

        # [5/7] SVD + centroide
        embs_acc, cumvar_acc, _ = _fit_svd(fm_acc, IK_EMBEDDING_DIM, IK_RANDOM_STATE)
        centroid_acc = _compute_centroid(embs_acc)

        if len(ids_unit) > 0:
            embs_unit, cumvar_unit, _ = _fit_svd(fm_unit, IK_EMBEDDING_DIM, IK_RANDOM_STATE)
            centroid_unit = _compute_centroid(embs_unit)
        else:
            print("WARNING [areas]: nenhuma área elegível; usando embeddings zero como fallback")
            embs_unit = np.zeros((0, IK_EMBEDDING_DIM), dtype=np.float32)
            cumvar_unit = 0.0
            centroid_unit = np.zeros(IK_EMBEDDING_DIM, dtype=np.float32)

        pbar.set_postfix_str(
            f"cumvar_contas={cumvar_acc:.4f} cumvar_areas={cumvar_unit:.4f}"
        )
        pbar.update(1)

        # [6/7] Validar qualidade
        quality_acc = _validate_embedding_quality(fm_acc, embs_acc, cumvar_acc, "contas")
        if len(ids_unit) > 0:
            quality_unit = _validate_embedding_quality(fm_unit, embs_unit, cumvar_unit, "areas")
        else:
            quality_unit = {
                "svd_explained_variance": 0.0,
                "knn_overlap_at_10": 0.0,
                "quality_ok": False,
            }
        pbar.set_postfix_str(
            f"q_contas={quality_acc['quality_ok']} q_areas={quality_unit['quality_ok']}"
        )
        pbar.update(1)

        # [7/7] Persistir dicts e meta
        _save_dict(
            embeddings=embs_acc,
            entity_ids=ids_acc,
            centroid=centroid_acc,
            embedding_dim=IK_EMBEDDING_DIM,
            quality=quality_acc,
            n_excluded=len(excl_acc),
            psi_effective=psi_acc,
            output_path=IK_ACCOUNT_DICT_PATH,
        )

        _save_dict(
            embeddings=embs_unit,
            entity_ids=ids_unit,
            centroid=centroid_unit,
            embedding_dim=IK_EMBEDDING_DIM,
            quality=quality_unit,
            n_excluded=len(excl_unit),
            psi_effective=psi_unit,
            output_path=IK_UNIT_DICT_PATH,
        )

        _save_meta(
            quality_acc=quality_acc,
            quality_unit=quality_unit,
            n_acc=len(ids_acc),
            n_acc_excl=len(excl_acc),
            n_unit=len(ids_unit),
            n_unit_excl=len(excl_unit),
            n_lancamentos=n_lancamentos,
            psi_acc=psi_acc,
            psi_unit=psi_unit,
        )

        pbar.set_postfix_str(
            f"salvos={IK_ACCOUNT_DICT_PATH.name},{IK_UNIT_DICT_PATH.name},{IK_META_PATH.name}"
        )
        pbar.update(1)

    print(
        "Concluído | "
        f"contas={len(ids_acc)} ({IK_EMBEDDING_DIM}d), "
        f"areas={len(ids_unit)} ({IK_EMBEDDING_DIM}d) | "
        "próximo: re-treinar IF, EIF, kNN e LOF com dicts IK"
    )

    
# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _load_panel() -> pd.DataFrame:
    if not PANEL_TRAIN_PATH.exists():
        raise FileNotFoundError(f"Painel de treino não encontrado: {PANEL_TRAIN_PATH}")
    return pd.read_parquet(PANEL_TRAIN_PATH, engine="pyarrow")


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza colunas de identidade e deriva features ausentes.
    Cópia fiel do padrão adotado em _mcd.py, _gmm.py e demais módulos.
    """
    out = df.copy()
    out["no_conta_5d"] = out["no_conta_5d"].astype(str)

    # area_depto — normalizar para AUTO quando vazio/nulo
    out["area_depto"] = (
        out["area_depto"]
        .astype(object)
        .where(out["area_depto"].notna(), AUTO_TOKEN)
        .astype(str)
        .str.strip()
        .replace("", AUTO_TOKEN)
    )

    # mont_mi_z — fallback para mont_mi_wz
    if "mont_mi_z" not in out.columns and "mont_mi_wz" in out.columns:
        out["mont_mi_z"] = pd.to_numeric(out["mont_mi_wz"], errors="coerce")

    for col in SCALAR_FEATURES:
        if col not in out.columns:
            raise KeyError(
                f"Coluna obrigatória ausente no painel_train: '{col}'. "
                "Verifique se o painel foi gerado com todas as features."
            )
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return values.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Perfis de entidade
# ---------------------------------------------------------------------------

def _compute_entity_profiles(
    df: pd.DataFrame,
    group_col: str,
    scalar_features: list[str],
    min_lancamentos: int,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Agrega lançamentos por entidade em vetores de perfil de 15 features.

    perfil = [mean(f1..f7), std(f1..f7), log1p(n_lancamentos)]

    NaN/inf por feature sao preenchidos com FILL_VALUES (dias_ultimo -> -1.0,
    demais -> 0.0), a mesma politica dos modelos consumidores.

    Entidades com n < min_lancamentos são excluídas do feature map de treino
    e receberão o centroide como fallback (igual ao OOV_TOKEN).

    Returns
    -------
    profiles     : np.ndarray (n_included, 15), float32
    included_ids : list[str]  — entidades com n >= min_lancamentos
    excluded_ids : list[str]  — entidades com n < min_lancamentos (apenas contagem usada externamente)
    """
    included_vectors: list[np.ndarray] = []
    included_ids: list[str] = []
    excluded_ids: list[str] = []

    for entity, grp in df.groupby(group_col, sort=False, dropna=False):
        entity_id = str(entity)
        n = len(grp)
        if n < int(min_lancamentos):
            excluded_ids.append(entity_id)
            continue

        # Montar matriz de features para este grupo
        X = np.column_stack([
            _to_float32_feature(grp[f], fill_value=float(FILL_VALUES.get(f, 0.0))) for f in scalar_features
        ]).astype(np.float64)

        means = X.mean(axis=0)
        # std com ddof=0; para n<2 retorna 0.0 (informação real: baixa diversidade)
        stds = X.std(axis=0, ddof=0) if n >= 2 else np.zeros(len(scalar_features), dtype=np.float64)
        freq = np.array([np.log1p(float(n))], dtype=np.float64)

        profile = np.concatenate([means, stds, freq])
        profile = np.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(profile, -float(FEATURE_ABS_CLIP), float(FEATURE_ABS_CLIP), out=profile)

        included_vectors.append(profile.astype(np.float32))
        included_ids.append(entity_id)

    if included_vectors:
        profiles = np.vstack(included_vectors).astype(np.float32)
    else:
        profiles = np.empty((0, len(scalar_features) * 2 + 1), dtype=np.float32)

    return profiles, included_ids, excluded_ids


# ---------------------------------------------------------------------------
# Isolation Kernel Feature Map
# ---------------------------------------------------------------------------

def _build_ik_feature_map(
    profiles: np.ndarray,
    n_estimators: int,
    psi: int,
    random_state: int,
) -> tuple[np.ndarray, list[tuple[int, float, int]]]:
    """Constrói o feature map binário inspirado no Isolation Kernel.

    Cada estimador t e UM corte alinhado a um eixo (1 bit), nao uma particao de
    Voronoi com psi celulas como no Isolation Kernel canonico: psi define apenas
    o intervalo [lo, hi] de onde o limiar e sorteado.

    Para cada estimador t:
      1. Selecionar psi pontos de referência (com reposição se n_entities < psi)
      2. Sortear eixo e limiar dentro do range dos pontos de referência
      3. Determinar lado majoritário dos pontos de referência
      4. feature_map[:, t] = 1 se ponto está no mesmo lado, 0 caso contrário
      5. Partições degeneradas (hi == lo): feature_map[:, t] = 0.5 (sentinela ref_side=-1)

    Returns
    -------
    feature_map : np.ndarray (n_entities, n_estimators), float32
    partitions  : list of (axis, threshold, ref_side)
                  ref_side == -1 indica partição degenerada
    """
    n_entities, d_profile = profiles.shape
    if n_entities == 0:
        return np.empty((0, n_estimators), dtype=np.float32), []

    rng = np.random.default_rng(int(random_state))
    feature_map = np.empty((n_entities, n_estimators), dtype=np.float32)
    partitions: list[tuple[int, float, int]] = []

    psi_eff = max(1, int(psi))

    for t in range(n_estimators):
        # Amostragem com reposição quando n_entities < psi (robusto para áreas pequenas)
        replace = n_entities < psi_eff
        ref_idx = rng.choice(n_entities, size=psi_eff, replace=replace)
        ref = profiles[ref_idx, :]

        axis = int(rng.integers(0, d_profile))
        ref_axis = ref[:, axis]
        lo = float(np.min(ref_axis))
        hi = float(np.max(ref_axis))

        if hi == lo:
            # Partição degenerada: nenhuma informação direcional
            feature_map[:, t] = 0.5
            partitions.append((axis, lo, -1))
            continue

        threshold = float(rng.uniform(lo, hi))
        ref_side = int(float(np.mean(ref_axis <= threshold)) >= 0.5)
        side = (profiles[:, axis] <= threshold).astype(np.int8)
        feature_map[:, t] = (side == ref_side).astype(np.float32)
        partitions.append((axis, threshold, ref_side))

    return feature_map, partitions


# ---------------------------------------------------------------------------
# SVD + centroide
# ---------------------------------------------------------------------------

def _center_feature_map(feature_map: np.ndarray) -> np.ndarray:
    """Centraliza o feature map por coluna (media 0), em float64; equivale a PCA no SVD."""
    fm = np.asarray(feature_map, dtype=np.float64)
    if fm.shape[0] == 0:
        return fm
    return fm - fm.mean(axis=0, keepdims=True)


def _fit_svd(
    feature_map: np.ndarray,
    n_components: int,
    random_state: int,
) -> tuple[np.ndarray, float, TruncatedSVD]:
    """Comprime o feature map via SVD truncado sobre o mapa centralizado (PCA).

    Returns
    -------
    embeddings : np.ndarray (n_entities, n_components), float32
    cumvar     : float — variância acumulada nas n_components componentes
    svd        : TruncatedSVD ajustado (para inspecionar singular values)
    """
    if SVD_CENTERED:
        feature_map = _center_feature_map(feature_map)
    svd = TruncatedSVD(n_components=int(n_components), random_state=int(random_state))
    with warnings.catch_warnings():
        # Particoes degeneradas podem zerar variancia global e acionar RuntimeWarning interno.
        warnings.filterwarnings(
            "ignore",
            message=r".*(divide by zero|invalid value encountered in divide).*",
            category=RuntimeWarning,
            module=r"sklearn\.decomposition\._truncated_svd",
        )
        embeddings = svd.fit_transform(feature_map).astype(np.float32)
    explained = np.asarray(svd.explained_variance_ratio_, dtype=np.float64)
    explained = np.nan_to_num(explained, nan=0.0, posinf=0.0, neginf=0.0)
    cumvar = float(np.sum(explained))
    return embeddings, cumvar, svd


def _compute_centroid(embeddings: np.ndarray) -> np.ndarray:
    """Centroide dos embeddings — usado como fallback para OOV e entidades excluídas."""
    return embeddings.mean(axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Validação de qualidade
# ---------------------------------------------------------------------------

def _knn_overlap_at_k(
    feature_map: np.ndarray,
    embeddings: np.ndarray,
    n_neighbors: int,
    sample_size: int,
    random_state: int,
) -> float:
    """kNN overlap@n_neighbors entre espaço original e comprimido."""
    n = feature_map.shape[0]
    if n <= 2:
        return 0.0

    rng = np.random.default_rng(int(random_state))
    n_sample = min(int(sample_size), n)
    idx_sample = rng.choice(n, size=n_sample, replace=False)
    X_orig = feature_map[idx_sample]
    X_emb  = embeddings[idx_sample]

    k_eff = min(int(n_neighbors), n_sample - 1)
    if k_eff < 1:
        return 0.0

    nn_orig = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=-1)
    nn_orig.fit(X_orig)
    idx_orig_all = np.asarray(nn_orig.kneighbors(X_orig, return_distance=False))
    idx_orig = idx_orig_all[:, 1:]

    nn_emb = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=-1)
    nn_emb.fit(X_emb)
    idx_emb_all = np.asarray(nn_emb.kneighbors(X_emb, return_distance=False))
    idx_emb = idx_emb_all[:, 1:]

    overlaps = [
        len(set(idx_orig[i].tolist()) & set(idx_emb[i].tolist())) / float(k_eff)
        for i in range(n_sample)
    ]
    return float(np.mean(overlaps))


def _validate_embedding_quality(
    feature_map: np.ndarray,
    embeddings: np.ndarray,
    cumvar: float,
    label: str,
) -> dict[str, Any]:
    """Calcula e loga métricas de qualidade. WARNING se abaixo dos thresholds.

    Não falha — apenas documenta. A decisão de usar ou não é do analista.
    """
    n = feature_map.shape[0]
    overlap = _knn_overlap_at_k(
        feature_map, embeddings,
        n_neighbors=KNN_QUALITY_NEIGHBORS,
        sample_size=KNN_QUALITY_SAMPLE,
        random_state=IK_RANDOM_STATE,
    )
    quality_ok = bool(cumvar >= CUMVAR_MIN and overlap >= OVERLAP_MIN)

    if cumvar < CUMVAR_MIN:
        print(
            f"  WARNING [{label}]: cumvar={cumvar:.4f} < {CUMVAR_MIN} — "
            "considere aumentar IK_EMBEDDING_DIM via set_embedding.py"
        )
    if overlap < OVERLAP_MIN:
        print(
            f"  WARNING [{label}]: knn_overlap_at_10={overlap:.4f} < {OVERLAP_MIN} — "
            "considere aumentar IK_EMBEDDING_DIM via set_embedding.py"
        )
    if quality_ok:
        print(f"  OK [{label}]: cumvar={cumvar:.4f}, knn_overlap_at_10={overlap:.4f}")

    return {
        "svd_explained_variance": round(cumvar, 6),
        "knn_overlap_at_10": round(overlap, 6),
        "quality_ok": quality_ok,
    }


# ---------------------------------------------------------------------------
# Serialização dos dicts
# ---------------------------------------------------------------------------

def _vec_to_list(v: np.ndarray) -> list[float]:
    """Serializa vetor float32 com 6 casas decimais."""
    return [round(float(x), 6) for x in v]


def _save_dict(
    *,
    embeddings: np.ndarray,
    entity_ids: list[str],
    centroid: np.ndarray,
    embedding_dim: int,
    quality: dict[str, Any],
    n_excluded: int,
    psi_effective: int,
    output_path: Path,
) -> None:
    """Persiste o dict no schema compatível com _load_embedding_dict."""
    category_to_vector: dict[str, list[float]] = {}

    for entity_id, vec in zip(entity_ids, embeddings):
        category_to_vector[str(entity_id)] = _vec_to_list(vec)

    # Fallbacks — centroide representa ponto de menor surpresa no espaço IK.
    # AUTO e entidade legitima (area_depto vazio): quando aprendida, o vetor NAO e sobrescrito.
    centroid_list = _vec_to_list(centroid)
    category_to_vector[OOV_TOKEN] = centroid_list
    category_to_vector.setdefault(AUTO_TOKEN, centroid_list)

    payload = {
        "embedding_dim": int(embedding_dim),
        "embedding_type": "isolation_kernel",
        "category_to_vector": category_to_vector,
        "fill_values": {k: float(v) for k, v in FILL_VALUES.items()},
        "ik_meta": {
            "n_estimators": int(IK_N_ESTIMATORS),
            "psi_config": float(IK_PSI),
            "psi_effective": int(psi_effective),
            "svd_components": int(embedding_dim),
            "svd_centered": bool(SVD_CENTERED),
            "svd_explained_variance": quality["svd_explained_variance"],
            "knn_overlap_at_10": quality["knn_overlap_at_10"],
            "quality_ok": bool(quality["quality_ok"]),
            "n_train_entities": int(len(entity_ids)),
            "n_excluded_rare": int(n_excluded),
            "min_lancamentos_threshold": int(IK_MIN_LANCAMENTOS),
            "profile_dim": 15,
            "profile_features": "mean_f0..f6, std_f0..f6, log1p_n",
            "random_state": int(IK_RANDOM_STATE),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _save_meta(
    *,
    quality_acc: dict[str, Any],
    quality_unit: dict[str, Any],
    n_acc: int,
    n_acc_excl: int,
    n_unit: int,
    n_unit_excl: int,
    n_lancamentos: int,
    psi_acc: int,
    psi_unit: int,
) -> None:
    """Persiste o arquivo de meta consolidado."""
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "ik_embedding_dim": int(IK_EMBEDDING_DIM),
            "ik_n_estimators": int(IK_N_ESTIMATORS),
            "psi_config": float(IK_PSI),
            "psi_effective_accounts": int(psi_acc),
            "psi_effective_units": int(psi_unit),
            "ik_random_state": int(IK_RANDOM_STATE),
            "ik_min_lancamentos": int(IK_MIN_LANCAMENTOS),
            "svd_centered": bool(SVD_CENTERED),
            "fill_values": {k: float(v) for k, v in FILL_VALUES.items()},
        },
        "painel_train_path": str(PANEL_TRAIN_PATH),
        "n_lancamentos_treino": int(n_lancamentos),
        "accounts": {
            "n_included": int(n_acc),
            "n_excluded_rare": int(n_acc_excl),
            "psi_effective": int(psi_acc),
            "svd_explained_variance": quality_acc["svd_explained_variance"],
            "knn_overlap_at_10": quality_acc["knn_overlap_at_10"],
            "quality_ok": bool(quality_acc["quality_ok"]),
            "output_path": str(IK_ACCOUNT_DICT_PATH),
        },
        "units": {
            "n_included": int(n_unit),
            "n_excluded_rare": int(n_unit_excl),
            "psi_effective": int(psi_unit),
            "svd_explained_variance": quality_unit["svd_explained_variance"],
            "knn_overlap_at_10": quality_unit["knn_overlap_at_10"],
            "quality_ok": bool(quality_unit["quality_ok"]),
            "output_path": str(IK_UNIT_DICT_PATH),
        },
        "execution_context": {
            "hostname": socket.gethostname(),
            "user": getpass.getuser(),
            "cwd": str(Path.cwd()),
            "python_version": sys.version,
            "script_version": __version__,
        },
        "next_step": (
            "Re-treinar IF, EIF, kNN e LOF apontando para os novos dicts IK: "
            "IK_ACCOUNT_DICT_PATH e IK_UNIT_DICT_PATH em paths.py."
        ),
    }

    IK_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(IK_META_PATH, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=True, indent=2)


if __name__ == "__main__":
    logger = get_general_logger(__file__)
    step_start = datetime.now()
    result = "ok"
    try:
        main()
    except Exception as exc:
        result = f"erro: {type(exc).__name__}: {exc}"
        raise
    finally:
        step_end = datetime.now()
        if result != "ok":
            result = f"{result} | traceback={traceback.format_exc()}"
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step="train_embedding_ik - pipeline completo",
            start_time=step_start,
            end_time=step_end,
            result=result,
        )