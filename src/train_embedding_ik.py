"""
train_embedding_ik.py
Gera os dicionarios IK (Isolation Kernel) para contas e areas usados pelos
detectores IF, EIF, kNN e LOF (AE e TCN-AE usam os dicts do autoencoder).

Os perfis de entidade sao calculados sobre painel_train + painel_test, a mesma
base em que esses modelos sao ajustados: uma conta que so aparece no teste
recebe vetor proprio em vez de cair no OOV.

Grava tambem dicts ajustados SO no painel_train (dict_account_ik_train.json /
dict_unit_ik_train.json, mesmos dim/params/semente), usados apenas pelo auxiliar
do diagnostico fora da amostra dos modelos IK (contrato C1): com os dicts
completos o painel_test influenciaria os proprios vetores que o diagnostico avalia.

Entidades em ordem canonica (sort) e perfis independentes da ordem das linhas:
os embeddings nao dependem da ordem de leitura dos paineis.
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
import pyarrow.parquet as pq
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import pairwise_distances
from tqdm import tqdm

from config import (
    AUTO_TOKEN,
    FEATURE_ABS_CLIP,
    IK_EMBEDDING_DIM,
    IK_MIN_LANCAMENTOS,
    IK_N_ESTIMATORS,
    IK_PSI,
    IK_PSI_MIN,
    IK_RANDOM_STATE,
    N_JOBS,
    OOV_TOKEN,
)
from helpers import get_general_logger, log_execution_event
from paths import (
    DICT_ACCOUNT_IK_PATH as IK_ACCOUNT_DICT_PATH,
    DICT_ACCOUNT_IK_TRAIN_PATH as IK_ACCOUNT_TRAIN_DICT_PATH,
    DICT_UNIT_IK_PATH    as IK_UNIT_DICT_PATH,
    DICT_UNIT_IK_TRAIN_PATH as IK_UNIT_TRAIN_DICT_PATH,
    IK_META_PATH,
    PANEL_TEST_PATH,
    PANEL_TRAIN_PATH,
)

__version__ = "1.2.0"

SCALAR_FEATURES = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]
KEY_COLUMNS = ["no_conta_5d", "area_depto"]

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

# Thresholds de aceitacao da qualidade dos embeddings
CUMVAR_MIN = 0.55
OVERLAP_MIN = 0.40
KNN_QUALITY_SAMPLE = 2_000
KNN_QUALITY_NEIGHBORS = 10

# Diagnostico de estabilidade entre sementes: overlap kNN@10 entre os embeddings com IK_RANDOM_STATE e
# IK_RANDOM_STATE + SEED_STABILITY_OFFSET (mesmos perfis). So informativo: nao altera quality_ok.
# Constante local (a centralizar no config pelo coordenador).
SEED_STABILITY_OFFSET = 1

# Paineis de origem dos perfis gravados no ik_meta de cada dict.
PROFILE_PANELS_FULL = "painel_train + painel_test"
PROFILE_PANELS_TRAIN = "painel_train"

# O feature map e centralizado (media por coluna) antes do TruncatedSVD, o que
# equivale a uma PCA (sem centralizacao a 1a componente absorve o offset).
SVD_CENTERED = True

PROCESS_STEP = "train_embedding_ik - pipeline completo"


def _warn(message: str, *, executed_file: str | Path = __file__, process_step: str = "train_embedding_ik - aviso") -> None:
    """Aviso no console e como evento JSON no pipeline_log.jsonl."""
    print(f"WARNING: {message}")
    now = datetime.now()
    log_execution_event(
        get_general_logger(executed_file),
        executed_file=executed_file,
        process_step=process_step,
        start_time=now,
        end_time=now,
        result=f"aviso: {message}",
    )


def _resolve_psi(psi_value: float | int, n_entities: int, psi_min: int | None = None) -> int:
    """Converte IK_PSI no tamanho da amostra de referencia de cada particao.

    - 0 < psi < 1: fracao de n_entities -> min(n, max(IK_PSI_MIN, round(psi * n))).
    - psi >= 1: valor absoluto -> min(n, round(psi)).
    - psi <= 0: invalido.

    O piso IK_PSI_MIN evita o caso degenerado psi = 1 (uma unica referencia por
    particao -> todas as particoes degeneram e os embeddings ficam constantes);
    o teto n_entities evita amostrar com reposicao mais referencias que entidades.
    Com n_entities = 0 devolve 0 (nao ha particao a construir).
    """
    psi_float = float(psi_value)
    if not np.isfinite(psi_float) or psi_float <= 0:
        raise ValueError(f"IK_PSI deve ser > 0; recebido {psi_value}")
    floor = int(IK_PSI_MIN if psi_min is None else psi_min)
    if floor < 1:
        raise ValueError(f"IK_PSI_MIN deve ser >= 1; recebido {floor}")
    n = max(0, int(n_entities))
    if psi_float < 1.0:
        wanted = max(floor, int(round(psi_float * n)))
    else:
        wanted = int(round(psi_float))
    return int(min(n, wanted))


# ---------------------------------------------------------------------------
# Pipeline principal - 7 etapas
# ---------------------------------------------------------------------------

def main() -> None:
    total_steps = 8
    with tqdm(total=total_steps, desc="Pipeline IK Embeddings", unit="etapa") as pbar:
        # [1/8] Validar inputs
        for path in (PANEL_TRAIN_PATH, PANEL_TEST_PATH):
            if not path.exists():
                raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
        pbar.set_postfix_str("inputs_ok")
        pbar.update(1)

        # [2/8] Carregar painel_train + painel_test e preparar chaves
        df = _load_panel()
        n_train = int(df.attrs.get("n_train", len(df)))
        n_test = int(df.attrs.get("n_test", 0))
        df = _prepare_reference_keys(df)
        n_lancamentos = len(df)
        pbar.set_postfix_str(f"n_lancamentos={n_lancamentos:,}")
        pbar.update(1)

        # [3/8] Calcular perfis de conta e area
        profiles_acc, ids_acc, excl_acc = _compute_entity_profiles(
            df, "no_conta_5d", SCALAR_FEATURES, IK_MIN_LANCAMENTOS
        )
        profiles_unit, ids_unit, excl_unit = _compute_entity_profiles(
            df, "area_depto", SCALAR_FEATURES, IK_MIN_LANCAMENTOS
        )
        pbar.set_postfix_str(f"contas={len(ids_acc):,} areas={len(ids_unit):,}")
        pbar.update(1)

        if len(ids_acc) == 0:
            raise RuntimeError(
                "Nenhuma conta elegivel para embeddings IK. "
                "Verifique IK_MIN_LANCAMENTOS e o conteudo de painel_train/painel_test."
            )

        # [4/8] + [5/8] Feature map IK (psi por tipo de entidade) e SVD com checagem de degeneracao,
        # mais o diagnostico de estabilidade entre sementes (semente e semente + 1)
        acc = _embed_entities(profiles_acc, "contas", seed_stability=True)
        unit = _embed_entities(profiles_unit, "areas", seed_stability=True)
        pbar.set_postfix_str(
            f"deg_contas={acc['n_degenerate']}/{IK_N_ESTIMATORS} deg_areas={unit['n_degenerate']}/{IK_N_ESTIMATORS} "
            f"psi_contas={acc['psi_effective']} psi_areas={unit['psi_effective']}"
        )
        pbar.update(1)
        pbar.set_postfix_str(f"cumvar_contas={acc['cumvar']:.4f} cumvar_areas={unit['cumvar']:.4f}")
        pbar.update(1)

        # [6/8] Validar qualidade
        pbar.set_postfix_str(
            f"q_contas={acc['quality']['quality_ok']} q_areas={unit['quality']['quality_ok']}"
        )
        pbar.update(1)

        # [7/8] Dicts so do painel_train (contrato C1: auxiliar do diagnostico fora da amostra)
        df_train = df.iloc[:n_train]
        profiles_acc_tr, ids_acc_tr, excl_acc_tr = _compute_entity_profiles(
            df_train, "no_conta_5d", SCALAR_FEATURES, IK_MIN_LANCAMENTOS
        )
        profiles_unit_tr, ids_unit_tr, excl_unit_tr = _compute_entity_profiles(
            df_train, "area_depto", SCALAR_FEATURES, IK_MIN_LANCAMENTOS
        )
        acc_tr = _embed_entities(profiles_acc_tr, "contas (painel_train)")
        unit_tr = _embed_entities(profiles_unit_tr, "areas (painel_train)")
        pbar.set_postfix_str(f"train_only contas={len(ids_acc_tr):,} areas={len(ids_unit_tr):,}")
        pbar.update(1)

        # [8/8] Persistir dicts e meta
        for block, ids, excl, path, panels in (
            (acc, ids_acc, excl_acc, IK_ACCOUNT_DICT_PATH, PROFILE_PANELS_FULL),
            (unit, ids_unit, excl_unit, IK_UNIT_DICT_PATH, PROFILE_PANELS_FULL),
            (acc_tr, ids_acc_tr, excl_acc_tr, IK_ACCOUNT_TRAIN_DICT_PATH, PROFILE_PANELS_TRAIN),
            (unit_tr, ids_unit_tr, excl_unit_tr, IK_UNIT_TRAIN_DICT_PATH, PROFILE_PANELS_TRAIN),
        ):
            _save_dict(
                embeddings=block["embeddings"],
                entity_ids=ids,
                centroid=block["centroid"],
                embedding_dim=IK_EMBEDDING_DIM,
                quality=block["quality"],
                n_excluded=len(excl),
                psi_effective=block["psi_effective"],
                svd_components_effective=block["svd_components_effective"],
                output_path=path,
                profile_panels=panels,
                seed_stability=block.get("seed_stability"),
            )

        _save_meta(
            acc=acc,
            unit=unit,
            n_acc=len(ids_acc),
            n_acc_excl=len(excl_acc),
            n_unit=len(ids_unit),
            n_unit_excl=len(excl_unit),
            n_lancamentos=n_lancamentos,
            n_train=n_train,
            n_test=n_test,
            train_only={
                "accounts": _entity_meta(acc_tr, len(ids_acc_tr), len(excl_acc_tr), IK_ACCOUNT_TRAIN_DICT_PATH),
                "units": _entity_meta(unit_tr, len(ids_unit_tr), len(excl_unit_tr), IK_UNIT_TRAIN_DICT_PATH),
            },
        )

        pbar.set_postfix_str(
            f"salvos={IK_ACCOUNT_DICT_PATH.name},{IK_UNIT_DICT_PATH.name},"
            f"{IK_ACCOUNT_TRAIN_DICT_PATH.name},{IK_UNIT_TRAIN_DICT_PATH.name},{IK_META_PATH.name}"
        )
        pbar.update(1)

    print(
        "Concluido | "
        f"contas={len(ids_acc)} ({IK_EMBEDDING_DIM}d), "
        f"areas={len(ids_unit)} ({IK_EMBEDDING_DIM}d) | "
        "proximo: re-treinar IF, EIF, kNN e LOF com dicts IK"
    )


def _embed_entities(profiles: np.ndarray, label: str, seed_stability: bool = False) -> dict[str, Any]:
    """Feature map IK + SVD de um tipo de entidade, com as garantias de saida.

    seed_stability=True: refaz feature map + SVD com IK_RANDOM_STATE + SEED_STABILITY_OFFSET e mede o
    overlap kNN@10 entre os dois embeddings (diagnostico logado e gravado em "seed_stability").

    - n >= 2: feature map constante (todas as particoes degeneradas) ou variancia
      explicada nula -> ValueError (nunca grava embeddings nulos).
    - n < 2: nao ha vizinhanca a representar; todas as entidades recebem o vetor
      zero (equivale a uma coluna constante nos modelos) com aviso.
    - Os vetores tem sempre IK_EMBEDDING_DIM elementos (colunas zero completam
      quando ha menos componentes efetivas que a dimensao declarada).
    """
    n = int(profiles.shape[0])
    dim = int(IK_EMBEDDING_DIM)
    psi = _resolve_psi(IK_PSI, n)

    if n < 2:
        _warn(
            f"[{label}] {n} entidade(s) elegivel(is): embeddings sem informacao; "
            "todas as entidades e o OOV recebem o vetor zero"
        )
        return {
            "embeddings": np.zeros((n, dim), dtype=np.float32),
            "centroid": np.zeros(dim, dtype=np.float32),
            "cumvar": 0.0,
            "quality": {"svd_explained_variance": 0.0, "knn_overlap_at_10": None, "quality_ok": False},
            "psi_effective": int(psi),
            "svd_components_effective": 0,
            "n_degenerate": 0,
            "seed_stability": None,
        }

    fm, parts = _build_ik_feature_map(profiles, IK_N_ESTIMATORS, psi, IK_RANDOM_STATE)
    n_degenerate = sum(1 for _, _, s in parts if int(s) == -1)
    _check_informative_map(fm, label=label, psi=psi, n_degenerate=n_degenerate)
    if n_degenerate / float(IK_N_ESTIMATORS) > 0.10:
        _warn(f"[{label}] {n_degenerate}/{IK_N_ESTIMATORS} particoes degeneradas (>10%); perfis com baixa diversidade")

    embeddings, cumvar, svd = _fit_svd(fm, dim, IK_RANDOM_STATE)
    k_eff = int(svd.n_components)
    if not np.isfinite(cumvar) or cumvar <= 0.0:
        raise ValueError(
            f"[{label}] variancia explicada da SVD = {cumvar}: embeddings seriam constantes. "
            f"psi_efetivo={psi}, n_entidades={n}. Revise IK_PSI/IK_PSI_MIN e a diversidade dos perfis."
        )
    if k_eff < dim:
        _warn(
            f"[{label}] {n} entidades -> {k_eff} componente(s) SVD efetiva(s) < IK_EMBEDDING_DIM={dim}; "
            f"vetores completados com {dim - k_eff} coluna(s) zero"
        )
    quality = _validate_embedding_quality(fm, embeddings, cumvar, label)
    stability = _seed_stability(profiles, embeddings, psi, dim, label) if seed_stability else None
    return {
        "embeddings": embeddings,
        "centroid": _compute_centroid(embeddings),
        "cumvar": float(cumvar),
        "quality": quality,
        "psi_effective": int(psi),
        "svd_components_effective": k_eff,
        "n_degenerate": int(n_degenerate),
        "seed_stability": stability,
    }


def _embedding_knn_overlap(emb_a: np.ndarray, emb_b: np.ndarray, n_neighbors: int, sample_size: int, random_state: int) -> float | None:
    """Overlap kNN@n_neighbors (empates divididos) entre dois embeddings das mesmas entidades, na mesma amostra.

    None com <= 2 entidades ou quando um dos espacos tem todas as distancias iguais (vizinhanca indefinida).
    """
    n = int(emb_a.shape[0])
    if n <= 2:
        return None
    rng = np.random.default_rng(int(random_state))
    n_sample = min(int(sample_size), n)
    idx = np.sort(rng.choice(n, size=n_sample, replace=False))
    k_eff = min(int(n_neighbors), n_sample - 1)
    d_a = _pairwise_euclidean(emb_a[idx])
    d_b = _pairwise_euclidean(emb_b[idx])
    if _is_distance_degenerate(d_a) or _is_distance_degenerate(d_b):
        return None
    return _membership_overlap(_knn_membership(d_a, k_eff), _knn_membership(d_b, k_eff), k_eff)


def _seed_stability(profiles: np.ndarray, embeddings: np.ndarray, psi: int, dim: int, label: str) -> dict[str, Any]:
    """Diagnostico: overlap kNN@10 entre os embeddings com semente e semente + SEED_STABILITY_OFFSET.

    Mesmos perfis, psi, n_estimators e dim; so a semente do feature map e da SVD muda. Mede quanto das
    vizinhancas vem dos perfis e quanto do sorteio das particoes (baixo = embeddings ruidosos). Logado
    no pipeline_log.jsonl; nao altera quality_ok.
    """
    seed_b = int(IK_RANDOM_STATE) + int(SEED_STABILITY_OFFSET)
    started = datetime.now()
    fm_b, _ = _build_ik_feature_map(profiles, IK_N_ESTIMATORS, psi, seed_b)
    emb_b, _, _ = _fit_svd(fm_b, dim, seed_b)
    overlap = _embedding_knn_overlap(embeddings, emb_b, KNN_QUALITY_NEIGHBORS, KNN_QUALITY_SAMPLE, IK_RANDOM_STATE)
    result = {
        "seed_a": int(IK_RANDOM_STATE),
        "seed_b": seed_b,
        "knn_overlap_at_10": (round(float(overlap), 6) if overlap is not None else None),
        "n_entities": int(profiles.shape[0]),
        "sample_size": int(min(KNN_QUALITY_SAMPLE, profiles.shape[0])),
    }
    ended = datetime.now()
    text = "indefinido" if overlap is None else f"{overlap:.4f}"
    print(f"  INFO [{label}]: estabilidade entre sementes {result['seed_a']} x {seed_b}: knn_overlap_at_10={text}")
    log_execution_event(
        get_general_logger(__file__),
        executed_file=__file__,
        process_step=f"train_embedding_ik - estabilidade entre sementes [{label}]",
        start_time=started,
        end_time=ended,
        result={**result, "segundos": round((ended - started).total_seconds(), 3)},
    )
    return result


def _check_informative_map(feature_map: np.ndarray, *, label: str, psi: int, n_degenerate: int) -> None:
    """ValueError quando o feature map nao distingue nenhuma entidade (colunas todas constantes)."""
    fm = np.asarray(feature_map)
    if fm.shape[0] < 2:
        return
    if float(np.max(np.ptp(fm, axis=0))) == 0.0:
        raise ValueError(
            f"[{label}] feature map IK constante ({n_degenerate}/{fm.shape[1]} particoes degeneradas, "
            f"psi_efetivo={psi}, n_entidades={fm.shape[0]}): os embeddings seriam todos iguais. "
            "Revise IK_PSI/IK_PSI_MIN (psi efetivo >= 2) e a diversidade dos perfis."
        )


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _read_panel_checked(path: Path, name: str) -> pd.DataFrame:
    """Le do parquet so as colunas usadas (KEY_COLUMNS + SCALAR_FEATURES), validando o schema antes."""
    if not path.exists():
        raise FileNotFoundError(f"Painel {name} nao encontrado: {path}")
    cols = KEY_COLUMNS + SCALAR_FEATURES
    available = set(pq.read_schema(path).names)
    missing = [c for c in cols if c not in available]
    if missing:
        raise KeyError(
            f"Coluna(s) obrigatoria(s) ausente(s) no {name}: {missing}. "
            "Verifique se o painel foi gerado com todas as features (mont_mi_z e a coluna de montante do contrato)."
        )
    return pd.read_parquet(path, engine="pyarrow", columns=cols)


def _load_panel() -> pd.DataFrame:
    """painel_train + painel_test concatenados (a base de ajuste dos modelos IK).

    `attrs["n_train"]` / `attrs["n_test"]` guardam o numero de linhas de cada painel.
    """
    train = _read_panel_checked(PANEL_TRAIN_PATH, "painel_train")
    test = _read_panel_checked(PANEL_TEST_PATH, "painel_test")
    cols = KEY_COLUMNS + SCALAR_FEATURES
    parts = [train[cols]] + ([test[cols]] if len(test) else [])
    out = pd.concat(parts, axis=0, ignore_index=True, sort=False)
    out.attrs = {"n_train": int(len(train)), "n_test": int(len(test))}
    return out


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza as chaves (area vazia/nula -> AUTO) e converte as features para numerico.

    `mont_mi_z` e obrigatorio (contrato de montante: valor bruto na regua do
    painel_train); nao ha fallback para `mont_mi_wz`.
    """
    out = df.copy()
    out["no_conta_5d"] = out["no_conta_5d"].astype(str)

    out["area_depto"] = (
        out["area_depto"]
        .astype(object)
        .where(out["area_depto"].notna(), AUTO_TOKEN)
        .astype(str)
        .str.strip()
        .replace("", AUTO_TOKEN)
    )

    for col in SCALAR_FEATURES:
        if col not in out.columns:
            raise KeyError(
                f"Coluna obrigatoria ausente no painel: '{col}'. "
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
    """Agrega lancamentos por entidade em vetores de perfil de 15 features.

    perfil = [mean(f1..f7), std(f1..f7), log1p(n_lancamentos)]

    NaN/inf por feature sao preenchidos com FILL_VALUES (dias_ultimo -> -1.0,
    demais -> 0.0), a mesma politica dos modelos consumidores.

    Entidades com n < min_lancamentos sao excluidas do feature map e recebem o
    centroide no score (mesmo fallback do OOV_TOKEN).

    Independente da ordem das linhas: entidades em ordem canonica (groupby sort=True) e cada coluna
    ordenada dentro da entidade antes de media/desvio (a soma em ponto flutuante depende da ordem).
    A posicao da entidade define o sorteio das referencias do feature map (rng.choice por posicao).

    Returns
    -------
    profiles     : np.ndarray (n_included, 15), float32
    included_ids : list[str]  - entidades com n >= min_lancamentos
    excluded_ids : list[str]  - entidades com n < min_lancamentos
    """
    included_vectors: list[np.ndarray] = []
    included_ids: list[str] = []
    excluded_ids: list[str] = []

    for entity, grp in df.groupby(group_col, sort=True, dropna=False):
        entity_id = str(entity)
        n = len(grp)
        if n < int(min_lancamentos):
            excluded_ids.append(entity_id)
            continue

        X = np.column_stack([
            _to_float32_feature(grp[f], fill_value=float(FILL_VALUES.get(f, 0.0))) for f in scalar_features
        ]).astype(np.float64)
        X.sort(axis=0)  # ordem canonica por coluna: media/desvio nao dependem da ordem das linhas

        means = X.mean(axis=0)
        # std com ddof=0; para n<2 retorna 0.0 (informacao real: baixa diversidade)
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
    """Constroi o feature map binario inspirado no Isolation Kernel.

    Cada estimador t e UM corte alinhado a um eixo (1 bit), nao uma particao de
    Voronoi com psi celulas como no Isolation Kernel canonico: psi define apenas
    o intervalo [lo, hi] de onde o limiar e sorteado.

    Para cada estimador t:
      1. Selecionar psi pontos de referencia (sem reposicao; com reposicao so se psi > n)
      2. Sortear eixo e limiar dentro do range dos pontos de referencia
      3. Determinar lado majoritario dos pontos de referencia
      4. feature_map[:, t] = 1 se ponto esta no mesmo lado, 0 caso contrario
      5. Particao degenerada (hi == lo, p.ex. psi = 1): feature_map[:, t] = 0.5 (ref_side=-1)

    Returns
    -------
    feature_map : np.ndarray (n_entities, n_estimators), float32
    partitions  : list of (axis, threshold, ref_side); ref_side == -1 indica particao degenerada
    """
    n_entities, d_profile = profiles.shape
    if n_entities == 0:
        return np.empty((0, n_estimators), dtype=np.float32), []

    rng = np.random.default_rng(int(random_state))
    feature_map = np.empty((n_entities, n_estimators), dtype=np.float32)
    partitions: list[tuple[int, float, int]] = []

    psi_eff = max(1, int(psi))
    replace = n_entities < psi_eff

    for t in range(n_estimators):
        ref_idx = rng.choice(n_entities, size=psi_eff, replace=replace)
        ref = profiles[ref_idx, :]

        axis = int(rng.integers(0, d_profile))
        ref_axis = ref[:, axis]
        lo = float(np.min(ref_axis))
        hi = float(np.max(ref_axis))

        if hi == lo:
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


def _effective_svd_components(n_components: int, n_rows: int, n_features: int) -> int:
    """Componentes que a SVD consegue extrair: posto do mapa (centralizado: <= n-1) e n_features."""
    max_rank = int(n_rows) - 1 if SVD_CENTERED else int(n_rows)
    return int(max(1, min(int(n_components), max_rank, int(n_features))))


def _fit_svd(
    feature_map: np.ndarray,
    n_components: int,
    random_state: int,
) -> tuple[np.ndarray, float, TruncatedSVD]:
    """Comprime o feature map via SVD truncado sobre o mapa centralizado (PCA).

    Quando o mapa tem menos componentes possiveis que n_components (poucas
    entidades), a SVD usa `svd.n_components` < n_components e os embeddings
    sao completados com colunas zero ate n_components.

    Returns
    -------
    embeddings : np.ndarray (n_entities, n_components), float32
    cumvar     : float - variancia acumulada das componentes efetivas
    svd        : TruncatedSVD ajustado (`n_components` = componentes efetivas)
    """
    fm = _center_feature_map(feature_map) if SVD_CENTERED else np.asarray(feature_map, dtype=np.float64)
    target = int(n_components)
    k_eff = _effective_svd_components(target, fm.shape[0], fm.shape[1])
    svd = TruncatedSVD(n_components=k_eff, random_state=int(random_state))
    with warnings.catch_warnings():
        # Mapa sem variancia aciona RuntimeWarning interno; o chamador trata cumvar = 0 como erro.
        warnings.filterwarnings(
            "ignore",
            message=r".*(divide by zero|invalid value encountered in divide).*",
            category=RuntimeWarning,
            module=r"sklearn\.decomposition\._truncated_svd",
        )
        reduced = svd.fit_transform(fm).astype(np.float32)
    embeddings = np.zeros((fm.shape[0], target), dtype=np.float32)
    embeddings[:, : reduced.shape[1]] = reduced
    explained = np.asarray(svd.explained_variance_ratio_, dtype=np.float64)
    explained = np.nan_to_num(explained, nan=0.0, posinf=0.0, neginf=0.0)
    cumvar = float(np.sum(explained))
    return embeddings, cumvar, svd


def _compute_centroid(embeddings: np.ndarray) -> np.ndarray:
    """Centroide dos embeddings - usado como fallback para OOV e entidades excluidas."""
    return embeddings.mean(axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Validacao de qualidade
# ---------------------------------------------------------------------------

def _pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    """Matriz de distancias euclidianas (float64), paralelizada com N_JOBS do config."""
    return np.asarray(pairwise_distances(np.asarray(X, dtype=np.float64), metric="euclidean", n_jobs=N_JOBS))


def _tie_tolerance(dist: np.ndarray) -> float:
    """Distancias a menos de 1e-6 x escala sao empate: os dicts guardam 6 casas decimais e os
    embeddings sao float32 (no mapa binario distancias distintas diferem em > 1e-2)."""
    finite = dist[np.isfinite(dist)]
    scale = float(np.max(finite)) if finite.size else 0.0
    return 1e-6 * max(1.0, scale)


def _is_distance_degenerate(dist: np.ndarray) -> bool:
    """True quando todas as distancias entre pontos distintos sao iguais (vizinhanca indefinida)."""
    n = dist.shape[0]
    if n < 2:
        return True
    off = dist[~np.eye(n, dtype=bool)]
    return bool(np.ptp(off) <= _tie_tolerance(dist))


def _knn_membership(dist: np.ndarray, k: int) -> np.ndarray:
    """Probabilidade de cada j estar entre os k vizinhos de i sob desempate aleatorio.

    Pontos estritamente mais proximos que a k-esima distancia entram com 1; os
    empatados na k-esima distancia dividem as vagas restantes (k - s) / t.
    Evita que a ordem arbitraria do desempate (ex.: mapa com distancias iguais)
    fabrique um overlap alto.
    """
    d = np.array(dist, dtype=np.float64, copy=True)
    np.fill_diagonal(d, np.inf)
    kth = np.partition(d, k - 1, axis=1)[:, k - 1 : k]
    tol = _tie_tolerance(dist)
    strict = d < (kth - tol)
    tied = np.abs(d - kth) <= tol
    s = strict.sum(axis=1, keepdims=True).astype(np.float64)
    t = np.maximum(tied.sum(axis=1, keepdims=True), 1).astype(np.float64)
    return strict.astype(np.float64) + tied.astype(np.float64) * ((float(k) - s) / t)


def _membership_overlap(p_a: np.ndarray, p_b: np.ndarray, k: int) -> float:
    """Overlap@k entre duas vizinhancas (matrizes de _knn_membership): mean_i sum_j min(p_a, p_b) / k.

    Sem empates coincide com |kNN_a & kNN_b| / k. Um empate presente nos dois espacos
    conta como preservado; um espaco com todos os pontos empatados (ex.: embeddings
    constantes) contra vizinhos definidos vale o nivel do acaso k / (n - 1).
    """
    if k <= 0 or p_a.shape[0] == 0:
        return 0.0
    return float(np.mean(np.sum(np.minimum(p_a, p_b), axis=1) / float(k)))


def _knn_overlap_at_k(
    feature_map: np.ndarray,
    embeddings: np.ndarray,
    n_neighbors: int,
    sample_size: int,
    random_state: int,
) -> float:
    """kNN overlap@n_neighbors entre o espaco original e o comprimido, com empates tratados.

    Mapa original com todas as distancias iguais (vizinhanca indefinida) -> NaN.
    """
    n = feature_map.shape[0]
    if n <= 2:
        return 0.0

    rng = np.random.default_rng(int(random_state))
    n_sample = min(int(sample_size), n)
    idx_sample = rng.choice(n, size=n_sample, replace=False)

    k_eff = min(int(n_neighbors), n_sample - 1)
    if k_eff < 1:
        return 0.0

    d_orig = _pairwise_euclidean(feature_map[idx_sample])
    if _is_distance_degenerate(d_orig):
        return float("nan")
    d_emb = _pairwise_euclidean(embeddings[idx_sample])
    return _membership_overlap(_knn_membership(d_orig, k_eff), _knn_membership(d_emb, k_eff), k_eff)


def _validate_embedding_quality(
    feature_map: np.ndarray,
    embeddings: np.ndarray,
    cumvar: float,
    label: str,
) -> dict[str, Any]:
    """Calcula e loga metricas de qualidade; aviso se abaixo dos thresholds.

    Nao falha (a falha por mapa degenerado ocorre antes, em _embed_entities).
    Overlap indefinido (NaN) e gravado como null e implica quality_ok = false.
    """
    overlap = _knn_overlap_at_k(
        feature_map, embeddings,
        n_neighbors=KNN_QUALITY_NEIGHBORS,
        sample_size=KNN_QUALITY_SAMPLE,
        random_state=IK_RANDOM_STATE,
    )
    overlap_defined = bool(np.isfinite(overlap))
    quality_ok = bool(overlap_defined and cumvar >= CUMVAR_MIN and overlap >= OVERLAP_MIN)

    if cumvar < CUMVAR_MIN:
        _warn(
            f"[{label}] cumvar={cumvar:.4f} < {CUMVAR_MIN} - "
            "considere aumentar IK_EMBEDDING_DIM via set_embedding.py"
        )
    if not overlap_defined:
        _warn(f"[{label}] knn_overlap_at_10 indefinido: distancias todas iguais no feature map")
    elif overlap < OVERLAP_MIN:
        _warn(
            f"[{label}] knn_overlap_at_10={overlap:.4f} < {OVERLAP_MIN} - "
            "considere aumentar IK_EMBEDDING_DIM via set_embedding.py"
        )
    if quality_ok:
        print(f"  OK [{label}]: cumvar={cumvar:.4f}, knn_overlap_at_10={overlap:.4f}")

    return {
        "svd_explained_variance": round(float(cumvar), 6),
        "knn_overlap_at_10": (round(float(overlap), 6) if overlap_defined else None),
        "quality_ok": quality_ok,
    }


# ---------------------------------------------------------------------------
# Serializacao dos dicts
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
    svd_components_effective: int | None = None,
    profile_panels: str = PROFILE_PANELS_FULL,
    seed_stability: dict[str, Any] | None = None,
) -> None:
    """Persiste o dict no schema lido pelos modelos (category_to_vector + embedding_dim)."""
    dim = int(embedding_dim)
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or (emb.shape[0] > 0 and emb.shape[1] != dim) or np.asarray(centroid).shape != (dim,):
        raise ValueError(
            f"Dimensao dos embeddings ({emb.shape}) / centroide ({np.asarray(centroid).shape}) "
            f"diverge de embedding_dim={dim}"
        )
    category_to_vector: dict[str, list[float]] = {}

    for entity_id, vec in zip(entity_ids, emb):
        category_to_vector[str(entity_id)] = _vec_to_list(vec)

    # Fallbacks - centroide representa ponto de menor surpresa no espaco IK.
    # AUTO e entidade legitima (area_depto vazio): quando aprendida, o vetor NAO e sobrescrito.
    centroid_list = _vec_to_list(centroid)
    category_to_vector[OOV_TOKEN] = centroid_list
    category_to_vector.setdefault(AUTO_TOKEN, centroid_list)

    payload = {
        "embedding_dim": dim,
        "embedding_type": "isolation_kernel",
        "category_to_vector": category_to_vector,
        "fill_values": {k: float(v) for k, v in FILL_VALUES.items()},
        "ik_meta": {
            "n_estimators": int(IK_N_ESTIMATORS),
            "psi_config": float(IK_PSI),
            "psi_min": int(IK_PSI_MIN),
            "psi_effective": int(psi_effective),
            "svd_components": dim,
            "svd_components_effective": int(dim if svd_components_effective is None else svd_components_effective),
            "svd_centered": bool(SVD_CENTERED),
            "svd_explained_variance": quality["svd_explained_variance"],
            "knn_overlap_at_10": quality["knn_overlap_at_10"],
            "quality_ok": bool(quality["quality_ok"]),
            "n_train_entities": int(len(entity_ids)),
            "n_excluded_rare": int(n_excluded),
            "min_lancamentos_threshold": int(IK_MIN_LANCAMENTOS),
            "profile_dim": 15,
            "profile_features": "mean_f0..f6, std_f0..f6, log1p_n",
            "profile_panels": str(profile_panels),
            "entity_order": "sorted",
            "seed_stability_knn_overlap_at_10": (seed_stability or {}).get("knn_overlap_at_10"),
            "seed_stability_seeds": (
                [seed_stability["seed_a"], seed_stability["seed_b"]] if seed_stability else None
            ),
            "random_state": int(IK_RANDOM_STATE),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _entity_meta(block: dict[str, Any], n_included: int, n_excluded: int, output_path: Path) -> dict[str, Any]:
    return {
        "n_included": int(n_included),
        "n_excluded_rare": int(n_excluded),
        "psi_effective": int(block["psi_effective"]),
        "svd_components_effective": int(block["svd_components_effective"]),
        "n_partitions_degenerate": int(block["n_degenerate"]),
        "svd_explained_variance": block["quality"]["svd_explained_variance"],
        "knn_overlap_at_10": block["quality"]["knn_overlap_at_10"],
        "quality_ok": bool(block["quality"]["quality_ok"]),
        "seed_stability": block.get("seed_stability"),
        "output_path": str(output_path),
    }


def _save_meta(
    *,
    acc: dict[str, Any],
    unit: dict[str, Any],
    n_acc: int,
    n_acc_excl: int,
    n_unit: int,
    n_unit_excl: int,
    n_lancamentos: int,
    n_train: int,
    n_test: int,
    train_only: dict[str, Any] | None = None,
) -> None:
    """Persiste o arquivo de meta consolidado (train_only: blocos dos dicts so do painel_train)."""
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "ik_embedding_dim": int(IK_EMBEDDING_DIM),
            "ik_n_estimators": int(IK_N_ESTIMATORS),
            "psi_config": float(IK_PSI),
            "psi_min": int(IK_PSI_MIN),
            "psi_effective_accounts": int(acc["psi_effective"]),
            "psi_effective_units": int(unit["psi_effective"]),
            "ik_random_state": int(IK_RANDOM_STATE),
            "ik_min_lancamentos": int(IK_MIN_LANCAMENTOS),
            "svd_centered": bool(SVD_CENTERED),
            "fill_values": {k: float(v) for k, v in FILL_VALUES.items()},
        },
        "painel_train_path": str(PANEL_TRAIN_PATH),
        "painel_test_path": str(PANEL_TEST_PATH),
        "n_lancamentos_treino": int(n_lancamentos),
        "n_lancamentos_train": int(n_train),
        "n_lancamentos_test": int(n_test),
        "accounts": _entity_meta(acc, n_acc, n_acc_excl, IK_ACCOUNT_DICT_PATH),
        "units": _entity_meta(unit, n_unit, n_unit_excl, IK_UNIT_DICT_PATH),
        "entity_order": "sorted",
        "train_only_dicts": {
            "profile_panels": PROFILE_PANELS_TRAIN,
            "uso": "auxiliar do diagnostico fora da amostra dos modelos IK (isoforest, eif, knn, lof)",
            **(train_only or {}),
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
            "DICT_ACCOUNT_IK_PATH e DICT_UNIT_IK_PATH em paths.py (diagnostico fora da amostra: "
            "DICT_ACCOUNT_IK_TRAIN_PATH e DICT_UNIT_IK_TRAIN_PATH)."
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
        print(f"ERRO: {result}", file=sys.stderr)
        raise
    finally:
        step_end = datetime.now()
        if result != "ok":
            result = f"{result} | traceback={traceback.format_exc()}"
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=PROCESS_STEP,
            start_time=step_start,
            end_time=step_end,
            result=result,
        )
