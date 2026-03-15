"""
Gera os dicionários de contas e unidades para embeddings IK.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import getpass
import socket
import sys
from datetime import datetime

# Config e paths
from src.config import IK_EMBEDDING_DIM, IK_MIN_LANCAMENTOS, OOV_TOKEN, AUTO_TOKEN, IK_RANDOM_STATE
from src.paths import PANEL_TRAIN_PATH, DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH, IK_META_PATH

__version__ = "1.0.0"

# Funções utilitárias

def _load_panel():
    df = pd.read_parquet(PANEL_TRAIN_PATH)
    if "conta" not in df.columns or "unidade" not in df.columns:
        raise ValueError("Colunas 'conta' e/ou 'unidade' ausentes no painel de treino.")
    return df

def _compute_entity_profiles(df: pd.DataFrame, entity_col: str) -> tuple[pd.DataFrame, pd.Series]:
    features = [c for c in df.columns if c not in {"conta", "unidade"}]
    grouped = df.groupby(entity_col)[features].mean()
    counts = df.groupby(entity_col).size()
    mask = counts >= IK_MIN_LANCAMENTOS
    grouped = grouped[mask]
    counts = counts[mask]
    return grouped, counts

def _fit_svd(X: np.ndarray, n_components: int, random_state: int):
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_red = svd.fit_transform(X)
    return svd, X_red

def _compute_centroid(X: np.ndarray) -> list:
    return [round(float(x), 6) for x in np.mean(X, axis=0)]

def _build_dict_account(grouped: pd.DataFrame, X_red: np.ndarray, contas: list, centroid: list) -> dict:
    d = {str(c): [round(float(x), 6) for x in vec] for c, vec in zip(contas, X_red)}
    d[OOV_TOKEN] = centroid
    d[AUTO_TOKEN] = centroid
    return d

def _build_meta(
    n_accounts: int, n_units: int, n_features: int, n_emb: int,
    contas: list, units: list, centroid_account: list, centroid_unit: list
) -> dict:
    return {
        "ik_embedding_dim": n_emb,
        "n_accounts": n_accounts,
        "n_units": n_units,
        "n_features": n_features,
        "accounts": contas,
        "units": units,
        "centroid_account": centroid_account,
        "centroid_unit": centroid_unit,
        "unit_dict_available": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "user": getpass.getuser(),
        "python_version": sys.version,
        "script_version": __version__,
    }


def main():
    print("Lendo painel de treino...")
    df = _load_panel()
    print(f"Total de linhas: {len(df)}")

    # Contas
    grouped_acc, counts_acc = _compute_entity_profiles(df, "conta")
    print(f"Contas elegíveis: {len(grouped_acc)}")
    if len(grouped_acc) == 0:
        raise RuntimeError("Nenhuma conta elegível para embeddings IK.")
    contas = list(grouped_acc.index)
    X_acc = grouped_acc.values
    print(f"Reduzindo contas para {IK_EMBEDDING_DIM} dimensões...")
    svd_acc, X_acc_red = _fit_svd(X_acc, IK_EMBEDDING_DIM, IK_RANDOM_STATE)
    centroid_acc = _compute_centroid(X_acc_red)
    dict_account = _build_dict_account(grouped_acc, X_acc_red, contas, centroid_acc)
    print(f"Salvando dicionário de contas em {DICT_ACCOUNT_IK_PATH}")
    DICT_ACCOUNT_IK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DICT_ACCOUNT_IK_PATH, "w", encoding="utf-8") as f:
        json.dump(dict_account, f, ensure_ascii=True, indent=2)

    # Unidades
    grouped_unit, counts_unit = _compute_entity_profiles(df, "unidade")
    print(f"Unidades elegíveis: {len(grouped_unit)}")
    if len(grouped_unit) == 0:
        print("AVISO: Nenhuma unidade elegível para embeddings IK. Dicionário vazio será salvo.")
        units = []
        X_unit_red = np.zeros((0, IK_EMBEDDING_DIM))
        centroid_unit = [0.0] * IK_EMBEDDING_DIM
        dict_unit = {OOV_TOKEN: centroid_unit, AUTO_TOKEN: centroid_unit}
    else:
        units = list(grouped_unit.index)
        X_unit = grouped_unit.values
        print(f"Reduzindo unidades para {IK_EMBEDDING_DIM} dimensões...")
        svd_unit, X_unit_red = _fit_svd(X_unit, IK_EMBEDDING_DIM, IK_RANDOM_STATE)
        centroid_unit = _compute_centroid(X_unit_red)
        dict_unit = {str(u): [round(float(x), 6) for x in vec] for u, vec in zip(units, X_unit_red)}
        dict_unit[OOV_TOKEN] = centroid_unit
        dict_unit[AUTO_TOKEN] = centroid_unit
    print(f"Salvando dicionário de unidades em {DICT_UNIT_IK_PATH}")
    DICT_UNIT_IK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DICT_UNIT_IK_PATH, "w", encoding="utf-8") as f:
        json.dump(dict_unit, f, ensure_ascii=True, indent=2)

    # Meta
    meta = _build_meta(
        len(contas), len(units), X_acc.shape[1], IK_EMBEDDING_DIM,
        contas, units, centroid_acc, centroid_unit
    )
    print(f"Salvando meta em {IK_META_PATH}")
    with open(IK_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=True, indent=2)
    print("Concluído.")

if __name__ == "__main__":
    main()
