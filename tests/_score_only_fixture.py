"""Fixture sintetica para testes de ida e volta treino -> score-only dos modelos.

Cria um runtime root isolado (usado via CONTABIL_RUNTIME_ROOT) contendo:
- input/processed/painel_train.parquet, painel_test.parquet, painel_score.parquet
- input/processed/painel_score_context.parquet (contrato C2: ultimas TCN_CONTEXT_ROWS linhas por grupo TCN
  antes do score, SCORE_COLS, na ordem do TCN)
- model_artifacts/dict_iqr.json, ruler.json, dict_account_ik.json, dict_unit_ik.json e os dicts IK so do
  painel_train (dict_account_ik_train.json, dict_unit_ik_train.json; contrato C1)

Os esquemas seguem features.py (TRAIN_COLS/SCORE_COLS), features._save_iqr_dictionary
e train_embedding_ik._save_dict. Nenhum dado real e necessario.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PYTHON = sys.executable

EMBEDDING_DIM = 10
# features.TCN_CONTEXT_ROWS (sequence_length - 1 do TCN).
TCN_CONTEXT_ROWS = 23
TCN_GROUP_KEYS = ["emp", "no_conta_5d", "area_depto"]
IQR_MULTIPLIER = 3.0
ACCOUNTS = ["11001", "21002", "31003", "41004", "51005", "61006"]
AREAS = ["ADM", "FIN"]
EMPS = ["E1", "E2"]

TRAIN_COLS = [
    "id", "emp", "data_lancto", "no_doc", "no_conta_5d",
    "mont_mi", "mont_mi_z", "mont_mi_w", "mont_mi_wz", "tipo_doc", "tipo_doc_hot", "conta_contr_5d", "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]
SCORE_COLS = [
    "id", "emp", "data_lancto", "no_doc", "no_conta_5d",
    "mont_mi", "mont_mi_z", "tipo_doc", "tipo_doc_hot",
    "conta_contr_5d", "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]


def _base_frame(n: int, start: str, end: str, id_offset: int, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, size=n), unit="s").normalize()
    conta = rng.choice(ACCOUNTS, size=n)
    area = rng.choice(AREAS + [""], size=n, p=[0.48, 0.48, 0.04])
    emp = rng.choice(EMPS, size=n)
    sign = np.where(rng.random(n) < 0.8, 1.0, -1.0)
    mont = sign * np.exp(rng.normal(loc=6.0, scale=1.2, size=n))
    outliers = rng.random(n) < 0.01
    mont = np.where(outliers, mont * 50.0, mont)
    df = pd.DataFrame(
        {
            "id": [str(id_offset + i) for i in range(n)],
            "emp": emp,
            "data_lancto": dates,
            "no_doc": [f"D{id_offset + i:08d}" for i in range(n)],
            "no_conta_5d": conta,
            "mont_mi": np.round(mont, 2),
            "tipo_doc": rng.choice(["AA", "SA", "KR", "00"], size=n),
            "conta_contr_5d": rng.choice(ACCOUNTS, size=n),
            "area_depto": area,
        }
    )
    df["tipo_doc_hot"] = df["tipo_doc"].isin(["00", "SA"]).astype("int64")
    doy = df["data_lancto"].dt.dayofyear.to_numpy(dtype=np.float64)
    df["sin_data"] = np.sin(2 * np.pi * doy / 365.0)
    df["cos_data"] = np.cos(2 * np.pi * doy / 365.0)
    df = df.sort_values(["area_depto", "no_conta_5d", "data_lancto", "no_doc"], kind="stable")
    grp = df.groupby(["area_depto", "no_conta_5d"], sort=False)
    prev = grp["data_lancto"].shift(1)
    df["dias_ultimo"] = (df["data_lancto"] - prev).dt.days.astype("Int64")
    df["e_primeiro"] = prev.isna().astype("int64")
    df["log1p_var_median_3m"] = np.log1p(np.abs(rng.normal(loc=0.0, scale=0.5, size=n)))
    df["no_conta_5d"] = df["no_conta_5d"].astype("category")
    return df.sort_values("id", kind="stable").reset_index(drop=True)


def _winsorize(series: pd.Series) -> pd.Series:
    lo, hi = series.quantile(0.01), series.quantile(0.99)
    return series.clip(lower=lo, upper=hi)


def _iqr_stats(ref: pd.DataFrame, keys: list[str]) -> list[dict]:
    rows = []
    for key_vals, s in ref.groupby(keys, observed=True)["mont_mi_w"]:
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        entry = dict(zip(keys, [str(v) for v in (key_vals if isinstance(key_vals, tuple) else (key_vals,))]))
        entry.update(
            {
                "n": int(s.size),
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": q1 - IQR_MULTIPLIER * iqr,
                "upper_bound": q3 + IQR_MULTIPLIER * iqr,
                "avg": float(s.mean()),
                "median": float(s.median()),
            }
        )
        rows.append(entry)
    return rows


def _write_dict_iqr(path: Path, train: pd.DataFrame) -> None:
    ref = train[["no_conta_5d", "area_depto", "mont_mi"]].rename(columns={"mont_mi": "mont_mi_w"}).copy()
    ref["no_conta_5d"] = ref["no_conta_5d"].astype(str)
    ref["no_conta_1d"] = ref["no_conta_5d"].str[0]
    ref["area_depto"] = ref["area_depto"].astype(str).str.strip().replace({"": "AUTO"})
    ref["sign"] = np.where(ref["mont_mi_w"] >= 0, "positive", "negative")
    payload = {
        "feature": "mont_mi",
        "period": {"start_train": "2024-01-01", "end_train": "2025-12-31"},
        "iqr_multiplier": IQR_MULTIPLIER,
        "rows": _iqr_stats(ref, ["no_conta_5d", "area_depto", "sign"]),
        "rows_no_conta_1d": _iqr_stats(ref, ["no_conta_1d", "sign"]),
    }
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _write_ik_dict(path: Path, tokens: list[str], rng: np.random.Generator) -> None:
    vectors = {tok: [round(float(x), 6) for x in rng.normal(size=EMBEDDING_DIM)] for tok in tokens}
    centroid = [round(float(x), 6) for x in np.mean(np.array(list(vectors.values())), axis=0)]
    vectors["OOV"] = centroid
    vectors["AUTO"] = centroid if "AUTO" not in vectors else vectors["AUTO"]
    payload = {
        "embedding_dim": EMBEDDING_DIM,
        "embedding_type": "isolation_kernel",
        "category_to_vector": vectors,
        "ik_meta": {"n_estimators": 200, "psi_config": 4, "psi_effective": 4, "svd_components": EMBEDDING_DIM, "n_train_entities": len(tokens)},
    }
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _score_context(history: pd.DataFrame, score: pd.DataFrame) -> pd.DataFrame:
    """Contexto do TCN como features.build_score_context: grupos do score, ultimas linhas antes do score, ordem do TCN."""
    keys = lambda f: f[TCN_GROUP_KEYS].astype(str).apply(tuple, axis=1)
    hist = history.copy()
    hist["_k"] = keys(hist)
    hist["_id"] = hist["id"].astype(str)
    hist = hist[hist["_k"].isin(set(keys(score)))]
    hist = hist.sort_values(["_k", "data_lancto", "_id"], kind="mergesort")
    return hist.groupby("_k", sort=False).tail(TCN_CONTEXT_ROWS)[SCORE_COLS].reset_index(drop=True)


def build_runtime_root(root: Path, *, n_train: int = 12_000, n_test: int = 3_000, n_score: int = 2_000, seed: int = 67) -> Path:
    """Cria a arvore de runtime sintetica em `root` e devolve `root`."""
    rng = np.random.default_rng(seed)
    processed = root / "input" / "processed"
    artifacts = root / "model_artifacts"
    for d in (processed, artifacts, root / "output", root / "log"):
        d.mkdir(parents=True, exist_ok=True)

    train = _base_frame(n_train, "2024-01-01", "2025-12-31", 1, rng)
    test = _base_frame(n_test, "2024-01-01", "2025-12-31", 1_000_000, rng)
    score = _base_frame(n_score, "2026-04-01", "2026-04-30", 2_000_000, rng)

    for df in (train, test):
        df["mont_mi_w"] = _winsorize(df["mont_mi"])
    mean = float(train["mont_mi_w"].mean())
    std = float(train["mont_mi_w"].std(ddof=0)) or 1.0
    # mesma regua (media/desvio do valor winsorizado) e mesma coluna bruta mont_mi_z em treino, teste e score
    for df in (train, test):
        df["mont_mi_wz"] = (df["mont_mi_w"] - mean) / std
    for df in (train, test, score):
        df["mont_mi_z"] = (df["mont_mi"] - mean) / std

    train[TRAIN_COLS].to_parquet(processed / "painel_train.parquet", index=False)
    test[TRAIN_COLS].to_parquet(processed / "painel_test.parquet", index=False)
    score[SCORE_COLS].to_parquet(processed / "painel_score.parquet", index=False)
    _score_context(pd.concat([train, test], ignore_index=True), score).to_parquet(
        processed / "painel_score_context.parquet", index=False
    )

    (artifacts / "ruler.json").write_text(json.dumps({"feature": "mont_mi_w", "mean": mean, "std": std}, indent=2), encoding="utf-8")
    _write_dict_iqr(artifacts / "dict_iqr.json", train)
    _write_ik_dict(artifacts / "dict_account_ik.json", ACCOUNTS, rng)
    _write_ik_dict(artifacts / "dict_unit_ik.json", AREAS + ["AUTO"], rng)
    _write_ik_dict(artifacts / "dict_account_ik_train.json", ACCOUNTS, rng)
    _write_ik_dict(artifacts / "dict_unit_ik_train.json", AREAS + ["AUTO"], rng)
    return root


def run_model_script(root: Path, script_rel_path: str, *extra_args: str, timeout_sec: int = 900) -> subprocess.CompletedProcess:
    """Executa `python <script> [args]` com CONTABIL_RUNTIME_ROOT=root; levanta em falha."""
    env = dict(os.environ)
    env["CONTABIL_RUNTIME_ROOT"] = str(root)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "2")
    proc = subprocess.run(
        [PYTHON, str(ROOT / script_rel_path), *extra_args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{script_rel_path} {' '.join(extra_args)} falhou (rc={proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout[-4000:]}\n--- stderr ---\n{proc.stderr[-6000:]}"
        )
    return proc


def read_output(root: Path, model_name: str) -> pd.DataFrame:
    df = pd.read_parquet(root / "output" / f"{model_name}.parquet")
    return df.sort_values("id", kind="stable").reset_index(drop=True)
