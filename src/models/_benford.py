import json
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
import math
import os
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import chi2
from tqdm import tqdm

from config import BENFORD_CRITERIA, BENFORD_MIN_N, END_SCORE, END_TRAIN, START_SCORE, START_TRAIN
from helpers import get_general_logger, log_execution_event
from paths import (
    BENFORD_OUTPUT_CSV_PATH,
    BENFORD_OUTPUT_PARQUET_PATH,
    BENFORD_SCORE_JSON_PATH,
    BENFORD_RESULT_JSON_PATH,
    MODEL_ARTIFACTS_DIR,
    OUTPUT_DIR,
    RAW_LEDGER_PATH,
)

LEDGER_COLUMNS = ["emp", "no_conta", "data_lancto", "mont_mi"]
INSUFFICIENT_LABEL = "insuficiente"
# Versao do contrato do artefato de referencia (BENFORD_RESULT_JSON_PATH) exigida pelo score-only.
# 1: referencia so em START_TRAIN..END_TRAIN, envelope {score_only_schema_version, train_window, groups}
#    com freq_real por teste; versoes anteriores (JSON plano grupo -> teste, janela ate END_SCORE) exigem retreino.
SCORE_ONLY_SCHEMA_VERSION = 1

# (tipo_teste, primeiro valor do dominio, tamanho do dominio); graus de liberdade = tamanho - 1
TEST_SPECS: list[tuple[int, int, int]] = [
    (1, 1, 9),     # 1o digito: 1..9
    (2, 0, 10),    # 2o digito: 0..9
    (12, 10, 90),  # dois primeiros digitos: 10..99
]


def main(score_only: bool = False, train_only: bool = False, recalibrate: bool = False) -> None:
    """Lei de Benford de mont_mi por emp e no_conta_1d: referencia no treino, avaliacao no score.

    - Padrao: treina (estatisticas de referencia so em START_TRAIN..END_TRAIN, gravadas em
      BENFORD_RESULT_JSON_PATH) e em seguida pontua START_SCORE..END_SCORE contra essa referencia.
    - train_only: apenas o treino (grava o artefato de referencia).
    - score_only: le o artefato de referencia (RuntimeError se ausente ou de schema antigo) e pontua
      o periodo de score; nunca escreve em MODEL_ARTIFACTS_DIR.
    - recalibrate: no-op por paridade (Benford nao usa contamination; o limite sao as faixas de MAD de
      BENFORD_CRITERIA); nao le ledger nem artefatos.
    """
    if sum(bool(flag) for flag in (score_only, train_only, recalibrate)) > 1:
        raise ValueError("score_only, train_only e recalibrate sao mutuamente exclusivos")
    if recalibrate:
        _recalibrate_noop()
        return
    logger = get_general_logger(__file__)
    if score_only:
        reference = _load_reference()
        _require_ledger()
        print(f"Score (artefato: {BENFORD_RESULT_JSON_PATH}; treinado em {reference.get('created_at')})")
        _run_score(logger, reference)
        return
    _require_ledger()
    _run_train(logger)
    if train_only:
        print("Modo: train-only (score nao executado)")
        return
    _run_score(logger, _load_reference())


def _recalibrate_noop() -> None:
    """--recalibrate por paridade com os modelos com contamination: Benford nao usa contamination, entao so
    imprime a mensagem e registra o evento JSON; nao le paineis nem artefatos e nao grava nada."""
    now = datetime.now()
    message = "Benford nao usa contamination (limite: faixas de MAD por teste de BENFORD_CRITERIA (Nigrini) e amostra minima BENFORD_MIN_N); nada a fazer."
    log_execution_event(
        get_general_logger(__file__),
        executed_file=__file__,
        process_step="recalibrate - sem contamination (no-op)",
        start_time=now,
        end_time=now,
        result=message,
    )
    print(f"Modo: recalibrate. {message}")


def _require_ledger() -> None:
    if not RAW_LEDGER_PATH.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {RAW_LEDGER_PATH}")


def _log_step(logger, label: str, step_start: datetime, result: str) -> None:
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=label,
        start_time=step_start,
        end_time=datetime.now(),
        result=result,
    )


def _window_group_statistics(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]], int]:
    """Prepara o recorte (no_conta_1d, digitos) e calcula n, frequencias, chi2 e MAD por (emp, no_conta_1d).

    Devolve (keys_df, stats, registros_com_digito_valido). no_conta NA/vazio nao forma grupo.
    """
    no_conta_1d = df["no_conta"].astype("string").str.strip().str[0]
    df = df.loc[no_conta_1d.notna() & (no_conta_1d != "")].copy()
    df["no_conta_1d"] = no_conta_1d.loc[df.index].astype(str)
    df["emp"] = df["emp"].astype(str)
    df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")
    # Extracao exata (Decimal sobre repr do float), uma vez por valor distinto; -1 = invalido (0/NaN).
    digits = _extract_digits_vectorized(df["mont_mi"].to_numpy(dtype=np.float64))
    valid = digits["first_digit"] >= 0
    group_id = df.groupby(["emp", "no_conta_1d"], sort=True, observed=True).ngroup().to_numpy(dtype=np.int64)
    keys_df = (
        df[["emp", "no_conta_1d"]]
        .assign(_gid=group_id)
        .drop_duplicates("_gid")
        .sort_values("_gid")
        .drop(columns="_gid")
        .reset_index(drop=True)
    )
    stats = _compute_group_statistics(
        group_id=group_id,
        digits=digits,
        valid=valid,
        n_groups=int(len(keys_df)),
        expected_by_test=_expected_by_test(),
    )
    return keys_df, stats, int(valid.sum())


def _expected_by_test() -> dict[int, np.ndarray]:
    return {
        1: np.array([_benford_first_digit_expected()[d] for d in range(1, 10)], dtype=np.float64),
        2: np.array([_benford_second_digit_expected()[d] for d in range(0, 10)], dtype=np.float64),
        12: np.array([_benford_first_second_digits_expected()[d] for d in range(10, 100)], dtype=np.float64),
    }


def _run_train(logger) -> dict:
    """Estatisticas de referencia por (emp, no_conta_1d) somente em START_TRAIN..END_TRAIN."""
    total_steps = 3
    with tqdm(total=total_steps, desc="Pipeline Benford (treino)", unit="etapa") as pbar:
        step_start = datetime.now()
        train_df = _load_ledger_window(RAW_LEDGER_PATH, START_TRAIN, END_TRAIN)
        _log_step(logger, f"treino 1/{total_steps} - carregar e filtrar base", step_start, f"registros={len(train_df)}")
        pbar.update(1)
        print(f"Período de treino: {START_TRAIN} a {END_TRAIN}")
        print(f"Registros de treino: {len(train_df):,}")

        step_start = datetime.now()
        keys_df, stats, n_valid = _window_group_statistics(train_df)
        reference = _build_reference_payload(keys_df, stats, rows_total=int(len(train_df)), rows_valid=n_valid)
        insufficient = {
            str(tipo): int(sum(1 for g in reference["groups"].values() if g[str(tipo)]["mad_result"] == INSUFFICIENT_LABEL))
            for tipo, _, _ in TEST_SPECS
        }
        _log_step(
            logger,
            f"treino 2/{total_steps} - digitos, frequencias, chi2 e mad",
            step_start,
            f"registros_com_digito_valido={n_valid}; grupos={len(reference['groups'])}; grupos_insuficientes={insufficient}",
        )
        pbar.update(1)

        step_start = datetime.now()
        MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        BENFORD_RESULT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        # temporario + os.replace: falha no meio da escrita deixa a referencia anterior intacta (nunca JSON truncado)
        _write_json_atomic(BENFORD_RESULT_JSON_PATH, reference)
        print(f"JSON (referencia do treino): {BENFORD_RESULT_JSON_PATH}")
        _log_step(logger, f"treino 3/{total_steps} - gravar referencia json", step_start, f"grupos_json={len(reference['groups'])}")
        pbar.update(1)
    return reference


def _run_score(logger, reference: dict) -> None:
    """Aplica os testes a START_SCORE..END_SCORE e compara com a referencia do treino. So escreve em OUTPUT_DIR."""
    total_steps = 4
    ref_lookup = _reference_lookup(reference)
    with tqdm(total=total_steps, desc="Pipeline Benford (score)", unit="etapa") as pbar:
        step_start = datetime.now()
        score_df = _load_ledger_window(RAW_LEDGER_PATH, START_SCORE, END_SCORE)
        _log_step(logger, f"score 1/{total_steps} - carregar e filtrar base", step_start, f"registros={len(score_df)}")
        pbar.update(1)
        print(f"Período de score: {START_SCORE} a {END_SCORE}")
        print(f"Registros de score: {len(score_df):,}")

        step_start = datetime.now()
        keys_df, stats, n_valid = _window_group_statistics(score_df)
        result_df = _attach_reference_frequencies(_build_frequency_frame(keys_df, stats), ref_lookup)
        score_results = _build_score_results(keys_df, stats, ref_lookup, reference)
        without_ref = int(sum(1 for g in score_results["groups"].values() if not g["tem_referencia_treino"]))
        _log_step(
            logger,
            f"score 2/{total_steps} - digitos, frequencias, chi2, mad e comparacao com o treino",
            step_start,
            f"registros_com_digito_valido={n_valid}; grupos={len(score_results['groups'])}; grupos_sem_referencia={without_ref}",
        )
        pbar.update(1)

        step_start = datetime.now()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        BENFORD_OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        BENFORD_OUTPUT_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(BENFORD_OUTPUT_CSV_PATH, sep=";", encoding="utf-8", index=False)
        print(f"CSV: {BENFORD_OUTPUT_CSV_PATH}")
        pq.write_table(pa.Table.from_pandas(result_df, preserve_index=False), BENFORD_OUTPUT_PARQUET_PATH, compression="snappy")
        print(f"Parquet: {BENFORD_OUTPUT_PARQUET_PATH}")
        _log_step(logger, f"score 3/{total_steps} - gravar csv e parquet", step_start, f"parquet_registros={len(result_df)}")
        pbar.update(1)

        step_start = datetime.now()
        score_json_path = _score_json_path()
        with open(score_json_path, "w", encoding="utf-8") as f:
            json.dump(score_results, f, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"JSON (score vs treino): {score_json_path}")
        _log_step(logger, f"score 4/{total_steps} - gravar resultado json", step_start, f"grupos_json={len(score_results['groups'])}")
        pbar.update(1)

    print(f"\nConclusão: {len(score_df):,} registros de score processados; {len(result_df):,} linhas de frequência gravadas")


def _write_json_atomic(path: Path, obj: dict) -> None:
    """Grava o JSON em arquivo temporario no mesmo diretorio e troca com os.replace (o artefato nunca fica pela metade)."""
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _score_json_path() -> Path:
    """Resultado por grupo do score (OUTPUT_DIR, nunca em MODEL_ARTIFACTS_DIR)."""
    return BENFORD_SCORE_JSON_PATH


def _build_reference_payload(
    keys_df: pd.DataFrame,
    stats: dict[int, dict[str, np.ndarray]],
    *,
    rows_total: int,
    rows_valid: int,
) -> dict:
    """Artefato de referencia do treino: por grupo e teste, n, chi2, MAD, classificacao e freq_real."""
    base = _build_results_json(keys_df, stats)
    emps = keys_df["emp"].to_numpy()
    contas = keys_df["no_conta_1d"].to_numpy()
    groups: dict[str, dict] = {}
    for gidx, (group_key, blocks) in enumerate(base.items()):
        entry: dict = {"emp": str(emps[gidx]), "no_conta_1d": str(contas[gidx])}
        for tipo, _first_value, _size in TEST_SPECS:
            block = dict(blocks[tipo])
            block["freq_real"] = [float(v) for v in stats[tipo]["freq_real"][gidx]]
            entry[str(tipo)] = block
        groups[group_key] = entry
    return {
        "score_only_schema_version": SCORE_ONLY_SCHEMA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_window": {"start": str(START_TRAIN), "end": str(END_TRAIN)},
        "training_rows_total": int(rows_total),
        "training_rows_valid_digit": int(rows_valid),
        "benford_min_n": {str(k): int(v) for k, v in BENFORD_MIN_N.items()},
        "tests": {str(tipo): {"first_value": int(first), "size": int(size)} for tipo, first, size in TEST_SPECS},
        "groups": groups,
    }


def _load_reference() -> dict:
    """Le o artefato de referencia do treino; ausente, invalido ou de schema antigo -> RuntimeError (retreino)."""
    retrain = "Reexecute o treino: python src/models/_benford.py (ou --train-only)"
    path = BENFORD_RESULT_JSON_PATH
    if not path.exists():
        raise RuntimeError(f"Artefato de referencia do Benford nao encontrado: {path}. {retrain}")
    try:
        with open(path, "r", encoding="utf-8-sig") as fp:
            reference = json.load(fp)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Artefato {path} ilegivel ({exc}). {retrain}") from exc
    schema_version = 0
    if isinstance(reference, dict):
        try:
            schema_version = int(reference.get("score_only_schema_version", 0))
        except (TypeError, ValueError):
            schema_version = 0
    if schema_version < SCORE_ONLY_SCHEMA_VERSION or not isinstance(reference.get("groups"), dict):
        raise RuntimeError(
            f"Artefato {path} sem suporte a score-only nesta versao "
            f"(score_only_schema_version={schema_version}; exigido >= {SCORE_ONLY_SCHEMA_VERSION}). {retrain}"
        )
    for group_key, entry in reference["groups"].items():
        for tipo, _first_value, size in TEST_SPECS:
            block = entry.get(str(tipo)) if isinstance(entry, dict) else None
            if not isinstance(block, dict) or len(block.get("freq_real") or []) != size or "emp" not in entry or "no_conta_1d" not in entry:
                raise RuntimeError(f"Artefato {path} com grupo {group_key!r}/teste {tipo} incompleto. {retrain}")
    return reference


def _reference_lookup(reference: dict) -> dict[tuple[str, str], dict[int, dict]]:
    """(emp, no_conta_1d) -> {tipo: bloco do treino com freq_real em np.ndarray}."""
    lookup: dict[tuple[str, str], dict[int, dict]] = {}
    for entry in reference["groups"].values():
        blocks: dict[int, dict] = {}
        for tipo, _first_value, _size in TEST_SPECS:
            block = dict(entry[str(tipo)])
            block["freq_real"] = np.asarray(block["freq_real"], dtype=np.float64)
            blocks[tipo] = block
        lookup[(str(entry["emp"]), str(entry["no_conta_1d"]))] = blocks
    return lookup


def _attach_reference_frequencies(frame: pd.DataFrame, ref_lookup: dict[tuple[str, str], dict[int, dict]]) -> pd.DataFrame:
    """Acrescenta freq_treino e n_treino (referencia do treino) as colunas do contrato; sem referencia -> NaN e 0."""
    out = frame.copy()
    specs = {tipo: (first, size) for tipo, first, size in TEST_SPECS}
    freq_treino = np.full(len(out), np.nan, dtype=np.float64)
    n_treino = np.zeros(len(out), dtype=np.int64)
    if len(out) > 0:
        emps = out["emp"].astype(str).to_numpy()
        contas = out["no_conta_1d"].astype(str).to_numpy()
        tipos = out["tipo_teste"].to_numpy(dtype=np.int64)
        digitos = out["digito"].to_numpy(dtype=np.int64)
        for i in range(len(out)):
            ref = ref_lookup.get((emps[i], contas[i]))
            if ref is None:
                continue
            first, _size = specs[int(tipos[i])]
            block = ref[int(tipos[i])]
            n_treino[i] = int(block["n"])
            freq_treino[i] = float(block["freq_real"][int(digitos[i]) - first])
    out["freq_treino"] = freq_treino
    out["n_treino"] = n_treino
    return out


def _build_score_results(
    keys_df: pd.DataFrame,
    stats: dict[int, dict[str, np.ndarray]],
    ref_lookup: dict[tuple[str, str], dict[int, dict]],
    reference: dict,
) -> dict:
    """Conformidade no score (mesmos testes) e mudanca vs treino, por grupo e teste.

    Campos do score iguais aos do treino (n, df, calc_x2, x2_0.01, x2_0.05, mad, mad_result) mais:
    n_treino, mad_treino, mad_result_treino, delta_mad (mad - mad_treino) e mad_vs_treino
    (media de |freq_score - freq_treino|). Sem referencia ou sem digito valido -> None.
    """
    base = _build_results_json(keys_df, stats)
    emps = keys_df["emp"].to_numpy()
    contas = keys_df["no_conta_1d"].to_numpy()
    groups: dict[str, dict] = {}
    for gidx, (group_key, blocks) in enumerate(base.items()):
        emp, conta = str(emps[gidx]), str(contas[gidx])
        ref = ref_lookup.get((emp, conta))
        entry: dict = {"emp": emp, "no_conta_1d": conta, "tem_referencia_treino": ref is not None}
        for tipo, _first_value, _size in TEST_SPECS:
            block = dict(blocks[tipo])
            ref_block = None if ref is None else ref[tipo]
            n_score = int(block["n"])
            if ref_block is None:
                block.update({"n_treino": 0, "mad_treino": None, "mad_result_treino": None, "delta_mad": None, "mad_vs_treino": None})
            else:
                n_ref = int(ref_block["n"])
                mad_ref = float(ref_block["mad"])
                comparable = n_score > 0 and n_ref > 0
                mad_vs = float(np.mean(np.abs(stats[tipo]["freq_real"][gidx] - ref_block["freq_real"]))) if comparable else None
                block.update(
                    {
                        "n_treino": n_ref,
                        "mad_treino": mad_ref,
                        "mad_result_treino": ref_block["mad_result"],
                        "delta_mad": float(block["mad"]) - mad_ref if comparable else None,
                        "mad_vs_treino": mad_vs,
                    }
                )
            entry[str(tipo)] = block
        groups[group_key] = entry
    return {
        "score_window": {"start": str(START_SCORE), "end": str(END_SCORE)},
        "train_window": reference.get("train_window"),
        "reference_created_at": reference.get("created_at"),
        "reference_schema_version": reference.get("score_only_schema_version"),
        "groups": groups,
    }


def _load_ledger_window(parquet_path: Path, start: str, end: str) -> pd.DataFrame:
    """Le apenas as colunas usadas e filtra o periodo [start, end] em data_lancto.

    O filtro e empurrado ao leitor parquet quando a coluna e timestamp; em qualquer caso a mascara
    em pandas e reaplicada (datas invalidas viram NaT e saem).
    """
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    try:
        df = pd.read_parquet(
            parquet_path,
            engine="pyarrow",
            columns=LEDGER_COLUMNS,
            filters=[("data_lancto", ">=", start_dt), ("data_lancto", "<=", end_dt)],
        )
    except Exception:
        # data_lancto nao comparavel com timestamp no leitor (ex.: gravada como texto)
        df = pd.read_parquet(parquet_path, engine="pyarrow", columns=LEDGER_COLUMNS)
    df["data_lancto"] = pd.to_datetime(df["data_lancto"], errors="coerce")
    mask = (df["data_lancto"] >= start_dt) & (df["data_lancto"] <= end_dt)
    return df.loc[mask].reset_index(drop=True)


def _compute_group_statistics(
    *,
    group_id: np.ndarray,
    digits: dict[str, np.ndarray],
    valid: np.ndarray,
    n_groups: int,
    expected_by_test: dict[int, np.ndarray],
) -> dict[int, dict[str, np.ndarray]]:
    """Frequencias observadas, n, chi2 e MAD por grupo para cada tipo de teste (bincount)."""
    gid_valid = group_id[valid]
    n_valid = np.bincount(gid_valid, minlength=n_groups).astype(np.int64)
    columns = {1: "first_digit", 2: "second_digit", 12: "first_two_digits"}
    out: dict[int, dict[str, np.ndarray]] = {}
    for tipo, first_value, size in TEST_SPECS:
        digit_values = digits[columns[tipo]][valid]
        counts = np.bincount(gid_valid * size + (digit_values - first_value), minlength=n_groups * size)
        counts = counts.reshape(n_groups, size).astype(np.float64)
        # Denominador = contagem de valores com digito valido (zeros/NaN excluidos); n == 0 -> freq 0.
        denom = np.where(n_valid > 0, n_valid, 1).astype(np.float64)
        freq_real = counts / denom[:, None]
        expected = expected_by_test[tipo]
        diff = freq_real - expected[None, :]
        chi2_calc = np.sum((diff ** 2) / expected[None, :], axis=1) * n_valid.astype(np.float64)
        mad = np.mean(np.abs(diff), axis=1)
        dof = size - 1
        out[tipo] = {
            "n": n_valid,
            "freq_real": freq_real,
            "freq_esperada": expected,
            "digitos": np.arange(first_value, first_value + size, dtype=np.int64),
            "calc_x2": chi2_calc,
            "df": np.int64(dof),
            "x2_0.01": np.float64(chi2.ppf(0.99, dof)),  # significancia 1%, uma vez por teste
            "x2_0.05": np.float64(chi2.ppf(0.95, dof)),  # significancia 5%
            "mad": mad,
        }
    return out


def _build_frequency_frame(keys_df: pd.DataFrame, stats: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Tabela (emp, no_conta_1d, tipo_teste, digito, freq_real, freq_esperada, n), grupo a grupo, testes 1, 2, 12."""
    n_groups = int(len(keys_df))
    if n_groups == 0:
        return pd.DataFrame(columns=["emp", "no_conta_1d", "tipo_teste", "digito", "freq_real", "freq_esperada", "n"])
    frames: list[pd.DataFrame] = []
    for rank, (tipo, _first_value, size) in enumerate(TEST_SPECS):
        block = stats[tipo]
        group_idx = np.repeat(np.arange(n_groups, dtype=np.int64), size)
        frames.append(
            pd.DataFrame(
                {
                    "emp": keys_df["emp"].to_numpy()[group_idx],
                    "no_conta_1d": keys_df["no_conta_1d"].to_numpy()[group_idx],
                    "tipo_teste": np.full(n_groups * size, tipo, dtype=np.int64),
                    "digito": np.tile(block["digitos"], n_groups),
                    "freq_real": block["freq_real"].reshape(-1),
                    "freq_esperada": np.tile(block["freq_esperada"], n_groups),
                    "n": block["n"][group_idx],
                    "_order": group_idx * len(TEST_SPECS) + rank,
                }
            )
        )
    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)
    return result


def _build_results_json(keys_df: pd.DataFrame, stats: dict[int, dict[str, np.ndarray]]) -> dict[str, dict[int, dict]]:
    results: dict[str, dict[int, dict]] = {}
    emps = keys_df["emp"].to_numpy()
    contas = keys_df["no_conta_1d"].to_numpy()
    for gidx in range(int(len(keys_df))):
        group_key = f"{emps[gidx]}_{contas[gidx]}"
        results[group_key] = {}
        for tipo, _first_value, _size in TEST_SPECS:
            block = stats[tipo]
            n = int(block["n"][gidx])
            mad = float(block["mad"][gidx])
            results[group_key][tipo] = {
                "tipo_teste": tipo,
                "n": n,
                "df": int(block["df"]),
                "calc_x2": float(block["calc_x2"][gidx]),
                "x2_0.01": float(block["x2_0.01"]),
                "x2_0.05": float(block["x2_0.05"]),
                "mad": mad,
                "mad_result": _evaluate_mad(mad, tipo, n=n),
            }
    return results


def _benford_first_digit_expected() -> dict[int, float]:
    """Frequência esperada pela Lei de Benford para o primeiro dígito (1-9)."""
    return {d: float(np.log10(1 + 1/d)) for d in range(1, 10)}


def _benford_second_digit_expected() -> dict[int, float]:
    """Frequência esperada pela Lei de Benford para o segundo dígito (0-9).

    Valor exato: P(2o = d) = soma_{k=1..9} log10(1 + 1/(10k + d)), a marginal da distribuição
    conjunta dos dois primeiros dígitos (não é aproximação).
    """
    result = {}
    for d in range(0, 10):
        freq = 0.0
        for k in range(1, 10):
            freq += np.log10(1 + 1 / (10 * k + d))
        result[d] = freq
    return result


def _benford_first_second_digits_expected() -> dict[int, float]:
    """Frequência esperada pela Lei de Benford para dois primeiros dígitos (10-99)."""
    result = {}
    for dd in range(10, 100):
        result[dd] = float(np.log10(1 + 1 / dd))
    return result


def _significant_digits(value) -> tuple[int, int, int] | None:
    """(1o digito, 2o digito, dois primeiros digitos) exatos de |value| via Decimal(repr(float)).

    Decimal descarta zeros a esquerda (0.47 -> digitos (4, 7)); um unico digito significativo
    (10.0, 1e16, 0.001) recebe segundo digito 0. Zero, NaN, inf e nulos devolvem None.
    """
    if value is None:
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(as_float) or as_float == 0.0:
        return None
    try:
        digits = Decimal(repr(abs(as_float))).as_tuple().digits
    except InvalidOperation:
        return None
    if not digits:
        return None
    first = int(digits[0])
    second = int(digits[1]) if len(digits) >= 2 else 0
    if first == 0:
        return None
    return first, second, first * 10 + second


def _extract_digits_vectorized(values: np.ndarray) -> dict[str, np.ndarray]:
    """Digitos significativos para um vetor float64, calculados uma vez por valor distinto.

    Devolve arrays int64 alinhados a `values` (-1 onde o valor e invalido: 0, NaN, inf).
    Mesmo resultado de _significant_digits elemento a elemento.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        empty = np.empty((0,), dtype=np.int64)
        return {"first_digit": empty, "second_digit": empty.copy(), "first_two_digits": empty.copy()}
    uniq, inverse = np.unique(arr, return_inverse=True)
    first_u = np.full(uniq.shape, -1, dtype=np.int64)
    second_u = np.full(uniq.shape, -1, dtype=np.int64)
    both_u = np.full(uniq.shape, -1, dtype=np.int64)
    for idx, value in enumerate(uniq.tolist()):
        digits = _significant_digits(value)
        if digits is None:
            continue
        first_u[idx], second_u[idx], both_u[idx] = digits
    inverse = inverse.reshape(-1)
    return {
        "first_digit": first_u[inverse],
        "second_digit": second_u[inverse],
        "first_two_digits": both_u[inverse],
    }


def _evaluate_mad(mad_value: float, tipo_teste: int, n: int | None = None) -> str:
    """Avalia o MAD de acordo com os critérios de Nigrini em config.py.

    A lógica trata cada intervalo como:
    - Se não há 'min': 0.000 <= MAD <= max
    - Se há 'min': min < MAD <= max
    - Acima de tudo = "Atípico"
    - Se n for informado e n < BENFORD_MIN_N[tipo_teste]: "insuficiente" (amostra pequena demais
      para o teste ter significado; MAD continua calculado e gravado).
    """
    if n is not None and int(n) < int(BENFORD_MIN_N[f"tipo_teste_{tipo_teste}"]):
        return INSUFFICIENT_LABEL
    if not math.isfinite(float(mad_value)):
        return INSUFFICIENT_LABEL

    criterios = BENFORD_CRITERIA[f"tipo_teste_{tipo_teste}"]

    for criteria in criterios:
        min_val = criteria.get("min", 0.0)
        max_val = criteria.get("max", float('inf'))

        # Se não há 'min' no dicionário, significa que é inclusive desde 0
        if "min" not in criteria:
            # 0.000 <= MAD <= max
            if mad_value <= max_val:
                return criteria["resultado"]
        else:
            # min < MAD <= max
            if min_val < mad_value <= max_val:
                return criteria["resultado"]

    # Se MAD estiver acima de tudo (Atípico)
    return "Atípico"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Benford: referencia no treino (START_TRAIN..END_TRAIN) + score (START_SCORE..END_SCORE) contra ela (padrao)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true", help="Pontua o periodo de score com a referencia existente em model_artifacts/, sem treinar.")
    mode.add_argument("--train-only", action="store_true", help="Apenas grava a referencia do treino em model_artifacts/, sem pontuar.")
    mode.add_argument(
        "--recalibrate",
        action="store_true",
        help="No-op por paridade com os modelos com contamination: Benford nao usa contamination (limite = faixas de MAD); nao le ledger nem artefatos.",
    )
    args = parser.parse_args()
    main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)
