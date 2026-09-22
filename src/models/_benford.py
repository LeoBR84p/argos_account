import json
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
import math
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

from config import BENFORD_CRITERIA, BENFORD_MIN_N, END_SCORE, START_TRAIN
from helpers import get_general_logger, log_execution_event
from paths import (
    BENFORD_OUTPUT_CSV_PATH,
    BENFORD_OUTPUT_PARQUET_PATH,
    BENFORD_RESULT_JSON_PATH,
    MODEL_ARTIFACTS_DIR,
    OUTPUT_DIR,
    RAW_LEDGER_PATH,
)

LEDGER_COLUMNS = ["emp", "no_conta", "data_lancto", "mont_mi"]
INSUFFICIENT_LABEL = "insuficiente"

# (tipo_teste, primeiro digito do dominio, tamanho do dominio, graus de liberdade)
TEST_SPECS: list[tuple[int, int, int]] = [
    (1, 1, 9),     # 1o digito: 1..9
    (2, 0, 10),    # 2o digito: 0..9
    (12, 10, 90),  # dois primeiros digitos: 10..99
]


def main() -> None:
    """Calcula Lei de Benford para mont_mi por emp e no_conta_1d no período START_TRAIN a END_SCORE."""
    logger = get_general_logger(__file__)
    total_steps = 6
    parquet_path = RAW_LEDGER_PATH
    if not parquet_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {parquet_path}")

    with tqdm(total=total_steps, desc="Pipeline Benford", unit="etapa") as pbar:
        step_start = datetime.now()
        train_df = _load_ledger_window(parquet_path, START_TRAIN, END_SCORE)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"1/{total_steps} - carregar e filtrar base",
            start_time=step_start,
            end_time=step_end,
            result=f"registros={len(train_df)}",
        )
        pbar.update(1)

        print(f"Período: {START_TRAIN} a {END_SCORE}")
        print(f"Registros carregados: {len(train_df):,}")

        step_start = datetime.now()
        # no_conta NA/vazio nao forma grupo (excluido em vez de virar "nan"/"<NA>").
        no_conta_1d = train_df["no_conta"].astype("string").str.strip().str[0]
        train_df = train_df.loc[no_conta_1d.notna() & (no_conta_1d != "")].copy()
        train_df["no_conta_1d"] = no_conta_1d.loc[train_df.index].astype(str)
        train_df["emp"] = train_df["emp"].astype(str)
        train_df["mont_mi"] = pd.to_numeric(train_df["mont_mi"], errors="coerce")
        # Extracao exata (Decimal sobre repr do float), uma vez por valor distinto; -1 = invalido (0/NaN).
        digits = _extract_digits_vectorized(train_df["mont_mi"].to_numpy(dtype=np.float64))
        valid = digits["first_digit"] >= 0
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"2/{total_steps} - preparar dados e extrair digitos",
            start_time=step_start,
            end_time=step_end,
            result=f"registros={len(train_df)}; registros_com_digito_valido={int(valid.sum())}",
        )
        pbar.update(1)

        expected_by_test = {
            1: np.array([_benford_first_digit_expected()[d] for d in range(1, 10)], dtype=np.float64),
            2: np.array([_benford_second_digit_expected()[d] for d in range(0, 10)], dtype=np.float64),
            12: np.array([_benford_first_second_digits_expected()[d] for d in range(10, 100)], dtype=np.float64),
        }

        # Um unico laco (vetorizado por bincount): frequencias, n, chi2 e MAD por grupo e teste.
        step_start = datetime.now()
        print("Calculando frequências, chi-quadrado e MAD por grupo e tipo de teste...")
        group_id = train_df.groupby(["emp", "no_conta_1d"], sort=True, observed=True).ngroup().to_numpy(dtype=np.int64)
        keys_df = (
            train_df[["emp", "no_conta_1d"]]
            .assign(_gid=group_id)
            .drop_duplicates("_gid")
            .sort_values("_gid")
            .reset_index(drop=True)
        )
        n_groups = int(len(keys_df))
        stats = _compute_group_statistics(
            group_id=group_id,
            digits=digits,
            valid=valid,
            n_groups=n_groups,
            expected_by_test=expected_by_test,
        )
        result_df = _build_frequency_frame(keys_df, stats)
        benford_results = _build_results_json(keys_df, stats)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"3/{total_steps} - calcular frequencias",
            start_time=step_start,
            end_time=step_end,
            result=f"linhas_resultado={len(result_df)}",
        )
        pbar.update(1)

        step_start = datetime.now()
        insufficient = {
            tipo: int(sum(1 for g in benford_results.values() if g[tipo]["mad_result"] == INSUFFICIENT_LABEL))
            for tipo, _, _ in TEST_SPECS
        }
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"4/{total_steps} - calcular chi2 e mad",
            start_time=step_start,
            end_time=step_end,
            result=f"grupos_avaliados={len(benford_results)}; grupos_insuficientes={insufficient}",
        )
        pbar.update(1)

        # Criar pastas de output se não existirem (JSON vai para MODEL_ARTIFACTS_DIR)
        print("Salvando resultados...")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        step_start = datetime.now()
        print("CSV")
        csv_path = BENFORD_OUTPUT_CSV_PATH
        result_df.to_csv(
            csv_path,
            sep=";",
            encoding="utf-8",
            index=False,
        )
        print(f"CSV: {csv_path}")

        print("Parquet")
        out_parquet_path = BENFORD_OUTPUT_PARQUET_PATH
        table = pa.Table.from_pandas(result_df, preserve_index=False)
        pq.write_table(table, out_parquet_path, compression="snappy")
        print(f"Parquet: {out_parquet_path}")
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"5/{total_steps} - gravar csv e parquet",
            start_time=step_start,
            end_time=step_end,
            result=f"parquet_registros={len(result_df)}",
        )
        pbar.update(1)

        step_start = datetime.now()
        print("JSON")
        json_path = BENFORD_RESULT_JSON_PATH
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(benford_results, f, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"JSON: {json_path}")
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"6/{total_steps} - gravar resultado json",
            start_time=step_start,
            end_time=step_end,
            result=f"grupos_json={len(benford_results)}",
        )
        pbar.update(1)

    print(f"\nConclusão: {len(result_df):,} registros processados")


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

    Aproximação com soma sobre todos os primeiros dígitos possíveis.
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


def _get_first_digit(value: float) -> int | None:
    """Extrai o primeiro dígito significativo de um número (exato, via Decimal)."""
    digits = _significant_digits(value)
    return None if digits is None else digits[0]


def _get_second_digit(value: float) -> int | None:
    """Extrai o segundo dígito significativo de um número (0 quando so ha um digito)."""
    digits = _significant_digits(value)
    return None if digits is None else digits[1]


def _get_first_two_digits(value: float) -> int | None:
    """Extrai os dois primeiros dígitos significativos de um número (10..99)."""
    digits = _significant_digits(value)
    return None if digits is None else digits[2]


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
    main()
