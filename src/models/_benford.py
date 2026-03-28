import json
from datetime import datetime
from pathlib import Path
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

from config import BENFORD_CRITERIA, END_SCORE, START_TRAIN
from helpers import get_general_logger, log_execution_event
from paths import (
    BENFORD_OUTPUT_CSV_PATH,
    BENFORD_OUTPUT_PARQUET_PATH,
    BENFORD_RESULT_JSON_PATH,
    MODELS_DIR,
    OUTPUT_DIR,
    RAW_LEDGER_PATH,
)


def main() -> None:
    """Calcula Lei de Benford para mont_mi por emp e no_conta_1d no período START_TRAIN a END_SCORE."""
    logger = get_general_logger(__file__)
    total_steps = 6
    parquet_path = RAW_LEDGER_PATH
    if not parquet_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {parquet_path}")

    with tqdm(total=total_steps, desc="Pipeline Benford", unit="etapa") as pbar:
        step_start = datetime.now()
        df = pd.read_parquet(parquet_path, engine="pyarrow")
        df["data_lancto"] = pd.to_datetime(df["data_lancto"], errors="coerce")
        start_dt = pd.to_datetime(START_TRAIN)
        end_dt = pd.to_datetime(END_SCORE)
        mask = (df["data_lancto"] >= start_dt) & (df["data_lancto"] <= end_dt)
        train_df = df.loc[mask].copy()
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
        train_df["no_conta_1d"] = train_df["no_conta"].astype(str).str[0]
        train_df["mont_mi"] = pd.to_numeric(train_df["mont_mi"], errors="coerce")
        train_df = train_df.dropna(subset=["mont_mi"])
        train_df["first_digit"] = train_df["mont_mi"].apply(_get_first_digit)
        train_df["second_digit"] = train_df["mont_mi"].apply(_get_second_digit)
        train_df["first_two_digits"] = train_df["mont_mi"].apply(_get_first_two_digits)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"2/{total_steps} - preparar dados e extrair digitos",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_validos={len(train_df)}",
        )
        pbar.update(1)

        expected_first = _benford_first_digit_expected()
        expected_second = _benford_second_digit_expected()
        expected_first_two = _benford_first_second_digits_expected()
        grupos = train_df.groupby(["emp", "no_conta_1d"], dropna=False, observed=False)

        results = []
        step_start = datetime.now()
        print("Primeira passagem: Calculando frequências por tipo de teste...")
        for (emp, no_conta_1d), grp in grupos:
            grp_n = len(grp)

            # Tipo teste 1: primeiro dígito
            first_digit_counts = grp["first_digit"].value_counts(dropna=True)
            for digito in range(1, 10):
                freq_real = float(first_digit_counts.get(digito, 0)) / grp_n
                freq_esperada = expected_first.get(digito, 0.0)
                results.append({
                    "emp": emp,
                    "no_conta_1d": no_conta_1d,
                    "tipo_teste": 1,
                    "digito": digito,
                    "freq_real": freq_real,
                    "freq_esperada": freq_esperada,
                })

            # Tipo teste 2: segundo dígito
            second_digit_counts = grp["second_digit"].value_counts(dropna=True)
            for digito in range(0, 10):
                freq_real = float(second_digit_counts.get(digito, 0)) / grp_n
                freq_esperada = expected_second.get(digito, 0.0)
                results.append({
                    "emp": emp,
                    "no_conta_1d": no_conta_1d,
                    "tipo_teste": 2,
                    "digito": digito,
                    "freq_real": freq_real,
                    "freq_esperada": freq_esperada,
                })

            # Tipo teste 12: primeiro e segundo dígitos juntos
            first_two_digit_counts = grp["first_two_digits"].value_counts(dropna=True)
            for digito in range(10, 100):
                freq_real = float(first_two_digit_counts.get(digito, 0)) / grp_n
                freq_esperada = expected_first_two.get(digito, 0.0)
                results.append({
                    "emp": emp,
                    "no_conta_1d": no_conta_1d,
                    "tipo_teste": 12,
                    "digito": digito,
                    "freq_real": freq_real,
                    "freq_esperada": freq_esperada,
                })

        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"3/{total_steps} - calcular frequencias",
            start_time=step_start,
            end_time=step_end,
            result=f"linhas_resultado={len(results)}",
        )
        pbar.update(1)

        # Construir dataframe resultado
        print(f"Construindo DataFrame com {len(results):,} registros...")
        result_df = pd.DataFrame(results)
    
        # Calcular qui-quadrado e MAD para cada tipo de teste e grupo
        print("Segunda passagem: Calculando chi-quadrado e MAD...")
        benford_results = {}
        step_start = datetime.now()
        for (emp, no_conta_1d), grp in train_df.groupby(["emp", "no_conta_1d"], dropna=False, observed=False):
            grp_n = len(grp)
            group_key = f"{emp}_{no_conta_1d}"
            benford_results[group_key] = {}
        
            # Tipo teste 1: primeiro dígito
            first_digit_counts = grp["first_digit"].value_counts(dropna=True)
            freq_real_1 = np.array([float(first_digit_counts.get(d, 0)) / grp_n for d in range(1, 10)])
            freq_esperada_1 = np.array([expected_first.get(d, 0.0) for d in range(1, 10)])
        
            chi2_calc_1 = np.sum(((freq_real_1 - freq_esperada_1) ** 2) / freq_esperada_1) * grp_n
            df_1 = 9 - 1  # 9 dígitos - 1 restrição
            chi2_crit_001_1 = chi2.ppf(0.99, df_1)  # significância 1%
            chi2_crit_005_1 = chi2.ppf(0.95, df_1)  # significância 5%
            mad_1 = np.mean(np.abs(freq_real_1 - freq_esperada_1))
        
            mad_result_1 = _evaluate_mad(float(mad_1), 1)
        
            benford_results[group_key][1] = {
                "tipo_teste": 1,
                "df": int(df_1),
                "calc_x2": float(chi2_calc_1),
                "x2_0.01": float(chi2_crit_001_1),
                "x2_0.05": float(chi2_crit_005_1),
                "mad": float(mad_1),
                "mad_result": mad_result_1
            }
        
            # Tipo teste 2: segundo dígito
            second_digit_counts = grp["second_digit"].value_counts(dropna=True)
            freq_real_2 = np.array([float(second_digit_counts.get(d, 0)) / grp_n for d in range(0, 10)])
            freq_esperada_2 = np.array([expected_second.get(d, 0.0) for d in range(0, 10)])
        
            chi2_calc_2 = np.sum(((freq_real_2 - freq_esperada_2) ** 2) / freq_esperada_2) * grp_n
            df_2 = 10 - 1  # 10 dígitos - 1 restrição
            chi2_crit_001_2 = chi2.ppf(0.99, df_2)
            chi2_crit_005_2 = chi2.ppf(0.95, df_2)
            mad_2 = np.mean(np.abs(freq_real_2 - freq_esperada_2))
        
            mad_result_2 = _evaluate_mad(float(mad_2), 2)
        
            benford_results[group_key][2] = {
                "tipo_teste": 2,
                "df": int(df_2),
                "calc_x2": float(chi2_calc_2),
                "x2_0.01": float(chi2_crit_001_2),
                "x2_0.05": float(chi2_crit_005_2),
                "mad": float(mad_2),
                "mad_result": mad_result_2
            }
        
            # Tipo teste 12: primeiro e segundo dígitos juntos
            first_two_digit_counts = grp["first_two_digits"].value_counts(dropna=True)
            freq_real_12 = np.array([float(first_two_digit_counts.get(d, 0)) / grp_n for d in range(10, 100)])
            freq_esperada_12 = np.array([expected_first_two.get(d, 0.0) for d in range(10, 100)])
        
            chi2_calc_12 = np.sum(((freq_real_12 - freq_esperada_12) ** 2) / freq_esperada_12) * grp_n
            df_12 = 90 - 1  # 90 combinações - 1 restrição
            chi2_crit_001_12 = chi2.ppf(0.99, df_12)
            chi2_crit_005_12 = chi2.ppf(0.95, df_12)
            mad_12 = np.mean(np.abs(freq_real_12 - freq_esperada_12))
        
            mad_result_12 = _evaluate_mad(float(mad_12), 12)
        
            benford_results[group_key][12] = {
                "tipo_teste": 12,
                "df": int(df_12),
                "calc_x2": float(chi2_calc_12),
                "x2_0.01": float(chi2_crit_001_12),
                "x2_0.05": float(chi2_crit_005_12),
                "mad": float(mad_12),
                "mad_result": mad_result_12
            }
    
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"4/{total_steps} - calcular chi2 e mad",
            start_time=step_start,
            end_time=step_end,
            result=f"grupos_avaliados={len(benford_results)}",
        )
        pbar.update(1)

        # Criar pasta de output se não existir
        print("Salvando resultados...")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        step_start = datetime.now()
        # Salvar CSV
        print("CSV")
        csv_path = BENFORD_OUTPUT_CSV_PATH
        result_df.to_csv(
            csv_path,
            sep=";",
            encoding="utf-8",
            index=False,
        )
        print(f"CSV: {csv_path}")

        # Salvar Parquet
        print("Parquet")
        parquet_path = BENFORD_OUTPUT_PARQUET_PATH
        table = pa.Table.from_pandas(result_df, preserve_index=False)
        pq.write_table(table, parquet_path, compression="snappy")
        print(f"Parquet: {parquet_path}")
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
        # Salvar JSON com resultados do teste
        print("JSON")
        json_path = BENFORD_RESULT_JSON_PATH
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(benford_results, f, indent=2, ensure_ascii=False)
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


def _get_first_digit(value: float) -> int | None:
    """Extrai o primeiro dígito significativo de um número."""
    if pd.isna(value) or value == 0:
        return None
    abs_val = abs(float(value))
    while abs_val < 1:
        abs_val *= 10
    return int(str(abs_val)[0])


def _get_second_digit(value: float) -> int | None:
    """Extrai o segundo dígito significativo de um número."""
    if pd.isna(value) or value == 0:
        return None
    abs_val = abs(float(value))
    while abs_val < 10:
        abs_val *= 10
    digits_str = str(abs_val)
    if len(digits_str) >= 2:
        return int(digits_str[1])
    return None


def _get_first_two_digits(value: float) -> int | None:
    """Extrai os dois primeiros dígitos significativos de um número."""
    if pd.isna(value) or value == 0:
        return None
    abs_val = abs(float(value))
    while abs_val < 10:
        abs_val *= 10
    digits_str = str(abs_val)[:2]
    if len(digits_str) >= 2:
        return int(digits_str[:2])
    return None


def _evaluate_mad(mad_value: float, tipo_teste: int) -> str:
    """Avalia o MAD de acordo com os critérios de Nigrini em config.py.
    
    A lógica trata cada intervalo como:
    - Se não há 'min': 0.000 <= MAD <= max
    - Se há 'min': min < MAD <= max
    - Acima de tudo = "Atípico"
    """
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
