import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from config import (
    DOC_AUTO,
    END_SCORE,
    END_TRAIN,
    IQR_MULTIPLIER,
    RANDOM_SEED,
    START_SCORE,
    START_TRAIN,
    TEST_TO_TRAIN_RATIO,
)
from helpers import get_general_logger, log_execution_event
from paths import DICT_IQR_PATH, PANEL_SCORE_PATH, PANEL_TEST_PATH, PANEL_TRAIN_PATH, PROCESSED_DIR, RAW_LEDGER_PATH, RULER_PATH

TRAIN_COLS = [
    "id", "emp", "data_lancto", "no_doc", "no_conta_5d",
    "mont_mi_w", "mont_mi_wz", "tipo_doc", "tipo_doc_hot", "conta_contr_5d", "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]

SCORE_COLS = [
    "id", "emp", "data_lancto", "no_doc", "no_conta_5d",
    "mont_mi", "mont_mi_z", "tipo_doc", "tipo_doc_hot",
    "conta_contr_5d", "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]

LOGGER = get_general_logger(__file__)

def main() -> None:
    """Executa pipeline completo de features (train/test e score)."""
    logger = get_general_logger(__file__)
    total_steps = 5
    source_path = RAW_LEDGER_PATH
    logger.info("Lendo base de entrada: %s", source_path)
    with tqdm(total=total_steps, desc="Pipeline features", unit="etapa") as pbar:
        step_start = datetime.now()
        df = load_data(source_path)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"1/{total_steps} - carregar base",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_lidos={len(df)}",
        )
        pbar.set_postfix_str(f"base={len(df):,} linhas")
        pbar.update(1)

        step_start = datetime.now()
        dias_lookup = _build_days_since_last_lookup(df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"2/{total_steps} - construir lookup dias_ultimo",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_lookup={len(dias_lookup)}",
        )
        pbar.set_postfix_str("lookup dias_ultimo")
        pbar.update(1)

        step_start = datetime.now()
        var_3m_lookup = _build_log1p_var_median_3m_lookup(df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"3/{total_steps} - construir lookup log1p_var_median_3m",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_lookup={len(var_3m_lookup)}",
        )
        pbar.set_postfix_str("lookup log1p_var_median_3m")
        pbar.update(1)

        step_start = datetime.now()
        train_path = build_train(df, dias_lookup, var_3m_lookup)
        step_end = datetime.now()
        train_count = int(pd.read_parquet(PANEL_TRAIN_PATH).shape[0]) if PANEL_TRAIN_PATH.exists() else 0
        test_count = int(pd.read_parquet(PANEL_TEST_PATH).shape[0]) if PANEL_TEST_PATH.exists() else 0
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"4/{total_steps} - gerar train e test",
            start_time=step_start,
            end_time=step_end,
            result=f"train_parquet={train_count}; test_parquet={test_count}",
        )
        pbar.update(1)

        step_start = datetime.now()
        score_path = build_score(df, dias_lookup, var_3m_lookup)
        step_end = datetime.now()
        score_count = int(pd.read_parquet(PANEL_SCORE_PATH).shape[0]) if PANEL_SCORE_PATH.exists() else 0
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"5/{total_steps} - gerar score",
            start_time=step_start,
            end_time=step_end,
            result=f"score_parquet={score_count}",
        )
        pbar.update(1)

    print("Pipeline de features concluído.")
    print(f"Train/Test gerado a partir de: {train_path}")
    print(f"Score gerado em: {score_path}")

# ler os dados de input em parquet
def load_data(path: Path) -> pd.DataFrame:
    source_path = Path(path)
    table = pq.read_table(source_path)
    return table.to_pandas()


def _save_standardization_ruler(path: Path, mean: float, std: float) -> None:
    """Salva média e desvio padrão em JSON para reutilizar no score."""
    payload = {
        "feature": "mont_mi_w",
        "mean": float(mean),
        "std": float(std),
    }
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _load_standardization_ruler(path: Path) -> tuple[float, float]:
    """Carrega média e desvio padrão do JSON da régua."""
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)
    return float(payload["mean"]), float(payload["std"])


def _save_iqr_dictionary(path: Path, df: pd.DataFrame, multiplier: float) -> None:
    """Salva dicionário IQR separando valores positivos e negativos por (no_conta_5d, area_depto, sign)."""
    required = ["no_conta", "no_conta_5d", "area_depto", "mont_mi_w"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Colunas obrigatórias ausentes para dict_iqr: {missing}")

    ref = df[["no_conta", "no_conta_5d", "area_depto", "mont_mi_w"]].copy()
    ref["no_conta_5d"] = ref["no_conta_5d"].astype(str)
    ref["no_conta_1d"] = ref["no_conta"].astype(str).str[0]
    ref["area_depto"] = ref["area_depto"].astype(str)
    ref["mont_mi_w"] = pd.to_numeric(ref["mont_mi_w"], errors="coerce")
    ref = ref.dropna(subset=["mont_mi_w"])
    
    # Separa em positivos e negativos
    ref["sign"] = ref["mont_mi_w"].apply(lambda x: "positive" if x >= 0 else "negative")

    # Calcula stats por (no_conta_5d, area_depto, sign)
    grouped = ref.groupby(["no_conta_5d", "area_depto", "sign"], dropna=False, observed=False)["mont_mi_w"]
    stats_df = grouped.agg(
        q1=lambda s: s.quantile(0.25),
        q3=lambda s: s.quantile(0.75),
        avg="mean",
        median="median",
    ).reset_index()
    stats_df["iqr"] = stats_df["q3"] - stats_df["q1"]
    stats_df["lower_bound"] = stats_df["q1"] - (float(multiplier) * stats_df["iqr"])
    stats_df["upper_bound"] = stats_df["q3"] + (float(multiplier) * stats_df["iqr"])

    # Calcula stats por (no_conta_1d, sign)
    grouped_1d = ref.groupby(["no_conta_1d", "sign"], dropna=False, observed=False)["mont_mi_w"]
    stats_1d_df = grouped_1d.agg(
        q1=lambda s: s.quantile(0.25),
        q3=lambda s: s.quantile(0.75),
        avg="mean",
        median="median",
    ).reset_index()
    stats_1d_df["iqr"] = stats_1d_df["q3"] - stats_1d_df["q1"]
    stats_1d_df["lower_bound"] = stats_1d_df["q1"] - (float(multiplier) * stats_1d_df["iqr"])
    stats_1d_df["upper_bound"] = stats_1d_df["q3"] + (float(multiplier) * stats_1d_df["iqr"])

    rows = [
        {
            "no_conta_5d": row["no_conta_5d"],
            "area_depto": row["area_depto"],
            "sign": row["sign"],
            "iqr": float(row["iqr"]),
            "lower_bound": float(row["lower_bound"]),
            "upper_bound": float(row["upper_bound"]),
            "avg": float(row["avg"]),
            "median": float(row["median"]),
        }
        for _, row in stats_df.iterrows()
    ]

    rows_1d = [
        {
            "no_conta_1d": row["no_conta_1d"],
            "sign": row["sign"],
            "iqr": float(row["iqr"]),
            "lower_bound": float(row["lower_bound"]),
            "upper_bound": float(row["upper_bound"]),
            "avg": float(row["avg"]),
            "median": float(row["median"]),
        }
        for _, row in stats_1d_df.iterrows()
    ]

    payload = {
        "feature": "mont_mi_w",
        "period": {
            "start_train": START_TRAIN,
            "end_train": END_TRAIN,
        },
        "iqr_multiplier": float(multiplier),
        "rows": rows,
        "rows_no_conta_1d": rows_1d,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _build_days_since_last_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula dias desde o último registro por (area_depto, no_conta_5d) no dataset completo."""
    ref = df[["id", "area_depto", "no_conta_5d", "data_lancto", "no_doc"]].copy()
    ref = _fill_area_depto(ref)
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])
    ref = ref.sort_values(["area_depto", "no_conta_5d", "data_lancto", "no_doc"]).copy()

    prev_date = ref.groupby(["area_depto", "no_conta_5d"], dropna=False, observed=True, sort=False)["data_lancto"].shift(1)
    ref["dias_ultimo"] = (ref["data_lancto"] - prev_date).dt.days.astype("Int64")
    ref["e_primeiro"] = prev_date.isna().astype("Int64")

    return ref[["id", "dias_ultimo", "e_primeiro"]]


def _build_log1p_var_median_3m_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula log1p(valor/mediana_92d) por (area_depto, no_conta_5d) no dataset completo."""
    ref = df[["id", "area_depto", "no_conta_5d", "data_lancto", "no_doc", "mont_mi"]].copy()
    ref = _fill_area_depto(ref)
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])

    # Janela temporal de ~3 meses (92 dias) por (area_depto, no_conta_5d).
    def _calc_group_variation(grp: pd.DataFrame) -> pd.DataFrame:
        g = grp.sort_values(["data_lancto", "no_doc"]).copy()
        g["mont_mi"] = pd.to_numeric(g["mont_mi"], errors="coerce")
        rolling_median = (
            g.set_index("data_lancto")["mont_mi"]
            .rolling(window="92D", min_periods=1)
            .median()
        )
        # Alinha por posicao para evitar mismatch de indice entre g e rolling_median.
        rolling_values = rolling_median.to_numpy(dtype=np.float64, copy=False)
        mont_values = g["mont_mi"].to_numpy(dtype=np.float64, copy=False)
        denom = np.where(rolling_values == 0.0, np.nan, rolling_values)
        ratio = mont_values / denom
        g["log1p_var_median_3m"] = np.sign(ratio) * np.log1p(np.abs(ratio))
        return g[["id", "log1p_var_median_3m"]]

    grouped = ref.groupby(["area_depto", "no_conta_5d"], dropna=False, sort=False, observed=False)[
        ["id", "data_lancto", "no_doc", "mont_mi"]
    ]
    var_lookup = grouped.apply(_calc_group_variation)
    if isinstance(var_lookup, pd.DataFrame):
        var_lookup = var_lookup.reset_index(drop=True)
    else:
        var_lookup = pd.DataFrame(columns=["id", "log1p_var_median_3m"])

    return var_lookup


def _filter_and_save(
    df: pd.DataFrame,
    date_from: str,
    date_to: str,
    cols: list[str],
    out_name: str,
) -> Path:
    """Filtra por período, seleciona colunas e grava parquet com snappy."""
    mask = (df["data_lancto"] >= pd.Timestamp(date_from)) & (df["data_lancto"] <= pd.Timestamp(date_to))
    subset = df.loc[mask, [c for c in cols if c in df.columns]].reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / out_name

    table = pa.Table.from_pandas(subset, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")
    LOGGER.info("%s: %s registros -> %s", out_name, f"{len(subset):,}", out_path)
    return out_path


def _add_cyclical_date(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona sin_data e cos_data — codificação cíclica do dia do ano.

    Transforma data_lancto em duas features contínuas que preservam a
    ciclicidade anual: valores de 1 jan e 31 dez ficam próximos no espaço.

    sin_data = sin(2π * day_of_year / 365)
    cos_data = cos(2π * day_of_year / 365)
    """
    day_of_year = pd.to_datetime(df["data_lancto"]).dt.day_of_year.astype("float64")
    angle = 2 * np.pi * day_of_year / 365.0
    df["sin_data"] = np.sin(angle)
    df["cos_data"] = np.cos(angle)
    return df


def _fill_area_depto(df: pd.DataFrame) -> pd.DataFrame:
    """Substitui area_depto vazio ou string vazia por 'AUTO', tratando como categoria legítima."""
    col = df["area_depto"].astype(object)  # garante tipo object para comparação
    df["area_depto"] = col.where(
        col.notna() & (col.str.strip() != ""),
        other="AUTO",
    )
    return df


def _add_tipo_doc_hot(df: pd.DataFrame) -> pd.DataFrame:
    """Cria coluna hot-encoded tipo_doc_hot: 1 se tipo_doc está em DOC_AUTO, 0 caso contrário."""
    df["tipo_doc"] = df["tipo_doc"].astype(str).str.strip().str.upper()
    df["tipo_doc_hot"] = df["tipo_doc"].isin(DOC_AUTO).astype("int8")
    return df


def _windsorize_series(s: pd.Series, lower_quantile: float = 0.01, upper_quantile: float = 0.99) -> pd.Series:
    """Aplica winsorização a uma série, limitando pelos quantis informados."""
    lower = s.quantile(lower_quantile)
    upper = s.quantile(upper_quantile)
    return s.clip(lower=lower, upper=upper)


def _add_winsorized_column(
    df: pd.DataFrame,
    column: str = "mont_mi",
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """Adiciona coluna winsorizada ({column}_w) calculada exclusivamente sobre df.

    A winsorização é aplicada independentemente dentro de cada grupo formado
    pelo primeiro dígito de no_conta_5d, de modo que os quantis de corte são
    calculados e aplicados por grupo — não sobre a distribuição global.
    Os limites são derivados apenas dos dados presentes em df (período de treino).
    """
    df = df.copy()
    first_digit = df["no_conta_5d"].astype(str).str[0]
    winsorized = pd.Series(index=df.index, dtype="float64")

    digitos = sorted(first_digit.dropna().unique())
    for digito in digitos:
        mask = first_digit == digito
        subset_df: pd.DataFrame = df[mask]
        grupo: pd.Series = subset_df[column].dropna()
        lower_val = float(grupo.quantile(lower_quantile))
        upper_val = float(grupo.quantile(upper_quantile))
        winsorized.loc[mask] = (
            subset_df[column].clip(lower=lower_val, upper=upper_val).astype("float64")
        )
        LOGGER.info(
            "no_conta_5d[%s*]: n=%s | corte [%.2f, %.2f]",
            digito,
            f"{int(mask.sum()):,}",
            lower_val,
            upper_val,
        )

    df[f"{column}_w"] = winsorized
    return df


def build_train(df: pd.DataFrame, dias_lookup: pd.DataFrame, var_3m_lookup: pd.DataFrame) -> Path:
    """Filtra START_TRAIN..END_TRAIN, winsorizacao e salva painel_train.parquet.

    Os limites de winsorização são calculados exclusivamente sobre os dados do
    período de treino (START_TRAIN..END_TRAIN), sem considerar registros do
    período de score.
    """
    mask = (
        (df["data_lancto"] >= pd.Timestamp(START_TRAIN))
        & (df["data_lancto"] <= pd.Timestamp(END_TRAIN))
    )
    train_df = df.loc[mask].reset_index(drop=True)
    train_df = train_df.merge(dias_lookup, on="id", how="left")
    train_df = train_df.merge(var_3m_lookup, on="id", how="left")

    LOGGER.info("Winsorizacao restrita ao periodo de treino (%s -> %s)", START_TRAIN, END_TRAIN)
    train_df = _add_winsorized_column(train_df, column="mont_mi")

    before_dropna = len(train_df)
    train_df = train_df.dropna(subset=["mont_mi_w"]).reset_index(drop=True)
    LOGGER.info("Dropna em mont_mi_w: %s linhas removidas", f"{before_dropna - len(train_df):,}")

    iqr_ref_df = _fill_area_depto(train_df)
    _save_iqr_dictionary(DICT_IQR_PATH, iqr_ref_df, multiplier=float(IQR_MULTIPLIER))
    LOGGER.info("Dicionario IQR salvo em %s", DICT_IQR_PATH)

    # Split estratificado por no_conta_1d para manter a mesma proporção por grupo (1/2/3/4).
    ratio = float(TEST_TO_TRAIN_RATIO)
    train_df["no_conta_1d"] = train_df["no_conta_5d"].astype(str).str[0]
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    grouped = train_df.groupby("no_conta_1d", sort=True)
    for no_conta_1d, grp in grouped:
        grp = grp.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
        grp_n = len(grp)
        grp_test_size = int(grp_n * ratio)
        if grp_test_size <= 0 and grp_n > 1:
            grp_test_size = 1
        if grp_test_size >= grp_n and grp_n > 1:
            grp_test_size = grp_n - 1

        if grp_test_size > 0:
            grp_train = grp.iloc[:-grp_test_size].copy()
            grp_test = grp.iloc[-grp_test_size:].copy()
        else:
            grp_train = grp.copy()
            grp_test = grp.iloc[0:0].copy()

        train_parts.append(grp_train)
        test_parts.append(grp_test)
        LOGGER.info(
            "Split no_conta_1d=%s: total=%s treino=%s teste=%s",
            no_conta_1d,
            f"{grp_n:,}",
            f"{len(grp_train):,}",
            f"{len(grp_test):,}",
        )

    train_split_df = pd.concat(train_parts, axis=0, ignore_index=True)
    test_split_df = pd.concat(test_parts, axis=0, ignore_index=True)
    train_split_df = train_split_df.drop(columns=["no_conta_1d"], errors="ignore")
    test_split_df = test_split_df.drop(columns=["no_conta_1d"], errors="ignore")

    mean_train = float(train_split_df["mont_mi_w"].mean())
    std_train = float(train_split_df["mont_mi_w"].std(ddof=0))
    if not np.isfinite(std_train) or std_train == 0.0:
        std_train = 1.0

    _save_standardization_ruler(RULER_PATH, mean_train, std_train)
    LOGGER.info("Regua salva em %s: mean=%.6f, std=%.6f", RULER_PATH, mean_train, std_train)

    train_split_df["mont_mi_wz"] = (train_split_df["mont_mi_w"] - mean_train) / std_train
    test_split_df["mont_mi_wz"] = (test_split_df["mont_mi_w"] - mean_train) / std_train

    train_split_df = _add_cyclical_date(train_split_df)
    train_split_df = _fill_area_depto(train_split_df)
    train_split_df = _add_tipo_doc_hot(train_split_df)

    test_split_df = _add_cyclical_date(test_split_df)
    test_split_df = _fill_area_depto(test_split_df)
    test_split_df = _add_tipo_doc_hot(test_split_df)

    cols = [c for c in TRAIN_COLS if c in train_split_df.columns]
    subset = train_split_df[cols]
    test_subset = test_split_df[cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_TRAIN_PATH
    table = pa.Table.from_pandas(subset, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")
    LOGGER.info("painel_train.parquet: %s registros -> %s", f"{len(subset):,}", out_path)

    test_out_path = PANEL_TEST_PATH
    test_table = pa.Table.from_pandas(test_subset, preserve_index=False)
    pq.write_table(test_table, test_out_path, compression="snappy")
    LOGGER.info("painel_test.parquet: %s registros -> %s", f"{len(test_subset):,}", test_out_path)

    return out_path


def build_score(df: pd.DataFrame, dias_lookup: pd.DataFrame, var_3m_lookup: pd.DataFrame) -> Path:
    """Filtra START_SCORE..END_SCORE, adiciona features cíclicas e salva painel_score.parquet."""
    mask = (
        (df["data_lancto"] >= pd.Timestamp(START_SCORE))
        & (df["data_lancto"] <= pd.Timestamp(END_SCORE))
    )
    score_df = df.loc[mask].reset_index(drop=True)
    score_df = score_df.merge(dias_lookup, on="id", how="left")
    score_df = score_df.merge(var_3m_lookup, on="id", how="left")

    mean_train, std_train = _load_standardization_ruler(RULER_PATH)
    if not np.isfinite(std_train) or std_train == 0.0:
        raise ValueError(f"Desvio padrão inválido na régua: {std_train}")

    # Score usa mont_mi bruto (sem winsorização), padronizando com a régua do treino.
    score_df["mont_mi_z"] = (score_df["mont_mi"] - mean_train) / std_train

    score_df = _add_cyclical_date(score_df)
    score_df = _fill_area_depto(score_df)
    score_df = _add_tipo_doc_hot(score_df)

    cols = [c for c in SCORE_COLS if c in score_df.columns]
    subset = score_df[cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_SCORE_PATH
    table = pa.Table.from_pandas(subset, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")
    LOGGER.info("painel_score.parquet: %s registros -> %s", f"{len(subset):,}", out_path)

    return out_path


if __name__ == "__main__":
    main()