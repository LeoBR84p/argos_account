import argparse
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
    START_SCORE,
    START_TRAIN,
    TEST_HOLDOUT_MONTHS,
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

# Colunas realmente usadas pelo pipeline (as demais do parquet bruto nao sao lidas).
# no_conta nao e necessaria: no_conta_1d e derivado de no_conta_5d.
LOAD_COLUMNS = [
    "id", "emp", "data_lancto", "no_doc", "no_conta_5d",
    "mont_mi", "tipo_doc", "conta_contr_5d", "area_depto",
]

LOGGER = get_general_logger(__file__)

def main(score_only: bool = False) -> None:
    """Executa pipeline de features.

    score_only=False: pipeline completo (train/test + score), recalculando ruler.json
    e dict_iqr.json.
    score_only=True: executa somente build_score com o ruler.json existente
    (nao recalcula ruler.json nem dict_iqr.json). Os lookups de dias_ultimo e
    log1p_var_median_3m continuam calculados na base completa, pois dependem do
    historico anterior ao periodo de score.
    """
    logger = get_general_logger(__file__)
    total_steps = 4 if score_only else 5
    source_path = RAW_LEDGER_PATH
    if score_only and not RULER_PATH.exists():
        raise FileNotFoundError(
            f"Modo score-only exige ruler.json existente: {RULER_PATH}. "
            "Execute o pipeline completo (python src/features.py) para gera-lo."
        )
    logger.info("Lendo base de entrada: %s", source_path)
    with tqdm(total=total_steps, desc="Pipeline features", unit="etapa") as pbar:
        step_start = datetime.now()
        df = load_data(source_path)
        # area_depto normalizado uma unica vez (AUTO para nulo/vazio), mantendo category.
        df = _fill_area_depto(df)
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

        train_path = None
        if not score_only:
            step_start = datetime.now()
            train_path = build_train(df, dias_lookup, var_3m_lookup)
            step_end = datetime.now()
            train_count = _count_parquet_rows(PANEL_TRAIN_PATH)
            test_count = _count_parquet_rows(PANEL_TEST_PATH)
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
        score_count = _count_parquet_rows(PANEL_SCORE_PATH)
        score_step = "4/4 - gerar score (score-only)" if score_only else f"5/{total_steps} - gerar score"
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=score_step,
            start_time=step_start,
            end_time=step_end,
            result=f"score_parquet={score_count}",
        )
        pbar.update(1)

    print("Pipeline de features concluído.")
    if score_only:
        print(f"Modo: score-only (ruler: {RULER_PATH}; ruler.json e dict_iqr.json nao foram recalculados)")
    else:
        print(f"Train/Test gerado a partir de: {train_path}")
    print(f"Score gerado em: {score_path}")

# ler os dados de input em parquet
def load_data(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Le o parquet de entrada carregando somente as colunas usadas pelo pipeline.

    columns=None usa LOAD_COLUMNS; colunas ausentes no arquivo sao ignoradas.
    """
    source_path = Path(path)
    wanted = LOAD_COLUMNS if columns is None else list(columns)
    available = set(pq.read_schema(source_path).names)
    selected = [c for c in wanted if c in available]
    table = pq.read_table(source_path, columns=selected)
    return table.to_pandas()


def _count_parquet_rows(path: Path) -> int:
    """Conta linhas de um parquet pelo metadata (sem ler os dados)."""
    if not path.exists():
        return 0
    return int(pq.read_metadata(path).num_rows)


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


def _group_quantile_exact(values: np.ndarray, codes: np.ndarray, n_groups: int, q: float) -> np.ndarray:
    """Quantil linear por grupo, vetorizado, bit a bit igual a Series.quantile (np.percentile).

    groupby.quantile do pandas interpola como a + (b - a) * t; o numpy usa
    b - (b - a) * (1 - t) quando t >= 0.5, o que difere em 1 ulp. Aqui replica-se
    o numpy (`_lerp`) sobre os valores ordenados dentro de cada grupo.
    values nao pode conter NaN; codes em [0, n_groups).
    """
    order = np.lexsort((values, codes))
    v = values[order]
    c = codes[order]
    counts = np.bincount(c, minlength=n_groups)
    starts = np.cumsum(counts) - counts
    virtual = (counts - 1) * float(q)
    prev = np.floor(virtual)
    gamma = virtual - prev
    prev_i = prev.astype(np.intp)
    next_i = np.minimum(prev_i + 1, np.maximum(counts - 1, 0))
    a = v[starts + prev_i]
    b = v[starts + next_i]
    diff = b - a
    result = a + diff * gamma
    alt = b - diff * (1.0 - gamma)
    return np.where(gamma >= 0.5, alt, result)


def _iqr_group_stats(ref: pd.DataFrame, keys: list[str], multiplier: float) -> pd.DataFrame:
    """Estatisticas IQR de mont_mi_w por chave (n, q1, q3, avg, median, iqr, bounds).

    Quantis vetorizados por grupo com a interpolacao exata de Series.quantile.
    """
    grouped = ref.groupby(keys, dropna=False, observed=True, sort=True)["mont_mi_w"]
    stats_df = grouped.agg(n="size", avg="mean", median="median")
    codes = grouped.ngroup().to_numpy(dtype=np.intp)
    values = ref["mont_mi_w"].to_numpy(dtype=np.float64)
    n_groups = len(stats_df)
    # Mesmo grouper (mesma ordem de grupos): atribuicao posicional.
    stats_df["q1"] = _group_quantile_exact(values, codes, n_groups, 0.25)
    stats_df["q3"] = _group_quantile_exact(values, codes, n_groups, 0.75)
    stats_df = stats_df.reset_index()
    stats_df["n"] = stats_df["n"].astype("int64")
    stats_df["iqr"] = stats_df["q3"] - stats_df["q1"]
    stats_df["lower_bound"] = stats_df["q1"] - (float(multiplier) * stats_df["iqr"])
    stats_df["upper_bound"] = stats_df["q3"] + (float(multiplier) * stats_df["iqr"])
    for key in keys:
        # NA explicito (None no JSON), nunca "nan"/"<NA>".
        stats_df[key] = stats_df[key].astype(object).where(stats_df[key].notna(), None)
    return stats_df


def _save_iqr_dictionary(path: Path, df: pd.DataFrame, multiplier: float) -> None:
    """Salva dicionário IQR separando valores positivos e negativos por (no_conta_5d, area_depto, sign).

    no_conta_1d e derivado de no_conta_5d (mesma regra usada em _iqr.py no score).
    Cada linha persiste tambem n, q1 e q3.
    """
    required = ["no_conta_5d", "area_depto", "mont_mi_w"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Colunas obrigatórias ausentes para dict_iqr: {missing}")

    mont = pd.to_numeric(df["mont_mi_w"], errors="coerce").astype("float64")
    no_conta_5d = df["no_conta_5d"].astype("string")
    ref = pd.DataFrame(
        {
            "no_conta_5d": no_conta_5d,
            "no_conta_1d": no_conta_5d.str[0],
            "area_depto": df["area_depto"].astype("string"),
            "mont_mi_w": mont,
        }
    )
    ref = ref[mont.notna().to_numpy()]

    # Separa em positivos e negativos
    ref["sign"] = np.where(ref["mont_mi_w"].to_numpy() >= 0.0, "positive", "negative")

    row_cols = ["sign", "n", "q1", "q3", "iqr", "lower_bound", "upper_bound", "avg", "median"]

    # Calcula stats por (no_conta_5d, area_depto, sign)
    stats_df = _iqr_group_stats(ref, ["no_conta_5d", "area_depto", "sign"], multiplier)
    rows = stats_df[["no_conta_5d", "area_depto"] + row_cols].to_dict("records")

    # Calcula stats por (no_conta_1d, sign)
    stats_1d_df = _iqr_group_stats(ref, ["no_conta_1d", "sign"], multiplier)
    rows_1d = stats_1d_df[["no_conta_1d"] + row_cols].to_dict("records")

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
        json.dump(payload, fp, ensure_ascii=True, indent=2, allow_nan=False)


def _build_days_since_last_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula dias desde o último registro por (area_depto, no_conta_5d) no dataset completo.

    O resultado preserva o indice de df (alinhamento por indice em build_train/build_score).
    """
    ref = df[["id", "area_depto", "no_conta_5d", "data_lancto", "no_doc"]].copy()
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])
    ref = ref.sort_values(["area_depto", "no_conta_5d", "data_lancto", "no_doc"])

    prev_date = ref.groupby(["area_depto", "no_conta_5d"], dropna=False, observed=True, sort=False)["data_lancto"].shift(1)
    ref["dias_ultimo"] = (ref["data_lancto"] - prev_date).dt.days.astype("Int64")
    ref["e_primeiro"] = prev_date.isna().astype("Int64")

    return ref[["id", "dias_ultimo", "e_primeiro"]]


def _build_log1p_var_median_3m_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula log1p(valor/mediana_92d) por (area_depto, no_conta_5d) no dataset completo.

    Janela temporal de 92 dias fechada a direita, por grupo, na ordem (data_lancto, no_doc):
    groupby.rolling("92D", on="data_lancto") tem a mesma semantica posicional da versao
    anterior com set_index + rolling por grupo (datas duplicadas incluem apenas as linhas
    anteriores na ordem). O resultado preserva o indice de df.
    """
    ref = df[["id", "area_depto", "no_conta_5d", "data_lancto", "no_doc", "mont_mi"]].copy()
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])
    ref["mont_mi"] = pd.to_numeric(ref["mont_mi"], errors="coerce").astype("float64")
    ref = ref.sort_values(["area_depto", "no_conta_5d", "data_lancto", "no_doc"])

    if len(ref) == 0:
        return pd.DataFrame({"id": ref["id"], "log1p_var_median_3m": np.empty(0, dtype=np.float64)})

    rolling = (
        ref.groupby(["area_depto", "no_conta_5d"], dropna=False, sort=False, observed=True)[
            ["data_lancto", "mont_mi"]
        ]
        .rolling(window="92D", on="data_lancto", min_periods=1)
        .median()
    )
    rolling_median = rolling["mont_mi"].droplevel([0, 1]).reindex(ref.index)

    rolling_values = rolling_median.to_numpy(dtype=np.float64, copy=False)
    mont_values = ref["mont_mi"].to_numpy(dtype=np.float64, copy=False)
    denom = np.where(rolling_values == 0.0, np.nan, rolling_values)
    ratio = mont_values / denom
    ref["log1p_var_median_3m"] = np.sign(ratio) * np.log1p(np.abs(ratio))

    return ref[["id", "log1p_var_median_3m"]]


def _attach_lookup(df: pd.DataFrame, lookup: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Anexa colunas de um lookup por alinhamento de indice (equivale ao merge left por id
    quando o lookup foi construido a partir do mesmo df e id e unico)."""
    aligned = lookup[cols].reindex(df.index)
    df = df.copy(deep=False)  # novo objeto (sem SettingWithCopy), sem copiar os dados
    for col in cols:
        df[col] = aligned[col].to_numpy()
    return df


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
    """Substitui area_depto vazio ou string vazia por 'AUTO', tratando como categoria legítima.

    Colunas category continuam category (categorias vazias sao remapeadas para AUTO).
    """
    col = df["area_depto"]
    if isinstance(col.dtype, pd.CategoricalDtype):
        cats = col.cat.categories
        blank = [c for c in cats if isinstance(c, str) and c.strip() == ""]
        if blank:
            col = col.cat.remove_categories(blank)
        if "AUTO" not in col.cat.categories:
            col = col.cat.add_categories(["AUTO"])
        df["area_depto"] = col.fillna("AUTO")
        return df
    col = col.astype(object)  # garante tipo object para comparação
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


def _temporal_holdout_cutoff(end_train: str | pd.Timestamp, holdout_months: int) -> pd.Timestamp:
    """Data de corte do split temporal: END_TRAIN - holdout_months meses.

    painel_train = data_lancto <= cutoff; painel_test = data_lancto > cutoff (ate END_TRAIN).
    """
    months = int(holdout_months)
    if months < 1:
        raise ValueError(f"TEST_HOLDOUT_MONTHS deve ser >= 1 (recebido: {holdout_months}).")
    return pd.Timestamp(end_train) - pd.DateOffset(months=months)


def _temporal_split_mask(data_lancto: pd.Series, cutoff: pd.Timestamp) -> np.ndarray:
    """Mascara booleana do painel_test (data_lancto > cutoff); o complemento e o painel_train.

    Levanta ValueError se painel_train ou painel_test ficar vazio.
    """
    dates = pd.to_datetime(data_lancto)
    if dates.isna().any():
        raise ValueError("data_lancto contem valores nulos; o split temporal exige datas validas.")
    test_mask = (dates > cutoff).to_numpy(dtype=bool)
    n_test = int(test_mask.sum())
    n_train = int(test_mask.size - n_test)
    if n_train == 0 or n_test == 0:
        raise ValueError(
            "Split temporal gerou painel vazio: "
            f"painel_train={n_train} linhas (data_lancto <= {cutoff.date()}), "
            f"painel_test={n_test} linhas (data_lancto > {cutoff.date()}). "
            "Revise START_TRAIN/END_TRAIN e TEST_HOLDOUT_MONTHS."
        )
    return test_mask


def _write_panel(subset: pd.DataFrame, out_path: Path, label: str) -> None:
    """Grava painel parquet (snappy); area_depto gravado como string (schema inalterado)."""
    table = pa.Table.from_pandas(subset, preserve_index=False)
    if "area_depto" in table.column_names:
        idx = table.schema.get_field_index("area_depto")
        if pa.types.is_dictionary(table.schema.field(idx).type):
            table = table.set_column(idx, "area_depto", table.column(idx).cast(pa.string()))
    pq.write_table(table, out_path, compression="snappy")
    LOGGER.info("%s: %s registros -> %s", label, f"{len(subset):,}", out_path)


def build_train(df: pd.DataFrame, dias_lookup: pd.DataFrame, var_3m_lookup: pd.DataFrame) -> Path:
    """Filtra START_TRAIN..END_TRAIN, winsorizacao e salva painel_train.parquet.

    Os limites de winsorização são calculados exclusivamente sobre os dados do
    período de treino (START_TRAIN..END_TRAIN), sem considerar registros do
    período de score. Os lookups sao anexados por alinhamento de indice
    (devem ter sido construidos a partir do mesmo df). area_depto ja deve estar
    normalizado (_fill_area_depto em main).

    Split temporal: painel_test = linhas com data_lancto > END_TRAIN - TEST_HOLDOUT_MONTHS
    meses; painel_train = as demais (meses mais antigos). ruler.json e calculado so no
    painel_train; dict_iqr.json usa o periodo de treino inteiro (painel_train + painel_test),
    coerente com o ajuste final dos modelos em train+test.
    """
    mask = (
        (df["data_lancto"] >= pd.Timestamp(START_TRAIN))
        & (df["data_lancto"] <= pd.Timestamp(END_TRAIN))
    )
    train_df = df.loc[mask]
    train_df = _attach_lookup(train_df, dias_lookup, ["dias_ultimo", "e_primeiro"])
    train_df = _attach_lookup(train_df, var_3m_lookup, ["log1p_var_median_3m"])
    train_df = train_df.reset_index(drop=True)

    LOGGER.info("Winsorizacao restrita ao periodo de treino (%s -> %s)", START_TRAIN, END_TRAIN)
    train_df = _add_winsorized_column(train_df, column="mont_mi")

    before_dropna = len(train_df)
    train_df = train_df.dropna(subset=["mont_mi_w"]).reset_index(drop=True)
    LOGGER.info("Dropna em mont_mi_w: %s linhas removidas", f"{before_dropna - len(train_df):,}")

    _save_iqr_dictionary(DICT_IQR_PATH, train_df, multiplier=float(IQR_MULTIPLIER))
    LOGGER.info("Dicionario IQR salvo em %s", DICT_IQR_PATH)

    # Split temporal: painel_test = ultimos TEST_HOLDOUT_MONTHS meses (cutoff, END_TRAIN];
    # painel_train = meses anteriores. Mede deriva temporal e preserva a continuidade das series.
    cutoff = _temporal_holdout_cutoff(END_TRAIN, TEST_HOLDOUT_MONTHS)
    test_mask = _temporal_split_mask(train_df["data_lancto"], cutoff)
    LOGGER.info(
        "Split temporal: cutoff=%s (END_TRAIN=%s - %s meses); treino: data_lancto <= cutoff; teste: data_lancto > cutoff",
        cutoff.date(),
        END_TRAIN,
        int(TEST_HOLDOUT_MONTHS),
    )
    no_conta_1d = train_df["no_conta_5d"].astype(str).str[0].to_numpy()
    for key in sorted(pd.unique(no_conta_1d)):
        in_group = no_conta_1d == key
        n_test_grp = int((in_group & test_mask).sum())
        n_grp = int(in_group.sum())
        LOGGER.info(
            "Split no_conta_1d=%s: total=%s treino=%s teste=%s",
            key,
            f"{n_grp:,}",
            f"{n_grp - n_test_grp:,}",
            f"{n_test_grp:,}",
        )

    train_split_df = train_df.loc[~test_mask].reset_index(drop=True)
    test_split_df = train_df.loc[test_mask].reset_index(drop=True)
    del train_df

    mean_train = float(train_split_df["mont_mi_w"].mean())
    std_train = float(train_split_df["mont_mi_w"].std(ddof=0))
    if not np.isfinite(std_train) or std_train == 0.0:
        std_train = 1.0

    _save_standardization_ruler(RULER_PATH, mean_train, std_train)
    LOGGER.info("Regua salva em %s: mean=%.6f, std=%.6f", RULER_PATH, mean_train, std_train)

    train_split_df["mont_mi_wz"] = (train_split_df["mont_mi_w"] - mean_train) / std_train
    test_split_df["mont_mi_wz"] = (test_split_df["mont_mi_w"] - mean_train) / std_train

    train_split_df = _add_cyclical_date(train_split_df)
    train_split_df = _add_tipo_doc_hot(train_split_df)

    test_split_df = _add_cyclical_date(test_split_df)
    test_split_df = _add_tipo_doc_hot(test_split_df)

    cols = [c for c in TRAIN_COLS if c in train_split_df.columns]
    subset = train_split_df[cols]
    test_subset = test_split_df[cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_TRAIN_PATH
    _write_panel(subset, out_path, "painel_train.parquet")

    test_out_path = PANEL_TEST_PATH
    _write_panel(test_subset, test_out_path, "painel_test.parquet")

    return out_path


def build_score(df: pd.DataFrame, dias_lookup: pd.DataFrame, var_3m_lookup: pd.DataFrame) -> Path:
    """Filtra START_SCORE..END_SCORE, adiciona features cíclicas e salva painel_score.parquet.

    Usa o ruler.json existente (nao recalcula). Lookups anexados por alinhamento de indice.
    """
    mask = (
        (df["data_lancto"] >= pd.Timestamp(START_SCORE))
        & (df["data_lancto"] <= pd.Timestamp(END_SCORE))
    )
    score_df = df.loc[mask]
    score_df = _attach_lookup(score_df, dias_lookup, ["dias_ultimo", "e_primeiro"])
    score_df = _attach_lookup(score_df, var_3m_lookup, ["log1p_var_median_3m"])
    score_df = score_df.reset_index(drop=True)

    mean_train, std_train = _load_standardization_ruler(RULER_PATH)
    if not np.isfinite(std_train) or std_train == 0.0:
        raise ValueError(f"Desvio padrão inválido na régua: {std_train}")

    # Score usa mont_mi bruto (sem winsorização), padronizando com a régua do treino.
    score_df["mont_mi_z"] = (score_df["mont_mi"] - mean_train) / std_train

    score_df = _add_cyclical_date(score_df)
    score_df = _add_tipo_doc_hot(score_df)

    cols = [c for c in SCORE_COLS if c in score_df.columns]
    subset = score_df[cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_SCORE_PATH
    _write_panel(subset, out_path, "painel_score.parquet")

    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de features (train/test e score).")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Gera apenas painel_score usando o ruler.json existente, sem recalcular ruler.json/dict_iqr.json.",
    )
    args = parser.parse_args()
    main(score_only=args.score_only)
