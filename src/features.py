import json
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
    RARE_CODE,
    START_SCORE,
    START_TRAIN,
    TEST_TO_TRAIN_RATIO,
)
from paths import INPUT_DIR, MODELS_DIR, PROCESSED_DIR

_EMBEDDING_CACHE: dict[str, dict] = {}

TRAIN_COLS = [
    "id", "emp", "data_lancto", "no_doc", "no_conta_5d",
    "mont_mi_w", "mont_mi_wz", "tipo_doc", "tipo_doc_hot", "conta_contr_5d", "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "var_media_3m",
    "no_conta_5d_e", "area_depto_e",
]

SCORE_COLS = [
    "id", "emp", "data_lancto", "no_doc", "no_conta_5d",
    "mont_mi", "mont_mi_z", "tipo_doc", "tipo_doc_hot",
    "conta_contr_5d", "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "var_media_3m",
    "no_conta_5d_e", "area_depto_e",
]

RULER_PATH = MODELS_DIR / "ruler.json"
DICT_ACCOUNT_PATH = MODELS_DIR / "dict_account.json"
DICT_UNIT_PATH = MODELS_DIR / "dict_unit.json"
DICT_IQR_PATH = MODELS_DIR / "dict_iqr.json"


def main() -> None:
    """Executa pipeline completo de features (train/test e score)."""
    source_path = INPUT_DIR / "lanc_contabeis_sap.parquet"
    print(f"Lendo base de entrada: {source_path}")
    with tqdm(total=5, desc="Pipeline features", unit="etapa") as pbar:
        df = load_data(source_path)
        pbar.set_postfix_str(f"base={len(df):,} linhas")
        pbar.update(1)

        dias_lookup = _build_days_since_last_lookup(df)
        pbar.set_postfix_str("lookup dias_ultimo")
        pbar.update(1)

        var_3m_lookup = _build_var_media_3m_lookup(df)
        pbar.set_postfix_str("lookup var_media_3m")
        pbar.update(1)

        train_path = build_train(df, dias_lookup, var_3m_lookup)
        pbar.update(1)

        score_path = build_score(df, dias_lookup, var_3m_lookup)
        pbar.update(1)

    print("Pipeline de features concluído.")
    print(f"Train/Test gerado a partir de: {train_path}")
    print(f"Score gerado em: {score_path}")


def _load_embedding_dict(dict_path: Path) -> dict:
    """Carrega dicionário de embeddings em JSON."""
    if not dict_path.exists():
        raise FileNotFoundError(f"Dicionário não encontrado: {dict_path}")
    cache_key = str(dict_path)
    cached = _EMBEDDING_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with open(dict_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    _EMBEDDING_CACHE[cache_key] = payload
    return payload


def _add_embedding_vectors(
    df: pd.DataFrame,
    dict_path: Path,
    input_col: str,
    output_col: str,
    use_rare_code: bool = False,
) -> pd.DataFrame:
    """Acrescenta coluna de embeddings (vetores) ao dataframe.
    
    Versão otimizada com pd.Series.map() vetorizado (sem tqdm overhead interno).
    Se use_rare_code=False, levanta KeyError se valor não encontrado.
    Se use_rare_code=True, usa RARE_CODE para valores não encontrados.
    """
    emb_dict = _load_embedding_dict(dict_path)
    token_to_code = emb_dict["token_to_code"]
    code_to_vector = emb_dict["code_to_vector"]

    tokens = df[input_col].astype(object)
    tokens = tokens.where(df[input_col].notna(), "__NULL__").astype(str)
    codes = tokens.map(token_to_code)

    if use_rare_code:
        codes = codes.fillna(RARE_CODE)
    else:
        missing_mask = codes.isna()
        if missing_mask.any():
            missing_value = tokens[missing_mask].iloc[0]
            raise KeyError(
                f"Valor '{missing_value}' não encontrado em {dict_path} (use_rare_code=False)"
            )

    rare_vector = code_to_vector.get(RARE_CODE)
    vectors = codes.map(code_to_vector)
    vectors = vectors.where(vectors.notna(), other=rare_vector)
    df[output_col] = vectors
    return df


# ler os dados de input em parquet
def load_data(path: Path) -> pd.DataFrame:
    path = INPUT_DIR / "lanc_contabeis_sap.parquet"
    table = pq.read_table(path)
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
    with open(path, "r", encoding="utf-8") as fp:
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
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _build_days_since_last_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula dias desde o último registro por (area_depto, no_conta_5d) no dataset completo."""
    ref = df[["id", "area_depto", "no_conta_5d", "data_lancto", "no_doc"]].copy()
    ref = _fill_area_depto(ref)
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])
    ref = ref.sort_values(["area_depto", "no_conta_5d", "data_lancto", "no_doc"]).copy()

    prev_date = ref.groupby(["area_depto", "no_conta_5d"], dropna=False, observed=False)["data_lancto"].shift(1)
    ref["dias_ultimo"] = (ref["data_lancto"] - prev_date).dt.days.astype("Int64")
    ref["e_primeiro"] = prev_date.isna().astype("Int64")

    return ref[["id", "dias_ultimo", "e_primeiro"]]


def _build_var_media_3m_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula variação percentual de mont_mi contra média móvel de 3 meses por grupo."""
    ref = df[["id", "area_depto", "no_conta_5d", "data_lancto", "no_doc", "mont_mi"]].copy()
    ref = _fill_area_depto(ref)
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])

    # Janela temporal de ~3 meses (92 dias) por (area_depto, no_conta_5d).
    def _calc_group_variation(grp: pd.DataFrame) -> pd.DataFrame:
        g = grp.sort_values(["data_lancto", "no_doc"]).copy()
        g["mont_mi"] = pd.to_numeric(g["mont_mi"], errors="coerce")
        rolling_mean = (
            g.set_index("data_lancto")["mont_mi"]
            .rolling(window="92D", min_periods=1)
            .mean()
        )
        # Alinha por posicao para evitar mismatch de indice entre g e rolling_mean.
        rolling_values = rolling_mean.to_numpy(dtype=np.float64, copy=False)
        mont_values = g["mont_mi"].to_numpy(dtype=np.float64, copy=False)
        denom = np.where(rolling_values == 0.0, np.nan, rolling_values)
        g["var_media_3m"] = ((mont_values - rolling_values) / denom) * 100.0
        return g[["id", "var_media_3m"]]

    grouped = ref.groupby(["area_depto", "no_conta_5d"], dropna=False, sort=False, observed=False)
    parts: list[pd.DataFrame] = []
    for _, grp in tqdm(grouped, total=grouped.ngroups, desc="Calculando var_media_3m", unit="grupo"):
        parts.append(_calc_group_variation(grp))

    if parts:
        var_lookup = pd.concat(parts, axis=0, ignore_index=True)
    else:
        var_lookup = pd.DataFrame(columns=["id", "var_media_3m"])

    return var_lookup


def _filter_and_save(
    df: pd.DataFrame,
    date_from: str,
    date_to: str,
    cols: list[str],
    out_name: str,
) -> Path:
    """Filtra por período, seleciona colunas e grava parquet com brotli nível 11."""
    mask = (df["data_lancto"] >= pd.Timestamp(date_from)) & (df["data_lancto"] <= pd.Timestamp(date_to))
    subset = df.loc[mask, [c for c in cols if c in df.columns]].reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / out_name

    table = pa.Table.from_pandas(subset, preserve_index=False)
    pq.write_table(table, out_path, compression="brotli", compression_level=11)
    print(f"{out_name}: {len(subset):,} registros  →  {out_path}")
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
    for digito in tqdm(digitos, desc=f"Winsorizando {column}", unit="grupo"):
        mask = first_digit == digito
        subset_df: pd.DataFrame = df[mask]
        grupo: pd.Series = subset_df[column].dropna()
        lower_val = float(grupo.quantile(lower_quantile))
        upper_val = float(grupo.quantile(upper_quantile))
        winsorized.loc[mask] = (
            subset_df[column].clip(lower=lower_val, upper=upper_val).astype("float64")
        )
        print(f"  no_conta_5d[{digito}*]: n={int(mask.sum()):,}  |  corte [{lower_val:.2f}, {upper_val:.2f}]")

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

    print(f"Winsorização restrita ao período de treino ({START_TRAIN} → {END_TRAIN}):")
    train_df = _add_winsorized_column(train_df, column="mont_mi")

    before_dropna = len(train_df)
    train_df = train_df.dropna(subset=["mont_mi_w"]).reset_index(drop=True)
    print(f"Dropna em mont_mi_w: {before_dropna - len(train_df):,} linhas removidas")

    iqr_ref_df = _fill_area_depto(train_df)
    _save_iqr_dictionary(DICT_IQR_PATH, iqr_ref_df, multiplier=float(IQR_MULTIPLIER))
    print(f"Dicionário IQR salvo em {DICT_IQR_PATH}")

    # Split estratificado por no_conta_1d para manter a mesma proporção por grupo (1/2/3/4).
    ratio = float(TEST_TO_TRAIN_RATIO)
    train_df["no_conta_1d"] = train_df["no_conta_5d"].astype(str).str[0]
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    grouped = train_df.groupby("no_conta_1d", sort=True)
    for no_conta_1d, grp in tqdm(grouped, total=grouped.ngroups, desc="Split train/test", unit="grupo"):
        grp = grp.copy()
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
        print(
            f"Split no_conta_1d={no_conta_1d}: total={grp_n:,}  treino={len(grp_train):,}  teste={len(grp_test):,}"
        )

    train_split_df = pd.concat(train_parts, axis=0).sort_index()
    test_split_df = pd.concat(test_parts, axis=0).sort_index()
    train_split_df = train_split_df.drop(columns=["no_conta_1d"], errors="ignore")
    test_split_df = test_split_df.drop(columns=["no_conta_1d"], errors="ignore")

    mean_train = float(train_split_df["mont_mi_w"].mean())
    std_train = float(train_split_df["mont_mi_w"].std(ddof=0))
    if not np.isfinite(std_train) or std_train == 0.0:
        std_train = 1.0

    _save_standardization_ruler(RULER_PATH, mean_train, std_train)
    print(f"Régua salva em {RULER_PATH}: mean={mean_train:.6f}, std={std_train:.6f}")

    with tqdm(total=10, desc="Pos-regua train/test", unit="etapa") as pbar:
        train_split_df["mont_mi_wz"] = (train_split_df["mont_mi_w"] - mean_train) / std_train
        test_split_df["mont_mi_wz"] = (test_split_df["mont_mi_w"] - mean_train) / std_train
        pbar.set_postfix_str("padronizacao z-score")
        pbar.update(1)

        train_split_df = _add_cyclical_date(train_split_df)
        pbar.set_postfix_str("sin/cos train")
        pbar.update(1)

        train_split_df = _fill_area_depto(train_split_df)
        train_split_df = _add_tipo_doc_hot(train_split_df)
        pbar.set_postfix_str("fill area + tipo_doc_hot train")
        pbar.update(1)

        test_split_df = _add_cyclical_date(test_split_df)
        pbar.set_postfix_str("sin/cos test")
        pbar.update(1)

        test_split_df = _fill_area_depto(test_split_df)
        test_split_df = _add_tipo_doc_hot(test_split_df)
        pbar.set_postfix_str("fill area + tipo_doc_hot test")
        pbar.update(1)

        train_split_df = _add_embedding_vectors(
            train_split_df,
            DICT_ACCOUNT_PATH,
            "no_conta_5d",
            "no_conta_5d_e",
            use_rare_code=False,
        )
        pbar.set_postfix_str("embeddings no_conta_5d train")
        pbar.update(1)

        test_split_df = _add_embedding_vectors(
            test_split_df,
            DICT_ACCOUNT_PATH,
            "no_conta_5d",
            "no_conta_5d_e",
            use_rare_code=False,
        )
        pbar.set_postfix_str("embeddings no_conta_5d test")
        pbar.update(1)

        train_split_df = _add_embedding_vectors(
            train_split_df,
            DICT_UNIT_PATH,
            "area_depto",
            "area_depto_e",
            use_rare_code=False,
        )
        pbar.set_postfix_str("embeddings area_depto train")
        pbar.update(1)

        test_split_df = _add_embedding_vectors(
            test_split_df,
            DICT_UNIT_PATH,
            "area_depto",
            "area_depto_e",
            use_rare_code=False,
        )
        pbar.set_postfix_str("embeddings area_depto test")
        pbar.update(1)

        cols = [c for c in TRAIN_COLS if c in train_split_df.columns]
        subset = train_split_df[cols]
        test_subset = test_split_df[cols]
        pbar.set_postfix_str("selecao colunas")
        pbar.update(1)

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DIR / "painel_train.parquet"
        table = pa.Table.from_pandas(subset, preserve_index=False)
        pq.write_table(table, out_path, compression="brotli", compression_level=11)
        print(f"painel_train.parquet: {len(subset):,} registros  →  {out_path}")
        pbar.set_postfix_str("gravou painel_train")
        pbar.update(1)

        test_out_path = PROCESSED_DIR / "painel_test.parquet"
        test_table = pa.Table.from_pandas(test_subset, preserve_index=False)
        pq.write_table(test_table, test_out_path, compression="brotli", compression_level=11)
        print(f"painel_test.parquet: {len(test_subset):,} registros  →  {test_out_path}")
        pbar.set_postfix_str("gravou painel_test")
        pbar.update(1)

    return out_path


def build_score(df: pd.DataFrame, dias_lookup: pd.DataFrame, var_3m_lookup: pd.DataFrame) -> Path:
    """Filtra START_SCORE..END_SCORE, adiciona features cíclicas e salva painel_score.parquet."""
    mask = (
        (df["data_lancto"] >= pd.Timestamp(START_SCORE))
        & (df["data_lancto"] <= pd.Timestamp(END_SCORE))
    )
    score_df = df.loc[mask].reset_index(drop=True)
    with tqdm(total=8, desc="Pipeline score", unit="etapa") as pbar:
        score_df = score_df.merge(dias_lookup, on="id", how="left")
        pbar.set_postfix_str("merge dias_ultimo")
        pbar.update(1)

        score_df = score_df.merge(var_3m_lookup, on="id", how="left")
        pbar.set_postfix_str("merge var_media_3m")
        pbar.update(1)

        mean_train, std_train = _load_standardization_ruler(RULER_PATH)
        if not np.isfinite(std_train) or std_train == 0.0:
            raise ValueError(f"Desvio padrão inválido na régua: {std_train}")

        # Score usa mont_mi bruto (sem winsorização), padronizando com a régua do treino.
        score_df["mont_mi_z"] = (score_df["mont_mi"] - mean_train) / std_train
        pbar.set_postfix_str("padronizacao mont_mi_z")
        pbar.update(1)

        score_df = _add_cyclical_date(score_df)
        score_df = _fill_area_depto(score_df)
        score_df = _add_tipo_doc_hot(score_df)
        pbar.set_postfix_str("sin/cos + fill area + tipo_doc_hot")
        pbar.update(1)

        score_df = _add_embedding_vectors(
            score_df,
            DICT_ACCOUNT_PATH,
            "no_conta_5d",
            "no_conta_5d_e",
            use_rare_code=True,
        )
        pbar.set_postfix_str("embeddings no_conta_5d score")
        pbar.update(1)

        score_df = _add_embedding_vectors(
            score_df,
            DICT_UNIT_PATH,
            "area_depto",
            "area_depto_e",
            use_rare_code=True,
        )
        pbar.set_postfix_str("embeddings area_depto score")
        pbar.update(1)

        cols = [c for c in SCORE_COLS if c in score_df.columns]
        subset = score_df[cols]
        pbar.set_postfix_str("selecao colunas")
        pbar.update(1)

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DIR / "painel_score.parquet"
        table = pa.Table.from_pandas(subset, preserve_index=False)
        pq.write_table(table, out_path, compression="brotli", compression_level=11)
        print(f"painel_score.parquet: {len(subset):,} registros  →  {out_path}")
        pbar.set_postfix_str("gravou painel_score")
        pbar.update(1)

    return out_path


if __name__ == "__main__":
    main()