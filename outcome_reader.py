from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "output"
SCORE_PATH = ROOT_DIR / "input" / "processed" / "painel_score.parquet"
MIN_MODELS_FOR_ANALYZE_IA = 13


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    source_file: str


ENSEMBLE_MODELS: list[ModelSpec] = [
    ModelSpec("iqr", "_iqr.py"),
    ModelSpec("isoforest", "_isoforest.py"),
    ModelSpec("lof", "_lof.py"),
    ModelSpec("autoencoder", "_autoencoder.py"),
    ModelSpec("tcnautoencoder", "_tcnautoencoder.py"),
    ModelSpec("ecod", "_ecod.py"),
    ModelSpec("hbos", "_hbos.py"),
    ModelSpec("copod", "_copod.py"),
    ModelSpec("benfordregression", "_benfordregression.py"),
    ModelSpec("kdeadaptive", "_kdeadaptive.py"),
    ModelSpec("eif", "_eif.py"),
    ModelSpec("knn", "_knn.py"),
    ModelSpec("fastabod", "_fastabod.py"),
    ModelSpec("mcd", "_mcd.py"),
    ModelSpec("gmm", "_gmm.py"),
]


def _normalize_text_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def _canonical_doc_number(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
        text = re.sub(r"\.0+$", "", text)
    return text


def _find_latest_model_output(model_name: str) -> Path:
    candidates = [
        OUTPUT_DIR / f"{model_name}.parquet",
        OUTPUT_DIR / f"{model_name}.csv",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        raise FileNotFoundError(f"Nenhum output encontrado para modelo '{model_name}'.")
    return max(existing, key=lambda p: p.stat().st_mtime_ns)


def _load_output_rows_and_no_doc_counts(path: Path) -> tuple[int, pd.Series, pd.Series]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        parquet_file = pq.ParquetFile(path)
        row_count = int(parquet_file.metadata.num_rows)
        if row_count > 0:
            schema_cols = set(parquet_file.schema_arrow.names)
            read_cols = [c for c in ["id", "no_doc", "atipico"] if c in schema_cols]
            df = pd.read_parquet(path, columns=read_cols)
        else:
            df = pd.DataFrame(columns=["id", "no_doc", "atipico"])
    elif suffix == ".csv":
        if path.stat().st_size == 0:
            return 0, pd.Series(dtype="int64"), pd.Series(dtype="string")
        header_df = pd.read_csv(path, sep=";", encoding="utf-8-sig", nrows=0)
        available = set(str(c) for c in header_df.columns)
        read_cols = [c for c in ["id", "no_doc", "atipico"] if c in available]
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig", usecols=read_cols, low_memory=False)
        row_count = int(len(df))
    else:
        raise ValueError(f"Formato nao suportado: {path}")

    if row_count == 0:
        return 0, pd.Series(dtype="int64"), pd.Series(dtype="string")

    if "atipico" in df.columns:
        atipico_mask = pd.to_numeric(df["atipico"], errors="coerce").fillna(0).eq(1)
        df = df.loc[atipico_mask, :].copy()
        row_count = int(len(df))
        if row_count == 0:
            return 0, pd.Series(dtype="int64"), pd.Series(dtype="string")

    df["no_doc"] = _normalize_text_series(df["no_doc"])
    no_doc_counts = df.groupby("no_doc", dropna=False).size().astype("int64")
    if "id" in df.columns:
        atypical_ids = df["id"].apply(_canonical_doc_number)
        atypical_ids = atypical_ids[atypical_ids != ""]
    else:
        atypical_ids = pd.Series(dtype="string")
    return row_count, no_doc_counts, atypical_ids


def _load_score_baseline() -> tuple[int, pd.Series, pd.DataFrame]:
    if not SCORE_PATH.exists():
        raise FileNotFoundError(f"Arquivo de score nao encontrado: {SCORE_PATH}")

    score_df = pd.read_parquet(SCORE_PATH, columns=["id", "emp", "no_doc", "data_lancto"])
    score_df["id"] = score_df["id"].apply(_canonical_doc_number)
    score_df = score_df[score_df["id"] != ""].copy()
    score_df["emp"] = _normalize_text_series(score_df["emp"])
    score_df["no_doc"] = _normalize_text_series(score_df["no_doc"])
    score_df["data_lancto"] = pd.to_datetime(score_df["data_lancto"], errors="coerce", dayfirst=True)
    total_rows = int(len(score_df))
    no_doc_total_counts = score_df.groupby("no_doc", dropna=False).size().astype("int64")
    return total_rows, no_doc_total_counts, score_df


def _build_period_tag(score_df: pd.DataFrame) -> str:
    valid_dates = score_df["data_lancto"].dropna()
    if valid_dates.empty:
        return "sem_periodo"
    start = valid_dates.min().strftime("%Y%m")
    end = valid_dates.max().strftime("%Y%m")
    return f"{start}-{end}"


def _export_analyze_ia_csv(score_df: pd.DataFrame, coverage_by_model: pd.Series, min_models: int) -> tuple[Path, int]:
    # Mesmo criterio exibido no print: no_doc em que 100% das partidas estao
    # atipicas em >= k modelos.
    qualified_no_doc = coverage_by_model[coverage_by_model >= int(min_models)].index
    selected = score_df[score_df["no_doc"].isin(qualified_no_doc)].copy()

    out = selected[["emp", "no_doc", "data_lancto"]].copy()
    out["data_lancto"] = pd.to_datetime(out["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
    out = out.dropna(subset=["data_lancto"]).drop_duplicates().reset_index(drop=True)

    period = _build_period_tag(score_df)
    output_path = OUTPUT_DIR / f"analyze_ia_{period}.csv"
    out.to_csv(output_path, sep=";", encoding="utf-8", index=False)
    return output_path, int(len(qualified_no_doc))


def _sorted_models_by_source_file(models: Iterable[ModelSpec]) -> list[ModelSpec]:
    return sorted(models, key=lambda m: m.source_file)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resume cobertura de atipicidade por modelo e gera output/analyze_ia_[periodo].csv "
            "com registros cujo id foi atipico em >= k modelos."
        )
    )
    parser.add_argument(
        "--k",
        type=int,
        default=MIN_MODELS_FOR_ANALYZE_IA,
        help=f"Limiar minimo de modelos para exportar no analyze_ia CSV (padrao: {MIN_MODELS_FOR_ANALYZE_IA}).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    min_models = max(1, int(args.k))

    models = _sorted_models_by_source_file(ENSEMBLE_MODELS)
    total_score_rows, no_doc_total_counts, score_df = _load_score_baseline()

    coverage_by_model = pd.Series(0, index=no_doc_total_counts.index, dtype="int16")
    summary_rows: list[dict[str, Any]] = []

    for spec in models:
        output_path = _find_latest_model_output(spec.model_name)
        atyp_rows, model_no_doc_counts, _model_ids = _load_output_rows_and_no_doc_counts(output_path)
        atyp_pct = (atyp_rows * 100.0 / total_score_rows) if total_score_rows > 0 else 0.0

        aligned_counts = model_no_doc_counts.reindex(no_doc_total_counts.index, fill_value=0)
        fully_atypical_no_doc = aligned_counts.eq(no_doc_total_counts)
        coverage_by_model = coverage_by_model.add(fully_atypical_no_doc.astype("int16"), fill_value=0).astype("int16")

        summary_rows.append(
            {
                "model": spec.model_name,
                "source": spec.source_file,
                "output_file": output_path.name,
                "atypical_rows": atyp_rows,
                "atypical_pct_vs_score": atyp_pct,
            }
        )

    print("=" * 110)
    print("OUTCOME READER - REGISTROS ATIPICOS POR MODELO")
    print("=" * 110)
    print(f"Total de registros no painel_score: {total_score_rows:,}")
    print()

    print(f"{'modelo':<18} {'arquivo_py':<24} {'output_usado':<24} {'atipicos':>14} {'% vs score':>12}")
    print("-" * 110)
    for row in summary_rows:
        print(
            f"{str(row['model']):<18} "
            f"{str(row['source']):<24} "
            f"{str(row['output_file']):<24} "
            f"{int(row['atypical_rows']):>14,} "
            f"{float(row['atypical_pct_vs_score']):>11.4f}%"
        )

    print()
    print("=" * 110)
    print("NO_DOCS COM TODOS OS REGISTROS ATIPICOS (COBERTURA CUMULATIVA)")
    print("=" * 110)
    print("criterio: no_doc em que 100% dos registros do score sao atipicos em >= k modelos")
    print()

    model_count = len(models)
    for k in range(1, model_count + 1):
        n_docs = int((coverage_by_model >= k).sum())
        print(f">= {k:2d} modelo(s): {n_docs:,} no_doc(s)")

    output_path, selected_no_doc = _export_analyze_ia_csv(score_df, coverage_by_model, min_models=min_models)
    print()
    print("=" * 110)
    print("CSV PARA ANALYZE_IA")
    print("=" * 110)
    print(
        f"Gerado: {output_path} | criterio: registros com voto atipico em >= {min_models} modelos | "
        f"no_doc selecionados: {selected_no_doc:,}"
    )


if __name__ == "__main__":
    main()
