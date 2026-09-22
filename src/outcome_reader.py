from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterable
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from config import ENSEMBLER_MIN_MODELS


_RUNTIME_ROOT = os.getenv("CONTABIL_RUNTIME_ROOT", "").strip()
if _RUNTIME_ROOT:
    ROOT_DIR = Path(_RUNTIME_ROOT).resolve()
else:
    ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "output"
SCORE_PATH = ROOT_DIR / "input" / "processed" / "painel_score.parquet"
MIN_MODELS_FOR_ANALYZE_IA = ENSEMBLER_MIN_MODELS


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


def main() -> None:
    args = _parse_args()
    min_models = max(1, int(args.k))
    phi = _clamp01(float(args.phi))

    models = _sorted_models_by_source_file(ENSEMBLE_MODELS)
    total_score_rows, no_doc_total_counts, score_df = _load_score_baseline()
    total_unique_no_doc = int(len(no_doc_total_counts))

    coverage_by_model = pd.Series(0, index=no_doc_total_counts.index, dtype="int16")
    fully_atypical_by_model: dict[str, pd.Series] = {}
    summary_rows: list[dict[str, Any]] = []

    for spec in models:
        output_path = _find_latest_model_output(spec.model_name)
        atyp_rows, model_no_doc_counts, _model_ids = _load_output_rows_and_no_doc_counts(output_path)
        atyp_pct = (atyp_rows * 100.0 / total_score_rows) if total_score_rows > 0 else 0.0

        aligned_counts = model_no_doc_counts.reindex(no_doc_total_counts.index, fill_value=0)
        fully_atypical_no_doc = aligned_counts.eq(no_doc_total_counts)
        fully_atypical_by_model[spec.model_name] = fully_atypical_no_doc
        coverage_by_model = coverage_by_model.add(fully_atypical_no_doc.astype("int16"), fill_value=0).astype("int16")

        unique_no_doc = int(len(model_no_doc_counts))
        total_unique_score_no_doc = total_unique_no_doc
        unique_no_doc_pct = (unique_no_doc * 100.0 / total_unique_score_no_doc) if total_unique_score_no_doc > 0 else 0.0

        summary_rows.append(
            {
                "model": spec.model_name,
                "source": spec.source_file,
                "output_file": output_path.name,
                "atypical_rows": atyp_rows,
                "atypical_pct_vs_score": atyp_pct,
                "unique_no_doc": unique_no_doc,
                "unique_no_doc_pct": unique_no_doc_pct,
            }
        )

    print("=" * 130)
    print("OUTCOME READER - REGISTROS ATIPICOS POR MODELO")
    print("=" * 130)
    print(f"Total de registros no painel_score: {total_score_rows:,}")
    print()

    COL = {
        "modelo":      18,
        "arquivo_py":  24,
        "output_usado":24,
        "atipicos":    14,
        "% atipicos":  12,
        "no_doc(s)":   12,
        "% no_doc":    10,
    }
    sep = "+" + "+".join("-" * (w + 2) for w in COL.values()) + "+"
    hdr = "| " + " | ".join(k.center(w) for k, w in COL.items()) + " |"
    print(sep)
    print(hdr)
    print(sep.replace("-", "="))
    for row in summary_rows:
        cells = [
            str(row["model"]).ljust(COL["modelo"]),
            str(row["source"]).ljust(COL["arquivo_py"]),
            str(row["output_file"]).ljust(COL["output_usado"]),
            f"{int(row['atypical_rows']):,}".rjust(COL["atipicos"]),
            f"{float(row['atypical_pct_vs_score']):.4f}%".rjust(COL["% atipicos"]),
            f"{int(row['unique_no_doc']):,}".rjust(COL["no_doc(s)"]),
            f"{float(row['unique_no_doc_pct']):.2f}%".rjust(COL["% no_doc"]),
        ]
        print("| " + " | ".join(cells) + " |")
    print(sep)
    print("=" * 130)
    print("NO_DOCS COM TODOS OS REGISTROS ATIPICOS (COBERTURA CUMULATIVA)")
    print("=" * 130)
    print("criterio: no_doc em que 100% dos registros do score sao atipicos em >= k modelos")
    print()

    print(f"++ Total de no_doc(s) unicos no score: {total_unique_no_doc:,} ++")
    print()
    model_count = len(models)
    for k in range(1, model_count + 1):
        n_docs = int((coverage_by_model >= k).sum())
        pct = (n_docs * 100.0 / total_unique_no_doc) if total_unique_no_doc > 0 else 0.0
        print(f">= {k:2d} modelo(s): {n_docs:,} no_doc(s) ({pct:.2f}%)")

    print()
    print("=" * 130)
    print("CSV PARA ANALYZE_IA")
    print("=" * 130)
    model_wi = _compute_model_wi_scores(
        models=models,
        fully_atypical_by_model=fully_atypical_by_model,
        coverage_by_model=coverage_by_model,
        total_unique_no_doc=total_unique_no_doc,
    )
    score_r_by_no_doc = _compute_score_r_by_no_doc(
        model_wi=model_wi,
        fully_atypical_by_model=fully_atypical_by_model,
        phi=phi,
    )
    if args.only_prints:
        qualified_no_doc = coverage_by_model[coverage_by_model >= int(min_models)].index
        selected_no_doc = int(len(qualified_no_doc))
        period = _build_period_tag(score_df)
        output_path = OUTPUT_DIR / f"analyze_ia_{period}.csv"
        print(
            f"(sem salvar) {output_path} | criterio: registros com voto atipico em >= {min_models} modelos | "
            f"no_doc selecionados: {selected_no_doc:,} | score_r_phi={phi:.2f}"
        )
    else:
        output_path, selected_no_doc = _export_analyze_ia_csv(
            score_df,
            coverage_by_model,
            score_r_by_no_doc,
            min_models=min_models,
        )
        print(
            f"Gerado: {output_path} | criterio: registros com voto atipico em >= {min_models} modelos | "
            f"no_doc selecionados: {selected_no_doc:,} | score_r_phi={phi:.2f}"
        )


# ── Helpers ──────────────────────────────────────────────────────────────────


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


def _export_analyze_ia_csv(
    score_df: pd.DataFrame,
    coverage_by_model: pd.Series,
    score_r_by_no_doc: dict[str, float],
    min_models: int,
) -> tuple[Path, int]:
    # Mesmo criterio exibido no print: no_doc em que 100% das partidas estao
    # atipicas em >= k modelos.
    qualified_no_doc = coverage_by_model[coverage_by_model >= int(min_models)].index
    selected = score_df[score_df["no_doc"].isin(qualified_no_doc)].copy()

    out = selected[["emp", "no_doc", "data_lancto"]].copy()
    out["score_r_pct"] = out["no_doc"].map(lambda doc: round(score_r_by_no_doc.get(str(doc).strip(), 0.0) * 100.0, 2))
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
    parser.add_argument(
        "--only-prints",
        action="store_true",
        default=False,
        help="Exibe apenas os prints sem salvar arquivos.",
    )
    parser.add_argument(
        "--phi",
        type=float,
        default=0.25,
        help="Fator de conversao P(E|A) para ScoreR por no_doc (padrao: 0.25).",
    )
    return parser.parse_args()


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _compute_model_wi_scores(
    *,
    models: list[ModelSpec],
    fully_atypical_by_model: dict[str, pd.Series],
    coverage_by_model: pd.Series,
    total_unique_no_doc: int,
) -> dict[str, float]:
    if total_unique_no_doc <= 0:
        return {m.model_name: 0.0 for m in models}

    pct_k2 = float((coverage_by_model >= 2).sum()) / float(total_unique_no_doc)
    wi: dict[str, float] = {}
    for spec in models:
        model_series = fully_atypical_by_model.get(spec.model_name)
        model_alert_rate = float(model_series.sum()) / float(total_unique_no_doc) if model_series is not None else 0.0
        if model_alert_rate <= 1e-12:
            wi[spec.model_name] = 0.0
        else:
            wi[spec.model_name] = min(1.0, pct_k2 / model_alert_rate)
    return wi


def _compute_score_r_by_no_doc(
    *,
    model_wi: dict[str, float],
    fully_atypical_by_model: dict[str, pd.Series],
    phi: float,
) -> dict[str, float]:
    phi = _clamp01(phi)
    score_r: dict[str, float] = {}
    if not fully_atypical_by_model:
        return score_r

    doc_index = next(iter(fully_atypical_by_model.values())).index
    for no_doc in doc_index:
        product_p_err = 1.0
        has_voter = False
        for model_name, model_series in fully_atypical_by_model.items():
            if bool(model_series.get(no_doc, False)):
                has_voter = True
                wi = _clamp01(model_wi.get(model_name, 0.0))
                p_err = 1.0 - wi
                product_p_err *= p_err

        if not has_voter:
            score_r[str(no_doc).strip()] = 0.0
            continue

        score_r_val = (1.0 - product_p_err) * phi
        score_r[str(no_doc).strip()] = _clamp01(score_r_val)

    return score_r


if __name__ == "__main__":
    main()
