from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterable
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from phi_estimator import resolve_phi
from config import ENSEMBLER_MIN_MODELS


_RUNTIME_ROOT = os.getenv("CONTABIL_RUNTIME_ROOT", "").strip()
if _RUNTIME_ROOT:
    ROOT_DIR = Path(_RUNTIME_ROOT).resolve()
else:
    ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_ARTIFACTS_DIR = ROOT_DIR / "model_artifacts"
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
    phi_estimate = resolve_phi(args.phi)
    phi = _clamp01(phi_estimate.phi)
    print(phi_estimate.describe())

    models = _sorted_models_by_source_file(ENSEMBLE_MODELS)
    # Modelos com ensemble_eligible=false no meta (ex.: GMM com k=1 por BIC) saem da votacao.
    models, _excluded = _filter_ensemble_eligible(models)
    min_models = _resolve_min_models(int(args.k), len(models), label="--k")
    total_score_rows, no_doc_total_counts, score_df = _load_score_baseline()
    total_unique_no_doc = int(len(no_doc_total_counts))

    coverage_by_model = pd.Series(0, index=no_doc_total_counts.index, dtype="int16")
    fully_atypical_by_model: dict[str, pd.Series] = {}
    summary_rows: list[dict[str, Any]] = []

    missing_outputs: list[str] = []
    for spec in models:
        # Output ausente (modelo nao rodou): conta como zero alertas, com aviso (mesmo criterio do probability.py).
        try:
            output_path: Path | None = _find_latest_model_output(spec.model_name)
            atyp_rows, model_no_doc_counts, _model_ids = _load_output_rows_and_no_doc_counts(output_path)
        except FileNotFoundError:
            output_path = None
            atyp_rows, model_no_doc_counts = 0, _empty_doc_counts()
            missing_outputs.append(spec.model_name)
        atyp_pct = (atyp_rows * 100.0 / total_score_rows) if total_score_rows > 0 else 0.0

        aligned_counts = model_no_doc_counts.reindex(no_doc_total_counts.index, fill_value=0)
        fully_atypical_no_doc = aligned_counts.eq(no_doc_total_counts)
        fully_atypical_by_model[spec.model_name] = fully_atypical_no_doc
        coverage_by_model = coverage_by_model.add(fully_atypical_no_doc.astype("int16"), fill_value=0).astype("int16")

        unique_no_doc = int(len(model_no_doc_counts))
        unique_no_doc_pct = (unique_no_doc * 100.0 / total_unique_no_doc) if total_unique_no_doc > 0 else 0.0

        summary_rows.append(
            {
                "model": spec.model_name,
                "source": spec.source_file,
                "output_file": output_path.name if output_path is not None else "(ausente)",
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
    if missing_outputs:
        print(f"AVISO: output ausente para {', '.join(missing_outputs)} (contado como zero alertas; rode o modelo).")
    print("=" * 130)
    print("NO_DOCS COM TODOS OS REGISTROS ATIPICOS (COBERTURA CUMULATIVA)")
    print("=" * 130)
    print("criterio: documento (emp, no_doc) em que 100% dos registros do score sao atipicos em >= k modelos")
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
    print(SCORE_R_LIMITATION_NOTE.format(k=min_models))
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


SCORE_R_LIMITATION_NOTE = (
    "NOTA (limitacao conhecida, redesenho pendente do piloto): com k={k} quase todos os modelos votam em cada "
    "documento exportado, entao ScoreR = phi * (1 - prod(1 - w_i)) fica praticamente constante (~phi) e pouco "
    "discrimina; w_i mede concordancia com o consenso (>= 2 modelos), nao precisao confirmada por revisao."
)

# Chave de documento: (emp, no_doc). no_doc sozinho colide entre empresas (analyze_ia casa por emp tambem).
DOC_KEY_COLUMNS = ["emp", "no_doc"]


def _normalize_text_series(series: pd.Series) -> pd.Series:
    """Strip preservando NA (nao converte NaN na string "nan"); NA e excluido das contagens por no_doc."""
    return series.astype("string").str.strip()


_DOC_NUMBER_RE = re.compile(r"[-+]?\d+(\.0+)?")


def _canonical_doc_number(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if _DOC_NUMBER_RE.fullmatch(text):
        text = re.sub(r"\.0+$", "", text)
    return text


def _canonical_doc_series(series: pd.Series) -> pd.Series:
    """Versao vetorizada de _canonical_doc_number (mesmo resultado elemento a elemento; NA -> "")."""
    text = series.astype("string").str.strip().fillna("")
    numeric_like = text.str.fullmatch(_DOC_NUMBER_RE.pattern).fillna(False).astype(bool)
    stripped = text.str.replace(r"\.0+$", "", regex=True)
    return text.mask(numeric_like, stripped).astype(str)


def _normalize_emp_series(series: pd.Series) -> pd.Series:
    return _normalize_text_series(series).fillna("").astype(str)


def _empty_doc_counts() -> pd.Series:
    index = pd.MultiIndex.from_arrays([[], []], names=DOC_KEY_COLUMNS)
    return pd.Series([], index=index, dtype="int64")


def _doc_counts(df: pd.DataFrame) -> pd.Series:
    """Contagem de linhas por documento (emp, no_doc canonicos); no_doc vazio/NA fica de fora."""
    valid = df["no_doc"] != ""
    if not bool(valid.any()):
        return _empty_doc_counts()
    counts = df.loc[valid].groupby(DOC_KEY_COLUMNS, sort=True).size().astype("int64")
    counts.index = counts.index.set_names(DOC_KEY_COLUMNS)
    return counts


def _find_latest_model_output(model_name: str) -> Path:
    """Output do modelo: o parquet (tipos preservados) tem precedencia; o CSV so e usado sem parquet.

    O CSV em formato BRL perde o tipo de no_doc (ex.: Int64 com nulo vira 100.0 ao reler).
    """
    for candidate in (OUTPUT_DIR / f"{model_name}.parquet", OUTPUT_DIR / f"{model_name}.csv"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Nenhum output encontrado para modelo '{model_name}'.")


def _load_output_rows_and_no_doc_counts(path: Path) -> tuple[int, pd.Series, pd.Series]:
    """(linhas atipicas, contagem por documento (emp, no_doc), ids atipicos) de um output de modelo."""
    wanted = ["id", "emp", "no_doc", "atipico"]
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        parquet_file = pq.ParquetFile(path)
        row_count = int(parquet_file.metadata.num_rows)
        if row_count > 0:
            schema_cols = set(parquet_file.schema_arrow.names)
            read_cols = [c for c in wanted if c in schema_cols]
            df = pd.read_parquet(path, columns=read_cols)
        else:
            df = pd.DataFrame(columns=wanted)
    elif suffix == ".csv":
        if path.stat().st_size == 0:
            return 0, _empty_doc_counts(), pd.Series(dtype="string")
        header_df = pd.read_csv(path, sep=";", encoding="utf-8-sig", nrows=0)
        available = set(str(c) for c in header_df.columns)
        read_cols = [c for c in wanted if c in available]
        # Chaves lidas como texto: sem isso, no_doc inteiro com nulo vira float ("100.0").
        text_cols = {c: str for c in ("id", "emp", "no_doc") if c in read_cols}
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig", usecols=read_cols, dtype=text_cols, low_memory=False)
        row_count = int(len(df))
    else:
        raise ValueError(f"Formato nao suportado: {path}")

    if row_count == 0:
        return 0, _empty_doc_counts(), pd.Series(dtype="string")
    missing = [c for c in ("emp", "no_doc") if c not in df.columns]
    if missing:
        raise ValueError(f"Output {path} sem as colunas {missing} (chave do documento = emp + no_doc).")

    if "atipico" in df.columns:
        atipico_mask = pd.to_numeric(df["atipico"], errors="coerce").fillna(0).eq(1)
        df = df.loc[atipico_mask, :].copy()
        row_count = int(len(df))
        if row_count == 0:
            return 0, _empty_doc_counts(), pd.Series(dtype="string")

    df["emp"] = _normalize_emp_series(df["emp"])
    df["no_doc"] = _canonical_doc_series(df["no_doc"])
    no_doc_counts = _doc_counts(df)
    if "id" in df.columns:
        atypical_ids = _canonical_doc_series(df["id"])
        atypical_ids = atypical_ids[atypical_ids != ""]
    else:
        atypical_ids = pd.Series(dtype="string")
    return row_count, no_doc_counts, atypical_ids


def _load_score_baseline() -> tuple[int, pd.Series, pd.DataFrame]:
    if not SCORE_PATH.exists():
        raise FileNotFoundError(f"Arquivo de score nao encontrado: {SCORE_PATH}")

    score_df = pd.read_parquet(SCORE_PATH, columns=["id", "emp", "no_doc", "data_lancto"])
    score_df["id"] = _canonical_doc_series(score_df["id"])
    score_df = score_df[score_df["id"] != ""].copy()
    score_df["emp"] = _normalize_emp_series(score_df["emp"])
    score_df["no_doc"] = _canonical_doc_series(score_df["no_doc"])
    # data_lancto parseada uma unica vez aqui; _export_analyze_ia_csv so formata.
    score_df["data_lancto"] = _parse_dates(score_df["data_lancto"])
    total_rows = int(len(score_df))
    no_doc_total_counts = _doc_counts(score_df)
    return total_rows, no_doc_total_counts, score_df


def _parse_dates(series: pd.Series) -> pd.Series:
    """datetime ja tipado passa direto; texto ISO (AAAA-MM-DD) sem dayfirst; dd/mm/aaaa com dayfirst."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    text = series.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-\d{2}-\d{2}", na=False)
    out = pd.to_datetime(text.where(iso), errors="coerce", format="ISO8601")
    other = ~iso & text.notna()
    if bool(other.any()):
        out = out.mask(other, pd.to_datetime(text.where(other), errors="coerce", dayfirst=True, format="mixed"))
    return out


def _build_period_tag(score_df: pd.DataFrame) -> str:
    valid_dates = score_df["data_lancto"].dropna()
    if valid_dates.empty:
        return "sem_periodo"
    start = valid_dates.min().strftime("%Y%m")
    end = valid_dates.max().strftime("%Y%m")
    return f"{start}-{end}"


def _doc_keys(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([df["emp"].astype(str), df["no_doc"].astype(str)], names=DOC_KEY_COLUMNS)


def _export_analyze_ia_csv(
    score_df: pd.DataFrame,
    coverage_by_model: pd.Series,
    score_r_by_no_doc: dict[tuple[str, str], float],
    min_models: int,
) -> tuple[Path, int]:
    """Grava output/analyze_ia_[periodo].csv (entrada do analyze_ia.py).

    Mesmo criterio exibido no print: documento (emp, no_doc) com 100% das partidas atipicas em >= k
    modelos. score_r_pct e gravado como NUMERO com ponto decimal (ex.: 18.75), em pontos percentuais;
    analyze_ia._load_input_csv le exatamente esse formato.
    """
    qualified = coverage_by_model[coverage_by_model >= int(min_models)].index
    selected = score_df[_doc_keys(score_df).isin(qualified)].copy()

    out = selected[["emp", "no_doc", "data_lancto"]].copy()
    out["no_doc"] = out["no_doc"].astype(str)
    score_r_series = pd.Series(
        list(score_r_by_no_doc.values()),
        index=pd.MultiIndex.from_tuples(list(score_r_by_no_doc.keys()), names=DOC_KEY_COLUMNS)
        if score_r_by_no_doc
        else pd.MultiIndex.from_arrays([[], []], names=DOC_KEY_COLUMNS),
        dtype="float64",
    )
    score_r = score_r_series.reindex(_doc_keys(out)).fillna(0.0).to_numpy(dtype=np.float64)
    out["score_r_pct"] = np.round(score_r * 100.0, 2)
    out["data_lancto"] = out["data_lancto"].dt.strftime("%d/%m/%Y")
    out = out.dropna(subset=["data_lancto"]).drop_duplicates().reset_index(drop=True)

    period = _build_period_tag(score_df)
    output_path = OUTPUT_DIR / f"analyze_ia_{period}.csv"
    out.to_csv(output_path, sep=";", encoding="utf-8", index=False, float_format="%.2f")
    return output_path, int(len(qualified))


def _sorted_models_by_source_file(models: Iterable[ModelSpec]) -> list[ModelSpec]:
    return sorted(models, key=lambda m: m.source_file)


def _load_ensemble_ineligible_models(
    models: Iterable[ModelSpec],
    artifacts_dir: Path | None = None,
) -> dict[str, str]:
    """{model_name: ensemble_note} dos modelos cujo model_artifacts/<m>_meta.json tem ensemble_eligible == false.

    Meta ausente, ilegivel ou sem a chave -> modelo elegivel (comportamento anterior).
    Funcao compartilhada com probability.py.
    """
    base_dir = MODEL_ARTIFACTS_DIR if artifacts_dir is None else Path(artifacts_dir)
    ineligible: dict[str, str] = {}
    for spec in models:
        meta_path = base_dir / f"{spec.model_name}_meta.json"
        if not meta_path.exists():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        except (OSError, ValueError) as exc:
            print(f"AVISO: meta ilegivel {meta_path} ({exc}); modelo '{spec.model_name}' mantido na votacao.")
            continue
        if isinstance(meta, dict) and meta.get("ensemble_eligible") is False:
            ineligible[spec.model_name] = str(meta.get("ensemble_note") or "")
    return ineligible


def _filter_ensemble_eligible(
    models: Iterable[ModelSpec],
    artifacts_dir: Path | None = None,
) -> tuple[list[ModelSpec], list[str]]:
    """Remove da votacao/estatisticas os modelos com ensemble_eligible == false, com aviso impresso.

    Retorna (modelos elegiveis na ordem original, nomes excluidos). Funcao compartilhada com probability.py.
    """
    model_list = list(models)
    base_dir = MODEL_ARTIFACTS_DIR if artifacts_dir is None else Path(artifacts_dir)
    ineligible = _load_ensemble_ineligible_models(model_list, base_dir)
    for name, note in ineligible.items():
        detail = f" {note}" if note else ""
        print(
            f"AVISO: modelo '{name}' excluido da votacao/estatisticas do ensemble "
            f"(ensemble_eligible=false em {base_dir / f'{name}_meta.json'}).{detail}"
        )
    eligible = [spec for spec in model_list if spec.model_name not in ineligible]
    return eligible, list(ineligible)


def _resolve_min_models(requested: int, n_eligible: int, *, label: str) -> int:
    """k efetivo = min(k, n_elegiveis) (minimo 1), com aviso explicito quando ha menos elegiveis que k."""
    requested = max(1, int(requested))
    n_eligible = max(0, int(n_eligible))
    if n_eligible >= requested:
        return requested
    effective = max(1, min(requested, n_eligible))
    print(
        f"AVISO: apenas {n_eligible} modelo(s) elegivel(is) para a votacao, menos que {label}={requested}; "
        f"usando k efetivo = max(1, min({requested}, {n_eligible})) = {effective}."
    )
    return effective


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resume cobertura de atipicidade por modelo e gera output/analyze_ia_[periodo].csv "
            "com os documentos (emp, no_doc) cujos registros foram todos atipicos em >= k modelos."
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
        default=None,
        help=(
            "phi = fracao dos no_doc revisados que se confirmam como erro (ScoreR por no_doc). "
            "Padrao: estimado do registro de revisoes (input/revisoes/revisoes_piloto.csv) com prior Beta(1, 3), "
            "que vale 0.25 sem revisoes. Informe um valor para sobrescrever."
        ),
    )
    return parser.parse_args()


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _compute_model_wi_scores(
    *,
    models: Iterable[ModelSpec],
    fully_atypical_by_model: dict[str, pd.Series],
    coverage_by_model: pd.Series,
    total_unique_no_doc: int,
) -> dict[str, float]:
    """w_i = |FA_i and coverage >= 2| / |FA_i| (fracao dos docs totalmente atipicos do modelo i
    confirmados por pelo menos um outro modelo). Funcao compartilhada com probability.py.

    FA_i = docs em que 100% dos registros do painel_score sao atipicos no modelo i. Um modelo sem
    nenhum doc totalmente atipico recebe 0.0 (peso indefinido; probability.py trata como n/a).
    A razao antiga min(1, pct_k2 / taxa_i) nao tinha termo de intersecao: um modelo cujos alertas
    estivessem todos fora do consenso podia receber w = 1.
    """
    model_list = list(models)
    if total_unique_no_doc <= 0:
        return {m.model_name: 0.0 for m in model_list}

    consensus = coverage_by_model >= 2
    wi: dict[str, float] = {}
    for spec in model_list:
        model_series = fully_atypical_by_model.get(spec.model_name)
        if model_series is None:
            wi[spec.model_name] = 0.0
            continue
        fa = model_series.astype(bool)
        total_alerts = int(fa.sum())
        if total_alerts <= 0:
            wi[spec.model_name] = 0.0
            continue
        confirmed = int((fa & consensus.reindex(fa.index, fill_value=False)).sum())
        wi[spec.model_name] = _clamp01(confirmed / total_alerts)
    return wi


def _compute_score_r_by_no_doc(
    *,
    model_wi: dict[str, float],
    fully_atypical_by_model: dict[str, pd.Series],
    phi: float,
) -> dict[Any, float]:
    """ScoreR por documento, vetorizado: R = phi * (1 - exp(FA @ log(1 - w))).

    Chaves = rotulos do indice das series (tuplas (emp, no_doc) no fluxo do main).

    FA (docs x modelos) e a matriz booleana de docs totalmente atipicos; w o vetor de w_i.
    Docs sem nenhum modelo votante recebem 0.0. Equivalente ao laco antigo por doc/modelo
    (produto de (1 - w_i) sobre os votantes); w_i = 1 leva exp(-inf) = 0 -> R = phi.
    """
    phi = _clamp01(phi)
    score_r: dict[str, float] = {}
    if not fully_atypical_by_model:
        return score_r

    model_names = list(fully_atypical_by_model.keys())
    doc_index = next(iter(fully_atypical_by_model.values())).index
    fa_matrix = np.column_stack(
        [
            fully_atypical_by_model[name].reindex(doc_index, fill_value=False).astype(bool).to_numpy()
            for name in model_names
        ]
    )
    w = np.array([_clamp01(model_wi.get(name, 0.0)) for name in model_names], dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_p_err = np.log1p(-w)  # log(1 - w); -inf quando w == 1
    log_sum = np.where(fa_matrix, log_p_err[None, :], 0.0).sum(axis=1)
    has_voter = fa_matrix.any(axis=1)
    r = np.where(has_voter, (1.0 - np.exp(log_sum)) * phi, 0.0)
    r = np.clip(r, 0.0, 1.0)

    return dict(zip(list(doc_index), r.tolist()))


if __name__ == "__main__":
    main()
