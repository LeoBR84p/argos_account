"""Estimativa de phi a partir do registro de revisoes humanas do piloto.

phi = fracao dos documentos (emp, no_doc) enviados a revisao que se confirmam como erro real
(P(erro | documento sinalizado)). Com phi = 0.25, de cada 4 documentos revisados espera-se 1 erro.

Estimativa bayesiana com prior Beta(a, b) (config.PHI_PRIOR_ERRORS, config.PHI_PRIOR_NON_ERRORS):

    phi = (erros + a) / (revisados + a + b)

Sem revisoes, phi = a / (a + b) (0.25 com o prior padrao Beta(1, 3)). O intervalo de credibilidade
vem dos quantis da posterior Beta(erros + a, legitimos + b).

Registro (CSV separado por ';', UTF-8), uma linha por revisao:

    emp;no_doc;erro;data_revisao;analista;observacao

- `emp`: empresa do documento. A chave do documento e (emp, no_doc), a mesma de outcome_reader: no_doc
  sozinho colide entre empresas (o mesmo numero em duas empresas sao dois documentos). Registros antigos
  sem a coluna `emp` continuam aceitos, com AVISO: todas as linhas recebem emp vazio e a chave volta a ser
  so no_doc (duas revisoes de empresas diferentes com o mesmo no_doc contam como um documento).
- `erro`: 1/0, sim/nao, s/n, true/false, erro/legitimo (maiusculas e acentos ignorados).
  Vazio = revisao pendente (ignorada na estimativa).
- (emp, no_doc) repetido: vale a ultima linha com `erro` preenchido (por `data_revisao`, depois ordem no arquivo).
- `data_revisao`: AAAA-MM-DD (ISO, com ou sem hora) ou dd/mm/aaaa; o formato e detectado por linha
  (dayfirst so para dd/mm, entao 2026-03-04 e 4 de marco, e 04/03/2026 tambem).

Uso:
    python src/phi_estimator.py            # imprime a estimativa atual
    python src/phi_estimator.py --init     # cria o registro vazio (nao sobrescreve)
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402

from config import PHI_CREDIBLE_LEVEL, PHI_PRIOR_ERRORS, PHI_PRIOR_NON_ERRORS  # noqa: E402
from paths import REVIEWS_PATH  # noqa: E402

REVIEW_COLUMNS = ["emp", "no_doc", "erro", "data_revisao", "analista", "observacao"]
_TRUE_TOKENS = {"1", "sim", "s", "true", "t", "erro", "yes", "y"}
_FALSE_TOKENS = {"0", "nao", "n", "false", "f", "legitimo", "no"}
# Mesma normalizacao de outcome_reader._canonical_doc_series ("123.0" -> "123").
_DOC_NUMBER_RE = re.compile(r"[-+]?\d+(\.0+)?")


@dataclass(frozen=True)
class PhiEstimate:
    phi: float
    source: str  # "revisoes", "prior" (registro ausente/vazio) ou "cli" (--phi informado)
    n_reviewed: int
    n_errors: int
    n_pending: int
    interval_low: float | None
    interval_high: float | None
    credible_level: float
    prior_errors: float
    prior_non_errors: float
    reviews_path: str

    def describe(self) -> str:
        if self.source == "cli":
            return f"phi = {self.phi:.4f} (informado via --phi; registro de revisoes ignorado)"
        interval = ""
        if self.interval_low is not None and self.interval_high is not None:
            interval = f"; intervalo {self.credible_level:.0%}: {self.interval_low:.3f} a {self.interval_high:.3f}"
        base = (
            f"phi = {self.phi:.4f} [{self.source}: {self.n_errors} erro(s) em {self.n_reviewed} documento(s) revisado(s)"
            f"{interval}; prior Beta({self.prior_errors:g}, {self.prior_non_errors:g})"
        )
        if self.n_pending:
            base += f"; {self.n_pending} revisao(oes) pendente(s) ignorada(s)"
        return base + f"; registro: {self.reviews_path}]"


def _normalize_token(value: object) -> str:
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    text = unicodedata.normalize("NFKD", text.strip().lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _parse_erro(value: object) -> bool | None:
    token = _normalize_token(value)
    if token in {"", "nan", "<na>", "none"}:
        return None
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ValueError(token)


def _canonical_doc_series(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().fillna("")
    numeric_like = text.str.fullmatch(_DOC_NUMBER_RE.pattern).fillna(False).astype(bool)
    stripped = text.str.replace(r"\.0+$", "", regex=True)
    return text.mask(numeric_like, stripped).astype(str)


_ISO_DATE_RE = r"^\d{4}-\d{1,2}-\d{1,2}"
_BR_DATE_RE = r"^\d{1,2}/\d{1,2}/\d{4}"


def _parse_review_dates(series: pd.Series) -> pd.Series:
    """Datas de revisao em ISO (AAAA-MM-DD[ HH:MM:SS]) ou dd/mm/aaaa, detectadas por linha.

    Antes: dayfirst=True em tudo; uma coluna com ISO e dd/mm misturados perdia datas (NaT) ou trocava
    dia e mes, alterando qual revisao de um no_doc repetido era a ultima.
    """
    text = series.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    iso = text.str.match(_ISO_DATE_RE, na=False)
    br = text.str.match(_BR_DATE_RE, na=False)
    if bool(iso.any()):
        out[iso] = pd.to_datetime(text[iso], errors="coerce", format="ISO8601")
    if bool(br.any()):
        out[br] = pd.to_datetime(text[br], errors="coerce", dayfirst=True, format="mixed")
    return out


# Chave do documento (igual a outcome_reader.DOC_KEY_COLUMNS).
DOC_KEY_COLUMNS = ["emp", "no_doc"]
_MISSING_EMP_WARNING = (
    "AVISO: registro de revisoes {path} sem a coluna 'emp'; a chave do documento passa a ser so no_doc "
    "(o mesmo no_doc em empresas diferentes conta como UM documento revisado). Adicione a coluna 'emp' "
    "(cabecalho: " + ";".join(REVIEW_COLUMNS) + ")."
)


def _empty_reviews() -> pd.DataFrame:
    return pd.DataFrame(columns=[*DOC_KEY_COLUMNS, "erro"])


def load_reviews(path: Path = REVIEWS_PATH) -> tuple[pd.DataFrame, int]:
    """Le o registro e devolve (uma linha por documento (emp, no_doc) com erro definido, n_pendentes).

    Sem a coluna `emp` (registro antigo): AVISO e emp vazio em todas as linhas (chave = so no_doc).
    Levanta ValueError com as linhas invalidas quando `erro` tem valor nao reconhecido ou faltam colunas.
    """
    if not path.exists():
        return _empty_reviews(), 0
    raw = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = [c for c in ("no_doc", "erro") if c not in raw.columns]
    if missing:
        raise ValueError(f"Registro de revisoes {path} sem as colunas obrigatorias: {missing}")
    if "emp" not in raw.columns:
        print(_MISSING_EMP_WARNING.format(path=path))
        raw["emp"] = ""
    if raw.empty:
        return _empty_reviews(), 0

    parsed: list[bool | None] = []
    invalid: list[str] = []
    for line_no, value in enumerate(raw["erro"].tolist(), start=2):
        try:
            parsed.append(_parse_erro(value))
        except ValueError:
            parsed.append(None)
            invalid.append(f"linha {line_no}: erro={value!r}")
    if invalid:
        raise ValueError(
            f"Valores invalidos na coluna 'erro' de {path} (use 1/0, sim/nao, erro/legitimo): " + "; ".join(invalid[:20])
        )

    df = pd.DataFrame(
        {
            "emp": raw["emp"].astype("string").str.strip().fillna("").astype(str),
            "no_doc": _canonical_doc_series(raw["no_doc"]),
            "erro": parsed,
        }
    )
    df["_ordem"] = range(len(df))
    df["_data"] = _parse_review_dates(raw["data_revisao"]) if "data_revisao" in raw.columns else pd.NaT
    df = df[df["no_doc"] != ""]
    decided = df[df["erro"].notna()]
    pending = df.loc[df["erro"].isna()]
    pending_docs = set(zip(pending["emp"], pending["no_doc"])) - set(zip(decided["emp"], decided["no_doc"]))
    decided = decided.sort_values(["_data", "_ordem"], na_position="first", kind="stable")
    latest = decided.drop_duplicates(subset=DOC_KEY_COLUMNS, keep="last")
    return latest[[*DOC_KEY_COLUMNS, "erro"]].reset_index(drop=True).astype({"erro": bool}), len(pending_docs)


def estimate_phi(
    reviews: pd.DataFrame,
    *,
    n_pending: int = 0,
    prior_errors: float = PHI_PRIOR_ERRORS,
    prior_non_errors: float = PHI_PRIOR_NON_ERRORS,
    credible_level: float = PHI_CREDIBLE_LEVEL,
    reviews_path: Path = REVIEWS_PATH,
) -> PhiEstimate:
    if prior_errors <= 0 or prior_non_errors <= 0:
        raise ValueError("PHI_PRIOR_ERRORS e PHI_PRIOR_NON_ERRORS devem ser > 0.")
    n = int(len(reviews))
    e = int(reviews["erro"].sum()) if n else 0
    a_post = e + prior_errors
    b_post = (n - e) + prior_non_errors
    phi = a_post / (a_post + b_post)
    tail = (1.0 - credible_level) / 2.0
    low, high = beta_dist.ppf([tail, 1.0 - tail], a_post, b_post)
    return PhiEstimate(
        phi=float(phi),
        source="revisoes" if n > 0 else "prior",
        n_reviewed=n,
        n_errors=e,
        n_pending=int(n_pending),
        interval_low=float(low),
        interval_high=float(high),
        credible_level=float(credible_level),
        prior_errors=float(prior_errors),
        prior_non_errors=float(prior_non_errors),
        reviews_path=str(reviews_path),
    )


def resolve_phi(cli_phi: float | None = None, path: Path = REVIEWS_PATH) -> PhiEstimate:
    """phi informado via CLI tem precedencia; senao, estimativa do registro de revisoes."""
    if cli_phi is not None:
        value = min(1.0, max(0.0, float(cli_phi)))
        return PhiEstimate(value, "cli", 0, 0, 0, None, None, PHI_CREDIBLE_LEVEL, PHI_PRIOR_ERRORS, PHI_PRIOR_NON_ERRORS, str(path))
    reviews, pending = load_reviews(path)
    return estimate_phi(reviews, n_pending=pending, reviews_path=path)


def init_reviews_file(path: Path = REVIEWS_PATH) -> bool:
    """Cria o registro vazio com cabecalho. Devolve False (sem alterar nada) se ja existir."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(";".join(REVIEW_COLUMNS) + "\n", encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimativa de phi a partir do registro de revisoes do piloto.")
    parser.add_argument(
        "--init", action="store_true", help="Cria o registro vazio com cabecalho emp;no_doc;... (nao sobrescreve um existente)."
    )
    parser.add_argument("--path", type=Path, default=REVIEWS_PATH, help=f"Registro de revisoes (padrao: {REVIEWS_PATH}).")
    args = parser.parse_args(argv)
    if args.init:
        created = init_reviews_file(args.path)
        print(f"Registro {'criado' if created else 'ja existe (nao alterado)'}: {args.path}")
        print("Colunas: " + ";".join(REVIEW_COLUMNS) + "  (erro: 1/0, sim/nao ou erro/legitimo; vazio = pendente)")
    print(resolve_phi(None, args.path).describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
