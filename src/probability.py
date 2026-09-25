"""Metricas de confiabilidade por modelo (unicidade, excesso sobre C_medio, Wi, Peso em K) e k de votacao.

"Excesso sobre C_medio" = max(0, 1 - C_medio / taxa_de_atipicos_do_modelo): razao entre a contamination
media configurada e a taxa de alertas do modelo. Antes rotulada "P(FP|Alerta)", NAO e probabilidade de
falso positivo (nao usa rotulos); so indica quanto o modelo alerta acima da contamination media.
Modelo sem nenhum alerta (taxa 0, inclusive output ausente): indefinido (n/a / vazio no CSV); antes
aparecia como 100%, o valor maximo, que e o limite oposto (taxa -> 0 faz C/taxa -> infinito).

C_real (= C_medio) = media das contaminations CONFIGURADAS (config.py) dos modelos elegiveis COM output.
Nao entram: modelos sem contamination no config (iqr, autoencoder, tcnautoencoder), cuja coluna
"contamination" mostra a taxa observada (marcada com *), e modelos sem output (nao rodaram). Antes a
media misturava as contaminations configuradas com essas taxas observadas (a regra IQR sozinha alerta
~10%) e contava modelos sem output, deslocando C_real e o excesso de todos os modelos. Nenhum modelo
com contamination configurada e output -> C_real indefinido (n/a).

Hipoteses do modelo de k (NAO redefinidas nesta revisao; decisao pendente do usuario):

- Independencia entre modelos: k_X = min{k : prod_{j<=k} (1 - w_(j)) < 1 - X} e
  k_cego = ceil(log(E_alvo / phi) / log(P_err_medio)) tratam os erros dos modelos como
  independentes. Isso e violado na pratica: os detectores compartilham as mesmas 7 features
  escalares (e embeddings), logo k tende a ser subestimado.
- phi e usado como fracao dos alertas que sao erros (P(E|A)); aumentar phi AUMENTA k_cego
  (numerador log(E/phi) fica mais negativo), o que contraria a leitura de phi como "taxa de
  erro revisada humanamente" que reduziria a exigencia de votos.
- Inconsistencia com outcome_reader.py: la ScoreR = phi * (1 - prod(1 - w_i)) <= phi (0.25 por
  padrao), entao "99% de certeza" (E_alvo = 0.01) e inatingivel naquela escala.
- Peso em K = 1 - w_i e lido como P(erro) do modelo, enquanto o README descreve "chance de
  falhar em encontrar" (falso negativo). Sao quantidades diferentes.

Um aviso e impresso na execucao. Wi usa a intersecao com o consenso (funcao compartilhada com
outcome_reader._compute_model_wi_scores). Valores de contamination vem de config.py (import);
config.json e apenas verificado (sha256) para nao ficar obsoleto. k_X sem meta atingivel com os
modelos disponiveis e reportado como "inatingivel" (antes devolvia o numero de modelos).
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import config as project_config
from convert_config2json import config_sha256
from phi_estimator import resolve_phi
from helpers import get_general_logger, log_execution_event
from outcome_reader import (
    ENSEMBLE_MODELS,
    OUTPUT_DIR,
    _compute_model_wi_scores,
    _filter_ensemble_eligible,
    _find_latest_model_output,
    _load_output_rows_and_no_doc_counts,
    _load_score_baseline,
    _resolve_min_models,
    _sorted_models_by_source_file,
)

CONFIG_PY_PATH = Path(project_config.__file__).resolve()
CONFIG_JSON_PATH = CONFIG_PY_PATH.with_name("config.json")

K_MODEL_WARNING = (
    "AVISO: k (k_X e k cego) assume independencia entre modelos (violada: mesmas features), "
    "usa phi como fracao de alertas que sao erros (aumentar phi aumenta k) e e inconsistente com "
    "ScoreR <= phi do outcome_reader.py; ver docstring de probability.py. Resultado informativo."
)

# Mapping: ensemble model name -> constante de contamination em config.py
# None = modelo sem contamination no config (usa % atipicos como fallback)
_CONFIG_MODEL_KEY: dict[str, str | None] = {
    "iqr":               None,          # regra IQR_MULTIPLIER, sem contamination
    "isoforest":         "ISOFOR_CONTAMINATION",
    "lof":               "LOF_CONTAMINATION",
    "autoencoder":       None,          # usa anomaly_significance_level
    "tcnautoencoder":    None,          # usa anomaly_significance_level
    "ecod":              "ECOD_CONTAMINATION",
    "hbos":              "HBOS_CONTAMINATION",
    "copod":             "COPOD_CONTAMINATION",
    "benfordregression": "BENFORDREGRESSION_CONTAMINATION",
    "kdeadaptive":       "KDEADAPTIVE_CONTAMINATION",
    "eif":               "EIF_CONTAMINATION",
    "knn":               "KNN_CONTAMINATION",
    "fastabod":          "FABOD_CONTAMINATION",
    "mcd":               "MCD_CONTAMINATION",
    "gmm":               "GMM_CONTAMINATION",
}


def main() -> None:
    logger = get_general_logger(__file__)
    parser = argparse.ArgumentParser(
        description=(
            "Calcula metricas de confiabilidade por modelo (unicidade, excesso sobre C_medio, Wi_Score) "
            "e salva output/probabilidades.csv."
        )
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
            "phi = fracao dos no_doc revisados que se confirmam como erro (calibragem cega do k). "
            "Padrao: estimado do registro de revisoes (input/revisoes/revisoes_piloto.csv) com prior Beta(1, 3), "
            "que vale 0.25 sem revisoes. Informe um valor para sobrescrever."
        ),
    )
    parser.add_argument(
        "--min-voters",
        type=int,
        default=5,
        help="Numero minimo de modelos votantes no k cego (padrao: 5).",
    )
    args = parser.parse_args()

    # ── Baseline ────────────────────────────────────────────────────────────────
    total_score_rows, no_doc_total_counts, _score_df = _load_score_baseline()
    total_unique_no_doc = int(len(no_doc_total_counts))

    # ── Config ──────────────────────────────────────────────────────────────────
    config_contamination = _load_config_contamination()
    _check_config_json_sync(logger)

    models = _sorted_models_by_source_file(ENSEMBLE_MODELS)
    # Modelos com ensemble_eligible=false no meta (ex.: GMM com k=1 por BIC) saem da votacao e das estatisticas.
    models, excluded_models = _filter_ensemble_eligible(models)
    if excluded_models:
        _log_note(logger, f"Modelos fora da votacao (ensemble_eligible=false): {', '.join(excluded_models)}")
    min_voters = _resolve_min_models(int(args.min_voters), len(models), label="--min-voters")
    ensembler_k = _resolve_min_models(int(project_config.ENSEMBLER_MIN_MODELS), len(models), label="ENSEMBLER_MIN_MODELS")
    coverage_by_model = pd.Series(0, index=no_doc_total_counts.index, dtype="int16")
    fully_atypical_by_model: dict[str, pd.Series] = {}
    raw: list[dict[str, Any]] = []

    missing_outputs: list[str] = []

    # ── 1ª passagem: estatisticas por modelo + cobertura acumulada ──────────────
    for spec in models:
        try:
            output_path = _find_latest_model_output(spec.model_name)
            atypical_rows, model_no_doc_counts, _ = _load_output_rows_and_no_doc_counts(output_path)
        except FileNotFoundError:
            output_path = None
            atypical_rows = 0
            model_no_doc_counts = pd.Series(dtype="int64")
            missing_outputs.append(spec.model_name)

        atyp_pct = atypical_rows / total_score_rows if total_score_rows > 0 else 0.0
        unique_no_doc = int(len(model_no_doc_counts))
        unique_no_doc_pct = unique_no_doc / total_unique_no_doc if total_unique_no_doc > 0 else 0.0

        aligned = model_no_doc_counts.reindex(no_doc_total_counts.index, fill_value=0)
        fully_atypical = aligned.eq(no_doc_total_counts)
        fully_atypical_by_model[spec.model_name] = fully_atypical
        coverage_by_model = coverage_by_model.add(
            fully_atypical.astype("int16"), fill_value=0
        ).astype("int16")

        cfg_contam = config_contamination.get(spec.model_name)
        from_config = cfg_contam is not None
        contamination = cfg_contam if from_config else atyp_pct

        raw.append(
            {
                "model":            spec.model_name,
                "output_file":      output_path.name if output_path is not None else "(ausente)",
                "has_output":       output_path is not None,
                "atypical_rows":    atypical_rows,
                "atyp_pct":         atyp_pct,
                "unique_no_doc":    unique_no_doc,
                "unique_no_doc_pct":unique_no_doc_pct,
                "contamination":    contamination,
                "from_config":      from_config,
            }
        )

    # ── Métricas globais ─────────────────────────────────────────────────────────
    pct_k2 = (
        float((coverage_by_model >= 2).sum()) / total_unique_no_doc
        if total_unique_no_doc > 0
        else 0.0
    )
    c_real = _compute_c_real(raw)

    # ── 2ª passagem: unicidade / excesso sobre C_medio / Wi / Peso ──────────────
    # Wi com intersecao: |FA_i e consenso(>=2)| / |FA_i| (mesma funcao do outcome_reader).
    model_wi = _compute_model_wi_scores(
        models=models,
        fully_atypical_by_model=fully_atypical_by_model,
        coverage_by_model=coverage_by_model,
        total_unique_no_doc=total_unique_no_doc,
    )
    for d in raw:
        fa = fully_atypical_by_model[d["model"]]
        total_alerts = int(fa.sum())
        exclusive = int((fa & (coverage_by_model == 1)).sum())

        d["unicidade"] = exclusive / total_alerts if total_alerts > 0 else 0.0
        # Razao de contaminations (nao e P(FP|Alerta)): fracao dos alertas acima da contamination media.
        d["excesso_c_medio"] = _excess_over_c_mean(c_real, d["atyp_pct"])
        # Peso indefinido (None) quando o modelo nao tem nenhum doc totalmente atipico.
        if total_alerts > 0:
            d["wi_score"] = float(model_wi.get(d["model"], 0.0))
            d["peso_k"] = 1.0 - d["wi_score"]
        else:
            d["wi_score"] = None
            d["peso_k"] = None

    # ── k para confiança ────────────────────────────────────────────────────────
    wi_list = [d["wi_score"] for d in raw if d["wi_score"] is not None]
    k_99   = _compute_k_for_confidence(wi_list, 0.01)
    k_9999 = _compute_k_for_confidence(wi_list, 0.0001)

    phi_estimate = resolve_phi(args.phi)
    phi = _clamp01(phi_estimate.phi)
    print(phi_estimate.describe())
    # P_err_medio inclui todos os modelos com peso definido (inclusive peso 0).
    defined_p_err = [d["peso_k"] for d in raw if d["peso_k"] is not None]
    has_defined_weight = len(defined_p_err) > 0
    avg_p_err = sum(defined_p_err) / len(defined_p_err) if has_defined_weight else 0.0
    k_blind_99 = _compute_dynamic_blind_k(avg_p_err, phi, 0.01, min_voters)
    k_blind_9999 = _compute_dynamic_blind_k(avg_p_err, phi, 0.0001, min_voters)

    # ── Print ────────────────────────────────────────────────────────────────────
    COL: dict[str, int] = {
        "modelo":        20,
        "reg atipicos":  14,
        "%":              9,
        "no_docs":       12,
        "% no_docs":     10,
        "contamination": 14,
        "unicidade":     10,
        "1-Cmed/taxa":   13,
        "Wi_Score":      10,
        "Peso em K":     10,
    }
    total_width = sum(COL.values()) + 3 * len(COL) + 1

    display_rows: list[dict[str, str]] = []
    for d in raw:
        contam_str = f"{d['contamination']:.4f}" + ("" if d["from_config"] else "*")
        display_rows.append(
            {
                "modelo":        d["model"],
                "reg atipicos":  f"{int(d['atypical_rows']):,}",
                "%":             f"{d['atyp_pct'] * 100:.4f}%",
                "no_docs":       f"{int(d['unique_no_doc']):,}",
                "% no_docs":     f"{d['unique_no_doc_pct'] * 100:.2f}%",
                "contamination": contam_str,
                "unicidade":     f"{d['unicidade'] * 100:.2f}%",
                "1-Cmed/taxa":   _fmt_pct(d["excesso_c_medio"]),
                "Wi_Score":      _fmt_pct(d["wi_score"]),
                "Peso em K":     _fmt_pct(d["peso_k"]),
            }
        )

    print("=" * total_width)
    print("PROBABILIDADES - METRICAS DE CONFIABILIDADE POR MODELO")
    print("=" * total_width)
    print(
        f"Total de registros no painel_score : {total_score_rows:,}  |  "
        f"Total de no_doc unicos: {total_unique_no_doc:,}  |  "
        f"C_real (media contaminacoes configuradas, modelos com output): {_fmt_pct(c_real, 4)}  |  "
        f"pct_k2: {pct_k2 * 100:.4f}%"
    )
    print(f"Modelos listados: {len(raw):,}/{len(models):,}")
    if excluded_models:
        print(f"Modelos excluidos da votacao (ensemble_eligible=false): {', '.join(excluded_models)}")
    print(f"k do ensemble (ENSEMBLER_MIN_MODELS) efetivo: {ensembler_k} de {len(models)} modelo(s) elegivel(is)")
    if missing_outputs:
        _log_note(logger, f"Saidas ausentes (usados zeros): {', '.join(sorted(missing_outputs))}")
    print("* Contamination nao configurado: valor assumido = % de atipicos do modelo")
    print("* 1-Cmed/taxa = max(0, 1 - C_real / % atipicos do modelo): razao de contaminations, NAO e P(FP|Alerta); n/a sem alertas")
    print("* C_real = media das contaminations do config dos modelos com output (sem taxas observadas *, sem modelos ausentes)")
    print("* Wi_Score = fracao dos docs totalmente atipicos do modelo confirmados por >= 1 outro modelo; Peso em K = 1 - Wi")
    print("* n/a: modelo sem nenhum doc totalmente atipico (peso indefinido; fora de P_err_medio e de k)")
    print()

    _print_table(display_rows, COL)

    print()
    print(K_MODEL_WARNING)
    if has_defined_weight:
        print(
            f"k cego (phi={phi:.2f}, min_voters={min_voters}) para 99%    = {k_blind_99:2d} modelo(s)  "
            f"[ceil(log(0.01/phi)/log(P_err_medio)), P_err_medio={avg_p_err * 100:.4f}%]"
        )
        print(
            f"k cego (phi={phi:.2f}, min_voters={min_voters}) para 99.99% = {k_blind_9999:2d} modelo(s)  "
            f"[ceil(log(0.0001/phi)/log(P_err_medio))]"
        )
    else:
        _log_note(logger, "k cego nao aplicavel: nenhum modelo com Peso em K definido para calibragem dinamica")
    print(f"k_X (melhores Wi primeiro) para 99%    = {_fmt_k(k_99)}")
    print(f"k_X (melhores Wi primeiro) para 99.99% = {_fmt_k(k_9999)}")

    # ── Salvar CSV ───────────────────────────────────────────────────────────────
    if not args.only_prints:
        notes = _build_notes(
            c_real=c_real,
            pct_k2=pct_k2,
            k_99=k_99,
            k_9999=k_9999,
            has_defined_weight=has_defined_weight,
            avg_p_err=avg_p_err,
            phi=phi,
            min_voters=min_voters,
            k_blind_99=k_blind_99,
            k_blind_9999=k_blind_9999,
            excluded_models=excluded_models,
            n_eligible=len(models),
            ensembler_k=ensembler_k,
        )
        out_path, notes_path = _save_csv(raw, notes)
        print()
        print(f"Salvo em: {out_path}")
        print(f"Notas em: {notes_path}")


# ── Helpers ──────────────────────────────────────────────────────────────────


def _log_note(logger: Any, message: str) -> None:
    """Aviso ao usuario (stdout) e evento JSON no pipeline_log (nunca texto puro)."""
    print(f"AVISO: {message}")
    now = datetime.now()
    log_execution_event(logger, executed_file=__file__, process_step="probability - aviso", start_time=now, end_time=now, result=f"aviso: {message}")


def _fmt_k(value: int | None) -> str:
    return "inatingivel" if value is None else f"{int(value)} modelo(s)"


def _fmt_pct(value: float | None, decimals: int = 2) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.{decimals}f}%"


def _compute_c_real(raw: list[dict[str, Any]]) -> float | None:
    """C_real = media das contaminations configuradas dos modelos com output.

    Exclui modelos sem contamination no config (from_config=False: a coluna guarda a taxa observada, nao
    uma contamination) e modelos sem output (has_output=False). None quando nao sobra nenhum modelo.
    """
    values = [float(d["contamination"]) for d in raw if d.get("from_config") and d.get("has_output", True)]
    return sum(values) / len(values) if values else None


def _excess_over_c_mean(c_real: float | None, atyp_pct: float) -> float | None:
    """max(0, 1 - C_real / taxa); None (indefinido) sem alertas (taxa ~ 0) ou sem C_real."""
    if c_real is None or atyp_pct <= 1e-12:
        return None
    return max(0.0, 1.0 - c_real / atyp_pct)


def _round_pct(value: float | None) -> float | None:
    return None if value is None else round(float(value) * 100, 4)


def _load_config_contamination(config_module: Any = project_config) -> dict[str, float | None]:
    """Retorna {model_name: contamination} lendo as constantes de config.py (import); None quando nao configurado."""
    result: dict[str, float | None] = {}
    for spec in ENSEMBLE_MODELS:
        cfg_key = _CONFIG_MODEL_KEY.get(spec.model_name)
        if cfg_key is None:
            result[spec.model_name] = None
            continue
        val = getattr(config_module, cfg_key, None)
        result[spec.model_name] = float(val) if val is not None else None
    return result


def _check_config_json_sync(logger: Any, config_py_path: Path = CONFIG_PY_PATH, config_json_path: Path = CONFIG_JSON_PATH) -> None:
    """config.json so e aceito se _meta.config_sha256 coincidir com o sha256 do config.py atual.

    Os valores usados vem do import de config.py; esta checagem impede que um config.json obsoleto
    (ex.: gerado antes de set_contamination.py) seja tomado como fonte por outros consumidores.
    """
    if not config_json_path.exists():
        _log_note(logger, f"config.json ausente em {config_json_path}; valores lidos de config.py. Rode src/convert_config2json.py.")
        return
    with open(config_json_path, encoding="utf-8-sig") as fh:
        payload = json.load(fh)
    recorded = (payload.get("_meta") or {}).get("config_sha256") if isinstance(payload, dict) else None
    current = config_sha256(config_py_path)
    if recorded is None or recorded != current:
        raise RuntimeError(
            f"config.json desatualizado em relacao a config.py (sha256 gravado={recorded}, atual={current}). "
            "Rode `python src/convert_config2json.py` (set_contamination.py faz isso automaticamente ao aplicar decisoes)."
        )


def _build_notes(
    *,
    c_real: float | None,
    pct_k2: float,
    k_99: int | None,
    k_9999: int | None,
    has_defined_weight: bool,
    avg_p_err: float,
    phi: float,
    min_voters: int,
    k_blind_99: int,
    k_blind_9999: int,
    excluded_models: list[str] | None = None,
    n_eligible: int | None = None,
    ensembler_k: int | None = None,
) -> list[str]:
    notes = [
        f"C_real (media das contaminations configuradas dos modelos com output) = {_fmt_pct(c_real, 4)} | pct_k2 = {pct_k2 * 100:.4f}%",
        f"k para confianca 99%    = {_fmt_k(k_99)}",
        f"k para confianca 99.99% = {_fmt_k(k_9999)}",
    ]
    if has_defined_weight:
        notes.append(
            f"P_err_medio (todos os modelos com Peso em K definido) = {avg_p_err * 100:.4f}% | phi = {phi:.4f} | min_voters = {min_voters}"
        )
        notes.append(f"k cego para confianca 99%    = {k_blind_99} modelo(s)")
        notes.append(f"k cego para confianca 99.99% = {k_blind_9999} modelo(s)")
    else:
        notes.append("k cego nao aplicavel: nenhum modelo com Peso em K definido para calibragem dinamica")
    if excluded_models:
        notes.append(f"Modelos excluidos da votacao e das estatisticas (ensemble_eligible=false no meta): {', '.join(excluded_models)}")
    if n_eligible is not None and ensembler_k is not None:
        notes.append(f"Modelos elegiveis = {n_eligible} | k do ensemble efetivo = min(ENSEMBLER_MIN_MODELS, elegiveis) = {ensembler_k}")
    notes.append("contamination_from_config=False: contamination nao configurado; valor assumido = % atipicos do modelo (coluna contamination fica vazia)")
    notes.append("Wi_Score = fracao dos docs totalmente atipicos do modelo confirmados por >= 1 outro modelo; Peso em K = 1 - Wi; vazio = indefinido")
    notes.append(
        "excesso_c_medio_pct = max(0, 1 - C_real / pct_atipicos do modelo): razao de contaminations "
        "(antes rotulada P(FP|Alerta); nao e probabilidade de falso positivo); vazio = modelo sem alertas (indefinido)"
    )
    notes.append(
        "C_real exclui modelos sem contamination no config (iqr, autoencoder, tcnautoencoder: taxa observada) "
        "e modelos sem output"
    )
    notes.append("k inatingivel = nem todos os modelos com Wi definido levam prod(1 - Wi) abaixo da meta")
    notes.append(K_MODEL_WARNING)
    return notes


def _save_csv(raw: list[dict[str, Any]], notes: list[str]) -> tuple[Path, Path]:
    """CSV parseavel (sem linhas de rodape): coluna contamination numerica (NaN quando fallback) e
    contamination_from_config booleana; notas em arquivo .txt separado."""
    csv_rows = []
    for d in raw:
        csv_rows.append(
            {
                "modelo":                   d["model"],
                "reg_atipicos":             int(d["atypical_rows"]),
                "pct_atipicos":             round(d["atyp_pct"] * 100, 6),
                "no_docs_atipicos":         int(d["unique_no_doc"]),
                "pct_no_docs":              round(d["unique_no_doc_pct"] * 100, 4),
                "contamination":            float(d["contamination"]) if d["from_config"] else float("nan"),
                "contamination_from_config": bool(d["from_config"]),
                "unicidade":                round(d["unicidade"] * 100, 4),
                "excesso_c_medio_pct":      _round_pct(d["excesso_c_medio"]),
                "wi_score_pct":             _round_pct(d["wi_score"]),
                "peso_em_k_pct":            _round_pct(d["peso_k"]),
            }
        )

    df = pd.DataFrame(csv_rows)
    out_path = OUTPUT_DIR / "probabilidades.csv"
    df.to_csv(out_path, sep=";", encoding="utf-8", index=False)

    notes_path = OUTPUT_DIR / "probabilidades_notas.txt"
    with open(notes_path, "w", encoding="utf-8") as fh:
        for line in notes:
            fh.write(f"{line}\n")
    return out_path, notes_path


def _compute_k_for_confidence(wi_scores: list[float], threshold: float) -> int | None:
    """Menor k (usando os melhores modelos primeiro) tal que product(1-wi) < threshold.

    None quando nem todos os modelos juntos atingem a meta (antes devolvia len(wi_scores), um k que
    NAO atinge a confianca pedida).
    """
    sorted_wi = sorted(wi_scores, reverse=True)
    product = 1.0
    for k, wi in enumerate(sorted_wi, 1):
        product *= max(0.0, 1.0 - wi)
        if product < threshold:
            return k
    return None


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _compute_dynamic_blind_k(avg_p_err: float, phi: float, target_error: float, min_voters: int) -> int:
    """k cego = max(min_voters, ceil(log(target_error / phi) / log(P_err_medio))).

    Hipoteses (ver docstring do modulo): erros independentes entre modelos com P(erro) = P_err_medio;
    phi = fracao dos alertas que sao erros (aumentar phi aumenta k). P_err_medio em {0, 1} ou
    numerador <= 0 devolvem min_voters.
    """
    p_err = _clamp01(avg_p_err)
    phi = _clamp01(phi)
    min_voters = max(1, int(min_voters))
    if p_err <= 0.0:
        return min_voters
    if p_err >= 1.0:
        return min_voters

    numerator = target_error / max(phi, 1e-12)
    if numerator <= 0.0:
        return min_voters

    raw_k = math.log(numerator) / math.log(p_err)
    if not math.isfinite(raw_k):
        return min_voters
    return max(min_voters, int(math.ceil(raw_k)))


def _print_table(rows: list[dict[str, str]], col_widths: dict[str, int]) -> None:
    sep = "+" + "+".join("-" * (w + 2) for w in col_widths.values()) + "+"
    hdr = "| " + " | ".join(k.center(w) for k, w in col_widths.items()) + " |"
    print(sep)
    print(hdr)
    print(sep.replace("-", "="))
    for row in rows:
        cells = []
        for col, w in col_widths.items():
            val = row.get(col, "")
            cells.append(val.ljust(w) if col == "modelo" else val.rjust(w))
        print("| " + " | ".join(cells) + " |")
    print(sep)


if __name__ == "__main__":
    main()
