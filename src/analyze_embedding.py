from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import base64
import io
import json
import traceback
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD

from config import IK_MIN_LANCAMENTOS, IK_N_ESTIMATORS, IK_PSI, IK_PSI_MIN, IK_RANDOM_STATE
from helpers import get_general_logger, log_execution_event
from paths import ANALYZE_DIR, PANEL_TEST_PATH, PANEL_TRAIN_PATH
# Mesmas funcoes do treino (paineis train+test, perfis, feature map, psi, chaves, centralizacao,
# overlap com empates e limiares): a analise avalia exatamente o mapa que train_embedding_ik.py comprime.
from train_embedding_ik import (
    CUMVAR_MIN,
    OVERLAP_MIN,
    SCALAR_FEATURES,
    SVD_CENTERED,
    _build_ik_feature_map,
    _center_feature_map,
    _check_informative_map,
    _compute_entity_profiles,
    _is_distance_degenerate,
    _knn_membership,
    _load_panel,
    _membership_overlap,
    _pairwise_euclidean,
    _prepare_reference_keys,
    _resolve_psi,
    _warn,
)


KNN_SAMPLE_SIZE = 2_000
KNN_NEIGHBORS = 10
K_CANDIDATES = [3, 5, 7, 10, 12, 15, 20, 25, 30]
OUTPUT_DIR = ANALYZE_DIR


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    df = _load_panel()
    n_train = int(df.attrs.get("n_train", len(df)))
    n_test = int(df.attrs.get("n_test", 0))
    df = _prepare_reference_keys(df)

    profiles_account, ids_acc, excl_acc = _compute_entity_profiles(
        df=df,
        group_col="no_conta_5d",
        scalar_features=SCALAR_FEATURES,
        min_lancamentos=IK_MIN_LANCAMENTOS,
    )
    profiles_unit, ids_unit, excl_unit = _compute_entity_profiles(
        df=df,
        group_col="area_depto",
        scalar_features=SCALAR_FEATURES,
        min_lancamentos=IK_MIN_LANCAMENTOS,
    )

    # psi resolvido por tipo de entidade, como no treino (fracao -> [IK_PSI_MIN, n]; absoluto -> <= n)
    psi_acc = _resolve_psi(IK_PSI, len(ids_acc))
    psi_unit = _resolve_psi(IK_PSI, len(ids_unit))

    fm_account, partitions_account = _build_ik_feature_map(
        profiles=profiles_account,
        n_estimators=IK_N_ESTIMATORS,
        psi=psi_acc,
        random_state=IK_RANDOM_STATE,
    )
    fm_unit, partitions_unit = _build_ik_feature_map(
        profiles=profiles_unit,
        n_estimators=IK_N_ESTIMATORS,
        psi=psi_unit,
        random_state=IK_RANDOM_STATE,
    )

    # Mapa degenerado (todas as particoes degeneradas) -> ValueError, como no treino.
    deg_acc = int(sum(1 for _, _, ref_side in partitions_account if int(ref_side) == -1))
    deg_unit = int(sum(1 for _, _, ref_side in partitions_unit if int(ref_side) == -1))
    _check_informative_map(fm_account, label="contas", psi=psi_acc, n_degenerate=deg_acc)
    _check_informative_map(fm_unit, label="areas", psi=psi_unit, n_degenerate=deg_unit)

    k_eff_acc = _effective_k_candidates(K_CANDIDATES, fm_account.shape[0], IK_N_ESTIMATORS)
    k_eff_unit = _effective_k_candidates(K_CANDIDATES, fm_unit.shape[0], IK_N_ESTIMATORS)

    if not k_eff_acc:
        raise ValueError("Sem k_candidates validos para contas; n_entities_included muito baixo.")
    if not k_eff_unit:
        raise ValueError("Sem k_candidates validos para areas; n_entities_included muito baixo.")

    var_acc = _criterion_variance(fm_account, k_eff_acc, IK_RANDOM_STATE)
    knn_acc = _criterion_knn_overlap(
        fm_account,
        k_eff_acc,
        KNN_SAMPLE_SIZE,
        KNN_NEIGHBORS,
        IK_RANDOM_STATE,
    )

    var_unit = _criterion_variance(fm_unit, k_eff_unit, IK_RANDOM_STATE)
    knn_unit = _criterion_knn_overlap(
        fm_unit,
        k_eff_unit,
        KNN_SAMPLE_SIZE,
        KNN_NEIGHBORS,
        IK_RANDOM_STATE,
    )

    accounts_block = _build_entity_block(
        n_total=df["no_conta_5d"].nunique(dropna=False),
        n_included=len(ids_acc),
        n_excluded=len(excl_acc),
        var=var_acc,
        knn=knn_acc,
    )
    units_block = _build_entity_block(
        n_total=df["area_depto"].nunique(dropna=False),
        n_included=len(ids_unit),
        n_excluded=len(excl_unit),
        var=var_unit,
        knn=knn_unit,
    )

    elbow_acc = accounts_block["elbow_consensus"]
    elbow_unit = units_block["elbow_consensus"]
    if elbow_acc is None or elbow_unit is None:
        raise ValueError("Nao foi possivel determinar elbow de contas e areas")

    recommended_k = int(max(int(elbow_acc), int(elbow_unit)))

    rec_cum_acc = _get_metric_at_k(accounts_block["criterion_variance"], "cumvar", recommended_k)
    rec_ov_acc = _get_metric_at_k(accounts_block["criterion_knn_overlap"], "overlap_at_10", recommended_k)
    rec_cum_unit = _get_metric_at_k(units_block["criterion_variance"], "cumvar", recommended_k)
    rec_ov_unit = _get_metric_at_k(units_block["criterion_knn_overlap"], "overlap_at_10", recommended_k)

    acceptance_criteria_met = bool(
        (rec_cum_acc is not None and rec_ov_acc is not None and rec_cum_acc >= CUMVAR_MIN and rec_ov_acc >= OVERLAP_MIN)
        and (rec_cum_unit is not None and rec_ov_unit is not None and rec_cum_unit >= CUMVAR_MIN and rec_ov_unit >= OVERLAP_MIN)
    )

    for label, metric, value, limit in (
        ("contas", "cumvar", rec_cum_acc, CUMVAR_MIN),
        ("contas", "overlap@10", rec_ov_acc, OVERLAP_MIN),
        ("areas", "cumvar", rec_cum_unit, CUMVAR_MIN),
        ("areas", "overlap@10", rec_ov_unit, OVERLAP_MIN),
    ):
        if value is not None and value < limit:
            _warn(
                f"{label} {metric} abaixo do limiar no k recomendado ({recommended_k}): {value:.4f}",
                executed_file=__file__,
                process_step="analyze_embedding - aviso",
            )

    analysis = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "painel_train_path": str(PANEL_TRAIN_PATH),
        "painel_test_path": str(PANEL_TEST_PATH),
        "n_lancamentos_treino": int(len(df)),
        "n_lancamentos_train": n_train,
        "n_lancamentos_test": n_test,
        "params": {
            "ik_n_estimators": IK_N_ESTIMATORS,
            "psi_config": float(IK_PSI),
            "psi_min": int(IK_PSI_MIN),
            "psi_effective_accounts": int(psi_acc),
            "psi_effective_units": int(psi_unit),
            "ik_random_state": IK_RANDOM_STATE,
            "ik_min_lancamentos": IK_MIN_LANCAMENTOS,
            "svd_centered": bool(SVD_CENTERED),
            "cumvar_min": float(CUMVAR_MIN),
            "overlap_min": float(OVERLAP_MIN),
            "knn_sample_size": KNN_SAMPLE_SIZE,
            "knn_neighbors": KNN_NEIGHBORS,
            "k_candidates": K_CANDIDATES,
        },
        "accounts": {
            **accounts_block,
            "k_candidates_effective": k_eff_acc,
            "n_partitions_degenerate": deg_acc,
            "fraction_degenerate": round(float(deg_acc) / float(IK_N_ESTIMATORS), 4),
        },
        "units": {
            **units_block,
            "k_candidates_effective": k_eff_unit,
            "n_partitions_degenerate": deg_unit,
            "fraction_degenerate": round(float(deg_unit) / float(IK_N_ESTIMATORS), 4),
        },
        "recommendation": {
            "accounts_elbow_consensus": int(elbow_acc),
            "units_elbow_consensus": int(elbow_unit),
            "ik_embedding_dim_suggested": int(recommended_k),
            "rule_used": "max(account_elbow_consensus, unit_elbow_consensus)",
            "rationale": (
                f"Elbow contas={elbow_acc}; areas={elbow_unit}. "
                f"Regra conservadora global=max -> {recommended_k}."
            ),
            "acceptance_criteria_met": acceptance_criteria_met,
        },
    }

    analysis_json = _save_analysis_json(analysis, timestamp)
    html_report = _generate_html_report(analysis, timestamp)
    decisions_template = _save_decisions_template(analysis, timestamp)

    print(f"\nRecomendacao: IK_EMBEDDING_DIM = {recommended_k}")
    print(f"JSON: {analysis_json}")
    print(f"HTML: {html_report}")
    print(f"Template: {decisions_template}")


def _effective_k_candidates(k_candidates: list[int], n_entities: int, n_estimators: int) -> list[int]:
    eff = [
        int(k)
        for k in k_candidates
        if 1 < int(k) < int(n_entities) and int(k) <= int(n_estimators)
    ]
    eff = sorted(set(eff))

    # Fallback para datasets reduzidos (ex.: E2E mock): quando nao houver
    # candidato valido e houver ao menos 3 entidades, usar k=2.
    if not eff and int(n_entities) >= 3 and int(n_estimators) >= 2:
        eff = [2]

    if eff != sorted(set(int(k) for k in k_candidates)):
        print(
            "INFO: k_candidates reduzidos para limites efetivos "
            f"(n_entities={n_entities}, n_estimators={n_estimators}): {eff}"
        )
    return eff


def _criterion_variance(
    feature_map: np.ndarray,
    k_candidates: list[int],
    random_state: int,
) -> dict[str, Any]:
    if feature_map.shape[0] == 0:
        return {
            "k_candidates": [],
            "cumvar": [],
            "delta": [],
            "singular_normalized": [],
            "elbow_k": None,
            "elbow_cumvar": None,
        }

    max_k = int(max(k_candidates))
    svd = TruncatedSVD(n_components=max_k, random_state=int(random_state))
    with warnings.catch_warnings():
        # Em mapas degenerados, o sklearn pode emitir RuntimeWarning por variancia total zero.
        warnings.filterwarnings(
            "ignore",
            message=r".*(divide by zero|invalid value encountered in divide).*",
            category=RuntimeWarning,
            module=r"sklearn\.decomposition\._truncated_svd",
        )
        # Mesmo pre-processamento do treino (centralizacao -> PCA).
        svd.fit(_center_feature_map(feature_map) if SVD_CENTERED else feature_map)

    explained = np.asarray(svd.explained_variance_ratio_, dtype=np.float64)
    explained = np.nan_to_num(explained, nan=0.0, posinf=0.0, neginf=0.0)
    singular = np.asarray(svd.singular_values_, dtype=np.float64)
    singular = np.nan_to_num(singular, nan=0.0, posinf=0.0, neginf=0.0)
    cum = np.cumsum(explained)

    sv0 = float(singular[0]) if singular.size > 0 else 1.0
    if sv0 <= 0.0:
        singular_norm = np.ones_like(singular)
    else:
        singular_norm = singular / sv0

    if singular_norm.size >= 4:
        # Joelho = ponto de maxima curvatura da queda dos singulares normalizados
        # (curva decrescente e convexa: 2a diferenca positiva; o maximo marca a
        # transicao entre a queda rapida e a cauda plana). d2[i] esta centrado na
        # componente i+1 (0-based), ou seja, k = i+2 componentes.
        d2 = np.diff(np.diff(singular_norm))
        window = min(len(d2), 35)
        elbow_raw = int(np.argmax(d2[:window]) + 2)
    else:
        elbow_raw = int(max_k)

    elbow_k = min(k_candidates, key=lambda k: abs(int(k) - int(elbow_raw)))
    elbow_cumvar = float(cum[int(elbow_k) - 1])

    return {
        "k_candidates": [int(k) for k in k_candidates],
        "cumvar": [float(cum[int(k) - 1]) for k in k_candidates],
        "delta": [float(explained[int(k) - 1]) for k in k_candidates],
        "singular_normalized": [float(x) for x in singular_norm.tolist()],
        "elbow_k": int(elbow_k),
        "elbow_cumvar": float(elbow_cumvar),
    }


def _moving_average_3(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    kernel = np.array([1.0, 1.0, 1.0], dtype=np.float64) / 3.0
    return np.convolve(arr, kernel, mode="same")


def _criterion_knn_overlap(
    feature_map: np.ndarray,
    k_candidates: list[int],
    sample_size: int,
    n_neighbors: int,
    random_state: int,
) -> dict[str, Any]:
    n_entities = int(feature_map.shape[0])
    if n_entities <= 2:
        return {
            "k_candidates": [int(k) for k in k_candidates],
            "overlap_at_10": [0.0 for _ in k_candidates],
            "overlap_at_5": [0.0 for _ in k_candidates],
            "overlap_at_1": [0.0 for _ in k_candidates],
            "deltas_raw": [],
            "elbow_k": (int(k_candidates[0]) if k_candidates else None),
            "sample_size_used": n_entities,
            "n_neighbors_used": 0,
        }

    rng = np.random.default_rng(int(random_state))
    sample_size_used = min(int(sample_size), n_entities)
    sample_idx = rng.choice(n_entities, size=sample_size_used, replace=False)
    X = feature_map[sample_idx, :]
    # SVD sobre o mapa centralizado, como no treino (vizinhanca original em X).
    X_svd = _center_feature_map(X) if SVD_CENTERED else X

    n_neighbors_eff = min(int(n_neighbors), sample_size_used - 1)
    if n_neighbors_eff != int(n_neighbors):
        print(
            "INFO: KNN_NEIGHBORS reduzido para sample efetivo: "
            f"original={n_neighbors}; usado={n_neighbors_eff}"
        )

    # Vizinhancas com empates tratados (mesma medida do treino): distancias iguais nao
    # produzem overlap artificial pela ordem de desempate.
    tops = sorted({n_neighbors_eff, min(5, n_neighbors_eff), min(1, n_neighbors_eff)})
    d_orig = _pairwise_euclidean(X)
    degenerate = _is_distance_degenerate(d_orig)
    p_orig = {top: _knn_membership(d_orig, top) for top in tops}

    overlap10: list[float] = []
    overlap5: list[float] = []
    overlap1: list[float] = []

    for k in k_candidates:
        if degenerate:
            overlap_by_top = {top: float("nan") for top in tops}
        else:
            svd = TruncatedSVD(n_components=int(k), random_state=int(random_state))
            d_k = _pairwise_euclidean(svd.fit_transform(X_svd))
            overlap_by_top = {top: _membership_overlap(p_orig[top], _knn_membership(d_k, top), top) for top in tops}
        overlap10.append(overlap_by_top[n_neighbors_eff])
        overlap5.append(overlap_by_top[min(5, n_neighbors_eff)])
        overlap1.append(overlap_by_top[min(1, n_neighbors_eff)])

    deltas_raw: list[float] = []
    if len(k_candidates) >= 2:
        deltas = np.diff(np.asarray(overlap10, dtype=np.float64))
        deltas_raw = [float(x) for x in deltas.tolist()]
        deltas_smooth = _moving_average_3(deltas)
        elbow_idx = int(np.argmax(deltas_smooth)) + 1
        elbow_k = int(k_candidates[elbow_idx])
    else:
        elbow_k = int(k_candidates[0])

    return {
        "k_candidates": [int(k) for k in k_candidates],
        "overlap_at_10": [float(x) for x in overlap10],
        "overlap_at_5": [float(x) for x in overlap5],
        "overlap_at_1": [float(x) for x in overlap1],
        "deltas_raw": deltas_raw,
        "elbow_k": elbow_k,
        "sample_size_used": int(sample_size_used),
        "n_neighbors_used": int(n_neighbors_eff),
    }


def _get_metric_at_k(metric: dict[str, Any], series_key: str, k: int) -> float | None:
    ks = metric.get("k_candidates", [])
    values = metric.get(series_key, [])
    if not isinstance(ks, list) or not isinstance(values, list):
        return None
    for idx, item_k in enumerate(ks):
        if int(item_k) == int(k):
            return float(values[idx])
    return None


def _consensus_elbow(variance: dict[str, Any], knn: dict[str, Any]) -> dict[str, Any]:
    v = variance.get("elbow_k")
    k = knn.get("elbow_k")
    if v is None and k is None:
        return {"variance_elbow": None, "knn_elbow": None, "consensus": None}
    if v is None:
        k_int = int(k) if k is not None else None
        return {"variance_elbow": None, "knn_elbow": k_int, "consensus": k_int}
    if k is None:
        v_int = int(v) if v is not None else None
        return {"variance_elbow": v_int, "knn_elbow": None, "consensus": v_int}
    return {
        "variance_elbow": int(v),
        "knn_elbow": int(k),
        "consensus": int(max(int(v), int(k))),
    }


def _plot_variance_panel(entity_label: str, criterion: dict[str, Any]) -> str:
    ks = np.asarray(criterion.get("k_candidates", []), dtype=np.int64)
    cumvar = np.asarray(criterion.get("cumvar", []), dtype=np.float64)
    delta = np.asarray(criterion.get("delta", []), dtype=np.float64)
    elbow_k = criterion.get("elbow_k")

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()

    if ks.size > 0:
        ax1.plot(ks, cumvar, color="#1f77b4", marker="o", linewidth=1.8, label="cumvar")
        ax2.bar(ks, delta, color="#999999", alpha=0.35, width=1.2, label="delta")
        if elbow_k is not None:
            ax1.axvline(float(elbow_k), color="#d62728", linestyle="--", linewidth=1.5)
        ax1.axhline(CUMVAR_MIN, color="#2ca02c", linestyle="--", linewidth=1.2)

    ax1.set_title(f"{entity_label} - Criterio 1 (Variancia)")
    ax1.set_xlabel("k")
    ax1.set_ylabel("variancia acumulada")
    ax2.set_ylabel("delta componente")
    ax1.grid(alpha=0.25)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _plot_knn_panel(entity_label: str, criterion: dict[str, Any]) -> str:
    ks = np.asarray(criterion.get("k_candidates", []), dtype=np.int64)
    ov10 = np.asarray(criterion.get("overlap_at_10", []), dtype=np.float64)
    ov5 = np.asarray(criterion.get("overlap_at_5", []), dtype=np.float64)
    ov1 = np.asarray(criterion.get("overlap_at_1", []), dtype=np.float64)
    elbow_k = criterion.get("elbow_k")

    fig, ax = plt.subplots(figsize=(10, 4))
    if ks.size > 0:
        ax.plot(ks, ov10, color="#1f77b4", marker="o", linewidth=1.8, label="overlap@10")
        ax.plot(ks, ov5, color="#ff7f0e", marker="o", linewidth=1.4, label="overlap@5")
        ax.plot(ks, ov1, color="#2ca02c", marker="o", linewidth=1.2, label="overlap@1")
        if elbow_k is not None:
            ax.axvline(float(elbow_k), color="#d62728", linestyle="--", linewidth=1.5)
        ax.axhline(OVERLAP_MIN, color="#2ca02c", linestyle="--", linewidth=1.2)

    ax.set_title(f"{entity_label} - Criterio 2 (kNN overlap)")
    ax.set_xlabel("k")
    ax.set_ylabel("overlap")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _save_analysis_json(analysis: dict[str, Any], timestamp: str) -> Path:
    output_path = OUTPUT_DIR / f"embedding_size_analysis_{timestamp}.json"
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(analysis, fp, indent=2, ensure_ascii=True)
    return output_path


def _generate_html_report(analysis: dict[str, Any], timestamp: str) -> Path:
    output_path = OUTPUT_DIR / f"embedding_size_report_{timestamp}.html"

    acc_var_img = _plot_variance_panel("Contas", analysis["accounts"]["criterion_variance"])
    acc_knn_img = _plot_knn_panel("Contas", analysis["accounts"]["criterion_knn_overlap"])
    unit_var_img = _plot_variance_panel("Areas", analysis["units"]["criterion_variance"])
    unit_knn_img = _plot_knn_panel("Areas", analysis["units"]["criterion_knn_overlap"])

    html = f"""
<!DOCTYPE html>
<html lang=\"pt-BR\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Embedding Size Analysis - {timestamp}</title>
  <style>
    body {{ font-family: 'Segoe UI', Tahoma, sans-serif; margin: 20px; color: #222; background: #f8f9fb; }}
    .box {{ background: #fff; border: 1px solid #d5dbe6; border-radius: 8px; padding: 12px; margin: 12px 0; }}
    table {{ border-collapse: collapse; width: 100%; background: #fff; }}
    th, td {{ border: 1px solid #d7dce5; padding: 6px 8px; text-align: left; font-size: 13px; }}
    th {{ background: #f0f3f8; }}
    img {{ width: 100%; max-width: 1100px; border: 1px solid #d5dbe6; border-radius: 8px; }}
  </style>
</head>
<body>
  <h1>Embedding Size Analysis</h1>
  <div class=\"box\">
    <p><strong>Generated at:</strong> {analysis['generated_at']}</p>
    <p><strong>Paineis (train + test):</strong> {analysis['painel_train_path']} + {analysis.get('painel_test_path', '')}</p>
    <p><strong>n_lancamentos_treino (train + test):</strong> {analysis['n_lancamentos_treino']}</p>
  </div>

  <h2>Sumario</h2>
  <table>
    <thead>
      <tr>
        <th>Entidade</th>
        <th>n_total</th>
        <th>n_included</th>
        <th>n_excluded_rare</th>
        <th>elbow_consensus</th>
        <th>quality_ok</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>accounts</td>
        <td>{analysis['accounts']['n_total']}</td>
        <td>{analysis['accounts']['n_included']}</td>
        <td>{analysis['accounts']['n_excluded_rare']}</td>
        <td>{analysis['accounts']['elbow_consensus']}</td>
        <td>{analysis['accounts']['quality_ok']}</td>
      </tr>
      <tr>
        <td>units</td>
        <td>{analysis['units']['n_total']}</td>
        <td>{analysis['units']['n_included']}</td>
        <td>{analysis['units']['n_excluded_rare']}</td>
        <td>{analysis['units']['elbow_consensus']}</td>
        <td>{analysis['units']['quality_ok']}</td>
      </tr>
    </tbody>
  </table>

  <h2>Contas</h2>
  <img alt=\"accounts-variance\" src=\"data:image/png;base64,{acc_var_img}\" />
  <img alt=\"accounts-knn\" src=\"data:image/png;base64,{acc_knn_img}\" />

  <h2>Areas</h2>
  <img alt=\"units-variance\" src=\"data:image/png;base64,{unit_var_img}\" />
  <img alt=\"units-knn\" src=\"data:image/png;base64,{unit_knn_img}\" />

  <h2>Notas Metodologicas</h2>
  <ul>
    <li>Feature map e binario: um corte alinhado a um eixo por estimador (psi define o intervalo do limiar); colunas degeneradas recebem 0.5.</li>
    <li>Criterio 1 avalia compressao por variancia acumulada da SVD sobre o mapa centralizado (PCA), como no treino.</li>
    <li>Criterio 2 avalia preservacao de vizinhanca no espaco comprimido (overlap esperado com empates divididos entre os pontos empatados).</li>
    <li>Perfis calculados sobre painel_train + painel_test, a mesma base do treino dos dicts IK.</li>
    <li>Recomendacao final usa k global conservador: max(elbow_contas, elbow_areas).</li>
  </ul>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as fp:
        fp.write(html)
    return output_path


def _save_decisions_template(analysis: dict[str, Any], timestamp: str) -> Path:
    output_path = OUTPUT_DIR / f"embedding_decisions_template_{timestamp}.json"
    rec = analysis["recommendation"]
    acc_metrics = analysis.get("accounts", {}).get("quality_metrics_at_consensus", {})
    acc_cumvar = acc_metrics.get("cumvar")
    acc_overlap10 = acc_metrics.get("overlap_at_10")

    acc_cumvar_text = f"{float(acc_cumvar):.2f}" if acc_cumvar is not None else "n/a"
    acc_overlap10_text = f"{float(acc_overlap10):.2f}" if acc_overlap10 is not None else "n/a"

    # Caminho absoluto: set_embedding compara com o arquivo selecionado por caminho canonico.
    analysis_file = (OUTPUT_DIR / f"embedding_size_analysis_{timestamp}.json").resolve()
    payload = {
        "_metadata": {
            "analysis_file": str(analysis_file),
            "analyst": "<PREENCHER>",
            "decision_date": "<PREENCHER>",
            "justification": "<PREENCHER>",
            "approved": False,
        },
        "ik_embedding_dim": int(rec["ik_embedding_dim_suggested"]),
        "justification": (
            f"Elbow contas={rec['accounts_elbow_consensus']}, areas={rec['units_elbow_consensus']}. "
            f"Regra global=max -> {rec['ik_embedding_dim_suggested']}. "
            f"Metricas em contas no consenso: cumvar={acc_cumvar_text}, overlap@10={acc_overlap10_text}. "
            "<PREENCHER>"
        ),
    }
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=True)
    return output_path


def _build_entity_block(
    *,
    n_total: int,
    n_included: int,
    n_excluded: int,
    var: dict[str, Any],
    knn: dict[str, Any],
) -> dict[str, Any]:
    consensus = _consensus_elbow(var, knn)
    k_consensus = consensus["consensus"]

    cum_at_k = _get_metric_at_k(var, "cumvar", int(k_consensus)) if k_consensus is not None else None
    ov10_at_k = _get_metric_at_k(knn, "overlap_at_10", int(k_consensus)) if k_consensus is not None else None

    quality_ok = bool(
        (cum_at_k is not None)
        and (ov10_at_k is not None)
        and (float(cum_at_k) >= CUMVAR_MIN)
        and (float(ov10_at_k) >= OVERLAP_MIN)
    )

    return {
        "n_total": int(n_total),
        "n_included": int(n_included),
        "n_excluded_rare": int(n_excluded),
        "criterion_variance": var,
        "criterion_knn_overlap": knn,
        "elbow_consensus": k_consensus,
        "quality_ok": quality_ok,
        "quality_metrics_at_consensus": {
            "cumvar": cum_at_k,
            "overlap_at_10": ov10_at_k,
        },
    }


if __name__ == "__main__":
    logger = get_general_logger(__file__)
    step_start = datetime.now()
    result = "ok"
    try:
        main()
    except Exception as exc:
        result = f"erro: {type(exc).__name__}: {exc}"
        raise
    finally:
        step_end = datetime.now()
        if result != "ok":
            result = f"{result} | traceback={traceback.format_exc()}"
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step="analyze_embedding - pipeline completo",
            start_time=step_start,
            end_time=step_end,
            result=result,
        )
