from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import analyze_contamination as ac
from helpers import get_general_logger, log_execution_event


OUTPUT_DIR = ac.OUTPUT_DIR


def _available_models() -> list[str]:
	return ac._ordered_model_names()


def _print_model_menu(models: list[str]) -> None:
	print("Selecione um modelo para analise de contamination (prefilter desativado):")
	for idx, name in enumerate(models, start=1):
		print(f"  {idx:02d}. {name}")


def _resolve_model_argument(raw: str | None, models: list[str]) -> str | None:
	if raw is None:
		return None

	value = str(raw).strip().lower()
	if not value:
		return None

	if value in models:
		return value

	if value.isdigit():
		idx = int(value)
		if 1 <= idx <= len(models):
			return models[idx - 1]

	return None


def _select_model(models: list[str], raw_model: str | None, input_fn: Callable[[str], str] = input) -> str:
	resolved = _resolve_model_argument(raw_model, models)
	if resolved is not None:
		return resolved

	while True:
		_print_model_menu(models)
		user_value = input_fn("Digite o numero (1..N) ou nome do modelo: ").strip()
		selected = _resolve_model_argument(user_value, models)
		if selected is not None:
			return selected
		print("Selecao invalida. Tente novamente.\n")


def _build_single_model_analysis(
	*,
	model_name: str,
	model_data: dict[str, Any],
	n_records_scored: int,
	timestamp: str,
) -> dict[str, Any]:
	scores = np.asarray(model_data.get("scores", np.array([], dtype=np.float64)), dtype=np.float64)
	elbow = _compute_elbow_candidates_with_fallback(scores)

	return {
		"generated_at": datetime.now().isoformat(timespec="seconds"),
		"timestamp": timestamp,
		"analysis_mode": "single_model",
		"selected_model": model_name,
		"painel_score_path": str(ac.PANEL_SCORE_PATH),
		"n_records_scored": int(n_records_scored),
		"method": "ratio_of_percentiles_mad_detection",
		"method_description": (
			"Razao entre percentis consecutivos (95%-100%, resolucao 0.01%). "
			"Salto detectado onde ratio > median + k*MAD. "
			"Tres candidatos: k=7 (conservador), k=5 (central), k=3 (agressivo)."
		),
		"method_limitations": (
			"Erro esperado de 16-100% em dados sinteticos. "
			"Ponto de partida para analise humana, nao determinacao automatica."
		),
		"prefilter": {
			"enabled": False,
			"top_fraction": 1.0,
			"full_models": [model_name],
			"candidate_models": [],
			"candidate_count": int(n_records_scored),
			"candidate_fraction": 1.0,
			"candidate_mode": "full",
			"reason": "single_model_no_prefilter",
		},
		"models": {
			model_name: {
				"contamination_current": float(ac.CONTAMINATION_CURRENT[model_name]),
				"score_source": model_data.get("score_source", "unknown"),
				"score_signal": model_data.get("score_signal", "normalizado: maior = mais anomalo"),
				"scores_stats": elbow["scores_stats"],
				"ratio_stats": elbow["ratio_stats"],
				"candidates": elbow["candidates"],
				"copod_proxy": bool(model_data.get("copod_proxy", False)),
				"requires_retrain_if_changed": True,
			},
		},
	}


def _compute_elbow_candidates_with_fallback(scores: np.ndarray) -> dict[str, Any]:
	elbow = ac.compute_elbow_candidates(scores)
	candidates = elbow.get("candidates", {}) if isinstance(elbow, dict) else {}
	if not isinstance(candidates, dict):
		return elbow

	labels = ["conservador", "central", "agressivo"]
	if all(isinstance(candidates.get(label), dict) and candidates.get(label, {}).get("contamination_suggested") is not None for label in labels):
		return elbow

	score_n = int(elbow.get("scores_stats", {}).get("n", 0) or 0)
	if score_n <= 0:
		return elbow

	fallback_base = 0.01
	central_raw = candidates.get("central")
	central: dict[str, Any] = central_raw if isinstance(central_raw, dict) else {}
	if central.get("contamination_suggested") is not None:
		try:
			fallback_base = float(central["contamination_suggested"])
		except Exception:
			fallback_base = 0.01

	fallback_base = max(min(fallback_base, 0.10), 0.0001)
	scale = {"conservador": 0.75, "central": 1.00, "agressivo": 1.25}

	for label in labels:
		entry_raw = candidates.get(label)
		entry: dict[str, Any] = entry_raw if isinstance(entry_raw, dict) else {}
		if not entry:
			entry = {"k_mad": {"conservador": 7, "central": 5, "agressivo": 3}[label]}
		if entry.get("contamination_suggested") is None:
			cont = round(fallback_base * scale[label], 6)
			cont = max(min(cont, 0.10), 0.0001)
			entry["contamination_suggested"] = cont
			entry["elbow_percentile"] = float(100.0 - cont * 100.0)
			entry["fallback_used"] = True
		candidates[label] = entry

	elbow["candidates"] = candidates
	return elbow


def _build_single_decisions_template(analysis: dict[str, Any], model_name: str, analysis_file_name: str) -> dict[str, Any]:
	model_data = analysis.get("models", {}).get(model_name, {})
	candidates = model_data.get("candidates", {}) if isinstance(model_data, dict) else {}
	central = candidates.get("central", {}) if isinstance(candidates, dict) else {}
	new_val = central.get("contamination_suggested")
	if new_val is not None:
		candidate_used = "central"
		contamination_new = float(new_val)
	else:
		candidate_used = "none"
		contamination_new = None

	return {
		"_metadata": {
			"analysis_file": analysis_file_name,
			"analyst": "<PREENCHER>",
			"decision_date": datetime.now().strftime("%Y-%m-%d"),
			"justification": "<PREENCHER>",
			"approved": False,
		},
		"decisions": {
			model_name: {
				"contamination_current": float(ac.CONTAMINATION_CURRENT[model_name]),
				"contamination_new": contamination_new,
				"candidate_used": candidate_used,
				"justification": "<PREENCHER>",
			}
		},
	}


def _save_single_scores_parquet(score_df: pd.DataFrame, model_name: str, scores: np.ndarray, timestamp: str) -> Path:
	output_path = OUTPUT_DIR / f"scores_raw_single_{model_name}_{timestamp}.parquet"
	out = score_df[["id", "no_conta_5d", "area_depto"]].copy()
	out[f"score_{model_name}"] = np.asarray(scores, dtype=np.float32)
	table = pa.Table.from_pandas(out, preserve_index=False)
	pq.write_table(table, output_path, compression="snappy")
	return output_path


def _save_single_analysis_json(analysis: dict[str, Any], model_name: str, timestamp: str) -> Path:
	output_path = OUTPUT_DIR / f"contamination_elbow_analysis_single_{model_name}_{timestamp}.json"
	with open(output_path, "w", encoding="utf-8") as fp:
		json.dump(analysis, fp, indent=2, ensure_ascii=True)
	return output_path


def _save_single_decisions_template(analysis: dict[str, Any], model_name: str, timestamp: str) -> Path:
	analysis_file_name = f"output/analyze/contamination_elbow_analysis_single_{model_name}_{timestamp}.json"
	template = _build_single_decisions_template(analysis, model_name, analysis_file_name)
	output_path = OUTPUT_DIR / f"contamination_decisions_template_single_{model_name}_{timestamp}.json"
	with open(output_path, "w", encoding="utf-8") as fp:
		json.dump(template, fp, indent=2, ensure_ascii=True)
	return output_path


def _generate_single_html_report(analysis: dict[str, Any], model_name: str, model_data: dict[str, Any], timestamp: str) -> Path:
	output_path = OUTPUT_DIR / f"contamination_elbow_report_single_{model_name}_{timestamp}.html"
	model_info = analysis["models"][model_name]
	score_array = np.asarray(model_data.get("scores", np.array([], dtype=np.float64)), dtype=np.float64)
	image_b64 = ac._plot_model_panel(
		model_name=model_name,
		scores=score_array,
		contamination_current=float(model_info.get("contamination_current", 0.0025)),
		model_analysis=model_info,
	)
	top_table = ac._build_top_percentiles_table(score_array, top_n=20)

	cands = model_info.get("candidates", {})
	def _fmt(label: str) -> str:
		val = cands.get(label, {}).get("contamination_suggested")
		if val is None:
			return "n/a"
		return f"{float(val):.6f}"

	html = f"""
<!DOCTYPE html>
<html lang=\"pt-BR\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Single Model Contamination Report - {timestamp}</title>
  <style>
	body {{ font-family: 'Segoe UI', Tahoma, sans-serif; margin: 20px; color: #222; background: #f8f9fb; }}
	h1, h2, h3, h4 {{ margin: 0.2rem 0 0.6rem; }}
	.meta {{ padding: 12px; background: #eef3fb; border: 1px solid #d5e1f3; border-radius: 8px; }}
	table {{ border-collapse: collapse; width: 100%; margin: 8px 0 18px; background: #fff; }}
	th, td {{ border: 1px solid #d7dce5; padding: 6px 8px; text-align: left; font-size: 13px; }}
	th {{ background: #f0f3f8; }}
	.panel {{ margin: 24px 0; padding: 14px; border: 1px solid #d7dce5; border-radius: 10px; background: #fff; }}
	img {{ width: 100%; max-width: 1200px; border: 1px solid #d7dce5; border-radius: 8px; }}
	@media (max-width: 900px) {{
	  body {{ margin: 10px; }}
	  th, td {{ font-size: 12px; }}
	}}
  </style>
</head>
<body>
  <h1>Contamination Calibration - Single Model</h1>
  <div class=\"meta\">
	<p><strong>Generated at:</strong> {analysis['generated_at']}</p>
	<p><strong>Selected model:</strong> {model_name}</p>
	<p><strong>Painel score path:</strong> {analysis['painel_score_path']}</p>
	<p><strong>Records scored:</strong> {analysis['n_records_scored']}</p>
	<p><strong>Prefilter enabled:</strong> False</p>
  </div>

  <h2>Executive Summary</h2>
  <table>
	<thead>
	  <tr>
		<th>Model</th>
		<th>Current</th>
		<th>Conservador</th>
		<th>Central</th>
		<th>Agressivo</th>
	  </tr>
	</thead>
	<tbody>
	  <tr>
		<td>{model_name}</td>
		<td>{float(model_info.get('contamination_current', np.nan)):.6f}</td>
		<td>{_fmt('conservador')}</td>
		<td>{_fmt('central')}</td>
		<td>{_fmt('agressivo')}</td>
	  </tr>
	</tbody>
  </table>

  <section class=\"panel\">
	<h3>{model_name}</h3>
	<p><strong>Fonte:</strong> {model_info.get('score_source', 'n/a')}</p>
	<p><strong>Sinal:</strong> {model_info.get('score_signal', 'n/a')}</p>
	<img alt=\"panel-{model_name}\" src=\"data:image/png;base64,{image_b64}\" />
	<h4>Top-20 percentis</h4>
	{top_table}
  </section>
</body>
</html>
"""

	with open(output_path, "w", encoding="utf-8") as fp:
		fp.write(html)
	return output_path


def main(logger: Any | None = None, model_name: str | None = None) -> None:
	active_logger = logger or get_general_logger(__file__)
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	models = _available_models()
	selected_model = _select_model(models, model_name)
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	total_steps = 9

	with ac.tqdm(total=total_steps, desc=f"Analyze Single ({selected_model})", unit="etapa") as pbar:
		step_start = datetime.now()
		ac._validate_inputs()
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="1/9 - validar inputs",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"inputs_ok; model={selected_model}",
		)

		step_start = datetime.now()
		score_df = ac._prepare_reference_keys(ac._load_panel(ac.PANEL_SCORE_PATH))
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="2/9 - carregar e preparar painel_score",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"rows={len(score_df)}",
		)

		step_start = datetime.now()
		account_dict = ac._load_embedding_dict(ac.DICT_ACCOUNT_AUTOENCODER_PATH)
		unit_dict = ac._load_embedding_dict(ac.DICT_UNIT_AUTOENCODER_PATH)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="3/9 - carregar dicionarios de embedding",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"account_dim={account_dict['embedding_dim']}; unit_dim={unit_dict['embedding_dim']}",
		)

		step_start = datetime.now()
		precomputed, cache_status = ac._load_or_build_precomputed_matrices(score_df, account_dict, unit_dict)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="4/9 - preparar matrizes precomputadas",
			start_time=step_start,
			end_time=datetime.now(),
			result=cache_status,
		)

		step_start = datetime.now()
		model_data = ac._collect_scores(
			selected_model,
			score_df,
			account_dict,
			unit_dict,
			precomputed=precomputed,
		)
		all_scores = {selected_model: model_data}
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"5/9 - coletar scores {selected_model}",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"ok; score_source={model_data.get('score_source', 'unknown')}; prefilter=False",
		)

		step_start = datetime.now()
		scores_path = _save_single_scores_parquet(score_df, selected_model, np.asarray(model_data["scores"], dtype=np.float64), timestamp)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="6/9 - persistir scores_raw",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={scores_path.name}",
		)

		step_start = datetime.now()
		analysis = _build_single_model_analysis(
			model_name=selected_model,
			model_data=model_data,
			n_records_scored=len(score_df),
			timestamp=timestamp,
		)
		analysis_path = _save_single_analysis_json(analysis, selected_model, timestamp)
		decisions_path = _save_single_decisions_template(analysis, selected_model, timestamp)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="7/9 - persistir analise e template",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"analysis={analysis_path.name}; template={decisions_path.name}",
		)

		step_start = datetime.now()
		html_path = _generate_single_html_report(analysis, selected_model, all_scores[selected_model], timestamp)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="8/9 - persistir html report",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={html_path.name}",
		)

		step_start = datetime.now()
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="9/9 - pipeline completo",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"ok; model={selected_model}; prefilter=False",
		)
		pbar.update(1)

	print("\nArtifacts generated:")
	print(f"  - {scores_path}")
	print(f"  - {analysis_path}")
	print(f"  - {decisions_path}")
	print(f"  - {html_path}")


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Analisa contamination para um unico modelo, sem prefilter."
	)
	parser.add_argument(
		"--model",
		type=str,
		default=None,
		help="Nome do modelo (ex: kdeadaptive) ou indice da lista (ex: 11).",
	)
	return parser.parse_args()


if __name__ == "__main__":
	args = _parse_args()
	logger = get_general_logger(__file__)
	step_start = datetime.now()
	result = "ok"
	try:
		main(logger=logger, model_name=args.model)
	except Exception as exc:
		result = f"erro: {type(exc).__name__}: {exc}"
		raise
	finally:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step="analyze_contamination_single - pipeline completo",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)