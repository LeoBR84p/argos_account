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
	source_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
	scores = np.asarray(model_data.get("scores", np.array([], dtype=np.float64)), dtype=np.float64)
	elbow = ac.compute_elbow_candidates(scores)
	# Curva reaproveitada pelo HTML (mesmo padrao de analyze_contamination._compute_elbow_analysis).
	model_data["curve"] = elbow.get("curve")
	threshold_current = model_data.get("threshold_current")

	analysis: dict[str, Any] = {
		"generated_at": datetime.now().isoformat(timespec="seconds"),
		"timestamp": timestamp,
		"analysis_mode": "single_model",
		"selected_model": model_name,
		# Fonte = dados de ajuste (painel_train + painel_test), como no analyze_contamination completo.
		**ac._source_fields(source_info, n_records_scored),
		"n_records_scored": int(n_records_scored),
		"method": ac.METHOD_NAME,
		"method_description": ac.METHOD_DESCRIPTION,
		"method_note": "Heuristica de apoio a decisao humana; nao e calibracao automatica.",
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
				"threshold_current": None if threshold_current is None else float(threshold_current),
				"threshold_current_source": model_data.get("threshold_current_source", "indisponivel"),
				"scores_stats": elbow["scores_stats"],
				"delta_stats": elbow["delta_stats"],
				"candidates": elbow["candidates"],
				"fallback_used_central": bool(elbow["candidates"].get("central", {}).get("fallback_used", False)),
				"copod_proxy": bool(model_data.get("copod_proxy", False)),
				"requires_retrain_if_changed": True,
			},
		},
	}
	if model_data.get("kde_self_inclusion_note"):
		analysis["models"][model_name]["kde_self_inclusion_note"] = model_data["kde_self_inclusion_note"]
	if not model_data.get("aligned", False):
		model_block = analysis["models"][model_name]
		model_block["included_in_scores_parquet"] = False
		model_block["n_scores_analyzed"] = int(scores.shape[0])
		if model_data.get("copod_proxy_note"):
			model_block["copod_proxy_note"] = model_data["copod_proxy_note"]
	return analysis


def _build_single_decisions_template(analysis: dict[str, Any], model_name: str, analysis_file_name: str) -> dict[str, Any]:
	model_data = analysis.get("models", {}).get(model_name, {})
	candidates = model_data.get("candidates", {}) if isinstance(model_data, dict) else {}
	central = candidates.get("central", {}) if isinstance(candidates, dict) else {}
	new_val = central.get("contamination_suggested")
	fallback_used = bool(central.get("fallback_used", False))
	if new_val is not None and not fallback_used:
		candidate_used = "central"
		contamination_new = float(new_val)
	else:
		# Sem salto robusto (fallback) ou sem candidato: analista decide explicitamente.
		candidate_used = "none"
		contamination_new = None

	decision: dict[str, Any] = {
		"contamination_current": float(ac.CONTAMINATION_CURRENT[model_name]),
		"contamination_new": contamination_new,
		"candidate_used": candidate_used,
		"fallback_used": fallback_used,
		"justification": "<PREENCHER>",
	}
	if fallback_used:
		decision["note"] = (
			"Sem pico robusto no elbow (fallback_used=true); contamination_new deixado vazio. "
			f"Valor de fallback (maior delta): {new_val}."
		)

	return {
		"_metadata": {
			"analysis_file": analysis_file_name,
			"analyst": "<PREENCHER>",
			"decision_date": datetime.now().strftime("%Y-%m-%d"),
			"justification": "<PREENCHER>",
			"approved": False,
		},
		"decisions": {model_name: decision},
	}


def _save_single_scores_parquet(score_df: pd.DataFrame, model_name: str, scores: np.ndarray, timestamp: str) -> Path:
	output_path = OUTPUT_DIR / f"scores_raw_single_{model_name}_{timestamp}.parquet"
	out = score_df[ac._scores_frame_key_columns(score_df)].copy()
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
	curve = model_data.get("curve")
	threshold_current = model_info.get("threshold_current")
	image_b64 = ac._plot_model_panel(
		model_name=model_name,
		scores=score_array,
		contamination_current=float(model_info.get("contamination_current", 0.0025)),
		model_analysis=model_info,
		current_threshold=None if threshold_current is None else float(threshold_current),
		curve=curve,
	)
	top_table = ac._build_top_percentiles_table(score_array, top_n=20, curve=curve)
	threshold_text = "n/a" if threshold_current is None else f"{float(threshold_current):.6g}"
	note_html = ""
	if model_info.get("kde_self_inclusion_note"):
		note_html = f"<p class=\"note\"><strong>Aproximacao:</strong> {ac.html_lib.escape(str(model_info['kde_self_inclusion_note']))}</p>"

	cands = model_info.get("candidates", {})
	def _fmt(label: str) -> str:
		block = cands.get(label, {}) if isinstance(cands, dict) else {}
		val = block.get("contamination_suggested")
		if val is None:
			return "n/a"
		text = f"{float(val):.6f}"
		if block.get("fallback_used"):
			text += " (fallback)"
		return text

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
	.source {{ margin-top: 10px; padding: 10px; background: #fbfaf2; border: 1px solid #e6e0b8; border-radius: 8px; }}
	.note {{ color: #7d4b12; background: #fff4e5; border: 1px solid #ffd7a6; padding: 8px; border-radius: 6px; }}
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
	{ac._source_html(analysis)}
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
	<p><strong>Threshold atual:</strong> {threshold_text} ({model_info.get('threshold_current_source', 'n/a')})</p>
	{note_html}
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
	total_steps = 8

	with ac.tqdm(total=total_steps, desc=f"Analyze Single ({selected_model})", unit="etapa") as pbar:
		step_start = datetime.now()
		ac._validate_inputs()
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="1/8 - validar inputs",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"inputs_ok; model={selected_model}",
		)

		step_start = datetime.now()
		# Dados de ajuste do modelo final (painel_train + painel_test, amostrados por unidade); nunca o painel_score.
		score_df, source_info = ac._load_fit_panel()
		sampling = source_info["sampling"]
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"2/8 - carregar, preparar e amostrar {ac.FIT_DATA_LABEL} (dados de ajuste)",
			start_time=step_start,
			end_time=datetime.now(),
			result=(
				f"rows_total={source_info['rows_total']}; rows_analyzed={source_info['rows_analyzed']}; "
				f"sampling_applied={sampling['applied']}; max_rows={sampling['max_rows']}; seed={sampling['seed']}"
			),
		)

		step_start = datetime.now()
		# Mesmos dicionarios IK dos modelos com embeddings (isoforest/eif/knn/lof).
		account_dict = ac._load_embedding_dict(ac.DICT_ACCOUNT_IK_PATH)
		unit_dict = ac._load_embedding_dict(ac.DICT_UNIT_IK_PATH)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="3/8 - carregar dicionarios de embedding IK",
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
			process_step="4/8 - preparar matrizes precomputadas",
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
			process_step=f"5/8 - coletar scores {selected_model}",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"ok; score_source={model_data.get('score_source', 'unknown')}; prefilter=False",
		)

		step_start = datetime.now()
		scores_path: Path | None = None
		if model_data.get("aligned", False):
			scores_path = _save_single_scores_parquet(score_df, selected_model, np.asarray(model_data["scores"], dtype=np.float64), timestamp)
			scores_result = f"path={scores_path.name}"
		else:
			# COPOD: decision_scores_ da amostra de ajuste do proprio modelo (tamanho do seu cap de treino, nao das
			# linhas analisadas); nao ha coluna por registro alinhavel (mesmo criterio do analyze_contamination completo).
			n_proxy = int(np.asarray(model_data.get("scores", [])).shape[0])
			scores_result = f"sem parquet por registro: scores nao alinhados as linhas analisadas (amostra de ajuste do modelo, n={n_proxy})"
			print(f"AVISO: {selected_model}: {scores_result}.")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="6/8 - persistir scores_raw",
			start_time=step_start,
			end_time=datetime.now(),
			result=scores_result,
		)

		step_start = datetime.now()
		analysis = _build_single_model_analysis(
			model_name=selected_model,
			model_data=model_data,
			n_records_scored=len(score_df),
			timestamp=timestamp,
			source_info=source_info,
		)
		analysis_path = _save_single_analysis_json(analysis, selected_model, timestamp)
		decisions_path = _save_single_decisions_template(analysis, selected_model, timestamp)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step="7/8 - persistir analise e template",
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
			process_step="8/8 - persistir html report",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={html_path.name}",
		)

	print("\nArtifacts generated:")
	if scores_path is not None:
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