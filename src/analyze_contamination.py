from __future__ import annotations

from datetime import datetime
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import base64
import hashlib
import importlib
import io
import json
import os
import traceback

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event

from config import (
	AUTO_TOKEN,
	BENFORDREGRESSION_CONTAMINATION,
	COPOD_CONTAMINATION,
	ECOD_CONTAMINATION,
	EIF_CONTAMINATION,
	FABOD_CONTAMINATION,
	FEATURE_ABS_CLIP,
	GMM_CONTAMINATION,
	HBOS_CONTAMINATION,
	ISOFOR_CONTAMINATION,
	KDEADAPTIVE_CONTAMINATION,
	KNN_CONTAMINATION,
	LOF_CONTAMINATION,
	MCD_CONTAMINATION,
	N_JOBS,
	OOV_TOKEN,
)
from paths import (
	ANALYZE_DIR,
	BENFORDREGRESSION_META_PATH,
	BENFORDREGRESSION_MODEL_PATH,
	COPOD_META_PATH,
	COPOD_MODEL_PATH,
	DICT_ACCOUNT_AUTOENCODER_PATH,
	DICT_UNIT_AUTOENCODER_PATH,
	ECOD_META_PATH,
	ECOD_MODEL_PATH,
	EIF_META_PATH,
	EIF_MODEL_PATH,
	FABOD_META_PATH,
	FABOD_MODEL_PATH,
	GMM_META_PATH,
	GMM_MODEL_PATH,
	HBOS_META_PATH,
	HBOS_MODEL_PATH,
	ISOFOREST_META_PATH,
	ISOFOREST_MODEL_PATH,
	KDEADAPTIVE_META_PATH,
	KDEADAPTIVE_MODEL_PATH,
	KNN_META_PATH,
	KNN_MODEL_PATH,
	LOF_META_PATH,
	LOF_MODEL_PATH,
	MCD_META_PATH,
	MCD_MODEL_PATH,
	PANEL_SCORE_PATH,
)


_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parent

OUTPUT_DIR = ANALYZE_DIR
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

MODEL_PATHS: dict[str, Path] = {
	"isoforest": ISOFOREST_MODEL_PATH,
	"eif": EIF_MODEL_PATH,
	"lof": LOF_MODEL_PATH,
	"knn": KNN_MODEL_PATH,
	"ecod": ECOD_MODEL_PATH,
	"hbos": HBOS_MODEL_PATH,
	"copod": COPOD_MODEL_PATH,
	"fastabod": FABOD_MODEL_PATH,
	"mcd": MCD_MODEL_PATH,
	"gmm": GMM_MODEL_PATH,
	"kdeadaptive": KDEADAPTIVE_MODEL_PATH,
	"benfordregression": BENFORDREGRESSION_MODEL_PATH,
}

# <m>_meta.json de cada modelo: fonte do "threshold atual" exibido nos graficos (nao o quantil 1-c).
MODEL_META_PATHS: dict[str, Path] = {
	"isoforest": ISOFOREST_META_PATH,
	"eif": EIF_META_PATH,
	"lof": LOF_META_PATH,
	"knn": KNN_META_PATH,
	"ecod": ECOD_META_PATH,
	"hbos": HBOS_META_PATH,
	"copod": COPOD_META_PATH,
	"fastabod": FABOD_META_PATH,
	"mcd": MCD_META_PATH,
	"gmm": GMM_META_PATH,
	"kdeadaptive": KDEADAPTIVE_META_PATH,
	"benfordregression": BENFORDREGRESSION_META_PATH,
}

# Modelos cujo decision_function segue a convencao sklearn (maior = mais normal); o score
# analisado e negado para "maior = mais anomalo". LOF (novelty) esta nessa convencao.
NEGATED_DECISION_MODELS = {"isoforest", "eif", "lof"}

# Modelos que pontuam por grupo (no_conta_5d, area_depto) e usam o atipico_degree real do modulo
# (threshold = 1.0 na escala do degree).
GROUP_SCORED_MODELS = {"kdeadaptive", "benfordregression"}

GROUP_A_MODELS = {"ecod", "hbos", "fastabod", "mcd", "gmm"}
GROUP_B_MODELS = {"isoforest", "eif", "lof", "knn"}
GROUP_C_MODELS = {"copod", "kdeadaptive", "benfordregression"}

MODEL_GROUP_ORDER: list[tuple[str, list[str], int]] = [
	("A", sorted(GROUP_A_MODELS), 3),
	("B", sorted(GROUP_B_MODELS), 1),
	("C", sorted(GROUP_C_MODELS), 2),
]

SCALAR_FEATURES = [
	"mont_mi_z",
	"tipo_doc_hot",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"e_primeiro",
	"log1p_var_median_3m",
]

CONTAMINATION_CURRENT = {
	"isoforest": ISOFOR_CONTAMINATION,
	"eif": EIF_CONTAMINATION,
	"lof": LOF_CONTAMINATION,
	"knn": KNN_CONTAMINATION,
	"ecod": ECOD_CONTAMINATION,
	"hbos": HBOS_CONTAMINATION,
	"copod": COPOD_CONTAMINATION,
	"fastabod": FABOD_CONTAMINATION,
	"mcd": MCD_CONTAMINATION,
	"gmm": GMM_CONTAMINATION,
	"kdeadaptive": KDEADAPTIVE_CONTAMINATION,
	"benfordregression": BENFORDREGRESSION_CONTAMINATION,
}

PREFILTER_FULL_MODELS = ["ecod", "gmm", "hbos", "mcd", "isoforest", "eif"]
# kdeadaptive e benfordregression pontuam por grupo (media de -log densidade; frequencias de
# digitos): selecionar so as linhas mais anomalas segundo outros modelos viciaria as estatisticas
# de grupo. Ficam fora do prefilter e recebem sempre o painel completo (fase "remaining").
PREFILTER_CANDIDATE_MODELS = ["fastabod", "lof", "knn"]
PREFILTER_TOP_FRACTION = 0.10
PREFILTER_MIN_CANDIDATE_FRACTION = 0.05
PREFILTER_MAX_CANDIDATE_FRACTION = 0.35


def main(logger: Any | None = None) -> None:
	active_logger = logger or get_general_logger(__file__)
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	total_steps = 9 + len(MODEL_PATHS)
	total_stage_count = 21
	model_stage_map = {name: idx for idx, name in enumerate(_ordered_model_names(), start=5)}
	with tqdm(total=total_steps, desc="Pipeline Analyze Contamination", unit="etapa") as pbar:
		step_start = datetime.now()
		_validate_inputs()
		pbar.set_postfix_str("inputs validados")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"1/{total_stage_count} - validar inputs",
			start_time=step_start,
			end_time=datetime.now(),
			result="inputs_ok",
		)

		step_start = datetime.now()
		score_df = _load_panel(PANEL_SCORE_PATH)
		score_df = _prepare_reference_keys(score_df)
		pbar.set_postfix_str(f"painel_score={len(score_df):,}")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"2/{total_stage_count} - carregar e preparar painel_score",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"rows={len(score_df)}",
		)

		step_start = datetime.now()
		account_dict = _load_embedding_dict(DICT_ACCOUNT_AUTOENCODER_PATH)
		unit_dict = _load_embedding_dict(DICT_UNIT_AUTOENCODER_PATH)
		pbar.set_postfix_str(
			f"embeddings conta={account_dict['embedding_dim']}, area={unit_dict['embedding_dim']}"
		)
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"3/{total_stage_count} - carregar dicionarios de embedding",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"account_dim={account_dict['embedding_dim']}; unit_dim={unit_dict['embedding_dim']}",
		)

		step_start = datetime.now()
		precompute_t0 = perf_counter()
		precomputed, cache_status = _load_or_build_precomputed_matrices(score_df, account_dict, unit_dict)
		precompute_sec = perf_counter() - precompute_t0
		pbar.set_postfix_str(f"matrizes em {precompute_sec:.1f}s | {cache_status}")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"4/{total_stage_count} - preparar matrizes precomputadas",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"elapsed_s={precompute_sec:.3f}; {cache_status}",
		)

		all_scores, errors, prefilter_summary = _collect_scores_by_group(
			score_df=score_df,
			account_dict=account_dict,
			unit_dict=unit_dict,
			precomputed=precomputed,
			pbar=pbar,
			logger=active_logger,
			model_stage_map=model_stage_map,
		)

		step_start = datetime.now()
		scores_df = _build_scores_frame(score_df, all_scores)
		scores_parquet_path = _save_scores_parquet(scores_df, TIMESTAMP)
		pbar.set_postfix_str(f"scores_cols={scores_df.shape[1]}")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"17/{total_stage_count} - persistir scores_raw",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"rows={scores_df.shape[0]}; cols={scores_df.shape[1]}; path={scores_parquet_path.name}",
		)

		step_start = datetime.now()
		analysis = _compute_elbow_analysis(
			all_scores=all_scores,
			errors=errors,
			timestamp=TIMESTAMP,
			n_records_scored=len(score_df),
			prefilter_summary=prefilter_summary,
		)
		pbar.set_postfix_str("elbow computado")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"18/{total_stage_count} - calcular analise elbow",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"models_ok={len(all_scores)}; models_error={len(errors)}",
		)

		step_start = datetime.now()
		analysis_json_path = _save_analysis_json(analysis, TIMESTAMP)
		pbar.set_postfix_str("json salvo")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"19/{total_stage_count} - persistir contamination_elbow_analysis json",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={analysis_json_path.name}",
		)

		step_start = datetime.now()
		decisions_template_path = _save_decisions_template(analysis, TIMESTAMP)
		pbar.set_postfix_str("template salvo")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"20/{total_stage_count} - persistir contamination_decisions_template",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={decisions_template_path.name}",
		)

		step_start = datetime.now()
		html_report_path = _generate_html_report(analysis, all_scores, timestamp=TIMESTAMP)
		pbar.set_postfix_str("html salvo")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"21/{total_stage_count} - persistir contamination_elbow_report html",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={html_report_path.name}",
		)

	print("\nArtifacts generated:")
	print(f"  - {scores_parquet_path}")
	print(f"  - {analysis_json_path}")
	print(f"  - {decisions_template_path}")
	print(f"  - {html_report_path}")


def _cache_key_inputs() -> str:
	parts: list[str] = [
		str(PANEL_SCORE_PATH.resolve()),
		str(DICT_ACCOUNT_AUTOENCODER_PATH.resolve()),
		str(DICT_UNIT_AUTOENCODER_PATH.resolve()),
		f"feature_abs_clip={FEATURE_ABS_CLIP}",
		"matrix_cache_schema=v1",
	]
	for path in (PANEL_SCORE_PATH, DICT_ACCOUNT_AUTOENCODER_PATH, DICT_UNIT_AUTOENCODER_PATH):
		st = path.stat()
		parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
	return "|".join(parts)


def _matrix_cache_path() -> Path:
	key = _cache_key_inputs().encode("utf-8")
	digest = hashlib.sha256(key).hexdigest()[:16]
	return OUTPUT_DIR / f"matrix_cache_{digest}.npz"


def _load_or_build_precomputed_matrices(
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> tuple[dict[str, np.ndarray], str]:
	cache_disabled = os.getenv("ANALYZE_CONTAMINATION_DISABLE_CACHE", "0").strip().lower() in {"1", "true", "yes"}
	cache_path = _matrix_cache_path()

	if not cache_disabled and cache_path.exists():
		try:
			with np.load(cache_path, allow_pickle=False) as data:
				scalar_matrix = np.asarray(data["scalar_matrix"], dtype=np.float32)
				model_matrix_unscaled = np.asarray(data["model_matrix_unscaled"], dtype=np.float32)
			if scalar_matrix.shape[0] == len(score_df) and model_matrix_unscaled.shape[0] == len(score_df):
				return {
					"scalar_matrix": scalar_matrix,
					"model_matrix_unscaled": model_matrix_unscaled,
				}, f"cache hit ({cache_path.name})"
			print(
				f"WARN: cache de matrizes {cache_path.name} com numero de linhas divergente "
				f"({scalar_matrix.shape[0]} vs {len(score_df)}); reconstruindo."
			)
		except Exception as exc:
			print(f"WARN: cache de matrizes {cache_path.name} ilegivel ({type(exc).__name__}: {exc}); reconstruindo.")

	scalar_matrix = _prepare_scalar_matrix(score_df)
	model_matrix_unscaled = _prepare_model_matrix(score_df, account_dict, unit_dict, robust_scaler=None)

	if not cache_disabled:
		tmp_path = cache_path.with_suffix(".tmp.npz")
		np.savez(tmp_path, scalar_matrix=scalar_matrix, model_matrix_unscaled=model_matrix_unscaled)
		os.replace(tmp_path, cache_path)
		cache_msg = f"cache miss -> saved ({cache_path.name})"
	else:
		cache_msg = "cache disabled"

	return {
		"scalar_matrix": scalar_matrix,
		"model_matrix_unscaled": model_matrix_unscaled,
	}, cache_msg


def _resolve_parallel_workers() -> int:
	# auto = 1: o LOF sozinho ocupa todas as threads (ArgKmin/OpenMP) e domina o tempo total;
	# sobrepor outros modelos nao compensa. Valores > 1 limitam BLAS/OpenMP via threadpool_limits.
	raw = os.getenv("ANALYZE_CONTAMINATION_PARALLEL_WORKERS", "auto").strip().lower()
	if raw in {"", "auto"}:
		return 1
	try:
		value = int(raw)
	except ValueError:
		return 1
	return max(1, min(value, 8))


def _prefilter_enabled() -> bool:
	raw = os.getenv("ANALYZE_CONTAMINATION_PREFILTER_ENABLED", "1").strip().lower()
	return raw in {"1", "true", "yes", "on"}


def _resolve_prefilter_top_fraction() -> float:
	raw = os.getenv("ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION", str(PREFILTER_TOP_FRACTION)).strip()
	try:
		value = float(raw)
	except ValueError:
		value = PREFILTER_TOP_FRACTION
	return min(max(value, 0.01), 0.80)


def _build_prefilter_mask(
	collected_so_far: dict[str, dict[str, Any]],
	n_total: int,
	top_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
	mask = np.zeros((n_total,), dtype=bool)
	k = max(1, int(n_total * top_fraction))

	available = [m for m in PREFILTER_FULL_MODELS if m in collected_so_far]
	if not available:
		mask[:] = True
		return mask, np.flatnonzero(mask)

	for model_name in available:
		scores = np.asarray(collected_so_far[model_name].get("scores", np.array([], dtype=np.float64)), dtype=np.float64)
		if scores.shape[0] != n_total:
			continue
		kk = min(k, n_total)
		idx = np.argpartition(scores, -kk)[-kk:]
		mask[idx] = True

	if not np.any(mask):
		mask[:] = True

	return mask, np.flatnonzero(mask)


def _score_floor_value(scores: np.ndarray) -> float:
	arr = np.asarray(scores, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return -1e12
	min_v = float(np.min(arr))
	eps = max(abs(min_v) * 1e-6, 1e-12)
	return min_v - eps


def _expand_candidate_scores(scores: np.ndarray, n_total: int, candidate_indices: np.ndarray) -> np.ndarray:
	arr = np.asarray(scores, dtype=np.float64)
	if arr.shape[0] != candidate_indices.shape[0]:
		raise ValueError(
			f"Candidate score length mismatch: got {arr.shape[0]}, expected {candidate_indices.shape[0]}."
		)
	floor_v = _score_floor_value(arr)
	expanded = np.full((n_total,), floor_v, dtype=np.float64)
	expanded[candidate_indices] = arr
	return expanded


def _run_model_collection_phase(
	*,
	phase_models: set[str],
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	precomputed: dict[str, np.ndarray],
	pbar: tqdm,
	logger: Any,
	model_stage_map: dict[str, int],
	all_scores: dict[str, dict[str, Any]],
	errors: dict[str, str],
	n_total: int,
	candidate_indices: np.ndarray | None = None,
) -> None:
	base_workers = _resolve_parallel_workers()
	phase_label = "candidates" if candidate_indices is not None else "full"

	for group_name, model_names, group_cap in MODEL_GROUP_ORDER:
		target_names = [m for m in model_names if m in phase_models]
		if not target_names:
			continue

		loaded_payloads: dict[str, dict[str, Any]] = {}
		model_started_at: dict[str, datetime] = {}
		for model_name in target_names:
			model_started_at[model_name] = datetime.now()
			try:
				loaded_payloads[model_name] = _load_model_payload(MODEL_PATHS[model_name])
			except Exception as exc:
				errors[model_name] = f"{type(exc).__name__}: {exc}"
				print(f"ERROR: {model_name} -> {errors[model_name]}")
				traceback.print_exc()
				pbar.set_postfix_str(f"grupo {group_name} | falha no load de {model_name}")
				pbar.update(1)
				log_execution_event(
					logger,
					executed_file=__file__,
					process_step=f"{model_stage_map[model_name]}/21 - coletar scores {model_name}",
					start_time=model_started_at[model_name],
					end_time=datetime.now(),
					result=f"erro load ({phase_label}): {errors[model_name]}",
				)

		ready_model_names = [m for m in target_names if m in loaded_payloads]
		if not ready_model_names:
			continue

		workers = max(1, min(base_workers, group_cap, len(ready_model_names)))

		def _materialize_result(model_name: str, data: dict[str, Any]) -> dict[str, Any]:
			if candidate_indices is None:
				return data
			if not data.get("aligned", False):
				return data
			data_out = dict(data)
			data_out["scores"] = _expand_candidate_scores(data_out.get("scores", np.array([], dtype=np.float64)), n_total, candidate_indices)
			data_out["prefilter_applied"] = True
			data_out["prefilter_candidate_count"] = int(candidate_indices.shape[0])
			data_out["prefilter_total_count"] = int(n_total)
			return data_out

		def _finalize_model_result(model_name: str, data_or_exc: dict[str, Any] | Exception, elapsed: float) -> None:
			if isinstance(data_or_exc, Exception):
				errors[model_name] = f"{type(data_or_exc).__name__}: {data_or_exc}"
				print(f"ERROR: {model_name} -> {errors[model_name]}")
				traceback.print_exc()
				pbar.set_postfix_str(f"grupo {group_name} | falha em {model_name}")
				result = f"erro score ({phase_label}): {errors[model_name]}"
			else:
				data = data_or_exc
				all_scores[model_name] = _materialize_result(model_name, data)
				print(f"OK: {model_name} ({elapsed:.2f}s)")
				pbar.set_postfix_str(f"grupo {group_name} | {model_name} em {elapsed:.1f}s")
				result = f"ok; phase={phase_label}; elapsed_s={elapsed:.3f}; score_source={data.get('score_source', 'unknown')}"

			pbar.update(1)
			log_execution_event(
				logger,
				executed_file=__file__,
				process_step=f"{model_stage_map[model_name]}/21 - coletar scores {model_name}",
				start_time=model_started_at[model_name],
				end_time=datetime.now(),
				result=result,
			)

		if workers == 1:
			for model_name in ready_model_names:
				model_t0 = perf_counter()
				try:
					data = _collect_scores(
						model_name,
						score_df,
						account_dict,
						unit_dict,
						precomputed=precomputed,
						payload=loaded_payloads[model_name],
					)
					elapsed = perf_counter() - model_t0
					_finalize_model_result(model_name, data, elapsed)
				except Exception as exc:
					elapsed = perf_counter() - model_t0
					_finalize_model_result(model_name, exc, elapsed)
			continue

		def _run_one(model_name: str) -> tuple[str, dict[str, Any], float]:
			model_t0 = perf_counter()
			data = _collect_scores(
				model_name,
				score_df,
				account_dict,
				unit_dict,
				precomputed=precomputed,
				payload=loaded_payloads[model_name],
			)
			return model_name, data, perf_counter() - model_t0

		# Com mais de um worker, cada decision_function fica limitado a N_JOBS threads BLAS/OpenMP
		# para evitar oversubscription (workers x threads internas).
		with threadpool_limits(limits=N_JOBS), ThreadPoolExecutor(
			max_workers=workers, thread_name_prefix=f"acont_{group_name}"
		) as pool:
			futures = {pool.submit(_run_one, model_name): model_name for model_name in ready_model_names}
			for fut in as_completed(futures):
				model_name = futures[fut]
				try:
					name, data, elapsed = fut.result()
					_finalize_model_result(name, data, elapsed)
				except Exception as exc:
					_finalize_model_result(model_name, exc, 0.0)


def _collect_scores_by_group(
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	precomputed: dict[str, np.ndarray],
	pbar: tqdm,
	logger: Any,
	model_stage_map: dict[str, int],

) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, Any]]:
	all_scores: dict[str, dict[str, Any]] = {}
	errors: dict[str, str] = {}
	n_total = len(score_df)
	enabled = _prefilter_enabled()
	top_fraction = _resolve_prefilter_top_fraction()

	prefilter_summary: dict[str, Any] = {
		"enabled": bool(enabled),
		"top_fraction": float(top_fraction),
		"full_models": list(PREFILTER_FULL_MODELS),
		"candidate_models": list(PREFILTER_CANDIDATE_MODELS),
		"candidate_count": int(n_total),
		"candidate_fraction": 1.0,
		"candidate_mode": "full_fallback",
		"reason": "prefilter_disabled" if not enabled else "not_evaluated",
	}

	if not enabled:
		_run_model_collection_phase(
			phase_models=set(MODEL_PATHS.keys()),
			score_df=score_df,
			account_dict=account_dict,
			unit_dict=unit_dict,
			precomputed=precomputed,
			pbar=pbar,
			logger=logger,
			model_stage_map=model_stage_map,
			all_scores=all_scores,
			errors=errors,
			n_total=n_total,
		)
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step="prefilter - resumo",
			start_time=datetime.now(),
			end_time=datetime.now(),
			result=f"enabled=False; candidates={n_total}/{n_total} (100.00%)",
		)
		return all_scores, errors, prefilter_summary

	_run_model_collection_phase(
		phase_models=set(PREFILTER_FULL_MODELS),
		score_df=score_df,
		account_dict=account_dict,
		unit_dict=unit_dict,
		precomputed=precomputed,
		pbar=pbar,
		logger=logger,
		model_stage_map=model_stage_map,
		all_scores=all_scores,
		errors=errors,
		n_total=n_total,
	)

	_candidate_mask, candidate_indices = _build_prefilter_mask(all_scores, n_total, top_fraction)
	candidate_count = int(candidate_indices.shape[0])
	candidate_fraction = float(candidate_count / max(1, n_total))

	reason = "union_of_fast_models"
	if candidate_fraction < PREFILTER_MIN_CANDIDATE_FRACTION or candidate_fraction > PREFILTER_MAX_CANDIDATE_FRACTION:
		candidate_indices = np.arange(n_total, dtype=np.int64)
		_candidate_mask = np.ones((n_total,), dtype=bool)
		candidate_count = int(n_total)
		candidate_fraction = 1.0
		reason = "guardrail_fallback_full"

	prefilter_summary = {
		"enabled": True,
		"top_fraction": float(top_fraction),
		"full_models": list(PREFILTER_FULL_MODELS),
		"candidate_models": list(PREFILTER_CANDIDATE_MODELS),
		"candidate_count": int(candidate_count),
		"candidate_fraction": float(candidate_fraction),
		"candidate_mode": "reduced" if candidate_count < n_total else "full_fallback",
		"reason": reason,
	}

	log_execution_event(
		logger,
		executed_file=__file__,
		process_step="prefilter - resumo",
		start_time=datetime.now(),
		end_time=datetime.now(),
		result=(
			f"enabled=True; top_fraction={top_fraction:.4f}; "
			f"candidates={candidate_count}/{n_total} ({candidate_fraction:.2%}); "
			f"mode={prefilter_summary['candidate_mode']}; reason={reason}"
		),
	)

	score_df_candidates = score_df.iloc[candidate_indices]
	precomputed_candidates = {
		"scalar_matrix": precomputed["scalar_matrix"][candidate_indices],
		"model_matrix_unscaled": precomputed["model_matrix_unscaled"][candidate_indices],
	}

	_run_model_collection_phase(
		phase_models=set(PREFILTER_CANDIDATE_MODELS),
		score_df=score_df_candidates,
		account_dict=account_dict,
		unit_dict=unit_dict,
		precomputed=precomputed_candidates,
		pbar=pbar,
		logger=logger,
		model_stage_map=model_stage_map,
		all_scores=all_scores,
		errors=errors,
		n_total=n_total,
		candidate_indices=candidate_indices,
	)

	remaining = [m for m in MODEL_PATHS if m not in PREFILTER_FULL_MODELS and m not in PREFILTER_CANDIDATE_MODELS]
	if remaining:
		_run_model_collection_phase(
			phase_models=set(remaining),
			score_df=score_df,
			account_dict=account_dict,
			unit_dict=unit_dict,
			precomputed=precomputed,
			pbar=pbar,
			logger=logger,
			model_stage_map=model_stage_map,
			all_scores=all_scores,
			errors=errors,
			n_total=n_total,
		)

	return all_scores, errors, prefilter_summary


def _ordered_model_names() -> list[str]:
	ordered: list[str] = []
	for _group_name, model_names, _group_cap in MODEL_GROUP_ORDER:
		ordered.extend(model_names)
	return ordered


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _normalize_category(value: Any, fill_auto: bool) -> str:
	if pd.isna(value):
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = str(value).strip()
	if not text:
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	return text


def _normalize_category_series(series: pd.Series, fill_auto: bool) -> pd.Series:
	# Versao vetorizada de _normalize_category (mesmo resultado elemento a elemento).
	fill = AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = series.astype("string").str.strip()
	missing = text.isna() | (text == "")
	return text.mask(missing, fill).astype(str)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	out = df.copy()
	out["no_conta_5d"] = out["no_conta_5d"].astype(str)
	out["area_depto"] = _normalize_category_series(out["area_depto"], fill_auto=True)
	out["no_conta_1d"] = out["no_conta_5d"].str[0]
	if "data_lancto" in out.columns:
		out["data_lancto"] = pd.to_datetime(out["data_lancto"], errors="coerce")

	if "id" not in out.columns:
		out["id"] = out.index.astype(str)

	return out


def _prepare_scalar_matrix(df: pd.DataFrame) -> np.ndarray:
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	matrix = np.column_stack(
		[
			_to_float32_feature(df[mont_z_col], 0.0),
			_to_float32_feature(df["tipo_doc_hot"], 0.0),
			_to_float32_feature(df["sin_data"], 0.0),
			_to_float32_feature(df["cos_data"], 0.0),
			_to_float32_feature(df["dias_ultimo"], -1.0),
			_to_float32_feature(df["e_primeiro"], 0.0),
			_to_float32_feature(df["log1p_var_median_3m"], 0.0),
		]
	).astype(np.float32, copy=False)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	return matrix


def _load_embedding_dict(path: Path) -> dict[str, Any]:
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)

	if "category_to_vector" not in payload:
		raise KeyError(f"Invalid embedding dictionary format in {path}: missing 'category_to_vector'.")

	raw = payload["category_to_vector"]
	vectors: dict[str, list[float]] = {}
	for token, vec in raw.items():
		vectors[str(token)] = [float(x) for x in vec]

	if OOV_TOKEN not in vectors:
		raise KeyError(f"Required token '{OOV_TOKEN}' is missing in {path}.")
	if AUTO_TOKEN not in vectors:
		vectors[AUTO_TOKEN] = list(vectors[OOV_TOKEN])

	emb_dim = int(len(vectors[OOV_TOKEN]))
	for token, vec in vectors.items():
		if len(vec) != emb_dim:
			raise ValueError(f"Embedding dim mismatch in {path} for token '{token}'.")

	return {
		"embedding_dim": emb_dim,
		"category_to_vector": vectors,
	}


def _extract_embedding_matrix(
	series: pd.Series,
	category_to_vector: dict[str, list[float]],
	embedding_dim: int,
	fill_auto: bool,
) -> np.ndarray:
	fallback_oov = np.asarray(category_to_vector[OOV_TOKEN], dtype=np.float32)
	normalized = _normalize_category_series(series, fill_auto=fill_auto).to_numpy(dtype=object)
	unique_tokens, inverse_idx = np.unique(normalized, return_inverse=True)

	lookup = np.empty((len(unique_tokens), embedding_dim), dtype=np.float32)
	for idx, token in enumerate(unique_tokens):
		vec = category_to_vector.get(str(token))
		if vec is None:
			lookup[idx] = fallback_oov
		else:
			lookup[idx] = np.asarray(vec, dtype=np.float32)

	rows = lookup[inverse_idx]
	return rows


def _prepare_model_matrix(
	df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	robust_scaler: Any | None = None,
) -> np.ndarray:
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	base = np.column_stack(
		[
			_to_float32_feature(df[mont_z_col], 0.0),
			_to_float32_feature(df["tipo_doc_hot"], 0.0),
			_to_float32_feature(df["sin_data"], 0.0),
			_to_float32_feature(df["cos_data"], 0.0),
			_to_float32_feature(df["dias_ultimo"], -1.0),
			_to_float32_feature(df["e_primeiro"], 0.0),
			_to_float32_feature(df["log1p_var_median_3m"], 0.0),
		]
	)
	if robust_scaler is not None:
		scale_idx = SCALAR_FEATURES.index("log1p_var_median_3m")
		base[:, scale_idx] = robust_scaler.transform(base[:, [scale_idx]]).reshape(-1)

	account_dim = int(account_dict["embedding_dim"])
	unit_dim = int(unit_dict["embedding_dim"])
	account_embeddings = _extract_embedding_matrix(
		df["no_conta_5d"],
		account_dict["category_to_vector"],
		account_dim,
		fill_auto=False,
	)
	unit_embeddings = _extract_embedding_matrix(
		df["area_depto"],
		unit_dict["category_to_vector"],
		unit_dim,
		fill_auto=True,
	)

	matrix = np.concatenate([base, account_embeddings, unit_embeddings], axis=1).astype(np.float32, copy=False)
	matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	return matrix


ELBOW_PERCENTILE_START = 95.0
ELBOW_PERCENTILE_STOP = 100.0
ELBOW_PERCENTILE_STEP = 0.01
ELBOW_K_VALUES: tuple[int, int, int] = (7, 5, 3)
ELBOW_K_LABELS = {7: "conservador", 5: "central", 3: "agressivo"}
# Piso relativo do MAD: evita que um MAD ~ 0 (cauda quase linear) faca qualquer ruido virar salto.
ELBOW_MAD_RELATIVE_FLOOR = 0.05
ELBOW_MAD_ABS_FLOOR = 1e-12
ELBOW_CONTAMINATION_MIN = 0.0001
ELBOW_CONTAMINATION_MAX = 0.10

METHOD_NAME = "normalized_percentile_deltas_mad_detection"
METHOD_DESCRIPTION = (
	"Diferencas entre percentis consecutivos do score (95%-99.99%, resolucao 0.01 p.p.), "
	"normalizadas pelo IQR dos scores na janela (invariante a deslocamento e escala) e suavizadas "
	"(gaussiana). Salto detectado onde delta > median + k*MAD, com piso "
	f"MAD >= {ELBOW_MAD_RELATIVE_FLOOR:.0%} da mediana de |delta|. "
	"Tres candidatos: k=7 (conservador), k=5 (central), k=3 (agressivo). "
	"Sem salto robusto: fallback = maior delta da janela, marcado com fallback_used=true."
)


def _percentile_delta_curve(arr: np.ndarray) -> dict[str, Any]:
	"""Curva percentil x score da cauda alta e deltas normalizados/suavizados (calculada uma vez por modelo)."""
	percentiles = np.arange(ELBOW_PERCENTILE_START, ELBOW_PERCENTILE_STOP, ELBOW_PERCENTILE_STEP)
	scores_at_pct = np.percentile(arr, percentiles)
	q25, q75 = np.percentile(scores_at_pct, [25.0, 75.0])
	scale = float(q75 - q25)
	deltas = np.diff(scores_at_pct) / (scale + 1e-12)
	deltas = np.nan_to_num(deltas, nan=0.0, posinf=0.0, neginf=0.0)
	sigma = max(len(deltas) * 0.01, 1.0)
	deltas_smooth = gaussian_filter1d(deltas, sigma=sigma)
	return {
		"percentiles": percentiles,
		"scores_at_pct": scores_at_pct,
		"deltas": deltas,
		"deltas_smooth": deltas_smooth,
		"scale_iqr_window": scale,
	}


def _empty_elbow_result() -> dict[str, Any]:
	candidates = {
		label: {
			"contamination_suggested": None,
			"k_mad": int(k),
			"threshold_delta": None,
			"elbow_percentile": None,
			"fallback_used": False,
		}
		for k, label in ELBOW_K_LABELS.items()
	}
	return {
		"candidates": candidates,
		"delta_stats": {
			"median": None,
			"mad": None,
			"effective_mad": None,
			"scale_iqr_window": None,
			"percentiles_analyzed": [ELBOW_PERCENTILE_START, ELBOW_PERCENTILE_STOP - ELBOW_PERCENTILE_STEP],
		},
		"scores_stats": {
			"n": 0,
			"min": None,
			"max": None,
			"p50": None,
			"p95": None,
			"p99": None,
			"p99_5": None,
			"p99_75": None,
			"p99_9": None,
		},
		"curve": None,
	}


def _clamp_contamination(value: float) -> float:
	return max(min(round(float(value), 6), ELBOW_CONTAMINATION_MAX), ELBOW_CONTAMINATION_MIN)


def compute_elbow_candidates(scores: np.ndarray, k_values: tuple[int, int, int] = ELBOW_K_VALUES) -> dict[str, Any]:
	"""Candidatos de contamination pelo primeiro salto robusto da cauda alta do score.

	delta_i = (s(p_{i+1}) - s(p_i)) / (IQR dos scores na janela 95-99.99 + eps): invariante a
	deslocamento e a escala do score (ao contrario da razao s(p+1)/|s(p)|, que explode quando o
	score cruza zero). Salto: delta_suavizado > mediana + k * effective_mad, com
	effective_mad = max(MAD, ELBOW_MAD_RELATIVE_FLOOR * mediana(|delta|), ELBOW_MAD_ABS_FLOOR).
	"""
	arr = np.asarray(scores, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return _empty_elbow_result()

	curve = _percentile_delta_curve(arr)
	percentiles = curve["percentiles"]
	deltas_smooth = curve["deltas_smooth"]

	median_d = float(np.median(deltas_smooth))
	mad_d = float(np.median(np.abs(deltas_smooth - median_d)))
	median_abs_d = float(np.median(np.abs(deltas_smooth)))
	effective_mad = max(mad_d, ELBOW_MAD_RELATIVE_FLOOR * median_abs_d, ELBOW_MAD_ABS_FLOOR)

	fallback_idx = int(np.argmax(deltas_smooth)) if deltas_smooth.size else 0
	fallback_elbow_pct = float(percentiles[min(fallback_idx + 1, len(percentiles) - 1)])
	fallback_contamination = _clamp_contamination((100.0 - fallback_elbow_pct) / 100.0)

	candidates: dict[str, dict[str, Any]] = {}
	for k in k_values:
		threshold_d = float(median_d + float(k) * effective_mad)
		jump_mask = deltas_smooth > threshold_d
		if jump_mask.any():
			first_jump = int(np.flatnonzero(jump_mask)[0])
			elbow_pct = float(percentiles[first_jump + 1])
			contamination = _clamp_contamination((100.0 - elbow_pct) / 100.0)
			fallback_used = False
		else:
			contamination = fallback_contamination
			fallback_used = True

		candidates[ELBOW_K_LABELS[int(k)]] = {
			"contamination_suggested": contamination,
			"k_mad": int(k),
			"threshold_delta": threshold_d,
			"elbow_percentile": float(100.0 - contamination * 100.0),
			"fallback_used": bool(fallback_used),
		}

	return {
		"candidates": candidates,
		"delta_stats": {
			"median": median_d,
			"mad": mad_d,
			"effective_mad": float(effective_mad),
			"scale_iqr_window": float(curve["scale_iqr_window"]),
			"percentiles_analyzed": [float(percentiles[0]), float(percentiles[-1])],
		},
		"scores_stats": {
			"n": int(arr.size),
			"min": float(np.min(arr)),
			"max": float(np.max(arr)),
			"p50": float(np.percentile(arr, 50)),
			"p95": float(np.percentile(arr, 95)),
			"p99": float(np.percentile(arr, 99)),
			"p99_5": float(np.percentile(arr, 99.5)),
			"p99_75": float(np.percentile(arr, 99.75)),
			"p99_9": float(np.percentile(arr, 99.9)),
		},
		"curve": curve,
	}


def _validate_inputs() -> None:
	missing: list[str] = []
	if not PANEL_SCORE_PATH.exists():
		missing.append(str(PANEL_SCORE_PATH))
	if not DICT_ACCOUNT_AUTOENCODER_PATH.exists():
		missing.append(str(DICT_ACCOUNT_AUTOENCODER_PATH))
	if not DICT_UNIT_AUTOENCODER_PATH.exists():
		missing.append(str(DICT_UNIT_AUTOENCODER_PATH))
	for model_name, model_path in MODEL_PATHS.items():
		if not model_path.exists():
			missing.append(f"{model_name}: {model_path}")

	if missing:
		formatted = "\n".join(f"- {item}" for item in missing)
		raise FileNotFoundError(f"Missing required files:\n{formatted}")


def _load_panel(path: Path) -> pd.DataFrame:
	table = pq.read_table(path)
	return table.to_pandas(types_mapper=pd.ArrowDtype)


def _register_legacy_main_symbols() -> None:
	# Compatibilidade com payloads serializados quando as classes EIF viviam em __main__.
	# Artefatos novos referenciam models._eif_core (importado pelo joblib diretamente); importa-se de
	# models._eif, que re-exporta as classes, para tolerar a ausencia de _eif_core em ambientes antigos.
	import __main__ as main_mod

	eif_mod = importlib.import_module("models._eif")
	legacy_symbols = {
		"EIFTree": getattr(eif_mod, "EIFTree", None),
		"ExtendedIsolationForest": getattr(eif_mod, "ExtendedIsolationForest", None),
	}
	for name, symbol in legacy_symbols.items():
		if symbol is not None and not hasattr(main_mod, name):
			setattr(main_mod, name, symbol)


def _load_model_payload(path: Path) -> dict[str, Any]:
	# Le o arquivo inteiro em memoria antes do joblib.load (evita finalizer do lz4 sobre handle aberto).
	with open(path, "rb") as fp:
		blob = fp.read()
	buffer = io.BytesIO(blob)
	try:
		return joblib.load(buffer)
	except AttributeError as exc:
		# Legacy models may reference custom classes as __main__.ClassName.
		if "__main__" not in str(exc):
			raise
		_register_legacy_main_symbols()
		buffer.seek(0)
		return joblib.load(buffer)


def _score_group_a(model_name: str, payload: dict[str, Any], score_df: pd.DataFrame | np.ndarray) -> np.ndarray:
	model = payload["model"]
	X = score_df if isinstance(score_df, np.ndarray) else _prepare_scalar_matrix(score_df)
	if model_name in {"ecod", "hbos"}:
		active_mask = payload.get("active_mask")
		if active_mask is not None:
			mask = np.asarray(active_mask, dtype=bool).reshape(-1)
			if mask.ndim != 1:
				raise ValueError(f"Invalid active_mask for {model_name}: expected 1D mask.")
			if mask.shape[0] == X.shape[1]:
				X = X[:, mask]
			else:
				# Payload com lista compacta de features ativas (ex.: HBOS com 4 features): mapeia
				# nomes para as colunas da matriz escalar de 7 features.
				active_features = payload.get("active_features")
				if not isinstance(active_features, list) or len(active_features) != mask.shape[0]:
					raise ValueError(
						f"Invalid active_mask for {model_name}: expected len={X.shape[1]} or valid active_features."
					)
				feature_to_idx = {
					"mont_mi_z": 0,
					"mont_mi_wz": 0,
					"tipo_doc_hot": 1,
					"sin_data": 2,
					"cos_data": 3,
					"dias_ultimo": 4,
					"e_primeiro": 5,
					"log1p_var_median_3m": 6,
				}
				selected_idx: list[int] = []
				for feature_name, enabled in zip(active_features, mask):
					if not enabled:
						continue
					idx = feature_to_idx.get(str(feature_name))
					if idx is None:
						raise ValueError(
							f"Unknown active feature '{feature_name}' in payload for {model_name}."
						)
					selected_idx.append(int(idx))
				if not selected_idx:
					raise ValueError(f"Invalid active_mask for {model_name}: no active features after mapping.")
				X = X[:, np.asarray(selected_idx, dtype=np.int64)]

	scores_raw = model.decision_function(X)
	scores = np.asarray(scores_raw, dtype=np.float64)
	return scores


def _score_group_b(
	model_name: str,
	payload: dict[str, Any],
	score_df: pd.DataFrame | np.ndarray,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
) -> np.ndarray:
	model = payload["model"]
	if isinstance(score_df, np.ndarray):
		if model_name == "lof":
			robust_scaler = payload.get("scaler")
			if robust_scaler is None:
				raise KeyError("LOF payload missing scaler.")
			X = score_df.copy()
			scale_idx = SCALAR_FEATURES.index("log1p_var_median_3m")
			X[:, scale_idx] = robust_scaler.transform(X[:, [scale_idx]]).reshape(-1)
			np.clip(X, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=X)
		else:
			X = score_df
	else:
		robust_scaler = payload.get("scaler") if model_name == "lof" else None
		X = _prepare_model_matrix(score_df, account_dict, unit_dict, robust_scaler=robust_scaler)
	# Polaridade "maior = mais anomalo". isoforest/lof (sklearn) e eif seguem a convencao
	# decision_function = score_samples - offset_ (maior = mais normal), logo sao negados.
	# Para isoforest/lof usa-se -score_samples quando disponivel: e exatamente o atipico_degree do
	# modulo, entao threshold_degree do meta.json aplica-se na mesma escala.
	if model_name in NEGATED_DECISION_MODELS:
		score_fn = getattr(model, "score_samples", None) if model_name in {"isoforest", "lof"} else None
		if score_fn is not None:
			return -np.asarray(score_fn(X), dtype=np.float64)
		return -np.asarray(model.decision_function(X), dtype=np.float64)
	return np.asarray(model.decision_function(X), dtype=np.float64)


def _score_copod(payload: dict[str, Any]) -> np.ndarray:
	model = payload["model"]
	decision_scores = getattr(model, "decision_scores_", None)
	if decision_scores is None:
		raise AttributeError("COPOD payload has no decision_scores_ in model.")
	return np.asarray(decision_scores, dtype=np.float64)


def _score_kdeadaptive(payload: dict[str, Any], score_df: pd.DataFrame) -> np.ndarray:
	from models._kdeadaptive import _build_score_groups

	kde_models = payload["kde_models"]
	global_kde = payload["global_kde"]
	thresholds_by_size = payload.get("thresholds_by_size")

	# Thresholds reais do payload: o score analisado e o atipico_degree do modulo
	# (score_raw / threshold_usado), com limiar 1.0 para todos os grupos (individuais e fallback).
	groups_df = _build_score_groups(
		score_df,
		kde_models=kde_models,
		global_kde=global_kde,
		threshold=float(payload["threshold"]),
		threshold_global=float(payload["threshold_global"]),
		thresholds_by_size=thresholds_by_size,
	)
	if len(groups_df) == 0:
		return np.zeros((len(score_df),), dtype=np.float64)

	value_col = "atipico_degree"
	key_scores = groups_df[["no_conta_5d", "area_depto", value_col]].copy()
	key_scores["no_conta_5d"] = key_scores["no_conta_5d"].astype(str)
	key_scores["area_depto"] = key_scores["area_depto"].astype(str)

	ref_idx = pd.MultiIndex.from_frame(score_df[["no_conta_5d", "area_depto"]].astype(str))
	group_idx = pd.MultiIndex.from_frame(key_scores[["no_conta_5d", "area_depto"]])
	aligned = pd.to_numeric(
		key_scores.set_index(group_idx)[value_col].reindex(ref_idx),
		errors="coerce",
	).fillna(0.0)
	return aligned.to_numpy(dtype=np.float64, copy=False)


def _score_benfordregression(payload: dict[str, Any], score_df: pd.DataFrame) -> np.ndarray:
	from models._benfordregression import _build_regression_dataset, _score_groups

	periods_map_raw = payload["periods_map"]
	periods_map: dict[tuple[str, str], int] = {}
	for key, val in periods_map_raw.items():
		if "|" in key:
			lhs, rhs = key.split("|", 1)
			periods_map[(str(lhs), str(rhs))] = int(val)

	score_groups_dataset = _build_regression_dataset(
		score_df,
		area_encoder=payload["area_encoder"],
		no_conta_1d_map=payload["no_conta_1d_map"],
		periods_map=periods_map,
		min_lancamentos=0,
		aggregate_monthly=False,
	)

	groups_df = _score_groups(
		score_groups_dataset=score_groups_dataset,
		model_1d=payload["model_1d"],
		model_1d_name=payload["model_1d_selected"],
		model_2d=payload["model_2d"],
		model_2d_name=payload["model_2d_selected"],
		# Thresholds reais do payload: atipico_degree do modulo, limiar 1.0.
		threshold_1d=float(payload["threshold_1d"]),
		threshold_2d=float(payload["threshold_2d"]),
		fallback_dict=payload["fallback_dict"],
	)

	if len(groups_df) == 0:
		return np.zeros((len(score_df),), dtype=np.float64)

	key_scores = groups_df[["no_conta_5d", "area_depto", "atipico_degree"]].copy()
	key_scores["no_conta_5d"] = key_scores["no_conta_5d"].astype(str)
	key_scores["area_depto"] = key_scores["area_depto"].astype(str)

	ref_idx = pd.MultiIndex.from_frame(score_df[["no_conta_5d", "area_depto"]].astype(str))
	group_idx = pd.MultiIndex.from_frame(key_scores[["no_conta_5d", "area_depto"]])
	aligned = pd.to_numeric(
		key_scores.set_index(group_idx)["atipico_degree"].reindex(ref_idx),
		errors="coerce",
	).fillna(0.0)
	return aligned.to_numpy(dtype=np.float64, copy=False)


def _load_model_meta(model_name: str) -> dict[str, Any] | None:
	path = MODEL_META_PATHS.get(model_name)
	if path is None or not path.exists():
		return None
	try:
		with open(path, "r", encoding="utf-8-sig") as fp:
			meta = json.load(fp)
	except Exception as exc:
		print(f"WARN: {model_name}: meta.json ilegivel ({type(exc).__name__}: {exc}); threshold atual sem meta.")
		return None
	return meta if isinstance(meta, dict) else None


def _resolve_current_threshold(model_name: str, payload: dict[str, Any], meta: dict[str, Any] | None) -> tuple[float | None, str]:
	"""Threshold vigente na MESMA escala do score analisado.

	- kdeadaptive/benfordregression: score = atipico_degree do modulo -> limiar 1.0.
	- demais: threshold_degree do <m>_meta.json (escala de decision_function / -score_samples);
	  fallback para o proprio payload (threshold_/ -offset_) quando o meta nao existe.
	"""
	if model_name in GROUP_SCORED_MODELS:
		return 1.0, "atipico_degree (limiar 1.0)"
	if meta is not None:
		raw = meta.get("threshold_degree")
		if raw is not None:
			value = float(raw)
			if np.isfinite(value):
				return value, f"{MODEL_META_PATHS[model_name].name}:threshold_degree"
	model = payload.get("model")
	raw = payload.get("threshold_degree")
	if raw is None and model is not None:
		if model_name in {"isoforest", "lof"} and getattr(model, "offset_", None) is not None:
			raw = -float(model.offset_)
		elif getattr(model, "threshold_", None) is not None:
			raw = model.threshold_
	if raw is not None:
		value = float(raw)
		if np.isfinite(value):
			return value, "payload"
	return None, "indisponivel (quantil 1-contamination_current)"


def _collect_scores(
	model_name: str,
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	precomputed: dict[str, np.ndarray] | None = None,
	payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
	payload_obj = payload if payload is not None else _load_model_payload(MODEL_PATHS[model_name])
	signal = "normalizado: maior = mais anomalo"

	if model_name in GROUP_A_MODELS:
		scalar_matrix = precomputed.get("scalar_matrix") if precomputed else None
		source = scalar_matrix if scalar_matrix is not None else score_df
		arr = _score_group_a(model_name, payload_obj, source)
		result = {
			"scores": arr,
			"aligned": True,
			"score_source": "decision_function(painel_score)",
			"score_signal": signal,
		}
	elif model_name in GROUP_B_MODELS:
		model_matrix = precomputed.get("model_matrix_unscaled") if precomputed else None
		source = model_matrix if model_matrix is not None else score_df
		arr = _score_group_b(model_name, payload_obj, source, account_dict, unit_dict)
		if model_name in {"isoforest", "lof"} and hasattr(payload_obj.get("model"), "score_samples"):
			score_source = "-score_samples(painel_score) (= atipico_degree do modulo)"
		elif model_name in NEGATED_DECISION_MODELS:
			score_source = "-decision_function(painel_score)"
		else:
			score_source = "decision_function(painel_score)"
		result = {
			"scores": arr,
			"aligned": True,
			"score_source": score_source,
			"score_signal": signal,
		}
	elif model_name == "copod":
		arr = _score_copod(payload_obj)
		result = {
			"scores": arr,
			"aligned": False,
			"score_source": "decision_scores_ do treino (proxy)",
			"score_signal": signal,
			"copod_proxy": True,
			"copod_proxy_note": "COPOD: proxy com decision_scores_ do treino; parquet por registro do painel_score nao e alinhavel com score de treino.",
		}
	elif model_name == "kdeadaptive":
		arr = _score_kdeadaptive(payload_obj, score_df)
		result = {
			"scores": arr,
			"aligned": True,
			"score_source": "_build_score_groups(painel_score completo) -> atipico_degree (thresholds do payload)",
			"score_signal": signal,
		}
	elif model_name == "benfordregression":
		arr = _score_benfordregression(payload_obj, score_df)
		result = {
			"scores": arr,
			"aligned": True,
			"score_source": "_score_groups(painel_score completo) -> atipico_degree (thresholds do payload)",
			"score_signal": signal,
		}
	else:
		raise ValueError(f"Unknown model: {model_name}")

	threshold_current, threshold_source = _resolve_current_threshold(model_name, payload_obj, _load_model_meta(model_name))
	result["threshold_current"] = threshold_current
	result["threshold_current_source"] = threshold_source
	return result


def _build_scores_frame(score_df: pd.DataFrame, all_scores: dict[str, dict[str, Any]]) -> pd.DataFrame:
	out = score_df[["id", "no_conta_5d", "area_depto"]].copy()
	n_rows = len(out)
	if n_rows == 0:
		return out

	# Ordem deterministica das colunas: ordem de MODEL_PATHS, nao a ordem de conclusao dos workers.
	for model_name in MODEL_PATHS:
		data = all_scores.get(model_name)
		if data is None or not data.get("aligned", False):
			continue

		scores = np.asarray(data.get("scores", np.array([], dtype=np.float64)), dtype=np.float64)
		if scores.shape[0] != n_rows:
			raise ValueError(
				f"Aligned score length mismatch for {model_name}: got {scores.shape[0]}, expected {n_rows}."
			)

		out[f"score_{model_name}"] = scores.astype(np.float32, copy=False)

	return out


def _save_scores_parquet(scores_df: pd.DataFrame, timestamp: str) -> Path:
	output_path = OUTPUT_DIR / f"scores_raw_{timestamp}.parquet"
	table = pa.Table.from_pandas(scores_df, preserve_index=False)
	pq.write_table(table, output_path, compression="snappy")
	return output_path


def _compute_elbow_analysis(
	all_scores: dict[str, dict[str, Any]],
	errors: dict[str, str],
	timestamp: str,
	n_records_scored: int,
	prefilter_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
	analysis: dict[str, Any] = {
		"generated_at": datetime.now().isoformat(timespec="seconds"),
		"timestamp": timestamp,
		"painel_score_path": str(PANEL_SCORE_PATH),
		"n_records_scored": int(n_records_scored),
		"method": METHOD_NAME,
		"method_description": METHOD_DESCRIPTION,
		"method_note": "Heuristica de apoio a decisao humana; nao e calibracao automatica.",
		"prefilter": prefilter_summary or {"enabled": False, "reason": "not_reported"},
		"models": {},
	}

	for model_name in MODEL_PATHS:
		if model_name in errors:
			analysis["models"][model_name] = {
				"contamination_current": float(CONTAMINATION_CURRENT[model_name]),
				"error": errors[model_name],
				"requires_retrain_if_changed": True,
			}
			continue

		model_info = all_scores.get(model_name)
		if model_info is None:
			analysis["models"][model_name] = {
				"contamination_current": float(CONTAMINATION_CURRENT[model_name]),
				"error": "model not processed",
				"requires_retrain_if_changed": True,
			}
			continue

		scores = np.asarray(model_info.get("scores", np.array([], dtype=np.float64)), dtype=np.float64)
		elbow = compute_elbow_candidates(scores)
		# A curva percentil/delta e reaproveitada pelos graficos e tabelas do HTML (calculo unico).
		model_info["curve"] = elbow.get("curve")
		threshold_current = model_info.get("threshold_current")
		analysis["models"][model_name] = {
			"contamination_current": float(CONTAMINATION_CURRENT[model_name]),
			"score_source": model_info.get("score_source", "unknown"),
			"score_signal": model_info.get("score_signal", "normalizado: maior = mais anomalo"),
			"threshold_current": None if threshold_current is None else float(threshold_current),
			"threshold_current_source": model_info.get("threshold_current_source", "indisponivel"),
			"scores_stats": elbow["scores_stats"],
			"delta_stats": elbow["delta_stats"],
			"candidates": elbow["candidates"],
			"fallback_used_central": bool(elbow["candidates"].get("central", {}).get("fallback_used", False)),
			"copod_proxy": bool(model_info.get("copod_proxy", False)),
			"requires_retrain_if_changed": True,
		}
		if model_name == "copod":
			analysis["models"][model_name]["copod_proxy_note"] = model_info.get(
				"copod_proxy_note",
				"COPOD proxy analysis from training decision scores.",
			)
			analysis["models"][model_name]["included_in_scores_parquet"] = False

	return analysis


def _analysis_json_name(timestamp: str) -> str:
	return f"contamination_elbow_analysis_{timestamp}.json"


def _save_analysis_json(analysis: dict[str, Any], timestamp: str) -> Path:
	# Arquivo datado: o analysis_sha256 do audit (set_contamination) passa a apontar para esta execucao.
	output_path = OUTPUT_DIR / _analysis_json_name(timestamp)
	with open(output_path, "w", encoding="utf-8") as fp:
		json.dump(analysis, fp, indent=2, ensure_ascii=True, allow_nan=False)
	return output_path


def _build_decisions_template(analysis: dict[str, Any], analysis_file_path: str) -> dict[str, Any]:
	template: dict[str, Any] = {
		"_metadata": {
			"analysis_file": str(analysis_file_path),
			"analyst": "<PREENCHER>",
			"decision_date": datetime.now().strftime("%Y-%m-%d"),
			"justification": "<PREENCHER>",
			"approved": False,
		},
		"decisions": {},
	}

	models_info = analysis.get("models", {})
	if not isinstance(models_info, dict):
		return template

	for model_name in MODEL_PATHS:
		model_data = models_info.get(model_name, {})
		if not isinstance(model_data, dict):
			model_data = {}

		c_current = float(CONTAMINATION_CURRENT[model_name])
		candidates = model_data.get("candidates", {})
		central_block = candidates.get("central", {}) if isinstance(candidates, dict) else {}
		c_central = central_block.get("contamination_suggested") if isinstance(central_block, dict) else None
		fallback_used = bool(central_block.get("fallback_used", False)) if isinstance(central_block, dict) else False

		if c_central is None or fallback_used:
			# Sem salto robusto: nao sugerir valor; o analista decide explicitamente.
			c_new = None
			candidate_used = "none"
		else:
			c_new = float(c_central)
			candidate_used = "central"

		decision: dict[str, Any] = {
			"contamination_current": c_current,
			"contamination_new": c_new,
			"candidate_used": candidate_used,
			"fallback_used": fallback_used,
			"justification": "<PREENCHER>",
		}
		if fallback_used:
			decision["note"] = (
				"Sem salto robusto no elbow (fallback_used=true); contamination_new deixado vazio. "
				f"Valor de fallback (maior delta): {c_central}."
			)
		template["decisions"][model_name] = decision

	return template


def _save_decisions_template(analysis: dict[str, Any], timestamp: str) -> Path:
	analysis_path_rel = Path("output/analyze") / _analysis_json_name(timestamp)
	template = _build_decisions_template(analysis, analysis_file_path=analysis_path_rel.as_posix())
	output_path = OUTPUT_DIR / f"contamination_decisions_template_{timestamp}.json"
	with open(output_path, "w", encoding="utf-8") as fp:
		json.dump(template, fp, indent=2, ensure_ascii=True)
	return output_path


def _scores_for_hist_plot(scores: np.ndarray) -> tuple[np.ndarray, float]:
	arr = np.asarray(scores, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return np.array([1.0], dtype=np.float64), 0.0

	min_v = float(np.min(arr))
	shift = 0.0
	if min_v <= 0.0:
		shift = abs(min_v) + 1e-6
	return arr + shift, shift


def _plot_model_panel(
	model_name: str,
	scores: np.ndarray,
	contamination_current: float,
	model_analysis: dict[str, Any],
	current_threshold: float | None = None,
	curve: dict[str, Any] | None = None,
) -> str:
	arr = np.asarray(scores, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		fig, ax = plt.subplots(figsize=(12, 2))
		ax.text(0.5, 0.5, f"{model_name}: no valid score data", ha="center", va="center")
		ax.axis("off")
		buf = io.BytesIO()
		fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
		plt.close(fig)
		return base64.b64encode(buf.getvalue()).decode("ascii")

	if curve is None:
		curve = _percentile_delta_curve(arr)
	percentiles = curve["percentiles"]
	scores_at_pct = curve["scores_at_pct"]
	deltas_smooth = curve["deltas_smooth"]

	delta_stats = model_analysis.get("delta_stats", {})
	median_d = delta_stats.get("median")
	effective_mad = delta_stats.get("effective_mad")

	candidates = model_analysis.get("candidates", {})
	# "threshold atual" = threshold_degree do meta.json (mesma escala do score); quantil so como fallback.
	if current_threshold is None:
		current_threshold = float(np.percentile(arr, 100.0 * (1.0 - float(contamination_current))))
		threshold_label = "threshold atual (quantil 1-c, meta indisponivel)"
	else:
		current_threshold = float(current_threshold)
		threshold_label = "threshold atual (meta.json)"

	fig = plt.figure(figsize=(14, 11))
	gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.0], hspace=0.35)

	ax1 = fig.add_subplot(gs[0, 0])
	hist_scores, shift = _scores_for_hist_plot(arr)
	thr_plot = current_threshold + shift
	ax1.hist(hist_scores, bins=80, color="#1f77b4", alpha=0.85)
	if thr_plot > 0.0:
		ax1.axvline(thr_plot, color="#d62728", linestyle="--", linewidth=2.0, label=threshold_label)
		ax1.legend(loc="best")
	ax1.set_xscale("log")
	ax1.set_title(f"{model_name} - Histograma de scores (escala log no eixo X)")
	xlabel = "score normalizado"
	if shift > 0.0:
		xlabel += f" (shift +{shift:.6g} para log)"
	ax1.set_xlabel(xlabel)
	ax1.set_ylabel("frequencia")

	ax2 = fig.add_subplot(gs[1, 0])
	ax2.plot(percentiles, scores_at_pct, color="#2ca02c", linewidth=1.6, label="percentil vs score")
	ax2.axhline(current_threshold, color="#d62728", linestyle=":", linewidth=1.2, label=threshold_label)
	color_map = {
		"conservador": "#9467bd",
		"central": "#ff7f0e",
		"agressivo": "#8c564b",
	}
	for label, cand in candidates.items():
		elbow_pct = cand.get("elbow_percentile")
		if elbow_pct is None:
			continue
		text = f"{label} (fallback)" if cand.get("fallback_used") else label
		ax2.axvline(float(elbow_pct), color=color_map.get(label, "#444444"), linestyle="--", linewidth=1.4)
		ax2.text(float(elbow_pct), float(np.max(scores_at_pct)), text, rotation=90, va="top", fontsize=8)

	ax2.set_title("Curva percentil vs score (95%-100%)")
	ax2.set_xlabel("percentil")
	ax2.set_ylabel("score")
	ax2.grid(alpha=0.25)
	ax2.legend(loc="best", fontsize=8)

	ax3 = fig.add_subplot(gs[2, 0])
	ax3.plot(percentiles[1:], deltas_smooth, color="#17becf", linewidth=1.5, label="delta normalizado suavizado")
	if median_d is not None and effective_mad is not None:
		for k, name, color in [(7, "conservador", "#9467bd"), (5, "central", "#ff7f0e"), (3, "agressivo", "#8c564b")]:
			thr = float(median_d) + float(k) * float(effective_mad)
			ax3.axhline(thr, color=color, linestyle="--", linewidth=1.0, label=f"{name} (k={k})")

	ax3.set_title("Deltas entre percentis consecutivos (normalizados pelo IQR da janela)")
	ax3.set_xlabel("percentil")
	ax3.set_ylabel("delta")
	ax3.grid(alpha=0.25)
	ax3.legend(loc="best", ncol=2, fontsize=8)

	buf = io.BytesIO()
	fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
	plt.close(fig)
	return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_top_percentiles_table(scores: np.ndarray, top_n: int = 20, curve: dict[str, Any] | None = None) -> str:
	arr = np.asarray(scores, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return "<p>No data.</p>"

	if curve is None:
		curve = _percentile_delta_curve(arr)
	percentiles = curve["percentiles"]
	scores_at_pct = curve["scores_at_pct"]
	deltas = curve["deltas"]

	idxs = np.arange(max(1, len(percentiles) - top_n), len(percentiles))
	rows: list[str] = []
	rows.append("<table><thead><tr><th>percentile</th><th>score</th><th>delta_norm_prev</th></tr></thead><tbody>")
	for idx in idxs:
		pct = float(percentiles[idx])
		score_v = float(scores_at_pct[idx])
		delta_v = float(deltas[idx - 1]) if idx > 0 else float("nan")
		rows.append(
			"<tr>"
			f"<td>{pct:.2f}</td>"
			f"<td>{score_v:.8g}</td>"
			f"<td>{delta_v:.8g}</td>"
			"</tr>"
		)
	rows.append("</tbody></table>")
	return "".join(rows)


def _generate_html_report(analysis: dict[str, Any], all_scores: dict[str, dict[str, Any]], timestamp: str) -> Path:
	output_path = OUTPUT_DIR / f"contamination_elbow_report_{timestamp}.html"
	model_rows: list[str] = []
	prefilter = analysis.get("prefilter", {}) if isinstance(analysis, dict) else {}
	prefilter_enabled = bool(prefilter.get("enabled", False))
	prefilter_top_fraction = prefilter.get("top_fraction", "n/a")
	prefilter_candidate_count = prefilter.get("candidate_count", "n/a")
	prefilter_candidate_fraction = prefilter.get("candidate_fraction", "n/a")
	prefilter_mode = prefilter.get("candidate_mode", "n/a")
	prefilter_reason = prefilter.get("reason", "n/a")
	if isinstance(prefilter_candidate_fraction, (float, int)):
		prefilter_candidate_fraction_text = f"{float(prefilter_candidate_fraction):.2%}"
	else:
		prefilter_candidate_fraction_text = str(prefilter_candidate_fraction)

	for model_name in MODEL_PATHS:
		model_info = analysis["models"].get(model_name, {})
		cand = model_info.get("candidates", {})

		def _fmt_candidate(label: str) -> str:
			block = cand.get(label, {}) if isinstance(cand, dict) else {}
			value = block.get("contamination_suggested")
			if value is None:
				return "n/a"
			text = f"{float(value):.6f}"
			if block.get("fallback_used"):
				text += " (fallback)"
			return text

		err = model_info.get("error")
		if err:
			model_rows.append(
				"<tr>"
				f"<td>{model_name}</td>"
				f"<td>{float(model_info.get('contamination_current', np.nan)):.6f}</td>"
				"<td colspan='4'>erro</td>"
				f"<td>{str(err)}</td>"
				"</tr>"
			)
		else:
			central_block = cand.get("central", {}) if isinstance(cand, dict) else {}
			fallback_text = "sim" if central_block.get("fallback_used") else "nao"
			model_rows.append(
				"<tr>"
				f"<td>{model_name}</td>"
				f"<td>{float(model_info.get('contamination_current', np.nan)):.6f}</td>"
				f"<td>{_fmt_candidate('conservador')}</td>"
				f"<td>{_fmt_candidate('central')}</td>"
				f"<td>{_fmt_candidate('agressivo')}</td>"
				f"<td>{fallback_text}</td>"
				"<td>ok</td>"
				"</tr>"
			)

	panels: list[str] = []
	for model_name in MODEL_PATHS:
		model_info = analysis["models"].get(model_name, {})
		if "error" in model_info:
			panels.append(
				"<section class='panel'>"
				f"<h3>{model_name}</h3>"
				f"<p><strong>Erro:</strong> {model_info['error']}</p>"
				"</section>"
			)
			continue

		score_info = all_scores.get(model_name)
		if score_info is None:
			panels.append(
				"<section class='panel'>"
				f"<h3>{model_name}</h3>"
				"<p>Sem dados de score.</p>"
				"</section>"
			)
			continue

		score_array = np.asarray(score_info["scores"], dtype=np.float64)
		curve = score_info.get("curve")
		threshold_current = model_info.get("threshold_current")
		image_b64 = _plot_model_panel(
			model_name=model_name,
			scores=score_array,
			contamination_current=float(model_info.get("contamination_current", 0.0025)),
			model_analysis=model_info,
			current_threshold=None if threshold_current is None else float(threshold_current),
			curve=curve,
		)
		top_table = _build_top_percentiles_table(score_array, top_n=20, curve=curve)

		note_html = ""
		if model_name == "copod":
			note_html = (
				"<p class='note'><strong>COPOD proxy:</strong> "
				"score baseado em decision_scores_ de treino. "
				"Nao ha coluna por registro no parquet de scores (opcao A).</p>"
			)
		central_block = model_info.get("candidates", {}).get("central", {}) if isinstance(model_info.get("candidates"), dict) else {}
		if central_block.get("fallback_used"):
			note_html += (
				"<p class='note'><strong>Fallback:</strong> nenhum salto robusto detectado (delta > mediana + k*MAD); "
				"o candidato exibido e o maior delta da janela e o template deixa contamination_new vazio.</p>"
			)
		threshold_text = "n/a" if threshold_current is None else f"{float(threshold_current):.6g}"

		panels.append(
			"<section class='panel'>"
			f"<h3>{model_name}</h3>"
			f"<p><strong>Fonte:</strong> {model_info.get('score_source', 'n/a')}</p>"
			f"<p><strong>Sinal:</strong> {model_info.get('score_signal', 'n/a')}</p>"
			f"<p><strong>Threshold atual:</strong> {threshold_text} ({model_info.get('threshold_current_source', 'n/a')})</p>"
			f"{note_html}"
			f"<img alt='panel-{model_name}' src='data:image/png;base64,{image_b64}' />"
			"<h4>Top-20 percentis</h4>"
			f"{top_table}"
			"</section>"
		)

	html = f"""
<!DOCTYPE html>
<html lang=\"pt-BR\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Contamination Calibration Report - {timestamp}</title>
  <style>
	body {{ font-family: 'Segoe UI', Tahoma, sans-serif; margin: 20px; color: #222; background: #f8f9fb; }}
	h1, h2, h3, h4 {{ margin: 0.2rem 0 0.6rem; }}
	.meta {{ padding: 12px; background: #eef3fb; border: 1px solid #d5e1f3; border-radius: 8px; }}
	.prefilter {{ margin-top: 10px; padding: 10px; background: #f7fbf7; border: 1px solid #cfe7cf; border-radius: 8px; }}
	table {{ border-collapse: collapse; width: 100%; margin: 8px 0 18px; background: #fff; }}
	th, td {{ border: 1px solid #d7dce5; padding: 6px 8px; text-align: left; font-size: 13px; }}
	th {{ background: #f0f3f8; }}
	.panel {{ margin: 24px 0; padding: 14px; border: 1px solid #d7dce5; border-radius: 10px; background: #fff; }}
	img {{ width: 100%; max-width: 1200px; border: 1px solid #d7dce5; border-radius: 8px; }}
	.note {{ color: #7d4b12; background: #fff4e5; border: 1px solid #ffd7a6; padding: 8px; border-radius: 6px; }}
	@media (max-width: 900px) {{
	  body {{ margin: 10px; }}
	  th, td {{ font-size: 12px; }}
	}}
  </style>
</head>
<body>
  <h1>Contamination Calibration - Elbow Analysis</h1>
  <div class=\"meta\">
	<p><strong>Generated at:</strong> {analysis['generated_at']}</p>
	<p><strong>Painel score path:</strong> {analysis['painel_score_path']}</p>
	<p><strong>Records scored:</strong> {analysis['n_records_scored']}</p>
	<p><strong>Method:</strong> {analysis.get('method', 'n/a')}</p>
	<p><strong>Description:</strong> {analysis.get('method_description', 'n/a')}</p>
	<p><strong>Note:</strong> {analysis.get('method_note', 'n/a')}</p>
	<div class="prefilter">
	  <p><strong>Prefilter enabled:</strong> {prefilter_enabled}</p>
	  <p><strong>Top fraction:</strong> {prefilter_top_fraction}</p>
	  <p><strong>Candidates:</strong> {prefilter_candidate_count} ({prefilter_candidate_fraction_text})</p>
	  <p><strong>Mode:</strong> {prefilter_mode}</p>
	  <p><strong>Reason:</strong> {prefilter_reason}</p>
	</div>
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
		<th>Fallback (central)</th>
		<th>Status</th>
	  </tr>
	</thead>
	<tbody>
	  {''.join(model_rows)}
	</tbody>
  </table>

  <h2>Model Panels</h2>
  {''.join(panels)}

  <h2>Methodological Notes</h2>
  <ul>
	<li>Metodo heuristico para suporte a decisao humana; nao e calibracao automatica.</li>
	<li>Quando nao ha salto robusto, o candidato e marcado como fallback e o template deixa contamination_new vazio.</li>
	<li>"Threshold atual" e o threshold_degree do meta.json do modelo, na mesma escala do score analisado (kdeadaptive/benfordregression: atipico_degree, limiar 1.0).</li>
	<li>COPOD usa proxy de treino e e reportado sem coluna por registro no parquet.</li>
	<li>Quando prefilter estiver ativo, fastabod/lof/knn sao avaliados apenas nos candidatos e expandidos para o total com piso seguro por modelo; kdeadaptive e benfordregression (score por grupo) usam sempre o painel completo.</li>
  </ul>
</body>
</html>
"""

	with open(output_path, "w", encoding="utf-8") as fp:
		fp.write(html)
	return output_path


if __name__ == "__main__":
	logger = get_general_logger(__file__)
	step_start = datetime.now()
	result = "ok"
	try:
		main(logger=logger)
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
			process_step="analyze_contamination - pipeline completo",
			start_time=step_start,
			end_time=step_end,
			result=result,
		)
