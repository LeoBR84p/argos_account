"""Analise de contamination (cotovelo) sobre a distribuicao de referencia persistida no treino de cada modelo.

Cada modelo com contamination grava no payload (.joblib) a chave `recalibration` (schema 1): `reference` e a
distribuicao de graus (orientacao de atipico_degree: maior = mais atipico) da qual o limite de decisao sai como
quantil 1-contamination (`rule` descreve a regra). O cotovelo e procurado NESSA distribuicao, a mesma que o modo
`--recalibrate` do modelo usa para recalcular o limite: escolher a contamination aqui e aplica-la com
set_contamination + `<modelo> --recalibrate` nao exige retreino. Nenhum painel e lido e nada e repontuado.
Artefato sem `recalibration` (treinado com versao anterior do codigo) -> erro pedindo retreino.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import base64
import html as html_lib
import io
import json
import traceback

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event

from config import (
	BENFORDREGRESSION_CONTAMINATION,
	COPOD_CONTAMINATION,
	ECOD_CONTAMINATION,
	EIF_CONTAMINATION,
	FABOD_CONTAMINATION,
	GMM_CONTAMINATION,
	HBOS_CONTAMINATION,
	ISOFOR_CONTAMINATION,
	KDEADAPTIVE_CONTAMINATION,
	KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
	KNN_CONTAMINATION,
	LOF_CONTAMINATION,
	MCD_CONTAMINATION,
)
from paths import (
	ANALYZE_DIR,
	BENFORDREGRESSION_META_PATH,
	BENFORDREGRESSION_MODEL_PATH,
	COPOD_META_PATH,
	COPOD_MODEL_PATH,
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
)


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

# <m>_meta.json de cada modelo: fallback da contamination do artefato quando o payload nao a registra.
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

# Ordem de processamento e do menu do analyze_contamination_single (indices estaveis).
MODEL_ORDER: list[str] = [
	"ecod",
	"fastabod",
	"gmm",
	"hbos",
	"mcd",
	"eif",
	"isoforest",
	"knn",
	"lof",
	"benfordregression",
	"copod",
	"kdeadaptive",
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

RECALIBRATION_SCHEMA_VERSION = 1
SOURCE_LABEL = "distribuicao de referencia persistida no treino"
SOURCE_NOTE = (
	"Graus lidos de payload['recalibration']['reference'] de cada artefato: a mesma distribuicao da qual o "
	"limite de decisao sai como quantil 1-contamination (regra em recalibration.rule). Nenhum painel e lido e "
	"nada e repontuado. A contamination escolhida e aplicada com set_contamination + `<modelo> --recalibrate` "
	"(sem retreino) e depois `--score-only`."
)
DEFAULT_DEGREE_ORIENTATION = "maior = mais atipico"

# Chaves de `recalibration` que podem nomear explicitamente a distribuicao primaria (a do limite final).
PRIMARY_REFERENCE_HINT_KEYS = ("primary_reference", "reference_primary", "threshold_reference", "primary")
# kdeadaptive (regra em recalibration.rule): `threshold` = quantil 1-c do score_raw das unidades (grupo, mes) COM
# modelo proprio do painel_test sob o auxiliar (reference.holdout_score_raw, mascara ~holdout_is_fallback) quando
# ha >= KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS delas; senao das unidades com modelo do leave-one-out do modelo final
# (reference.loo_score_raw, ~loo_is_fallback; todas, se nenhuma). threshold_global/thresholds_by_size sao
# variantes por fallback/faixa de n_obs do mesmo score.
KDE_HOLDOUT_KEY = "holdout_score_raw"
KDE_LOO_KEY = "loo_score_raw"
# Modelos com mais de uma distribuicao em `reference`: nomes (em ordem de preferencia) da que define o limite
# final. benfordregression: degree K-fold combinado, do qual sai `threshold_final` (os MAD 1d/2d so definem
# t1/t2, que normalizam o degree; sem o degree persistido, ele e reconstruido deles).
PRIMARY_REFERENCE_PREFERENCE: dict[str, tuple[str, ...]] = {
	"benfordregression": (
		"final",
		"threshold_final",
		"degree",
		"degree_oof",
		"degree_final",
		"oof_degree",
	),
}


class RecalibrationMissingError(RuntimeError):
	"""Artefato sem `recalibration` utilizavel (treinado com versao anterior do codigo): exige retreino."""


def main(logger: Any | None = None) -> None:
	active_logger = logger or get_general_logger(__file__)
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	model_names = _ordered_model_names()
	total_stage_count = 5 + len(model_names)
	with tqdm(total=total_stage_count, desc="Pipeline Analyze Contamination", unit="etapa") as pbar:
		step_start = datetime.now()
		_validate_inputs()
		pbar.set_postfix_str("artefatos presentes")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"1/{total_stage_count} - validar inputs (artefatos dos modelos)",
			start_time=step_start,
			end_time=datetime.now(),
			result="inputs_ok",
		)

		all_scores, errors = _collect_references(
			model_names,
			pbar=pbar,
			logger=active_logger,
			first_stage=2,
			total_stage_count=total_stage_count,
		)

		step = 2 + len(model_names)
		step_start = datetime.now()
		analysis = _compute_elbow_analysis(all_scores=all_scores, errors=errors, timestamp=TIMESTAMP)
		pbar.set_postfix_str("elbow computado")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"{step}/{total_stage_count} - calcular analise elbow",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"models_ok={len(all_scores)}; models_error={len(errors)}; source={SOURCE_LABEL}",
		)

		step += 1
		step_start = datetime.now()
		analysis_json_path = _save_analysis_json(analysis, TIMESTAMP)
		pbar.set_postfix_str("json salvo")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"{step}/{total_stage_count} - persistir contamination_elbow_analysis json",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={analysis_json_path.name}",
		)

		step += 1
		step_start = datetime.now()
		decisions_template_path = _save_decisions_template(analysis, TIMESTAMP)
		pbar.set_postfix_str("template salvo")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"{step}/{total_stage_count} - persistir contamination_decisions_template",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={decisions_template_path.name}",
		)

		step += 1
		step_start = datetime.now()
		html_report_path = _generate_html_report(analysis, all_scores, timestamp=TIMESTAMP)
		pbar.set_postfix_str("html salvo")
		pbar.update(1)
		log_execution_event(
			active_logger,
			executed_file=__file__,
			process_step=f"{step}/{total_stage_count} - persistir contamination_elbow_report html",
			start_time=step_start,
			end_time=datetime.now(),
			result=f"path={html_report_path.name}",
		)

	print("\nArtifacts generated:")
	print(f"  - {analysis_json_path}")
	print(f"  - {decisions_template_path}")
	print(f"  - {html_report_path}")


def _ordered_model_names() -> list[str]:
	return list(MODEL_ORDER)


def _model_script(model_name: str) -> str:
	return f"src/models/_{model_name}.py"


def _retrain_hint(model_name: str) -> str:
	return (
		f"retreine o modelo com a versao atual do codigo (python {_model_script(model_name)} --train-only) "
		"para persistir a distribuicao de referencia"
	)


def _validate_inputs(model_names: list[str] | None = None) -> None:
	"""Artefatos (.joblib) dos modelos analisados; paineis e dicionarios IK nao sao lidos."""
	names = _ordered_model_names() if model_names is None else list(model_names)
	missing = [f"{name}: {MODEL_PATHS[name]} (rode {_model_script(name)} --train-only)" for name in names if not MODEL_PATHS[name].exists()]
	if missing:
		formatted = "\n".join(f"- {item}" for item in missing)
		raise FileNotFoundError(f"Missing required files:\n{formatted}")


def _load_model_payload(path: Path) -> dict[str, Any]:
	# Le o arquivo inteiro em memoria antes do joblib.load (evita finalizer do lz4 sobre handle aberto).
	with open(path, "rb") as fp:
		blob = fp.read()
	try:
		payload = joblib.load(io.BytesIO(blob))
	except AttributeError as exc:
		# Artefatos com classes serializadas em __main__ (EIF antigo) sao anteriores a `recalibration`.
		if "__main__" not in str(exc):
			raise
		raise RecalibrationMissingError(
			f"{path.name}: artefato legado (classes serializadas em __main__), sem distribuicao de referencia; "
			"retreine o modelo com a versao atual do codigo."
		) from exc
	if not isinstance(payload, dict):
		raise RecalibrationMissingError(f"{path.name}: payload em formato inesperado ({type(payload).__name__}); retreine o modelo.")
	return payload


def _load_model_meta(model_name: str) -> dict[str, Any] | None:
	path = MODEL_META_PATHS.get(model_name)
	if path is None or not path.exists():
		return None
	try:
		with open(path, "r", encoding="utf-8-sig") as fp:
			meta = json.load(fp)
	except Exception as exc:
		print(f"WARN: {model_name}: meta.json ilegivel ({type(exc).__name__}: {exc}); contamination do artefato sem meta.")
		return None
	return meta if isinstance(meta, dict) else None


def _extract_recalibration(model_name: str, payload: dict[str, Any], artifact_path: Path | None = None) -> dict[str, Any]:
	"""payload["recalibration"] validado (schema 1, `reference` nao vazio); senao RecalibrationMissingError."""
	artifact = (artifact_path or MODEL_PATHS[model_name]).name
	recal = payload.get("recalibration")
	if not isinstance(recal, dict):
		raise RecalibrationMissingError(
			f"{model_name}: artefato {artifact} sem a chave 'recalibration' (treinado com versao anterior do codigo); "
			f"{_retrain_hint(model_name)}."
		)
	version = recal.get("schema_version", payload.get("recalibration_schema_version"))
	try:
		version_ok = version is not None and int(version) == RECALIBRATION_SCHEMA_VERSION
	except (TypeError, ValueError):
		version_ok = False
	if not version_ok:
		raise RecalibrationMissingError(
			f"{model_name}: artefato {artifact} com recalibration.schema_version={version!r} (esperado "
			f"{RECALIBRATION_SCHEMA_VERSION}); {_retrain_hint(model_name)}."
		)
	reference = recal.get("reference")
	if not isinstance(reference, dict) or not reference:
		raise RecalibrationMissingError(
			f"{model_name}: artefato {artifact} sem distribuicao em recalibration.reference; {_retrain_hint(model_name)}."
		)
	return recal


def _reference_arrays(model_name: str, recal: dict[str, Any]) -> dict[str, np.ndarray]:
	"""Distribuicoes de `reference` como vetores float64 (ordem de insercao do payload)."""
	arrays: dict[str, np.ndarray] = {}
	for key, value in recal["reference"].items():
		if value is None:
			continue
		try:
			arr = np.asarray(value, dtype=np.float64).reshape(-1)
		except (TypeError, ValueError) as exc:
			raise RecalibrationMissingError(
				f"{model_name}: recalibration.reference[{key!r}] nao numerico ({exc}); {_retrain_hint(model_name)}."
			) from exc
		arrays[str(key)] = arr
	if not arrays:
		raise RecalibrationMissingError(f"{model_name}: recalibration.reference sem vetores; {_retrain_hint(model_name)}.")
	return arrays


def _kde_units_with_model(scores: np.ndarray, is_fallback: Any) -> np.ndarray:
	"""Mascara das unidades finitas com modelo proprio (sem mascara valida: todas as finitas)."""
	finite = np.isfinite(scores)
	if is_fallback is None:
		return finite
	mask = np.asarray(is_fallback, dtype=bool).reshape(-1)
	return finite & ~mask if mask.shape == scores.shape else finite


def _kdeadaptive_reference(recal: dict[str, Any], arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, Any]] | None:
	"""Unidades de onde sai o `threshold` do KDEAdaptive (mesma escolha de threshold_source do modulo)."""
	min_groups = int(KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS)
	holdout = arrays.get(KDE_HOLDOUT_KEY)
	if holdout is not None:
		with_model = _kde_units_with_model(holdout, recal.get("holdout_is_fallback"))
		if int(with_model.sum()) >= min_groups:
			return holdout[with_model], {
				"reference_key": f"{KDE_HOLDOUT_KEY}[~holdout_is_fallback]",
				"reference_selection": (
					f"threshold_source=holdout_painel_test: unidades com modelo proprio no painel_test sob o auxiliar "
					f"({int(with_model.sum())} >= min_groups={min_groups})"
				),
			}
	loo = arrays.get(KDE_LOO_KEY)
	if loo is None:
		return None
	with_model = _kde_units_with_model(loo, recal.get("loo_is_fallback"))
	if not np.any(with_model):
		with_model = np.isfinite(loo)
	return loo[with_model], {
		"reference_key": f"{KDE_LOO_KEY}[~loo_is_fallback]",
		"reference_selection": (
			f"threshold_source=loo_in_sample: leave-one-out do modelo final (unidades com modelo no painel_test < "
			f"min_groups={min_groups})"
		),
	}


def _benford_1d_2d_keys(arrays: dict[str, np.ndarray]) -> tuple[str, str] | None:
	"""Par (1d, 2d) de MADs K-fold da BenfordRegression em `reference`, quando existirem."""
	key_1d = next((k for k in arrays if "1d" in k.lower()), None)
	key_2d = next((k for k in arrays if "2d" in k.lower()), None)
	if key_1d is None or key_2d is None or arrays[key_1d].shape != arrays[key_2d].shape:
		return None
	return key_1d, key_2d


def _benford_final_degree(mad_1d: np.ndarray, mad_2d: np.ndarray, contamination: float) -> np.ndarray:
	"""degree K-fold combinado da BenfordRegression com t1/t2 na contamination informada (regra do modulo)."""
	from models._benfordregression import _combined_degree, _quantile_threshold

	threshold_1d = _quantile_threshold(mad_1d, contamination)
	threshold_2d = _quantile_threshold(mad_2d, contamination)
	return np.asarray(_combined_degree(mad_1d, mad_2d, threshold_1d, threshold_2d), dtype=np.float64)


def _select_reference(model_name: str, recal: dict[str, Any], contamination: float) -> tuple[np.ndarray, dict[str, Any]]:
	"""Distribuicao analisada: a que define o limite final do modelo.

	Uma unica distribuicao em `reference` -> ela. Varias: a nomeada por uma chave de indicacao em `recalibration`
	(PRIMARY_REFERENCE_HINT_KEYS); no KDEAdaptive, as unidades com modelo proprio de holdout_score_raw ou
	loo_score_raw (mesma escolha de threshold_source do modulo); senao o primeiro nome de
	PRIMARY_REFERENCE_PREFERENCE presente; na BenfordRegression, sem o degree final persistido, ele e reconstruido
	dos MADs 1d/2d com a regra do modulo (t1/t2 = quantil 1-c, c = contamination do artefato). Sem nenhum desses:
	a primeira chave (registrado).
	"""
	arrays = _reference_arrays(model_name, recal)
	info: dict[str, Any] = {"reference_keys": {k: int(v.size) for k, v in arrays.items()}}
	if len(arrays) == 1:
		key = next(iter(arrays))
		info.update({"reference_key": key, "reference_selection": "unica distribuicao em reference"})
		return arrays[key], info
	for hint in PRIMARY_REFERENCE_HINT_KEYS:
		named = recal.get(hint)
		if isinstance(named, str) and named in arrays:
			info.update({"reference_key": named, "reference_selection": f"indicada em recalibration.{hint}"})
			return arrays[named], info
	if model_name == "kdeadaptive":
		selected = _kdeadaptive_reference(recal, arrays)
		if selected is not None:
			info.update(selected[1])
			return selected[0], info
	for name in PRIMARY_REFERENCE_PREFERENCE.get(model_name, ()):
		if name in arrays:
			info.update({"reference_key": name, "reference_selection": "distribuicao do limite final (preferencia do modelo)"})
			return arrays[name], info
	if model_name == "benfordregression":
		pair = _benford_1d_2d_keys(arrays)
		if pair is not None:
			key_1d, key_2d = pair
			degree = _benford_final_degree(arrays[key_1d], arrays[key_2d], contamination)
			info.update(
				{
					"reference_key": f"degree({key_1d}, {key_2d})",
					"reference_selection": (
						f"degree combinado mean({key_1d}/t1, {key_2d}/t2), t1/t2 = quantil 1-c (c = {contamination:g}); "
						"threshold_final = quantil 1-c desse degree"
					),
				}
			)
			return degree, info
	key = next(iter(arrays))
	info.update({"reference_key": key, "reference_selection": "primeira chave de reference (sem indicacao de primaria)"})
	return arrays[key], info


def _as_contamination(value: Any) -> float | None:
	if isinstance(value, bool) or value is None:
		return None
	try:
		out = float(value)
	except (TypeError, ValueError):
		return None
	return out if np.isfinite(out) and 0.0 < out < 1.0 else None


def _artifact_contamination(
	model_name: str,
	payload: dict[str, Any],
	recal: dict[str, Any],
	meta: dict[str, Any] | None,
) -> tuple[float, str]:
	"""Contamination com que o limite gravado no artefato foi calculado (treino ou ultimo --recalibrate)."""
	parameters = (meta or {}).get("parameters") if isinstance(meta, dict) else None
	candidates = [
		(payload.get("contamination"), "payload.contamination"),
		((meta or {}).get("contamination"), "meta.contamination"),
		(recal.get("contamination"), "recalibration.contamination"),
		(parameters.get("contamination") if isinstance(parameters, dict) else None, "meta.parameters.contamination"),
	]
	for raw, source in candidates:
		value = _as_contamination(raw)
		if value is not None:
			return value, source
	return float(CONTAMINATION_CURRENT[model_name]), "config (artefato sem contamination registrada)"


def _quantile_threshold(values: np.ndarray, contamination: float) -> float | None:
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return None
	return float(np.quantile(arr, min(max(1.0 - float(contamination), 0.0), 1.0)))


def _collect_reference(model_name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
	"""Distribuicao de referencia persistida no treino (graus, maior = mais atipico) e metadados para o relatorio."""
	artifact_path = MODEL_PATHS[model_name]
	payload_obj = payload if payload is not None else _load_model_payload(artifact_path)
	recal = _extract_recalibration(model_name, payload_obj, artifact_path)
	contamination_artifact, contamination_source = _artifact_contamination(model_name, payload_obj, recal, _load_model_meta(model_name))
	scores, selection = _select_reference(model_name, recal, contamination_artifact)
	holdout = recal.get("holdout")
	holdout_keys = (
		{str(k): int(np.asarray(v).size) for k, v in holdout.items() if v is not None} if isinstance(holdout, dict) else None
	)
	return {
		"scores": scores,
		"score_source": f"recalibration.reference[{selection['reference_key']}] de {artifact_path.name}",
		"score_signal": str(recal.get("degree_orientation") or DEFAULT_DEGREE_ORIENTATION),
		"rule": str(recal.get("rule") or ""),
		"artifact_path": str(artifact_path),
		**selection,
		"contamination_artifact": contamination_artifact,
		"contamination_artifact_source": contamination_source,
		"threshold_current": _quantile_threshold(scores, contamination_artifact),
		"threshold_current_source": f"quantil 1-c da distribuicao analisada (c do artefato = {contamination_artifact:g})",
		"holdout_keys": holdout_keys,
	}


def _collect_references(
	model_names: list[str],
	*,
	pbar: Any,
	logger: Any,
	first_stage: int,
	total_stage_count: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
	"""Le a distribuicao de referencia de cada artefato, um por vez (o payload e liberado em seguida).

	Artefatos sem `recalibration` sao reunidos e geram um unico RecalibrationMissingError (retreino) antes de
	qualquer relatorio; outras falhas ficam registradas por modelo (como erro no JSON/HTML).
	"""
	all_scores: dict[str, dict[str, Any]] = {}
	errors: dict[str, str] = {}
	missing: list[str] = []
	for offset, model_name in enumerate(model_names):
		started = datetime.now()
		try:
			data = _collect_reference(model_name)
			all_scores[model_name] = data
			result = (
				f"ok; reference={data['reference_key']}; n={int(np.asarray(data['scores']).size)}; "
				f"contamination_artifact={data['contamination_artifact']:g}"
			)
			pbar.set_postfix_str(f"{model_name}: n={int(np.asarray(data['scores']).size):,}")
		except RecalibrationMissingError as exc:
			missing.append(str(exc))
			result = f"erro: {exc}"
			pbar.set_postfix_str(f"{model_name}: sem recalibration")
		except Exception as exc:
			errors[model_name] = f"{type(exc).__name__}: {exc}"
			print(f"ERROR: {model_name} -> {errors[model_name]}")
			traceback.print_exc()
			result = f"erro: {errors[model_name]}"
			pbar.set_postfix_str(f"{model_name}: falha")
		pbar.update(1)
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"{first_stage + offset}/{total_stage_count} - ler distribuicao de referencia {model_name}",
			start_time=started,
			end_time=datetime.now(),
			result=result,
		)
	if missing:
		details = "\n".join(f"- {item}" for item in missing)
		raise RecalibrationMissingError(
			"Artefatos sem distribuicao de referencia persistida (recalibration); retreine-os antes da analise:\n" + details
		)
	return all_scores, errors


ELBOW_PERCENTILE_START = 95.0
ELBOW_PERCENTILE_STOP = 100.0
ELBOW_PERCENTILE_STEP = 0.01
ELBOW_K_VALUES: tuple[int, int, int] = (7, 5, 3)
ELBOW_K_LABELS = {7: "conservador", 5: "central", 3: "agressivo"}
# Suavizacao gaussiana do log-delta, em pontos da grade: sigma = max(2, 20 / linhas por passo de 0.01 p.p.)
# (o nucleo cobre >= ~20 linhas; 2 pontos = 0.02 p.p. a partir de 200 mil linhas). So reduz o ruido de
# amostragem; o cotovelo e o maior log-delta BRUTO a +-2 sigma do pico suavizado (ver compute_elbow_candidates).
ELBOW_SMOOTHING_SIGMA = 2.0
ELBOW_SMOOTHING_MIN_ROWS = 20.0
# Proeminencia minima do pico (razao entre o delta no pico e o menor delta a direita): 1.5x.
ELBOW_MIN_PEAK_RATIO = 1.5
# Deltas nulos (scores empatados) sao levados a este fator da mediana dos deltas positivos antes do log.
ELBOW_DELTA_FLOOR_RELATIVE = 1e-3
# Mais da metade dos deltas nulos (score discreto/empatado, ex.: um score por grupo): sem candidato robusto.
ELBOW_ZERO_DELTA_MAX_FRACTION = 0.5
ELBOW_CONTAMINATION_MIN = 0.0001
ELBOW_CONTAMINATION_MAX = 0.10

METHOD_NAME = "log_percentile_delta_peak_prominence"
METHOD_DESCRIPTION = (
	"Curva percentil x score da cauda alta (95%-99.99%, resolucao 0.01 p.p.). delta_i = s(p_{i+1}) - s(p_i) "
	"e o inverso da densidade dos scores naquele percentil; um grupo de anomalias separado do corpo cria "
	"um vale de densidade = PICO interno do log-delta, seguido de queda (nucleo do grupo). Cauda sem grupo "
	"separado (normal, exponencial, t) tem log-delta monotono crescente, sem pico. Candidato = primeiro pico "
	"(menor percentil) do log-delta suavizado (gaussiana, sigma = max("
	f"{ELBOW_SMOOTHING_SIGMA:g}, {ELBOW_SMOOTHING_MIN_ROWS:g} / linhas por passo) pontos) com proeminencia >= "
	f"max(k * ruido, log({ELBOW_MIN_PEAK_RATIO:g})), ruido = desvio robusto (MAD) das diferencas do log-delta "
	"bruto, levado a escala da curva suavizada; o cotovelo e o maior log-delta bruto a +-2 sigma do pico, "
	"e a contamination sai da borda inferior p_i do intervalo [p_i, p_{i+1}] desse delta (o limite fica no "
	"topo do corpo, antes do salto). Tres candidatos: k=7 (conservador), "
	"k=5 (central), k=3 (agressivo). Invariante a deslocamento e escala do score. Sem pico robusto: "
	"fallback = maior delta da janela, marcado com fallback_used=true."
)


def _percentile_delta_curve(arr: np.ndarray) -> dict[str, Any]:
	"""Curva percentil x score da cauda alta, deltas e log-deltas suavizados (calculada uma vez por modelo)."""
	percentiles = np.arange(ELBOW_PERCENTILE_START, ELBOW_PERCENTILE_STOP, ELBOW_PERCENTILE_STEP)
	scores_at_pct = np.percentile(arr, percentiles)
	q25, q75 = np.percentile(scores_at_pct, [25.0, 75.0])
	scale = float(q75 - q25)
	raw_deltas = np.nan_to_num(np.diff(scores_at_pct), nan=0.0, posinf=0.0, neginf=0.0)
	raw_deltas = np.maximum(raw_deltas, 0.0)
	# deltas normalizados pelo IQR da janela: so para tabelas/graficos (invariantes a escala).
	deltas = raw_deltas / (scale + 1e-12)
	positive = raw_deltas[raw_deltas > 0.0]
	zero_fraction = float(np.mean(raw_deltas <= 0.0)) if raw_deltas.size else 1.0
	floor = float(np.median(positive)) * ELBOW_DELTA_FLOOR_RELATIVE if positive.size else 1.0
	log_deltas = np.log(np.maximum(raw_deltas, floor))
	rows_per_step = float(arr.size) * ELBOW_PERCENTILE_STEP / 100.0
	sigma = float(max(ELBOW_SMOOTHING_SIGMA, ELBOW_SMOOTHING_MIN_ROWS / max(rows_per_step, 1e-12)))
	log_deltas_smooth = gaussian_filter1d(log_deltas, sigma=sigma) if log_deltas.size else log_deltas
	return {
		"percentiles": percentiles,
		"scores_at_pct": scores_at_pct,
		"deltas": deltas,
		"log_deltas": log_deltas,
		"log_deltas_smooth": log_deltas_smooth,
		"smoothing_sigma_points": sigma,
		"zero_delta_fraction": zero_fraction,
		"scale_iqr_window": scale,
	}


def _empty_elbow_result() -> dict[str, Any]:
	candidates = {
		label: {
			"contamination_suggested": None,
			"k_noise": int(k),
			"threshold_prominence": None,
			"peak_prominence": None,
			"elbow_percentile": None,
			"fallback_used": False,
		}
		for k, label in ELBOW_K_LABELS.items()
	}
	return {
		"candidates": candidates,
		"delta_stats": {
			"noise_log_delta": None,
			"noise_log_delta_smooth": None,
			"smoothing_sigma_points": ELBOW_SMOOTHING_SIGMA,
			"min_peak_ratio": ELBOW_MIN_PEAK_RATIO,
			"zero_delta_fraction": None,
			"degenerate_ties": False,
			"peaks": [],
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


def _log_delta_noise(log_deltas: np.ndarray, sigma: float) -> tuple[float, float]:
	"""(ruido do log-delta bruto, ruido equivalente na curva suavizada).

	Ruido bruto = 1.4826 * MAD(diff(log_delta)) / sqrt(2) (diferencas de pontos vizinhos cancelam a
	tendencia suave da cauda). Suavizar com gaussiana de sigma pontos reduz o desvio de ruido branco
	pelo fator sqrt(2 * sqrt(pi) * sigma).
	"""
	if log_deltas.size < 3:
		return 0.0, 0.0
	diffs = np.diff(log_deltas)
	mad = float(np.median(np.abs(diffs - np.median(diffs))))
	noise = 1.4826 * mad / np.sqrt(2.0)
	noise_smooth = noise / float(np.sqrt(2.0 * np.sqrt(np.pi) * sigma))
	return float(noise), float(noise_smooth)


def compute_elbow_candidates(scores: np.ndarray, k_values: tuple[int, int, int] = ELBOW_K_VALUES) -> dict[str, Any]:
	"""Candidatos de contamination pelo primeiro pico proeminente do log-delta da cauda alta.

	Calibragem (sinteticos com n = 20 mil a 200 mil; testes em tests/test_analyze_contamination.py):
	- corpo normal/exponencial/t5 sem grupo plantado -> sem candidato robusto (fallback);
	- 1% plantado -> ~1% (0.99% a 1.07%); 0.3% plantado -> ~0.3% (0.29% a 0.34%) com n >= 50 mil
	  (medido antes da correcao de posicao abaixo; com ela, n = 200 mil e grupo N(6, 0.7): 1%, 0.3% e 0.2%
	  plantados -> exatamente 1.00%, 0.30% e 0.20%, sinalizando o grupo inteiro);
	  (com 20 mil linhas, grupos < ~0.5% ficam abaixo do ruido e caem no fallback).

	Posicao do cotovelo: delta_i = s(p_{i+1}) - s(p_i) cobre o intervalo [p_i, p_{i+1}]. O cotovelo e o
	maior log-delta BRUTO na janela de +-2 sigma do pico suavizado, e a contamination sai da borda INFERIOR
	p_i: com a regra grau > quantil(1 - c), o limite fica em s(p_i), o topo do corpo, e o grupo inteiro
	(acima do salto) e sinalizado. Antes: argmax do log-delta suavizado (sigma 2) e borda superior
	p_{i+1}, o que deixava o limite um passo (0.01 p.p.) DENTRO do grupo: 0.2% plantado com 1 milhao de
	linhas sinalizava 1.900 de 2.000 (auditoria, elbow_bias.py / elbow_fix2.py). O fallback e o relatorio
	de picos usam a mesma borda inferior.
	O metodo anterior (primeiro cruzamento de delta linear suavizado > mediana + k*MAD) marcava a propria
	cauda crescente da normal (0.5% a 1.2% sem nenhuma anomalia) e antecipava o salto pela suavizacao
	(1% plantado -> 1.3%-1.4%).
	"""
	arr = np.asarray(scores, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return _empty_elbow_result()

	curve = _percentile_delta_curve(arr)
	percentiles = curve["percentiles"]
	log_deltas = curve["log_deltas"]
	log_smooth = curve["log_deltas_smooth"]
	sigma = float(curve["smoothing_sigma_points"])
	noise, noise_smooth = _log_delta_noise(log_deltas, sigma)
	degenerate = bool(curve["zero_delta_fraction"] > ELBOW_ZERO_DELTA_MAX_FRACTION)

	if log_smooth.size >= 3 and not degenerate:
		peak_idx, props = find_peaks(log_smooth, prominence=0.0)
		prominences = np.asarray(props.get("prominences", np.array([])), dtype=np.float64)
	else:
		peak_idx = np.array([], dtype=np.int64)
		prominences = np.array([], dtype=np.float64)

	fallback_idx = int(np.argmax(log_smooth)) if log_smooth.size else 0
	fallback_elbow_pct = float(percentiles[fallback_idx])
	fallback_contamination = _clamp_contamination((100.0 - fallback_elbow_pct) / 100.0)
	half_window = int(round(2.0 * sigma))

	candidates: dict[str, dict[str, Any]] = {}
	for k in k_values:
		threshold = float(max(float(k) * noise_smooth, np.log(ELBOW_MIN_PEAK_RATIO)))
		qualified = np.flatnonzero(prominences >= threshold)
		if qualified.size:
			first = int(qualified[0])
			center = int(peak_idx[first])
			lo = max(0, center - half_window)
			hi = min(log_deltas.size, center + half_window + 1)
			elbow_idx = lo + int(np.argmax(log_deltas[lo:hi]))
			elbow_pct = float(percentiles[elbow_idx])
			contamination = _clamp_contamination((100.0 - elbow_pct) / 100.0)
			peak_prominence: float | None = float(prominences[first])
			fallback_used = False
		else:
			contamination = fallback_contamination
			peak_prominence = None
			fallback_used = True

		candidates[ELBOW_K_LABELS[int(k)]] = {
			"contamination_suggested": contamination,
			"k_noise": int(k),
			"threshold_prominence": threshold,
			"peak_prominence": peak_prominence,
			"elbow_percentile": float(100.0 - contamination * 100.0),
			"fallback_used": bool(fallback_used),
		}

	peaks_report = [
		{"percentile": float(percentiles[int(i)]), "prominence": float(p)}
		for i, p in sorted(zip(peak_idx.tolist(), prominences.tolist()), key=lambda t: -t[1])[:5]
	]
	return {
		"candidates": candidates,
		"delta_stats": {
			"noise_log_delta": noise,
			"noise_log_delta_smooth": noise_smooth,
			"smoothing_sigma_points": sigma,
			"min_peak_ratio": ELBOW_MIN_PEAK_RATIO,
			"zero_delta_fraction": float(curve["zero_delta_fraction"]),
			"degenerate_ties": degenerate,
			"peaks": peaks_report,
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


def _model_analysis_block(model_name: str, model_info: dict[str, Any], elbow: dict[str, Any]) -> dict[str, Any]:
	"""Bloco do modelo no JSON da analise (compartilhado com analyze_contamination_single)."""
	threshold_current = model_info.get("threshold_current")
	contamination_current = float(CONTAMINATION_CURRENT[model_name])
	contamination_artifact = model_info.get("contamination_artifact")
	block: dict[str, Any] = {
		"contamination_current": contamination_current,
		"contamination_artifact": None if contamination_artifact is None else float(contamination_artifact),
		"contamination_artifact_source": model_info.get("contamination_artifact_source", "indisponivel"),
		"score_source": model_info.get("score_source", "unknown"),
		"score_signal": model_info.get("score_signal", DEFAULT_DEGREE_ORIENTATION),
		"reference_key": model_info.get("reference_key"),
		"reference_selection": model_info.get("reference_selection"),
		"reference_keys": model_info.get("reference_keys", {}),
		"rule": model_info.get("rule", ""),
		"holdout_keys": model_info.get("holdout_keys"),
		"artifact_path": model_info.get("artifact_path"),
		"threshold_current": None if threshold_current is None else float(threshold_current),
		"threshold_current_source": model_info.get("threshold_current_source", "indisponivel"),
		"scores_stats": elbow["scores_stats"],
		"delta_stats": elbow["delta_stats"],
		"candidates": elbow["candidates"],
		"fallback_used_central": bool(elbow["candidates"].get("central", {}).get("fallback_used", False)),
		"requires_retrain_if_changed": False,
		"apply_with": f"python {_model_script(model_name)} --recalibrate (depois --score-only)",
	}
	if contamination_artifact is not None and abs(float(contamination_artifact) - contamination_current) > 1e-12:
		block["artifact_config_mismatch_note"] = (
			f"config ({contamination_current:g}) difere da contamination do artefato ({float(contamination_artifact):g}): "
			f"rode python {_model_script(model_name)} --recalibrate antes do --score-only."
		)
	return block


def _compute_elbow_analysis(
	all_scores: dict[str, dict[str, Any]],
	errors: dict[str, str],
	timestamp: str,
) -> dict[str, Any]:
	analysis: dict[str, Any] = {
		"generated_at": datetime.now().isoformat(timespec="seconds"),
		"timestamp": timestamp,
		**_source_fields(),
		"method": METHOD_NAME,
		"method_description": METHOD_DESCRIPTION,
		"method_note": "Heuristica de apoio a decisao humana; nao e calibracao automatica.",
		"models": {},
	}

	for model_name in MODEL_PATHS:
		if model_name in errors or model_name not in all_scores:
			analysis["models"][model_name] = {
				"contamination_current": float(CONTAMINATION_CURRENT[model_name]),
				"error": errors.get(model_name, "model not processed"),
				"requires_retrain_if_changed": False,
			}
			continue

		model_info = all_scores[model_name]
		scores = np.asarray(model_info.get("scores", np.array([], dtype=np.float64)), dtype=np.float64)
		elbow = compute_elbow_candidates(scores)
		# A curva percentil/delta e reaproveitada pelos graficos e tabelas do HTML (calculo unico).
		model_info["curve"] = elbow.get("curve")
		analysis["models"][model_name] = _model_analysis_block(model_name, model_info, elbow)

	return analysis


def _source_fields() -> dict[str, Any]:
	"""Campos da fonte no JSON da analise (compartilhado com o modo single)."""
	return {
		"source": SOURCE_LABEL,
		"source_note": SOURCE_NOTE,
		"recalibration_schema_version": RECALIBRATION_SCHEMA_VERSION,
	}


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
				"Sem pico robusto no elbow (fallback_used=true); contamination_new deixado vazio. "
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

	candidates = model_analysis.get("candidates", {})
	# "threshold atual" = quantil 1-c da distribuicao analisada, c = contamination gravada no artefato.
	if current_threshold is None:
		current_threshold = float(np.percentile(arr, 100.0 * (1.0 - float(contamination_current))))
	else:
		current_threshold = float(current_threshold)
	threshold_label = f"threshold atual (quantil 1-c, c={float(contamination_current):g})"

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
	ax1.set_title(f"{model_name} - Histograma da distribuicao de referencia (escala log no eixo X)")
	xlabel = "grau (maior = mais atipico)"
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
	log_smooth = curve.get("log_deltas_smooth")
	if log_smooth is None:
		log_smooth = _percentile_delta_curve(arr)["log_deltas_smooth"]
	# delta_i cobre [p_i, p_{i+1}] e e plotado na borda inferior p_i (a mesma do cotovelo).
	ax3.plot(percentiles[:-1], log_smooth, color="#17becf", linewidth=1.5, label="log(delta) suavizado")
	for label, cand in candidates.items():
		elbow_pct = cand.get("elbow_percentile")
		if elbow_pct is None or cand.get("fallback_used"):
			continue
		ax3.axvline(float(elbow_pct), color=color_map.get(label, "#444444"), linestyle="--", linewidth=1.0, label=f"{label} (k={cand.get('k_noise')})")

	ax3.set_title("log(delta) entre percentis consecutivos: cotovelo = pico proeminente (vale de densidade)")
	ax3.set_xlabel("percentil")
	ax3.set_ylabel("log(delta)")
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


def _source_html(analysis: dict[str, Any]) -> str:
	"""Bloco HTML da fonte dos graus (compartilhado com o modo single)."""
	return (
		"<div class=\"source\">"
		f"<p><strong>Fonte:</strong> {html_lib.escape(str(analysis.get('source', SOURCE_LABEL)))} "
		f"(recalibration schema {html_lib.escape(str(analysis.get('recalibration_schema_version', RECALIBRATION_SCHEMA_VERSION)))})</p>"
		f"<p>{html_lib.escape(str(analysis.get('source_note', SOURCE_NOTE)))}</p>"
		"</div>"
	)


def _model_notes_html(model_info: dict[str, Any]) -> str:
	"""Regra, distribuicoes de reference, contamination do artefato e avisos do bloco do modelo (HTML)."""
	keys = model_info.get("reference_keys") or {}
	keys_text = ", ".join(f"{html_lib.escape(str(k))} (n={v})" for k, v in keys.items()) or "n/a"
	holdout = model_info.get("holdout_keys")
	holdout_text = "nao persistido" if not holdout else ", ".join(f"{html_lib.escape(str(k))} (n={v})" for k, v in holdout.items())
	artifact_c = model_info.get("contamination_artifact")
	artifact_c_text = "n/a" if artifact_c is None else f"{float(artifact_c):.6f}"
	parts = [
		f"<p><strong>Regra do limite:</strong> {html_lib.escape(str(model_info.get('rule') or 'n/a'))}</p>",
		f"<p><strong>Distribuicoes em reference:</strong> {keys_text}; analisada: "
		f"{html_lib.escape(str(model_info.get('reference_key', 'n/a')))} "
		f"({html_lib.escape(str(model_info.get('reference_selection', 'n/a')))})</p>",
		f"<p><strong>Holdout (diagnostico):</strong> {holdout_text}</p>",
		f"<p><strong>Contamination do artefato:</strong> {artifact_c_text} "
		f"({html_lib.escape(str(model_info.get('contamination_artifact_source', 'n/a')))}); config: "
		f"{float(model_info.get('contamination_current', np.nan)):.6f}</p>",
	]
	if model_info.get("artifact_config_mismatch_note"):
		parts.append(f"<p class='note'><strong>Recalibrar:</strong> {html_lib.escape(str(model_info['artifact_config_mismatch_note']))}</p>")
	return "".join(parts)


def _generate_html_report(analysis: dict[str, Any], all_scores: dict[str, dict[str, Any]], timestamp: str) -> Path:
	output_path = OUTPUT_DIR / f"contamination_elbow_report_{timestamp}.html"
	model_rows: list[str] = []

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
				"<td colspan='5'>erro</td>"
				f"<td>{html_lib.escape(str(err))}</td>"
				"</tr>"
			)
		else:
			central_block = cand.get("central", {}) if isinstance(cand, dict) else {}
			fallback_text = "sim" if central_block.get("fallback_used") else "nao"
			n_ref = (model_info.get("scores_stats") or {}).get("n", "n/a")
			model_rows.append(
				"<tr>"
				f"<td>{model_name}</td>"
				f"<td>{float(model_info.get('contamination_current', np.nan)):.6f}</td>"
				f"<td>{n_ref}</td>"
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
				f"<p><strong>Erro:</strong> {html_lib.escape(str(model_info['error']))}</p>"
				"</section>"
			)
			continue

		score_info = all_scores.get(model_name)
		if score_info is None:
			panels.append(
				"<section class='panel'>"
				f"<h3>{model_name}</h3>"
				"<p>Sem distribuicao de referencia.</p>"
				"</section>"
			)
			continue

		score_array = np.asarray(score_info["scores"], dtype=np.float64)
		curve = score_info.get("curve")
		threshold_current = model_info.get("threshold_current")
		image_b64 = _plot_model_panel(
			model_name=model_name,
			scores=score_array,
			contamination_current=float(model_info.get("contamination_artifact") or model_info.get("contamination_current", 0.0025)),
			model_analysis=model_info,
			current_threshold=None if threshold_current is None else float(threshold_current),
			curve=curve,
		)
		top_table = _build_top_percentiles_table(score_array, top_n=20, curve=curve)

		note_html = _model_notes_html(model_info)
		central_block = model_info.get("candidates", {}).get("central", {}) if isinstance(model_info.get("candidates"), dict) else {}
		if central_block.get("fallback_used"):
			note_html += (
				"<p class='note'><strong>Fallback:</strong> nenhum pico proeminente no log(delta) da cauda (proeminencia >= max(k*ruido, log(1.5))); "
				"o candidato exibido e o maior delta da janela e o template deixa contamination_new vazio.</p>"
			)
		threshold_text = "n/a" if threshold_current is None else f"{float(threshold_current):.6g}"

		panels.append(
			"<section class='panel'>"
			f"<h3>{model_name}</h3>"
			f"<p><strong>Fonte:</strong> {html_lib.escape(str(model_info.get('score_source', 'n/a')))}</p>"
			f"<p><strong>Sinal:</strong> {html_lib.escape(str(model_info.get('score_signal', 'n/a')))}</p>"
			f"<p><strong>Threshold atual:</strong> {threshold_text} ({html_lib.escape(str(model_info.get('threshold_current_source', 'n/a')))})</p>"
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
	.source {{ margin-top: 10px; padding: 10px; background: #fbfaf2; border: 1px solid #e6e0b8; border-radius: 8px; }}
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
	{_source_html(analysis)}
	<p><strong>Method:</strong> {analysis.get('method', 'n/a')}</p>
	<p><strong>Description:</strong> {analysis.get('method_description', 'n/a')}</p>
	<p><strong>Note:</strong> {analysis.get('method_note', 'n/a')}</p>
  </div>

  <h2>Executive Summary</h2>
  <table>
	<thead>
	  <tr>
		<th>Model</th>
		<th>Current</th>
		<th>n (reference)</th>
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
	<li>Os graus analisados sao a distribuicao de referencia persistida no treino (payload['recalibration']['reference']): a mesma da qual o limite de decisao sai como quantil 1-contamination (kdeadaptive: unidades do painel_test sob o KDE auxiliar; benfordregression: degree K-fold). Nenhum painel e lido e nada e repontuado.</li>
	<li>"Threshold atual" e o quantil 1-c dessa distribuicao, com c = contamination gravada no artefato (treino ou ultimo --recalibrate).</li>
	<li>Aplicar a decisao nao exige retreino: set_contamination, depois python src/models/_&lt;modelo&gt;.py --recalibrate e --score-only.</li>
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
