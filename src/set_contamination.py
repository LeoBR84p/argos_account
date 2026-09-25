from __future__ import annotations

import argparse
import ast
from datetime import datetime
from pathlib import Path
from typing import Any, TypeGuard
import getpass
import hashlib
import json
import math
import os
import re
import shutil
import socket
import sys
import tempfile
import traceback

import convert_config2json
from helpers import get_general_logger, log_execution_event
from paths import ANALYZE_DIR, PROJ_DIR, SRC_DIR


__version__ = "1.1.0"


CONFIG_PATH = SRC_DIR / "config.py"
# Os analisadores gravam em paths.ANALYZE_DIR (output/analyze); o modo interativo procura ali.
ANALYSIS_DIR = ANALYZE_DIR
AUDIT_DIR = PROJ_DIR / "audit"


MODEL_TO_CONFIG_KEY: dict[str, str] = {
    "isoforest": "ISOFOR_CONTAMINATION",
    "eif": "EIF_CONTAMINATION",
    "lof": "LOF_CONTAMINATION",
    "knn": "KNN_CONTAMINATION",
    "ecod": "ECOD_CONTAMINATION",
    "hbos": "HBOS_CONTAMINATION",
    "copod": "COPOD_CONTAMINATION",
    "fastabod": "FABOD_CONTAMINATION",
    "mcd": "MCD_CONTAMINATION",
    "gmm": "GMM_CONTAMINATION",
    "kdeadaptive": "KDEADAPTIVE_CONTAMINATION",
    "benfordregression": "BENFORDREGRESSION_CONTAMINATION",
}

# Contamination (e os size buckets do KDEAdaptive) so definem o limite de decisao, recalculado a partir da
# distribuicao de referencia persistida no treino: aplicar a decisao nao exige retreino.
RECALIBRATE_NOTE = (
    "Sem retreino: rode `python src/models/_<modelo>.py --recalibrate` (ou `python src/run_pipeline.py models "
    "--recalibrate --models <lista>`) para recalcular o limite com a nova contamination e depois `--score-only` "
    "para regenerar os outputs."
)

EXTRA_CONFIG_KEYS_BY_MODEL: dict[str, dict[str, str]] = {
    "kdeadaptive": {
        "size_buckets_enabled_new": "KDEADAPTIVE_SIZE_BUCKETS_ENABLED",
        "size_bucket_q1_new": "KDEADAPTIVE_SIZE_BUCKET_Q1",
        "size_bucket_q2_new": "KDEADAPTIVE_SIZE_BUCKET_Q2",
        "size_bucket_min_groups_new": "KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS",
    }
}


def _load_json(path: Path) -> dict[str, Any]:
    # Accept UTF-8 files with or without BOM.
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return payload


def _is_number(value: Any) -> TypeGuard[int | float]:
    """Numero finito (bool, NaN e +-inf rejeitados: json.load aceita NaN/Infinity, e `nan` no config.py
    resultante passa no ast.parse mas quebra o import)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _emit(logger: Any, message: str, *, level: str = "erro", step: str = "set_contamination - validacao") -> None:
    """Mensagem ao usuario (stderr para erro/aviso) e evento JSON no pipeline_log (nunca texto puro)."""
    prefix = "ERRO" if level == "erro" else "AVISO"
    print(f"{prefix}: {message}", file=sys.stderr)
    now = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=step,
        start_time=now,
        end_time=now,
        result=f"{level}: {message}",
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_path(path: Path) -> str:
    # normcase so ignora maiusculas onde o sistema de arquivos ignora (Windows); no Linux, A.json != a.json.
    return os.path.normcase(str(path.resolve()))


def _resolve_analysis_path_from_metadata(path_text: str) -> Path:
    p = Path(path_text)
    if p.is_absolute():
        return p

    candidates = [
        PROJ_DIR / p,
        SRC_DIR / p,
        Path.cwd() / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Keep deterministic behavior even if file does not exist.
    return candidates[0]


def _read_config_text() -> str:
    return CONFIG_PATH.read_text(encoding="utf-8")


def _parse_config_values(config_text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for key in MODEL_TO_CONFIG_KEY.values():
        pattern = rf"^{re.escape(key)}\s*=\s*([0-9eE+\-.]+)\s*(?:#.*)?$"
        match = re.search(pattern, config_text, flags=re.MULTILINE)
        if match is None:
            raise ValueError(f"Missing config key in config.py: {key}")
        values[key] = float(match.group(1))
    return values


def update_config_value_in_string(content: str, key: str, new_value: float) -> str:
    if not math.isfinite(float(new_value)):
        raise ValueError(f"Valor nao finito para {key}: {new_value!r} (config.py resultante nao importaria).")
    pattern = rf"^({re.escape(key)}\s*=\s*)([0-9eE+\-.]+)(\s*(?:#.*)?)$"
    replacement = rf"\g<1>{float(new_value)!r}\g<3>"
    new_content, n_subs = re.subn(pattern, replacement, content, flags=re.MULTILINE)

    if n_subs == 0:
        raise ValueError(f"Config key not found in config.py: {key}")
    if n_subs > 1:
        raise ValueError(f"Config key appears multiple times in config.py: {key}")
    return new_content


def update_config_literal_in_string(content: str, key: str, new_value: Any) -> str:
    pattern = rf"^({re.escape(key)}\s*=\s*)([^\n#]+?)(\s*(?:#.*)?)$"
    if isinstance(new_value, bool):
        literal = "True" if new_value else "False"
    elif isinstance(new_value, int) and not isinstance(new_value, bool):
        literal = str(int(new_value))
    else:
        literal = repr(float(new_value))
    replacement = rf"\g<1>{literal}\g<3>"
    new_content, n_subs = re.subn(pattern, replacement, content, flags=re.MULTILINE)

    if n_subs == 0:
        raise ValueError(f"Config key not found in config.py: {key}")
    if n_subs > 1:
        raise ValueError(f"Config key appears multiple times in config.py: {key}")
    return new_content


def _validate_all(
    *,
    analysis: dict[str, Any],
    analysis_file: Path | None,
    decisions_doc: dict[str, Any],
    config_values: dict[str, float],
) -> list[str]:
    errors: list[str] = []

    metadata = decisions_doc.get("_metadata")
    if not isinstance(metadata, dict):
        errors.append("decisions._metadata must exist and be an object")
        metadata = {}

    analyst = metadata.get("analyst")
    if not isinstance(analyst, str) or not analyst.strip():
        errors.append("_metadata.analyst must be a non-empty string")

    justification = metadata.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        errors.append("_metadata.justification must be a non-empty string")

    if metadata.get("approved") is not True:
        errors.append("_metadata.approved must be true to apply changes")

    analysis_file_meta = metadata.get("analysis_file")
    if not isinstance(analysis_file_meta, str) or not analysis_file_meta.strip():
        errors.append("_metadata.analysis_file must be a non-empty string")
    elif analysis_file is not None:
        resolved_meta_path = _resolve_analysis_path_from_metadata(analysis_file_meta)
        if _canonical_path(resolved_meta_path) != _canonical_path(analysis_file):
            errors.append("_metadata.analysis_file does not match the selected analysis file")

    decisions = decisions_doc.get("decisions")
    if decisions is None:
        decisions = {}
    if not isinstance(decisions, dict):
        errors.append("decisions must be an object")
        return errors

    analysis_models = analysis.get("models", {})
    if not isinstance(analysis_models, dict):
        errors.append("analysis.models must be an object")
        analysis_models = {}

    for model_name, decision in decisions.items():
        if model_name not in MODEL_TO_CONFIG_KEY:
            errors.append(f"decisions.{model_name}: unknown model")
            continue
        if analysis_file is not None and model_name not in analysis_models:
            errors.append(f"decisions.{model_name}: model not found in analysis.models")
        if not isinstance(decision, dict):
            errors.append(f"decisions.{model_name}: must be an object")
            continue

        if "contamination_current" not in decision:
            errors.append(f"decisions.{model_name}.contamination_current is required")
            continue

        curr_raw = decision.get("contamination_current")
        if not _is_number(curr_raw):
            errors.append(f"decisions.{model_name}.contamination_current must be a finite number")
            continue

        curr = float(curr_raw)
        key = MODEL_TO_CONFIG_KEY[model_name]
        cfg_val = float(config_values[key])
        if abs(curr - cfg_val) > 1e-9:
            errors.append(
                f"decisions.{model_name}.contamination_current ({curr}) does not match config {key} ({cfg_val})"
            )

        if "contamination_new" in decision and decision.get("contamination_new") is not None:
            new_raw = decision.get("contamination_new")
            if not _is_number(new_raw):
                errors.append(f"decisions.{model_name}.contamination_new must be a finite number when provided (NaN/inf rejeitados)")
            else:
                new_val = float(new_raw)
                if new_val < 0.0001 or new_val > 0.10:
                    errors.append(f"decisions.{model_name}.contamination_new must be in [0.0001, 0.10]")

        just = decision.get("justification")
        if not isinstance(just, str) or not just.strip():
            errors.append(f"decisions.{model_name}.justification must be a non-empty string")

        if model_name == "kdeadaptive":
            q1 = decision.get("size_bucket_q1_new")
            q2 = decision.get("size_bucket_q2_new")
            min_groups = decision.get("size_bucket_min_groups_new")
            enabled = decision.get("size_buckets_enabled_new")

            if q1 is not None:
                if not _is_number(q1) or not (0.05 <= float(q1) <= 0.90):
                    errors.append("decisions.kdeadaptive.size_bucket_q1_new must be numeric in [0.05, 0.90]")
            if q2 is not None:
                if not _is_number(q2) or not (0.10 <= float(q2) <= 0.99):
                    errors.append("decisions.kdeadaptive.size_bucket_q2_new must be numeric in [0.10, 0.99]")
            if q1 is not None and q2 is not None and _is_number(q1) and _is_number(q2):
                if float(q2) <= float(q1):
                    errors.append("decisions.kdeadaptive.size_bucket_q2_new must be greater than size_bucket_q1_new")

            if min_groups is not None:
                if not _is_number(min_groups) or int(float(min_groups)) < 1:
                    errors.append("decisions.kdeadaptive.size_bucket_min_groups_new must be integer >= 1")

            if enabled is not None and not isinstance(enabled, bool):
                errors.append("decisions.kdeadaptive.size_buckets_enabled_new must be boolean")

    return errors


def _resolve_model_decisions(
    *,
    decisions_doc: dict[str, Any],
    config_values: dict[str, float],
) -> dict[str, dict[str, Any]]:
    decisions = decisions_doc.get("decisions")
    if not isinstance(decisions, dict):
        decisions = {}

    resolved: dict[str, dict[str, Any]] = {}
    for model_name, key in MODEL_TO_CONFIG_KEY.items():
        before = float(config_values[key])
        decision = decisions.get(model_name)

        if not isinstance(decision, dict):
            resolved[model_name] = {
                "model": model_name,
                "config_key": key,
                "before": before,
                "after": before,
                "candidate_used": "none",
                "decision_justification": "omitted_from_decisions",
                "omitted": True,
                "contamination_new_missing": True,
            }
            continue

        candidate_used = decision.get("candidate_used", "none")
        if not isinstance(candidate_used, str):
            candidate_used = str(candidate_used)

        new_raw = decision.get("contamination_new")
        missing_new = "contamination_new" not in decision or new_raw is None
        if missing_new:
            after = before
        else:
            if not _is_number(new_raw):
                after = before
            else:
                after = float(new_raw)

        extra_updates: dict[str, Any] = {}
        for decision_key, config_key in EXTRA_CONFIG_KEYS_BY_MODEL.get(model_name, {}).items():
            if decision_key not in decision:
                continue
            raw = decision.get(decision_key)
            if raw is None:
                continue
            if decision_key == "size_buckets_enabled_new" and isinstance(raw, bool):
                extra_updates[config_key] = bool(raw)
                continue
            if decision_key == "size_bucket_min_groups_new" and _is_number(raw):
                extra_updates[config_key] = int(float(raw))
                continue
            if _is_number(raw):
                extra_updates[config_key] = float(raw)

        resolved[model_name] = {
            "model": model_name,
            "config_key": key,
            "before": before,
            "after": after,
            "candidate_used": candidate_used,
            "decision_justification": str(decision.get("justification", "")).strip(),
            "omitted": False,
            "contamination_new_missing": missing_new,
            "extra_updates": extra_updates,
        }

    return resolved


def _build_audit_record(
    *,
    timestamp: str,
    analysis_file: Path | None,
    decisions_file: Path,
    decisions_doc: dict[str, Any],
    config_backup: str | None,
    changes_applied: list[dict[str, Any]],
    changes_skipped: list[str],
    changes_omitted: list[dict[str, Any]],
    config_before_text: str,
    config_after_text: str,
    dry_run: bool = False,
    config_json_path: Path | None = None,
) -> dict[str, Any]:
    metadata = decisions_doc.get("_metadata", {})
    models_to_recalibrate = [item["model"] for item in changes_applied]
    return {
        # 3: models_to_retrain/retrain_note -> models_to_recalibrate/recalibrate_note (sem retreino).
        "audit_schema_version": 3,
        "timestamp": timestamp,
        "applied_at": datetime.now().isoformat(timespec="seconds"),
        "dry_run": bool(dry_run),
        "detached_mode": analysis_file is None,
        "analysis_file": None if analysis_file is None else str(analysis_file),
        "decisions_file": str(decisions_file),
        "config_json_path": None if config_json_path is None else str(config_json_path),
        "analyst": str(metadata.get("analyst", "")),
        "analyst_justification": str(metadata.get("justification", "")),
        "execution_context": {
            "hostname": socket.gethostname(),
            "user": getpass.getuser(),
            "cwd": os.getcwd(),
            "python_version": sys.version,
            "script_version": __version__,
        },
        "decisions_snapshot": decisions_doc,
        "config_backup": config_backup,
        "changes_applied": changes_applied,
        "changes_skipped": changes_skipped,
        "changes_omitted": changes_omitted,
        "models_to_recalibrate": models_to_recalibrate,
        "recalibrate_note": RECALIBRATE_NOTE,
        "hashes": {
            "analysis_sha256": None if analysis_file is None else _sha256_bytes(analysis_file.read_bytes()),
            "decisions_sha256": _sha256_bytes(decisions_file.read_bytes()),
            # Mesmo hash de config.json (_meta.config_sha256): fins de linha normalizados (CRLF -> LF).
            "config_before_sha256": convert_config2json.config_text_sha256(config_before_text),
            "config_after_sha256": convert_config2json.config_text_sha256(config_after_text),
            "config_json_sha256": None if config_json_path is None else _sha256_bytes(config_json_path.read_bytes()),
        },
    }


def _print_summary(
    *,
    changes_applied: list[dict[str, Any]],
    changes_skipped: list[str],
    changes_omitted: list[dict[str, Any]],
    backup_path: Path | None,
    audit_path: Path | None,
    dry_run: bool = False,
    config_json_path: Path | None = None,
) -> None:
    print("\n=== APPLY CONTAMINATION SUMMARY ===")
    print(f"dry_run: {bool(dry_run)}")

    print("\nDiff planned/applied:")
    if changes_applied:
        for item in changes_applied:
            before = float(item["before"])
            after = float(item["after"])
            extras = item.get("extra_updates") or {}
            if abs(before - after) >= 1e-9:
                line = f"  {item['model']}: {item['config_key']} {before:.6f} -> {after:.6f}"
            else:
                line = f"  {item['model']}: {item['config_key']} inalterado ({before:.6f})"
            if extras:
                extras_text = ", ".join(f"{k}={v}" for k, v in extras.items())
                line += f"; extras: {extras_text}"
            print(line)
    else:
        print("  (none)")

    print("\nUnchanged (explicit decision):")
    if changes_skipped:
        for model in changes_skipped:
            print(f"  {model}")
    else:
        print("  (none)")

    print("\nOmitted or inherited current:")
    if changes_omitted:
        for item in changes_omitted:
            print(f"  {item['model']}: {item['reason']}")
    else:
        print("  (none)")

    if backup_path is not None:
        print(f"\nBackup: {backup_path}")
    if audit_path is not None:
        print(f"Audit: {audit_path}")
    if config_json_path is not None:
        print(f"config.json regenerado: {config_json_path}")
    if changes_applied and not dry_run:
        models = ",".join(item["model"] for item in changes_applied)
        print(f"\nProximo passo (sem retreino): python src/run_pipeline.py models --recalibrate --models {models}")
        print(f"  depois: python src/run_pipeline.py models --score-only --models {models} (ou full --from score)")


def _write_config_atomically(target_path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=str(target_path.parent)) as tf:
        tf.write(content)
        temp_name = tf.name
    try:
        Path(temp_name).replace(target_path)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise


def apply_contamination(
    *,
    analysis_file: Path | None,
    decisions_file: Path,
    dry_run: bool = False,
) -> int:
    """Valida decisions + config.py e aplica as alteracoes.

    dry_run=True executa toda a validacao e o diff, imprime o resumo e nao grava nada
    (sem backup, sem config.py, sem audit, sem config.json).
    """
    logger = get_general_logger(__file__)
    if not decisions_file.exists():
        _emit(logger, f"Decisions file not found: {decisions_file}")
        return 1
    if not CONFIG_PATH.exists():
        _emit(logger, f"Config file not found: {CONFIG_PATH}")
        return 1

    decisions_doc = _load_json(decisions_file)

    if analysis_file is None:
        analysis_from_meta = str((decisions_doc.get("_metadata") or {}).get("analysis_file", "")).strip()
        if analysis_from_meta:
            candidate = _resolve_analysis_path_from_metadata(analysis_from_meta)
            if candidate.exists():
                analysis_file = candidate

    if analysis_file is not None:
        if not analysis_file.exists():
            _emit(logger, f"Analysis file not found: {analysis_file}")
            return 1
        analysis = _load_json(analysis_file)
    else:
        _emit(logger, "Analysis file ausente; seguindo em detached_mode com validacao focada em decisions/config.", level="aviso")
        analysis = {"models": {name: {} for name in MODEL_TO_CONFIG_KEY}}

    config_before = _read_config_text()
    config_values = _parse_config_values(config_before)

    errors = _validate_all(
        analysis=analysis,
        analysis_file=analysis_file,
        decisions_doc=decisions_doc,
        config_values=config_values,
    )
    if errors:
        for err in errors:
            _emit(logger, err)
        return 1

    resolved = _resolve_model_decisions(decisions_doc=decisions_doc, config_values=config_values)

    changes_applied: list[dict[str, Any]] = []
    changes_skipped: list[str] = []
    changes_omitted: list[dict[str, Any]] = []

    config_after = config_before
    for model_name in MODEL_TO_CONFIG_KEY:
        row = resolved[model_name]
        before = float(row["before"])
        after = float(row["after"])
        extra_updates = row.get("extra_updates", {}) if isinstance(row, dict) else {}

        changed_main = abs(before - after) >= 1e-9
        changed_extra = bool(extra_updates)

        if not changed_main and not changed_extra:
            if bool(row["omitted"]):
                changes_omitted.append(
                    {
                        "model": model_name,
                        "reason": "model_omitted_from_decisions",
                        "before": before,
                        "after": after,
                    }
                )
            elif bool(row["contamination_new_missing"]):
                changes_omitted.append(
                    {
                        "model": model_name,
                        "reason": "contamination_new_missing_inherited_current",
                        "before": before,
                        "after": after,
                    }
                )
            else:
                changes_skipped.append(model_name)
            continue

        if changed_main:
            config_after = update_config_value_in_string(config_after, row["config_key"], after)
        for cfg_key, cfg_value in extra_updates.items():
            config_after = update_config_literal_in_string(config_after, str(cfg_key), cfg_value)
        changes_applied.append(
            {
                "model": model_name,
                "config_key": row["config_key"],
                "before": before,
                "after": after,
                "candidate_used": row["candidate_used"],
                "decision_justification": row["decision_justification"],
                "extra_updates": extra_updates,
            }
        )

    # O config.py resultante precisa continuar sendo Python valido antes de qualquer gravacao.
    try:
        ast.parse(config_after, filename=str(CONFIG_PATH))
    except SyntaxError as exc:
        _emit(logger, f"config.py resultante invalido; nada foi gravado. Detalhe: {exc}")
        return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if dry_run:
        _print_summary(
            changes_applied=changes_applied,
            changes_skipped=changes_skipped,
            changes_omitted=changes_omitted,
            backup_path=None,
            audit_path=None,
            dry_run=True,
        )
        return 0

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    backup_path = AUDIT_DIR / f"config.py.bak_{timestamp}"
    audit_path = AUDIT_DIR / f"audit_{timestamp}.json"

    shutil.copy2(CONFIG_PATH, backup_path)
    _write_config_atomically(CONFIG_PATH, config_after)

    # Regenera config.json (ao lado do config.py) para que consumidores como probability.py
    # nao leiam valores obsoletos; _meta.config_sha256 amarra o JSON ao config.py gravado.
    config_json_path: Path | None = None
    config_json_error: str | None = None
    try:
        config_json_path = convert_config2json.write_config_json(CONFIG_PATH)
    except Exception as exc:
        config_json_error = f"{type(exc).__name__}: {exc}"
        _emit(logger, f"Falha ao regenerar config.json: {config_json_error}", step="set_contamination - config.json")

    audit_payload = _build_audit_record(
        timestamp=timestamp,
        analysis_file=analysis_file,
        decisions_file=decisions_file,
        decisions_doc=decisions_doc,
        config_backup=str(backup_path),
        changes_applied=changes_applied,
        changes_skipped=changes_skipped,
        changes_omitted=changes_omitted,
        config_before_text=config_before,
        config_after_text=config_after,
        dry_run=False,
        config_json_path=config_json_path,
    )
    if config_json_error is not None:
        audit_payload["config_json_error"] = config_json_error
    with open(audit_path, "w", encoding="utf-8") as fp:
        json.dump(audit_payload, fp, indent=2, ensure_ascii=True)

    _print_summary(
        changes_applied=changes_applied,
        changes_skipped=changes_skipped,
        changes_omitted=changes_omitted,
        backup_path=backup_path,
        audit_path=audit_path,
        dry_run=False,
        config_json_path=config_json_path,
    )
    if config_json_error is not None:
        print(
            f"ERRO: config.py gravado, mas config.json nao foi regenerado ({config_json_error}). Rode src/convert_config2json.py.",
            file=sys.stderr,
        )
        return 1
    return 0


def _prompt_yes_no(label: str, default: bool = False) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    value = input(f"{label} {suffix}: ").strip().lower()
    if not value:
        return default
    return value in {"y", "yes", "s", "sim"}


def _choose_file(prompt: str, files: list[Path]) -> Path:
    print(prompt)
    for idx, path in enumerate(files, start=1):
        print(f"  {idx}. {path}")
    while True:
        raw = input("Escolha o numero (ou digite caminho completo): ").strip()
        if not raw:
            continue
        if raw.isdigit():
            pos = int(raw)
            if 1 <= pos <= len(files):
                return files[pos - 1]
            print("Indice invalido.")
            continue
        custom = Path(raw)
        if custom.exists():
            return custom
        print("Arquivo nao encontrado.")


def _run_interactive() -> int:
    logger = get_general_logger(__file__)
    # Arquivos datados (contamination_elbow_analysis_<ts>.json) e o nome antigo sem timestamp.
    analysis_candidates = sorted(ANALYSIS_DIR.glob("contamination_elbow_analysis*.json"), reverse=True)
    if not analysis_candidates:
        # Backward compatibility for older generated artifacts.
        analysis_candidates = sorted(ANALYSIS_DIR.glob("elbow_analysis_*.json"), reverse=True)

    # Restrito a ANALYZE_DIR e a decisoes de contamination (templates contamination_decisions_template_*.json
    # e as copias preenchidas); decisoes de embedding (set_embedding) nao entram na lista.
    decision_candidates = sorted(ANALYSIS_DIR.glob("contamination_decisions*.json"), reverse=True)
    if not decision_candidates:
        _emit(logger, f"No contamination decisions JSON files found in {ANALYSIS_DIR}.")
        return 1

    print("Apply contamination calibration")
    analysis_file: Path | None = None
    if analysis_candidates:
        analysis_file = _choose_file("Selecione o arquivo de analise:", analysis_candidates)
    else:
        _emit(logger, f"No analysis files found in {ANALYSIS_DIR}. O script vai usar detached_mode.", level="aviso")
    decisions_file = _choose_file("Selecione o arquivo de decisao:", decision_candidates)
    dry_run = _prompt_yes_no("Executar em dry-run (validar e mostrar diff sem gravar)?", default=False)

    print("\nResumo da execucao:")
    print(f"  analysis_file: {analysis_file if analysis_file is not None else '<detached_mode>'}")
    print(f"  decisions_file: {decisions_file}")
    print(f"  dry_run: {dry_run}")

    if not _prompt_yes_no("Confirmar execucao?", default=False):
        print("Operacao cancelada.")
        return 1

    return apply_contamination(
        analysis_file=analysis_file,
        decisions_file=decisions_file,
        dry_run=dry_run,
    )


def _run_cli() -> int:
    parser = argparse.ArgumentParser(description="Apply contamination decisions to config.py")
    parser.add_argument("--analysis-file", type=str, default=None)
    parser.add_argument("--decisions-file", type=str, default=None)
    parser.add_argument("--no-confirm", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Valida e mostra o diff sem gravar config.py/audit.")
    args = parser.parse_args()

    has_any = bool(args.analysis_file or args.decisions_file or args.no_confirm or args.dry_run)
    if not has_any:
        return _run_interactive()

    if not args.decisions_file:
        print("ERRO: --decisions-file e obrigatorio no modo CLI", file=sys.stderr)
        return 1

    if (not args.dry_run) and (not args.no_confirm) and (not _prompt_yes_no("Confirmar execucao?", default=False)):
        print("Operacao cancelada.")
        return 1

    analysis_file = Path(args.analysis_file) if args.analysis_file else None
    return apply_contamination(
        analysis_file=analysis_file,
        decisions_file=Path(args.decisions_file),
        dry_run=bool(args.dry_run),
    )


def main() -> int:
    logger = get_general_logger(__file__)
    step_start = datetime.now()
    result = "ok"
    try:
        exit_code = _run_cli()
        if int(exit_code) != 0:
            result = f"falha: exit_code={int(exit_code)}"
        return exit_code
    except Exception as exc:
        result = f"erro: {type(exc).__name__}: {exc}"
        raise
    finally:
        step_end = datetime.now()
        if result.startswith("erro:"):
            result = f"{result} | traceback={traceback.format_exc()}"
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step="set_contamination - pipeline completo",
            start_time=step_start,
            end_time=step_end,
            result=result,
        )


if __name__ == "__main__":
    raise SystemExit(main())
