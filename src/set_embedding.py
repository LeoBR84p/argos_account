from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import argparse
import getpass
import hashlib
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import traceback

from helpers import get_general_logger, log_execution_event
from paths import ANALYZE_DIR, PROJ_DIR, SRC_DIR


__version__ = "1.1.0"

PROCESS_STEP = "set_embedding - pipeline completo"
CONFIG_PATH = SRC_DIR / "config.py"
# Mesmo diretorio onde analyze_embedding.py grava (paths.ANALYZE_DIR = output/analyze).
ANALYSIS_DIR = ANALYZE_DIR
AUDIT_DIR = PROJ_DIR / "audit"
CONFIG_KEY = "IK_EMBEDDING_DIM"

MIN_DIM = 5
MAX_DIM = 50


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return payload


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_path(path: Path) -> str:
    """Caminho absoluto normalizado para comparacao.

    `os.path.normcase` so ignora a caixa onde o sistema de arquivos tambem ignora
    (Windows); no POSIX `A.json` e `a.json` sao arquivos distintos e continuam distintos.
    """
    return os.path.normcase(str(path.resolve()))


def _log_event(result: str) -> None:
    now = datetime.now()
    log_execution_event(
        get_general_logger(__file__),
        executed_file=__file__,
        process_step="set_embedding - validacao",
        start_time=now,
        end_time=now,
        result=result,
    )


def _report_errors(errors: list[str]) -> None:
    """Erros no stderr e como evento JSON no pipeline_log.jsonl."""
    for err in errors:
        print(f"ERRO: {err}", file=sys.stderr)
    _log_event("erro: " + " | ".join(errors))


def _report_warnings(warnings: list[str]) -> None:
    for msg in warnings:
        print(f"WARNING: {msg}")
    if warnings:
        _log_event("aviso: " + " | ".join(warnings))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_current_value(config_text: str) -> int:
    pattern = rf"^{re.escape(CONFIG_KEY)}\s*=\s*([0-9eE+\-.]+)\s*(?:#.*)?$"
    match = re.search(pattern, config_text, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"Chave '{CONFIG_KEY}' nao encontrada em config.py")

    raw = float(match.group(1))
    as_int = int(raw)
    if abs(raw - float(as_int)) > 1e-12:
        raise ValueError(
            f"Valor atual de {CONFIG_KEY} deve ser inteiro; encontrado {raw}"
        )
    return as_int


def _update_config_value(content: str, key: str, new_value: int) -> str:
    # Aceita valor atual inteiro ou float (ex.: 10, 10.0, 1e1); grava sempre inteiro.
    pattern = rf"^({re.escape(key)}\s*=\s*)([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)([ \t]*(?:#[^\n]*)?$)"
    replacement = rf"\g<1>{int(new_value)}\g<3>"
    new_content, n_subs = re.subn(pattern, replacement, content, flags=re.MULTILINE)
    if n_subs == 0:
        raise ValueError(f"Chave '{key}' nao encontrada em config.py")
    if n_subs > 1:
        raise ValueError(f"Chave '{key}' encontrada {n_subs} vezes - ambiguo")
    return new_content


def _write_config_atomically(target_path: Path, content: str) -> None:
    """Grava via arquivo temporario + replace, preservando as permissoes do config original."""
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=str(target_path.parent)
    ) as tf:
        tf.write(content)
        temp_name = tf.name
    try:
        if target_path.exists():
            # NamedTemporaryFile cria com 0600; sem copymode o config perderia as permissoes.
            shutil.copymode(target_path, temp_name)
        Path(temp_name).replace(target_path)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _validate_all(
    *,
    analysis: dict[str, Any],
    analysis_file: Path,
    decisions_doc: dict[str, Any],
    config_text: str,
) -> tuple[list[str], list[str], int | None]:
    errors: list[str] = []
    warnings: list[str] = []

    curr_dim: int | None = None
    try:
        curr_dim = _parse_current_value(config_text)
    except Exception as exc:
        errors.append(str(exc))

    metadata = decisions_doc.get("_metadata")
    if not isinstance(metadata, dict):
        errors.append("_metadata deve existir e ser objeto")
        metadata = {}

    analyst = metadata.get("analyst")
    if not isinstance(analyst, str) or not analyst.strip():
        errors.append("_metadata.analyst deve ser string nao vazia")

    meta_just = metadata.get("justification")
    if not isinstance(meta_just, str) or not meta_just.strip():
        errors.append("_metadata.justification deve ser string nao vazia")

    if metadata.get("approved") is not True:
        errors.append("_metadata.approved deve ser true")

    analysis_file_meta = metadata.get("analysis_file")
    if not isinstance(analysis_file_meta, str) or not analysis_file_meta.strip():
        errors.append("_metadata.analysis_file deve ser string nao vazia")
    else:
        if _canonical_path(Path(analysis_file_meta)) != _canonical_path(analysis_file):
            errors.append("_metadata.analysis_file divergente do arquivo de analise selecionado")

    root_just = decisions_doc.get("justification")
    if not isinstance(root_just, str) or not root_just.strip():
        errors.append("justification (raiz) deve ser string nao vazia")

    raw_dim = decisions_doc.get("ik_embedding_dim")
    if raw_dim is None:
        errors.append("ik_embedding_dim ausente")
        new_dim: int | None = None
    elif not _is_number(raw_dim):
        errors.append("ik_embedding_dim deve ser numerico (nao string/null/bool)")
        new_dim = None
    else:
        as_float = float(raw_dim)
        as_int = int(as_float)
        if abs(as_float - float(as_int)) > 1e-12:
            errors.append(f"ik_embedding_dim deve ser inteiro; recebido {as_float}")
            new_dim = None
        else:
            new_dim = as_int
            if new_dim < MIN_DIM or new_dim > MAX_DIM:
                errors.append(f"ik_embedding_dim deve estar em [{MIN_DIM}, {MAX_DIM}]")

    rec = analysis.get("recommendation")
    if not isinstance(rec, dict) or "ik_embedding_dim_suggested" not in rec:
        warnings.append("analysis.recommendation.ik_embedding_dim_suggested ausente (validacao informativa)")

    return errors, warnings, curr_dim


def _build_audit_record(
    *,
    analysis_file: Path,
    decisions_file: Path,
    decisions_doc: dict[str, Any],
    backup_path: Path | None,
    dim_before: int,
    dim_after: int,
    config_before: str,
    config_after: str,
) -> dict[str, Any]:
    metadata = decisions_doc.get("_metadata", {})
    no_change = bool(int(dim_before) == int(dim_after))
    return {
        "audit_schema_version": 1,
        "audit_type": "ik_embedding_dim",
        "applied_at": datetime.now().isoformat(timespec="seconds"),
        "dry_run": False,
        "analysis_file": str(analysis_file),
        "decisions_file": str(decisions_file),
        "analyst": str(metadata.get("analyst", "")),
        "analyst_justification": str(metadata.get("justification", "")),
        "config_path": str(CONFIG_PATH),
        "config_backup": (str(backup_path) if backup_path is not None else None),
        "change": {
            "key": CONFIG_KEY,
            "before": int(dim_before),
            "after": int(dim_after),
        },
        "no_change": no_change,
        "next_step": "Rodar train_embedding_ik.py para gerar dicts IK com o novo IK_EMBEDDING_DIM.",
        "hashes_sha256": {
            "analysis_file": _sha256_bytes(analysis_file.read_bytes()),
            "decisions_file": _sha256_bytes(decisions_file.read_bytes()),
            "config_before": _sha256_bytes(config_before.encode("utf-8")),
            "config_after": _sha256_bytes(config_after.encode("utf-8")),
        },
        "execution_context": {
            "hostname": socket.gethostname(),
            "user": getpass.getuser(),
            "cwd": os.getcwd(),
            "python_version": sys.version,
            "script_version": __version__,
        },
        "decisions_snapshot": decisions_doc,
    }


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


def apply_embedding_set(
    *,
    analysis_file: Path,
    decisions_file: Path,
    no_confirm: bool,
) -> int:
    for label, path in (
        ("arquivo de analise", analysis_file),
        ("arquivo de decisao", decisions_file),
        ("config.py", CONFIG_PATH),
    ):
        if not path.exists():
            _report_errors([f"{label} nao encontrado: {path}"])
            return 1

    analysis = _load_json(analysis_file)
    decisions_doc = _load_json(decisions_file)
    config_before = CONFIG_PATH.read_text(encoding="utf-8")

    errors, warnings, curr_dim = _validate_all(
        analysis=analysis,
        analysis_file=analysis_file,
        decisions_doc=decisions_doc,
        config_text=config_before,
    )

    _report_warnings(warnings)

    if errors:
        _report_errors(errors)
        return 1

    if curr_dim is None:
        _report_errors([f"valor atual de {CONFIG_KEY} nao disponivel"])
        return 1

    new_dim = int(float(decisions_doc["ik_embedding_dim"]))

    print("\nDiff planejado:")
    if int(new_dim) == int(curr_dim):
        print(f"  {CONFIG_KEY}: {curr_dim} -> {new_dim}  (sem mudanca)")
    else:
        print(f"  {CONFIG_KEY}: {curr_dim} -> {new_dim}")

    if not no_confirm:
        if not _prompt_yes_no("Aplicar?", default=False):
            print("Cancelado.")
            return 0

    no_change = bool(int(new_dim) == int(curr_dim))
    config_after = config_before if no_change else _update_config_value(config_before, CONFIG_KEY, new_dim)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = AUDIT_DIR / f"config.py.bak_emb_{timestamp}"
    audit_path = AUDIT_DIR / f"audit_emb_{timestamp}.json"

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    if not no_change:
        shutil.copy2(CONFIG_PATH, backup_path)
        _write_config_atomically(CONFIG_PATH, config_after)
        backup_for_audit: Path | None = backup_path
    else:
        backup_for_audit = None

    audit = _build_audit_record(
        analysis_file=analysis_file,
        decisions_file=decisions_file,
        decisions_doc=decisions_doc,
        backup_path=backup_for_audit,
        dim_before=int(curr_dim),
        dim_after=int(new_dim),
        config_before=config_before,
        config_after=config_after,
    )
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"Audit: {audit_path}")
    if backup_for_audit is not None:
        print(f"Backup: {backup_for_audit}")

    return 0


def _collect_decision_candidates() -> list[Path]:
    """Arquivos de decisao (*embedding*decision*.json) somente em ANALYSIS_DIR (sem varrer o projeto)."""
    candidates = sorted(ANALYSIS_DIR.glob("*.json"), reverse=True)
    return [
        p for p in candidates
        if "decision" in p.name.lower() and "embedding" in p.name.lower()
    ]


def _run_interactive() -> int:
    analysis_candidates = sorted(ANALYSIS_DIR.glob("embedding_size_analysis_*.json"), reverse=True)
    if not analysis_candidates:
        _report_errors([f"nenhum arquivo embedding_size_analysis_*.json em {ANALYSIS_DIR}"])
        return 1

    decision_candidates = _collect_decision_candidates()
    if not decision_candidates:
        _report_errors([f"nenhum arquivo de decisao (*embedding*decision*.json) em {ANALYSIS_DIR}"])
        return 1

    print("Embedding set apply")
    analysis_file = _choose_file("Selecione o arquivo de analise:", analysis_candidates)
    decisions_file = _choose_file("Selecione o arquivo de decisao:", decision_candidates)

    print("\nResumo da execucao:")
    print(f"  analysis_file: {analysis_file}")
    print(f"  decisions_file: {decisions_file}")

    return apply_embedding_set(
        analysis_file=analysis_file,
        decisions_file=decisions_file,
        no_confirm=False,
    )


def _run_cli() -> int:
    parser = argparse.ArgumentParser(description="Apply IK_EMBEDDING_DIM decision to config.py")
    parser.add_argument("--analysis-file", type=str, default=None)
    parser.add_argument("--decisions-file", type=str, default=None)
    parser.add_argument("--no-confirm", action="store_true")
    args = parser.parse_args()

    has_any = bool(args.analysis_file or args.decisions_file or args.no_confirm)
    if not has_any:
        return _run_interactive()

    if not args.analysis_file or not args.decisions_file:
        _report_errors(["--analysis-file e --decisions-file sao obrigatorios no modo CLI"])
        return 1

    return apply_embedding_set(
        analysis_file=Path(args.analysis_file),
        decisions_file=Path(args.decisions_file),
        no_confirm=bool(args.no_confirm),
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
            process_step=PROCESS_STEP,
            start_time=step_start,
            end_time=step_end,
            result=result,
        )


if __name__ == "__main__":
    raise SystemExit(main())
