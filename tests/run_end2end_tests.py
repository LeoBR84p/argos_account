from __future__ import annotations

import json
import os
import re
import subprocess
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _config_tests import ROOT, log_e2e_stage, timestamp_tag


E2E_WORKSPACE_DIR = ROOT / "tests" / "end2end"

TARGET_ROWS = {
    "train": 1_000,
    "test": 200,
    "score": 700,
}

SEED = 67

PRE_EMBEDDING_MODEL_SCRIPTS = [
    "src/models/_autoencoder.py",
    "src/models/_benford.py",
    "src/models/_benfordregression.py",
    "src/models/_copod.py",
    "src/models/_ecod.py",
    "src/models/_eif.py",
    "src/models/_fastabod.py",
    "src/models/_gmm.py",
    "src/models/_hbos.py",
    "src/models/_iqr.py",
    "src/models/_isoforest.py",
    "src/models/_kdeadaptive.py",
    "src/models/_knn.py",
    "src/models/_lof.py",
    "src/models/_mcd.py",
    "src/models/_tcnautoencoder.py",
]

POST_EMBEDDING_MODEL_SCRIPTS = [
    "src/models/_isoforest.py",
    "src/models/_eif.py",
    "src/models/_knn.py",
    "src/models/_lof.py",
]

POST_CONTAMINATION_MODEL_SCRIPTS = [
    "src/models/_isoforest.py",
    "src/models/_eif.py",
    "src/models/_lof.py",
    "src/models/_knn.py",
    "src/models/_ecod.py",
    "src/models/_hbos.py",
    "src/models/_copod.py",
    "src/models/_fastabod.py",
    "src/models/_mcd.py",
    "src/models/_gmm.py",
    "src/models/_kdeadaptive.py",
    "src/models/_benfordregression.py",
]


def _ensure_clean_workspace() -> None:
    E2E_WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    for child in E2E_WORKSPACE_DIR.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _run_env(run_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(run_dir / "src")
    return env


def _run_python_script(run_dir: Path, script_rel_path: str, *, timeout_sec: int = 0) -> str:
    cmd = [sys.executable, script_rel_path]
    proc = subprocess.run(
        cmd,
        cwd=run_dir,
        env=_run_env(run_dir),
        capture_output=True,
        text=True,
        timeout=(timeout_sec if timeout_sec > 0 else None),
        check=False,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        tail = "\n".join(output.strip().splitlines()[-30:])
        raise RuntimeError(f"Falha em {script_rel_path} (exit={proc.returncode}).\n{tail}")
    return output


def _run_python_inline(run_dir: Path, code: str, *, timeout_sec: int = 0) -> str:
    cmd = [sys.executable, "-c", code]
    proc = subprocess.run(
        cmd,
        cwd=run_dir,
        env=_run_env(run_dir),
        capture_output=True,
        text=True,
        timeout=(timeout_sec if timeout_sec > 0 else None),
        check=False,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        tail = "\n".join(output.strip().splitlines()[-30:])
        raise RuntimeError(f"Falha no comando inline (exit={proc.returncode}).\n{tail}")
    return output


def _latest_file(directory: Path, pattern: str) -> Path:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo encontrado para {pattern} em {directory}")
    return files[0]


def _assert_paths_exist(paths: Sequence[Path], stage: str) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise AssertionError(f"{stage}: arquivos ausentes: {missing}")


def _rewrite_config_for_e2e(config_path: Path) -> None:
    text = config_path.read_text(encoding="utf-8")

    scalar_overrides = {
        "IK_EMBEDDING_DIM": "1",
        "ISOFOR_CONTAMINATION": "0.0001",
        "EIF_CONTAMINATION": "0.0001",
        "KNN_CONTAMINATION": "0.0001",
        "FABOD_CONTAMINATION": "0.0001",
        "MCD_CONTAMINATION": "0.0001",
        "GMM_CONTAMINATION": "0.0001",
        "LOF_CONTAMINATION": "0.0001",
        "ECOD_CONTAMINATION": "0.0001",
        "HBOS_CONTAMINATION": "0.0001",
        "COPOD_CONTAMINATION": "0.0001",
        "BENFORDREGRESSION_CONTAMINATION": "0.0001",
        "KDEADAPTIVE_CONTAMINATION": "0.0001",
    }

    for key, value in scalar_overrides.items():
        pattern = rf"(?m)^(\s*{key}\s*=\s*)([^#\n]+)(.*)$"
        updated = re.sub(pattern, rf"\g<1>{value}\g<3>", text, count=1)
        if updated == text:
            raise ValueError(f"Nao foi possivel aplicar override para {key}")
        text = updated

    text = re.sub(r"(?m)^\s*epochs:\s*int\s*=\s*\d+\s*$", "    epochs: int = 1", text, count=2)
    config_path.write_text(text, encoding="utf-8")


def _sample_from_parquet_rowgroup(source_path: Path, n_rows: int, seed: int) -> pd.DataFrame:
    parquet = pq.ParquetFile(source_path)
    row_groups = list(range(parquet.num_row_groups))
    rng = __import__("random").Random(seed)
    rng.shuffle(row_groups)

    selected_group: int | None = None
    for rg in row_groups:
        rg_rows = parquet.metadata.row_group(rg).num_rows
        if rg_rows >= n_rows:
            selected_group = rg
            break
    if selected_group is None:
        raise ValueError(f"Nenhum row group com ao menos {n_rows} linhas em {source_path}")

    table = parquet.read_row_group(selected_group)
    df = table.to_pandas()
    if len(df) < n_rows:
        raise ValueError(f"Row group insuficiente para amostra de {n_rows} linhas em {source_path}")

    sampled = df.sample(n=n_rows, random_state=seed).reset_index(drop=True)
    if "id" in sampled.columns:
        sampled = sampled.sort_values("id").reset_index(drop=True)
    return sampled


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="snappy")


def _stage(stage_name: str, fn: Callable[[], dict[str, object] | None]) -> None:
    started = time.perf_counter()
    try:
        extra = fn() or {}
        extra["elapsed_s"] = round(time.perf_counter() - started, 3)
        log_e2e_stage(stage_name, True, extra=extra)
    except Exception as exc:
        log_e2e_stage(
            stage_name,
            False,
            extra={
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.perf_counter() - started, 3),
            },
        )
        raise


def _run_real_pipeline(run_dir: Path) -> None:
    artifacts_dir = run_dir / "model_artifacts"
    analyze_dir = run_dir / "output" / "analyze"
    input_processed_dir = run_dir / "input" / "processed"
    output_dir = run_dir / "output"

    def stage_setup() -> dict[str, object]:
        shutil.copytree(ROOT / "src", run_dir / "src")
        (run_dir / "input" / "processed").mkdir(parents=True, exist_ok=True)
        (run_dir / "output").mkdir(parents=True, exist_ok=True)
        (run_dir / "log").mkdir(parents=True, exist_ok=True)
        (run_dir / "audit").mkdir(parents=True, exist_ok=True)
        _rewrite_config_for_e2e(run_dir / "src" / "config.py")
        return {"run_dir": str(run_dir)}

    _stage("stage_paths_helpers_config", stage_setup)

    def stage_ingestion() -> dict[str, object]:
        src_train = ROOT / "input" / "processed" / "painel_train.parquet"
        src_test = ROOT / "input" / "processed" / "painel_test.parquet"
        src_score = ROOT / "input" / "processed" / "painel_score.parquet"
        _assert_paths_exist([src_train, src_test, src_score], "stage_ingestion")

        out_train = input_processed_dir / "painel_train.parquet"
        out_test = input_processed_dir / "painel_test.parquet"
        out_score = input_processed_dir / "painel_score.parquet"

        sampled_train = _sample_from_parquet_rowgroup(src_train, TARGET_ROWS["train"], SEED)
        sampled_test = _sample_from_parquet_rowgroup(src_test, TARGET_ROWS["test"], SEED)
        sampled_score = _sample_from_parquet_rowgroup(src_score, TARGET_ROWS["score"], SEED)

        _write_parquet(sampled_train, out_train)
        _write_parquet(sampled_test, out_test)
        _write_parquet(sampled_score, out_score)

        _assert_paths_exist([out_train, out_test, out_score], "stage_ingestion")
        return {
            "seed": SEED,
            "rows_train": int(len(sampled_train)),
            "rows_test": int(len(sampled_test)),
            "rows_score": int(len(sampled_score)),
        }

    _stage("stage_ingestion", stage_ingestion)

    def stage_features_artifacts() -> dict[str, object]:
        src_ruler = ROOT / "model_artifacts" / "ruler.json"
        src_iqr = ROOT / "model_artifacts" / "dict_iqr.json"
        _assert_paths_exist([src_ruler, src_iqr], "stage_features")
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_ruler, artifacts_dir / "ruler.json")
        shutil.copy2(src_iqr, artifacts_dir / "dict_iqr.json")
        _assert_paths_exist(
            [artifacts_dir / "ruler.json", artifacts_dir / "dict_iqr.json"],
            "stage_features",
        )
        return {"copied": 2}

    _stage("stage_features", stage_features_artifacts)

    def stage_models_pre_embedding() -> dict[str, object]:
        for script in PRE_EMBEDDING_MODEL_SCRIPTS:
            _run_python_script(run_dir, script)
        return {"models": len(PRE_EMBEDDING_MODEL_SCRIPTS)}

    _stage("stage_models_pre_embedding", stage_models_pre_embedding)

    def stage_analyze_embedding() -> dict[str, object]:
        _run_python_script(run_dir, "src/analyze_embedding.py")
        analysis = _latest_file(analyze_dir, "embedding_size_analysis_*.json")
        decisions = _latest_file(analyze_dir, "embedding_decisions_template_*.json")
        report = _latest_file(analyze_dir, "embedding_size_report_*.html")
        _assert_paths_exist([analysis, decisions, report], "stage_analyze_embedding")
        return {"analysis": analysis.name, "decisions": decisions.name}

    _stage("stage_analyze_embedding", stage_analyze_embedding)

    def stage_set_embedding() -> dict[str, object]:
        analysis = _latest_file(analyze_dir, "embedding_size_analysis_*.json")
        decisions = _latest_file(analyze_dir, "embedding_decisions_template_*.json")
        _run_python_script(
            run_dir,
            "src/set_embedding.py",
            timeout_sec=0,
        ) if False else _run_python_inline(
            run_dir,
            (
                "import sys\n"
                "from pathlib import Path\n"
                "from set_embedding import apply_embedding_set\n"
                f"sys.exit(apply_embedding_set(analysis_file=Path(r'{analysis}'), decisions_file=Path(r'{decisions}'), no_confirm=True))\n"
            ),
        )
        audit_files = sorted((run_dir / "audit").glob("audit_emb_*.json"))
        if not audit_files:
            raise FileNotFoundError("Arquivo de auditoria de embedding nao encontrado")
        return {"audit_file": audit_files[-1].name}

    _stage("stage_set_embedding", stage_set_embedding)

    def stage_train_embedding_ik() -> dict[str, object]:
        _run_python_script(run_dir, "src/train_embedding_ik.py")
        expected = [
            artifacts_dir / "dict_account_ik.json",
            artifacts_dir / "dict_unit_ik.json",
            artifacts_dir / "ik_meta.json",
        ]
        _assert_paths_exist(expected, "stage_train_embedding_ik")
        return {"artifacts": len(expected)}

    _stage("stage_train_embedding_ik", stage_train_embedding_ik)

    def stage_models_post_embedding() -> dict[str, object]:
        for script in POST_EMBEDDING_MODEL_SCRIPTS:
            _run_python_script(run_dir, script)
        return {"models": len(POST_EMBEDDING_MODEL_SCRIPTS)}

    _stage("stage_models_post_embedding", stage_models_post_embedding)

    def stage_analyze_contamination() -> dict[str, object]:
        _run_python_script(run_dir, "src/analyze_contamination.py")
        # O analyze_contamination grava a analise datada (contamination_elbow_analysis_<timestamp>.json).
        analysis = _latest_file(analyze_dir, "contamination_elbow_analysis_*.json")
        decisions = _latest_file(analyze_dir, "contamination_decisions_template_*.json")
        report = _latest_file(analyze_dir, "contamination_elbow_report_*.html")
        _assert_paths_exist([analysis, decisions, report], "stage_analyze_contamination")
        return {"analysis": analysis.name, "decisions": decisions.name}

    _stage("stage_analyze_contamination", stage_analyze_contamination)

    def stage_set_contamination() -> dict[str, object]:
        analysis = _latest_file(analyze_dir, "contamination_elbow_analysis_*.json")
        template = _latest_file(analyze_dir, "contamination_decisions_template_*.json")
        # Decisao "humana" do e2e: aprova o template mantendo a contamination atual (contamination_new vazio).
        doc = json.loads(template.read_text(encoding="utf-8-sig"))
        doc["_metadata"].update({"analyst": "e2e", "justification": "teste end-to-end", "approved": True})
        for decision in doc.get("decisions", {}).values():
            decision["contamination_new"] = None
            decision["justification"] = "teste end-to-end: mantem o valor atual"
        decisions = analyze_dir / "contamination_decisions_e2e.json"
        decisions.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        _run_python_inline(
            run_dir,
            (
                "import sys\n"
                "from pathlib import Path\n"
                "from set_contamination import apply_contamination\n"
                f"sys.exit(apply_contamination(analysis_file=Path(r'{analysis}'), decisions_file=Path(r'{decisions}')))\n"
            ),
        )
        audit_files = sorted((run_dir / "audit").glob("audit_*.json"))
        if not audit_files:
            raise FileNotFoundError("Arquivo de auditoria de contamination nao encontrado")
        return {"audit_file": audit_files[-1].name}

    _stage("stage_set_contamination", stage_set_contamination)

    def stage_models_post_contamination() -> dict[str, object]:
        for script in POST_CONTAMINATION_MODEL_SCRIPTS:
            _run_python_script(run_dir, script)
        return {"models": len(POST_CONTAMINATION_MODEL_SCRIPTS)}

    _stage("stage_models_post_contamination", stage_models_post_contamination)

    def stage_logs() -> dict[str, object]:
        _assert_paths_exist(
            [run_dir / "log" / "pipeline_log.jsonl", run_dir / "log" / "drift_monitor.jsonl"],
            "stage_logs",
        )
        return {}

    _stage("stage_logs", stage_logs)

    def stage_final_artifacts() -> dict[str, object]:
        expected = [
            artifacts_dir / "dict_account_ik.json",
            artifacts_dir / "dict_unit_ik.json",
            artifacts_dir / "ik_meta.json",
            analyze_dir / "contamination_elbow_analysis.json",
            run_dir / "log" / "pipeline_log.jsonl",
            run_dir / "log" / "drift_monitor.jsonl",
        ]
        _assert_paths_exist(expected, "stage_final_artifact_check")
        return {"artifacts_checked": len(expected)}

    _stage("stage_final_artifact_check", stage_final_artifacts)

def main() -> int:
    _ensure_clean_workspace()
    run_dir = E2E_WORKSPACE_DIR / f"e2e_run_{timestamp_tag()}"
    try:
        _run_real_pipeline(run_dir)
        log_e2e_stage("stage_cleanup", True, extra={"run_dir": str(run_dir)})
        return 0
    except Exception as exc:
        log_e2e_stage("stage_failure", False, extra={"error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        E2E_WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        for child in E2E_WORKSPACE_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
