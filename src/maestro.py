from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import os
import subprocess
import sys

from config import (
    COPOD_TRAINING_ROWS_CAP,
    ECOD_TRAINING_ROWS_CAP,
    EIF_TRAINING_ROWS_CAP,
    FABOD_TRAINING_ROWS_CAP,
    GMM_TRAINING_ROWS_CAP,
    HBOS_TRAINING_ROWS_CAP,
    ISOFOR_TRAINING_ROWS_CAP,
    KNN_TRAINING_ROWS_CAP,
    LOF_TRAINING_ROWS_CAP,
    MCD_TRAINING_ROWS_CAP,
)
from helpers import get_general_logger, log_execution_event

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parent
PROJ_DIR = SRC_DIR.parent


def _env_int(var_name: str, default: int) -> int:
    raw = os.getenv(var_name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


MAX_PARALLEL_PROB_MODELS = _env_int("MAX_PARALLEL_PROB_MODELS", 3)
AE_OVERLAP_AFTER_N = _env_int("AE_OVERLAP_AFTER_N", 11)

# Tupla: (model_name, script_path, training_rows_cap)
_PROBABILISTIC_MODEL_QUEUE_RAW: List[Tuple[str, str, int]] = [
    ("benford", "src/models/_benford.py", 1_000_000),
    ("copod", "src/models/_copod.py", COPOD_TRAINING_ROWS_CAP),
    ("ecod", "src/models/_ecod.py", ECOD_TRAINING_ROWS_CAP),
    ("eif", "src/models/_eif.py", EIF_TRAINING_ROWS_CAP),
    ("isoforest", "src/models/_isoforest.py", ISOFOR_TRAINING_ROWS_CAP),
    ("lof", "src/models/_lof.py", LOF_TRAINING_ROWS_CAP),
    ("hbos", "src/models/_hbos.py", HBOS_TRAINING_ROWS_CAP),
    ("iqr", "src/models/_iqr.py", 1_000_000),
    ("knn", "src/models/_knn.py", KNN_TRAINING_ROWS_CAP),
    ("kdeadaptive", "src/models/_kdeadaptive.py", 100_000),
    ("gmm", "src/models/_gmm.py", GMM_TRAINING_ROWS_CAP),
    ("mcd", "src/models/_mcd.py", MCD_TRAINING_ROWS_CAP),
    ("benfordregression", "src/models/_benfordregression.py", 0),
    ("fastabod", "src/models/_fastabod.py", FABOD_TRAINING_ROWS_CAP),
]

# Longest-job-first: modelos mais pesados ocupam slots primeiro.
PROBABILISTIC_MODEL_QUEUE: List[Tuple[str, str]] = [
    (name, path)
    for name, path, _ in sorted(
        _PROBABILISTIC_MODEL_QUEUE_RAW,
        key=lambda item: item[2],
        reverse=True,
    )
]


def main() -> None:
    logger = get_general_logger(__file__)

    stage_start = datetime.now()
    _run_script("features", "src/features.py")
    stage_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="1/5 - gerar features",
        start_time=stage_start,
        end_time=stage_end,
        result="ok",
    )

    stage_start = datetime.now()
    _run_script("embedding_ik", "src/train_embedding_ik.py")
    stage_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="2/5 - calcular embeddings",
        start_time=stage_start,
        end_time=stage_end,
        result="ok",
    )

    stage_start = datetime.now()
    ae_future: Future[None] | None = None

    with ThreadPoolExecutor(max_workers=1) as ae_executor:
        pending: List[Tuple[str, str]] = list(PROBABILISTIC_MODEL_QUEUE)
        running: Dict[Future[None], str] = {}
        completed_count = 0

        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_PROB_MODELS) as prob_executor:
            while pending or running:
                while pending and len(running) < MAX_PARALLEL_PROB_MODELS:
                    model_name, script_path = pending.pop(0)
                    future = prob_executor.submit(_run_script, model_name, script_path)
                    running[future] = model_name

                if not running:
                    break

                done, _ = wait(tuple(running.keys()), return_when=FIRST_COMPLETED)
                for future in done:
                    model_name = running.pop(future)
                    try:
                        future.result()
                    except Exception as exc:
                        raise RuntimeError(f"Falha no modelo '{model_name}': {exc}") from exc
                    completed_count += 1

                if ae_future is None and completed_count >= AE_OVERLAP_AFTER_N:
                    ae_future = ae_executor.submit(_run_script, "autoencoder", "src/models/_autoencoder.py")

        if ae_future is not None:
            try:
                ae_future.result()
            except Exception as exc:
                raise RuntimeError(f"Falha no modelo 'autoencoder': {exc}") from exc
        else:
            _run_script("autoencoder", "src/models/_autoencoder.py")

    stage_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="3+4/5 - modelos probabilisticos + autoencoder (overlap GPU/CPU)",
        start_time=stage_start,
        end_time=stage_end,
        result=(
            f"ok; modelos_prob={len(PROBABILISTIC_MODEL_QUEUE)}; "
            f"paralelismo={MAX_PARALLEL_PROB_MODELS}; "
            f"ae_overlap_apos={AE_OVERLAP_AFTER_N}"
        ),
    )

    stage_start = datetime.now()
    _run_script("tcnautoencoder", "src/models/_tcnautoencoder.py")
    stage_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="5/5 - tcnautoencoder",
        start_time=stage_start,
        end_time=stage_end,
        result="ok",
    )

    print("Pipeline maestro concluido com sucesso.")


def _run_probabilistic_queue(max_parallel: int) -> None:
    pending: List[Tuple[str, str]] = list(PROBABILISTIC_MODEL_QUEUE)
    running: Dict[Future[None], str] = {}

    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        while pending or running:
            while pending and len(running) < max_parallel:
                model_name, script_path = pending.pop(0)
                future = executor.submit(_run_script, model_name, script_path)
                running[future] = model_name

            if not running:
                continue

            done, _ = wait(tuple(running.keys()), return_when=FIRST_COMPLETED)
            for future in done:
                model_name = running.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    raise RuntimeError(f"Falha no modelo '{model_name}': {exc}") from exc


def _run_script(step_name: str, script_rel_path: str) -> None:
    cmd = [sys.executable, script_rel_path]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{PROJ_DIR}"

    proc = subprocess.run(
        cmd,
        cwd=PROJ_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    if proc.returncode == 0:
        return

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    combined = (stdout + "\n" + stderr).strip()
    tail = "\n".join(combined.splitlines()[-40:])
    raise RuntimeError(
        f"Etapa '{step_name}' falhou (exit={proc.returncode}) em {script_rel_path}.\n{tail}"
    )


if __name__ == "__main__":
    main()
