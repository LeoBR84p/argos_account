"""Orquestrador do pipeline: executa etapas em processos separados, com paralelismo entre modelos.

Cada script continua gerando seus proprios artefatos e outputs (model_artifacts/<m>.*, output/<m>.*),
exatamente como quando executado manualmente. O orquestrador so cuida de:
- ordem e dependencias entre etapas (modo `full`);
- execucao paralela dos modelos (modo `models` e etapas models/recalibrate/score do `full`), N processos x
  T threads por processo;
- limite de threads por processo (CONTABIL_N_JOBS, OMP/OPENBLAS/MKL/NUMEXPR, LOKY_MAX_CPU_COUNT);
- log individual por script em log/run/<timestamp>/ e resumo final (tambem no pipeline_log.jsonl).

Fluxo do `full` (STAGE_ORDER):
    ingestion -> features -> analyze_embedding -> set_embedding -> train_embedding_ik -> general_ledger
    -> benford (--train-only) -> models (--train-only, sem score) -> analyze_contamination
    -> set_contamination -> recalibrate (modelos com contamination, --recalibrate, sem retreino)
    -> score (modelos --score-only + benford --score-only) -> probability -> outcome_reader
    -> export_xlsx (xlsx do relatorio do analyze_ia; pulado se o analyze_ia ainda nao rodou sobre o CSV atual)
Contamination nao entra no ajuste de nenhum modelo: so define o limite (quantil da distribuicao de
referencia persistida no treino). Por isso analyze_contamination le essa distribuicao dos artefatos e
mudar contamination exige so `--recalibrate` + `--score-only`, nunca retreino.

Uso (maquina alvo: 4 nucleos fisicos / 8 threads, 16 GB):
    python src/run_pipeline.py models                       # 15 modelos (treino + score), 2 processos x 2 threads;
                                                            # lof/knn depois, um por vez, com 4 threads
                                                            # (so no treino, --train-only, entram no pool normal)
    python src/run_pipeline.py models --train-only          # so treino (nao exige nem le painel_score)
    python src/run_pipeline.py models --recalibrate         # 12 modelos: limite com a contamination atual, sem retreino
    python src/run_pipeline.py models --score-only          # so inferencia com artefatos existentes
    python src/run_pipeline.py models --models lof,knn,eif --workers 1 --threads-per-worker 4
    python src/run_pipeline.py full                         # ingestion -> ... -> outcome_reader
    python src/run_pipeline.py full --from models --to analyze_contamination
    python src/run_pipeline.py full --from set_contamination --decisions-contamination Y.json
    python src/run_pipeline.py full --from recalibrate      # apos mudar contamination a mao: recalibra e pontua
    python src/run_pipeline.py full --decisions-embedding X.json  # para antes de set_contamination (template novo)
    python src/run_pipeline.py full --score-only            # so inferencia: pula treino, analise, set e recalibrate
    python src/run_pipeline.py full --train-only            # ate recalibrate; pula score, probability e outcome_reader
    python src/run_pipeline.py plan                         # mostra o plano sem executar

Etapas com decisao humana (set_embedding, set_contamination) so sao executadas quando o arquivo de
decisoes e informado; caso contrario o modo `full` para antes delas com instrucoes. A decisao de
contamination precisa citar (`_metadata.analysis_file`) a analise gerada pelo analyze_contamination da
MESMA execucao, que ainda nao existe quando o comando e digitado: por isso `--decisions-contamination` com
analyze_contamination e set_contamination no mesmo `full` e recusado NA PARTIDA (antes de treinar). Rode o
full sem ele (para antes de set_contamination), preencha o template gerado e retome com
`full --from set_contamination --decisions-contamination <arquivo.json>`. Com `--score-only` (so inferencia) o full pula,
com aviso, as etapas de embedding (analyze/set/train_embedding_ik: o score exige os dicionarios IK do treino),
benford/models (treino), analyze_contamination, set_contamination e recalibrate; features roda so o
build_score. Com `--train-only` (exclusivo com `--score-only`) o full vai ate recalibrate e pula score,
probability e outcome_reader (nenhuma etapa exige painel_score); depois, `full --score-only` (ou
`--from score`) gera os mesmos outputs da execucao padrao. `--recalibrate` so vale no modo `models`.
summary.json (log/run/<timestamp>/) e o evento no pipeline_log.jsonl sao gravados tambem em falha.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from helpers import get_general_logger, log_execution_event  # noqa: E402
from paths import (  # noqa: E402
    ANALYZE_DIR,
    DICT_ACCOUNT_IK_PATH,
    DICT_IQR_PATH,
    DICT_UNIT_IK_PATH,
    LOG_DIR,
    PANEL_SCORE_PATH,
    PANEL_TEST_PATH,
    PANEL_TRAIN_PATH,
    PROJ_DIR,
    RAW_LEDGER_PATH,
    RULER_PATH,
)

PHYSICAL_CORES_DEFAULT = 4
DEFAULT_WORKERS = 2
DEFAULT_THREADS_PER_WORKER = 2
# Vizinhos exatos (brute/ArgKmin): o custo escala com threads; nos modos com score (default/score) rodam depois
# do pool, um por vez, com todas as threads (workers x threads_per_worker). Medido na base real: score do LOF
# (4,9M linhas) ~3h50 com 2 threads. No treino (--train-only e etapa models do full) entram no pool normal:
# la o TCN (~25h) ocupa um worker sozinho e LOF/kNN terminam no outro muito antes dele; na fase exclusiva
# esperavam o TCN acabar (makespan +71 min simulados, sim_schedule.py da auditoria).
EXCLUSIVE_MODELS = ("lof", "knn")
EXCLUSIVE_PHASE_MODES = ("default", "score")
# Cancelamento com falha (sem --continue-on-error): intervalo de checagem do evento de cancelamento enquanto
# o filho roda, e espera apos terminate() antes de kill().
CANCEL_POLL_SECONDS = 0.5
TERMINATE_GRACE_SECONDS = 10.0

# Custo relativo (minutos observados em log/pipeline_log.jsonl e performance_benchmark.md) usado apenas
# para ordenar o escalonamento (maiores primeiro reduzem o makespan com N workers).
MODEL_SCRIPTS: dict[str, tuple[str, float]] = {
    "tcnautoencoder": ("src/models/_tcnautoencoder.py", 1500.0),
    "autoencoder": ("src/models/_autoencoder.py", 61.0),
    "fastabod": ("src/models/_fastabod.py", 48.0),
    "lof": ("src/models/_lof.py", 38.0),
    "eif": ("src/models/_eif.py", 36.0),
    "knn": ("src/models/_knn.py", 32.0),
    "kdeadaptive": ("src/models/_kdeadaptive.py", 9.4),
    "benfordregression": ("src/models/_benfordregression.py", 4.3),
    "hbos": ("src/models/_hbos.py", 3.4),
    "isoforest": ("src/models/_isoforest.py", 3.4),
    "ecod": ("src/models/_ecod.py", 3.3),
    "copod": ("src/models/_copod.py", 2.2),
    "gmm": ("src/models/_gmm.py", 2.0),
    "mcd": ("src/models/_mcd.py", 1.6),
    "iqr": ("src/models/_iqr.py", 0.8),
}
IK_MODELS = {"isoforest", "eif", "knn", "lof"}
CONTAMINATION_MODELS = [
    "mcd", "copod", "gmm", "ecod", "isoforest", "hbos", "benfordregression",
    "kdeadaptive", "knn", "eif", "lof", "fastabod",
]

STAGE_ORDER = [
    "ingestion",
    "features",
    "analyze_embedding",
    "set_embedding",
    "train_embedding_ik",
    "general_ledger",
    "benford",
    "models",
    "analyze_contamination",
    "set_contamination",
    "recalibrate",
    "score",
    "probability",
    "outcome_reader",
    "export_xlsx",
]
HUMAN_DECISION_STAGES = {"set_embedding", "set_contamination"}
# Treino, analises, decisoes e calibracao do limite: com --score-only (so inferencia) o modo full as pula (com
# aviso). Os embeddings IK tambem: o score exige os mesmos dicionarios do treino (sha256 no artefato).
SCORE_ONLY_SKIPPED_STAGES = (
    "analyze_embedding",
    "set_embedding",
    "train_embedding_ik",
    "benford",
    "models",
    "analyze_contamination",
    "set_contamination",
    "recalibrate",
)
# Etapas que pontuam ou consomem os outputs do score (output/<m>.parquet + painel_score): com --train-only sao
# puladas (com aviso).
TRAIN_ONLY_SKIPPED_STAGES = ("score", "probability", "outcome_reader", "export_xlsx")

# Modo de execucao dos scripts de modelo -> argumento repassado (e ao benford).
MODEL_MODE_ARGS: dict[str, list[str]] = {
    "default": [],
    "train": ["--train-only"],
    "score": ["--score-only"],
    "recalibrate": ["--recalibrate"],
}
MODEL_MODE_LABELS = {"default": "treino+score", "train": "train-only", "score": "score-only", "recalibrate": "recalibrate"}


@dataclass
class RunResult:
    name: str
    script: str
    args: list[str]
    returncode: int
    started_at: datetime
    finished_at: datetime
    log_path: Path
    skipped: bool = False
    message: str = ""
    cancelled: bool = False

    @property
    def ok(self) -> bool:
        return not self.cancelled and (self.skipped or self.returncode == 0)

    @property
    def seconds(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()


@dataclass
class RunConfig:
    workers: int = DEFAULT_WORKERS
    threads_per_worker: int = DEFAULT_THREADS_PER_WORKER
    score_only: bool = False
    train_only: bool = False
    recalibrate: bool = False
    continue_on_error: bool = False
    dry_run: bool = False
    run_dir: Path = field(default_factory=lambda: LOG_DIR / "run" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    python: str = sys.executable
    project_dir: Path = PROJ_DIR
    extra_env: dict[str, str] = field(default_factory=dict)
    # Artefatos gerados nesta execucao (ex.: "contamination_analysis" -> JSON do analyze_contamination).
    generated: dict[str, Path | None] = field(default_factory=dict)
    # Evento de cancelamento do pool de modelos em andamento (run_models o cria e remove). Acionado pelo
    # worker cujo modelo falhou (sem --continue-on-error): tarefas ainda nao iniciadas viram "cancelado" e
    # run_script termina (terminate/kill) os filhos em execucao.
    cancel_event: threading.Event | None = field(default=None, repr=False, compare=False)


# ---------------------------------------------------------------------------
# Execucao de um script
# ---------------------------------------------------------------------------

def child_env(threads: int, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Ambiente do processo filho: limita threads de BLAS/OpenMP/joblib e o N_JOBS do projeto."""
    env = dict(os.environ)
    t = str(max(1, int(threads)))
    env.update(
        {
            "CONTABIL_N_JOBS": t,
            "OMP_NUM_THREADS": t,
            "OPENBLAS_NUM_THREADS": t,
            "MKL_NUM_THREADS": t,
            "NUMEXPR_NUM_THREADS": t,
            "LOKY_MAX_CPU_COUNT": t,
            "CONTABIL_NONINTERACTIVE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if extra:
        env.update(extra)
    return env


def run_script(name: str, script: str, args: Sequence[str], threads: int, cfg: RunConfig) -> RunResult:
    """Executa `python <script> <args>` em subprocesso, gravando stdout/stderr em log/run/<ts>/<name>.log.

    Com cfg.cancel_event (pool de modelos sem --continue-on-error): se o evento for acionado enquanto o filho
    roda (outro modelo falhou), o filho e terminado (terminate; kill apos TERMINATE_GRACE_SECONDS) e o
    resultado volta com cancelled=True. Netos (ex.: workers do joblib) podem sobreviver ao terminate no Windows.
    """
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.run_dir / f"{name}.log"
    started = datetime.now()
    cmd = [cfg.python, str((SRC_DIR.parent / script).resolve()), *args]
    if cfg.dry_run:
        return RunResult(name, script, list(args), 0, started, started, log_path, skipped=True, message="dry-run")
    with open(log_path, "w", encoding="utf-8") as fp:
        fp.write(f"# {started.isoformat(timespec='seconds')} {' '.join(cmd)}\n# threads={threads}\n")
        fp.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(SRC_DIR.parent),
            env=child_env(threads, cfg.extra_env),
            stdin=subprocess.DEVNULL,
            stdout=fp,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            terminated = _wait_or_terminate(proc, cfg.cancel_event)
        except BaseException:  # ex.: KeyboardInterrupt no processo principal: nao deixa o filho orfao (como subprocess.run)
            proc.kill()
            proc.wait()
            raise
        if terminated:
            fp.write(f"\n# {datetime.now().isoformat(timespec='seconds')} interrompido pelo orquestrador: outro modelo falhou\n")
    finished = datetime.now()
    if terminated:
        return RunResult(
            name, script, list(args), proc.returncode, started, finished, log_path,
            message="interrompido: outro modelo falhou (use --continue-on-error para seguir)", cancelled=True,
        )
    tail = ""
    if proc.returncode != 0:
        tail = _tail(log_path, 25)
    return RunResult(name, script, list(args), proc.returncode, started, finished, log_path, message=tail)


def _wait_or_terminate(proc: subprocess.Popen, cancel_event: threading.Event | None) -> bool:
    """Espera o filho; com cancel_event acionado antes do fim, termina-o e devolve True."""
    if cancel_event is None:
        proc.wait()
        return False
    while True:
        try:
            proc.wait(timeout=CANCEL_POLL_SECONDS)
            return False
        except subprocess.TimeoutExpired:
            if not cancel_event.is_set():
                continue
        proc.terminate()
        try:
            proc.wait(timeout=TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return True


def _tail(path: Path, n_lines: int) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n_lines:])


# ---------------------------------------------------------------------------
# Modelos em paralelo
# ---------------------------------------------------------------------------

def resolve_models(spec: str | None, *, contamination_only: bool = False) -> list[str]:
    """Modelos de `--models` (default: todos). contamination_only (recalibrate): so os 12 com contamination;
    os demais aceitariam --recalibrate como no-op, entao ficam fora."""
    if spec:
        names = [s.strip() for s in spec.split(",") if s.strip()]
        unknown = [n for n in names if n not in MODEL_SCRIPTS]
        if unknown:
            raise ValueError(f"Modelos desconhecidos: {unknown}. Validos: {sorted(MODEL_SCRIPTS)}")
        return [n for n in names if n in CONTAMINATION_MODELS] if contamination_only else names
    if contamination_only:
        return list(CONTAMINATION_MODELS)
    return list(MODEL_SCRIPTS)


def order_by_cost(names: Sequence[str]) -> list[str]:
    return sorted(names, key=lambda n: -MODEL_SCRIPTS[n][1])


def check_model_inputs(names: Sequence[str], mode: str = "default") -> list[str]:
    """Falha cedo (sem gastar horas de treino) quando faltam entradas obrigatorias.

    mode (MODEL_MODE_ARGS): painel_score so e exigido quando ha score ("default" ou "score"); com "train" nao.
    O IQR nao treina (--train-only e no-op), entao so ele com "train" nao exige nada. "recalibrate" le so o
    artefato de cada modelo (model_artifacts/), sem paineis nem dicionarios: nada a verificar aqui.
    """
    if mode not in MODEL_MODE_ARGS:
        raise ValueError(f"modo de modelo desconhecido: {mode}")
    if mode == "recalibrate":
        return []
    problems: list[str] = []
    trains = mode in ("default", "train") and any(n != "iqr" for n in names)
    required = [PANEL_SCORE_PATH, DICT_IQR_PATH] if mode in ("default", "score") else []
    if trains:
        if DICT_IQR_PATH not in required:
            required.append(DICT_IQR_PATH)
        required.append(PANEL_TRAIN_PATH)
    for p in required:
        if not p.exists():
            problems.append(f"arquivo obrigatorio ausente: {p}")
    if any(n in IK_MODELS for n in names):
        for p in (DICT_ACCOUNT_IK_PATH, DICT_UNIT_IK_PATH):
            if not p.exists():
                problems.append(f"dicionario IK ausente (rode train_embedding_ik.py): {p}")
    return problems


def run_models(
    names: Sequence[str],
    cfg: RunConfig,
    results: list[RunResult] | None = None,
    *,
    mode: str | None = None,
) -> list[RunResult]:
    """Executa os scripts de modelo em ate `cfg.workers` processos simultaneos (maiores primeiro).

    mode (MODEL_MODE_ARGS; default = o do cfg, ver `models_mode`) define o argumento repassado; as fases
    (pool e exclusivos) vem de `model_phases`. Com falha e sem --continue-on-error, o worker que falhou
    aciona um threading.Event: tarefas ainda nao iniciadas (checado no inicio de cada uma) e as fases
    seguintes entram no resultado com cancelled=True, e os filhos em execucao sao terminados (run_script).
    Antes, a thread livre do pool ainda iniciava o proximo modelo antes do cancel e o orquestrador esperava
    os irmaos em execucao terminarem (ate o TCN, ~25h). `results` (opcional) recebe os resultados a medida
    que chegam.
    """
    mode = models_mode(cfg) if mode is None else mode
    ordered = order_by_cost(names)
    args = list(MODEL_MODE_ARGS[mode])
    results = [] if results is None else results
    if not cfg.dry_run:
        problems = check_model_inputs(ordered, mode)
        if problems:
            raise FileNotFoundError("; ".join(problems))
    stop = False
    previous_event = cfg.cancel_event
    cfg.cancel_event = None if cfg.continue_on_error else threading.Event()
    try:
        for phase_names, workers, threads in model_phases(ordered, mode, cfg):
            print(f"[run_pipeline] modelos: {phase_names} | workers={workers} threads/worker={threads} | {MODEL_MODE_LABELS[mode]}")
            stop = _run_model_pool(phase_names, args, workers, threads, cfg, results, cancel_all=stop)
    finally:
        cfg.cancel_event = previous_event
    results.sort(key=lambda r: r.started_at)
    return results


def model_phases(ordered: Sequence[str], mode: str, cfg: RunConfig) -> list[tuple[list[str], int, int]]:
    """Fases de run_models: [(modelos, workers, threads por worker)], so as nao vazias, na ordem de execucao.

    - "recalibrate" (barato: le o artefato e regrava o limite): um pool de workers x threads processos de 1 thread.
    - "train": um pool unico (workers x threads_per_worker), LOF/kNN inclusive.
    - "default"/"score" (EXCLUSIVE_PHASE_MODES): pool sem EXCLUSIVE_MODELS e depois esses, um por vez, com
      todas as threads (workers x threads_per_worker).
    """
    all_threads = max(1, cfg.workers * cfg.threads_per_worker)
    ordered = list(ordered)
    if mode == "recalibrate":
        phases = [(ordered, all_threads, 1)]
    elif mode in EXCLUSIVE_PHASE_MODES:
        exclusive = [n for n in ordered if n in EXCLUSIVE_MODELS]
        pooled = [n for n in ordered if n not in EXCLUSIVE_MODELS]
        phases = [(pooled, max(1, cfg.workers), cfg.threads_per_worker), (exclusive, 1, all_threads)]
    else:
        phases = [(ordered, max(1, cfg.workers), cfg.threads_per_worker)]
    return [(names, workers, threads) for names, workers, threads in phases if names]


def _cancelled_result(name: str, args: list[str], cfg: RunConfig) -> RunResult:
    now = datetime.now()
    return RunResult(
        name, MODEL_SCRIPTS[name][0], list(args), -1, now, now, cfg.run_dir / f"{name}.log",
        message="cancelado: outro modelo falhou (use --continue-on-error para seguir)", cancelled=True,
    )


def _run_model_pool(
    names: Sequence[str],
    args: list[str],
    workers: int,
    threads: int,
    cfg: RunConfig,
    results: list[RunResult],
    *,
    cancel_all: bool = False,
) -> bool:
    """Roda `names` em `workers` processos de `threads` threads; devolve True se houve falha que cancela o resto."""
    if cancel_all:
        for name in names:
            res = _cancelled_result(name, args, cfg)
            results.append(res)
            _print_result(res)
        return True
    failed = False
    cancel_event = cfg.cancel_event

    def _task(name: str) -> RunResult:
        # Checado no inicio de cada tarefa: a thread livre do pool pode pegar o proximo modelo antes do cancel().
        if cancel_event is not None and cancel_event.is_set():
            return _cancelled_result(name, args, cfg)
        res = run_script(name, MODEL_SCRIPTS[name][0], args, threads, cfg)
        if not res.ok and cancel_event is not None:
            cancel_event.set()
        return res

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="model") as pool:
        futures = {pool.submit(_task, name): name for name in names}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                res = fut.result()
            except CancelledError:
                res = _cancelled_result(name, args, cfg)
            results.append(res)
            _print_result(res)
            if not res.ok and not cfg.continue_on_error:
                failed = True
                for other in futures:
                    other.cancel()
    return failed


def models_mode(cfg: RunConfig) -> str:
    """Modo dos scripts de modelo no modo `models` (flags --score-only/--train-only/--recalibrate)."""
    if cfg.score_only:
        return "score"
    if cfg.train_only:
        return "train"
    if cfg.recalibrate:
        return "recalibrate"
    return "default"


def _print_result(res: RunResult) -> None:
    if res.cancelled:
        status = "CANCELADO"
    elif res.skipped:
        status = "dry-run" if res.message == "dry-run" else "PULADO"
    else:
        status = "OK" if res.ok else f"FALHA rc={res.returncode}"
    print(f"[run_pipeline] {res.name:<22} {status:<12} {res.seconds:8.1f}s  log={res.log_path}")
    if not res.ok and res.message:
        print("    ---- ultimas linhas do log ----")
        for line in res.message.splitlines():
            print(f"    {line}")


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------

@dataclass
class Stage:
    name: str
    run: Callable[[RunConfig], list[RunResult]]
    requires: list[Path] = field(default_factory=list)
    human_decision: bool = False


def _single(name: str, script: str, args: Sequence[str] = ()) -> Callable[[RunConfig], list[RunResult]]:
    def _run(cfg: RunConfig) -> list[RunResult]:
        threads = min(cfg.workers * cfg.threads_per_worker, os.cpu_count() or PHYSICAL_CORES_DEFAULT)
        res = run_script(name, script, list(args), threads, cfg)
        _print_result(res)
        return [res]

    return _run


def build_stages(cfg: RunConfig, *, models_spec: str | None, decisions_embedding: Path | None, decisions_contamination: Path | None) -> dict[str, Stage]:
    def _analyze_contamination(c: RunConfig) -> list[RunResult]:
        started = datetime.now().timestamp()
        results = _single("analyze_contamination", "src/analyze_contamination.py")(c)
        c.generated["contamination_analysis"] = None if c.dry_run else _latest_analysis_since(started)
        return results

    def _models(mode: str, *, contamination_only: bool = False) -> Callable[[RunConfig], list[RunResult]]:
        def _run(c: RunConfig) -> list[RunResult]:
            names = resolve_models(models_spec, contamination_only=contamination_only)
            if not names:
                msg = f"pulado: nenhum modelo com contamination em --models {models_spec}"
                print(f"[run_pipeline] AVISO: {msg}")
                now = datetime.now()
                return [RunResult(mode, "", [], 0, now, now, c.run_dir / f"{mode}.log", skipped=True, message=msg)]
            return run_models(names, c, mode=mode)

        return _run

    def _score(c: RunConfig) -> list[RunResult]:
        # Modelos --score-only (limites ja recalibrados) e depois o benford --score-only.
        results = _models("score")(c)
        if any(not r.ok for r in results) and not c.continue_on_error:
            return results
        return results + _single("benford_score", "src/models/_benford.py", ["--score-only"])(c)

    def _decision(script: str, decisions: Path | None, stage: str) -> Callable[[RunConfig], list[RunResult]]:
        def _run(c: RunConfig) -> list[RunResult]:
            if decisions is None:
                raise RuntimeError(
                    f"Etapa '{stage}' exige decisao humana: preencha o template em output/analyze/ e reexecute com "
                    f"--decisions-{stage.split('_')[1]} <arquivo.json> (ou rode `python src/{script}` manualmente)."
                )
            decisions_path = _resolve_decisions_path(decisions)
            if stage == "set_contamination" and "contamination_analysis" in c.generated:
                _check_decision_matches_generated_analysis(decisions_path, c.generated["contamination_analysis"])
            args = ["--decisions-file", str(decisions_path), "--no-confirm"]
            analysis = _decision_analysis_file(decisions_path)
            if analysis is not None:
                args = ["--analysis-file", str(analysis), *args]
            return _single(stage, f"src/{script}", args)(c)

        return _run

    # Treino (benford/models) nao exige painel_score; analyze_contamination e recalibrate leem so os artefatos;
    # so a etapa score (e as que leem seus outputs) exige painel_score. Com --train-only score e pulada.
    return {
        "ingestion": Stage("ingestion", _single("ingestion", "src/ingestion.py")),
        "features": Stage("features", _single("features", "src/features.py", ["--score-only"] if cfg.score_only else []), requires=[RAW_LEDGER_PATH]),
        "analyze_embedding": Stage("analyze_embedding", _single("analyze_embedding", "src/analyze_embedding.py"), requires=[PANEL_TRAIN_PATH, PANEL_TEST_PATH]),
        "set_embedding": Stage("set_embedding", _decision("set_embedding.py", decisions_embedding, "set_embedding"), human_decision=True),
        "train_embedding_ik": Stage("train_embedding_ik", _single("train_embedding_ik", "src/train_embedding_ik.py"), requires=[PANEL_TRAIN_PATH, PANEL_TEST_PATH]),
        "general_ledger": Stage("general_ledger", _single("general_ledger", "src/general_ledger.py")),
        "benford": Stage("benford", _single("benford", "src/models/_benford.py", ["--train-only"]), requires=[RAW_LEDGER_PATH]),
        "models": Stage("models", _models("train"), requires=[PANEL_TRAIN_PATH, PANEL_TEST_PATH, DICT_IQR_PATH, RULER_PATH]),
        "analyze_contamination": Stage("analyze_contamination", _analyze_contamination),
        "set_contamination": Stage("set_contamination", _decision("set_contamination.py", decisions_contamination, "set_contamination"), human_decision=True),
        "recalibrate": Stage("recalibrate", _models("recalibrate", contamination_only=True)),
        "score": Stage("score", _score, requires=[PANEL_SCORE_PATH, DICT_IQR_PATH, RULER_PATH, RAW_LEDGER_PATH]),
        "probability": Stage("probability", _single("probability", "src/probability.py")),
        "outcome_reader": Stage("outcome_reader", _single("outcome_reader", "src/outcome_reader.py")),
        # xlsx do relatorio do analyze_ia (roda fora do pipeline, pelo proxy): pulado se nao houver relatorio
        # posterior ao ultimo CSV do outcome_reader.
        "export_xlsx": Stage("export_xlsx", _single("export_xlsx", "src/export_xlsx.py", ["--skip-if-stale"])),
    }


def _latest_analysis_since(started_ts: float) -> Path | None:
    """JSON contamination_elbow_analysis_<ts>.json mais recente gravado a partir de `started_ts`."""
    candidates = [
        p for p in ANALYZE_DIR.glob("contamination_elbow_analysis_*.json")
        if p.is_file() and p.stat().st_mtime >= started_ts - 1.0
    ]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _resolve_metadata_path(text: str) -> Path:
    p = Path(text)
    if p.is_absolute():
        return p
    for base in (PROJ_DIR, SRC_DIR, Path.cwd()):
        if (base / p).exists():
            return base / p
    return PROJ_DIR / p


def _resolve_decisions_path(decisions: Path) -> Path:
    """Arquivo de decisao como informado; se relativo e ausente, procura pelo nome em ANALYZE_DIR."""
    if decisions.exists():
        return decisions
    if not decisions.is_absolute() and (ANALYZE_DIR / decisions.name).exists():
        return ANALYZE_DIR / decisions.name
    raise RuntimeError(f"arquivo de decisao nao encontrado: {decisions} (procurado tambem em {ANALYZE_DIR}).")


def _decision_analysis_file(decisions: Path) -> Path | None:
    """_metadata.analysis_file da decisao (os scripts set_* exigem que coincida com --analysis-file)."""
    try:
        with open(decisions, "r", encoding="utf-8-sig") as fp:
            doc = json.load(fp)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"arquivo de decisao ilegivel {decisions}: {exc}") from exc
    meta = doc.get("_metadata") if isinstance(doc, dict) else None
    raw = str((meta or {}).get("analysis_file") or "").strip()
    return _resolve_metadata_path(raw) if raw else None


def _check_decision_matches_generated_analysis(decisions: Path, generated: Path | None) -> None:
    """No `full`, a decisao de contamination precisa referir a analise gerada NESTA execucao."""
    if generated is None:
        raise RuntimeError(
            f"analyze_contamination rodou nesta execucao, mas nenhum contamination_elbow_analysis_*.json novo foi "
            f"encontrado em {ANALYZE_DIR}; nao e possivel validar {decisions}."
        )
    try:
        with open(decisions, "r", encoding="utf-8-sig") as fp:
            doc = json.load(fp)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"arquivo de decisao ilegivel {decisions}: {exc}") from exc
    meta = doc.get("_metadata") if isinstance(doc, dict) else None
    raw = str((meta or {}).get("analysis_file") or "").strip()
    referenced = _resolve_metadata_path(raw) if raw else None
    if referenced is None or referenced.resolve() != generated.resolve():
        raise RuntimeError(
            f"a decisao {decisions} refere _metadata.analysis_file={raw or '(vazio)'}, mas esta execucao gerou "
            f"{generated}. Preencha o template gerado agora (contamination_decisions_template_*.json em {ANALYZE_DIR}) "
            "e retome com `full --from set_contamination --decisions-contamination <arquivo.json>`."
        )


def check_contamination_decision_timing(stage_names: Sequence[str], cfg: RunConfig, decisions_contamination: Path | None) -> None:
    """Recusa na partida `--decisions-contamination` quando analyze_contamination roda no mesmo `full`.

    A decisao tem de citar (_metadata.analysis_file) a analise gerada NESTA execucao, que ainda nao existe
    quando o comando e digitado; antes o full treinava todos os modelos (horas) e so entao falhava em
    set_contamination. Com --score-only as duas etapas sao puladas e nao ha conflito.
    """
    if decisions_contamination is None or cfg.score_only:
        return
    if "analyze_contamination" in stage_names and "set_contamination" in stage_names:
        raise ValueError(
            "--decisions-contamination nao pode ser usado quando analyze_contamination roda na mesma execucao: "
            "a decisao precisa citar (_metadata.analysis_file) a analise gerada agora, que ainda nao existe. "
            "Rode o full sem --decisions-contamination (ele para antes de set_contamination) ou com "
            "`--to analyze_contamination`, preencha o template contamination_decisions_template_*.json gerado em "
            f"{ANALYZE_DIR} e retome com `full --from set_contamination --decisions-contamination <arquivo.json>`."
        )


def print_plan(stage_names: Sequence[str], stages: dict[str, Stage], cfg: RunConfig, models_spec: str | None) -> None:
    """Plano do `full`: etapas e, para as de modelos, as fases como run_models as monta (model_phases)."""

    def _phases(mode: str, *, contamination_only: bool = False) -> None:
        names = order_by_cost(resolve_models(models_spec, contamination_only=contamination_only))
        if not names:
            print(f"      nenhum modelo com contamination em --models {models_spec} (etapa pulada)")
            return
        for phase_names, workers, threads in model_phases(names, mode, cfg):
            if mode in EXCLUSIVE_PHASE_MODES and all(n in EXCLUSIVE_MODELS for n in phase_names):
                kind = f"exclusivos, um por vez com {threads} threads"
            else:
                kind = f"pool {workers} worker(s) x {threads} thread(s)"
            print(f"      {kind} [{MODEL_MODE_LABELS[mode]}]: {phase_names}")

    all_threads = min(cfg.workers * cfg.threads_per_worker, os.cpu_count() or PHYSICAL_CORES_DEFAULT)
    print("[run_pipeline] plano:")
    for n in stage_names:
        tag = " (decisao humana)" if stages[n].human_decision else ""
        skipped = (cfg.score_only and n in SCORE_ONLY_SKIPPED_STAGES) or (cfg.train_only and n in TRAIN_ONLY_SKIPPED_STAGES)
        if cfg.score_only and n in SCORE_ONLY_SKIPPED_STAGES:
            tag += " (pulada com --score-only)"
        if cfg.train_only and n in TRAIN_ONLY_SKIPPED_STAGES:
            tag += " (pulada com --train-only)"
        print(f"  - {n}{tag}")
        if skipped:
            continue
        if n == "models":
            _phases("train")
        elif n == "recalibrate":
            _phases("recalibrate", contamination_only=True)
        elif n == "score":
            _phases("score")
            print(f"      depois: benford_score (src/models/_benford.py --score-only, {all_threads} threads)")


def select_stages(start: str | None, stop: str | None) -> list[str]:
    i0 = STAGE_ORDER.index(start) if start else 0
    i1 = STAGE_ORDER.index(stop) if stop else len(STAGE_ORDER) - 1
    if i0 > i1:
        raise ValueError(f"--from {start} vem depois de --to {stop}")
    return STAGE_ORDER[i0 : i1 + 1]


def run_full(
    stage_names: Sequence[str],
    stages: dict[str, Stage],
    cfg: RunConfig,
    results: list[RunResult] | None = None,
) -> list[RunResult]:
    """Executa as etapas em ordem. `results` (opcional) acumula os resultados, preservando-os se uma
    etapa levantar excecao (o main grava summary.json mesmo assim)."""
    all_results: list[RunResult] = [] if results is None else results
    for name in stage_names:
        stage = stages[name]
        if cfg.score_only and name in SCORE_ONLY_SKIPPED_STAGES:
            msg = "pulado: --score-only (so inferencia; treino, analise, set e recalibrate ficam de fora)"
            print(f"[run_pipeline] AVISO: etapa {name} {msg}")
            now = datetime.now()
            all_results.append(RunResult(name, "", [], 0, now, now, cfg.run_dir / f"{name}.log", skipped=True, message=msg))
            continue
        if cfg.train_only and name in TRAIN_ONLY_SKIPPED_STAGES:
            msg = "pulado: --train-only (sem score; rode depois full --score-only ou --from score)"
            print(f"[run_pipeline] AVISO: etapa {name} {msg}")
            now = datetime.now()
            all_results.append(RunResult(name, "", [], 0, now, now, cfg.run_dir / f"{name}.log", skipped=True, message=msg))
            continue
        if stage.human_decision and cfg.dry_run:
            print(f"[run_pipeline] etapa {name}: decisao humana (executada so com --decisions-*)")
            continue
        missing = [p for p in stage.requires if not p.exists()] if not cfg.dry_run else []
        if missing:
            raise FileNotFoundError(f"etapa {name}: entradas ausentes {[str(p) for p in missing]}")
        print(f"[run_pipeline] ==== etapa {name} ====")
        results = stage.run(cfg)
        all_results.extend(results)
        if any(not r.ok for r in results) and not cfg.continue_on_error:
            print(f"[run_pipeline] etapa {name} falhou; interrompendo (use --continue-on-error para seguir).")
            break
    return all_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def write_summary(results: Sequence[RunResult], cfg: RunConfig, mode: str, error: str | None = None) -> Path:
    summary = {
        "mode": mode,
        "error": error,
        "run_dir": str(cfg.run_dir),
        "workers": cfg.workers,
        "threads_per_worker": cfg.threads_per_worker,
        "score_only": cfg.score_only,
        "train_only": cfg.train_only,
        "recalibrate": cfg.recalibrate,
        "results": [
            {
                "name": r.name,
                "script": r.script,
                "args": r.args,
                "returncode": r.returncode,
                "ok": r.ok,
                "skipped": r.skipped,
                "cancelled": r.cancelled,
                "message": r.message if (r.skipped or r.cancelled) else "",
                "seconds": round(r.seconds, 3),
                "started_at": r.started_at.isoformat(timespec="seconds"),
                "finished_at": r.finished_at.isoformat(timespec="seconds"),
                "log": str(r.log_path),
            }
            for r in results
        ],
    }
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.run_dir / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    return path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["models", "full", "plan"], help="models: modelos em paralelo; full: pipeline encadeado; plan: mostra o plano")
    parser.add_argument("--models", default=None, help="lista separada por virgula (default: todos; em recalibrate: os 12 que dependem de contamination)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true", help="models: so inferencia (artefatos existentes); full: so inferencia (features build_score, score, probability, outcome_reader)")
    mode.add_argument("--train-only", action="store_true", help="models: so treino, sem ler painel_score; full: ate recalibrate, pula score/probability/outcome_reader")
    mode.add_argument("--recalibrate", action="store_true", help="so no modo models: recalcula o limite dos 12 modelos com a contamination atual do config, sem retreino")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"processos simultaneos (default {DEFAULT_WORKERS})")
    parser.add_argument("--threads-per-worker", type=int, default=DEFAULT_THREADS_PER_WORKER, help=f"threads BLAS/joblib/torch por processo (default {DEFAULT_THREADS_PER_WORKER})")
    parser.add_argument("--from", dest="stage_from", choices=STAGE_ORDER, default=None)
    parser.add_argument("--to", dest="stage_to", choices=STAGE_ORDER, default=None)
    parser.add_argument("--decisions-embedding", type=Path, default=None, help="JSON de decisao para set_embedding.py")
    parser.add_argument("--decisions-contamination", type=Path, default=None, help="JSON de decisao para set_contamination.py")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="nao executa nada; mostra o plano")
    args = parser.parse_args(argv)
    if args.recalibrate and args.mode != "models":
        parser.error("--recalibrate so vale no modo models (no full, a etapa recalibrate ja roda; use --from recalibrate)")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = RunConfig(
        workers=max(1, args.workers),
        threads_per_worker=max(1, args.threads_per_worker),
        score_only=args.score_only,
        train_only=args.train_only,
        recalibrate=args.recalibrate,
        continue_on_error=args.continue_on_error,
        dry_run=args.dry_run or args.mode == "plan",
    )
    total_threads = cfg.workers * cfg.threads_per_worker
    cpu = os.cpu_count() or PHYSICAL_CORES_DEFAULT
    if total_threads > cpu:
        print(f"[run_pipeline] aviso: workers x threads = {total_threads} > cpu_count = {cpu} (oversubscription)")

    logger = get_general_logger(__file__)
    started = datetime.now()
    mode = args.mode
    results: list[RunResult] = []
    error: str | None = None
    try:
        if mode == "models":
            run_models(resolve_models(args.models, contamination_only=cfg.recalibrate), cfg, results=results)
        else:
            stages = build_stages(cfg, models_spec=args.models, decisions_embedding=args.decisions_embedding, decisions_contamination=args.decisions_contamination)
            names = select_stages(args.stage_from, args.stage_to)
            check_contamination_decision_timing(names, cfg, args.decisions_contamination)
            if mode == "plan":
                print_plan(names, stages, cfg, args.models)
                return 0
            run_full(names, stages, cfg, results=results)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"[run_pipeline] ERRO: {error}", file=sys.stderr)
    except BaseException as exc:  # KeyboardInterrupt/SystemExit: grava o resumo e propaga
        error = f"interrompido: {type(exc).__name__}"
        _finish(logger, results, cfg, mode, started, error)
        raise

    failed = _finish(logger, results, cfg, mode, started, error)
    if error is not None:
        return 2
    if failed:
        print(f"[run_pipeline] FALHAS: {failed}")
        return 1
    return 0


def _finish(logger, results: Sequence[RunResult], cfg: RunConfig, mode: str, started: datetime, error: str | None) -> list[str]:
    """summary.json + evento JSON no pipeline_log, em sucesso ou falha. Retorna os nomes com falha."""
    summary_path = write_summary(results, cfg, mode, error=error)
    failed = [r.name for r in results if not r.ok]
    prefix = f"erro: {error}; " if error is not None else ""
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"run_pipeline {mode}",
        start_time=started,
        end_time=datetime.now(),
        result=f"{prefix}ok={len(results) - len(failed)}; falhas={failed}; workers={cfg.workers}x{cfg.threads_per_worker}; summary={summary_path}",
    )
    print(f"[run_pipeline] resumo: {summary_path}")
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
