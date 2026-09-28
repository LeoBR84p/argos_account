"""Testes do orquestrador src/run_pipeline.py com scripts falsos (sem dados reais)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import run_pipeline as rp  # noqa: E402

FAKE_SCRIPT = """
import os, sys, time
print("n_jobs=" + os.environ.get("CONTABIL_N_JOBS", "?"))
print("omp=" + os.environ.get("OMP_NUM_THREADS", "?"))
print("args=" + " ".join(sys.argv[1:]))
rc = int(os.environ.get("FAKE_RC", "0"))
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
sys.exit(rc)
"""


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="run_pipeline_"))
        self.script = self.tmp / "fake_model.py"
        self.script.write_text(FAKE_SCRIPT, encoding="utf-8")
        self.rel = os.path.relpath(self.script, ROOT)
        self.cfg = rp.RunConfig(workers=2, threads_per_worker=2, run_dir=self.tmp / "run")

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)


class TestHelpers(_Base):
    def test_child_env_limits_threads(self) -> None:
        env = rp.child_env(3, {"EXTRA": "1"})
        for key in ("CONTABIL_N_JOBS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
            self.assertEqual(env[key], "3")
        self.assertEqual(env["CONTABIL_NONINTERACTIVE"], "1")
        self.assertEqual(env["EXTRA"], "1")

    def test_order_by_cost_puts_heaviest_first(self) -> None:
        ordered = rp.order_by_cost(["iqr", "lof", "tcnautoencoder", "mcd"])
        self.assertEqual(ordered[0], "tcnautoencoder")
        self.assertEqual(ordered[-1], "iqr")

    def test_resolve_models_unknown_raises(self) -> None:
        with self.assertRaises(ValueError):
            rp.resolve_models("lof,naoexiste")
        self.assertEqual(rp.resolve_models(None, contamination_only=True), rp.CONTAMINATION_MODELS)
        self.assertEqual(rp.resolve_models("iqr,lof,autoencoder,knn", contamination_only=True), ["lof", "knn"])
        self.assertEqual(len(rp.resolve_models(None)), 15)

    def test_select_stages(self) -> None:
        self.assertEqual(rp.select_stages("models", "analyze_contamination"), ["models", "analyze_contamination"])
        with self.assertRaises(ValueError):
            rp.select_stages("probability", "models")


class TestRunScript(_Base):
    def test_run_script_writes_log_and_passes_env(self) -> None:
        res = rp.run_script("fake", self.rel, ["--score-only"], 2, self.cfg)
        self.assertTrue(res.ok)
        text = res.log_path.read_text(encoding="utf-8")
        self.assertIn("n_jobs=2", text)
        self.assertIn("omp=2", text)
        self.assertIn("args=--score-only", text)

    def test_run_script_failure_captures_tail(self) -> None:
        self.cfg.extra_env = {"FAKE_RC": "3"}
        res = rp.run_script("fake", self.rel, [], 1, self.cfg)
        self.assertFalse(res.ok)
        self.assertEqual(res.returncode, 3)
        self.assertIn("n_jobs=1", res.message)

    def test_dry_run_does_not_execute(self) -> None:
        self.cfg.dry_run = True
        res = rp.run_script("fake", self.rel, [], 1, self.cfg)
        self.assertTrue(res.skipped)
        self.assertFalse(res.log_path.exists())


class TestRunModels(_Base):
    def _fake_models(self, names: list[str]) -> dict[str, tuple[str, float]]:
        return {n: (self.rel, float(i)) for i, n in enumerate(names)}

    def test_run_models_parallel_all_ok(self) -> None:
        names = ["a", "b", "c"]
        with patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)), patch.object(rp, "check_model_inputs", return_value=[]):
            self.cfg.score_only = True
            results = rp.run_models(names, self.cfg)
        self.assertEqual(sorted(r.name for r in results), names)
        self.assertTrue(all(r.ok for r in results))
        for r in results:
            self.assertIn("args=--score-only", r.log_path.read_text(encoding="utf-8"))
        summary = rp.write_summary(results, self.cfg, "models")
        payload = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["results"]), 3)

    def test_run_models_reports_failure(self) -> None:
        names = ["a", "b"]
        self.cfg.extra_env = {"FAKE_RC": "1"}
        with patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(names, self.cfg)
        self.assertTrue(any(not r.ok for r in results))

    def test_check_model_inputs_reports_missing(self) -> None:
        with patch.object(rp, "PANEL_SCORE_PATH", self.tmp / "nao_existe.parquet"), patch.object(rp, "DICT_IQR_PATH", self.tmp / "x.json"), patch.object(rp, "PANEL_TRAIN_PATH", self.tmp / "t.parquet"):
            problems = rp.check_model_inputs(["mcd"])
        self.assertEqual(len(problems), 3)


class TestRunFull(_Base):
    def test_run_full_stops_on_failure_and_human_decision(self) -> None:
        calls: list[str] = []

        def _ok(name: str):
            def _run(cfg):
                calls.append(name)
                return [rp.RunResult(name, "x", [], 0, rp.datetime.now(), rp.datetime.now(), self.tmp / f"{name}.log")]

            return _run

        def _fail(cfg):
            calls.append("fail")
            return [rp.RunResult("fail", "x", [], 1, rp.datetime.now(), rp.datetime.now(), self.tmp / "fail.log")]

        stages = {
            "s1": rp.Stage("s1", _ok("s1")),
            "s2": rp.Stage("s2", _fail),
            "s3": rp.Stage("s3", _ok("s3")),
        }
        results = rp.run_full(["s1", "s2", "s3"], stages, self.cfg)
        self.assertEqual(calls, ["s1", "fail"])
        self.assertEqual(len(results), 2)

        self.cfg.continue_on_error = True
        calls.clear()
        rp.run_full(["s1", "s2", "s3"], stages, self.cfg)
        self.assertEqual(calls, ["s1", "fail", "s3"])

    def test_decision_stage_requires_file(self) -> None:
        stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=None, decisions_contamination=None)
        with self.assertRaises(RuntimeError):
            stages["set_embedding"].run(self.cfg)

    def test_decision_stage_passes_analysis_file_and_finds_bare_name(self) -> None:
        """set_embedding exige --analysis-file: vem de _metadata.analysis_file; nome sem pasta e achado em ANALYZE_DIR."""
        analyze = self.tmp / "analyze"
        analyze.mkdir()
        analysis = analyze / "embedding_size_analysis_1.json"
        analysis.write_text("{}", encoding="utf-8")
        decisions = analyze / "embedding_decisions_template_1.json"
        decisions.write_text(json.dumps({"_metadata": {"analysis_file": str(analysis)}}), encoding="utf-8")
        captured: list[list[str]] = []

        def _fake_single(name, script, extra=None):
            captured.append(list(extra or []))
            return lambda c: []

        with patch.object(rp, "ANALYZE_DIR", analyze), patch.object(rp, "_single", side_effect=_fake_single):
            stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=Path(decisions.name), decisions_contamination=None)
            stages["set_embedding"].run(self.cfg)
        args = captured[-1]
        self.assertEqual(args[args.index("--analysis-file") + 1], str(analysis))
        self.assertEqual(args[args.index("--decisions-file") + 1], str(decisions))
        with patch.object(rp, "ANALYZE_DIR", analyze):
            stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=Path("inexistente.json"), decisions_contamination=None)
            with self.assertRaisesRegex(RuntimeError, "nao encontrado"):
                stages["set_embedding"].run(self.cfg)

    def test_plan_mode_returns_zero(self) -> None:
        with patch.object(rp, "get_general_logger"):
            rc = rp.main(["plan", "--from", "models", "--to", "probability"])
        self.assertEqual(rc, 0)


class TestRodada4(_Base):
    def _fake_models(self, names: list[str]) -> dict[str, tuple[str, float]]:
        return {n: (self.rel, float(10 - i)) for i, n in enumerate(names)}

    def test_cancelled_models_are_reported_instead_of_raising(self) -> None:
        """Antes: CancelledError escapava de run_models/main e nenhum summary.json era gravado."""
        names = ["a", "b", "c", "d"]
        self.cfg.workers = 1
        self.cfg.extra_env = {"FAKE_RC": "3"}
        with patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(names, self.cfg)
        self.assertEqual(sorted(r.name for r in results), names)
        cancelled = [r for r in results if r.cancelled]
        self.assertTrue(cancelled)
        self.assertTrue(all(not r.ok for r in cancelled))

    def test_exclusive_models_run_after_pool_with_all_threads(self) -> None:
        """LOF/kNN (EXCLUSIVE_MODELS) rodam depois do pool, um por vez, com workers x threads threads."""
        names = ["a", "b", "lof", "knn"]
        with patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(names, self.cfg, mode="score")
        by_name = {r.name: r for r in results}
        self.assertTrue(all(r.ok for r in results))
        pool_end = max(by_name[n].finished_at for n in ("a", "b"))
        for n in ("lof", "knn"):
            self.assertGreaterEqual(by_name[n].started_at, pool_end)
            self.assertIn("n_jobs=4", by_name[n].log_path.read_text(encoding="utf-8"))
        self.assertIn("n_jobs=2", by_name["a"].log_path.read_text(encoding="utf-8"))
        exclusive = sorted((by_name["lof"], by_name["knn"]), key=lambda r: r.started_at)
        self.assertGreaterEqual(exclusive[1].started_at, exclusive[0].finished_at)

    def test_pool_failure_cancels_exclusive_models(self) -> None:
        names = ["a", "lof"]
        self.cfg.extra_env = {"FAKE_RC": "3"}
        with patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(names, self.cfg, mode="score")
        by_name = {r.name: r for r in results}
        self.assertFalse(by_name["a"].ok)
        self.assertTrue(by_name["lof"].cancelled)

    def test_recalibrate_keeps_single_pool(self) -> None:
        names = ["a", "lof"]
        with patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(names, self.cfg, mode="recalibrate")
        for r in results:
            self.assertIn("n_jobs=1", r.log_path.read_text(encoding="utf-8"))

    def test_main_models_writes_summary_with_cancelled(self) -> None:
        names = ["a", "b", "c"]
        with (
            patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)),
            patch.object(rp, "check_model_inputs", return_value=[]),
            patch.object(rp, "LOG_DIR", self.tmp / "log"),
            patch.dict(os.environ, {"FAKE_RC": "3"}),
            patch.object(rp, "log_execution_event") as log_mock,
        ):
            rc = rp.main(["models", "--models", "a,b,c", "--workers", "1"])
        self.assertEqual(rc, 1)
        summaries = list((self.tmp / "log").rglob("summary.json"))
        self.assertEqual(len(summaries), 1)
        payload = json.loads(summaries[0].read_text(encoding="utf-8"))
        self.assertEqual(len(payload["results"]), 3)
        log_mock.assert_called_once()

    def _stages_with_error(self, calls: list[str]) -> dict[str, rp.Stage]:
        def ok_stage(cfg):
            calls.append("ok")
            now = rp.datetime.now()
            return [rp.RunResult("x", "x", [], 0, now, now, self.tmp / "x.log")]

        def human(cfg):
            raise RuntimeError("Etapa 'set_embedding' exige decisao humana")

        stages = {n: rp.Stage(n, ok_stage) for n in rp.STAGE_ORDER}
        stages["set_embedding"] = rp.Stage("set_embedding", human, human_decision=True)
        return stages

    def test_full_writes_summary_and_event_on_error(self) -> None:
        calls: list[str] = []
        with (
            patch.object(rp, "build_stages", return_value=self._stages_with_error(calls)),
            patch.object(rp, "LOG_DIR", self.tmp / "log"),
            patch.object(rp, "log_execution_event") as log_mock,
        ):
            rc = rp.main(["full"])
        self.assertEqual(rc, 2)
        self.assertEqual(len(calls), 3)
        summaries = list((self.tmp / "log").rglob("summary.json"))
        self.assertEqual(len(summaries), 1)
        payload = json.loads(summaries[0].read_text(encoding="utf-8"))
        self.assertIn("exige decisao humana", payload["error"])
        self.assertEqual(len(payload["results"]), 3)
        self.assertIn("erro: RuntimeError", log_mock.call_args.kwargs["result"])

    def test_full_score_only_skips_training_analysis_set_and_recalibrate(self) -> None:
        calls: list[str] = []

        def rec(name):
            def _run(cfg):
                calls.append(name)
                now = rp.datetime.now()
                return [rp.RunResult(name, "x", [], 0, now, now, self.tmp / f"{name}.log")]

            return _run

        stages = {n: rp.Stage(n, rec(n)) for n in rp.STAGE_ORDER}
        self.cfg.score_only = True
        results = rp.run_full(rp.STAGE_ORDER, stages, self.cfg)
        self.assertEqual(calls, ["ingestion", "features", "general_ledger", "score", "probability", "outcome_reader", "export_xlsx"])
        skipped = [r.name for r in results if r.skipped]
        self.assertEqual(skipped, list(rp.SCORE_ONLY_SKIPPED_STAGES))
        self.assertTrue(all(r.ok for r in results))

    def test_set_contamination_requires_analysis_generated_in_this_run(self) -> None:
        analyze = self.tmp / "analyze"
        analyze.mkdir()
        generated = analyze / "contamination_elbow_analysis_20260923_120000.json"
        generated.write_text("{}", encoding="utf-8")
        old = analyze / "contamination_elbow_analysis_20260101_000000.json"
        old.write_text("{}", encoding="utf-8")
        decisions = self.tmp / "dec.json"
        decisions.write_text(json.dumps({"_metadata": {"analysis_file": str(old)}}), encoding="utf-8")
        with self.assertRaises(RuntimeError) as ctx:
            rp._check_decision_matches_generated_analysis(decisions, generated)
        self.assertIn("--from set_contamination", str(ctx.exception))
        with self.assertRaises(RuntimeError):
            rp._check_decision_matches_generated_analysis(decisions, None)
        decisions.write_text(json.dumps({"_metadata": {"analysis_file": str(generated)}}), encoding="utf-8")
        rp._check_decision_matches_generated_analysis(decisions, generated)

        # Integrado ao estagio: com a analise desta execucao registrada, a decisao antiga e barrada.
        decisions.write_text(json.dumps({"_metadata": {"analysis_file": str(old)}}), encoding="utf-8")
        stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=None, decisions_contamination=decisions)
        self.cfg.generated["contamination_analysis"] = generated
        with patch.object(rp, "run_script") as run_mock:
            with self.assertRaises(RuntimeError):
                stages["set_contamination"].run(self.cfg)
        run_mock.assert_not_called()

    def test_latest_analysis_since_picks_new_file(self) -> None:
        analyze = self.tmp / "analyze"
        analyze.mkdir()
        old = analyze / "contamination_elbow_analysis_old.json"
        old.write_text("{}", encoding="utf-8")
        os.utime(old, (1_000_000, 1_000_000))
        new = analyze / "contamination_elbow_analysis_new.json"
        new.write_text("{}", encoding="utf-8")
        with patch.object(rp, "ANALYZE_DIR", analyze):
            self.assertEqual(rp._latest_analysis_since(new.stat().st_mtime - 0.5), new)
            self.assertIsNone(rp._latest_analysis_since(new.stat().st_mtime + 10))

    def test_embedding_stages_require_train_and_test_panels(self) -> None:
        stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=None, decisions_contamination=None)
        for name in ("train_embedding_ik", "analyze_embedding"):
            self.assertIn(rp.PANEL_TRAIN_PATH, stages[name].requires)
            self.assertIn(rp.PANEL_TEST_PATH, stages[name].requires)

    def test_docstring_examples_parse(self) -> None:
        parsed = 0
        for line in (rp.__doc__ or "").splitlines():
            line = line.strip()
            if not line.startswith("python src/run_pipeline.py"):
                continue
            argv = line.split("#")[0].split()[2:]
            self.assertIn(rp.parse_args(argv).mode, {"models", "full", "plan"})  # SystemExit se o exemplo estiver errado
            parsed += 1
        self.assertGreaterEqual(parsed, 8)



class TestTrainOnly(_Base):
    """--train-only: treino apartado do score; nenhuma etapa exige painel_score e os filhos recebem --train-only."""

    def _fake_models(self, names: list[str]) -> dict[str, tuple[str, float]]:
        return {n: (self.rel, float(i)) for i, n in enumerate(names)}

    def test_parse_args_train_only_is_exclusive_with_score_only(self) -> None:
        self.assertTrue(rp.parse_args(["models", "--train-only"]).train_only)
        self.assertFalse(rp.parse_args(["models"]).train_only)
        self.assertTrue(rp.parse_args(["models", "--recalibrate"]).recalibrate)
        for argv in (
            ["models", "--train-only", "--score-only"],
            ["models", "--recalibrate", "--score-only"],
            ["models", "--recalibrate", "--train-only"],
            ["full", "--recalibrate"],
        ):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                rp.parse_args(argv)

    def test_models_mode_recalibrate_runs_contamination_models_cheaply(self) -> None:
        """models --recalibrate: so os 12 com contamination, --recalibrate, workers x threads processos de 1 thread."""
        names = list(rp.CONTAMINATION_MODELS)
        fake = {n: (self.rel, float(i)) for i, n in enumerate([*names, "iqr", "autoencoder"])}
        with (
            patch.object(rp, "MODEL_SCRIPTS", fake),
            patch.object(rp, "LOG_DIR", self.tmp / "log"),
            patch.object(rp, "log_execution_event"),
        ):
            rc = rp.main(["models", "--recalibrate", "--workers", "2", "--threads-per-worker", "2"])
        self.assertEqual(rc, 0)
        payload = json.loads(next((self.tmp / "log").rglob("summary.json")).read_text(encoding="utf-8"))
        self.assertTrue(payload["recalibrate"])
        self.assertEqual(sorted(r["name"] for r in payload["results"]), sorted(names))
        self.assertTrue(all(r["args"] == ["--recalibrate"] for r in payload["results"]))
        for r in payload["results"]:
            self.assertIn("n_jobs=1", Path(r["log"]).read_text(encoding="utf-8"))
        self.assertEqual(rp.check_model_inputs(names, "recalibrate"), [])

    def test_run_models_passes_train_only_to_children(self) -> None:
        names = ["a", "b"]
        self.cfg.train_only = True
        with patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)), patch.object(rp, "check_model_inputs", return_value=[]) as check_mock:
            results = rp.run_models(names, self.cfg)
        self.assertTrue(all(r.ok for r in results))
        for r in results:
            self.assertEqual(r.args, ["--train-only"])
            self.assertIn("args=--train-only", r.log_path.read_text(encoding="utf-8"))
        self.assertEqual(check_mock.call_args.args[1:], ("train",))

    def test_check_model_inputs_requires_score_panel_only_with_score(self) -> None:
        score = self.tmp / "painel_score.parquet"
        present = self.tmp / "presente.json"
        present.write_text("{}", encoding="utf-8")
        with (
            patch.object(rp, "PANEL_SCORE_PATH", score),
            patch.object(rp, "DICT_IQR_PATH", present),
            patch.object(rp, "PANEL_TRAIN_PATH", present),
            patch.object(rp, "DICT_ACCOUNT_IK_PATH", present),
            patch.object(rp, "DICT_UNIT_IK_PATH", present),
        ):
            self.assertEqual(rp.check_model_inputs(["mcd", "lof", "iqr"], "train"), [])
            self.assertEqual(rp.check_model_inputs(["iqr"], "train"), [])
            for mode in ("default", "score"):
                problems = rp.check_model_inputs(["mcd"], mode)
                self.assertEqual(len(problems), 1)
                self.assertIn(str(score), problems[0])
        with patch.object(rp, "DICT_IQR_PATH", self.tmp / "x.json"), patch.object(rp, "PANEL_TRAIN_PATH", self.tmp / "t.parquet"):
            self.assertEqual(len(rp.check_model_inputs(["mcd"], "train")), 2)
            self.assertEqual(rp.check_model_inputs(["iqr"], "train"), [])
        with self.assertRaises(ValueError):
            rp.check_model_inputs(["mcd"], "rescore")

    def test_stages_require_score_panel_only_when_scoring(self) -> None:
        for train_only in (False, True):
            self.cfg.train_only = train_only
            stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=None, decisions_contamination=None)
            # so a etapa score exige painel_score; treino, analise e recalibrate nao, em qualquer modo
            for name, stage in stages.items():
                if name != "score":
                    self.assertNotIn(rp.PANEL_SCORE_PATH, stage.requires, name)
            self.assertIn(rp.PANEL_SCORE_PATH, stages["score"].requires)
            self.assertIn(rp.RAW_LEDGER_PATH, stages["score"].requires)  # benford --score-only le o razao bruto
            self.assertEqual(stages["models"].requires, [rp.PANEL_TRAIN_PATH, rp.PANEL_TEST_PATH, rp.DICT_IQR_PATH, rp.RULER_PATH])
            # analyze_contamination e recalibrate leem so os artefatos dos modelos (nenhum painel)
            self.assertEqual(stages["analyze_contamination"].requires, [])
            self.assertEqual(stages["recalibrate"].requires, [])

    def test_stage_order_follows_train_analyze_recalibrate_score_flow(self) -> None:
        order = rp.STAGE_ORDER
        self.assertNotIn("models_rescore", order)
        expected = ["benford", "models", "analyze_contamination", "set_contamination", "recalibrate", "score", "probability", "outcome_reader", "export_xlsx"]
        self.assertEqual(order[order.index("benford"):], expected)
        self.assertLess(order.index("general_ledger"), order.index("benford"))
        self.assertLess(order.index("train_embedding_ik"), order.index("models"))

    def test_full_stages_pass_mode_flags_to_children(self) -> None:
        """full: benford/models treinam (--train-only), recalibrate so os 12 com --recalibrate, score --score-only + benford."""
        now = rp.datetime.now()
        for score_only, train_only in ((False, False), (True, False), (False, True)):
            self.cfg.score_only, self.cfg.train_only = score_only, train_only
            stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=None, decisions_contamination=None)
            with patch.object(rp, "run_script", return_value=rp.RunResult("benford", "x", [], 0, now, now, self.tmp / "b.log")) as run_mock:
                stages["benford"].run(self.cfg)
            self.assertEqual(run_mock.call_args.args[:3], ("benford", "src/models/_benford.py", ["--train-only"]))

        self.cfg.score_only = self.cfg.train_only = False
        calls: list[tuple[str, list[str], int]] = []

        def _fake_run_script(name, script, args, threads, cfg):
            calls.append((name, list(args), threads))
            return rp.RunResult(name, script, list(args), 0, now, now, self.tmp / f"{name}.log")

        stages = rp.build_stages(self.cfg, models_spec=None, decisions_embedding=None, decisions_contamination=None)
        with patch.object(rp, "run_script", side_effect=_fake_run_script), patch.object(rp, "check_model_inputs", return_value=[]) as check_mock:
            stages["models"].run(self.cfg)
            self.assertEqual(check_mock.call_args.args[1], "train")
            models_calls, calls[:] = list(calls), []
            stages["recalibrate"].run(self.cfg)
            recal_calls, calls[:] = list(calls), []
            stages["score"].run(self.cfg)
            score_calls = list(calls)
        self.assertEqual(sorted(n for n, _, _ in models_calls), sorted(rp.MODEL_SCRIPTS))
        self.assertTrue(all(a == ["--train-only"] for _, a, _ in models_calls))
        self.assertEqual(sorted(n for n, _, _ in recal_calls), sorted(rp.CONTAMINATION_MODELS))
        self.assertTrue(all(a == ["--recalibrate"] and t == 1 for _, a, t in recal_calls))
        self.assertEqual(sorted(n for n, _, _ in score_calls), sorted([*rp.MODEL_SCRIPTS, "benford_score"]))
        self.assertTrue(all(a == ["--score-only"] for _, a, _ in score_calls))
        self.assertEqual(score_calls[-1][0], "benford_score")

    def test_recalibrate_stage_skips_when_models_spec_has_no_contamination_model(self) -> None:
        stages = rp.build_stages(self.cfg, models_spec="iqr,autoencoder", decisions_embedding=None, decisions_contamination=None)
        with patch.object(rp, "run_script") as run_mock:
            results = stages["recalibrate"].run(self.cfg)
        run_mock.assert_not_called()
        self.assertTrue(results[0].skipped and results[0].ok)

    def test_score_stage_stops_before_benford_when_a_model_fails(self) -> None:
        now = rp.datetime.now()

        def _fake_run_script(name, script, args, threads, cfg):
            return rp.RunResult(name, script, list(args), 1 if name == "mcd" else 0, now, now, self.tmp / f"{name}.log")

        stages = rp.build_stages(self.cfg, models_spec="mcd", decisions_embedding=None, decisions_contamination=None)
        with patch.object(rp, "run_script", side_effect=_fake_run_script), patch.object(rp, "check_model_inputs", return_value=[]):
            results = stages["score"].run(self.cfg)
            self.assertEqual([r.name for r in results], ["mcd"])
            self.cfg.continue_on_error = True
            results = stages["score"].run(self.cfg)
        self.assertEqual([r.name for r in results], ["mcd", "benford_score"])

    def test_full_train_only_runs_until_recalibrate_and_skips_score(self) -> None:
        calls: list[str] = []

        def rec(name):
            def _run(cfg):
                calls.append(name)
                now = rp.datetime.now()
                return [rp.RunResult(name, "x", [], 0, now, now, self.tmp / f"{name}.log")]

            return _run

        stages = {n: rp.Stage(n, rec(n), requires=[self.tmp / "painel_score_ausente.parquet"] if n in {"score", "probability"} else []) for n in rp.STAGE_ORDER}
        self.cfg.train_only = True
        names = ["benford", "models", "analyze_contamination", "set_contamination", "recalibrate", "score", "probability", "outcome_reader"]
        results = rp.run_full(names, stages, self.cfg)
        self.assertEqual(calls, ["benford", "models", "analyze_contamination", "set_contamination", "recalibrate"])
        self.assertEqual([r.name for r in results if r.skipped], ["score", "probability", "outcome_reader"])
        self.assertTrue(all(r.ok for r in results))

    def test_main_models_train_only_records_mode_in_summary(self) -> None:
        names = ["a", "b"]
        with (
            patch.object(rp, "MODEL_SCRIPTS", self._fake_models(names)),
            patch.object(rp, "check_model_inputs", return_value=[]),
            patch.object(rp, "LOG_DIR", self.tmp / "log"),
            patch.object(rp, "log_execution_event"),
        ):
            rc = rp.main(["models", "--models", "a,b", "--train-only", "--workers", "1"])
        self.assertEqual(rc, 0)
        payload = json.loads(next((self.tmp / "log").rglob("summary.json")).read_text(encoding="utf-8"))
        self.assertTrue(payload["train_only"])
        self.assertFalse(payload["score_only"])
        self.assertTrue(all(r["args"] == ["--train-only"] for r in payload["results"]))


class TestRodada6(_Base):
    """Itens 23 (cancelamento), 24 (decisao de contamination na partida), 25 (agendamento) e 40 (plan)."""

    def _script(self, name: str, body: str) -> str:
        path = self.tmp / f"{name}.py"
        path.write_text(body, encoding="utf-8")
        return os.path.relpath(path, ROOT)

    def _cancel_scenario(self) -> dict[str, tuple[str, float]]:
        return {
            "longo": (self._script("longo", "import time; time.sleep(30)"), 10.0),
            "falha": (self._script("falha", "import sys; sys.exit(3)"), 5.0),
            "depois": (self._script("depois", "print('rodou')"), 1.0),
        }

    def test_failure_cancels_unstarted_and_terminates_running_children(self) -> None:
        """sim_cancel.py: a thread livre ainda iniciava o proximo modelo e o orquestrador esperava o irmao longo."""
        import time

        with patch.object(rp, "MODEL_SCRIPTS", self._cancel_scenario()), patch.object(rp, "check_model_inputs", return_value=[]):
            t0 = time.perf_counter()
            results = rp.run_models(["longo", "falha", "depois"], self.cfg, mode="score")
            elapsed = time.perf_counter() - t0
        by_name = {r.name: r for r in results}
        self.assertLess(elapsed, 15.0)  # antes: esperava os 30 s do "longo"
        self.assertEqual(by_name["falha"].returncode, 3)
        self.assertFalse(by_name["falha"].cancelled)
        self.assertTrue(by_name["depois"].cancelled)
        self.assertFalse((self.cfg.run_dir / "depois.log").exists())  # nunca iniciou
        self.assertTrue(by_name["longo"].cancelled)
        self.assertIn("interrompido", by_name["longo"].message)
        self.assertIn("interrompido pelo orquestrador", by_name["longo"].log_path.read_text(encoding="utf-8"))
        self.assertIsNone(self.cfg.cancel_event)

    def test_continue_on_error_neither_cancels_nor_terminates(self) -> None:
        scripts = self._cancel_scenario()
        scripts["longo"] = (self._script("longo2", "import time; time.sleep(1.5)"), 10.0)
        self.cfg.continue_on_error = True
        with patch.object(rp, "MODEL_SCRIPTS", scripts), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(["longo", "falha", "depois"], self.cfg, mode="score")
        by_name = {r.name: r for r in results}
        self.assertTrue(by_name["longo"].ok and by_name["depois"].ok)
        self.assertFalse(by_name["falha"].ok)
        self.assertFalse(any(r.cancelled for r in results))

    def test_task_checks_cancel_event_before_starting(self) -> None:
        """Com o evento acionado, a tarefa que a thread livre pega devolve _cancelled_result sem chamar run_script."""
        calls: list[str] = []
        now = rp.datetime.now()

        def _fake(name, script, args, threads, cfg):
            calls.append(name)
            return rp.RunResult(name, script, list(args), 1 if name == "a" else 0, now, now, self.tmp / f"{name}.log")

        self.cfg.workers = 1
        with patch.object(rp, "MODEL_SCRIPTS", {"a": ("x", 3.0), "b": ("y", 2.0), "c": ("z", 1.0)}), patch.object(rp, "run_script", side_effect=_fake), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(["a", "b", "c"], self.cfg, mode="train")
        self.assertEqual(calls, ["a"])
        self.assertEqual(sorted(r.name for r in results if r.cancelled), ["b", "c"])

    def test_model_phases_by_mode(self) -> None:
        """sim_schedule.py: no treino LOF/kNN entram no pool (terminam antes do TCN); com score seguem exclusivos."""
        ordered = rp.order_by_cost(list(rp.MODEL_SCRIPTS))
        train = rp.model_phases(ordered, "train", self.cfg)
        self.assertEqual(train, [(ordered, 2, 2)])
        for mode in ("default", "score"):
            phases = rp.model_phases(ordered, mode, self.cfg)
            self.assertEqual(len(phases), 2)
            self.assertNotIn("lof", phases[0][0])
            self.assertEqual((phases[0][1], phases[0][2]), (2, 2))
            self.assertEqual(phases[1], (["lof", "knn"], 1, 4))
        recal = rp.model_phases(rp.order_by_cost(rp.CONTAMINATION_MODELS), "recalibrate", self.cfg)
        self.assertEqual([(w, t) for _, w, t in recal], [(4, 1)])
        self.assertEqual(rp.model_phases(["lof"], "score", self.cfg), [(["lof"], 1, 4)])

    def test_train_mode_runs_lof_in_pool_with_pool_threads(self) -> None:
        names = ["a", "lof", "knn"]
        models = {n: (self.rel, float(10 - i)) for i, n in enumerate(names)}
        with patch.object(rp, "MODEL_SCRIPTS", models), patch.object(rp, "check_model_inputs", return_value=[]):
            results = rp.run_models(names, self.cfg, mode="train")
        for r in results:
            self.assertIn("n_jobs=2", r.log_path.read_text(encoding="utf-8"))

    def test_simulated_train_makespan_is_tcn_bound(self) -> None:
        """Agenda simulada (custos de MODEL_SCRIPTS): LOF/kNN terminam no outro worker antes do TCN."""
        import threading
        import time

        events: dict[str, tuple[float, float]] = {}
        lock = threading.Lock()
        scale = 0.0005
        t0 = time.perf_counter()

        def _fake(name, script, args, threads, cfg):
            s = time.perf_counter() - t0
            time.sleep(rp.MODEL_SCRIPTS[name][1] * scale)
            with lock:
                events[name] = (s / scale, (time.perf_counter() - t0) / scale)
            now = rp.datetime.now()
            return rp.RunResult(name, script, list(args), 0, now, now, self.tmp / f"{name}.log")

        with patch.object(rp, "run_script", side_effect=_fake), patch.object(rp, "check_model_inputs", return_value=[]):
            rp.run_models(list(rp.MODEL_SCRIPTS), self.cfg, mode="train")
        tcn_end = events["tcnautoencoder"][1]
        self.assertLess(max(events["lof"][1], events["knn"][1]), tcn_end)
        self.assertLess(max(e for _, e in events.values()), tcn_end + 50)  # antes: TCN + lof + knn (~ +71)

    def test_full_rejects_decisions_contamination_with_analysis_in_same_run(self) -> None:
        """decision_full.py: Y.json so pode citar analise antiga; antes falhava so em set_contamination, apos o treino."""
        with (
            patch.object(rp, "run_script") as run_mock,
            patch.object(rp, "LOG_DIR", self.tmp / "log"),
            patch.object(rp, "log_execution_event"),
            patch.object(rp, "get_general_logger"),
        ):
            rc = rp.main(["full", "--decisions-contamination", "Y.json"])
            rc_plan = rp.main(["plan", "--from", "models", "--decisions-contamination", "Y.json"])
        self.assertEqual((rc, rc_plan), (2, 2))
        run_mock.assert_not_called()
        payload = json.loads(sorted((self.tmp / "log").rglob("summary.json"))[0].read_text(encoding="utf-8"))
        self.assertIn("--from set_contamination", payload["error"])
        self.assertEqual(payload["results"], [])

    def test_decision_timing_allows_resume_and_score_only(self) -> None:
        y = Path("Y.json")
        check = rp.check_contamination_decision_timing
        check(rp.select_stages("set_contamination", None), self.cfg, y)
        check(rp.select_stages(None, "analyze_contamination"), self.cfg, y)
        check(rp.STAGE_ORDER, self.cfg, None)
        self.cfg.score_only = True
        check(rp.STAGE_ORDER, self.cfg, y)
        self.cfg.score_only = False
        with self.assertRaisesRegex(ValueError, "mesma execucao"):
            check(rp.select_stages("models", "recalibrate"), self.cfg, y)

    def test_docstring_has_no_same_run_contamination_decision_example(self) -> None:
        for line in (rp.__doc__ or "").splitlines():
            line = line.strip()
            if line.startswith("python src/run_pipeline.py full") and "--decisions-contamination" in line:
                self.assertIn("--from set_contamination", line)

    def test_plan_shows_phases_per_mode_and_benford_score(self) -> None:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf), patch.object(rp, "get_general_logger"):
            self.assertEqual(rp.main(["plan", "--from", "models", "--workers", "2", "--threads-per-worker", "2"]), 0)
        out = buf.getvalue()
        lines = out.splitlines()
        models_line = lines[lines.index("  - models") + 1]
        self.assertIn("train-only", models_line)
        self.assertIn("'lof'", models_line)  # treino: lof/knn no pool
        score_block = "\n".join(lines[lines.index("  - score") + 1 : lines.index("  - probability")])
        self.assertIn("exclusivos, um por vez com 4 threads [score-only]: ['lof', 'knn']", score_block)
        self.assertIn("benford_score", score_block)
        self.assertIn("pool 4 worker(s) x 1 thread(s) [recalibrate]", out)

        buf = io.StringIO()
        with redirect_stdout(buf), patch.object(rp, "get_general_logger"):
            rp.main(["plan", "--train-only"])
        self.assertNotIn("benford_score", buf.getvalue())
        self.assertIn("score (pulada com --train-only)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
