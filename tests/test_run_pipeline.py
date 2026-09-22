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
        self.assertEqual(rp.resolve_models(None, rescore=True), rp.CONTAMINATION_MODELS)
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
            problems = rp.check_model_inputs(["mcd"], score_only=False)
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

    def test_plan_mode_returns_zero(self) -> None:
        with patch.object(rp, "get_general_logger"):
            rc = rp.main(["plan", "--from", "models", "--to", "probability"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
