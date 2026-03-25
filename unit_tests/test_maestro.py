from __future__ import annotations

from contextlib import contextmanager
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import maestro


@contextmanager
def _temporary_attr(target: object, attr_name: str, replacement: object):
    original = getattr(target, attr_name)
    setattr(target, attr_name, replacement)
    try:
        yield
    finally:
        setattr(target, attr_name, original)


class _DummyProc:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class TestMaestro(unittest.TestCase):
    def test_main_runs_pipeline_in_expected_phase_order(self):
        called_scripts: list[tuple[str, str]] = []

        def fake_run_script(step_name: str, script_rel_path: str) -> None:
            called_scripts.append((step_name, script_rel_path))

        def fake_log_execution_event(*args, **kwargs) -> None:
            return None

        with _temporary_attr(maestro, "_run_script", fake_run_script), _temporary_attr(
            maestro, "log_execution_event", fake_log_execution_event
        ):
            maestro.main()

        self.assertGreaterEqual(len(called_scripts), 4)
        self.assertEqual(called_scripts[0], ("features", "src/features.py"))
        self.assertEqual(called_scripts[1], ("embedding_ik", "src/train_embedding_ik.py"))

        called_step_names = [step_name for step_name, _ in called_scripts]
        expected_prob_models = [name for name, _ in maestro.PROBABILISTIC_MODEL_QUEUE]
        for model_name in expected_prob_models:
            self.assertIn(model_name, called_step_names)

        self.assertIn("autoencoder", called_step_names)
        self.assertIn("tcnautoencoder", called_step_names)
        self.assertGreater(called_step_names.index("tcnautoencoder"), called_step_names.index("autoencoder"))

    def test_run_probabilistic_queue_executes_all_models(self):
        called_models: list[str] = []

        def fake_run_script(step_name: str, script_rel_path: str) -> None:
            called_models.append(step_name)

        with _temporary_attr(maestro, "_run_script", fake_run_script):
            maestro._run_probabilistic_queue(max_parallel=3)

        expected = [name for name, _ in maestro.PROBABILISTIC_MODEL_QUEUE]
        self.assertCountEqual(called_models, expected)
        self.assertEqual(len(called_models), len(expected))

    def test_run_probabilistic_queue_wraps_model_failure(self):
        def fake_run_script(step_name: str, script_rel_path: str) -> None:
            if step_name == "gmm":
                raise RuntimeError("boom")

        with _temporary_attr(maestro, "_run_script", fake_run_script):
            with self.assertRaises(RuntimeError) as ctx:
                maestro._run_probabilistic_queue(max_parallel=3)

        self.assertIn("gmm", str(ctx.exception))

    def test_run_script_raises_with_tail_when_subprocess_fails(self):
        failing = _DummyProc(returncode=1, stdout="line1\nline2", stderr="line3")

        def fake_subprocess_run(*args, **kwargs):
            return failing

        with _temporary_attr(maestro.subprocess, "run", fake_subprocess_run):
            with self.assertRaises(RuntimeError) as ctx:
                maestro._run_script("features", "src/features.py")

        message = str(ctx.exception)
        self.assertIn("features", message)
        self.assertIn("src/features.py", message)
        self.assertIn("line3", message)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
