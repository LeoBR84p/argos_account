"""Igualdade numerica de EcdfOutlierScorer e HBOSVectorized com o pyod real.

Os testes unitarios dos modelos (test_ecod/test_hbos/test_copod) injetam fakes de pyod em
sys.modules. Quando isso ja aconteceu na sessao (suite completa), cada verificacao roda em
um subprocess isolado que importa o pyod instalado no .venv; rodando este arquivo sozinho,
as verificacoes executam no proprio processo.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _pyod_is_real() -> bool:
    """True so quando o pacote pyod e TODOS os submodulos usados sao os reais (com __file__).

    Outros arquivos de teste injetam fakes via sys.modules.setdefault: o pacote `pyod` pode ser o
    real (importado antes) enquanto `pyod.models.ecod` e um ModuleType sem __file__ com ECOD=object.
    """
    names = ("pyod", "pyod.models", "pyod.models.ecod", "pyod.models.copod", "pyod.models.hbos")
    for name in names:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__file__", None) is None:
            return False
    try:
        import pyod  # noqa: F401
    except ImportError:
        return False
    return getattr(sys.modules["pyod"], "__file__", None) is not None


def _make_train(seed: int = 3, n: int = 4000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.normal(size=n),
            rng.integers(0, 2, size=n).astype(np.float64),
            np.round(rng.normal(size=n), 1),
            rng.exponential(size=n),
            -rng.exponential(size=n),
            np.repeat([1.0, 2.0, 3.0], [n - 2 * (n // 3), n // 3, n // 3]),
            rng.normal(size=n),
        ]
    ).astype(np.float32)


def check_ecdf_scorer_matches_pyod(mode: str) -> None:
    from pyod.models.copod import COPOD
    from pyod.models.ecod import ECOD

    from models._scoring_core import EcdfOutlierScorer

    X = _make_train()
    reference = (ECOD if mode == "ecod" else COPOD)(contamination=0.05, n_jobs=1).fit(X)
    scorer = EcdfOutlierScorer(mode=mode, contamination=0.05).fit(X)
    np.testing.assert_allclose(scorer.decision_scores_, reference.decision_scores_, rtol=1e-12, atol=1e-12)
    assert abs(float(scorer.threshold_) - float(reference.threshold_)) <= 1e-12 * max(1.0, abs(float(reference.threshold_)))
    np.testing.assert_array_equal(scorer.labels_, reference.labels_)
    np.testing.assert_array_equal(scorer.decision_function(X), scorer.decision_scores_)


def check_ecdf_scorer_batch_invariant_and_picklable(mode: str) -> None:
    from models._scoring_core import EcdfOutlierScorer

    X = _make_train()
    scorer = EcdfOutlierScorer(mode=mode, contamination=0.05).fit(X)
    X_new = (X[:600] * 3.0 + 0.7).astype(np.float32)
    full = scorer.decision_function(X_new)
    batched = np.concatenate([scorer.decision_function(X_new[:250]), scorer.decision_function(X_new[250:])])
    np.testing.assert_array_equal(full, batched)
    restored = pickle.loads(pickle.dumps(scorer))
    assert type(restored).__module__ == "models._scoring_core"
    np.testing.assert_array_equal(restored.decision_function(X_new), full)
    assert float(restored.threshold_) == float(scorer.threshold_)
    for attr in ("U_l", "U_r", "U_skew", "O", "X_train"):
        assert not hasattr(scorer, attr), attr
    # piso 1/n: valor alem de qualquer extremo do treino nao produz -log(0)
    extreme = np.full((2, X.shape[1]), 1e9, dtype=np.float32)
    extreme[1] *= -1
    assert np.all(np.isfinite(scorer.decision_function(extreme)))


def check_hbos_vectorized_matches_pyod(n_bins: int | str) -> None:
    from pyod.models.hbos import HBOS

    from models._scoring_core import HBOSVectorized

    X = _make_train()[:, :4]
    span = X.max(axis=0) - X.min(axis=0)
    X_out = np.vstack(
        [
            X,
            X.max(axis=0) + 1e-4 * span,  # fora do range, dentro de tol
            X.max(axis=0) + 100.0 * span,  # fora do range, alem de tol
            X.min(axis=0) - 1e-4 * span,
            X.min(axis=0) - 100.0 * span,
            X.max(axis=0),
            X.min(axis=0),
        ]
    ).astype(np.float32)
    reference = HBOS(n_bins=n_bins, contamination=0.05).fit(X)
    vectorized = HBOSVectorized(n_bins=n_bins, contamination=0.05).fit(X)
    np.testing.assert_allclose(vectorized.decision_function(X_out), reference.decision_function(X_out), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vectorized.decision_scores_, reference.decision_scores_, rtol=1e-12, atol=1e-12)
    assert float(vectorized.threshold_) == float(reference.threshold_)
    restored = pickle.loads(pickle.dumps(vectorized))
    assert type(restored).__module__ == "models._scoring_core"
    np.testing.assert_array_equal(restored.decision_function(X_out), vectorized.decision_function(X_out))


def check_constant_column_matches_pyod(mode: str) -> None:
    """Coluna constante: skew() = NaN; o pyod produz scores finitos e o scorer deve reproduzi-los."""
    from pyod.models.copod import COPOD
    from pyod.models.ecod import ECOD

    from models._scoring_core import EcdfOutlierScorer

    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=500), np.full(500, 3.0), rng.exponential(size=500)]).astype(np.float32)
    reference = (ECOD if mode == "ecod" else COPOD)(contamination=0.05, n_jobs=1).fit(X)
    scorer = EcdfOutlierScorer(mode=mode, contamination=0.05).fit(X)
    assert np.isfinite(scorer.skew_sign_).all()
    assert np.isfinite(scorer.decision_scores_).all()
    np.testing.assert_allclose(scorer.decision_scores_, reference.decision_scores_, rtol=1e-12, atol=1e-12)
    assert float(scorer.threshold_) == float(reference.threshold_)
    # artefato antigo com NaN gravado em skew_sign_ continua pontuando finito
    scorer.skew_sign_ = np.array([scorer.skew_sign_[0], np.nan, scorer.skew_sign_[2]])
    np.testing.assert_allclose(scorer.decision_function(X), reference.decision_scores_, rtol=1e-12, atol=1e-12)


def _run_isolated(call: str) -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(SRC)!r}); sys.path.insert(0, {str(TESTS)!r}); "
        f"import test_scoring_core as t; t.{call}"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    if proc.returncode != 0:
        raise AssertionError(f"{call} falhou em subprocess isolado:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}")


class TestScoringCoreAgainstPyod(unittest.TestCase):
    def _run(self, call: str) -> None:
        if _pyod_is_real():
            eval(call, globals())
        else:
            _run_isolated(call)

    def test_ecod_scores_and_threshold_match_pyod(self):
        self._run("check_ecdf_scorer_matches_pyod('ecod')")

    def test_copod_scores_and_threshold_match_pyod(self):
        self._run("check_ecdf_scorer_matches_pyod('copod')")

    def test_ecod_batch_invariant_and_picklable(self):
        self._run("check_ecdf_scorer_batch_invariant_and_picklable('ecod')")

    def test_copod_batch_invariant_and_picklable(self):
        self._run("check_ecdf_scorer_batch_invariant_and_picklable('copod')")

    def test_hbos_vectorized_matches_pyod_auto_bins(self):
        self._run("check_hbos_vectorized_matches_pyod('auto')")

    def test_hbos_vectorized_matches_pyod_int_bins(self):
        self._run("check_hbos_vectorized_matches_pyod(10)")

    def test_ecod_constant_column_matches_pyod(self):
        self._run("check_constant_column_matches_pyod('ecod')")

    def test_copod_constant_column_matches_pyod(self):
        self._run("check_constant_column_matches_pyod('copod')")

    def test_ecdf_scorer_rejects_invalid_mode(self):
        from models._scoring_core import EcdfOutlierScorer

        with self.assertRaises(ValueError):
            EcdfOutlierScorer(mode="xyz", contamination=0.1)


if __name__ == "__main__":
    unittest.main()
