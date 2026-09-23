"""Igualdade numerica de EcdfOutlierScorer e HBOSVectorized com o pyod real.

Usa o pyod instalado no .venv. Nenhum arquivo de teste deixa stubs de pyod em sys.modules
(os que precisam de fakes usam patch.dict com escopo do teste); se isso voltar a acontecer,
setUpClass falha com mensagem explicita em vez de comparar contra um stub.
"""
from __future__ import annotations

import pickle
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _fake_pyod_modules() -> list[str]:
    """Nomes de modulos pyod em sys.modules que nao sao o pacote real (ModuleType sem __file__)."""
    return sorted(
        name
        for name, mod in list(sys.modules.items())
        if (name == "pyod" or name.startswith("pyod.")) and mod is not None and getattr(mod, "__file__", None) is None
    )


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


def check_symmetric_column_matches_pyod(mode: str) -> None:
    """Coluna com skew exatamente 0: U_skew = U_l + U_r (formula do pyod), nao 0."""
    from pyod.models.copod import COPOD
    from pyod.models.ecod import ECOD
    from scipy.stats import skew

    from models._scoring_core import EcdfOutlierScorer

    rng = np.random.default_rng(0)
    sym = np.tile(np.array([-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0], dtype=np.float32), 60)
    X = np.column_stack([sym, rng.exponential(size=sym.size)]).astype(np.float32)
    assert float(skew(X, axis=0)[0]) == 0.0
    reference = (ECOD if mode == "ecod" else COPOD)(contamination=0.05, n_jobs=1).fit(X)
    scorer = EcdfOutlierScorer(mode=mode, contamination=0.05).fit(X)
    assert scorer.skew_sign_[0] == 0.0
    np.testing.assert_allclose(scorer.decision_scores_, reference.decision_scores_, rtol=1e-12, atol=1e-12)


class TestScoringCoreAgainstPyod(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fakes = _fake_pyod_modules()
        if fakes:
            raise AssertionError(
                f"stubs de pyod em sys.modules ({fakes}): algum arquivo de teste injetou fakes fora de patch.dict"
            )

    def _run(self, call: str) -> None:
        eval(call, globals())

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

    def test_ecod_symmetric_column_matches_pyod(self):
        self._run("check_symmetric_column_matches_pyod('ecod')")

    def test_copod_symmetric_column_matches_pyod(self):
        self._run("check_symmetric_column_matches_pyod('copod')")

    def test_docstring_describes_u_skew_for_zero_skew(self):
        from models._scoring_core import EcdfOutlierScorer

        doc = EcdfOutlierScorer.__doc__ or ""
        self.assertIn("U_l + U_r se skew == 0", doc)
        self.assertNotIn("0 se skew == 0", doc)

    def test_ecdf_scorer_rejects_invalid_mode(self):
        from models._scoring_core import EcdfOutlierScorer

        with self.assertRaises(ValueError):
            EcdfOutlierScorer(mode="xyz", contamination=0.1)


if __name__ == "__main__":
    unittest.main()
