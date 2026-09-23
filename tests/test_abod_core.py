"""Igualdade numerica de models._abod_core.AbodVectorized com pyod.models.abod.ABOD(method="fast")."""
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# pyod real (instalado no .venv): nenhum arquivo de teste deixa stubs de pyod em sys.modules.
from pyod.models.abod import ABOD  # noqa: E402

from models._abod_core import MIN_DISTINCT_TRAIN_ROWS, AbodVectorized, abof_variance_from_neighbors  # noqa: E402


def _synthetic(n_train: int = 300, n_test: int = 120, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(n_train, 7))
    X_train[:, 1] = rng.integers(0, 2, n_train)  # colunas binarias como tipo_doc_hot / e_primeiro
    X_train[:, 5] = rng.integers(0, 2, n_train)
    X_test = rng.normal(size=(n_test, 7)) * 1.5
    X_test[:, 1] = rng.integers(0, 2, n_test)
    return X_train, X_test


def _fit_pyod(X_train: np.ndarray, contamination: float, k: int) -> ABOD:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ABOD(contamination=contamination, n_neighbors=k, method="fast", algorithm="brute", n_jobs=1).fit(X_train)


class TestAbodVectorizedEqualsPyod(unittest.TestCase):
    def test_decision_scores_threshold_labels_match_pyod(self):
        """decision_scores_, threshold_ e labels_ iguais ao pyod ABOD fast em treino sem duplicatas."""
        X_train, X_test = _synthetic()
        self.assertEqual(len(np.unique(X_train, axis=0)), len(X_train))
        ref = _fit_pyod(X_train, 0.05, 10)
        ours = AbodVectorized(contamination=0.05, n_neighbors=10, algorithm="brute", n_jobs=1, batch_size=64).fit(X_train)
        self.assertEqual(ours.n_duplicates_removed_, 0)
        np.testing.assert_allclose(ours.decision_scores_, ref.decision_scores_, rtol=1e-9, atol=0.0)
        np.testing.assert_allclose(ours.threshold_, ref.threshold_, rtol=1e-9, atol=0.0)
        np.testing.assert_array_equal(ours.labels_, ref.labels_)

    def test_decision_function_matches_pyod_including_points_equal_to_train_rows(self):
        """decision_function igual ao pyod no painel de score, inclusive em linhas identicas a linhas do treino."""
        X_train, X_test = _synthetic()
        ref = _fit_pyod(X_train, 0.05, 10)
        ours = AbodVectorized(contamination=0.05, n_neighbors=10, algorithm="brute", n_jobs=1, batch_size=50).fit(X_train)
        X_query = np.vstack([X_test, X_train[:7]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = ref.decision_function(X_query)
        actual = ours.decision_function(X_query)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0.0)
        np.testing.assert_array_equal(ours.predict(X_query), (expected > ref.threshold_).astype(np.int64))

    def test_batch_size_does_not_change_scores(self):
        X_train, X_test = _synthetic()
        small = AbodVectorized(contamination=0.05, n_neighbors=8, n_jobs=1, batch_size=7).fit(X_train)
        large = AbodVectorized(contamination=0.05, n_neighbors=8, n_jobs=1, batch_size=10_000).fit(X_train)
        np.testing.assert_array_equal(small.decision_scores_, large.decision_scores_)
        np.testing.assert_array_equal(small.decision_function(X_test), large.decision_function(X_test))

    def test_duplicates_removed_before_fit_and_threshold_finite(self):
        """Linhas duplicadas do treino sao removidas (primeira ocorrencia mantida) e o threshold segue finito."""
        X_train, _ = _synthetic(n_train=200)
        X_dup = np.vstack([X_train, X_train[:20], X_train[:5]])
        rng = np.random.default_rng(3)
        X_dup = X_dup[rng.permutation(len(X_dup))]
        ours = AbodVectorized(contamination=0.05, n_neighbors=10, n_jobs=1).fit(X_dup)
        self.assertEqual(ours.n_duplicates_removed_, 25)
        self.assertEqual(ours.n_train_, 200)
        self.assertEqual(ours.decision_scores_.shape, (200,))
        self.assertTrue(np.isfinite(ours.decision_scores_).all())
        self.assertTrue(np.isfinite(ours.threshold_))
        # o treino deduplicado e o mesmo conjunto de pontos do treino original
        self.assertEqual(len(np.unique(np.vstack([ours.X_train_, X_train]), axis=0)), 200)
        # com o mesmo conjunto de pontos, o pyod treinado no conjunto sem duplicatas pontua igual
        ref = _fit_pyod(ours.X_train_, 0.05, 10)
        np.testing.assert_allclose(ours.decision_scores_, ref.decision_scores_, rtol=1e-9, atol=0.0)

    def test_nan_when_fewer_than_two_valid_pairs(self):
        """Pares com vizinho identico ao ponto sao descartados; com < 2 pares validos o score e NaN (pyod daria -0.0/NaN)."""
        point = np.array([[1.0, 2.0, 3.0]])
        far_a = np.array([2.0, 2.0, 3.0])
        far_b = np.array([1.0, 5.0, 3.0])
        far_c = np.array([1.0, 2.0, 9.0])
        # 3 vizinhos validos -> 3 pares validos
        var_ok, n_ok = abof_variance_from_neighbors(point, np.stack([far_a, far_b, far_c])[None, :, :])
        self.assertEqual(n_ok.tolist(), [3])
        self.assertTrue(np.isfinite(var_ok[0]))
        # 2 vizinhos identicos ao ponto -> so 1 par valido -> NaN
        var_one, n_one = abof_variance_from_neighbors(point, np.stack([point[0], point[0], far_a, far_b])[None, :, :])
        self.assertEqual(n_one.tolist(), [1])
        self.assertTrue(np.isnan(var_one[0]))
        # todos identicos -> 0 pares validos -> NaN
        var_zero, n_zero = abof_variance_from_neighbors(point, np.stack([point[0], point[0], point[0]])[None, :, :])
        self.assertEqual(n_zero.tolist(), [0])
        self.assertTrue(np.isnan(var_zero[0]))

    def test_variance_matches_numpy_var_over_valid_pairs(self):
        """A variancia vetorizada e a np.var (ddof=0) dos wcos dos pares validos, na formula do pyod."""
        rng = np.random.default_rng(5)
        p = rng.normal(size=(1, 4))
        nb = rng.normal(size=(1, 5, 4))
        nb[0, 2] = p[0]  # vizinho identico -> pares com ele descartados
        var, n_valid = abof_variance_from_neighbors(p, nb)
        wcos = []
        for i in range(5):
            for j in range(i + 1, 5):
                a = nb[0, i] - p[0]
                b = nb[0, j] - p[0]
                if np.array_equal(nb[0, i], p[0]) or np.array_equal(nb[0, j], p[0]):
                    continue
                wcos.append(np.dot(a, b) / (np.linalg.norm(a, 2) ** 2) / (np.linalg.norm(b, 2) ** 2))
        self.assertEqual(n_valid.tolist(), [6])
        np.testing.assert_allclose(var[0], np.var(wcos), rtol=1e-12, atol=0.0)

    def test_pickle_roundtrip_and_input_validation(self):
        X_train, X_test = _synthetic(n_train=100, n_test=20)
        ours = AbodVectorized(contamination=0.1, n_neighbors=6, n_jobs=1).fit(X_train)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "abod.joblib"
            joblib.dump({"model": ours}, path, compress=("lz4", 3))
            loaded = joblib.load(path)["model"]
        self.assertEqual(type(loaded).__module__, "models._abod_core")
        np.testing.assert_array_equal(loaded.decision_function(X_test), ours.decision_function(X_test))
        self.assertEqual(loaded.threshold_, ours.threshold_)
        with self.assertRaises(ValueError):
            ours.decision_function(np.full((2, 7), np.nan))
        with self.assertRaises(ValueError):
            ours.decision_function(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            AbodVectorized(contamination=0.0)
        with self.assertRaises(ValueError):
            AbodVectorized(n_neighbors=1)
        with self.assertRaises(ValueError):
            AbodVectorized(n_neighbors=3)
        with self.assertRaises(RuntimeError):
            AbodVectorized().decision_function(X_test)

    def test_n_neighbors_clamped_like_pyod(self):
        X_train, _ = _synthetic(n_train=8, n_test=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ours = AbodVectorized(contamination=0.1, n_neighbors=10, n_jobs=1).fit(X_train)
        self.assertEqual(ours.n_neighbors_, 7)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))
        ref = _fit_pyod(X_train, 0.1, 10)
        np.testing.assert_allclose(ours.decision_scores_, ref.decision_scores_, rtol=1e-9, atol=0.0)

    def test_minimum_distinct_rows_is_five(self):
        """Com 4 linhas distintas (k efetivo 3) todo score de treino e NaN: o fit falha com mensagem clara; com 5 e finito."""
        self.assertEqual(MIN_DISTINCT_TRAIN_ROWS, 5)
        rng = np.random.default_rng(0)
        X4 = rng.normal(size=(4, 3))
        with self.assertRaises(ValueError) as ctx:
            AbodVectorized(contamination=0.1, n_neighbors=10, n_jobs=1).fit(np.vstack([X4, X4[:2]]))
        self.assertIn("4 linhas distintas", str(ctx.exception))
        self.assertIn("ao menos 5", str(ctx.exception))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ours = AbodVectorized(contamination=0.1, n_neighbors=10, n_jobs=1).fit(rng.normal(size=(5, 3)))
        self.assertEqual(ours.n_neighbors_, 4)
        self.assertTrue(np.isfinite(ours.decision_scores_).all())
        self.assertTrue(np.isfinite(ours.threshold_))


if __name__ == "__main__":
    unittest.main()
