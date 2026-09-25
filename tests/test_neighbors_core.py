"""models._neighbors_core: deduplicacao do score e busca exata de vizinhos por blocos de embedding (LOF/kNN)."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _neighbors_core as nc  # noqa: E402

N_SCALAR = 7


def _embedding_frame(n_train: int = 6000, n_query: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Geometria das features de LOF/kNN: 7 escalares continuas + embedding (conta, area) de poucos pares.

    Treino: 80 pares com frequencia desigual, montantes recorrentes (linhas duplicadas) e um aglomerado de 30 copias
    exatas (> k: k-dist 0, empates exatos). Consultas: pares do treino, pares ausentes do treino, copias exatas de
    linhas de treino, duplicatas entre si e alguns pontos extremos (vao para o brute global).
    """
    rng = np.random.default_rng(seed)
    acc = rng.normal(size=(30, 4)).astype(np.float32)
    area = rng.normal(size=(12, 3)).astype(np.float32)
    pairs = np.array([(a, b) for a in range(30) for b in range(12)])[rng.choice(360, size=90, replace=False)]
    p_train = 1.0 / np.arange(1, 81) ** 1.2
    p_train /= p_train.sum()

    def _rows(n: int, pair_ids: np.ndarray, scale: float) -> np.ndarray:
        X = np.empty((n, N_SCALAR + 7), dtype=np.float32)
        X[:, :N_SCALAR] = rng.normal(scale=scale, size=(n, N_SCALAR))
        X[:, 3] = rng.integers(0, 2, n)  # coluna binaria (empates frequentes na parte escalar)
        X[:, N_SCALAR : N_SCALAR + 4] = acc[pairs[pair_ids, 0]]
        X[:, N_SCALAR + 4 :] = area[pairs[pair_ids, 1]]
        return X

    Xtr = _rows(n_train, rng.choice(80, size=n_train, p=p_train), 1.0)
    Xtr[100:130] = Xtr[5]  # 30 copias exatas
    Xtr[200:260] = Xtr[rng.integers(0, n_train, 60)]  # duplicatas esparsas
    Xq = _rows(n_query, rng.integers(0, 90, n_query), 1.2)  # pares 80..89 nao existem no treino
    Xq[:40] = Xtr[rng.integers(0, n_train, 40)]  # copias exatas de linhas de treino
    Xq[40:45] = Xtr[5]  # dentro do aglomerado de copias
    Xq[45:60, 0] = 40.0  # extremos: prefixo exato cobre o treino inteiro -> brute global
    Xq[60:200] = Xq[rng.integers(200, n_query, 140)]  # duplicatas entre consultas
    return Xtr, Xq


def _ulps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ia = np.asarray(a, dtype=np.float32).view(np.int32).astype(np.int64)
    ib = np.asarray(b, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.abs(ia - ib)


class TestUniqueRows(unittest.TestCase):
    def test_unique_rows_matches_numpy_unique_and_reconstructs(self):
        rng = np.random.default_rng(1)
        base = rng.normal(size=(50, 6)).astype(np.float32)
        X = base[rng.integers(0, 50, 400)]
        U, inverse = nc.unique_rows(X)
        np.testing.assert_array_equal(U[inverse], X)
        self.assertEqual(len(U), len(np.unique(X, axis=0)))
        # U na ordem da primeira ocorrencia
        first = [int(np.flatnonzero((X == row).all(axis=1))[0]) for row in U]
        self.assertEqual(first, sorted(first))

    def test_unique_rows_without_duplicates_returns_input(self):
        X = np.arange(12, dtype=np.float32).reshape(4, 3)
        U, inverse = nc.unique_rows(X)
        self.assertIs(U, X)
        self.assertIsNone(inverse)
        U0, inv0 = nc.unique_rows(np.empty((0, 3), dtype=np.float32))
        self.assertEqual(U0.shape, (0, 3))
        self.assertIsNone(inv0)

    def test_score_unique_rows_calls_scorer_once_on_distinct_rows(self):
        X = np.repeat(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), [3, 2], axis=0)
        seen = []

        def scorer(U):
            seen.append(len(U))
            return U.sum(axis=1)

        np.testing.assert_array_equal(nc.score_unique_rows(scorer, X), X.sum(axis=1))
        self.assertEqual(seen, [2])


class TestEmbeddingBlockSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Xtr, cls.Xq = _embedding_frame()

    def test_knn_distances_bitwise_identical_to_brute(self):
        for n_threads in (1, 2):
            with threadpool_limits(n_threads):
                nn = NearestNeighbors(n_neighbors=10, algorithm="brute").fit(self.Xtr)
                d_ref, _ = nn.kneighbors(self.Xq)
                index = nc.block_search_for(nn, N_SCALAR)
                self.assertIsNotNone(index)
                stats: dict = {}
                d_blk, i_blk = index.kneighbors(self.Xq, 10, stats=stats)
            np.testing.assert_array_equal(d_blk, d_ref)
            # indices apontam para linhas de treino a essas distancias (empates podem trocar a linha escolhida)
            recomputed = np.sqrt(((self.Xq[:, None, :].astype(np.float64) - self.Xtr[i_blk].astype(np.float64)) ** 2).sum(-1))
            np.testing.assert_allclose(recomputed, d_blk, rtol=1e-6, atol=1e-6)
            # os tres caminhos foram exercitados: provisorio exato, recorte por prefixo e brute global
            self.assertGreater(stats["rows_global_brute"], 0)
            self.assertLess(stats["pairs_evaluated"], stats["pairs_brute"])

    def test_pyod_knn_decision_function_identical(self):
        from pyod.models.knn import KNN

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in ("largest", "mean", "median"):
                model = KNN(n_neighbors=10, method=method, algorithm="brute", contamination=0.05).fit(self.Xtr)
                with threadpool_limits(2):
                    ref = model.decision_function(self.Xq)
                    index = nc.block_search_for(model.neigh_, N_SCALAR)
                    got = nc.knn_decision_function(model, self.Xq, index)
                np.testing.assert_array_equal(got, ref)

    def test_lof_safe_variant_flags_identical_and_within_4_ulp(self):
        with threadpool_limits(2):
            model = LocalOutlierFactor(n_neighbors=10, novelty=True, contamination=0.05, algorithm="brute").fit(self.Xtr)
            ref = model.score_samples(self.Xq)
            index = nc.block_search_for(model, N_SCALAR)
            stats: dict = {}
            got = nc.lof_score_samples(model, self.Xq, index, stats=stats)
        self.assertEqual(got.dtype, ref.dtype)
        self.assertLessEqual(int(_ulps(got, ref).max()), 4)
        threshold = -float(model.offset_)
        np.testing.assert_array_equal(-got > threshold, -ref > threshold)
        # copias do aglomerado de 30 duplicatas: empate exato na fronteira -> brute global
        self.assertGreater(stats["tie_rows_fallback"], 0)

    def test_block_search_not_used_for_trees_or_other_metrics(self):
        X = self.Xtr[:500]
        self.assertIsNone(nc.block_search_for(NearestNeighbors(algorithm="kd_tree").fit(X), N_SCALAR))
        self.assertIsNone(nc.block_search_for(NearestNeighbors(algorithm="brute", metric="manhattan").fit(X), N_SCALAR))
        self.assertIsNone(nc.block_search_for(NearestNeighbors(algorithm="brute").fit(X), 0))
        self.assertIsNotNone(nc.block_search_for(NearestNeighbors(algorithm="brute", metric="minkowski", p=2).fit(X), N_SCALAR))

    def test_empty_query(self):
        nn = NearestNeighbors(algorithm="brute").fit(self.Xtr)
        index = nc.block_search_for(nn, N_SCALAR)
        d, i = index.kneighbors(self.Xq[:0], 5)
        self.assertEqual(d.shape, (0, 5))
        self.assertEqual(i.shape, (0, 5))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
