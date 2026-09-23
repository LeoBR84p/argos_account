"""AbodVectorized: FastABOD (Kriegel et al. 2008, variante k-vizinhos) vetorizado em NumPy.

Reproduz a semantica do PyOD ``ABOD(method="fast")``:
- vizinhos: ``NearestNeighbors(n_neighbors=k)`` ajustado no treino; consulta com o mesmo k
  (no treino o proprio ponto entra como vizinho e e descartado pelo filtro de norma zero);
- wcos(a, b) = <a - p, b - p> / |a - p|^2 / |b - p|^2 para todos os pares (i < j) dos k vizinhos;
- pares em que um vizinho coincide com p (norma zero) sao descartados;
- score = -Var(wcos) com ddof=0 (MAIOR = MAIS ANOMALO, como no PyOD);
- ``threshold_ = percentile(decision_scores_, 100 * (1 - contamination))``.

Diferencas deliberadas em relacao ao PyOD:
- linhas duplicadas do treino sao removidas antes do fit (``n_duplicates_removed_``);
- quando restam menos de 2 pares validos o score e NaN (o PyOD devolve -0.0 com 1 par e NaN
  com 0 pares, sempre com warnings suprimidos);
- calculo em lotes (``batch_size``) com ``einsum``, em float64;
- minimos que garantem score finito no proprio treino: ``n_neighbors >= 4`` e ao menos
  ``MIN_DISTINCT_TRAIN_ROWS = 5`` linhas distintas. No treino o proprio ponto ocupa uma vaga de
  vizinho e e descartado, restando k - 1 vizinhos e (k - 1)(k - 2)/2 pares; sao precisos 3 vizinhos
  validos (3 pares) para a variancia ter ao menos 2 pares. Com 4 linhas distintas (k efetivo = 3)
  todos os scores de treino seriam NaN e o threshold tambem.

A classe vive em modulo importavel (``models._abod_core``) porque vai para o pickle do
artefato ``fastabod.joblib``; importar SEMPRE como ``from models._abod_core import AbodVectorized``.
"""
from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

# ver docstring do modulo: abaixo disso nenhum ponto de treino tem 2 pares validos de vizinhos
MIN_NEIGHBORS = 4
MIN_DISTINCT_TRAIN_ROWS = MIN_NEIGHBORS + 1


def abof_variance_from_neighbors(points: np.ndarray, neighbors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Variancia (ddof=0) do wcos sobre os pares de vizinhos de cada ponto.

	points: (m, d) float64; neighbors: (m, k, d) float64.
	Devolve (variancia, n_pares_validos) com shape (m,). Variancia e NaN quando n_pares_validos < 2.
	"""
	points = np.asarray(points, dtype=np.float64)
	neighbors = np.asarray(neighbors, dtype=np.float64)
	if points.ndim != 2 or neighbors.ndim != 3 or neighbors.shape[0] != points.shape[0] or neighbors.shape[2] != points.shape[1]:
		raise ValueError(f"shapes incompativeis: points={points.shape}; neighbors={neighbors.shape}")
	m, k, _ = neighbors.shape
	if k < 2:
		return np.full(m, np.nan, dtype=np.float64), np.zeros(m, dtype=np.int64)

	diff = neighbors - points[:, None, :]  # (m, k, d)
	sq_norm = np.einsum("mkd,mkd->mk", diff, diff)  # |x_i - p|^2, (m, k)
	gram = np.einsum("mid,mjd->mij", diff, diff)  # <x_i - p, x_j - p>, (m, k, k)
	iu, ju = np.triu_indices(k, k=1)  # pares (i < j), mesma ordem de itertools.combinations
	dots = gram[:, iu, ju]  # (m, P)
	sq_i = sq_norm[:, iu]
	sq_j = sq_norm[:, ju]
	valid = (sq_i > 0.0) & (sq_j > 0.0)
	with np.errstate(divide="ignore", invalid="ignore"):
		wcos = dots / sq_i / sq_j
	wcos = np.where(valid, wcos, 0.0)

	n_valid = valid.sum(axis=1)
	with np.errstate(divide="ignore", invalid="ignore"):
		mean = wcos.sum(axis=1) / n_valid
		centered = np.where(valid, wcos - mean[:, None], 0.0)
		variance = np.einsum("mp,mp->m", centered, centered) / n_valid
	variance = np.where(n_valid >= 2, variance, np.nan)
	return variance.astype(np.float64, copy=False), n_valid.astype(np.int64, copy=False)


class AbodVectorized:
	"""FastABOD vetorizado, sklearn-like e picklavel (``fit``, ``decision_function``, ``threshold_``)."""

	def __init__(
		self,
		*,
		contamination: float = 0.1,
		n_neighbors: int = 10,
		algorithm: str = "brute",
		leaf_size: int = 30,
		n_jobs: int = 1,
		batch_size: int = 50_000,
	) -> None:
		contamination = float(contamination)
		if not (0.0 < contamination <= 0.5):
			raise ValueError(f"contamination deve estar em (0, 0.5]; recebido {contamination}")
		if int(n_neighbors) < MIN_NEIGHBORS:
			raise ValueError(
				f"n_neighbors deve ser >= {MIN_NEIGHBORS} (no treino o proprio ponto ocupa uma vaga e sao precisos "
				f"3 vizinhos validos para 2+ pares); recebido {n_neighbors}"
			)
		if int(batch_size) < 1:
			raise ValueError(f"batch_size deve ser >= 1; recebido {batch_size}")
		self.contamination = contamination
		self.n_neighbors = int(n_neighbors)
		self.algorithm = str(algorithm)
		self.leaf_size = int(leaf_size)
		self.n_jobs = int(n_jobs)
		self.batch_size = int(batch_size)

	@staticmethod
	def _as_matrix(X: Any) -> np.ndarray:
		X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
		if X.ndim != 2:
			raise ValueError(f"X deve ser 2-D; recebido shape {X.shape}")
		if not np.isfinite(X).all():
			raise ValueError("X contem valores nao finitos; preencha/clipe as features antes do ABOD")
		return X

	def _thread_limits(self):
		return threadpool_limits(limits=self.n_jobs if self.n_jobs > 0 else None)

	def fit(self, X: Any, y: Any = None) -> "AbodVectorized":
		_ = y
		X = self._as_matrix(X)
		n_rows = int(X.shape[0])
		_, first_index = np.unique(X, axis=0, return_index=True)
		keep = np.sort(first_index)
		X_train = np.ascontiguousarray(X[keep])
		self.n_duplicates_removed_ = int(n_rows - keep.size)
		self.n_train_ = int(X_train.shape[0])
		if self.n_train_ < MIN_DISTINCT_TRAIN_ROWS:
			raise ValueError(
				f"treino com {self.n_train_} linhas distintas; FastABOD exige ao menos {MIN_DISTINCT_TRAIN_ROWS} "
				"(com menos, nenhum ponto de treino tem 2 pares validos de vizinhos e o threshold seria NaN)"
			)

		k = self.n_neighbors
		if k >= self.n_train_:
			k = self.n_train_ - 1
			warnings.warn(f"n_neighbors reduzido para n_train - 1 = {k}", RuntimeWarning, stacklevel=2)
		self.n_neighbors_ = int(k)

		self.X_train_ = X_train
		self.neigh_ = NearestNeighbors(
			n_neighbors=self.n_neighbors_,
			algorithm=self.algorithm,
			leaf_size=self.leaf_size,
			n_jobs=self.n_jobs,
		)
		with self._thread_limits():
			self.neigh_.fit(self.X_train_)
		scores, n_valid = self._score_matrix(self.X_train_)
		self.decision_scores_ = scores
		self.train_pairs_valid_min_ = int(n_valid.min()) if n_valid.size > 0 else 0
		self.threshold_ = float(np.percentile(self.decision_scores_, 100.0 * (1.0 - self.contamination)))
		self.labels_ = (self.decision_scores_ > self.threshold_).astype(np.int64)
		return self

	def _score_matrix(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		scores = np.empty(X.shape[0], dtype=np.float64)
		n_valid = np.empty(X.shape[0], dtype=np.int64)
		with self._thread_limits():
			for start in range(0, X.shape[0], self.batch_size):
				stop = min(start + self.batch_size, X.shape[0])
				chunk = X[start:stop]
				ind = self.neigh_.kneighbors(chunk, n_neighbors=self.n_neighbors_, return_distance=False)
				variance, valid = abof_variance_from_neighbors(chunk, self.X_train_[ind])
				scores[start:stop] = -variance
				n_valid[start:stop] = valid
		return scores, n_valid

	def decision_function(self, X: Any) -> np.ndarray:
		"""Score de anomalia (-Var(wcos)); MAIOR = MAIS ANOMALO. NaN quando ha menos de 2 pares validos."""
		if not hasattr(self, "neigh_"):
			raise RuntimeError("AbodVectorized nao ajustado; chame fit(X) antes de decision_function")
		X = self._as_matrix(X)
		if X.shape[1] != self.X_train_.shape[1]:
			raise ValueError(f"X tem {X.shape[1]} colunas; treino tem {self.X_train_.shape[1]}")
		scores, _ = self._score_matrix(X)
		return scores

	def predict(self, X: Any) -> np.ndarray:
		scores = self.decision_function(X)
		return (scores > self.threshold_).astype(np.int64)
