"""Nucleo do Extended Isolation Forest (EIF) do projeto.

As classes deste modulo sao serializadas em model_artifacts/eif.joblib e por isso
precisam viver em um modulo importavel (models._eif_core), nunca em um script
executado como __main__. src/models/_eif.py importa e re-exporta os nomes.

Implementacao (Python/NumPy puro, sem pacote eif externo):
- cada no sorteia um vetor normal gaussiano normalizado e um intercepto uniforme
  em [min, max] da projecao dos pontos do no (variante de Hariri, Kind e Brunner, 2019);
- comprimento de caminho com correcao c(n) de Liu, Ting e Zhou (2008):
  c(n) = 0 para n <= 1, c(2) = 1, senao 2H(n-1) - 2(n-1)/n.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

_EULER_GAMMA = 0.5772156649


def _c_factor(n: int) -> float:
	# Convencao de Liu et al. (2008) e do sklearn: n <= 1 -> 0; n == 2 -> 1; senao 2H(n-1) - 2(n-1)/n.
	if n <= 1:
		return 0.0
	if n == 2:
		return 1.0
	return float(2.0 * (np.log(n - 1.0) + _EULER_GAMMA) - 2.0 * (n - 1.0) / n)


@dataclass
class EIFTree:
	d: int
	max_depth: int

	def __post_init__(self) -> None:
		max_nodes = (1 << (self.max_depth + 1)) - 1
		# normals/intercepts em float64 para evitar cast por passo em path_lengths_vectorized;
		# os valores sao arredondados em float32 no fit (mesma precisao dos artefatos anteriores).
		self.normals = np.zeros((max_nodes, self.d), dtype=np.float64)
		self.intercepts = np.zeros((max_nodes,), dtype=np.float64)
		self.left_child = np.full((max_nodes,), -1, dtype=np.int32)
		self.right_child = np.full((max_nodes,), -1, dtype=np.int32)
		self.leaf_sizes = np.zeros((max_nodes,), dtype=np.int32)
		self.n_nodes = 0

	def fit(self, X: np.ndarray, rng: np.random.Generator) -> None:
		n = int(X.shape[0])
		indices = np.arange(n, dtype=np.int32)
		self._build(X, indices, depth=0, rng=rng)

	def _build(self, X: np.ndarray, indices: np.ndarray, depth: int, rng: np.random.Generator) -> int:
		node = int(self.n_nodes)
		self.n_nodes += 1

		n_points = int(indices.size)
		if n_points <= 1 or depth >= self.max_depth:
			self.leaf_sizes[node] = n_points
			return node

		normal = rng.normal(loc=0.0, scale=1.0, size=self.d).astype(np.float64)
		norm = float(np.linalg.norm(normal))
		if not np.isfinite(norm) or norm <= 0.0:
			self.leaf_sizes[node] = n_points
			return node
		normal = normal / norm

		X_sub = X[indices]
		proj = np.dot(X_sub, normal)
		p_min = float(np.min(proj))
		p_max = float(np.max(proj))
		if (not np.isfinite(p_min)) or (not np.isfinite(p_max)) or p_min == p_max:
			self.leaf_sizes[node] = n_points
			return node

		intercept = float(rng.uniform(p_min, p_max))
		go_left = proj <= intercept
		if bool(go_left.all()) or bool((~go_left).all()):
			self.leaf_sizes[node] = n_points
			return node

		left_idx = indices[go_left]
		right_idx = indices[~go_left]

		self.normals[node] = normal.astype(np.float32).astype(np.float64)
		self.intercepts[node] = np.float64(np.float32(intercept))
		left_child = self._build(X, left_idx, depth + 1, rng)
		right_child = self._build(X, right_idx, depth + 1, rng)
		self.left_child[node] = np.int32(left_child)
		self.right_child[node] = np.int32(right_child)
		return node

	def path_lengths_vectorized(self, X_new: np.ndarray, c_cache: np.ndarray) -> np.ndarray:
		n = int(X_new.shape[0])
		if n == 0:
			return np.empty((0,), dtype=np.float32)

		nodes = np.zeros((n,), dtype=np.int32)
		depths = np.zeros((n,), dtype=np.float32)
		active = np.ones((n,), dtype=bool)
		max_steps = self.max_depth + 2

		for _ in range(max_steps):
			if not bool(active.any()):
				break

			active_idx = np.where(active)[0]
			node_idx = nodes[active_idx]
			left_idx = self.left_child[node_idx]
			right_idx = self.right_child[node_idx]
			leaf_mask = (left_idx < 0) | (right_idx < 0)

			if bool(leaf_mask.any()):
				leaf_rows = active_idx[leaf_mask]
				leaf_nodes = node_idx[leaf_mask]
				leaf_sizes = self.leaf_sizes[leaf_nodes]
				leaf_sizes = np.clip(leaf_sizes, 0, len(c_cache) - 1)
				depths[leaf_rows] += c_cache[leaf_sizes].astype(np.float32, copy=False)
				active[leaf_rows] = False

			non_leaf_mask = ~leaf_mask
			if not bool(non_leaf_mask.any()):
				continue

			rows = active_idx[non_leaf_mask]
			current_nodes = node_idx[non_leaf_mask]
			depths[rows] += 1.0
			projections = np.einsum(
				"ij,ij->i",
				X_new[rows],
				self.normals[current_nodes],
				dtype=np.float64,
			)
			go_left = projections <= self.intercepts[current_nodes].astype(np.float64, copy=False)
			next_nodes = np.where(go_left, self.left_child[current_nodes], self.right_child[current_nodes]).astype(np.int32, copy=False)
			nodes[rows] = next_nodes

		if bool(active.any()):
			active_idx = np.where(active)[0]
			node_idx = nodes[active_idx]
			leaf_sizes = self.leaf_sizes[node_idx]
			leaf_sizes = np.clip(leaf_sizes, 0, len(c_cache) - 1)
			depths[active_idx] += c_cache[leaf_sizes].astype(np.float32, copy=False)

		return depths


def _sum_path_lengths(trees: list[EIFTree], X: np.ndarray, c_cache: np.ndarray) -> np.ndarray:
	# Cada arvore devolve profundidades float32 (< 2^13 em modulo); a soma em float64 de ate
	# alguns milhares desses valores e exata, logo independe da ordem/particao das arvores.
	lengths = np.zeros((X.shape[0],), dtype=np.float64)
	for tree in trees:
		lengths += tree.path_lengths_vectorized(X, c_cache).astype(np.float64, copy=False)
	return lengths


class ExtendedIsolationForest:
	def __init__(
		self,
		*,
		n_estimators: int,
		max_samples: int,
		max_depth: int,
		random_state: int,
		n_jobs: int = 1,
	) -> None:
		# Sem contamination: o threshold e calculado por _eif.py (quantil dos scores de ajuste).
		self.n_estimators = int(n_estimators)
		self.max_samples = int(max_samples)
		self.max_depth = int(max_depth)
		self.random_state = int(random_state)
		self.n_jobs = max(1, int(n_jobs))
		self.trees: list[EIFTree] = []
		self.max_samples_resolved = 0
		self.d = 0
		self._c_cache = np.zeros((2,), dtype=np.float64)

	def fit(self, X: np.ndarray) -> "ExtendedIsolationForest":
		X = np.asarray(X, dtype=np.float32)
		if X.ndim != 2:
			raise ValueError("X deve ser bidimensional.")
		n_samples, d = X.shape
		if n_samples <= 0:
			raise ValueError("X deve conter pelo menos uma linha.")

		self.d = int(d)
		self.max_samples_resolved = int(min(max(self.max_samples, 1), n_samples))
		self._c_cache = np.array([_c_factor(i) for i in range(self.max_samples_resolved + 1)], dtype=np.float64)
		rng = np.random.default_rng(self.random_state)

		self.trees = []
		# Matrizes por arvore sao pequenas (max_samples x d): threads BLAS so adicionam overhead.
		with threadpool_limits(limits=1):
			for _ in range(self.n_estimators):
				if n_samples <= self.max_samples_resolved:
					sample_idx = np.arange(n_samples, dtype=np.int32)
				else:
					sample_idx = rng.choice(n_samples, size=self.max_samples_resolved, replace=False).astype(np.int32)
				X_sub = X[sample_idx]
				tree = EIFTree(d=self.d, max_depth=self.max_depth)
				tree.fit(X_sub, rng)
				self.trees.append(tree)
		return self

	def decision_function(self, X: np.ndarray) -> np.ndarray:
		if len(self.trees) == 0:
			raise ValueError("Modelo EIF nao treinado.")
		# Entrada arredondada em float32 (contrato das features) e promovida a float64 uma unica vez.
		X = np.asarray(X, dtype=np.float32)
		if X.ndim != 2:
			raise ValueError("X deve ser bidimensional.")
		if X.shape[1] != self.d:
			raise ValueError(f"Dimensao de X divergente: esperado {self.d}, recebido {X.shape[1]}.")
		X64 = X.astype(np.float64)

		n_jobs = max(1, int(getattr(self, "n_jobs", 1) or 1))
		n_workers = min(n_jobs, len(self.trees))
		if n_workers <= 1 or X64.shape[0] == 0:
			lengths = _sum_path_lengths(self.trees, X64, self._c_cache)
		else:
			tree_chunks = [list(chunk) for chunk in np.array_split(np.asarray(self.trees, dtype=object), n_workers)]
			partials = Parallel(n_jobs=n_workers, prefer="threads")(
				delayed(_sum_path_lengths)(chunk, X64, self._c_cache) for chunk in tree_chunks if chunk
			)
			lengths = np.sum(np.stack(partials, axis=0), axis=0)

		mean_lengths = lengths / float(max(len(self.trees), 1))
		c_max = _c_factor(self.max_samples_resolved)
		if c_max <= 0.0:
			anomaly_score = np.ones_like(mean_lengths, dtype=np.float64)
		else:
			anomaly_score = np.power(2.0, -mean_lengths / c_max)
		# Mesmo sinal do IsolationForest do sklearn: menor decision = mais anomalo.
		return (-anomaly_score).astype(np.float32, copy=False)


def decision_function_batched(model: Any, X: np.ndarray, batch_size: int) -> np.ndarray:
	"""Aplica model.decision_function em lotes de batch_size linhas (resultado identico ao integral).

	So as linhas distintas de X (comparacao byte a byte, depois do arredondamento em float32 do decision_function)
	sao pontuadas e o resultado e expandido pelo inverso: o score de cada linha independe das demais.
	"""
	from models._neighbors_core import unique_rows

	X = np.asarray(X, dtype=np.float32)
	if X.ndim == 2:
		X, inverse = unique_rows(X)
	else:
		inverse = None
	n = int(X.shape[0])
	if n == 0:
		return np.empty((0,), dtype=np.float32)
	step = max(1, int(batch_size))
	out = np.empty((n,), dtype=np.float32)
	for start in range(0, n, step):
		stop = min(start + step, n)
		out[start:stop] = model.decision_function(X[start:stop])
	return out if inverse is None else out[inverse]


__all__ = ["EIFTree", "ExtendedIsolationForest", "_c_factor", "decision_function_batched"]
