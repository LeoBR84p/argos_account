"""Nucleo compartilhado de busca de vizinhos e deduplicacao do score (LOF, kNN, EIF e Isolation Forest).

1. `unique_rows` / `score_unique_rows`: pontua so as linhas distintas da matriz de score (comparacao byte a byte)
   e expande pelo inverso. Todos esses modelos pontuam cada linha de forma independente das demais, entao o
   resultado e bit a bit identico ao score integral.

2. `EmbeddingBlockSearch`: busca EXATA dos k vizinhos mais proximos (euclidiana, brute do sklearn) que evita
   avaliar pares (consulta, treino) impossiveis. As colunas de embedding [emb_start:] sao um subconjunto das
   colunas da matriz, logo ||q - x|| >= ||emb(q) - emb(x)|| (limite inferior). As linhas de treino sao agrupadas
   pelo par de embeddings (conta, area); para cada grupo de consultas com o mesmo par:
     a) k-dist provisoria (limite SUPERIOR da verdadeira) com o brute nas linhas dos pares mais proximos em
        embedding que somem >= PROVISIONAL_MIN_ROWS linhas;
     b) so os pares com ||emb(q) - emb(x)||^2 <= k-dist^2 (+ margem de arredondamento) podem conter vizinhos;
        como os pares estao ordenados por essa distancia, o conjunto final e um prefixo. As consultas sao
        ordenadas pelo tamanho do prefixo e pontuadas em sublotes com o brute do sklearn (ArgKmin, a mesma
        funcao que NearestNeighbors.kneighbors usa com algorithm="brute").
   Consultas cujo prefixo cobre boa parte do treino (ou grupos em que o recorte custaria mais que o brute) vao
   para o brute global, no treino inteiro. A distancia de cada par (consulta, linha de treino) e calculada pela
   mesma rotina do brute, entao as k menores distancias sao as mesmas do brute global (o que muda, em empates
   exatos, e qual linha empatada e escolhida e a ordem das empatadas).

Usado so no score (o ajuste continua no sklearn/pyod): kNN (`knn_decision_function`, distancias identicas) e LOF
(`lof_score_samples`, variante segura com k+1 vizinhos: linhas com quase-empate na fronteira do k-esimo vizinho
usam os vizinhos do brute global, como no score integral; demais linhas com diferenca <= 4 ulp float32).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable
import threading

import numpy as np
from threadpoolctl import threadpool_limits

try:  # rotina interna do brute do sklearn (NearestNeighbors.kneighbors com algorithm="brute")
	from sklearn.metrics._pairwise_distances_reduction import ArgKmin as _ArgKmin
	from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
except Exception:  # pragma: no cover - versao do sklearn sem esses modulos: a busca por blocos fica desligada
	_ArgKmin = None
	_openmp_effective_n_threads = None

# Provisorio: pares mais proximos em embedding ate somar pelo menos max(k, PROVISIONAL_MIN_ROWS) linhas de treino
# (k-dist provisoria mais apertada com custo desprezivel).
PROVISIONAL_MIN_ROWS = 256
# Sublote de consultas do mesmo par (ordenadas pelo prefixo necessario) por chamada do brute.
QUERY_CHUNK = 128
# Consulta cujo prefixo exato cobre mais que esta fracao do treino vai para o brute global.
FAR_FRACTION = 0.5
# Custo relativo de copiar uma linha de treino para o recorte do grupo, em "avaliacoes de distancia".
GATHER_COST = 8.0
# Margem de arredondamento no teste ||emb(q)-emb(x)||^2 <= kdist^2: relativa + absoluta proporcional as normas
# (erro do calculo ||q||^2 - 2 q.x + ||x||^2 em float64 do brute).
BOUND_REL_MARGIN = 1e-9
BOUND_NORM_MARGIN = 256.0 * np.finfo(np.float64).eps  # folga ~4x sobre o limite teorico (d = 21)
# LOF seguro: |d_(k+1) - d_k| <= LOF_TIE_RTOL * d_k => quase-empate na fronteira -> vizinhos do brute global.
LOF_TIE_RTOL = 1e-4


def _row_keys(X: np.ndarray) -> np.ndarray:
	"""Uma chave por linha (bytes da linha como np.void) para np.unique rapido e exato byte a byte."""
	Xc = np.ascontiguousarray(X)
	return Xc.view(np.dtype((np.void, Xc.dtype.itemsize * Xc.shape[1]))).reshape(-1)


def unique_rows(X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
	"""(U, inverse) com X == U[inverse]; U = linhas distintas (byte a byte) na ordem da primeira ocorrencia.

	Equivale a np.unique(X, axis=0, return_inverse=True) (a menos da ordem de U), ~6x mais rapido. Sem
	duplicatas devolve (X, None).
	"""
	n = int(X.shape[0])
	if n <= 1 or X.ndim != 2 or X.shape[1] == 0:
		return X, None
	_, first, inverse = np.unique(_row_keys(X), return_index=True, return_inverse=True)
	if first.size == n:
		return X, None
	rank = np.argsort(first, kind="stable")
	remap = np.empty(rank.size, dtype=np.intp)
	remap[rank] = np.arange(rank.size, dtype=np.intp)
	return X[first[rank]], remap[inverse.reshape(-1)]


def score_unique_rows(score_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> np.ndarray:
	"""score_fn so nas linhas distintas de X, expandido pelo inverso (identico a score_fn(X) linha a linha)."""
	U, inverse = unique_rows(X)
	scores = np.asarray(score_fn(U))
	return scores if inverse is None else scores[inverse]


def _concat_ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
	"""Indices [s0, s0+c0) + [s1, s1+c1) + ... concatenados (vetorizado)."""
	counts = np.asarray(counts, dtype=np.intp)
	total = int(counts.sum())
	if total == 0:
		return np.empty(0, dtype=np.intp)
	offsets = np.repeat(np.asarray(starts, dtype=np.intp) - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
	return np.arange(total, dtype=np.intp) + offsets


class EmbeddingBlockSearch:
	"""k vizinhos exatos (euclidiana, brute do sklearn) com poda por blocos de embedding. Ver o docstring do modulo."""

	def __init__(self, fit_X: np.ndarray, emb_start: int, metric: str = "euclidean", metric_kwargs: dict[str, Any] | None = None) -> None:
		if _ArgKmin is None:
			raise RuntimeError("sklearn sem ArgKmin: busca por blocos indisponivel")
		X = np.ascontiguousarray(fit_X)
		if X.ndim != 2 or not (0 < int(emb_start) < X.shape[1]):
			raise ValueError(f"emb_start invalido ({emb_start}) para matriz {X.shape}")
		self.fit_X = X
		self.emb_start = int(emb_start)
		self.metric = str(metric)
		self.metric_kwargs = dict(metric_kwargs or {})
		self.n_fit = int(X.shape[0])
		_, first, inverse = np.unique(_row_keys(X[:, self.emb_start :]), return_index=True, return_inverse=True)
		inverse = inverse.reshape(-1)
		order = np.argsort(inverse, kind="stable")
		# Linhas de treino agrupadas por par de embeddings (cada par contiguo, ordem original dentro do par).
		self.sorted_X = X[order]
		self.sorted_index = order.astype(np.intp, copy=False)
		self.counts = np.bincount(inverse, minlength=first.size).astype(np.intp)
		self.starts = np.concatenate(([0], np.cumsum(self.counts)[:-1])).astype(np.intp)
		self.emb = X[first, self.emb_start :].astype(np.float64)
		X64 = X.astype(np.float64)
		self.max_norm2 = float(np.max(np.einsum("ij,ij->i", X64, X64))) if self.n_fit else 0.0

	def _argkmin(self, Xq: np.ndarray, Y: np.ndarray, k: int, strategy: str = "auto") -> tuple[np.ndarray, np.ndarray]:
		# Mesma chamada de NearestNeighbors.kneighbors (algorithm="brute") do sklearn 1.7.2.
		return _ArgKmin.compute(X=Xq, Y=Y, k=k, metric=self.metric, metric_kwargs=self.metric_kwargs, strategy=strategy, return_distance=True)

	def brute_kneighbors(self, X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
		"""Brute global no treino inteiro, paralelo nas consultas (strategy="parallel_on_X").

		E o modo que kneighbors usa em lotes grandes (LOF_SCORE_BATCH_SIZE/KNN_SCORE_BATCH_SIZE): cada consulta
		percorre o treino na ordem original, entao empates exatos sao resolvidos como no score integral, qualquer
		que seja o numero de consultas passado aqui.
		"""
		return self._argkmin(np.ascontiguousarray(X), self.fit_X, int(k), strategy="parallel_on_X")

	def _search_group(
		self,
		X: np.ndarray,
		rows: np.ndarray,
		q_emb: np.ndarray,
		q_norm2: np.ndarray,
		k: int,
		dist: np.ndarray,
		ind: np.ndarray,
	) -> tuple[np.ndarray | None, int]:
		"""Resolve as consultas `rows` (mesmo par de embeddings) em dist/ind; devolve (linhas para o brute global, pares)."""
		de2 = ((self.emb - q_emb) ** 2).sum(axis=1)
		by = np.argsort(de2, kind="stable")
		de2_sorted = de2[by]
		csum = np.cumsum(self.counts[by])
		m = min(int(np.searchsorted(csum, max(k, PROVISIONAL_MIN_ROWS))) + 1, by.size)
		if int(csum[m - 1]) >= self.n_fit * FAR_FRACTION:
			return rows, 0
		idx0 = _concat_ranges(self.starts[by[:m]], self.counts[by[:m]])
		Xg = X[rows]
		d0, i0 = self._argkmin(Xg, self.sorted_X[idx0], k)
		evaluated = rows.size * idx0.size
		# Pares com ||emb(q) - emb(x)||^2 acima do limite nao contem linha mais proxima que a k-dist provisoria.
		bound = d0[:, -1] ** 2 * (1.0 + BOUND_REL_MARGIN) + BOUND_NORM_MARGIN * (q_norm2 + self.max_norm2)
		prefix = np.searchsorted(de2_sorted, bound, side="right")
		done = prefix <= m
		if done.any():
			dist[rows[done]] = d0[done]
			ind[rows[done]] = self.sorted_index[idx0[i0[done]]]
		rest = np.flatnonzero(~done)
		if rest.size == 0:
			return None, evaluated
		rest = rest[np.argsort(prefix[rest], kind="stable")]
		need = csum[prefix[rest] - 1]
		# As j primeiras consultas (prefixo crescente, ate FAR_FRACTION do treino) usam o recorte e as demais o
		# brute global; j minimiza copia do maior prefixo + pares avaliados + restantes * treino inteiro.
		j_max = int(np.searchsorted(need, self.n_fit * FAR_FRACTION, side="right"))
		j = 0
		if j_max > 0:
			j_all = np.arange(1, j_max + 1)
			cost = GATHER_COST * need[:j_max] + np.cumsum(need[:j_max]) + (rest.size - j_all) * float(self.n_fit)
			best = int(np.argmin(cost))
			if cost[best] < rest.size * float(self.n_fit):
				j = best + 1
		far = rows[rest[j:]] if j < rest.size else None
		if j == 0:
			return far, evaluated
		near = rest[:j]
		p_max = int(prefix[near[-1]])
		idx = _concat_ranges(self.starts[by[:p_max]], self.counts[by[:p_max]])
		Yg = self.sorted_X[idx]
		for c in range(0, near.size, QUERY_CHUNK):
			sel = near[c : c + QUERY_CHUNK]
			n_rows = int(csum[prefix[sel[-1]] - 1])
			d1, i1 = self._argkmin(Xg[sel], Yg[:n_rows], k)
			evaluated += sel.size * n_rows
			dist[rows[sel]] = d1
			ind[rows[sel]] = self.sorted_index[idx[i1]]
		return far, evaluated

	def kneighbors(self, X: np.ndarray, k: int, stats: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
		"""(distancias float64, indices em fit_X), ordenados por distancia, como kneighbors(X, k) do brute.

		Os grupos (pares de embeddings das consultas) sao resolvidos em paralelo por threads, cada chamada do brute
		com 1 thread OpenMP (muitas chamadas pequenas; regioes paralelas curtas custam caro quando ha disputa de
		CPU); as consultas que vao para o brute global sao pontuadas numa chamada so, com todas as threads.
		O numero de threads e o limite OpenMP vigente (threadpool_limits de quem chama). O resultado nao depende
		da ordem de execucao (cada grupo escreve so as proprias linhas).
		"""
		X = np.ascontiguousarray(X)
		n = int(X.shape[0])
		k = int(k)
		if k > self.n_fit:
			raise ValueError(f"k={k} > linhas de treino {self.n_fit}")
		dist = np.empty((n, k), dtype=np.float64)
		ind = np.empty((n, k), dtype=np.intp)
		evaluated = 0
		brute_rows: list[np.ndarray] = []
		n_groups = 0
		if n > 0:
			_, qfirst, qinverse = np.unique(_row_keys(X[:, self.emb_start :]), return_index=True, return_inverse=True)
			qinverse = qinverse.reshape(-1)
			qorder = np.argsort(qinverse, kind="stable")
			qsizes = np.bincount(qinverse, minlength=qfirst.size)
			qbounds = np.concatenate(([0], np.cumsum(qsizes)))
			q_emb = X[qfirst, self.emb_start :].astype(np.float64)
			X64 = X.astype(np.float64)
			norm2 = np.einsum("ij,ij->i", X64, X64)
			del X64
			n_groups = int(qfirst.size)
			groups = np.argsort(-qsizes, kind="stable")  # maiores primeiro (balanceamento entre threads)

			def _run(g: int) -> tuple[np.ndarray | None, int]:
				rows = qorder[qbounds[g] : qbounds[g + 1]]
				return self._search_group(X, rows, q_emb[g], norm2[rows], k, dist, ind)

			n_workers = max(1, min(int(_openmp_effective_n_threads()), n_groups))
			# BLAS em 1 thread durante a fase paralela (o proprio ArgKmin ja limita o BLAS a 1 em cada chamada;
			# fixar aqui evita que chamadas simultaneas restaurem o limite umas das outras).
			with threadpool_limits(limits=1, user_api="blas"):
				if n_workers == 1:
					with threadpool_limits(limits=1, user_api="openmp"):
						results = [_run(int(g)) for g in groups]
				else:
					with ThreadPoolExecutor(max_workers=n_workers, initializer=_single_openmp_thread) as executor:
						results = list(executor.map(_run, [int(g) for g in groups]))
			for far, count in results:
				evaluated += count
				if far is not None and far.size:
					brute_rows.append(far)
		n_brute = 0
		if brute_rows:
			far_rows = np.sort(np.concatenate(brute_rows))
			n_brute = int(far_rows.size)
			d2, i2 = self.brute_kneighbors(X[far_rows], k)
			dist[far_rows] = d2
			ind[far_rows] = i2
			evaluated += n_brute * self.n_fit
		if stats is not None:
			stats["pairs_evaluated"] = int(evaluated)
			stats["pairs_brute"] = int(n) * self.n_fit
			stats["rows_global_brute"] = n_brute
			stats["query_groups"] = n_groups
		return dist, ind


def _single_openmp_thread() -> None:
	"""Inicializador das threads da busca por blocos: OpenMP com 1 thread (limite por thread, nao restaurado)."""
	threading.current_thread()._argos_openmp_limit = threadpool_limits(limits=1, user_api="openmp")  # type: ignore[attr-defined]


def _uses_euclidean_brute(nn: Any) -> bool:
	"""NearestNeighbors ajustado com brute e metrica euclidiana densa (unico caso em que a busca por blocos vale)."""
	return (
		_ArgKmin is not None
		and getattr(nn, "_fit_method", None) == "brute"
		and getattr(nn, "effective_metric_", None) == "euclidean"
		and not getattr(nn, "effective_metric_params_", None)
		and isinstance(getattr(nn, "_fit_X", None), np.ndarray)
	)


def block_search_for(nn: Any, emb_start: int) -> EmbeddingBlockSearch | None:
	"""Indice por blocos para o NearestNeighbors/LOF ajustado; None quando nao aplicavel (arvore, outra metrica)."""
	if not _uses_euclidean_brute(nn):
		return None
	fit_X = nn._fit_X
	if fit_X.ndim != 2 or not (0 < int(emb_start) < fit_X.shape[1]):
		return None
	return EmbeddingBlockSearch(fit_X, emb_start, metric=nn.effective_metric_, metric_kwargs=nn.effective_metric_params_)


def _lof_scores_from_neighbors(model: Any, dtype: np.dtype, distances_X: np.ndarray, neighbors_indices_X: np.ndarray) -> np.ndarray:
	"""Mesmas contas de LocalOutlierFactor.score_samples (sklearn 1.7.2) depois do kneighbors."""
	if dtype == np.float32:
		distances_X = distances_X.astype(dtype, copy=False)
	X_lrd = model._local_reachability_density(distances_X, neighbors_indices_X)
	lrd_ratios_array = model._lrd[neighbors_indices_X] / X_lrd[:, np.newaxis]
	return -np.mean(lrd_ratios_array, axis=1)


def lof_score_samples(model: Any, X: np.ndarray, index: EmbeddingBlockSearch, stats: dict[str, Any] | None = None) -> np.ndarray:
	"""LocalOutlierFactor.score_samples (sklearn 1.7.2, novelty=True) com a busca de vizinhos por blocos.

	Variante segura: busca k+1 vizinhos; nas linhas com quase-empate na fronteira do k-esimo vizinho
	(|d_(k+1) - d_k| <= LOF_TIE_RTOL * d_k, onde outra linha de treino poderia entrar no lugar do k-esimo) os
	vizinhos vem do brute global (EmbeddingBlockSearch.brute_kneighbors, mesma resolucao de empates do score
	integral em lotes grandes). Nas demais o conjunto dos k vizinhos e o mesmo do brute e so a ordem de vizinhos
	com distancias empatadas pode mudar as medias em float32: diferenca de poucos ulp (medido: <= 4 ulp), sem
	mudar flags na pratica.
	"""
	k = int(model.n_neighbors_)
	X = np.ascontiguousarray(X)
	if X.shape[0] == 0 or k + 1 > index.n_fit:
		return np.asarray(model.score_samples(X))
	d, i = index.kneighbors(X, k + 1, stats=stats)
	risky = np.abs(d[:, k] - d[:, k - 1]) <= LOF_TIE_RTOL * np.maximum(d[:, k - 1], np.finfo(np.float64).tiny)
	scores = _lof_scores_from_neighbors(model, X.dtype, d[:, :k], np.ascontiguousarray(i[:, :k]))
	if risky.any():
		d_tie, i_tie = index.brute_kneighbors(X[risky], k)
		scores[risky] = _lof_scores_from_neighbors(model, X.dtype, d_tie, i_tie)
	if stats is not None:
		stats["tie_rows_fallback"] = int(risky.sum())
	return scores


def knn_decision_function(model: Any, X: np.ndarray, index: EmbeddingBlockSearch, stats: dict[str, Any] | None = None) -> np.ndarray:
	"""pyod KNN.decision_function (2.0.7) com a busca por blocos: as k menores distancias sao as do brute."""
	X = np.ascontiguousarray(X)
	if X.shape[0] == 0:
		return np.asarray(model.decision_function(X))
	dist, _ = index.kneighbors(X, int(model.n_neighbors), stats=stats)
	return np.asarray(model._get_dist_by_method(dist)).ravel()


__all__ = [
	"EmbeddingBlockSearch",
	"block_search_for",
	"knn_decision_function",
	"lof_score_samples",
	"score_unique_rows",
	"unique_rows",
]
