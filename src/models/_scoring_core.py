"""Nucleo de scoring picklavel para ECOD/COPOD (ECDF do treino) e HBOS (vetorizado).

Este modulo NUNCA deve ser executado como __main__: as classes vao para o joblib e o
nome do modulo (`models._scoring_core`) entra no pickle. Importar sempre como
`from models._scoring_core import EcdfOutlierScorer, HBOSVectorized`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import skew
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted

try:
	from pyod.models.hbos import HBOS as _PyodHBOS
except ImportError:  # pragma: no cover - pyod ausente ou fake parcial em testes
	_PyodHBOS = None


class EcdfOutlierScorer:
	"""ECOD/COPOD com ECDF calculada SOMENTE no treino (searchsorted em colunas ordenadas).

	Reproduz o pyod (ECOD/COPOD 2.0.7) no treino: para cada coluna j e amostra i,
	esquerda  F_l = #{x <= x_ij} / n, direita F_r = #{x >= x_ij} / n,
	U_l = -log F_l, U_r = -log F_r,
	U_skew = U_l se skew < 0, U_r se skew > 0 e U_l + U_r se skew == 0 (inclui coluna constante,
	em que skew() e NaN e e tratado como 0; formula do pyod: U_l * -sign(s - 1) + U_r * sign(s + 1)),
	ECOD  O = max(U_l, U_r, U_skew); COPOD O = max(U_skew, (U_l + U_r) / 2); score = soma_j O_ij.
	`threshold_ = percentile(decision_scores_, 100 * (1 - contamination))`.

	Em `decision_function(X)` a ECDF e a do treino, com piso de contagem 1 (probabilidade
	minima 1/n): o score de uma linha nao depende do lote nem do painel em que ela cai.
	"""

	def __init__(self, mode: str = "ecod", contamination: float = 0.1) -> None:
		if mode not in ("ecod", "copod"):
			raise ValueError(f"mode invalido: {mode!r} (esperado 'ecod' ou 'copod')")
		if not (0.0 < float(contamination) < 0.5):
			raise ValueError(f"contamination fora de (0, 0.5): {contamination}")
		self.mode = mode
		self.contamination = float(contamination)

	def fit(self, X: np.ndarray, y: Any = None) -> "EcdfOutlierScorer":
		X = check_array(X, dtype=np.float32, ensure_2d=True)
		n_train, n_features = X.shape
		if n_train < 2:
			raise ValueError("EcdfOutlierScorer exige ao menos 2 linhas de treino.")
		self.n_train_ = int(n_train)
		self.n_features_in_ = int(n_features)
		self.sorted_columns_ = np.sort(X, axis=0)
		# mesma regra do pyod: sinal da assimetria calculado no proprio X (float32)
		# skew() devolve NaN em coluna constante; tratar como assimetria 0 (U_skew = U_l + U_r),
		# o que reproduz os scores finitos do pyod nesse caso
		self.skew_sign_ = np.sign(np.nan_to_num(skew(X, axis=0), nan=0.0)).astype(np.float64)
		self.decision_scores_ = self.decision_function(X)
		self.threshold_ = float(np.percentile(self.decision_scores_, 100.0 * (1.0 - self.contamination)))
		self.labels_ = (self.decision_scores_ > self.threshold_).astype(int).ravel()
		return self

	def _probability_grid(self) -> np.ndarray:
		# identico ao pyod.utils.stat_models.column_ecdf: probabilidades linspace(1/n, 1, n)
		return np.linspace(1.0 / self.n_train_, 1.0, self.n_train_)

	def decision_function(self, X: np.ndarray) -> np.ndarray:
		if not all(hasattr(self, attr) for attr in ("sorted_columns_", "skew_sign_", "n_train_")):
			raise NotFittedError("EcdfOutlierScorer nao esta ajustado; chame fit(X) antes de decision_function.")
		X = check_array(X, dtype=np.float32, ensure_2d=True)
		if X.shape[1] != self.n_features_in_:
			raise ValueError(f"X tem {X.shape[1]} colunas; o modelo foi treinado com {self.n_features_in_}.")
		n = self.n_train_
		grid = self._probability_grid()
		n_rows = X.shape[0]
		scores = np.zeros(n_rows, dtype=np.float64)
		for j in range(self.n_features_in_):
			col = self.sorted_columns_[:, j]
			x = X[:, j]
			count_left = np.searchsorted(col, x, side="right")
			count_right = n - np.searchsorted(col, x, side="left")
			np.maximum(count_left, 1, out=count_left)
			np.maximum(count_right, 1, out=count_right)
			u_l = -np.log(grid[count_left - 1])
			u_r = -np.log(grid[count_right - 1])
			sk = float(self.skew_sign_[j])
			if not np.isfinite(sk):  # artefatos gravados antes da correcao do NaN de skew
				sk = 0.0
			u_skew = u_l * (-1.0 * np.sign(sk - 1.0)) + u_r * np.sign(sk + 1.0)
			if self.mode == "ecod":
				o = np.maximum(u_l, u_r)
				np.maximum(u_skew, o, out=o)
			else:
				o = np.maximum(u_skew, (u_l + u_r) / 2.0)
			scores += o
		return scores

	def predict(self, X: np.ndarray) -> np.ndarray:
		return (self.decision_function(X) > self.threshold_).astype(int)


def _hbos_feature_scores(x: np.ndarray, edges: np.ndarray, hist: np.ndarray, alpha: float, tol: float) -> np.ndarray:
	"""Versao vetorizada de uma coluna de `_calculate_outlier_scores[_auto]` do pyod."""
	out_score = np.log2(hist + alpha)
	n_bins = int(out_score.shape[0])
	min_score = float(np.min(out_score))
	bin_inds = np.digitize(x, edges, right=True)
	inner = np.clip(bin_inds - 1, 0, n_bins - 1)
	result = out_score[inner].astype(np.float64, copy=True)
	left = bin_inds == 0
	if left.any():
		dist = edges[0] - x[left]
		bin_width = edges[1] - edges[0]
		result[left] = np.where(dist <= bin_width * tol, out_score[0], min_score)
	right = bin_inds == n_bins + 1
	if right.any():
		dist = x[right] - edges[-1]
		bin_width = edges[-1] - edges[-2]
		result[right] = np.where(dist <= bin_width * tol, out_score[n_bins - 1], min_score)
	return result


if _PyodHBOS is not None:

	class HBOSVectorized(_PyodHBOS):
		"""pyod HBOS com `decision_function` vetorizada (np.digitize + np.where), numericamente
		identica a `_calculate_outlier_scores_auto`/`_calculate_outlier_scores` do pyod
		(modo 'auto' e inteiro), incluindo a regra de `tol` nas bordas e `min(log2(hist+alpha))`
		fora do range. `fit` e herdado do pyod."""

		def decision_function(self, X: np.ndarray) -> np.ndarray:
			check_is_fitted(self, ["hist_", "bin_edges_"])
			X = check_array(X)
			n_features = X.shape[1]
			is_auto = isinstance(self.n_bins, str) and self.n_bins.lower() == "auto"
			outlier_scores = np.zeros((X.shape[0], n_features), dtype=np.float64)
			for i in range(n_features):
				if is_auto:
					edges = np.asarray(self.bin_edges_[i])
					hist = np.asarray(self.hist_[i])
				else:
					edges = np.asarray(self.bin_edges_)[:, i]
					hist = np.asarray(self.hist_)[:, i]
				outlier_scores[:, i] = _hbos_feature_scores(X[:, i], edges, hist, self.alpha, self.tol)
			# invert_order(method="multiplication") do pyod
			return np.sum(outlier_scores, axis=1).ravel() * -1

else:  # pragma: no cover

	class HBOSVectorized:  # type: ignore[no-redef]
		"""Placeholder quando pyod nao esta disponivel: falha com mensagem clara ao instanciar."""

		def __init__(self, *args: Any, **kwargs: Any) -> None:
			raise ImportError("Dependencia ausente: pyod (pyod.models.hbos). Instale com 'pip install pyod'.")
