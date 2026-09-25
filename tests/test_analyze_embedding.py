import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

import analyze_embedding as emb


class TestEmbeddingSize(unittest.TestCase):
	def _sample_df(self) -> pd.DataFrame:
		return pd.DataFrame(
			{
				"no_conta_5d": ["10000", "10000", "10000", "20000", "20000", "30000"],
				"area_depto": ["ADM", "ADM", "ADM", "FIN", "FIN", "FIN"],
				"data_lancto": pd.to_datetime([
					"2026-01-01",
					"2026-01-02",
					"2026-01-03",
					"2026-01-01",
					"2026-01-03",
					"2026-01-02",
				]),
				"no_doc": ["1", "2", "3", "4", "5", "6"],
				"mont_mi_z": [0.0, 0.1, 0.2, 1.0, 1.2, 2.0],
				"tipo_doc_hot": [1, 0, 1, 1, 0, 1],
				"sin_data": [0.0, 0.1, 0.2, 0.4, 0.5, 0.7],
				"cos_data": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
				"dias_ultimo": [0, 1, 1, 0, 2, 0],
				"e_primeiro": [1, 0, 0, 1, 0, 1],
				"log1p_var_median_3m": [0.0, 0.1, 0.2, 0.6, 0.8, 1.0],
			}
		)

	def test_compute_entity_profiles_shapes_and_exclusions(self):
		df = self._sample_df()
		profiles, ids, excluded = emb._compute_entity_profiles(
			df=df,
			group_col="no_conta_5d",
			scalar_features=emb.SCALAR_FEATURES,
			min_lancamentos=2,
		)
		self.assertEqual(profiles.shape[1], 15)
		self.assertEqual(len(ids), 2)
		self.assertEqual(set(ids), {"10000", "20000"})
		self.assertEqual(excluded, ["30000"])

	def test_feature_map_independent_of_row_order(self):
		"""Itens 6/33: a analise usa os perfis do treino (ordem canonica): linhas embaralhadas -> mesmo feature map."""
		rng = np.random.default_rng(0)
		n = 240
		df = pd.DataFrame({
			"no_conta_5d": np.repeat([f"{i:05d}" for i in (7, 3, 9, 1, 5, 2, 8, 4)], 30),
			"area_depto": "ADM",
			**{c: rng.normal(size=n) for c in emb.SCALAR_FEATURES},
		})
		maps = []
		for seed in (None, 1, 2):
			d = df if seed is None else df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
			profiles, ids, _ = emb._compute_entity_profiles(d, "no_conta_5d", emb.SCALAR_FEATURES, 5)
			fm, _ = emb._build_ik_feature_map(profiles, 64, 4, 67)
			maps.append((ids, fm))
		self.assertEqual(maps[0][0], sorted(maps[0][0]))
		for ids, fm in maps[1:]:
			self.assertEqual(ids, maps[0][0])
			self.assertTrue(np.array_equal(fm, maps[0][1]))

	def test_build_ik_feature_map_degenerate_columns_are_point_five(self):
		profiles = np.ones((8, 15), dtype=np.float32)
		fm, partitions = emb._build_ik_feature_map(
			profiles=profiles,
			n_estimators=20,
			psi=4,
			random_state=42,
		)
		self.assertEqual(fm.shape, (8, 20))
		self.assertEqual(len(partitions), 20)
		self.assertTrue(np.allclose(fm, 0.5))
		self.assertTrue(all(int(ref_side) == -1 for _, _, ref_side in partitions))

	def test_effective_k_candidates_filters_by_n_entities(self):
		eff = emb._effective_k_candidates([3, 5, 7, 10], n_entities=8, n_estimators=200)
		self.assertEqual(eff, [3, 5, 7])

	def test_effective_k_candidates_also_respects_n_estimators(self):
		eff = emb._effective_k_candidates([3, 5, 7, 10], n_entities=20, n_estimators=7)
		self.assertEqual(eff, [3, 5, 7])

	def test_effective_k_candidates_fallback_small_entities(self):
		eff = emb._effective_k_candidates([3, 5, 7, 10], n_entities=3, n_estimators=200)
		self.assertEqual(eff, [2])

	def test_criterion_variance_returns_candidate_elbow(self):
		rng = np.random.default_rng(42)
		fm = rng.integers(0, 2, size=(120, 60), dtype=np.int8).astype(np.float32)
		ks = [3, 5, 7, 10, 12]
		out = emb._criterion_variance(fm, ks, random_state=42)
		self.assertIn(out["elbow_k"], ks)
		self.assertEqual(len(out["cumvar"]), len(ks))
		self.assertEqual(len(out["delta"]), len(ks))

	def test_criterion_knn_overlap_returns_expected_structure(self):
		rng = np.random.default_rng(42)
		fm = rng.integers(0, 2, size=(300, 80), dtype=np.int8).astype(np.float32)
		ks = [3, 5, 7, 10]
		out = emb._criterion_knn_overlap(
			feature_map=fm,
			k_candidates=ks,
			sample_size=120,
			n_neighbors=10,
			random_state=42,
		)
		self.assertIn(out["elbow_k"], ks)
		self.assertEqual(len(out["overlap_at_10"]), len(ks))
		self.assertEqual(len(out["deltas_raw"]), len(ks) - 1)
		self.assertTrue(0 <= out["sample_size_used"] <= 120)
		self.assertTrue(0 <= out["n_neighbors_used"] <= 10)

	def test_consensus_elbow_uses_max_when_divergent(self):
		out = emb._consensus_elbow(
			variance={"elbow_k": 12},
			knn={"elbow_k": 15},
		)
		self.assertEqual(out["consensus"], 15)

	def test_save_decisions_template_uses_global_recommendation(self):
		analysis = {
			"accounts": {
				"quality_metrics_at_consensus": {
					"cumvar": 0.66,
					"overlap_at_10": 0.51,
				}
			},
			"recommendation": {
				"accounts_elbow_consensus": 15,
				"units_elbow_consensus": 12,
				"ik_embedding_dim_suggested": 15,
				"rule_used": "max(account_elbow_consensus, unit_elbow_consensus)",
			}
		}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			old_dir = emb.OUTPUT_DIR
			try:
				emb.OUTPUT_DIR = tmp
				path = emb._save_decisions_template(analysis, "20260315_120000")
			finally:
				emb.OUTPUT_DIR = old_dir

			payload = __import__("json").loads(path.read_text(encoding="utf-8-sig"))
			self.assertEqual(payload["ik_embedding_dim"], 15)
			self.assertEqual(payload["_metadata"]["approved"], False)
			analysis_file = Path(payload["_metadata"]["analysis_file"])
			self.assertTrue(analysis_file.is_absolute())
			self.assertEqual(analysis_file, (tmp / "embedding_size_analysis_20260315_120000.json").resolve())
			self.assertIn("cumvar=0.66", payload["justification"])
			self.assertIn("overlap@10=0.51", payload["justification"])

	def test_load_panel_raises_on_missing_file(self):
		import train_embedding_ik as trn

		with patch.object(trn, "PANEL_TRAIN_PATH", Path("/nonexistent/path/panel.parquet")):
			with self.assertRaises(FileNotFoundError):
				emb._load_panel()

	def test_prepare_reference_keys_basic_string_columns(self):
		df = self._sample_df()
		out = emb._prepare_reference_keys(df)
		self.assertEqual(out["no_conta_5d"].dtype, object)
		self.assertEqual(out["area_depto"].dtype, object)
		# None-like values replaced with "AUTO"
		self.assertNotIn(None, out["area_depto"].tolist())

	def test_shared_functions_come_from_train_embedding_ik(self):
		"""Verifica que a analise usa exatamente as funcoes e limiares do treino (sem duplicacao)."""
		import train_embedding_ik as trn

		self.assertIs(emb._load_panel, trn._load_panel)
		self.assertIs(emb._prepare_reference_keys, trn._prepare_reference_keys)
		self.assertIs(emb._check_informative_map, trn._check_informative_map)
		self.assertIs(emb._knn_membership, trn._knn_membership)
		self.assertIs(emb._compute_entity_profiles, trn._compute_entity_profiles)
		self.assertIs(emb._build_ik_feature_map, trn._build_ik_feature_map)
		self.assertIs(emb._resolve_psi, trn._resolve_psi)
		self.assertIs(emb._center_feature_map, trn._center_feature_map)
		self.assertEqual(emb.SCALAR_FEATURES, trn.SCALAR_FEATURES)
		self.assertEqual(emb.CUMVAR_MIN, trn.CUMVAR_MIN)
		self.assertEqual(emb.OVERLAP_MIN, trn.OVERLAP_MIN)

	def test_prepare_reference_keys_raises_when_feature_missing(self):
		"""Verifica que painel sem feature obrigatoria falha (sem fallback silencioso)."""
		df = self._sample_df().drop(columns=["log1p_var_median_3m"])
		with self.assertRaises(KeyError):
			emb._prepare_reference_keys(df)

	def test_criterion_variance_elbow_is_max_curvature(self):
		"""Verifica que o elbow por variancia usa argmax da 2a diferenca (joelho da curva)."""
		singular = np.array([1.0, 0.95, 0.90, 0.30, 0.28, 0.26, 0.24, 0.22, 0.20, 0.18], dtype=np.float64)

		class _FakeSVD:
			def __init__(self, n_components, random_state=None):
				self.n = int(n_components)

			def fit(self, X):
				self.singular_values_ = singular[: self.n]
				ratio = singular[: self.n] ** 2
				self.explained_variance_ratio_ = ratio / ratio.sum()
				return self

		ks = [3, 4, 5, 7, 10]
		with patch.object(emb, "TruncatedSVD", _FakeSVD):
			out = emb._criterion_variance(np.ones((20, 10), dtype=np.float32), ks, random_state=42)
		# d2 = diff(diff(s)) e maximo em i=2 -> k = 4 (queda 0.90 -> 0.30)
		self.assertEqual(out["elbow_k"], 4)

	def test_moving_average_3_empty_returns_empty(self):
		result = emb._moving_average_3(np.array([], dtype=np.float64))
		self.assertEqual(result.size, 0)

	def test_moving_average_3_normal_array(self):
		arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
		result = emb._moving_average_3(arr)
		self.assertEqual(result.shape, arr.shape)
		# Middle element should be average of 2,3,4 = 3.0
		self.assertAlmostEqual(float(result[2]), 3.0, places=6)

	def test_criterion_knn_overlap_degenerate_map_is_undefined(self):
		"""Mapa com distancias todas iguais: overlap NaN (nao um valor alto vindo da ordem de desempate)."""
		fm = np.full((40, 30), 0.5, dtype=np.float32)
		out = emb._criterion_knn_overlap(fm, [3, 5], sample_size=100, n_neighbors=10, random_state=42)
		self.assertTrue(all(np.isnan(x) for x in out["overlap_at_10"]))
		self.assertTrue(all(np.isnan(x) for x in out["overlap_at_1"]))
		block = emb._build_entity_block(
			n_total=40, n_included=40, n_excluded=0,
			var={"k_candidates": [3, 5], "cumvar": [0.9, 0.95], "elbow_k": 3},
			knn=out,
		)
		self.assertFalse(block["quality_ok"])

	def test_criterion_knn_overlap_full_rank_reaches_one(self):
		"""Com k igual ao posto do mapa a vizinhanca e preservada (overlap 1 com empates tratados)."""
		rng = np.random.default_rng(1)
		fm = rng.integers(0, 2, size=(6, 40)).astype(np.float32)
		out = emb._criterion_knn_overlap(fm, [2, 5], sample_size=100, n_neighbors=3, random_state=42)
		self.assertAlmostEqual(out["overlap_at_10"][-1], 1.0, places=9)

	def test_main_raises_on_degenerate_map(self):
		"""psi = 1 (todas as particoes degeneradas) -> ValueError, como no treino."""
		rng = np.random.default_rng(0)
		n = 600
		df = pd.DataFrame({
			"no_conta_5d": np.repeat([f"{i:03d}" for i in range(60)], 10),
			"area_depto": rng.choice(["A", "B", "C", "D"], n),
			**{c: rng.normal(size=n) for c in emb.SCALAR_FEATURES},
		})
		with tempfile.TemporaryDirectory() as tmpdir:
			with (
				patch.object(emb, "OUTPUT_DIR", Path(tmpdir)),
				patch.object(emb, "_load_panel", return_value=df),
				patch.object(emb, "IK_PSI", 1),
				patch.object(emb, "IK_MIN_LANCAMENTOS", 5),
			):
				with self.assertRaisesRegex(ValueError, "feature map IK constante"):
					emb.main()
			self.assertEqual(list(Path(tmpdir).iterdir()), [])

	def test_get_metric_at_k_found(self):
		metric = {"k_candidates": [3, 5, 7], "cumvar": [0.4, 0.6, 0.8]}
		result = emb._get_metric_at_k(metric, "cumvar", 5)
		assert result is not None
		self.assertAlmostEqual(result, 0.6, places=6)

	def test_get_metric_at_k_not_found_returns_none(self):
		metric = {"k_candidates": [3, 5], "cumvar": [0.4, 0.6]}
		result = emb._get_metric_at_k(metric, "cumvar", 10)
		self.assertIsNone(result)

	def test_get_metric_at_k_missing_list_returns_none(self):
		result = emb._get_metric_at_k({}, "cumvar", 5)
		self.assertIsNone(result)

	def test_consensus_elbow_both_none(self):
		out = emb._consensus_elbow({"elbow_k": None}, {"elbow_k": None})
		self.assertIsNone(out["consensus"])

	def test_consensus_elbow_variance_none_uses_knn(self):
		out = emb._consensus_elbow({"elbow_k": None}, {"elbow_k": 7})
		self.assertEqual(out["consensus"], 7)
		self.assertIsNone(out["variance_elbow"])

	def test_consensus_elbow_knn_none_uses_variance(self):
		out = emb._consensus_elbow({"elbow_k": 5}, {"elbow_k": None})
		self.assertEqual(out["consensus"], 5)
		self.assertIsNone(out["knn_elbow"])

	def test_build_entity_block_quality_ok_when_thresholds_met(self):
		k_candidates = [3, 5, 7]
		var = {
			"k_candidates": k_candidates,
			"cumvar": [0.40, 0.65, 0.75],
			"delta": [0.20, 0.25, 0.10],
			"singular_normalized": [1.0, 0.8, 0.6],
			"elbow_k": 5,
			"elbow_cumvar": 0.65,
		}
		knn = {
			"k_candidates": k_candidates,
			"overlap_at_10": [0.30, 0.50, 0.60],
			"overlap_at_5": [0.30, 0.50, 0.60],
			"overlap_at_1": [0.30, 0.50, 0.60],
			"deltas_raw": [0.20, 0.10],
			"elbow_k": 5,
			"sample_size_used": 50,
			"n_neighbors_used": 10,
		}
		block = emb._build_entity_block(n_total=20, n_included=15, n_excluded=5, var=var, knn=knn)
		self.assertEqual(block["n_total"], 20)
		self.assertEqual(block["n_included"], 15)
		self.assertEqual(block["n_excluded_rare"], 5)
		self.assertEqual(block["elbow_consensus"], 5)
		self.assertTrue(block["quality_ok"])
		self.assertAlmostEqual(block["quality_metrics_at_consensus"]["cumvar"], 0.65, places=6)
		self.assertAlmostEqual(block["quality_metrics_at_consensus"]["overlap_at_10"], 0.50, places=6)

	def test_build_entity_block_quality_not_ok_when_below_thresholds(self):
		k_candidates = [3]
		var = {
			"k_candidates": k_candidates,
			"cumvar": [0.30],
			"delta": [0.30],
			"singular_normalized": [1.0],
			"elbow_k": 3,
			"elbow_cumvar": 0.30,
		}
		knn = {
			"k_candidates": k_candidates,
			"overlap_at_10": [0.20],
			"overlap_at_5": [0.20],
			"overlap_at_1": [0.20],
			"deltas_raw": [],
			"elbow_k": 3,
			"sample_size_used": 10,
			"n_neighbors_used": 5,
		}
		block = emb._build_entity_block(n_total=10, n_included=8, n_excluded=2, var=var, knn=knn)
		self.assertFalse(block["quality_ok"])

	def test_save_analysis_json_writes_readable_file(self):
		import json as _json

		analysis = {"generated_at": "2026-01-01T00:00:00", "accounts": {}, "units": {}}
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			old_dir = emb.OUTPUT_DIR
			try:
				emb.OUTPUT_DIR = tmp
				path = emb._save_analysis_json(analysis, "20260101_000000")
			finally:
				emb.OUTPUT_DIR = old_dir
			self.assertTrue(path.exists())
			loaded = _json.loads(path.read_text(encoding="utf-8"))
		self.assertEqual(loaded["generated_at"], "2026-01-01T00:00:00")

	def test_plot_variance_panel_returns_nonempty_base64(self):
		criterion = {
			"k_candidates": [3, 5, 7],
			"cumvar": [0.4, 0.6, 0.8],
			"delta": [0.2, 0.2, 0.2],
			"elbow_k": 5,
		}
		result = emb._plot_variance_panel("Contas", criterion)
		self.assertIsInstance(result, str)
		self.assertGreater(len(result), 100)

	def test_plot_knn_panel_returns_nonempty_base64(self):
		criterion = {
			"k_candidates": [3, 5, 7],
			"overlap_at_10": [0.3, 0.5, 0.6],
			"overlap_at_5": [0.3, 0.5, 0.6],
			"overlap_at_1": [0.2, 0.4, 0.5],
			"elbow_k": 5,
		}
		result = emb._plot_knn_panel("Areas", criterion)
		self.assertIsInstance(result, str)
		self.assertGreater(len(result), 100)

	def test_criterion_variance_empty_feature_map_returns_none_elbow(self):
		result = emb._criterion_variance(np.empty((0, 15), dtype=np.float32), [3, 5], random_state=42)
		self.assertIsNone(result["elbow_k"])
		self.assertEqual(result["k_candidates"], [])

	def test_criterion_knn_overlap_few_entities_returns_zeros(self):
		fm = np.ones((2, 10), dtype=np.float32)
		result = emb._criterion_knn_overlap(fm, [3, 5, 7], sample_size=100, n_neighbors=10, random_state=42)
		self.assertEqual(result["overlap_at_10"], [0.0, 0.0, 0.0])
		self.assertEqual(result["n_neighbors_used"], 0)

	def test_main_happy_path_with_mocked_pipeline(self):
		df = self._sample_df()
		var = {
			"k_candidates": [3, 5],
			"cumvar": [0.56, 0.62],
			"delta": [0.12, 0.06],
			"singular_normalized": [1.0, 0.8],
			"elbow_k": 5,
			"elbow_cumvar": 0.62,
		}
		knn = {
			"k_candidates": [3, 5],
			"overlap_at_10": [0.41, 0.47],
			"overlap_at_5": [0.39, 0.45],
			"overlap_at_1": [0.20, 0.30],
			"deltas_raw": [0.06],
			"elbow_k": 5,
			"sample_size_used": 10,
			"n_neighbors_used": 5,
		}

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with (
				patch.object(emb, "OUTPUT_DIR", tmp),
				patch.object(emb, "_load_panel", return_value=df),
				patch.object(emb, "_compute_entity_profiles", side_effect=[(np.ones((3, 15), dtype=np.float32), ["10000", "20000"], ["30000"]), (np.ones((2, 15), dtype=np.float32), ["ADM", "FIN"], ["AUTO"])]),
				patch.object(emb, "_build_ik_feature_map", side_effect=[(np.eye(3, 20, dtype=np.float32), [(0, 0.5, 1)] * 20), (np.eye(2, 20, dtype=np.float32), [(0, 0.5, 1)] * 20)]),
				patch.object(emb, "_effective_k_candidates", return_value=[3, 5]),
				patch.object(emb, "_criterion_variance", return_value=var),
				patch.object(emb, "_criterion_knn_overlap", return_value=knn),
			):
				emb.main()

			analysis_files = [p for p in tmp.iterdir() if p.name.startswith("embedding_size_analysis_")]
			self.assertEqual(len(analysis_files), 1)
			analysis = __import__("json").loads(analysis_files[0].read_text(encoding="utf-8"))
			params = analysis["params"]
			# psi resolvido por tipo de entidade: 2 contas e 2 areas incluidas -> _resolve_psi(IK_PSI, 2)
			self.assertEqual(params["psi_effective_accounts"], emb._resolve_psi(emb.IK_PSI, 2))
			self.assertEqual(params["psi_effective_units"], emb._resolve_psi(emb.IK_PSI, 2))
			self.assertEqual(params["psi_config"], float(emb.IK_PSI))
			self.assertEqual(params["psi_min"], emb.IK_PSI_MIN)
			self.assertIn("painel_test_path", analysis)
			self.assertTrue(params["svd_centered"])

