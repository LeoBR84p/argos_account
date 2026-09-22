import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import train_embedding_ik as trn


class TestTrainIsolationKernelEmbeddings(unittest.TestCase):
    def _build_panel(self) -> pd.DataFrame:
        rows = 48
        return pd.DataFrame(
            {
                "no_conta_5d": ["A001"] * 24 + ["B002"] * 24,
                "area_depto": ["FIN"] * 16 + ["OPS"] * 16 + ["FIN"] * 16,
                "mont_mi_z": np.linspace(-2.0, 2.0, rows),
                "tipo_doc_hot": np.where(np.arange(rows) % 2 == 0, 1.0, 0.0),
                "sin_data": np.sin(np.linspace(0.0, 4.0, rows)),
                "cos_data": np.cos(np.linspace(0.0, 4.0, rows)),
                "dias_ultimo": np.mod(np.arange(rows), 7).astype(float),
                "e_primeiro": np.where(np.arange(rows) % 12 == 0, 1.0, 0.0),
                "log1p_var_median_3m": np.log1p(np.mod(np.arange(rows), 5).astype(float)),
            }
        )

    def test_train_pipeline_writes_dicts_and_meta(self) -> None:
        panel_df = self._build_panel()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            panel_path = tmp / "painel_train.parquet"
            account_dict_path = tmp / "dict_account_ik.json"
            unit_dict_path = tmp / "dict_unit_ik.json"
            meta_path = tmp / "ik_meta.json"
            models_dir = tmp / "models"

            panel_df.to_parquet(panel_path)

            with (
                patch.object(trn, "PANEL_TRAIN_PATH", panel_path),
                patch.object(trn, "IK_ACCOUNT_DICT_PATH", account_dict_path),
                patch.object(trn, "IK_UNIT_DICT_PATH", unit_dict_path),
                patch.object(trn, "IK_META_PATH", meta_path),
                patch.object(trn, "MODELS_DIR", models_dir),
                patch.object(trn, "IK_EMBEDDING_DIM", 5),
                patch.object(trn, "IK_N_ESTIMATORS", 32),
                patch.object(trn, "IK_PSI", 8),
                patch.object(trn, "IK_MIN_LANCAMENTOS", 2),
            ):
                trn.main()

            self.assertTrue(account_dict_path.exists())
            self.assertTrue(unit_dict_path.exists())
            self.assertTrue(meta_path.exists())

            account_payload = json.loads(account_dict_path.read_text(encoding="utf-8-sig"))
            unit_payload = json.loads(unit_dict_path.read_text(encoding="utf-8-sig"))
            meta_payload = json.loads(meta_path.read_text(encoding="utf-8-sig"))

            self.assertEqual(account_payload["embedding_type"], "isolation_kernel")
            self.assertEqual(unit_payload["embedding_type"], "isolation_kernel")
            self.assertEqual(account_payload["embedding_dim"], 5)
            self.assertEqual(unit_payload["embedding_dim"], 5)

            self.assertIn("category_to_vector", account_payload)
            self.assertIn("category_to_vector", unit_payload)
            self.assertIn(trn.OOV_TOKEN, account_payload["category_to_vector"])
            self.assertIn(trn.AUTO_TOKEN, account_payload["category_to_vector"])
            self.assertIn(trn.OOV_TOKEN, unit_payload["category_to_vector"])
            self.assertIn(trn.AUTO_TOKEN, unit_payload["category_to_vector"])

            self.assertIn("accounts", meta_payload)
            self.assertIn("units", meta_payload)
            self.assertEqual(meta_payload["accounts"]["n_included"], 2)
            self.assertGreaterEqual(meta_payload["units"]["n_included"], 1)

            # psi efetivo persistido (IK_PSI=8 absoluto -> 8), config e centralizacao
            for payload in (account_payload, unit_payload):
                self.assertEqual(payload["ik_meta"]["psi_config"], 8.0)
                self.assertEqual(payload["ik_meta"]["psi_effective"], 8)
                self.assertTrue(payload["ik_meta"]["svd_centered"])
                self.assertEqual(payload["fill_values"]["dias_ultimo"], -1.0)
                self.assertEqual(payload["fill_values"]["mont_mi_z"], 0.0)
                self.assertNotIn("psi", payload["ik_meta"])
            self.assertEqual(meta_payload["config"]["psi_config"], 8.0)
            self.assertEqual(meta_payload["config"]["psi_effective_accounts"], 8)
            self.assertEqual(meta_payload["config"]["psi_effective_units"], 8)
            self.assertEqual(meta_payload["accounts"]["psi_effective"], 8)
            self.assertEqual(meta_payload["units"]["psi_effective"], 8)
            self.assertTrue(meta_payload["config"]["svd_centered"])
            self.assertEqual(meta_payload["config"]["fill_values"]["dias_ultimo"], -1.0)

    def test_psi_resolved_per_entity_type(self) -> None:
        """Verifica que psi fracionario usa o n de contas para contas e o n de areas para areas."""
        rows = 40
        panel_df = pd.DataFrame(
            {
                "no_conta_5d": ["A001"] * 10 + ["B002"] * 10 + ["C003"] * 10 + ["D004"] * 10,
                "area_depto": ["FIN"] * 20 + ["OPS"] * 20,
                "mont_mi_z": np.linspace(-2.0, 2.0, rows),
                "tipo_doc_hot": np.where(np.arange(rows) % 2 == 0, 1.0, 0.0),
                "sin_data": np.sin(np.linspace(0.0, 4.0, rows)),
                "cos_data": np.cos(np.linspace(0.0, 4.0, rows)),
                "dias_ultimo": np.mod(np.arange(rows), 7).astype(float),
                "e_primeiro": np.where(np.arange(rows) % 12 == 0, 1.0, 0.0),
                "log1p_var_median_3m": np.log1p(np.mod(np.arange(rows), 5).astype(float)),
            }
        )
        seen_psi: list[int] = []
        original = trn._build_ik_feature_map

        def _spy(profiles, n_estimators, psi, random_state):
            seen_psi.append(int(psi))
            return original(profiles, n_estimators, psi, random_state)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            panel_path = tmp / "painel_train.parquet"
            panel_df.to_parquet(panel_path)
            with (
                patch.object(trn, "PANEL_TRAIN_PATH", panel_path),
                patch.object(trn, "IK_ACCOUNT_DICT_PATH", tmp / "dict_account_ik.json"),
                patch.object(trn, "IK_UNIT_DICT_PATH", tmp / "dict_unit_ik.json"),
                patch.object(trn, "IK_META_PATH", tmp / "ik_meta.json"),
                patch.object(trn, "MODELS_DIR", tmp / "models"),
                patch.object(trn, "IK_EMBEDDING_DIM", 2),
                patch.object(trn, "IK_N_ESTIMATORS", 16),
                patch.object(trn, "IK_PSI", 0.5),
                patch.object(trn, "IK_MIN_LANCAMENTOS", 2),
                patch.object(trn, "_build_ik_feature_map", side_effect=_spy),
            ):
                trn.main()
            meta = json.loads((tmp / "ik_meta.json").read_text(encoding="utf-8-sig"))

        # 4 contas -> psi=2; 2 areas -> psi=1 (antes: max(n_contas, n_areas) para ambos)
        self.assertEqual(seen_psi, [2, 1])
        self.assertEqual(meta["config"]["psi_effective_accounts"], 2)
        self.assertEqual(meta["config"]["psi_effective_units"], 1)
        self.assertEqual(meta["config"]["psi_config"], 0.5)

    def test_save_dict_does_not_overwrite_learned_auto(self) -> None:
        """Verifica que AUTO aprendido mantem o vetor proprio e OOV recebe o centroide."""
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        centroid = trn._compute_centroid(embeddings)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "dict.json"
            trn._save_dict(
                embeddings=embeddings,
                entity_ids=[trn.AUTO_TOKEN, "FIN"],
                centroid=centroid,
                embedding_dim=2,
                quality={"svd_explained_variance": 1.0, "knn_overlap_at_10": 1.0, "quality_ok": True},
                n_excluded=0,
                psi_effective=3,
                output_path=out,
            )
            payload = json.loads(out.read_text(encoding="utf-8-sig"))
        vec = payload["category_to_vector"]
        self.assertEqual(vec[trn.AUTO_TOKEN], [1.0, 2.0])
        self.assertEqual(vec[trn.OOV_TOKEN], trn._vec_to_list(centroid))
        self.assertEqual(payload["ik_meta"]["psi_effective"], 3)

    def test_save_dict_auto_absent_gets_centroid(self) -> None:
        """Verifica que AUTO ausente do treino recebe o centroide (fallback)."""
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        centroid = trn._compute_centroid(embeddings)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "dict.json"
            trn._save_dict(
                embeddings=embeddings,
                entity_ids=["X", "Y"],
                centroid=centroid,
                embedding_dim=2,
                quality={"svd_explained_variance": 1.0, "knn_overlap_at_10": 1.0, "quality_ok": True},
                n_excluded=0,
                psi_effective=3,
                output_path=out,
            )
            payload = json.loads(out.read_text(encoding="utf-8-sig"))
        self.assertEqual(payload["category_to_vector"][trn.AUTO_TOKEN], trn._vec_to_list(centroid))

    def test_center_feature_map_and_svd_equivalent_to_pca(self) -> None:
        """Verifica centralizacao por coluna e que a variancia explicada bate com PCA."""
        from sklearn.decomposition import PCA

        rng = np.random.default_rng(7)
        fm = rng.integers(0, 2, size=(60, 20)).astype(np.float32)
        centered = trn._center_feature_map(fm)
        np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=1e-12)
        # invariante a deslocamento constante das colunas
        np.testing.assert_allclose(trn._center_feature_map(fm + 5.0), centered, atol=1e-6)

        _, cumvar, _ = trn._fit_svd(fm, 4, 42)
        pca_cumvar = float(PCA(n_components=4, svd_solver="full").fit(fm.astype(np.float64)).explained_variance_ratio_.sum())
        self.assertAlmostEqual(cumvar, pca_cumvar, places=6)

    def test_compute_entity_profiles_fills_dias_ultimo_with_minus_one(self) -> None:
        """Verifica a politica de NaN dos modelos (dias_ultimo -> -1.0; demais -> 0.0) nos perfis."""
        df = pd.DataFrame(
            {
                "no_conta_5d": ["A"] * 3,
                "area_depto": ["FIN"] * 3,
                "mont_mi_z": [np.nan, 1.0, 1.0],
                "tipo_doc_hot": [0.0, 0.0, 0.0],
                "sin_data": [0.0, 0.0, 0.0],
                "cos_data": [0.0, 0.0, 0.0],
                "dias_ultimo": [np.nan, 1.0, 1.0],
                "e_primeiro": [1.0, 0.0, 0.0],
                "log1p_var_median_3m": [0.0, 0.0, 0.0],
            }
        )
        profiles, ids, _ = trn._compute_entity_profiles(df, "no_conta_5d", trn.SCALAR_FEATURES, 1)
        self.assertEqual(ids, ["A"])
        idx_dias = trn.SCALAR_FEATURES.index("dias_ultimo")
        idx_mont = trn.SCALAR_FEATURES.index("mont_mi_z")
        self.assertAlmostEqual(float(profiles[0, idx_dias]), (-1.0 + 1.0 + 1.0) / 3.0, places=6)
        self.assertAlmostEqual(float(profiles[0, idx_mont]), (0.0 + 1.0 + 1.0) / 3.0, places=6)
        self.assertEqual(trn.FILL_VALUES["dias_ultimo"], -1.0)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


class TestResolvePsi(unittest.TestCase):
	def test_negative_raises(self):
		with self.assertRaises(ValueError):
			trn._resolve_psi(-1, 100)

	def test_zero_raises(self):
		with self.assertRaises(ValueError):
			trn._resolve_psi(0, 100)

	def test_integer_absolute(self):
		result = trn._resolve_psi(8, 100)
		self.assertEqual(result, 8)

	def test_fraction_of_n_entities(self):
		result = trn._resolve_psi(0.5, 100)
		self.assertEqual(result, 50)

	def test_fraction_small_n(self):
		result = trn._resolve_psi(0.1, 10)
		self.assertEqual(result, 1)

	def test_float_that_rounds_to_integer(self):
		result = trn._resolve_psi(8.0, 100)
		self.assertEqual(result, 8)


class TestMainRaisesWhenPanelMissing(unittest.TestCase):
	def test_raises_file_not_found(self):
		with patch.object(trn, "PANEL_TRAIN_PATH", Path("/nonexistent/painel_train.parquet")):
			with self.assertRaises(FileNotFoundError):
				trn.main()


class TestLoadPanel(unittest.TestCase):
	def test_raises_when_panel_missing(self):
		with patch.object(trn, "PANEL_TRAIN_PATH", Path("/nonexistent/file.parquet")):
			with self.assertRaises(FileNotFoundError):
				trn._load_panel()

	def test_reads_parquet(self):
		df = pd.DataFrame({"a": [1, 2, 3]})
		with tempfile.TemporaryDirectory() as tmpdir:
			p = Path(tmpdir) / "panel.parquet"
			df.to_parquet(p)
			with patch.object(trn, "PANEL_TRAIN_PATH", p):
				result = trn._load_panel()
		self.assertEqual(len(result), 3)


class TestPrepareReferenceKeys(unittest.TestCase):
	def _base_df(self) -> pd.DataFrame:
		n = 10
		return pd.DataFrame({
			"no_conta_5d": ["A001"] * n,
			"area_depto":  ["FIN"] * n,
			"mont_mi_z": np.ones(n),
			"tipo_doc_hot": np.ones(n),
			"sin_data": np.ones(n),
			"cos_data": np.ones(n),
			"dias_ultimo": np.ones(n),
			"e_primeiro": np.ones(n),
			"log1p_var_median_3m": np.ones(n),
		})

	def test_missing_column_raises(self):
		df = self._base_df().drop(columns=["mont_mi_z"])
		with self.assertRaises(KeyError):
			trn._prepare_reference_keys(df)

	def test_empty_area_filled_with_auto_token(self):
		df = self._base_df()
		df["area_depto"] = ""
		result = trn._prepare_reference_keys(df)
		self.assertTrue((result["area_depto"] == trn.AUTO_TOKEN).all())

	def test_mont_mi_z_fallback_from_wz(self):
		df = self._base_df().drop(columns=["mont_mi_z"])
		df["mont_mi_wz"] = np.ones(10)
		result = trn._prepare_reference_keys(df)
		self.assertIn("mont_mi_z", result.columns)



