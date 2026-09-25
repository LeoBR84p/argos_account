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


def _feature_frame(rows: int, rng: np.random.Generator | None = None) -> dict:
    if rng is None:
        return {
            "mont_mi_z": np.linspace(-2.0, 2.0, rows),
            "tipo_doc_hot": np.where(np.arange(rows) % 2 == 0, 1.0, 0.0),
            "sin_data": np.sin(np.linspace(0.0, 4.0, rows)),
            "cos_data": np.cos(np.linspace(0.0, 4.0, rows)),
            "dias_ultimo": np.mod(np.arange(rows), 7).astype(float),
            "e_primeiro": np.where(np.arange(rows) % 12 == 0, 1.0, 0.0),
            "log1p_var_median_3m": np.log1p(np.mod(np.arange(rows), 5).astype(float)),
        }
    return {c: rng.normal(size=rows) for c in trn.SCALAR_FEATURES}


class _MainRunner:
    """Executa trn.main() com paineis temporarios e devolve (dict contas, dict areas, meta)."""

    def run_main(self, train_df: pd.DataFrame, test_df: pd.DataFrame | None = None, **overrides):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path = tmp / "painel_train.parquet"
            test_path = tmp / "painel_test.parquet"
            train_df.to_parquet(train_path)
            (test_df if test_df is not None else train_df.iloc[0:0]).to_parquet(test_path)
            paths = {
                "PANEL_TRAIN_PATH": train_path,
                "PANEL_TEST_PATH": test_path,
                "IK_ACCOUNT_DICT_PATH": tmp / "dict_account_ik.json",
                "IK_UNIT_DICT_PATH": tmp / "dict_unit_ik.json",
                "IK_META_PATH": tmp / "ik_meta.json",
                "IK_ACCOUNT_TRAIN_DICT_PATH": tmp / "dict_account_ik_train.json",
                "IK_UNIT_TRAIN_DICT_PATH": tmp / "dict_unit_ik_train.json",
            }
            patches = [patch.object(trn, k, v) for k, v in {**paths, **overrides}.items()]
            for p in patches:
                p.start()
            try:
                trn.main()
            finally:
                for p in reversed(patches):
                    p.stop()
            load = lambda p: json.loads(p.read_text(encoding="utf-8-sig"))
            self.last_train_dicts = (load(paths["IK_ACCOUNT_TRAIN_DICT_PATH"]), load(paths["IK_UNIT_TRAIN_DICT_PATH"]))
            return load(paths["IK_ACCOUNT_DICT_PATH"]), load(paths["IK_UNIT_DICT_PATH"]), load(paths["IK_META_PATH"])


def _entity_matrix(payload: dict) -> np.ndarray:
    vec = payload["category_to_vector"]
    return np.array([v for k, v in vec.items() if k not in (trn.OOV_TOKEN, trn.AUTO_TOKEN)], dtype=np.float64)


class TestTrainIsolationKernelEmbeddings(_MainRunner, unittest.TestCase):
    def _build_panel(self) -> pd.DataFrame:
        rows = 48
        return pd.DataFrame(
            {
                "no_conta_5d": ["A001"] * 24 + ["B002"] * 24,
                "area_depto": ["FIN"] * 16 + ["OPS"] * 16 + ["FIN"] * 16,
                **_feature_frame(rows),
            }
        )

    def test_train_pipeline_writes_dicts_and_meta(self) -> None:
        account_payload, unit_payload, meta_payload = self.run_main(
            self._build_panel(),
            IK_EMBEDDING_DIM=5,
            IK_N_ESTIMATORS=32,
            IK_PSI=8,
            IK_MIN_LANCAMENTOS=2,
        )

        self.assertEqual(account_payload["embedding_type"], "isolation_kernel")
        self.assertEqual(unit_payload["embedding_type"], "isolation_kernel")
        self.assertEqual(account_payload["embedding_dim"], 5)
        self.assertEqual(unit_payload["embedding_dim"], 5)

        for payload in (account_payload, unit_payload):
            self.assertIn(trn.OOV_TOKEN, payload["category_to_vector"])
            self.assertIn(trn.AUTO_TOKEN, payload["category_to_vector"])

        self.assertEqual(meta_payload["accounts"]["n_included"], 2)
        self.assertEqual(meta_payload["units"]["n_included"], 2)

        # psi absoluto 8 limitado ao numero de entidades (2 contas / 2 areas)
        for payload in (account_payload, unit_payload):
            self.assertEqual(payload["ik_meta"]["psi_config"], 8.0)
            self.assertEqual(payload["ik_meta"]["psi_effective"], 2)
            self.assertEqual(payload["ik_meta"]["psi_min"], trn.IK_PSI_MIN)
            self.assertTrue(payload["ik_meta"]["svd_centered"])
            self.assertEqual(payload["fill_values"]["dias_ultimo"], -1.0)
            self.assertEqual(payload["fill_values"]["mont_mi_z"], 0.0)
            self.assertNotIn("psi", payload["ik_meta"])
            # 2 entidades -> 1 componente efetiva; vetores completados ate a dimensao declarada
            self.assertEqual(payload["ik_meta"]["svd_components_effective"], 1)
            for vec in payload["category_to_vector"].values():
                self.assertEqual(len(vec), 5)
        self.assertEqual(meta_payload["config"]["psi_config"], 8.0)
        self.assertEqual(meta_payload["config"]["psi_effective_accounts"], 2)
        self.assertEqual(meta_payload["config"]["psi_effective_units"], 2)
        self.assertEqual(meta_payload["accounts"]["psi_effective"], 2)
        self.assertEqual(meta_payload["units"]["psi_effective"], 2)
        self.assertEqual(meta_payload["accounts"]["svd_components_effective"], 1)
        self.assertTrue(meta_payload["config"]["svd_centered"])
        self.assertEqual(meta_payload["config"]["fill_values"]["dias_ultimo"], -1.0)

    def test_psi_resolved_per_entity_type(self) -> None:
        """Verifica que psi fracionario usa o n de contas para contas e o n de areas para areas, com piso."""
        rows = 40
        panel_df = pd.DataFrame(
            {
                "no_conta_5d": [f"C{i:02d}" for i in range(8) for _ in range(5)],
                "area_depto": ["FIN"] * 20 + ["OPS"] * 20,
                **_feature_frame(rows),
            }
        )
        seen_psi: list[int] = []
        original = trn._build_ik_feature_map

        def _spy(profiles, n_estimators, psi, random_state):
            seen_psi.append(int(psi))
            return original(profiles, n_estimators, psi, random_state)

        _, _, meta = self.run_main(
            panel_df,
            IK_EMBEDDING_DIM=2,
            IK_N_ESTIMATORS=16,
            IK_PSI=0.5,
            IK_PSI_MIN=2,
            IK_MIN_LANCAMENTOS=2,
            _build_ik_feature_map=_spy,
        )

        # 8 contas -> round(0.5 * 8) = 4; 2 areas -> round(0.5 * 2) = 1 -> piso IK_PSI_MIN = 2.
        # Ordem: contas (semente, semente + 1 do diagnostico), areas (idem), dicts so do painel_train (contas, areas).
        self.assertEqual(seen_psi, [4, 4, 2, 2, 4, 2])
        self.assertEqual(meta["config"]["psi_effective_accounts"], 4)
        self.assertEqual(meta["config"]["psi_effective_units"], 2)
        self.assertEqual(meta["config"]["psi_config"], 0.5)
        self.assertEqual(meta["config"]["psi_min"], 2)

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

    def test_save_dict_rejects_dimension_mismatch(self) -> None:
        """Verifica que vetores com dimensao diferente da declarada nunca sao gravados."""
        embeddings = np.zeros((2, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "dict.json"
            with self.assertRaises(ValueError):
                trn._save_dict(
                    embeddings=embeddings,
                    entity_ids=["X", "Y"],
                    centroid=np.zeros(3, dtype=np.float32),
                    embedding_dim=5,
                    quality={"svd_explained_variance": 1.0, "knn_overlap_at_10": 1.0, "quality_ok": True},
                    n_excluded=0,
                    psi_effective=2,
                    output_path=out,
                )
            self.assertFalse(out.exists())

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


class TestDegeneratePsiRegression(_MainRunner, unittest.TestCase):
    """Regressao do psi degenerado: IK_PSI = 0.0025 com poucas entidades dava psi = 1 e embeddings constantes."""

    def _panel(self, n_accounts: int, n_areas: int, rows_per_account: int = 8, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n = n_accounts * rows_per_account
        return pd.DataFrame(
            {
                "no_conta_5d": np.repeat([f"{i:05d}" for i in range(n_accounts)], rows_per_account),
                "area_depto": rng.choice([f"AREA{i:02d}" for i in range(n_areas)], n),
                **_feature_frame(n, rng),
            }
        )

    def _assert_informative(self, payload: dict, n_expected: int, dim: int) -> None:
        mat = _entity_matrix(payload)
        self.assertEqual(mat.shape, (n_expected, dim))
        self.assertGreater(float(np.abs(mat).max()), 0.0)
        # vetores distintos por entidade (antes: todos iguais a zero)
        self.assertEqual(len({tuple(row) for row in mat.tolist()}), n_expected)
        for vec in payload["category_to_vector"].values():
            self.assertEqual(len(vec), dim)

    def test_591_accounts_and_30_areas_are_not_constant(self) -> None:
        self.assertLess(trn.IK_PSI * 591, 2.0)  # a regra antiga daria psi = 1 nos dois tipos
        acc, unit, meta = self.run_main(self._panel(591, 30), IK_MIN_LANCAMENTOS=5)
        dim = int(trn.IK_EMBEDDING_DIM)
        self.assertEqual(acc["ik_meta"]["psi_effective"], trn.IK_PSI_MIN)
        self.assertEqual(unit["ik_meta"]["psi_effective"], trn.IK_PSI_MIN)
        self._assert_informative(acc, 591, dim)
        self._assert_informative(unit, 30, dim)
        self.assertGreater(meta["accounts"]["svd_explained_variance"], 0.0)
        self.assertGreater(meta["units"]["svd_explained_variance"], 0.0)
        # so o eixo log1p(n) (todas as contas com 8 linhas) e constante; nao todas as particoes
        self.assertLess(meta["accounts"]["n_partitions_degenerate"], trn.IK_N_ESTIMATORS)
        self.assertEqual(meta["units"]["n_partitions_degenerate"], 0)

    def test_fewer_entities_than_dim_pads_with_zero_columns(self) -> None:
        """591 contas e 5 areas (evidencia e8): areas com 10 elementos, 4 componentes efetivas + 6 zeros."""
        acc, unit, meta = self.run_main(self._panel(591, 5), IK_MIN_LANCAMENTOS=5, IK_EMBEDDING_DIM=10)
        self.assertEqual(unit["embedding_dim"], 10)
        self.assertEqual(unit["ik_meta"]["psi_effective"], 5)
        self.assertEqual(unit["ik_meta"]["svd_components_effective"], 4)
        self.assertEqual(meta["units"]["svd_components_effective"], 4)
        self.assertEqual(acc["ik_meta"]["svd_components_effective"], 10)
        self._assert_informative(unit, 5, 10)
        mat = _entity_matrix(unit)
        self.assertTrue(np.all(mat[:, 4:] == 0.0))
        self.assertEqual(len(unit["category_to_vector"][trn.OOV_TOKEN]), 10)

    def test_degenerate_map_raises_and_writes_nothing(self) -> None:
        """psi absoluto 1 -> todas as particoes degeneradas -> ValueError sem gravar dicts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path = tmp / "painel_train.parquet"
            test_path = tmp / "painel_test.parquet"
            panel = self._panel(40, 3)
            panel.to_parquet(train_path)
            panel.iloc[0:0].to_parquet(test_path)
            with (
                patch.object(trn, "PANEL_TRAIN_PATH", train_path),
                patch.object(trn, "PANEL_TEST_PATH", test_path),
                patch.object(trn, "IK_ACCOUNT_DICT_PATH", tmp / "a.json"),
                patch.object(trn, "IK_UNIT_DICT_PATH", tmp / "u.json"),
                patch.object(trn, "IK_META_PATH", tmp / "m.json"),
                patch.object(trn, "IK_MIN_LANCAMENTOS", 5),
                patch.object(trn, "IK_PSI", 1),
            ):
                with self.assertRaisesRegex(ValueError, "feature map IK constante"):
                    trn.main()
            self.assertFalse((tmp / "a.json").exists())
            self.assertFalse((tmp / "u.json").exists())
            self.assertFalse((tmp / "m.json").exists())

    def test_identical_profiles_raise(self) -> None:
        with self.assertRaises(ValueError):
            trn._embed_entities(np.ones((12, 15), dtype=np.float32), "contas")

    def test_single_area_gets_zero_vectors_with_declared_dim(self) -> None:
        """Uma unica area nao tem vizinhanca: vetor zero com a dimensao declarada (sem erro)."""
        panel = self._panel(40, 1)
        _, unit, meta = self.run_main(panel, IK_MIN_LANCAMENTOS=5, IK_EMBEDDING_DIM=6)
        self.assertEqual(unit["category_to_vector"]["AREA00"], [0.0] * 6)
        self.assertEqual(len(unit["category_to_vector"][trn.OOV_TOKEN]), 6)
        self.assertFalse(meta["units"]["quality_ok"])
        self.assertEqual(meta["units"]["svd_components_effective"], 0)


class TestTrainAndTestPanels(_MainRunner, unittest.TestCase):
    def _df(self, accounts: list[str], rows_each: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n = len(accounts) * rows_each
        return pd.DataFrame(
            {
                "no_conta_5d": np.repeat(accounts, rows_each),
                "area_depto": rng.choice(["FIN", "OPS", "ADM"], n),
                **_feature_frame(n, rng),
            }
        )

    def test_account_only_in_test_gets_own_vector(self) -> None:
        train = self._df([f"T{i}" for i in range(20)], 6, 1)
        test = self._df(["SO_TESTE"], 6, 2)
        acc, _, meta = self.run_main(train, test, IK_MIN_LANCAMENTOS=5)
        self.assertIn("SO_TESTE", acc["category_to_vector"])
        self.assertNotEqual(acc["category_to_vector"]["SO_TESTE"], acc["category_to_vector"][trn.OOV_TOKEN])
        self.assertEqual(meta["n_lancamentos_train"], len(train))
        self.assertEqual(meta["n_lancamentos_test"], len(test))
        self.assertEqual(meta["n_lancamentos_treino"], len(train) + len(test))
        self.assertEqual(meta["accounts"]["n_included"], 21)

    def test_missing_test_panel_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = Path(tmpdir) / "painel_train.parquet"
            self._df(["A"], 5, 0).to_parquet(train_path)
            with (
                patch.object(trn, "PANEL_TRAIN_PATH", train_path),
                patch.object(trn, "PANEL_TEST_PATH", Path(tmpdir) / "ausente.parquet"),
            ):
                with self.assertRaises(FileNotFoundError):
                    trn.main()

    def test_models_dir_not_used(self) -> None:
        self.assertFalse(hasattr(trn, "MODELS_DIR"))


class TestKnnOverlapTies(unittest.TestCase):
    def test_degenerate_map_reports_undefined_overlap(self) -> None:
        """Mapa com distancias todas iguais: overlap indefinido (null) e quality_ok = false (antes: 0.8)."""
        fm = np.full((150, 200), 0.5, dtype=np.float32)
        emb = np.zeros((150, 10), dtype=np.float32)
        self.assertTrue(np.isnan(trn._knn_overlap_at_k(fm, emb, 10, 2000, 67)))
        with patch.object(trn, "_warn"):
            quality = trn._validate_embedding_quality(fm, emb, 1.0, "x")
        self.assertIsNone(quality["knn_overlap_at_10"])
        self.assertFalse(quality["quality_ok"])

    def test_constant_embedding_gives_chance_level_overlap(self) -> None:
        """Embedding constante sobre mapa informativo: overlap = acaso k/(n-1), nao a ordem do desempate."""
        rng = np.random.default_rng(3)
        n, k = 60, 10
        fm = rng.normal(size=(n, 20))
        emb = np.zeros((n, 5), dtype=np.float32)
        self.assertAlmostEqual(trn._knn_overlap_at_k(fm, emb, k, 2000, 67), k / (n - 1), places=9)

    def test_identical_spaces_give_full_overlap(self) -> None:
        """Inclusive com empates (mapa binario): o mesmo empate nos dois espacos conta como preservado."""
        rng = np.random.default_rng(4)
        fm = rng.normal(size=(40, 12))
        self.assertAlmostEqual(trn._knn_overlap_at_k(fm, fm.copy(), 10, 2000, 67), 1.0, places=9)
        binary = rng.integers(0, 2, size=(40, 30)).astype(np.float32)
        emb, _, _ = trn._fit_svd(binary, 39, 67)
        self.assertAlmostEqual(trn._knn_overlap_at_k(binary, emb, 10, 2000, 67), 1.0, places=9)

    def test_membership_rows_sum_to_k_with_ties(self) -> None:
        pts = np.array([[0.0], [1.0], [1.0], [1.0], [5.0]])
        d = trn._pairwise_euclidean(pts)
        p = trn._knn_membership(d, 2)
        np.testing.assert_allclose(p.sum(axis=1), 2.0)
        # ponto 0: tres empatados a distancia 1 dividem 2 vagas
        np.testing.assert_allclose(p[0, 1:4], 2.0 / 3.0)
        self.assertEqual(p[0, 4], 0.0)

    def test_pairwise_distances_use_config_n_jobs(self) -> None:
        with patch.object(trn, "pairwise_distances", wraps=trn.pairwise_distances) as spy:
            trn._pairwise_euclidean(np.eye(3))
        self.assertEqual(spy.call_args.kwargs["n_jobs"], trn.N_JOBS)


class TestFitSvdPadding(unittest.TestCase):
    def test_pads_to_declared_dimension(self) -> None:
        rng = np.random.default_rng(5)
        fm = rng.integers(0, 2, size=(3, 20)).astype(np.float32)
        emb, cumvar, svd = trn._fit_svd(fm, 6, 42)
        self.assertEqual(emb.shape, (3, 6))
        self.assertEqual(svd.n_components, 2)
        self.assertTrue(np.all(emb[:, 2:] == 0.0))
        self.assertGreater(cumvar, 0.99)


class TestResolvePsi(unittest.TestCase):
	def test_negative_raises(self):
		with self.assertRaises(ValueError):
			trn._resolve_psi(-1, 100)

	def test_zero_raises(self):
		with self.assertRaises(ValueError):
			trn._resolve_psi(0, 100)

	def test_nan_raises(self):
		with self.assertRaises(ValueError):
			trn._resolve_psi(float("nan"), 100)

	def test_integer_absolute(self):
		self.assertEqual(trn._resolve_psi(8, 100), 8)

	def test_absolute_capped_at_n_entities(self):
		self.assertEqual(trn._resolve_psi(64, 10), 10)

	def test_fraction_of_n_entities(self):
		self.assertEqual(trn._resolve_psi(0.5, 100, psi_min=16), 50)

	def test_fraction_uses_floor_then_caps_at_n(self):
		# 0.0025 x 30 / 591 = 0 / 1 (antes) -> piso IK_PSI_MIN; 5 entidades -> teto 5
		self.assertEqual(trn._resolve_psi(0.0025, 30, psi_min=16), 16)
		self.assertEqual(trn._resolve_psi(0.0025, 591, psi_min=16), 16)
		self.assertEqual(trn._resolve_psi(0.0025, 5, psi_min=16), 5)
		self.assertEqual(trn._resolve_psi(0.1, 10, psi_min=16), 10)

	def test_default_floor_is_config(self):
		self.assertEqual(trn._resolve_psi(0.0025, 1000), min(1000, trn.IK_PSI_MIN))

	def test_zero_entities(self):
		self.assertEqual(trn._resolve_psi(0.0025, 0), 0)

	def test_float_that_rounds_to_integer(self):
		self.assertEqual(trn._resolve_psi(8.0, 100), 8)


class TestMainRaisesWhenPanelMissing(unittest.TestCase):
	def test_raises_file_not_found(self):
		with patch.object(trn, "PANEL_TRAIN_PATH", Path("/nonexistent/painel_train.parquet")):
			with self.assertRaises(FileNotFoundError):
				trn.main()


class TestLoadPanel(unittest.TestCase):
	def _df(self, n: int) -> pd.DataFrame:
		return pd.DataFrame({"no_conta_5d": ["A"] * n, "area_depto": ["FIN"] * n, **{c: np.ones(n) for c in trn.SCALAR_FEATURES}})

	def test_raises_when_panel_missing(self):
		with patch.object(trn, "PANEL_TRAIN_PATH", Path("/nonexistent/file.parquet")):
			with self.assertRaises(FileNotFoundError):
				trn._load_panel()

	def test_concatenates_train_and_test(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			p_train = Path(tmpdir) / "train.parquet"
			p_test = Path(tmpdir) / "test.parquet"
			self._df(3).to_parquet(p_train)
			self._df(2).to_parquet(p_test)
			with patch.object(trn, "PANEL_TRAIN_PATH", p_train), patch.object(trn, "PANEL_TEST_PATH", p_test):
				result = trn._load_panel()
		self.assertEqual(len(result), 5)
		self.assertEqual(result.attrs, {"n_train": 3, "n_test": 2})

	def test_missing_mont_mi_z_in_test_raises(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			p_train = Path(tmpdir) / "train.parquet"
			p_test = Path(tmpdir) / "test.parquet"
			self._df(3).to_parquet(p_train)
			self._df(2).rename(columns={"mont_mi_z": "mont_mi_wz"}).to_parquet(p_test)
			with patch.object(trn, "PANEL_TRAIN_PATH", p_train), patch.object(trn, "PANEL_TEST_PATH", p_test):
				with self.assertRaisesRegex(KeyError, "painel_test"):
					trn._load_panel()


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

	def test_no_fallback_from_mont_mi_wz(self):
		"""Contrato de montante: mont_mi_z obrigatorio, sem fallback para mont_mi_wz."""
		df = self._base_df().drop(columns=["mont_mi_z"])
		df["mont_mi_wz"] = np.ones(10)
		with self.assertRaises(KeyError):
			trn._prepare_reference_keys(df)


class TestRound6OrderSeedAndTrainOnlyDicts(_MainRunner, unittest.TestCase):
    """Itens 6, 9, 18 (C1) e 33 da rodada 6."""

    OVERRIDES = dict(IK_EMBEDDING_DIM=4, IK_N_ESTIMATORS=200, IK_PSI=0.2, IK_PSI_MIN=4, IK_MIN_LANCAMENTOS=5)

    @staticmethod
    def _panel(accounts: list[str], rows: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n = len(accounts) * rows
        return pd.DataFrame(
            {
                "no_conta_5d": np.repeat(accounts, rows),
                "area_depto": rng.choice([f"AR{i:02d}" for i in range(12)], n),
                **_feature_frame(n, rng),
            }
        )

    def test_shuffled_rows_give_bitwise_identical_embeddings(self) -> None:
        """Item 6: antes a ordem de primeira aparicao definia o sorteio (overlap kNN@10 0,37 apos embaralhar)."""
        train = self._panel([f"{i:05d}" for i in range(40)], 9, 1)
        test = self._panel([f"{i:05d}" for i in range(30, 45)], 6, 2)
        runs = []
        for seed in (None, 5, 9):
            tr = train if seed is None else train.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            te = test if seed is None else test.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
            acc, unit, _ = self.run_main(tr, te, **self.OVERRIDES)
            runs.append((acc["category_to_vector"], unit["category_to_vector"], *(d["category_to_vector"] for d in self.last_train_dicts)))
        for other in runs[1:]:
            self.assertEqual(other, runs[0])
        # entidades gravadas em ordem canonica
        self.assertEqual([k for k in runs[0][0] if k not in (trn.OOV_TOKEN, trn.AUTO_TOKEN)], [f"{i:05d}" for i in range(45)])

    def test_profiles_independent_of_row_order(self) -> None:
        """Perfis bit a bit iguais e ids ordenados para qualquer ordem das linhas (soma em ponto flutuante inclusa)."""
        df = trn._prepare_reference_keys(self._panel(["B", "A", "C"], 50, 3))
        base = trn._compute_entity_profiles(df, "no_conta_5d", trn.SCALAR_FEATURES, 5)
        self.assertEqual(base[1], ["A", "B", "C"])
        for seed in range(4):
            shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            prof, ids, _ = trn._compute_entity_profiles(shuffled, "no_conta_5d", trn.SCALAR_FEATURES, 5)
            self.assertEqual(ids, base[1])
            self.assertTrue(np.array_equal(prof.view(np.int32), base[0].view(np.int32)))

    def test_seed_stability_logged_in_meta_and_dict(self) -> None:
        """Item 9: overlap kNN@10 entre semente e semente + 1 no ik_meta de cada dict completo e no ik_meta.json."""
        train = self._panel([f"{i:05d}" for i in range(40)], 9, 1)
        with patch.object(trn, "log_execution_event") as log_mock:
            acc, unit, meta = self.run_main(train, None, **self.OVERRIDES)
        for payload, block in ((acc, meta["accounts"]), (unit, meta["units"])):
            stab = block["seed_stability"]
            self.assertEqual((stab["seed_a"], stab["seed_b"]), (trn.IK_RANDOM_STATE, trn.IK_RANDOM_STATE + 1))
            self.assertGreaterEqual(stab["knn_overlap_at_10"], 0.0)
            self.assertLessEqual(stab["knn_overlap_at_10"], 1.0)
            self.assertEqual(payload["ik_meta"]["seed_stability_knn_overlap_at_10"], stab["knn_overlap_at_10"])
            self.assertEqual(payload["ik_meta"]["seed_stability_seeds"], [trn.IK_RANDOM_STATE, trn.IK_RANDOM_STATE + 1])
        steps = [c.kwargs["process_step"] for c in log_mock.call_args_list]
        self.assertEqual(sum("estabilidade entre sementes" in s for s in steps), 2)
        # dicts so do treino nao repetem o diagnostico
        self.assertIsNone(self.last_train_dicts[0]["ik_meta"]["seed_stability_knn_overlap_at_10"])

    def test_embedding_knn_overlap_identical_and_undefined(self) -> None:
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(30, 3))
        self.assertAlmostEqual(trn._embedding_knn_overlap(emb, emb.copy(), 10, 2000, 0), 1.0)
        self.assertIsNone(trn._embedding_knn_overlap(emb, np.zeros_like(emb), 10, 2000, 0))
        self.assertIsNone(trn._embedding_knn_overlap(emb[:2], emb[:2], 10, 2000, 0))

    def test_train_only_dicts_use_only_painel_train(self) -> None:
        """C1: dicts *_train == dicts completos de um treino sem painel_test; conta so do teste cai no OOV."""
        train = self._panel([f"{i:05d}" for i in range(40)], 9, 1)
        test = self._panel(["SO_TESTE"] + [f"{i:05d}" for i in range(5)], 7, 2)
        acc_full, unit_full, meta = self.run_main(train, test, **self.OVERRIDES)
        acc_tr, unit_tr = self.last_train_dicts
        acc_ref, unit_ref, _ = self.run_main(train, None, **self.OVERRIDES)
        self.assertEqual(acc_tr["category_to_vector"], acc_ref["category_to_vector"])
        self.assertEqual(unit_tr["category_to_vector"], unit_ref["category_to_vector"])
        self.assertIn("SO_TESTE", acc_full["category_to_vector"])
        self.assertNotIn("SO_TESTE", acc_tr["category_to_vector"])
        self.assertNotEqual(acc_tr["category_to_vector"]["00000"], acc_full["category_to_vector"]["00000"])
        for payload in (acc_tr, unit_tr):
            self.assertEqual(payload["ik_meta"]["profile_panels"], "painel_train")
            self.assertEqual(payload["embedding_dim"], 4)
            self.assertEqual(payload["ik_meta"]["n_estimators"], 200)
            self.assertEqual(payload["ik_meta"]["random_state"], trn.IK_RANDOM_STATE)
        self.assertEqual(acc_full["ik_meta"]["profile_panels"], "painel_train + painel_test")
        self.assertEqual(meta["train_only_dicts"]["accounts"]["n_included"], 40)
        self.assertEqual(meta["train_only_dicts"]["profile_panels"], "painel_train")

    def test_train_only_paths_come_from_paths_module(self) -> None:
        import paths

        self.assertEqual(trn.IK_ACCOUNT_TRAIN_DICT_PATH, paths.DICT_ACCOUNT_IK_TRAIN_PATH)
        self.assertEqual(trn.IK_UNIT_TRAIN_DICT_PATH, paths.DICT_UNIT_IK_TRAIN_PATH)

    def test_read_panel_reads_only_used_columns(self) -> None:
        """Item 33: le so KEY_COLUMNS + SCALAR_FEATURES; schema validado antes (coluna ausente -> KeyError sem ler dados)."""
        df = self._panel(["A", "B"], 6, 0)
        df["mont_mi"] = 1.0
        df["texto_grande"] = "x" * 50
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "p.parquet"
            df.to_parquet(path)
            with patch.object(trn.pd, "read_parquet", wraps=pd.read_parquet) as rp:
                out = trn._read_panel_checked(path, "painel_train")
            self.assertEqual(rp.call_args.kwargs["columns"], trn.KEY_COLUMNS + trn.SCALAR_FEATURES)
            self.assertEqual(list(out.columns), trn.KEY_COLUMNS + trn.SCALAR_FEATURES)
            df.drop(columns=["dias_ultimo"]).to_parquet(path)
            with patch.object(trn.pd, "read_parquet") as rp2:
                with self.assertRaisesRegex(KeyError, "dias_ultimo"):
                    trn._read_panel_checked(path, "painel_train")
            rp2.assert_not_called()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
