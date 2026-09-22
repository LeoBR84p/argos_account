import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _isoforest as isoforest
class TestIsoforest(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica mapeamento de categoria nula e vazia para AUTO/OOV."""
        self.assertEqual(isoforest._normalize_category(None, True), "AUTO")
        self.assertEqual(isoforest._normalize_category(None, False), "OOV")
        self.assertEqual(isoforest._normalize_category(" ", True), "AUTO")
        self.assertEqual(isoforest._normalize_category(" AB ", False), "AB")

    def test_to_float32_feature(self):
        """Verifica conversao para float32 com limpeza de NaN e infinitos."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = isoforest._to_float32_feature(s, fill_value=-5.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -5.0, -5.0, -5.0], dtype=np.float32), decimal=4)

    def test_extract_embedding_matrix(self):
        """Verifica mapeamento de embeddings com fallback OOV e validacao de dimensao."""
        c2v = {
            "OOV": [0.0, 0.0, 0.0],
            "AUTO": [9.0, 9.0, 9.0],
            "A": [1.0, 2.0, 3.0],
        }
        series = pd.Series(["A", "X", ""])
        out = isoforest._extract_embedding_matrix(series, c2v, embedding_dim=3, fill_auto=True)
        self.assertEqual(out.shape, (3, 3))
        assert_array_almost_equal(out[0], np.array([1.0, 2.0, 3.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[1], np.array([0.0, 0.0, 0.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[2], np.array([9.0, 9.0, 9.0], dtype=np.float32), decimal=4)
        bad = {"OOV": [0.0, 0.0]}
        with self.assertRaises(ValueError):
            isoforest._extract_embedding_matrix(pd.Series(["A"]), bad, embedding_dim=3, fill_auto=False)

    def test_downsample_training_frame(self):
        """Verifica fallback de downsampling quando colunas de estratificacao nao estao disponiveis."""
        df = pd.DataFrame({"x": range(10)})
        with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 10):
            same = isoforest._downsample_training_frame(df)
            self.assertEqual(len(same), 10)
        with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 5):
            sampled = isoforest._downsample_training_frame(df)
            self.assertEqual(len(sampled), 5)

    def test_downsample_training_frame_stratified(self):
        """Verifica amostragem estratificada proporcional por periodo e no_conta_1d no IF."""
        df = pd.DataFrame(
            {
                "data_lancto": ["2024-01-01"] * 8 + ["2024-02-01"] * 2,
                "no_conta_5d": ["10000"] * 8 + ["20000"] * 2,
            }
        )
        with patch("models._isoforest.ISOFOR_TRAINING_ROWS_CAP", 5):
            sampled = isoforest._downsample_training_frame(df)
        self.assertEqual(len(sampled), 5)
        strata = (
            pd.to_datetime(sampled["data_lancto"]).dt.to_period("M").astype(str)
            + "|"
            + sampled["no_conta_5d"].astype(str).str[0]
        )
        counts = strata.value_counts().to_dict()
        self.assertEqual(counts.get("2024-01|1", 0), 4)
        self.assertEqual(counts.get("2024-02|2", 0), 1)

    def test_compute_degree_stats(self):
        """Verifica estatisticas com filtragem de valores nao finitos e caso vazio."""
        stats = isoforest._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["mean"], 1.5, places=4)
        empty = isoforest._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)

    def test_build_global_reference_stats(self):
        """Verifica media e mediana globais e fallback para base vazia."""
        avg, med = isoforest._build_global_reference_stats(pd.DataFrame({"mont_mi": [10.0, 20.0]}))
        self.assertAlmostEqual(avg, 15.0, places=4)
        self.assertAlmostEqual(med, 15.0, places=4)
        avg0, med0 = isoforest._build_global_reference_stats(pd.DataFrame({"mont_mi": [np.nan]}))
        self.assertEqual(avg0, 0.0)
        self.assertEqual(med0, 0.0)

    def test_format_brl_number(self):
        """Verifica formatacao monetaria brasileira para casos padrao."""
        self.assertEqual(isoforest._format_brl_number(1234.56), "1.234,56")
        self.assertEqual(isoforest._format_brl_number(-10), "-10,00")
        self.assertEqual(isoforest._format_brl_number(np.nan), "")


class TestIsoforestMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._isoforest.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                isoforest.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._isoforest.TRAIN_PATH", fake_train):
                with patch("models._isoforest.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        isoforest.main()


class TestIsoforestScoreOnly(unittest.TestCase):
    def test_persist_model_writes_score_only_keys(self):
        """Verifica que payload e meta recebem schema_version, threshold=-offset_ e estatisticas globais."""
        import joblib
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(n_estimators=4, max_samples=16, contamination=0.05, random_state=3)
        model.fit(np.random.default_rng(3).normal(size=(32, 27)).astype(np.float32))
        training_meta = {
            "training_rows_total": 1000,
            "training_period_start": "2024-01-01",
            "training_period_end": "2025-09-30",
            "global_avg": 12.5,
            "global_median": 9.75,
            "reference_base_column": "mont_mi_w",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "isoforest.joblib"
            meta_path = tmp / "isoforest_meta.json"
            with (
                patch("models._isoforest.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._isoforest.MODEL_PATH", model_path),
                patch("models._isoforest.MODEL_META_PATH", meta_path),
            ):
                isoforest._persist_model(
                    model,
                    [f"f{i}" for i in range(27)],
                    {"no_conta_5d": 10, "area_depto": 10},
                    training_meta,
                    16,
                    {"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                )
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], 1)
            self.assertAlmostEqual(float(container["threshold_degree"]), float(-model.offset_), places=6)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5, places=6)
            self.assertAlmostEqual(float(container["global_median"]), 9.75, places=6)
            self.assertEqual(container["reference_base_column"], "mont_mi_w")
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})

    def test_collect_training_metadata_reports_reference_base_column(self):
        df = pd.DataFrame({"data_lancto": ["2024-01-01", "2024-02-01"], "mont_mi_w": [10.0, 20.0], "mont_mi": [1.0, 2.0]})
        meta = isoforest._collect_training_metadata(df)
        self.assertEqual(meta["reference_base_column"], "mont_mi_w")
        self.assertAlmostEqual(meta["global_avg"], 15.0, places=4)
        meta_no_w = isoforest._collect_training_metadata(df.drop(columns=["mont_mi_w"]))
        self.assertEqual(meta_no_w["reference_base_column"], "mont_mi")

    def test_predict_isolation_forest_uses_artifact_threshold(self):
        """Verifica que o threshold do artefato prevalece sobre -offset_ quando informado."""
        score_df = pd.DataFrame(
            {
                "no_conta_5d": ["10000", "10000"],
                "area_depto": ["ADM", "ADM"],
                "mont_mi_z": [0.0, 2.0],
                "tipo_doc_hot": [0, 1],
                "sin_data": [0.0, 0.5],
                "cos_data": [1.0, 0.8],
                "dias_ultimo": [1.0, 2.0],
                "e_primeiro": [0, 1],
                "log1p_var_median_3m": [0.1, 0.2],
            }
        )
        account = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "10000": [0.1]}}
        unit = {"embedding_dim": 1, "category_to_vector": {"OOV": [0.0], "AUTO": [0.0], "ADM": [0.2]}}

        class _Model:
            offset_ = -0.5

            def score_samples(self, X):
                return np.array([-0.1] * len(X), dtype=np.float64)

        out, thr = isoforest._predict_isolation_forest(_Model(), score_df.copy(), account, unit)
        self.assertAlmostEqual(thr, 0.5, places=6)
        self.assertEqual(int(out["atipico"].sum()), 0)
        out2, thr2 = isoforest._predict_isolation_forest(_Model(), score_df.copy(), account, unit, threshold_degree=0.05)
        self.assertAlmostEqual(thr2, 0.05, places=6)
        self.assertEqual(int(out2["atipico"].sum()), 2)

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que meta antigo (sem score_only_schema_version) exige retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meta_path = tmp / "isoforest_meta.json"
            meta_path.write_text(json.dumps({"model_type": "IsolationForest"}), encoding="utf-8")
            touched = {}
            for name in ("isoforest.joblib", "painel_score.parquet", "dict_iqr.json", "dict_account_ik.json", "dict_unit_ik.json"):
                touched[name] = tmp / name
                touched[name].touch()
            with (
                patch("models._isoforest.MODEL_PATH", touched["isoforest.joblib"]),
                patch("models._isoforest.MODEL_META_PATH", meta_path),
                patch("models._isoforest.SCORE_PATH", touched["painel_score.parquet"]),
                patch("models._isoforest.DICT_IQR_PATH", touched["dict_iqr.json"]),
                patch("models._isoforest.DICT_ACCOUNT_IK_PATH", touched["dict_account_ik.json"]),
                patch("models._isoforest.DICT_UNIT_IK_PATH", touched["dict_unit_ik.json"]),
                patch.object(isoforest, "log_execution_event"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    isoforest.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))
        self.assertIn("python src/models/_isoforest.py", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        with patch("models._isoforest.MODEL_PATH", Path("/nonexistent/isoforest.joblib")):
            with self.assertRaises(FileNotFoundError):
                isoforest.score_pipeline()

    def test_main_dispatches_by_score_only_flag(self):
        """Verifica que main() chama train_pipeline e main(score_only=True) chama score_pipeline."""
        with patch.object(isoforest, "train_pipeline") as train_mock, patch.object(isoforest, "score_pipeline") as score_mock:
            isoforest.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()
        with patch.object(isoforest, "train_pipeline") as train_mock, patch.object(isoforest, "score_pipeline") as score_mock:
            isoforest.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



