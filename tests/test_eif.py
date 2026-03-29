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

from models import _eif as eif
class TestEIF(unittest.TestCase):
    def test_c_factor_non_negative(self):
        """Verifica fator c(n) em casos limite e n regular."""
        self.assertEqual(eif._c_factor(0), 0.0)
        self.assertEqual(eif._c_factor(1), 0.0)
        self.assertGreater(eif._c_factor(10), 0.0)

    def test_eif_tree_path_lengths_vectorized_finite(self):
        """Verifica que path_lengths vetorizado retorna valores finitos."""
        X_train = np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [0.5, 0.2],
                [0.2, 0.7],
            ],
            dtype=np.float32,
        )
        tree = eif.EIFTree(d=2, max_depth=4)
        rng = np.random.default_rng(123)
        tree.fit(X_train, rng)
        c_cache = np.array([eif._c_factor(i) for i in range(10)], dtype=np.float64)
        X_new = np.array([[0.1, 0.1], [2.0, 2.0]], dtype=np.float32)
        out = tree.path_lengths_vectorized(X_new, c_cache)
        self.assertEqual(out.shape, (2,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_eif_tree_normals_dtype_float32(self):
        """Verifica contrato de memoria: normals deve ser float32 apos fit."""
        X_train = np.random.default_rng(5).normal(size=(64, 7)).astype(np.float32)
        tree = eif.EIFTree(d=7, max_depth=6)
        tree.fit(X_train, np.random.default_rng(5))
        self.assertEqual(tree.normals.dtype, np.float32)

    def test_path_lengths_vectorized_does_not_call_c_factor(self):
        """Verifica que path_lengths_vectorized usa apenas c_cache e nao recalcula c(n)."""
        X_train = np.random.default_rng(11).normal(size=(128, 4)).astype(np.float32)
        tree = eif.EIFTree(d=4, max_depth=6)
        tree.fit(X_train, np.random.default_rng(11))
        X_new = np.random.default_rng(12).normal(size=(16, 4)).astype(np.float32)
        c_cache = np.array([eif._c_factor(i) for i in range(256)], dtype=np.float64)

        with patch("models._eif._c_factor", side_effect=RuntimeError("_c_factor nao deve ser chamado em path_lengths_vectorized")):
            out = tree.path_lengths_vectorized(X_new, c_cache)

        self.assertEqual(out.shape, (16,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_extended_isolation_forest_separates_outlier(self):
        """Verifica que outlier sintetico recebe grau maior que inliers medianos."""
        rng = np.random.default_rng(77)
        X_train = rng.normal(loc=0.0, scale=1.0, size=(300, 5)).astype(np.float32)
        model = eif.ExtendedIsolationForest(
            n_estimators=64,
            max_samples=128,
            max_depth=7,
            contamination=0.01,
            random_state=91,
        )
        model.fit(X_train)
        inlier_degree = -model.decision_function(X_train)
        x_anom = (X_train.mean(axis=0, keepdims=True) + 5.0 * X_train.std(axis=0, keepdims=True)).astype(np.float32)
        anom_degree = float((-model.decision_function(x_anom))[0])
        self.assertGreater(anom_degree, float(np.median(inlier_degree)))

    def test_predict_eif_rule_from_threshold_degree(self):
        """Verifica regra oficial: atipico=1 quando atipico_degree > threshold_degree."""
        score_df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "emp": ["E1", "E1"],
                "no_doc": ["D1", "D2"],
                "tipo_doc": ["AA", "AA"],
                "no_conta_5d": ["10000", "10000"],
                "area_depto": ["ADM", "ADM"],
                "data_lancto": pd.to_datetime(["2025-10-01", "2025-10-02"]),
                "mont_mi": [10.0, 20.0],
                "mont_mi_z": [0.0, 2.0],
                "tipo_doc_hot": [0, 1],
                "sin_data": [0.0, 0.5],
                "cos_data": [1.0, 0.8],
                "dias_ultimo": [1.0, 2.0],
                "e_primeiro": [0, 1],
                "log1p_var_median_3m": [0.1, 0.2],
            }
        )

        account_dict = {
            "embedding_dim": 10,
            "category_to_vector": {
                "OOV": [0.0] * 10,
                "AUTO": [0.0] * 10,
                "10000": [0.1] * 10,
            },
        }
        unit_dict = {
            "embedding_dim": 10,
            "category_to_vector": {
                "OOV": [0.0] * 10,
                "AUTO": [0.0] * 10,
                "ADM": [0.2] * 10,
            },
        }

        model = eif.ExtendedIsolationForest(
            n_estimators=32,
            max_samples=64,
            max_depth=6,
            contamination=0.05,
            random_state=19,
        )
        X_train = np.random.default_rng(19).normal(size=(200, 27)).astype(np.float32)
        model.fit(X_train)

        out = eif._predict_eif(
            model=model,
            score_df=score_df,
            account_dict=account_dict,
            unit_dict=unit_dict,
            threshold_degree=0.50,
        )
        self.assertTrue((out["atipico"].isin([0, 1])).all())
        self.assertTrue((out["atipico"] == (out["atipico_degree"] > 0.50).astype(np.int8)).all())

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios incluindo implementation e complementarity_note."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "eif.joblib"
            meta_path = tmp / "eif_meta.json"
            model = eif.ExtendedIsolationForest(
                n_estimators=8,
                max_samples=16,
                max_depth=4,
                contamination=0.05,
                random_state=13,
            )
            model.fit(np.random.default_rng(13).normal(size=(64, 27)).astype(np.float32))
            with patch("models._eif.MODELS_DIR", tmp), patch("models._eif.MODEL_PATH", model_path), patch("models._eif.MODEL_META_PATH", meta_path):
                eif._persist_model(
                    model=model,
                    feature_names=[f"f{i}" for i in range(27)],
                    embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
                    embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
                    training_meta={"training_rows_total": 1000, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30"},
                    threshold_degree=0.45,
                    threshold_decision=-0.45,
                    threshold_test_calibrated_decision=-0.50,
                    threshold_test_calibrated_degree=0.50,
                    threshold_delta_abs=0.05,
                    threshold_delta_rel=0.11,
                    threshold_stability_warning=True,
                    anomaly_rate_train=0.0025,
                    anomaly_rate_test=0.0030,
                    n_test_calibrated=400,
                    score_rows=500,
                    anomaly_rows=12,
                    drift_stats_all={"count": 500.0, "p95": 0.9},
                    drift_stats_anomalies={"count": 12.0, "p95": 1.2},
                )
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "EIF")
            self.assertIn("implementation", meta)
            self.assertIn("complementarity_note", meta)
            self.assertTrue(bool(meta["threshold_stability_warning"]))
            self.assertAlmostEqual(float(meta["threshold_degree"]), 0.45, places=6)
            self.assertAlmostEqual(float(meta["threshold_decision"]), -0.45, places=6)
            self.assertAlmostEqual(float(meta["threshold_test_calibrated_decision"]), -0.50, places=6)
            self.assertAlmostEqual(float(meta["threshold_test_calibrated_degree"]), 0.50, places=6)
            self.assertAlmostEqual(float(meta["anomaly_rate_train"]), 0.0025, places=6)
            self.assertAlmostEqual(float(meta["anomaly_rate_test"]), 0.0030, places=6)
            self.assertEqual(int(meta["n_test_calibrated"]), 400)


class TestEifMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._eif.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                eif.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._eif.TRAIN_PATH", fake_train):
                with patch("models._eif.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        eif.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



