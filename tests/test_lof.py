import sys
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

from models import _lof as lof
class TestLof(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica mapeamento de categoria nula e vazia para tokens padrao."""
        self.assertEqual(lof._normalize_category(None, True), "AUTO")
        self.assertEqual(lof._normalize_category(None, False), "OOV")
        self.assertEqual(lof._normalize_category("   ", True), "AUTO")
        self.assertEqual(lof._normalize_category(" ABC ", False), "ABC")

    def test_to_float32_feature(self):
        """Verifica saneamento de NaN e infinitos para fill_value em float32."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = lof._to_float32_feature(s, fill_value=-7.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -7.0, -7.0, -7.0], dtype=np.float32), decimal=4)

    def test_extract_embedding_matrix(self):
        """Verifica mapeamento vetorizado com token conhecido, OOV e AUTO no fallback."""
        c2v = {
            "OOV": [0.0, 0.0, 0.0],
            "AUTO": [9.0, 9.0, 9.0],
            "A": [1.0, 2.0, 3.0],
        }
        series = pd.Series(["A", "", "X"])  # conhecido, AUTO, ausente
        out = lof._extract_embedding_matrix(series, c2v, embedding_dim=3, fill_auto=True)
        self.assertEqual(out.shape, (3, 3))
        assert_array_almost_equal(out[0], np.array([1.0, 2.0, 3.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[1], np.array([9.0, 9.0, 9.0], dtype=np.float32), decimal=4)
        assert_array_almost_equal(out[2], np.array([0.0, 0.0, 0.0], dtype=np.float32), decimal=4)

    def test_fit_log1p_robust_scaler(self):
        """Verifica retorno de center e scale e normalizacao de scale zero para 1.0."""
        df = pd.DataFrame({lof.ROBUST_SCALE_FEATURE: [1.0, 1.0, 1.0]})
        scaler, info = lof._fit_log1p_robust_scaler(df)
        self.assertIn("center", info)
        self.assertIn("scale", info)
        self.assertAlmostEqual(float(scaler.scale_[0]), 1.0, places=4)

    def test_resolve_algorithm_name(self):
        """Verifica mapeamento dos codigos de algoritmo para nomes do sklearn."""
        with patch("models._lof.LOF_ALGORITHM", 1):
            self.assertEqual(lof._resolve_algorithm_name(), "auto")
        with patch("models._lof.LOF_ALGORITHM", 2):
            self.assertEqual(lof._resolve_algorithm_name(), "ball_tree")
        with patch("models._lof.LOF_ALGORITHM", 3):
            self.assertEqual(lof._resolve_algorithm_name(), "brute")
        with patch("models._lof.LOF_ALGORITHM", 999):
            self.assertEqual(lof._resolve_algorithm_name(), "ball_tree")

    def test_downsample_training_frame(self):
        """Verifica amostragem estratificada com cap respeitado e proporcoes aproximadas por estrato."""
        df = pd.DataFrame(
            {
                "data_lancto": ["2024-01-01"] * 8 + ["2024-02-01"] * 2,
                "no_conta_5d": ["10000"] * 8 + ["20000"] * 2,
            }
        )
        with patch("models._lof.LOF_TRAINING_ROWS_CAP", 10):
            same = lof._downsample_training_frame(df)
            self.assertEqual(len(same), 10)
        with patch("models._lof.LOF_TRAINING_ROWS_CAP", 5):
            sampled = lof._downsample_training_frame(df)
            self.assertEqual(len(sampled), 5)
            sampled["stratum"] = pd.to_datetime(sampled["data_lancto"]).dt.to_period("M").astype(str) + "|" + sampled["no_conta_5d"].str[0]
            counts = sampled["stratum"].value_counts(normalize=True)
            self.assertGreater(counts.max(), 0.5)

    def test_collect_training_metadata(self):
        """Verifica metadados de periodo e estatisticas globais para serie conhecida."""
        df = pd.DataFrame({"data_lancto": ["2024-01-01", "2024-01-03"], "mont_mi": [10.0, 20.0]})
        meta = lof._collect_training_metadata(df)
        self.assertEqual(meta["training_period_start"], "2024-01-01")
        self.assertEqual(meta["training_period_end"], "2024-01-03")
        self.assertAlmostEqual(meta["global_avg"], 15.0, places=4)
        self.assertAlmostEqual(meta["global_median"], 15.0, places=4)

    def test_compute_degree_stats(self):
        """Verifica estatisticas e percentis com tratamento de array vazio e valores nao finitos."""
        stats = lof._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["p50"], 1.5, places=4)
        empty = lof._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)
        self.assertEqual(empty["max"], 0.0)


class TestLofMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._lof.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                lof.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._lof.TRAIN_PATH", fake_train):
                with patch("models._lof.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        lof.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



