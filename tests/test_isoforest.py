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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



