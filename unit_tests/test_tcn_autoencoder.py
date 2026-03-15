import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

sys.modules.setdefault("shap", MagicMock())
from models import _tcnautoencoder as tcn
class TestTcnAutoencoder(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica mapeamento de categoria nula e vazia para AUTO/OOV no TCN."""
        self.assertEqual(tcn._normalize_category(None, True), "AUTO")
        self.assertEqual(tcn._normalize_category(None, False), "OOV")
        self.assertEqual(tcn._normalize_category(" ", True), "AUTO")
        self.assertEqual(tcn._normalize_category(" AB ", False), "AB")

    def test_to_float32_feature(self):
        """Verifica limpeza de NaN e infinitos em vetor float32 no TCN."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = tcn._to_float32_feature(s, fill_value=-3.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -3.0, -3.0, -3.0], dtype=np.float32), decimal=4)

    def test_prepare_scalar_matrix(self):
        """Verifica shape escalar do TCN com clipping e dados finitos."""
        df = pd.DataFrame(
            {
                "mont_mi_z": [1e9, np.nan],
                "tipo_doc_hot": [1, 0],
                "sin_data": [0.1, 0.2],
                "cos_data": [0.3, 0.4],
                "dias_ultimo": [1, np.nan],
                "e_primeiro": [1, 0],
                "log1p_var_median_3m": [0.5, 0.6],
            }
        )
        m, names = tcn._prepare_scalar_matrix(df)
        self.assertEqual(m.shape, (2, 7))
        self.assertEqual(len(names), 7)
        self.assertTrue(np.isfinite(m).all())

    def test_build_vocabs_from_train(self):
        """Verifica vocabulos com OOV no indice zero e AUTO no vocab de unidade."""
        df = pd.DataFrame({"no_conta_5d": ["10000", "20000"], "area_depto": ["A", None]})
        av, uv = tcn._build_vocabs_from_train(df)
        self.assertEqual(av["OOV"], 0)
        self.assertEqual(uv["OOV"], 0)
        self.assertIn("AUTO", uv)

    def test_map_category_to_index(self):
        """Verifica mapeamento de categorias para indices no TCN."""
        vocab = {"OOV": 0, "AUTO": 1, "A": 2}
        s = pd.Series(["A", "X", None])
        out = tcn._map_category_to_index(s, vocab, fill_auto=True)
        assert_array_almost_equal(out, np.array([2, 0, 1], dtype=np.int64), decimal=0)

    def test_calibrate_threshold(self):
        """Verifica calibracao por quantil e retorno infinito para entrada vazia."""
        vals = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        q = tcn._calibrate_threshold(vals, anomaly_significance_level=0.5)
        self.assertAlmostEqual(q, 1.5, places=4)
        self.assertEqual(tcn._calibrate_threshold(np.array([], dtype=np.float32), 0.005), float("inf"))

    def test_compute_degree_stats(self):
        """Verifica estatisticas de grau para vetor conhecido e para vetor vazio."""
        stats = tcn._compute_degree_stats(np.array([1.0, 2.0, 3.0], dtype=np.float64))
        self.assertAlmostEqual(stats["p50"], 2.0, places=4)
        empty = tcn._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)

    def test_build_sliding_windows(self):
        """Verifica geracao de janelas com exclusao de grupos curtos e endpoints consistentes."""
        empty = tcn._build_sliding_windows(pd.DataFrame(), sequence_length=3)
        self.assertEqual(empty.count, 0)

        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4", "5"],
                "emp": ["E1", "E1", "E1", "E2", "E2"],
                "no_conta_5d": ["11111", "11111", "11111", "22222", "22222"],
                "area_depto": ["A", "A", "A", "B", "B"],
                "data_lancto": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-01", "2024-01-02"]),
            }
        )
        spec = tcn._build_sliding_windows(df, sequence_length=3)
        self.assertEqual(spec.count, 1)
        self.assertEqual(len(spec.endpoint_sorted_pos), len(spec.endpoint_row_idx))

    def test_build_global_reference_stats(self):
        """Verifica media e mediana globais com fallback para base sem valores validos."""
        avg, med = tcn._build_global_reference_stats(pd.DataFrame({"mont_mi": [10.0, 20.0]}))
        self.assertAlmostEqual(avg, 15.0, places=4)
        self.assertAlmostEqual(med, 15.0, places=4)
        avg0, med0 = tcn._build_global_reference_stats(pd.DataFrame({"mont_mi": [np.nan]}))
        self.assertEqual(avg0, 0.0)
        self.assertEqual(med0, 0.0)

    def test_compute_shap_values_temporal(self):
        """Verifica que SHAP temporal retorna agregacao por feature e pico por timestep."""

        class DummyModel(tcn.TcnAutoencoder):
            scalar_dim = 2

            def __init__(self):
                tcn.nn.Module.__init__(self)

            def eval(self):
                return self

            def forward_dense(self, x_full_seq):
                return x_full_seq[:, :, : self.scalar_dim]

        arr = np.array(
            [
                [[1.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [3.0, 3.0, 3.0, 3.0]],
            ],
            dtype=np.float32,
        )

        class FakeExplainer:
            def __init__(self, wrapped, background_tensor):
                self.wrapped = wrapped
                self.background_tensor = background_tensor

            def shap_values(self, target_tensor):
                return arr

        background_np = np.zeros((2, 3, 4), dtype=np.float32)
        target_np = np.zeros((2, 3, 4), dtype=np.float32)

        with patch.object(tcn.shap, "GradientExplainer", FakeExplainer):
            shap_values, peak_timestep, peak_contribution = tcn._compute_shap_values_temporal(
                DummyModel(),
                background_np,
                target_np,
                batch_size=16,
                device=tcn.torch.device("cpu"),
            )

        self.assertEqual(shap_values.shape, (2, 4))
        assert_array_almost_equal(peak_timestep, np.array([1, 2], dtype=np.int32), decimal=0)
        assert_array_almost_equal(peak_contribution, np.array([2.0, 3.0], dtype=np.float32), decimal=4)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



