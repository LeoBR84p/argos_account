import sys
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

sys.modules.setdefault("shap", MagicMock())
from models import _autoencoder as autoencoder
class _DummyAE:
    def __init__(self):
        self.loaded = False

    def load_state_dict(self, state_dict, strict=True):
        if state_dict == "bad":
            raise RuntimeError("bad state")
        self.loaded = True

    def eval(self):
        return self

    def __call__(self, scalar_x, account_idx, unit_idx):
        recon = scalar_x + 1.0
        target = scalar_x
        return recon, target


class TestAutoencoder(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica mapeamento de categoria para tokens AUTO/OOV no autoencoder."""
        self.assertEqual(autoencoder._normalize_category(None, True), "AUTO")
        self.assertEqual(autoencoder._normalize_category(None, False), "OOV")
        self.assertEqual(autoencoder._normalize_category("", True), "AUTO")
        self.assertEqual(autoencoder._normalize_category(" AB ", False), "AB")

    def test_to_float32_feature(self):
        """Verifica limpeza de NaN e infinitos para vetor float32."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = autoencoder._to_float32_feature(s, fill_value=-2.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -2.0, -2.0, -2.0], dtype=np.float32), decimal=4)

    def test_prepare_scalar_matrix(self):
        """Verifica matriz escalar com shape esperado, clipping e tratamento de NaN."""
        df = pd.DataFrame(
            {
                "mont_mi_z": [np.nan, 1e9],
                "tipo_doc_hot": [1, 0],
                "sin_data": [0.1, 0.2],
                "cos_data": [0.3, 0.4],
                "dias_ultimo": [1, np.nan],
                "e_primeiro": [1, 0],
                "log1p_var_median_3m": [0.5, 0.6],
            }
        )
        m, names = autoencoder._prepare_scalar_matrix(df)
        self.assertEqual(m.shape, (2, 7))
        self.assertEqual(len(names), 7)
        self.assertTrue(np.isfinite(m).all())
        self.assertLessEqual(float(np.max(np.abs(m))), float(autoencoder.FEATURE_ABS_CLIP))

    def test_map_category_to_index(self):
        """Verifica mapeamento de token conhecido, ausente e AUTO para indices corretos."""
        vocab = {"OOV": 0, "AUTO": 1, "A": 2}
        s = pd.Series(["A", "X", None])
        out1 = autoencoder._map_category_to_index(s, vocab, fill_auto=False)
        out2 = autoencoder._map_category_to_index(s, vocab, fill_auto=True)
        assert_array_almost_equal(out1, np.array([2, 0, 0], dtype=np.int64), decimal=0)
        assert_array_almost_equal(out2, np.array([2, 0, 1], dtype=np.int64), decimal=0)

    def test_build_vocabs_from_train(self):
        """Verifica vocabulos com OOV no indice zero e token AUTO no vocab de unidade."""
        df = pd.DataFrame({"no_conta_5d": ["10000", "20000"], "area_depto": ["A", None]})
        av, uv = autoencoder._build_vocabs_from_train(df)
        self.assertEqual(av["OOV"], 0)
        self.assertEqual(uv["OOV"], 0)
        self.assertIn("AUTO", uv)
        self.assertIn("10000", av)

    def test_calibrate_threshold(self):
        """Verifica threshold por quantil e fallback infinito para vetor vazio."""
        vals = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        q = autoencoder._calibrate_threshold(vals, anomaly_significance_level=0.5)
        self.assertAlmostEqual(q, 1.5, places=4)
        self.assertEqual(autoencoder._calibrate_threshold(np.array([], dtype=np.float32), 0.005), float("inf"))

    def test_compute_degree_stats(self):
        """Verifica estatisticas de grau com filtro de nao finitos e vetor vazio."""
        stats = autoencoder._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["p50"], 1.5, places=4)
        empty = autoencoder._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)

    def test_apply_noise_on_batch(self):
        """Verifica aplicacao de ruido com fraction zero e total preservando shape."""
        x = torch.zeros((4, 3), dtype=torch.float32)
        same = autoencoder._apply_noise_on_batch(x, fraction=0.0, noise_std=1.0)
        self.assertTrue(torch.equal(same, x))
        noisy = autoencoder._apply_noise_on_batch(x, fraction=1.0, noise_std=1.0)
        self.assertEqual(tuple(noisy.shape), (4, 3))
        self.assertFalse(torch.equal(noisy, x))

    def test_maybe_warm_start(self):
        """Verifica warm start desabilitado, valido e invalido com modo estrito."""
        model = _DummyAE()
        info = autoencoder._maybe_warm_start(cast(Any, model), Path("x.pt"), strict_warm_start=False, warm_start=False, device=torch.device("cpu"))
        self.assertFalse(info["warm_start_used"])

        with patch("pathlib.Path.exists", return_value=True), patch("models._autoencoder.torch.load", return_value={"state_dict": {"w": 1}}):
            info2 = autoencoder._maybe_warm_start(cast(Any, model), Path("x.pt"), strict_warm_start=False, warm_start=True, device=torch.device("cpu"))
        self.assertTrue(info2["warm_start_used"])

        bad_model = _DummyAE()
        with patch("pathlib.Path.exists", return_value=True), patch("models._autoencoder.torch.load", return_value={"state_dict": "bad"}):
            with self.assertRaises(RuntimeError):
                autoencoder._maybe_warm_start(cast(Any, bad_model), Path("x.pt"), strict_warm_start=True, warm_start=True, device=torch.device("cpu"))

    def test_compute_reconstruction_errors(self):
        """Verifica calculo de erro de reconstrucao com shape e dtype corretos."""
        model = _DummyAE()
        scalar = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        idx = np.array([0, 1], dtype=np.int64)
        out = autoencoder._compute_reconstruction_errors(cast(Any, model), scalar, idx, idx, batch_size=1, device=torch.device("cpu"), progress_desc="x")
        self.assertEqual(out.shape, (2,))
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0]), 1.0, places=4)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



