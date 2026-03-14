import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config


class TestConfig(unittest.TestCase):
    def test_autoencoder_config(self):
        """Verifica defaults de treinamento do autoencoder para reproducibilidade regulatoria."""
        cfg = config.AUTOENCODER_CONFIG
        self.assertGreater(cfg.batch_size, 0)
        self.assertGreater(cfg.learning_rate, 0)
        self.assertEqual(cfg.bottleneck_dim, 6)

    def test_tcn_autoencoder_config(self):
        """Verifica defaults de treinamento do TCN incluindo scheduler e paciencia."""
        cfg = config.TCN_AUTOENCODER_CONFIG
        self.assertGreater(cfg.batch_size, 0)
        self.assertGreater(cfg.learning_rate, 0)
        self.assertEqual(cfg.scheduler_factor, config.AUTOENCODER_CONFIG.scheduler_factor)

    def test_ecod_config(self):
        """Verifica parametros basicos do ECOD e protecao de variancia zero."""
        self.assertGreater(config.ECOD_SCORE_BATCH_SIZE, 0)
        self.assertGreater(config.ECOD_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.ECOD_ZERO_VARIANCE_EPSILON, 0.0)
        self.assertIn("mont_mi_z", config.ECOD_FEATURE_COLUMNS)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
