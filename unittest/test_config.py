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


if __name__ == "__main__":
    unittest.main(verbosity=2)
