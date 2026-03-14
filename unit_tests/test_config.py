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

    def test_hbos_config(self):
        """Verifica parametros basicos do HBOS e observabilidade de bins."""
        self.assertGreater(config.HBOS_SCORE_BATCH_SIZE, 0)
        self.assertGreater(config.HBOS_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.HBOS_ZERO_VARIANCE_EPSILON, 0.0)
        self.assertGreaterEqual(config.HBOS_MAX_BINS, config.HBOS_MIN_BINS)
        self.assertEqual(config.ENSEMBLER_MIN_MODELS, 4)

    def test_copod_config(self):
        """Verifica parametros basicos do COPOD e contrato sem score em batches."""
        self.assertGreater(config.COPOD_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.COPOD_ZERO_VARIANCE_EPSILON, 0.0)
        self.assertEqual(config.COPOD_N_JOBS, -1)
        self.assertFalse(hasattr(config, "COPOD_SCORE_BATCH_SIZE"))

    def test_benfordregression_config(self):
        """Verifica parametros basicos do BenfordRegression e contrato sem score em batches."""
        self.assertGreater(config.BENFORDREGRESSION_MIN_LANCAMENTOS, 0)
        self.assertGreater(config.BENFORDREGRESSION_RF_N_ESTIMATORS, 0)
        self.assertGreater(config.BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF, 0)
        self.assertGreater(config.BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT, 0.0)
        self.assertFalse(hasattr(config, "BENFORDREGRESSION_SCORE_BATCH_SIZE"))

    def test_kdeadaptive_config(self):
        """Verifica parametros basicos do KDEAdaptive e contrato sem score em batches."""
        self.assertGreater(config.KDEADAPTIVE_MIN_LANCAMENTOS, 0)
        self.assertGreater(config.KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT, 0)
        self.assertGreater(config.KDEADAPTIVE_GLOBAL_TRAIN_CAP, 0)
        self.assertGreater(config.KDEADAPTIVE_ALPHA, 0.0)
        self.assertGreater(config.KDEADAPTIVE_H_CLIP_MAX, config.KDEADAPTIVE_H_CLIP_MIN)
        self.assertGreater(config.KDEADAPTIVE_H_GLOBAL_MIN, 0.0)
        self.assertGreater(config.KDEADAPTIVE_SCALE_EPSILON, 0.0)
        self.assertGreater(config.KDEADAPTIVE_SCORE_CHUNK_SIZE, 0)
        self.assertGreater(config.KDEADAPTIVE_THRESHOLD_STABILITY_ALERT, 0.0)
        self.assertFalse(hasattr(config, "KDEADAPTIVE_SCORE_BATCH_SIZE"))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
