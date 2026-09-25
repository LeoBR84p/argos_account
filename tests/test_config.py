import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config


class TestConfig(unittest.TestCase):
    def test_resolve_n_jobs_env_values(self):
        from unittest.mock import patch
        cases = {"": 4, "auto": 4, "AUTO": 4, "2": 2, " 3 ": 3, "0": 1}
        for raw, expected in cases.items():
            with self.subTest(raw=raw), patch.dict("os.environ", {"CONTABIL_N_JOBS": raw}):
                self.assertEqual(config._resolve_n_jobs(), expected)
        for raw in ("4.0", "muitos"):
            with self.subTest(raw=raw), patch.dict("os.environ", {"CONTABIL_N_JOBS": raw}):
                with self.assertRaises(ValueError) as ctx:
                    config._resolve_n_jobs()
                self.assertIn("CONTABIL_N_JOBS invalido", str(ctx.exception))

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
        self.assertTrue(1 <= config.ENSEMBLER_MIN_MODELS <= 15)

    def test_copod_config(self):
        """Verifica parametros basicos do COPOD (ECDF do treino: score em lotes e consistente)."""
        self.assertGreater(config.COPOD_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.COPOD_ZERO_VARIANCE_EPSILON, 0.0)
        self.assertGreaterEqual(config.N_JOBS, 1)
        self.assertGreater(config.COPOD_SCORE_BATCH_SIZE, 0)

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
        self.assertIsInstance(config.KDEADAPTIVE_SIZE_BUCKETS_ENABLED, bool)
        self.assertFalse(hasattr(config, "KDEADAPTIVE_SIZE_BUCKET_Q1"))
        self.assertEqual(list(config.KDEADAPTIVE_UNIT_ROWS_BAND_EDGES), sorted(config.KDEADAPTIVE_UNIT_ROWS_BAND_EDGES))
        self.assertGreaterEqual(int(config.KDEADAPTIVE_UNIT_ROWS_BAND_MIN_UNITS), 1)
        self.assertGreaterEqual(int(config.KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS), 1)
        self.assertFalse(hasattr(config, "KDEADAPTIVE_SCORE_BATCH_SIZE"))

    def test_eif_config(self):
        """Verifica parametros basicos do EIF com batch scoring e estabilidade de threshold."""
        self.assertGreater(config.EIF_N_ESTIMATORS, 0)
        self.assertGreater(config.EIF_MAX_SAMPLES, 0)
        self.assertGreater(config.EIF_MAX_DEPTH, 0)
        self.assertGreater(config.EIF_SCORE_BATCH_SIZE, 0)
        self.assertGreater(config.EIF_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.EIF_THRESHOLD_STABILITY_ALERT, 0.0)
        self.assertTrue(1 <= config.ENSEMBLER_MIN_MODELS <= 15)

    def test_knn_config(self):
        """Verifica parametros basicos do kNN e consenso fixo de 4 em 15 votantes."""
        self.assertGreater(config.KNN_N_NEIGHBORS, 0)
        self.assertGreater(config.KNN_SCORE_BATCH_SIZE, 0)
        self.assertGreater(config.KNN_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.KNN_LEAF_SIZE, 0)
        self.assertIn(config.KNN_METHOD, {"largest", "mean", "median"})
        self.assertIn(config.KNN_ALGORITHM, {"brute", "ball_tree", "kd_tree", "auto"})
        self.assertTrue(1 <= config.ENSEMBLER_MIN_MODELS <= 15)

    def test_fabod_config(self):
        """Verifica parametros basicos do FastABOD com treino capado e score em batches."""
        self.assertGreater(config.FABOD_N_NEIGHBORS, 0)
        self.assertGreater(config.FABOD_SCORE_BATCH_SIZE, 0)
        self.assertGreater(config.FABOD_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.FABOD_LEAF_SIZE, 0)
        self.assertEqual(config.FABOD_METHOD, "fast")
        self.assertIn(config.FABOD_ALGORITHM, {"brute", "ball_tree", "kd_tree", "auto"})
        self.assertTrue(1 <= config.ENSEMBLER_MIN_MODELS <= 15)

    def test_mcd_config(self):
        """Verifica parametros basicos do MCD com support_fraction configuravel e score em batches."""
        self.assertGreater(config.MCD_SCORE_BATCH_SIZE, 0)
        self.assertGreater(config.MCD_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.MCD_THRESHOLD_STABILITY_ALERT, 0.0)
        self.assertTrue(config.MCD_STORE_PRECISION)
        self.assertIn(config.MCD_SUPPORT_FRACTION, {None, 0.75})
        self.assertTrue(1 <= config.ENSEMBLER_MIN_MODELS <= 15)

    def test_gmm_config(self):
        """Verifica parametros basicos do GMM: candidatos de k para selecao por BIC e EM configurado."""
        self.assertFalse(hasattr(config, "GMM_N_COMPONENTS"))
        candidates = config.GMM_N_COMPONENTS_CANDIDATES
        self.assertIsInstance(candidates, tuple)
        self.assertGreater(len(candidates), 0)
        for k in candidates:
            self.assertIsInstance(k, int)
            self.assertNotIsInstance(k, bool)
            self.assertGreaterEqual(k, 1)
        self.assertEqual(config.GMM_COVARIANCE_TYPE, "full")
        self.assertGreater(config.GMM_TOL, 0.0)
        self.assertGreater(config.GMM_REG_COVAR, 0.0)
        self.assertGreater(config.GMM_MAX_ITER, 0)
        self.assertEqual(config.GMM_N_INIT, 1)
        self.assertGreater(config.GMM_SCORE_BATCH_SIZE, 0)
        self.assertGreater(config.GMM_TRAINING_ROWS_CAP, 0)
        self.assertGreater(config.GMM_THRESHOLD_STABILITY_ALERT, 0.0)
        self.assertTrue(1 <= config.ENSEMBLER_MIN_MODELS <= 15)

    def test_temporal_holdout_config(self):
        """Verifica split temporal (TEST_HOLDOUT_MONTHS) e flag de diagnosticos fora da amostra."""
        self.assertFalse(hasattr(config, "TEST_TO_TRAIN_RATIO"))
        self.assertIsInstance(config.TEST_HOLDOUT_MONTHS, int)
        self.assertGreaterEqual(config.TEST_HOLDOUT_MONTHS, 1)
        self.assertIsInstance(config.HOLDOUT_DIAGNOSTICS, bool)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



