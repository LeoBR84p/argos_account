import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import paths


class TestPaths(unittest.TestCase):
    def test_paths(self):
        """Verifica que caminhos principais estao definidos como objetos Path."""
        self.assertIsInstance(paths.SRC_DIR, Path)
        self.assertIsInstance(paths.PROJ_DIR, Path)
        self.assertIsInstance(paths.ANALYZE_DIR, Path)
        self.assertIsInstance(paths.AWS_KEY_PATH, Path)
        self.assertIsInstance(paths.PANEL_TRAIN_PATH, Path)
        self.assertIsInstance(paths.GENERAL_LOG_PATH, Path)
        self.assertIsInstance(paths.DRIFT_MONITOR_LOG_PATH, Path)
        self.assertIsInstance(paths.TESTS_LOG_PATH, Path)
        self.assertIsInstance(paths.ECOD_MODEL_PATH, Path)
        self.assertIsInstance(paths.ECOD_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.HBOS_MODEL_PATH, Path)
        self.assertIsInstance(paths.HBOS_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.COPOD_MODEL_PATH, Path)
        self.assertIsInstance(paths.COPOD_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.BENFORDREGRESSION_MODEL_PATH, Path)
        self.assertIsInstance(paths.BENFORDREGRESSION_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.KDEADAPTIVE_MODEL_PATH, Path)
        self.assertIsInstance(paths.KDEADAPTIVE_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.EIF_MODEL_PATH, Path)
        self.assertIsInstance(paths.EIF_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.KNN_MODEL_PATH, Path)
        self.assertIsInstance(paths.KNN_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.FABOD_MODEL_PATH, Path)
        self.assertIsInstance(paths.FABOD_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.MCD_MODEL_PATH, Path)
        self.assertIsInstance(paths.MCD_OUTPUT_PARQUET_PATH, Path)
        self.assertIsInstance(paths.GMM_MODEL_PATH, Path)
        self.assertIsInstance(paths.GMM_OUTPUT_PARQUET_PATH, Path)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


