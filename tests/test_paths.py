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

    def test_round6_contract_paths(self):
        """C1/C2: dicts IK so do painel_train e contexto do TCN no score, ao lado dos artefatos atuais."""
        self.assertEqual(paths.PANEL_SCORE_CONTEXT_PATH, paths.PROCESSED_DIR / "painel_score_context.parquet")
        self.assertEqual(paths.DICT_ACCOUNT_IK_TRAIN_PATH, paths.MODEL_ARTIFACTS_DIR / "dict_account_ik_train.json")
        self.assertEqual(paths.DICT_UNIT_IK_TRAIN_PATH, paths.MODEL_ARTIFACTS_DIR / "dict_unit_ik_train.json")
        self.assertNotEqual(paths.DICT_ACCOUNT_IK_TRAIN_PATH, paths.DICT_ACCOUNT_IK_PATH)
        self.assertNotEqual(paths.DICT_UNIT_IK_TRAIN_PATH, paths.DICT_UNIT_IK_PATH)

    def test_dead_aliases_removed(self):
        """HOME, AWS_KEY_PATH e os aliases DICT_ACCOUNT_PATH/DICT_UNIT_PATH nao tinham consumidores."""
        for name in ("HOME", "AWS_KEY_PATH", "DICT_ACCOUNT_PATH", "DICT_UNIT_PATH"):
            self.assertFalse(hasattr(paths, name), name)

    def test_runtime_root_from_env(self):
        """PROJ_DIR segue CONTABIL_RUNTIME_ROOT (o conftest aponta para um diretorio temporario)."""
        import os

        root = os.environ.get("CONTABIL_RUNTIME_ROOT", "").strip()
        if not root:
            self.skipTest("CONTABIL_RUNTIME_ROOT nao definido (execucao fora do pytest)")
        self.assertEqual(paths.PROJ_DIR, Path(root).resolve())
        self.assertEqual(paths.LOG_DIR, Path(root).resolve() / "log")
        self.assertEqual(paths.SRC_DIR, SRC)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


