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
        self.assertIsInstance(paths.PANEL_TRAIN_PATH, Path)
        self.assertIsInstance(paths.GENERAL_LOG_PATH, Path)
        self.assertIsInstance(paths.DRIFT_MONITOR_LOG_PATH, Path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
