import pkgutil
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODELS_DIR = SRC / "models"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import models


class TestModelsPackage(unittest.TestCase):
    def test_package_docstring_mentions_modules_and_artifacts(self):
        doc = models.__doc__ or ""
        self.assertIsInstance(doc, str)
        self.assertIn("Model modules", doc)
        self.assertIn("artifacts", doc)

    def test_package_path_points_to_models_directory(self):
        package_paths = [Path(path).resolve() for path in models.__path__]
        self.assertIn(MODELS_DIR.resolve(), package_paths)

    def test_package_discovery_lists_private_model_modules(self):
        discovered = {module.name for module in pkgutil.iter_modules(models.__path__)}
        self.assertIn("_autoencoder", discovered)
        self.assertIn("_benford", discovered)
        self.assertIn("_tcnautoencoder", discovered)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)