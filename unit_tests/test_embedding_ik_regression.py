import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

fake_pyod = types.ModuleType("pyod")
fake_pyod_models = types.ModuleType("pyod.models")
fake_pyod_models.__path__ = []
fake_pyod_models_knn = types.ModuleType("pyod.models.knn")
setattr(fake_pyod_models_knn, "KNN", object)
sys.modules.setdefault("pyod", fake_pyod)
sys.modules.setdefault("pyod.models", fake_pyod_models)
sys.modules.setdefault("pyod.models.knn", fake_pyod_models_knn)

from models import _eif as eif
from models import _isoforest as isoforest
from models import _knn as knn
from models import _lof as lof


class TestEmbeddingIkRegression(unittest.TestCase):
    def test_target_modules_do_not_reference_autoencoder_embedding_dicts(self):
        old_references = [
            "DICT_ACCOUNT_AUTOENCODER_PATH",
            "DICT_UNIT_AUTOENCODER_PATH",
            "dict_account_autoencoder.json",
            "dict_unit_autoencoder.json",
        ]
        for module_name in ["_eif.py", "_lof.py", "_isoforest.py", "_knn.py"]:
            with self.subTest(module=module_name):
                module_text = (SRC / "models" / module_name).read_text(encoding="utf-8")
                for old_reference in old_references:
                    self.assertNotIn(old_reference, module_text)

    def test_target_modules_load_embedding_dictionary_with_bom(self):
        payload = {
            "category_to_vector": {
                "OOV": [0.0, 0.0, 0.0],
                "AUTO": [1.0, 1.0, 1.0],
                "ADM": [2.0, 2.0, 2.0],
            }
        }
        loaders = [eif._load_embedding_dictionary, lof._load_embedding_dictionary, isoforest._load_embedding_dictionary, knn._load_embedding_dictionary]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "dict_account_ik.json"
            path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8-sig")

            for loader in loaders:
                with self.subTest(loader=loader.__module__):
                    loaded = loader(path, "area_depto")
                    self.assertEqual(loaded["embedding_dim"], 3)
                    self.assertIn("AUTO", loaded["category_to_vector"])
                    self.assertEqual(loaded["category_to_vector"]["ADM"], [2.0, 2.0, 2.0])


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)