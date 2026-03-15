import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODELS_DIR = SRC / "models"
MODEL_FILES = sorted(
    path for path in MODELS_DIR.glob("_*.py") if path.name != "__init__.py"
)


class TestModelModuleImports(unittest.TestCase):
    def test_modules_import_when_loaded_from_models_directory(self):
        original_sys_path = list(sys.path)
        created_module_names: list[str] = []

        try:
            filtered_path = [
                entry
                for entry in sys.path
                if Path(entry).resolve() not in {SRC.resolve(), MODELS_DIR.resolve()}
            ]
            sys.path = [str(MODELS_DIR)] + filtered_path

            for module_path in MODEL_FILES:
                module_name = f"_import_check{module_path.stem}"
                spec = importlib.util.spec_from_file_location(module_name, module_path)
                self.assertIsNotNone(spec, msg=f"spec ausente para {module_path.name}")
                self.assertIsNotNone(spec.loader, msg=f"loader ausente para {module_path.name}")

                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                created_module_names.append(module_name)

                try:
                    spec.loader.exec_module(module)
                except Exception as exc:
                    self.fail(f"falha ao importar {module_path.name}: {type(exc).__name__}: {exc}")
        finally:
            sys.path = original_sys_path
            for module_name in created_module_names:
                sys.modules.pop(module_name, None)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)