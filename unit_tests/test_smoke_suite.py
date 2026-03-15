import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


TOP_LEVEL_MODULES = [
    "analyze_contamination",
    "analyze_embedding",
    "config",
    "ensembler",
    "features",
    "helpers",
    "ingestion",
    "paths",
    "set_contamination",
    "set_embedding",
    "train_embedding_ik",
]


def _standalone_dependency_stubs() -> dict[str, types.ModuleType]:
    class _NoGrad:
        def __call__(self, func=None):
            if func is None:
                return self
            return func

        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_numpy = types.ModuleType("numpy")
    fake_pandas = types.ModuleType("pandas")
    fake_polars = types.ModuleType("polars")
    fake_pyarrow = types.ModuleType("pyarrow")
    fake_pyarrow_parquet = types.ModuleType("pyarrow.parquet")
    fake_boto3 = types.ModuleType("boto3")
    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = object

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.no_grad = _NoGrad
    fake_torch_nn = types.ModuleType("torch.nn")
    fake_torch_nn.Module = object
    fake_torch_nn.functional = types.ModuleType("torch.nn.functional")
    fake_torch_optim = types.ModuleType("torch.optim")
    fake_torch_optim.AdamW = object
    fake_torch_utils = types.ModuleType("torch.utils")
    fake_torch_utils_data = types.ModuleType("torch.utils.data")
    fake_torch_utils_data.DataLoader = object
    fake_torch_utils_data.Dataset = object

    fake_torch.nn = fake_torch_nn
    fake_torch.optim = fake_torch_optim
    fake_torch.utils = fake_torch_utils
    fake_torch_utils.data = fake_torch_utils_data

    return {
        "numpy": fake_numpy,
        "pandas": fake_pandas,
        "polars": fake_polars,
        "pyarrow": fake_pyarrow,
        "pyarrow.parquet": fake_pyarrow_parquet,
        "boto3": fake_boto3,
        "torch": fake_torch,
        "torch.nn": fake_torch_nn,
        "torch.nn.functional": fake_torch_nn.functional,
        "torch.optim": fake_torch_optim,
        "torch.utils": fake_torch_utils,
        "torch.utils.data": fake_torch_utils_data,
        "tqdm": fake_tqdm,
    }


class TestSmokeSuite(unittest.TestCase):
    def test_top_level_modules_import(self):
        for module_name in TOP_LEVEL_MODULES:
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertIsNotNone(module)

    def test_models_package_import(self):
        module = importlib.import_module("models")
        self.assertEqual(module.__name__, "models")

    def test_standalone_tcn_script_import(self):
        module_path = ROOT / "_tcnautoencoder_s3_gpu.py"
        module_name = "_tcnautoencoder_s3_gpu_smoke"
        with patch.dict(sys.modules, _standalone_dependency_stubs(), clear=False):
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
                self.assertTrue(hasattr(module, "RunConfig"))
            finally:
                sys.modules.pop(module_name, None)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)