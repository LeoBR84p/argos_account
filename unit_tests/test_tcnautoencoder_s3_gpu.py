import importlib.util
import json
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "_tcnautoencoder_s3_gpu.py"


def _dependency_stubs() -> dict[str, types.ModuleType]:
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


def _load_module():
    module_name = "_tcnautoencoder_s3_gpu_under_test"
    with patch.dict(sys.modules, _dependency_stubs(), clear=False):
        spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
        if spec is None or spec.loader is None:
            raise AssertionError("Falha ao criar spec do modulo standalone")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
            return module
        finally:
            sys.modules.pop(module_name, None)


class TestTcnAutoencoderS3Gpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_parse_s3_base_url_extracts_bucket_and_prefix(self):
        loc = self.mod.parse_s3_base_url("https://bucket-exemplo.s3.sa-east-1.amazonaws.com/base/path/")
        self.assertEqual(loc.bucket, "bucket-exemplo")
        self.assertEqual(loc.prefix, "base/path")

    def test_parse_s3_base_url_rejects_invalid_host(self):
        with self.assertRaises(ValueError):
            self.mod.parse_s3_base_url("https://example.com/base/path/")

    def test_s3_join_handles_empty_and_nested_prefixes(self):
        self.assertEqual(self.mod.s3_join("", "arquivo.parquet"), "arquivo.parquet")
        self.assertEqual(self.mod.s3_join("base/prefix", "arquivo.parquet"), "base/prefix/arquivo.parquet")
        self.assertEqual(self.mod.s3_join("base/prefix/", "/arquivo.parquet"), "base/prefix/arquivo.parquet")

    def test_make_local_dirs_creates_expected_structure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "workspace"
            dirs = self.mod.make_local_dirs(root)
            self.assertEqual(set(dirs.keys()), {"root", "input", "output", "model", "log"})
            for path in dirs.values():
                self.assertTrue(path.exists())
                self.assertTrue(path.is_dir())

    def test_jsonl_logger_writes_single_json_line(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "pipeline_log.jsonl"
            logger = self.mod.JsonlLogger(log_path, executed_file="_tcnautoencoder_s3_gpu.py")
            start = datetime.now()
            logger.log("baixar_insumos", start, {"status": "ok"})

            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertEqual(payload["arquivo"], "_tcnautoencoder_s3_gpu.py")
            self.assertEqual(payload["etapa"], "baixar_insumos")
            self.assertEqual(payload["resultado"], {"status": "ok"})

    def test_download_and_upload_delegate_to_s3_client(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = Path(tmpdir) / "subdir" / "arquivo.parquet"
            s3_client = MagicMock()

            self.mod.download_file(s3_client, "bucket", "base/arquivo.parquet", local_path)
            s3_client.download_file.assert_called_once_with("bucket", "base/arquivo.parquet", str(local_path))
            self.assertTrue(local_path.parent.exists())

            self.mod.upload_file(s3_client, local_path, "bucket", "saida/arquivo.parquet")
            s3_client.upload_file.assert_called_once_with(str(local_path), "bucket", "saida/arquivo.parquet")


if __name__ == "__main__":
    unittest.main()