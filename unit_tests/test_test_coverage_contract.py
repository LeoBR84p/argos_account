import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


DETAILED_TESTS = {
    "_tcnautoencoder_s3_gpu.py": ["unit_tests/test_tcnautoencoder_s3_gpu.py"],
    "src/analyze_contamination.py": ["unit_tests/test_analyze_contamination.py"],
    "src/analyze_embedding.py": ["unit_tests/test_analyze_embedding.py"],
    "src/config.py": ["unit_tests/test_config.py"],
    "src/ensembler.py": ["unit_tests/test_ensembler.py"],
    "src/features.py": ["unit_tests/test_features.py"],
    "src/helpers.py": ["unit_tests/test_helpers.py"],
    "src/ingestion.py": ["unit_tests/test_ingestion.py"],
    "src/paths.py": ["unit_tests/test_paths.py"],
    "src/set_contamination.py": ["unit_tests/test_set_contamination.py"],
    "src/set_embedding.py": ["unit_tests/test_set_embedding.py"],
    "src/train_embedding_ik.py": ["unit_tests/test_train_embedding_ik.py"],
    "src/models/__init__.py": ["unit_tests/test_models_package.py"],
    "src/models/_autoencoder.py": ["unit_tests/test_autoencoder.py"],
    "src/models/_benford.py": ["unit_tests/test_benford.py"],
    "src/models/_benfordregression.py": ["unit_tests/test_benfordregression.py"],
    "src/models/_copod.py": ["unit_tests/test_copod.py"],
    "src/models/_ecod.py": ["unit_tests/test_ecod.py"],
    "src/models/_eif.py": ["unit_tests/test_eif.py", "unit_tests/test_embedding_ik_regression.py"],
    "src/models/_fastabod.py": ["unit_tests/test_fastabod.py"],
    "src/models/_gmm.py": ["unit_tests/test_gmm.py"],
    "src/models/_hbos.py": ["unit_tests/test_hbos.py"],
    "src/models/_iqr.py": ["unit_tests/test_iqr.py"],
    "src/models/_isoforest.py": ["unit_tests/test_isoforest.py", "unit_tests/test_embedding_ik_regression.py"],
    "src/models/_kdeadaptive.py": ["unit_tests/test_kdeadaptive.py"],
    "src/models/_knn.py": ["unit_tests/test_knn.py", "unit_tests/test_embedding_ik_regression.py"],
    "src/models/_lof.py": ["unit_tests/test_lof.py", "unit_tests/test_embedding_ik_regression.py"],
    "src/models/_mcd.py": ["unit_tests/test_mcd.py"],
    "src/models/_tcnautoencoder.py": ["unit_tests/test_tcn_autoencoder.py"],
}


SMOKE_TESTS = {
    "_tcnautoencoder_s3_gpu.py": ["unit_tests/test_smoke_suite.py"],
    "src/analyze_contamination.py": ["unit_tests/test_smoke_suite.py"],
    "src/analyze_embedding.py": ["unit_tests/test_smoke_suite.py"],
    "src/config.py": ["unit_tests/test_smoke_suite.py"],
    "src/ensembler.py": ["unit_tests/test_smoke_suite.py"],
    "src/features.py": ["unit_tests/test_smoke_suite.py"],
    "src/helpers.py": ["unit_tests/test_smoke_suite.py"],
    "src/ingestion.py": ["unit_tests/test_smoke_suite.py"],
    "src/paths.py": ["unit_tests/test_smoke_suite.py"],
    "src/set_contamination.py": ["unit_tests/test_smoke_suite.py"],
    "src/set_embedding.py": ["unit_tests/test_smoke_suite.py"],
    "src/train_embedding_ik.py": ["unit_tests/test_smoke_suite.py"],
    "src/models/__init__.py": ["unit_tests/test_smoke_suite.py", "unit_tests/test_models_package.py"],
    "src/models/_autoencoder.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_benford.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_benfordregression.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_copod.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_ecod.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_eif.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_fastabod.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_gmm.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_hbos.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_iqr.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_isoforest.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_kdeadaptive.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_knn.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_lof.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_mcd.py": ["unit_tests/test_model_module_imports.py"],
    "src/models/_tcnautoencoder.py": ["unit_tests/test_model_module_imports.py"],
}


def _source_files() -> list[str]:
    root_python = [path.relative_to(ROOT).as_posix() for path in ROOT.glob("*.py")]
    src_python = [path.relative_to(ROOT).as_posix() for path in SRC.rglob("*.py")]
    return sorted(root_python + src_python)


class TestCoverageContract(unittest.TestCase):
    def test_every_python_source_file_has_detailed_test_association(self):
        self.assertEqual(set(_source_files()), set(DETAILED_TESTS))

    def test_every_python_source_file_has_smoke_test_association(self):
        self.assertEqual(set(_source_files()), set(SMOKE_TESTS))

    def test_mapped_test_files_exist(self):
        for mapping in (DETAILED_TESTS, SMOKE_TESTS):
            for source_file, test_files in mapping.items():
                with self.subTest(source=source_file):
                    self.assertTrue(test_files)
                    for test_file in test_files:
                        self.assertTrue((ROOT / test_file).exists(), msg=f"Arquivo de teste ausente: {test_file}")


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)