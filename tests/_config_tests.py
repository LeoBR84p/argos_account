from __future__ import annotations

import importlib.util
import shutil
import sys
import time
import traceback
import unittest
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
UNIT_TESTS_DIR = ROOT / "tests"
AUX_TEST_DIR = UNIT_TESTS_DIR / "aux_test"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from helpers import get_tests_logger, log_test_event

# Strict 1:1 test file list for project Python modules.
ONE_TO_ONE_TEST_FILES = [
    "test_analyze_ia.py",
    "test_analyze_contamination.py",
    "test_analyze_contamination_single.py",
    "test_analyze_embedding.py",
    "test_autoencoder.py",
    "test_benford.py",
    "test_benfordregression.py",
    "test_config.py",
    "test_copod.py",
    "test_ecod.py",
    "test_eif.py",
    "test_fastabod.py",
    "test_features.py",
    "test_gmm.py",
    "test_general_ledger.py",
    "test_hbos.py",
    "test_helpers.py",
    "test_ingestion.py",
    "test_iqr.py",
    "test_isoforest.py",
    "test_kdeadaptive.py",
    "test_knn.py",
    "test_lof.py",
    "test_mcd.py",
    "test_models_package.py",
    "test_outcome_reader.py",
    "test_paths.py",
    "test_set_contamination.py",
    "test_set_embedding.py",
    "test_tcn_autoencoder.py",
    "test_train_embedding_ik.py",
    "test_probability.py",
    "test_proxy.py",
    "test_convert_config2json.py",
]

# Smoke selection: one representative test method per 1:1 file.
SMOKE_TEST_BY_FILE = {
    "test_analyze_ia.py": "test_resolve_output_paths_without_timestamp",
    "test_analyze_contamination.py": "test_prepare_reference_keys_normalizes_and_adds_columns",
    "test_analyze_contamination_single.py": "test_resolve_model_argument_accepts_name_and_index",
    "test_analyze_embedding.py": "test_compute_entity_profiles_shapes_and_exclusions",
    "test_autoencoder.py": "test_normalize_category",
    "test_benford.py": "test_get_first_digit",
    "test_benfordregression.py": "test_universal_vectors_sum_to_one",
    "test_config.py": "test_autoencoder_config",
    "test_copod.py": "test_prepare_scalar_matrix_uses_7_features",
    "test_ecod.py": "test_prepare_scalar_matrix_uses_fallback_column",
    "test_eif.py": "test_c_factor_non_negative",
    "test_fastabod.py": "test_predict_fastabod_rule_and_degree_signal",
    "test_features.py": "test_normalize_category",
    "test_gmm.py": "test_predict_gmm_rule_and_degree_signal",
    "test_general_ledger.py": "test_ensure_project_dirs",
    "test_hbos.py": "test_prepare_scalar_matrix_uses_4_features",
    "test_helpers.py": "test_format_dt",
    "test_ingestion.py": "test_ensure_project_dirs",
    "test_iqr.py": "test_validate_required_columns",
    "test_isoforest.py": "test_normalize_category",
    "test_kdeadaptive.py": "test_load_columns_include_kde_features",
    "test_knn.py": "test_predict_knn_rule_and_degree_signal",
    "test_lof.py": "test_normalize_category",
    "test_mcd.py": "test_predict_mcd_rule_and_degree_signal",
    "test_models_package.py": "test_package_docstring_mentions_modules_and_artifacts",
    "test_outcome_reader.py": "test_sorted_models_by_source_file",
    "test_paths.py": "test_paths",
    "test_set_contamination.py": "test_update_config_value_preserves_inline_comment",
    "test_set_embedding.py": "test_update_preserves_inline_comment",
    "test_tcn_autoencoder.py": "test_normalize_category",
    "test_train_embedding_ik.py": "test_train_pipeline_writes_dicts_and_meta",
    "test_probability.py": "test_boundaries_exact",
    "test_proxy.py": "test_basic_url_format",
    "test_convert_config2json.py": "test_uppercase_name_with_scalar_is_supported",
}


def ensure_aux_test_dir() -> Path:
    AUX_TEST_DIR.mkdir(parents=True, exist_ok=True)
    return AUX_TEST_DIR


def clean_aux_test_dir() -> None:
    if AUX_TEST_DIR.exists():
        shutil.rmtree(AUX_TEST_DIR, ignore_errors=True)


def one_to_one_test_paths() -> list[Path]:
    return [UNIT_TESTS_DIR / name for name in ONE_TO_ONE_TEST_FILES]


def load_module_from_path(path: Path, *, module_prefix: str) -> tuple[str, ModuleType]:
    module_name = f"{module_prefix}_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Falha ao criar spec para {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        return module_name, module
    except Exception:
        sys.modules.pop(module_name, None)
        raise


def iter_cases(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_cases(item)
        else:
            yield item


def build_full_module_suite(_test_file: Path, module: ModuleType) -> tuple[unittest.TestSuite, dict[str, Any]]:
    return unittest.defaultTestLoader.loadTestsFromModule(module), {}


def build_smoke_suite(test_file: Path, module: ModuleType) -> tuple[unittest.TestSuite, dict[str, Any]]:
    full_suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    cases = list(iter_cases(full_suite))
    if not cases:
        return unittest.TestSuite(), {"selected_smoke_test": "", "selection_rule": "module_without_tests"}

    method_name = SMOKE_TEST_BY_FILE.get(test_file.name, "")
    if method_name:
        for case in cases:
            if case.id().endswith(f".{method_name}"):
                return unittest.TestSuite([case]), {
                    "selected_smoke_test": case.id(),
                    "selection_rule": "catalog_method_name",
                }

    selected = cases[0]
    return unittest.TestSuite([selected]), {
        "selected_smoke_test": selected.id(),
        "selection_rule": "first_discovered_test",
    }


def run_test_files(
    *,
    test_files: list[Path],
    suite_name: str,
    module_prefix: str,
    suite_builder,
) -> int:
    ensure_aux_test_dir()
    logger = get_tests_logger()
    overall_success = True

    for test_file in test_files:
        print(f"\n=== Running {test_file.name} ({suite_name}) ===")
        started = time.perf_counter()
        module_name = None

        try:
            module_name, module = load_module_from_path(test_file, module_prefix=module_prefix)
            suite, suite_extra = suite_builder(test_file, module)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            log_test_event(
                logger,
                executed_file=test_file,
                suite_name=suite_name,
                tests_run=result.testsRun,
                failures=len(result.failures),
                errors=len(result.errors),
                skipped=len(getattr(result, "skipped", [])),
                expected_failures=len(getattr(result, "expectedFailures", [])),
                unexpected_successes=len(getattr(result, "unexpectedSuccesses", [])),
                duration_seconds=time.perf_counter() - started,
                extra=suite_extra,
            )
            overall_success = overall_success and result.wasSuccessful()
        except Exception:
            traceback.print_exc()
            log_test_event(
                logger,
                executed_file=test_file,
                suite_name=suite_name,
                tests_run=0,
                failures=0,
                errors=1,
                skipped=0,
                expected_failures=0,
                unexpected_successes=0,
                duration_seconds=time.perf_counter() - started,
                extra={"exception": "runner_error"},
            )
            overall_success = False
        finally:
            if module_name is not None:
                sys.modules.pop(module_name, None)

    clean_aux_test_dir()
    return 0 if overall_success else 1


def log_e2e_stage(stage: str, ok: bool, *, extra: dict[str, Any] | None = None) -> None:
    logger = get_tests_logger()
    log_test_event(
        logger,
        executed_file=Path("run_end2end_tests.py"),
        suite_name="e2e_tests",
        tests_run=1,
        failures=0 if ok else 1,
        errors=0,
        skipped=0,
        expected_failures=0,
        unexpected_successes=0,
        duration_seconds=0.0,
        extra={"stage": stage, **(extra or {})},
    )


def timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
