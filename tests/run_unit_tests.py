from __future__ import annotations

from _config_tests import build_full_module_suite, one_to_one_test_paths, run_test_files


def main() -> int:
    return run_test_files(
        test_files=one_to_one_test_paths(),
        suite_name="unit_tests",
        module_prefix="_unit",
        suite_builder=build_full_module_suite,
    )


if __name__ == "__main__":
    raise SystemExit(main())
