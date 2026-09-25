from __future__ import annotations

import json
import sys
import types
import unittest
import unittest.mock
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import convert_config2json


class TestToPlainValue(unittest.TestCase):
    def test_scalar_values_returned_as_is(self):
        self.assertEqual(convert_config2json._to_plain_value(42), 42)
        self.assertEqual(convert_config2json._to_plain_value("hello"), "hello")
        self.assertAlmostEqual(convert_config2json._to_plain_value(3.14), 3.14)
        self.assertIsNone(convert_config2json._to_plain_value(None))

    def test_path_converted_to_string(self):
        result = convert_config2json._to_plain_value(Path("/some/path"))
        self.assertIsInstance(result, str)

    def test_list_items_recursed(self):
        result = convert_config2json._to_plain_value([Path("some/path"), 1])
        self.assertIsInstance(result[0], str)
        self.assertEqual(result[1], 1)

    def test_tuple_converted_to_list(self):
        result = convert_config2json._to_plain_value((1, 2))
        self.assertIsInstance(result, list)
        self.assertEqual(result, [1, 2])

    def test_set_converted_to_sorted_list(self):
        result = convert_config2json._to_plain_value({"b", "a"})
        self.assertIsInstance(result, list)
        self.assertEqual(sorted(result), ["a", "b"])

    def test_dict_keys_stringified(self):
        result = convert_config2json._to_plain_value({1: "one", 2: "two"})
        self.assertIn("1", result)
        self.assertIn("2", result)

    def test_dataclass_converted_to_dict(self):
        @dataclass
        class Cfg:
            alpha: float = 0.5
            name: str = "test"

        result = convert_config2json._to_plain_value(Cfg())
        self.assertIsInstance(result, dict)
        self.assertEqual(result["alpha"], 0.5)
        self.assertEqual(result["name"], "test")


class TestIsSupportedConstant(unittest.TestCase):
    def test_uppercase_name_with_scalar_is_supported(self):
        self.assertTrue(convert_config2json._is_supported_constant("MAX_VALUE", 42))

    def test_lowercase_name_rejected(self):
        self.assertFalse(convert_config2json._is_supported_constant("max_value", 42))

    def test_mixed_case_rejected(self):
        self.assertFalse(convert_config2json._is_supported_constant("MaxValue", 42))

    def test_callable_value_rejected(self):
        self.assertFalse(convert_config2json._is_supported_constant("MY_FUNC", lambda: None))

    def test_type_value_rejected(self):
        self.assertFalse(convert_config2json._is_supported_constant("MY_TYPE", int))

    def test_module_value_rejected(self):
        import math
        self.assertFalse(convert_config2json._is_supported_constant("MATH", math))


class TestPartitionConstants(unittest.TestCase):
    def _make_module(self, **attrs) -> types.ModuleType:
        mod = types.ModuleType("fake_config")
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    def test_globals_block_contains_non_model_constants(self):
        mod = self._make_module(OUTPUT_DIR="out/", SEED=42)
        globals_block, _ = convert_config2json._partition_constants(mod)
        self.assertIn("output_dir", globals_block)
        self.assertIn("seed", globals_block)

    def test_model_prefix_routes_to_correct_model(self):
        mod = self._make_module(ISOFOR_CONTAMINATION=0.05)
        _, models_block = convert_config2json._partition_constants(mod)
        self.assertIn("isofor", models_block)
        self.assertIn("contamination", models_block["isofor"])

    def test_model_instance_dataclass_routes_to_correct_key(self):
        @dataclass
        class AEConfig:
            lr: float = 0.001
            epochs: int = 10
        mod = self._make_module(AUTOENCODER_CONFIG=AEConfig())
        _, models_block = convert_config2json._partition_constants(mod)
        self.assertIn("autoencoder", models_block)
        self.assertIn("lr", models_block["autoencoder"])

    def test_empty_model_groups_excluded(self):
        mod = self._make_module(MY_GLOBAL=99)
        _, models_block = convert_config2json._partition_constants(mod)
        for v in models_block.values():
            self.assertIsInstance(v, dict)
            self.assertGreater(len(v), 0)

    def test_globals_uses_lowercase_key(self):
        mod = self._make_module(MY_CONSTANT=42)
        globals_block, _ = convert_config2json._partition_constants(mod)
        self.assertIn("my_constant", globals_block)
        self.assertNotIn("MY_CONSTANT", globals_block)


class TestLoadConfigModule(unittest.TestCase):
    def test_raises_when_spec_is_none(self):
        with patch("convert_config2json.spec_from_file_location", return_value=None):
            with self.assertRaises(RuntimeError):
                convert_config2json._load_config_module(Path("fake.py"))

    def test_raises_when_loader_is_none(self):
        spec_mock = MagicMock()
        spec_mock.loader = None
        with patch("convert_config2json.spec_from_file_location", return_value=spec_mock):
            with self.assertRaises(RuntimeError):
                convert_config2json._load_config_module(Path("fake.py"))

    def test_loads_module_successfully(self):
        spec_mock = MagicMock()
        module_mock = MagicMock()
        with (
            patch("convert_config2json.spec_from_file_location", return_value=spec_mock),
            patch("convert_config2json.module_from_spec", return_value=module_mock),
        ):
            result = convert_config2json._load_config_module(Path("fake.py"))
        self.assertEqual(result, module_mock)
        spec_mock.loader.exec_module.assert_called_once_with(module_mock)


class TestBuildJsonPayload(unittest.TestCase):
    def _make_simple_module(self):
        mod = types.ModuleType("fake_config")
        setattr(mod, "START_TRAIN", "2020-01-01")
        setattr(mod, "SEED", 42)
        return mod

    def test_payload_has_meta_globals_models(self):
        fake_mod = self._make_simple_module()
        with patch("convert_config2json._load_config_module", return_value=fake_mod):
            payload = convert_config2json.build_json_payload(Path("config.py"))
        self.assertIn("_meta", payload)
        self.assertIn("globals", payload)
        self.assertIn("models", payload)

    def test_meta_source_equals_filename(self):
        fake_mod = self._make_simple_module()
        with patch("convert_config2json._load_config_module", return_value=fake_mod):
            payload = convert_config2json.build_json_payload(Path("config.py"))
        self.assertEqual(payload["_meta"]["source"], "config.py")

    def test_meta_has_generated_at(self):
        fake_mod = self._make_simple_module()
        with patch("convert_config2json._load_config_module", return_value=fake_mod):
            payload = convert_config2json.build_json_payload(Path("config.py"))
        self.assertIn("generated_at", payload["_meta"])

    def test_globals_contains_seed(self):
        fake_mod = self._make_simple_module()
        with patch("convert_config2json._load_config_module", return_value=fake_mod):
            payload = convert_config2json.build_json_payload(Path("config.py"))
        self.assertIn("seed", payload["globals"])

    def test_models_keys_are_sorted(self):
        fake_mod = self._make_simple_module()
        setattr(fake_mod, "ISOFOR_CONTAMINATION", 0.05)
        setattr(fake_mod, "KNN_CONTAMINATION", 0.03)
        with patch("convert_config2json._load_config_module", return_value=fake_mod):
            payload = convert_config2json.build_json_payload(Path("config.py"))
        keys = list(payload["models"].keys())
        self.assertEqual(keys, sorted(keys))


class TestMain(unittest.TestCase):
    def test_main_raises_when_config_missing(self):
        with patch("convert_config2json.CONFIG_PATH") as mock_cfg:
            mock_cfg.exists.return_value = False
            with self.assertRaises(FileNotFoundError):
                convert_config2json.main()

    def test_main_writes_json_file(self):
        with (
            patch("convert_config2json.CONFIG_PATH") as mock_cfg,
            patch("convert_config2json.write_config_json", return_value=Path("out.json")) as write_mock,
        ):
            mock_cfg.exists.return_value = True
            convert_config2json.main()
        write_mock.assert_called_once()

    def test_write_config_json_records_sha_next_to_config(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Path(tmpdir) / "config.py"
            cfg.write_text("ISOFOR_CONTAMINATION = 0.01\nSEED = 7\n", encoding="utf-8")
            out = convert_config2json.write_config_json(cfg)
            self.assertEqual(out, cfg.with_name("config.json"))
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["_meta"]["config_sha256"], convert_config2json.config_sha256(cfg))
            self.assertEqual(len(payload["_meta"]["config_sha256"]), 64)
            self.assertEqual(payload["models"]["isofor"]["contamination"], 0.01)
            self.assertEqual(payload["globals"]["seed"], 7)

    def test_config_sha256_missing_file_is_none(self):
        self.assertIsNone(convert_config2json.config_sha256(Path("/nonexistent/config.py")))

    def test_config_sha256_ignores_crlf(self):
        """crlf_check.py: o mesmo config.py com CRLF (checkout no Windows) mudava o hash e probability abortava."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            lf = Path(tmpdir) / "lf.py"
            crlf = Path(tmpdir) / "crlf.py"
            text = "ISOFOR_CONTAMINATION = 0.01\nSEED = 7\n"
            lf.write_bytes(text.encode("utf-8"))
            crlf.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
            self.assertEqual(convert_config2json.config_sha256(lf), convert_config2json.config_sha256(crlf))
            self.assertEqual(convert_config2json.config_sha256(lf), convert_config2json.config_text_sha256(text))
            self.assertEqual(convert_config2json.config_text_sha256(text.replace("\n", "\r\n")), convert_config2json.config_text_sha256(text))
            self.assertNotEqual(convert_config2json.config_text_sha256(text + "X = 1\n"), convert_config2json.config_text_sha256(text))

    def test_gitattributes_pins_lf_for_config(self):
        attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8").split("\n")
        self.assertIn("src/config.py text eol=lf", attrs)
        self.assertIn("src/config.json text eol=lf", attrs)

    def test_write_config_json_missing_config_raises(self):
        with self.assertRaises(FileNotFoundError):
            convert_config2json.write_config_json(Path("/nonexistent/config.py"))


if __name__ == "__main__":
    from helpers import run_logged_unittest_main
    run_logged_unittest_main()
