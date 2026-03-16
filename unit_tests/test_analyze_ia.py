import sys
import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch
from botocore.exceptions import ProxyConnectionError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_ia
import pandas as pd


class TestAnalyzeIA(unittest.TestCase):
    def test_resolve_output_paths_without_timestamp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            old_out = analyze_ia.ANALYZE_OUTPUT_DIR
            try:
                analyze_ia.ANALYZE_OUTPUT_DIR = tmp
                html, csv, parquet = analyze_ia._resolve_output_paths(Path("analyze_ia_202510-202512.csv"), None)
            finally:
                analyze_ia.ANALYZE_OUTPUT_DIR = old_out

        self.assertEqual(html.name, "analyze_ia_report_202510-202512.html")
        self.assertEqual(csv.name, "analyze_ia_report_202510-202512.csv")
        self.assertEqual(parquet.name, "analyze_ia_report_202510-202512.parquet")

    def test_resolve_input_csv_path_defaults_to_output_latest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            older = tmp / "analyze_ia_202401-202403.csv"
            newer = tmp / "analyze_ia_202510-202512.csv"
            older.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
            newer.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
            os.utime(older, (1, 1))
            os.utime(newer, (2, 2))

            old_output_dir = analyze_ia.OUTPUT_DIR
            try:
                analyze_ia.OUTPUT_DIR = tmp
                got = analyze_ia._resolve_input_csv_path(None)
            finally:
                analyze_ia.OUTPUT_DIR = old_output_dir

        self.assertEqual(got, newer)

    def test_make_input_parquet_path_uses_output_dir(self):
        old_output_dir = analyze_ia.OUTPUT_DIR
        try:
            analyze_ia.OUTPUT_DIR = Path("custom_output")
            got = analyze_ia._make_input_parquet_path(Path("analyze_ia_202510-202512.csv"), None)
        finally:
            analyze_ia.OUTPUT_DIR = old_output_dir

        self.assertEqual(got, Path("custom_output") / "analise_202510-202512.parquet")

    def test_call_llm_reason_returns_fallback_on_exception(self):
        class BrokenClient:
            def converse(self, **kwargs):
                raise RuntimeError("proxy down")

        out = analyze_ia._call_llm_reason(
            BrokenClient(),
            model_id="dummy",
            record_payload={"emp": "E1", "no_doc": "D1"},
        )
        self.assertIn("LLM indisponivel", out.motivo)
        self.assertIsNone(out.confianca)
        self.assertTrue(out.bruto.startswith("LLM_ERROR:"))

    def test_call_llm_reason_parses_success_response(self):
        class OkClient:
            def converse(self, **kwargs):
                return {
                    "output": {
                        "message": {
                            "content": [
                                {
                                    "text": '{"motivo_atipicidade":"Teste","confianca_ia":91}'
                                }
                            ]
                        }
                    }
                }

        out = analyze_ia._call_llm_reason(
            OkClient(),
            model_id="dummy",
            record_payload={"emp": "E1", "no_doc": "D1"},
        )
        self.assertEqual(out.motivo, "Teste")
        self.assertEqual(out.confianca, 91.0)
        self.assertFalse(out.bruto.startswith("LLM_ERROR:"))

    def test_call_llm_reason_raises_on_proxy_connection_error(self):
        class ProxyBrokenClient:
            def converse(self, **kwargs):
                raise ProxyConnectionError(proxy_url="http://proxy.inf.bndes.net:8080", error="auth")

        with self.assertRaises(RuntimeError):
            analyze_ia._call_llm_reason(
                ProxyBrokenClient(),
                model_id="dummy",
                record_payload={"emp": "E1", "no_doc": "D1"},
            )

    def test_call_llm_reason_guides_when_inference_profile_is_required(self):
        class ValidationClient:
            def converse(self, **kwargs):
                raise RuntimeError(
                    "ValidationException: Invocation of model ID anthropic.claude-sonnet-4-6 "
                    "with on-demand throughput isn't supported. Retry with inference profile."
                )

        out = analyze_ia._call_llm_reason(
            ValidationClient(),
            model_id="anthropic.claude-sonnet-4-6",
            record_payload={"emp": "E1", "no_doc": "D1"},
        )
        self.assertIn("Inference Profile", out.motivo)
        self.assertIn("--inference-profile-id", out.bruto)
        self.assertIsNone(out.confianca)

    def test_ensure_proxy_configured_ignores_loopback_and_prompts(self):
        with patch.dict(
            os.environ,
            {
                "HTTP_PROXY": "http://127.0.0.1:3128",
                "HTTPS_PROXY": "http://127.0.0.1:3128",
            },
            clear=False,
        ):
            with patch("analyze_ia.proxy_helper.configure_proxy_interactive") as mocked_interactive:
                mocked_interactive.return_value = "http://user:pwd@proxy.inf.bndes.net:8080"
                analyze_ia._ensure_proxy_configured_for_bedrock()
                self.assertTrue(mocked_interactive.called)

    def test_ensure_proxy_configured_accepts_external_proxy(self):
        with patch.dict(
            os.environ,
            {
                "HTTP_PROXY": "http://proxy.inf.bndes.net:8080",
                "HTTPS_PROXY": "http://proxy.inf.bndes.net:8080",
            },
            clear=False,
        ):
            with patch("analyze_ia.proxy_helper.configure_proxy_interactive") as mocked_interactive:
                analyze_ia._ensure_proxy_configured_for_bedrock()
                self.assertFalse(mocked_interactive.called)

    def test_prompts_include_compact_model_context(self):
        prompt_system, prompt_user = analyze_ia.prompts_aws({"emp": "E1", "no_doc": "D1"})
        self.assertIn("responda em JSON estrito", prompt_system)
        self.assertIn("Modelos detectores", prompt_user)
        self.assertIn("isoforest/eif", prompt_user)
        self.assertIn("autoencoder/tcnautoencoder", prompt_user)

    def test_prompts_include_semantics_and_heuristics(self):
        _, prompt_user = analyze_ia.prompts_aws({"emp": "E1", "no_doc": "D1"})
        self.assertIn("area_depto=AUTO: lancamentos automatizados por sistemas", prompt_user)
        self.assertIn("tipo_doc_hot: 0=manual, 1=automatico", prompt_user)
        self.assertIn("Inconsistencia manual x automatico", prompt_user)
        self.assertIn("Recencia incomum", prompt_user)
        self.assertIn("Valor fora do padrao historico", prompt_user)
        self.assertIn("Novo padrao", prompt_user)

    def test_extract_feature_context_keeps_zero_for_categorical_flags(self):
        row = pd.Series(
            {
                "e_primeiro": 0,
                "tipo_doc_hot": 0,
                "dias_ultimo": 0,
                "mont_mi": 123.45,
            }
        )

        features = analyze_ia._extract_feature_context(row)

        self.assertIn("e_primeiro", features)
        self.assertIn("tipo_doc_hot", features)
        self.assertEqual(features["e_primeiro"], 0)
        self.assertEqual(features["tipo_doc_hot"], 0)
        self.assertNotIn("dias_ultimo", features)

    def test_extract_feature_context_defaults_missing_categorical_flags_to_zero(self):
        row = pd.Series(
            {
                "e_primeiro": pd.NA,
                "tipo_doc_hot": pd.NA,
                "dias_ultimo": 5,
            }
        )

        features = analyze_ia._extract_feature_context(row)

        self.assertEqual(features.get("e_primeiro"), 0)
        self.assertEqual(features.get("tipo_doc_hot"), 0)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
