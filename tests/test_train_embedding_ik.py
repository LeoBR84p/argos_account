import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import train_embedding_ik as trn


class TestTrainIsolationKernelEmbeddings(unittest.TestCase):
    def _build_panel(self) -> pd.DataFrame:
        rows = 48
        return pd.DataFrame(
            {
                "no_conta_5d": ["A001"] * 24 + ["B002"] * 24,
                "area_depto": ["FIN"] * 16 + ["OPS"] * 16 + ["FIN"] * 16,
                "mont_mi_z": np.linspace(-2.0, 2.0, rows),
                "tipo_doc_hot": np.where(np.arange(rows) % 2 == 0, 1.0, 0.0),
                "sin_data": np.sin(np.linspace(0.0, 4.0, rows)),
                "cos_data": np.cos(np.linspace(0.0, 4.0, rows)),
                "dias_ultimo": np.mod(np.arange(rows), 7).astype(float),
                "e_primeiro": np.where(np.arange(rows) % 12 == 0, 1.0, 0.0),
                "log1p_var_median_3m": np.log1p(np.mod(np.arange(rows), 5).astype(float)),
            }
        )

    def test_train_pipeline_writes_dicts_and_meta(self) -> None:
        panel_df = self._build_panel()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            panel_path = tmp / "painel_train.parquet"
            account_dict_path = tmp / "dict_account_ik.json"
            unit_dict_path = tmp / "dict_unit_ik.json"
            meta_path = tmp / "ik_meta.json"
            models_dir = tmp / "models"

            panel_df.to_parquet(panel_path)

            with (
                patch.object(trn, "PANEL_TRAIN_PATH", panel_path),
                patch.object(trn, "IK_ACCOUNT_DICT_PATH", account_dict_path),
                patch.object(trn, "IK_UNIT_DICT_PATH", unit_dict_path),
                patch.object(trn, "IK_META_PATH", meta_path),
                patch.object(trn, "MODELS_DIR", models_dir),
                patch.object(trn, "IK_EMBEDDING_DIM", 5),
                patch.object(trn, "IK_N_ESTIMATORS", 32),
                patch.object(trn, "IK_PSI", 8),
                patch.object(trn, "IK_MIN_LANCAMENTOS", 2),
            ):
                trn.main()

            self.assertTrue(account_dict_path.exists())
            self.assertTrue(unit_dict_path.exists())
            self.assertTrue(meta_path.exists())

            account_payload = json.loads(account_dict_path.read_text(encoding="utf-8-sig"))
            unit_payload = json.loads(unit_dict_path.read_text(encoding="utf-8-sig"))
            meta_payload = json.loads(meta_path.read_text(encoding="utf-8-sig"))

            self.assertEqual(account_payload["embedding_type"], "isolation_kernel")
            self.assertEqual(unit_payload["embedding_type"], "isolation_kernel")
            self.assertEqual(account_payload["embedding_dim"], 5)
            self.assertEqual(unit_payload["embedding_dim"], 5)

            self.assertIn("category_to_vector", account_payload)
            self.assertIn("category_to_vector", unit_payload)
            self.assertIn(trn.OOV_TOKEN, account_payload["category_to_vector"])
            self.assertIn(trn.AUTO_TOKEN, account_payload["category_to_vector"])
            self.assertIn(trn.OOV_TOKEN, unit_payload["category_to_vector"])
            self.assertIn(trn.AUTO_TOKEN, unit_payload["category_to_vector"])

            self.assertIn("accounts", meta_payload)
            self.assertIn("units", meta_payload)
            self.assertEqual(meta_payload["accounts"]["n_included"], 2)
            self.assertGreaterEqual(meta_payload["units"]["n_included"], 1)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)


class TestResolvePsi(unittest.TestCase):
	def test_negative_raises(self):
		with self.assertRaises(ValueError):
			trn._resolve_psi(-1, 100)

	def test_zero_raises(self):
		with self.assertRaises(ValueError):
			trn._resolve_psi(0, 100)

	def test_integer_absolute(self):
		result = trn._resolve_psi(8, 100)
		self.assertEqual(result, 8)

	def test_fraction_of_n_entities(self):
		result = trn._resolve_psi(0.5, 100)
		self.assertEqual(result, 50)

	def test_fraction_small_n(self):
		result = trn._resolve_psi(0.1, 10)
		self.assertEqual(result, 1)

	def test_float_that_rounds_to_integer(self):
		result = trn._resolve_psi(8.0, 100)
		self.assertEqual(result, 8)


class TestMainRaisesWhenPanelMissing(unittest.TestCase):
	def test_raises_file_not_found(self):
		with patch.object(trn, "PANEL_TRAIN_PATH", Path("/nonexistent/painel_train.parquet")):
			with self.assertRaises(FileNotFoundError):
				trn.main()


class TestLoadPanel(unittest.TestCase):
	def test_raises_when_panel_missing(self):
		with patch.object(trn, "PANEL_TRAIN_PATH", Path("/nonexistent/file.parquet")):
			with self.assertRaises(FileNotFoundError):
				trn._load_panel()

	def test_reads_parquet(self):
		df = pd.DataFrame({"a": [1, 2, 3]})
		with tempfile.TemporaryDirectory() as tmpdir:
			p = Path(tmpdir) / "panel.parquet"
			df.to_parquet(p)
			with patch.object(trn, "PANEL_TRAIN_PATH", p):
				result = trn._load_panel()
		self.assertEqual(len(result), 3)


class TestPrepareReferenceKeys(unittest.TestCase):
	def _base_df(self) -> pd.DataFrame:
		n = 10
		return pd.DataFrame({
			"no_conta_5d": ["A001"] * n,
			"area_depto":  ["FIN"] * n,
			"mont_mi_z": np.ones(n),
			"tipo_doc_hot": np.ones(n),
			"sin_data": np.ones(n),
			"cos_data": np.ones(n),
			"dias_ultimo": np.ones(n),
			"e_primeiro": np.ones(n),
			"log1p_var_median_3m": np.ones(n),
		})

	def test_missing_column_raises(self):
		df = self._base_df().drop(columns=["mont_mi_z"])
		with self.assertRaises(KeyError):
			trn._prepare_reference_keys(df)

	def test_empty_area_filled_with_auto_token(self):
		df = self._base_df()
		df["area_depto"] = ""
		result = trn._prepare_reference_keys(df)
		self.assertTrue((result["area_depto"] == trn.AUTO_TOKEN).all())

	def test_mont_mi_z_fallback_from_wz(self):
		df = self._base_df().drop(columns=["mont_mi_z"])
		df["mont_mi_wz"] = np.ones(10)
		result = trn._prepare_reference_keys(df)
		self.assertIn("mont_mi_z", result.columns)



