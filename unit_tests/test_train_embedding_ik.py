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



