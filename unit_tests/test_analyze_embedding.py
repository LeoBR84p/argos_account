import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_embedding as emb


class TestEmbeddingSize(unittest.TestCase):
    def _sample_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "no_conta_5d": ["10000", "10000", "10000", "20000", "20000", "30000"],
                "area_depto": ["ADM", "ADM", "ADM", "FIN", "FIN", "FIN"],
                "data_lancto": pd.to_datetime([
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-01",
                    "2026-01-03",
                    "2026-01-02",
                ]),
                "no_doc": ["1", "2", "3", "4", "5", "6"],
                "mont_mi_z": [0.0, 0.1, 0.2, 1.0, 1.2, 2.0],
                "tipo_doc_hot": [1, 0, 1, 1, 0, 1],
                "sin_data": [0.0, 0.1, 0.2, 0.4, 0.5, 0.7],
                "cos_data": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
                "dias_ultimo": [0, 1, 1, 0, 2, 0],
                "e_primeiro": [1, 0, 0, 1, 0, 1],
                "log1p_var_median_3m": [0.0, 0.1, 0.2, 0.6, 0.8, 1.0],
            }
        )

    def test_compute_entity_profiles_shapes_and_exclusions(self):
        df = self._sample_df()
        profiles, ids, excluded = emb._compute_entity_profiles(
            df=df,
            group_col="no_conta_5d",
            scalar_features=emb.SCALAR_FEATURES,
            min_lancamentos=2,
        )
        self.assertEqual(profiles.shape[1], 15)
        self.assertEqual(len(ids), 2)
        self.assertEqual(set(ids), {"10000", "20000"})
        self.assertEqual(excluded, ["30000"])

    def test_build_ik_feature_map_degenerate_columns_are_point_five(self):
        profiles = np.ones((8, 15), dtype=np.float32)
        fm, partitions = emb._build_ik_feature_map(
            profiles=profiles,
            n_estimators=20,
            psi=4,
            random_state=42,
        )
        self.assertEqual(fm.shape, (8, 20))
        self.assertEqual(len(partitions), 20)
        self.assertTrue(np.allclose(fm, 0.5))
        self.assertTrue(all(int(ref_side) == -1 for _, _, ref_side in partitions))

    def test_effective_k_candidates_filters_by_n_entities(self):
        eff = emb._effective_k_candidates([3, 5, 7, 10], n_entities=8, n_estimators=200)
        self.assertEqual(eff, [3, 5, 7])

    def test_effective_k_candidates_also_respects_n_estimators(self):
        eff = emb._effective_k_candidates([3, 5, 7, 10], n_entities=20, n_estimators=7)
        self.assertEqual(eff, [3, 5, 7])

    def test_criterion_variance_returns_candidate_elbow(self):
        rng = np.random.default_rng(42)
        fm = rng.integers(0, 2, size=(120, 60), dtype=np.int8).astype(np.float32)
        ks = [3, 5, 7, 10, 12]
        out = emb._criterion_variance(fm, ks, random_state=42)
        self.assertIn(out["elbow_k"], ks)
        self.assertEqual(len(out["cumvar"]), len(ks))
        self.assertEqual(len(out["delta"]), len(ks))

    def test_criterion_knn_overlap_returns_expected_structure(self):
        rng = np.random.default_rng(42)
        fm = rng.integers(0, 2, size=(300, 80), dtype=np.int8).astype(np.float32)
        ks = [3, 5, 7, 10]
        out = emb._criterion_knn_overlap(
            feature_map=fm,
            k_candidates=ks,
            sample_size=120,
            n_neighbors=10,
            random_state=42,
        )
        self.assertIn(out["elbow_k"], ks)
        self.assertEqual(len(out["overlap_at_10"]), len(ks))
        self.assertEqual(len(out["deltas_raw"]), len(ks) - 1)
        self.assertTrue(0 <= out["sample_size_used"] <= 120)
        self.assertTrue(0 <= out["n_neighbors_used"] <= 10)

    def test_consensus_elbow_uses_max_when_divergent(self):
        out = emb._consensus_elbow(
            variance={"elbow_k": 12},
            knn={"elbow_k": 15},
        )
        self.assertEqual(out["consensus"], 15)

    def test_save_decisions_template_uses_global_recommendation(self):
        analysis = {
            "accounts": {
                "quality_metrics_at_consensus": {
                    "cumvar": 0.66,
                    "overlap_at_10": 0.51,
                }
            },
            "recommendation": {
                "accounts_elbow_consensus": 15,
                "units_elbow_consensus": 12,
                "ik_embedding_dim_suggested": 15,
                "rule_used": "max(account_elbow_consensus, unit_elbow_consensus)",
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            old_dir = emb.OUTPUT_DIR
            try:
                emb.OUTPUT_DIR = tmp
                path = emb._save_decisions_template(analysis, "20260315_120000")
            finally:
                emb.OUTPUT_DIR = old_dir

            payload = __import__("json").loads(path.read_text(encoding="utf-8-sig"))
            self.assertEqual(payload["ik_embedding_dim"], 15)
            self.assertEqual(payload["_metadata"]["approved"], False)
            self.assertIn("cumvar=0.66", payload["justification"])
            self.assertIn("overlap@10=0.51", payload["justification"])


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



