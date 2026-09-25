import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _benfordregression as br


def _training_meta() -> dict:
    """Metadados de treino sinteticos no formato de br._collect_training_metadata."""
    return {
        "training_rows_total": 12000,
        "training_period_start": "2024-01-01",
        "training_period_end": "2025-12-31",
        "global_avg": 123.45,
        "global_median": 67.89,
        "reference_base_column": "mont_mi",
    }


def _thresholds(threshold_1d: float = 0.2, threshold_2d: float = 0.3, threshold_final: float = 1.1) -> dict:
    """Saida sintetica de br._compute_decision_thresholds."""
    return {
        "threshold_1d": threshold_1d,
        "threshold_2d": threshold_2d,
        "threshold_final": threshold_final,
        "oof": True,
        "n_splits": 5,
        "n_groups": 10,
        "oof_anomaly_rate": 0.1,
    }


def _score_counts(**overrides) -> dict:
    counts = {
        "score_groups": 3,
        "score_groups_scored": 3,
        "score_groups_fallback": 0,
        "score_groups_zero_validos": 0,
        "score_groups_below_min": 0,
        "score_groups_new_account": 0,
        "score_rows_no_date": 0,
        "atipico_groups": 1,
    }
    counts.update(overrides)
    return counts


def _persist_minimal_model(tmp: Path) -> tuple[Path, Path]:
    """Persiste um artefato minimo via br._persist_model em `tmp` e devolve (model_path, meta_path)."""
    model_path = tmp / "benfordregression.joblib"
    meta_path = tmp / "benfordregression_meta.json"
    with patch("models._benfordregression.MODEL_ARTIFACTS_DIR", tmp), patch("models._benfordregression.MODEL_PATH", model_path), patch("models._benfordregression.MODEL_META_PATH", meta_path):
        br._persist_model(
            model_1d=None,
            model_2d=None,
            model_1d_selected="fallback_mean",
            model_2d_selected="fallback_mean",
            r2_1d_ridge=-1.0,
            r2_1d_rf=-1.0,
            r2_2d_ridge=-1.0,
            r2_2d_rf=-1.0,
            thresholds=_thresholds(),
            holdout_diagnostics=br._holdout_diagnostics_block(enabled=False),
            train_groups=10,
            test_groups=4,
            train_rows_total=12000,
            feature_names=br._build_feature_names({"ADM": 0, "FIN": 1}, {str(d): d - 1 for d in range(1, 10)}),
            area_encoder={"ADM": 0, "FIN": 1},
            no_conta_1d_map={str(d): d - 1 for d in range(1, 10)},
            periods_map={("12345", "ADM"): 10, ("54321", "FIN"): 3},
            fallback_dict={
                "account_dept": {},
                "account_1d": {},
                "global": {
                    "1d": br.BENFORD_UNIVERSAL_1D.tolist(),
                    "2d": br.BENFORD_UNIVERSAL_2D.tolist(),
                },
            },
            training_meta=_training_meta(),
        )
    return model_path, meta_path


class TestBenfordRegression(unittest.TestCase):
    def test_universal_vectors_sum_to_one(self):
        """Verifica vetores universais auditaveis com soma 1.0."""
        self.assertAlmostEqual(float(br.BENFORD_UNIVERSAL_1D.sum()), 1.0, places=10)
        self.assertAlmostEqual(float(br.BENFORD_UNIVERSAL_2D.sum()), 1.0, places=10)

    def test_validate_required_columns_raises_for_missing_core_column(self):
        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E1"],
                "tipo_doc": ["A"],
                "no_conta_5d": ["12345"],
                "area_depto": ["ADM"],
                "data_lancto": ["2026-01-01"],
                "tipo_doc_hot": [0],
                "mont_mi": [1.0],
                "mont_mi_z": [0.1],
            }
        )
        with self.assertRaises(KeyError):
            br._validate_required_columns(df, "painel_x")

    def test_validate_required_columns_rejects_winsorized_columns_without_raw_amount(self):
        """Contrato: digitos de mont_mi BRUTO e mont_mi_z; mont_mi_w/mont_mi_wz nao substituem (antes eram aceitos)."""
        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E1"],
                "no_doc": ["D1"],
                "tipo_doc": ["A"],
                "no_conta_5d": ["12345"],
                "area_depto": ["ADM"],
                "data_lancto": ["2026-01-01"],
                "tipo_doc_hot": [0],
                "mont_mi_w": [1.0],
                "mont_mi_wz": [0.1],
            }
        )
        with patch.object(br, "log_execution_event") as log_mock, patch("builtins.print"):
            with self.assertRaises(KeyError) as ctx:
                br._validate_required_columns(df, "painel_x")
        self.assertIn("mont_mi", str(ctx.exception))
        self.assertIn("mont_mi_z", str(ctx.exception))
        self.assertEqual(log_mock.call_count, 1)
        self.assertNotIn("mont_mi_w", br.LOAD_COLUMNS)
        self.assertNotIn("mont_mi_wz", br.LOAD_COLUMNS)
        with self.assertRaises(KeyError):
            br._prepare_reference_keys(df.drop(columns=["mont_mi_wz"]))

    def test_extract_leading_digits_handles_invalid_negative_and_scale(self):
        values = np.array([-45.67, 0.0045, 0.0, np.nan, np.inf, 5.0, 123456789.0, 1e-7, 9.99, 1234.5], dtype=np.float64)
        d1, d2 = br._extract_leading_digits(values)
        self.assertEqual(d1.tolist(), [4, 4, -1, -1, -1, 5, 1, 1, 9, 1])
        self.assertEqual(d2.tolist(), [5, 5, -1, -1, -1, 0, 2, 0, 9, 2])
        e1, e2 = br._extract_leading_digits(np.empty((0,), dtype=np.float64))
        self.assertEqual((e1.size, e2.size), (0, 0))

    def test_extract_leading_digits_batched_equals_single_pass(self):
        """Em lotes (evita >3 GB de strings com 20M linhas) o resultado e identico ao de uma passada."""
        rng = np.random.default_rng(0)
        values = np.concatenate([rng.lognormal(6, 3, 20_003) * rng.choice([-1, 1], 20_003), [0.0, np.nan, np.inf, 5.0, 0.0045]])
        full1, full2 = br._extract_leading_digits(values)
        with patch.object(br, "BENFORDREGRESSION_DIGIT_BATCH_ROWS", 3_000):
            b1, b2 = br._extract_leading_digits(values)
        np.testing.assert_array_equal(b1, full1)
        np.testing.assert_array_equal(b2, full2)

    def test_extract_leading_digits_non_positive_batch_is_single_pass(self):
        """BENFORDREGRESSION_DIGIT_BATCH_ROWS <= 0 desativa os lotes (antes: 0 quebrava e negativo nao inicializava)."""
        rng = np.random.default_rng(1)
        values = np.concatenate([rng.lognormal(6, 3, 1_001) * rng.choice([-1, 1], 1_001), [0.0, np.nan, np.inf, 5.0, 0.0045]])
        with patch.object(br, "BENFORDREGRESSION_DIGIT_BATCH_ROWS", 10**9):
            full1, full2 = br._extract_leading_digits(values)
        for batch in (0, -1, -5_000):
            with patch.object(br, "BENFORDREGRESSION_DIGIT_BATCH_ROWS", batch):
                b1, b2 = br._extract_leading_digits(values)
            np.testing.assert_array_equal(b1, full1)
            np.testing.assert_array_equal(b2, full2)

    def test_quantile_threshold_clamps_contamination(self):
        values = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        thr_low = br._quantile_threshold(values, contamination=2.0)
        thr_high = br._quantile_threshold(values, contamination=-1.0)
        self.assertEqual(thr_low, 0.0)
        self.assertEqual(thr_high, 3.0)

    def test_quantile_threshold_empty_returns_zero(self):
        values = np.array([np.nan, np.inf, -np.inf], dtype=np.float64)
        self.assertEqual(br._quantile_threshold(values, contamination=0.1), 0.0)

    def test_train_and_select_returns_fallback_when_test_is_empty(self):
        X_train = np.array([[0.0] * len(br.BASE_FEATURE_NAMES), [1.0] * len(br.BASE_FEATURE_NAMES)], dtype=np.float64)
        y_train = np.vstack([br.BENFORD_UNIVERSAL_1D, br.BENFORD_UNIVERSAL_1D]).astype(np.float64)
        X_test = np.empty((0, len(br.BASE_FEATURE_NAMES)), dtype=np.float64)
        y_test = np.empty((0, 9), dtype=np.float64)

        model, selected, r2_ridge, r2_rf = br._train_and_select(X_train, y_train, X_test, y_test)
        self.assertIsNone(model)
        self.assertEqual(selected, "fallback_mean")
        self.assertEqual(r2_ridge, -1.0)
        self.assertEqual(r2_rf, -1.0)

    def test_postprocess_freq_handles_negatives_and_zero_rows(self):
        """Verifica clip, normalizacao e fallback uniforme quando soma de linha e zero."""
        raw = np.array(
            [
                [-0.2, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        out = br._postprocess_freq(raw, expected_dim=9)
        self.assertTrue(np.all(out >= 0.0))
        self.assertAlmostEqual(float(out[0].sum()), 1.0, places=8)
        self.assertAlmostEqual(float(out[1].sum()), 1.0, places=8)
        self.assertTrue(np.allclose(out[1], br.UNIFORM_1D))

    def test_score_groups_marks_zero_valid_as_fallback(self):
        """Verifica regra de protecao: total_validos=0 gera score zero e fallback."""
        score_groups_dataset = {
            "X_df": pd.DataFrame(
                [
                    {
                        "log_n_lancamentos": 0.0,
                        "pct_tipo_doc_auto": 0.0,
                        "media_mont_mi_z": 0.0,
                        "sin_mes": 0.0,
                        "cos_mes": 1.0,
                        "no_conta_1d_enc": 0.0,
                        "area_depto_enc": 0.0,
                        "n_periodos_historico": 1.0,
                    }
                ]
            ),
            "keys_df": pd.DataFrame(
                [
                    {
                        "no_conta_5d": "12345",
                        "area_depto": "ADM",
                        "ano_mes": "score_full",
                        "no_conta_1d": "1",
                        "total_validos": 0,
                    }
                ]
            ),
            "y_1d": np.zeros((1, 9), dtype=np.float64),
            "y_2d": np.zeros((1, 10), dtype=np.float64),
        }
        fallback_dict = {
            "account_dept": {},
            "account_1d": {},
            "global": {
                "1d": br.BENFORD_UNIVERSAL_1D.tolist(),
                "2d": br.BENFORD_UNIVERSAL_2D.tolist(),
            },
        }
        out = br._score_groups(
            score_groups_dataset=score_groups_dataset,
            model_1d=None,
            model_1d_name="fallback_mean",
            model_2d=None,
            model_2d_name="fallback_mean",
            threshold_1d=0.1,
            threshold_2d=0.1,
            fallback_dict=fallback_dict,
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out.iloc[0]["atipico"]), 0)
        self.assertAlmostEqual(float(out.iloc[0]["atipico_degree"]), 0.0, places=8)
        self.assertTrue(bool(out.iloc[0]["is_fallback"]))

    def test_group_score_propagation_merge_integrity(self):
        """Cada lancamento herda o grupo (conta, depto, MES) do seu mes; sem data -> nao pontuado."""
        score_df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "no_conta_5d": ["12345", "12345", "12345", "99999"],
                "area_depto": ["ADM", "ADM", "ADM", "FIN"],
                "data_lancto": pd.to_datetime(["2026-01-05", "2026-02-10", None, "2026-01-20"]),
            }
        )
        groups = pd.DataFrame(
            {
                "no_conta_5d": ["12345", "12345", "99999"],
                "area_depto": ["ADM", "ADM", "FIN"],
                "ano_mes": ["2026-01", "2026-02", "2026-01"],
                "total_validos": [40, 40, 40],
                "atipico": [1, 0, 0],
                "atipico_degree": [2.2, 0.3, 0.1],
                "mad_1d": [0.1, 0.1, 0.1],
                "mad_2d": [0.1, 0.1, 0.1],
                "mad_1d_norm": [1.0, 1.0, 1.0],
                "mad_2d_norm": [1.0, 1.0, 1.0],
                "is_fallback": [False, False, False],
                "is_new_account": [False, False, True],
            }
        )
        merged, rows = br._merge_group_scores(score_df, groups)
        self.assertEqual(rows, len(score_df))
        self.assertEqual(merged["id"].tolist(), ["1", "2", "3", "4"])
        self.assertEqual(merged["atipico_degree"].tolist(), [2.2, 0.3, 0.0, 0.1])
        self.assertEqual(merged["atipico"].tolist(), [1, 0, 0, 0])
        self.assertEqual(merged["is_fallback"].tolist(), [False, False, True, False])

    def test_score_groups_applies_atipico_threshold_rule(self):
        """Criterio 5: atipico=1 se atipico_degree>1.0 e 0 caso contrario."""
        score_groups_dataset = {
            "X_df": pd.DataFrame(
                [
                    {
                        "log_n_lancamentos": 0.0,
                        "pct_tipo_doc_auto": 0.0,
                        "media_mont_mi_z": 0.0,
                        "sin_mes": 0.0,
                        "cos_mes": 1.0,
                        "no_conta_1d_enc": 0.0,
                        "area_depto_enc": 0.0,
                        "n_periodos_historico": 1.0,
                    },
                    {
                        "log_n_lancamentos": 0.0,
                        "pct_tipo_doc_auto": 0.0,
                        "media_mont_mi_z": 0.0,
                        "sin_mes": 0.0,
                        "cos_mes": 1.0,
                        "no_conta_1d_enc": 0.0,
                        "area_depto_enc": 0.0,
                        "n_periodos_historico": 1.0,
                    },
                ]
            ),
            "keys_df": pd.DataFrame(
                [
                    {
                        "no_conta_5d": "12345",
                        "area_depto": "ADM",
                        "ano_mes": "score_full",
                        "no_conta_1d": "1",
                        "total_validos": 5,
                    },
                    {
                        "no_conta_5d": "54321",
                        "area_depto": "FIN",
                        "ano_mes": "score_full",
                        "no_conta_1d": "5",
                        "total_validos": 5,
                    },
                ]
            ),
            "y_1d": np.vstack([br.BENFORD_UNIVERSAL_1D, np.zeros(9)]).astype(np.float64),
            "y_2d": np.vstack([br.BENFORD_UNIVERSAL_2D, np.zeros(10)]).astype(np.float64),
        }
        fallback_dict = {
            "account_dept": {},
            "account_1d": {},
            "global": {
                "1d": br.BENFORD_UNIVERSAL_1D.tolist(),
                "2d": br.BENFORD_UNIVERSAL_2D.tolist(),
            },
        }
        out = br._score_groups(
            score_groups_dataset=score_groups_dataset,
            model_1d=None,
            model_1d_name="fallback_mean",
            model_2d=None,
            model_2d_name="fallback_mean",
            threshold_1d=0.05,
            threshold_2d=0.05,
            fallback_dict=fallback_dict,
        )
        self.assertEqual(int(out.iloc[0]["atipico"]), 0)
        self.assertLess(float(out.iloc[0]["atipico_degree"]), 1.0)
        self.assertEqual(int(out.iloc[1]["atipico"]), 1)
        self.assertGreater(float(out.iloc[1]["atipico_degree"]), 1.0)

    def test_score_groups_new_account_uses_model_prediction_not_fallback(self):
        """Criterio 6: conta nova com modelo ativo deve ter score valido (sem NaN)."""

        class ConstantModel:
            def __init__(self, vector: np.ndarray):
                self.vector = np.asarray(vector, dtype=np.float64)

            def predict(self, X):
                return np.tile(self.vector.reshape(1, -1), (len(X), 1))

        pred_1d = np.full(9, 1.0 / 9.0, dtype=np.float64)
        pred_2d = np.full(10, 1.0 / 10.0, dtype=np.float64)

        score_groups_dataset = {
            "X_df": pd.DataFrame(
                [
                    {
                        "log_n_lancamentos": 1.0,
                        "pct_tipo_doc_auto": 0.2,
                        "media_mont_mi_z": 0.1,
                        "sin_mes": 0.5,
                        "cos_mes": 0.8,
                        "no_conta_1d_enc": 9.0,
                        "area_depto_enc": 99.0,
                        "n_periodos_historico": 0.0,
                    }
                ]
            ),
            "keys_df": pd.DataFrame(
                [
                    {
                        "no_conta_5d": "98765",
                        "area_depto": "NOVO",
                        "ano_mes": "score_full",
                        "no_conta_1d": "9",
                        "total_validos": 7,
                    }
                ]
            ),
            "y_1d": pred_1d.reshape(1, -1),
            "y_2d": pred_2d.reshape(1, -1),
        }

        fallback_dict = {
            "account_dept": {},
            "account_1d": {
                "9": {
                    "1d": br.BENFORD_UNIVERSAL_1D.tolist(),
                    "2d": br.BENFORD_UNIVERSAL_2D.tolist(),
                }
            },
            "global": {
                "1d": br.BENFORD_UNIVERSAL_1D.tolist(),
                "2d": br.BENFORD_UNIVERSAL_2D.tolist(),
            },
        }

        out = br._score_groups(
            score_groups_dataset=score_groups_dataset,
            model_1d=ConstantModel(pred_1d),
            model_1d_name="random_forest",
            model_2d=ConstantModel(pred_2d),
            model_2d_name="ridge",
            threshold_1d=0.1,
            threshold_2d=0.1,
            fallback_dict=fallback_dict,
        )

        self.assertEqual(len(out), 1)
        self.assertTrue(bool(out.iloc[0]["is_new_account"]))
        self.assertFalse(bool(out.iloc[0]["is_fallback"]))
        self.assertFalse(np.isnan(float(out.iloc[0]["atipico_degree"])))
        self.assertAlmostEqual(float(out.iloc[0]["atipico_degree"]), 0.0, places=8)

    def test_persist_model_records_required_meta_fields(self):
        """Verifica campos obrigatorios de meta incluindo estabilidade e vetores universais."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "benfordregression.joblib"
            meta_path = tmp / "benfordregression_meta.json"
            with patch("models._benfordregression.MODEL_ARTIFACTS_DIR", tmp), patch("models._benfordregression.MODEL_PATH", model_path), patch("models._benfordregression.MODEL_META_PATH", meta_path):
                br._persist_model(
                    model_1d=None,
                    model_2d=None,
                    model_1d_selected="fallback_mean",
                    model_2d_selected="ridge",
                    r2_1d_ridge=-0.1,
                    r2_1d_rf=-0.2,
                    r2_2d_ridge=0.2,
                    r2_2d_rf=0.1,
                    thresholds=_thresholds(),
                    holdout_diagnostics=br._holdout_diagnostics_block(
                        enabled=True,
                        threshold_train_only={"1d": 0.2, "2d": 0.3, "final": 1.1},
                        threshold_test_calibrated={"1d": 0.25, "2d": 0.31, "final": 1.12},
                        anomaly_rate_test=0.02,
                        n_test=40,
                    ),
                    train_groups=100,
                    test_groups=40,
                    train_rows_total=12000,
                    feature_names=br._build_feature_names({"ADM": 0}, {"1": 0}),
                    area_encoder={"ADM": 0},
                    no_conta_1d_map={"1": 0},
                    periods_map={("12345", "ADM"): 10},
                    fallback_dict={
                        "account_dept": {},
                        "account_1d": {},
                        "global": {
                            "1d": br.BENFORD_UNIVERSAL_1D.tolist(),
                            "2d": br.BENFORD_UNIVERSAL_2D.tolist(),
                        },
                    },
                    training_meta=_training_meta(),
                )
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
                self.assertEqual(meta["model_type"], "BenfordRegression")
                self.assertTrue(bool(meta["threshold_stability_warning"]))  # |0.2 - 0.25| / 0.2 = 0.25
                self.assertAlmostEqual(float(meta["threshold_test_calibrated_1d"]), 0.25, places=9)
                self.assertAlmostEqual(float(meta["threshold_delta_rel_1d"]), 0.25, places=9)
                self.assertAlmostEqual(float(meta["threshold_delta_abs_2d"]), 0.01, places=9)
                self.assertTrue(meta["holdout_diagnostics"]["enabled"])
                self.assertAlmostEqual(float(meta["holdout_diagnostics"]["anomaly_rate_test"]), 0.02, places=9)
                self.assertAlmostEqual(float(meta["r2_2d_ridge_holdout"]), 0.2, places=9)
                self.assertAlmostEqual(float(meta["r2_1d_rf_holdout"]), -0.2, places=9)
                self.assertIn("fora da amostra", meta["model_selection"])
                self.assertIn(meta["model_1d_selected"], ["ridge", "random_forest", "fallback_mean"])
                self.assertIn(meta["model_2d_selected"], ["ridge", "random_forest", "fallback_mean"])
                # contagens do score vao para o log de drift do score, nao para o meta do treino
                for key in ("score_groups_fallback", "score_groups_zero_validos", "score_groups_below_min", "score_rows",
                            "score_rows_after_merge", "anomaly_rows", "anomaly_groups", "drift_stats_all",
                            "drift_stats_anomalies", "exceedance_rate_1d", "exceedance_rate_2d"):
                    self.assertNotIn(key, meta)
                self.assertNotIn("score", meta["input_files"])
                self.assertEqual(
                    meta["freq_postprocessing"],
                    "clip[0,1]_renormalize_row_uniform_on_non_positive_or_non_finite_sum",
                )
                self.assertNotIn("threshold_combined", meta)
                self.assertNotIn("benford_universal_1d", meta)
                self.assertEqual(meta["feature_names"], br._build_feature_names({"ADM": 0}, {"1": 0}))
                self.assertEqual(int(meta["parameters"]["oof_n_splits"]), 5)
                self.assertAlmostEqual(float(meta["threshold_final"]), 1.1)
                self.assertEqual(meta["threshold_calibration"]["source"], "residuos_kfold_fora_da_amostra")
                self.assertIn("mont_mi BRUTO", meta["digits_source"])
                self.assertIn("ano_mes", meta["scoring_granularity"])
                self.assertNotIn("atipico_groups", meta)
                payload = joblib.load(model_path)
                self.assertAlmostEqual(float(payload["threshold_final"]), 1.1)
                self.assertNotIn("threshold_combined", payload)
                self.assertAlmostEqual(sum(payload["benford_universal_1d"]), 1.0, places=8)
                self.assertAlmostEqual(sum(payload["benford_universal_2d"]), 1.0, places=8)
                self.assertAlmostEqual(sum(payload["fallback_dict"]["global"]["1d"]), 1.0, places=8)

    def test_postprocess_freq_raises_on_invalid_dimension(self):
        with self.assertRaises(ValueError):
            br._postprocess_freq(np.ones((2, 8), dtype=np.float64), expected_dim=9)

    def test_predict_fallback_freq_precedence(self):
        fallback = {
            "account_dept": {"12345|ADM": {"1d": br.BENFORD_UNIVERSAL_1D.tolist(), "2d": br.BENFORD_UNIVERSAL_2D.tolist()}},
            "account_1d": {"1": {"1d": (np.ones(9) / 9.0).tolist(), "2d": (np.ones(10) / 10.0).tolist()}},
            "global": {"1d": (np.ones(9) / 9.0).tolist(), "2d": (np.ones(10) / 10.0).tolist()},
        }
        out = br._predict_fallback_freq(
            no_conta_5d="12345",
            area_depto="ADM",
            no_conta_1d="1",
            fallback_dict=fallback,
            test_name="1d",
        )
        self.assertEqual(out.shape[0], 9)
        self.assertAlmostEqual(float(out.sum()), 1.0, places=8)

    def test_main_smoke_with_mocked_pipeline(self):
        class _DummyTqdm:
            def __init__(self, *args, **kwargs):
                _ = args, kwargs

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                _ = exc_type, exc, tb
                return False

            def update(self, n):
                _ = n

        train_df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E1"],
                "no_doc": ["D1"],
                "tipo_doc": ["A"],
                "no_conta_5d": ["12345"],
                "area_depto": ["ADM"],
                "data_lancto": pd.to_datetime(["2025-01-01"]),
                "tipo_doc_hot": [0],
                "mont_mi": [10.0],
                "mont_mi_z": [0.1],
            }
        )
        dataset = {
            "X_df": pd.DataFrame([{k: 0.0 for k in br.BASE_FEATURE_NAMES}]),
            "y_1d": np.ones((1, 9), dtype=np.float64) / 9.0,
            "y_2d": np.ones((1, 10), dtype=np.float64) / 10.0,
            "keys_df": pd.DataFrame(
                [{"no_conta_5d": "12345", "area_depto": "ADM", "no_conta_1d": "1", "ano_mes": "score_full", "total_validos": 5}]
            ),
        }
        score_groups = pd.DataFrame(
            [
                {
                    "no_conta_5d": "12345",
                    "area_depto": "ADM",
                    "ano_mes": "2025-01",
                    "total_validos": 40,
                    "atipico": 1,
                    "atipico_degree": 1.5,
                    "mad_1d": 0.1,
                    "mad_2d": 0.1,
                    "mad_1d_norm": 1.2,
                    "mad_2d_norm": 1.1,
                    "is_fallback": False,
                    "is_new_account": False,
                }
            ]
        )

        with (
            patch.object(br, "tqdm", _DummyTqdm),
            patch.object(br, "_load_panels", return_value=(train_df.copy(), train_df.copy())),
            patch.object(br, "_validate_required_columns"),
            patch.object(br, "_prepare_reference_keys", side_effect=lambda x: x.copy()),
            patch.object(br, "_build_label_encoders", return_value=({"ADM": 0}, {str(i): i - 1 for i in range(1, 10)})),
            patch.object(br, "_build_periods_history_map", return_value={("12345", "ADM"): 2}),
            patch.object(br, "_build_regression_dataset", side_effect=[dataset, dataset, dataset, dataset]),
            patch.object(br, "_build_fallback_dict", return_value={"account_dept": {}, "account_1d": {}, "global": {"1d": br.BENFORD_UNIVERSAL_1D.tolist(), "2d": br.BENFORD_UNIVERSAL_2D.tolist()}}),
            patch.object(br, "_train_and_select", side_effect=[(None, "fallback_mean", -1.0, -1.0), (None, "fallback_mean", -1.0, -1.0)]),
            patch.object(br, "_compute_residual_mad", return_value=np.array([0.2], dtype=np.float64)),
            patch.object(br, "_score_groups", return_value=score_groups),
            patch.object(br, "_validate_dataset_columns"),
            patch.object(br, "_report_problem"),
            patch.object(br, "_load_iqr_dictionary", return_value=(pd.DataFrame([{"no_conta_5d": "12345", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 10.0}]), pd.DataFrame([{"no_conta_1d": "1", "sign": "positive", "avg": 10.0, "median": 10.0}]))),
            patch.object(br, "_enrich_with_reference_stats", side_effect=lambda result_df, *args, **kwargs: result_df.assign(avg=10.0, median=10.0)),
            patch.object(br, "_persist_model"),
            patch.object(br, "_save_outputs"),
            patch.object(br, "log_drift_event"),
            patch.object(br, "log_execution_event"),
            patch.object(br, "score_pipeline") as score_mock,
        ):
            br.main()
        score_mock.assert_called_once_with()


class TestBenfordRegressionScoreOnly(unittest.TestCase):
    def test_persist_model_writes_score_only_keys_in_payload_and_meta(self):
        """Verifica que o treino persiste as chaves exigidas pelo score-only, mantendo threshold_1d/2d e sem threshold_degree."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _persist_minimal_model(Path(tmpdir))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(int(container["score_only_schema_version"]), br.SCORE_ONLY_SCHEMA_VERSION)
            self.assertAlmostEqual(float(container["threshold_final"]), 1.1)
            self.assertAlmostEqual(float(container["global_avg"]), 123.45)
            self.assertAlmostEqual(float(container["global_median"]), 67.89)
            self.assertEqual(container["reference_base_column"], "mont_mi")
            self.assertAlmostEqual(float(container["threshold_1d"]), 0.2)
            self.assertAlmostEqual(float(container["threshold_2d"]), 0.3)
            self.assertNotIn("threshold_degree", container)
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-12-31"})
        self.assertEqual(payload["periods_map"], {"12345|ADM": 10, "54321|FIN": 3})

    def test_load_score_artifacts_converts_periods_map_to_tuple_keys(self):
        """Verifica que o load do score-only devolve periods_map com chaves (conta, area), como _build_regression_dataset espera."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_minimal_model(tmp)
            dict_iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            dict_iqr_path.touch()
            score_path.touch()
            with (
                patch("models._benfordregression.MODEL_PATH", model_path),
                patch("models._benfordregression.MODEL_META_PATH", meta_path),
                patch("models._benfordregression.DICT_IQR_PATH", dict_iqr_path),
                patch("models._benfordregression.SCORE_PATH", score_path),
            ):
                payload, meta = br._load_score_artifacts()
        self.assertEqual(payload["periods_map"], {("12345", "ADM"): 10, ("54321", "FIN"): 3})
        self.assertEqual(payload["feature_names"], br._build_feature_names({"ADM": 0, "FIN": 1}, {str(d): d - 1 for d in range(1, 10)}))
        self.assertEqual(int(meta["score_only_schema_version"]), br.SCORE_ONLY_SCHEMA_VERSION)

    def test_load_score_artifacts_rejects_previous_schema_version(self):
        """Artefato v1 (thresholds dentro da amostra, score por (conta, area) no painel inteiro) exige retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_minimal_model(tmp)
            dict_iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            dict_iqr_path.touch()
            score_path.touch()
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["score_only_schema_version"] = 1
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with (
                patch("models._benfordregression.MODEL_PATH", model_path),
                patch("models._benfordregression.MODEL_META_PATH", meta_path),
                patch("models._benfordregression.DICT_IQR_PATH", dict_iqr_path),
                patch("models._benfordregression.SCORE_PATH", score_path),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    br._load_score_artifacts()
            self.assertIn("Reexecute o treino", str(ctx.exception))

    def test_score_pipeline_raises_runtime_error_without_schema_version(self):
        """Verifica que meta sem score_only_schema_version falha pedindo retreino, sem tocar no artefato."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_minimal_model(tmp)
            dict_iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            dict_iqr_path.touch()
            score_path.touch()
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            meta.pop("score_only_schema_version")
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            model_bytes_before = model_path.read_bytes()
            with (
                patch("models._benfordregression.MODEL_PATH", model_path),
                patch("models._benfordregression.MODEL_META_PATH", meta_path),
                patch("models._benfordregression.DICT_IQR_PATH", dict_iqr_path),
                patch("models._benfordregression.SCORE_PATH", score_path),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    br.score_pipeline()
            self.assertIn("score_only_schema_version", str(ctx.exception))
            self.assertIn("Reexecute o treino", str(ctx.exception))
            self.assertEqual(model_path.read_bytes(), model_bytes_before)

    def test_score_pipeline_raises_file_not_found_when_artifact_missing(self):
        with patch("models._benfordregression.MODEL_PATH", Path("/nonexistent/benfordregression.joblib")):
            with self.assertRaises(FileNotFoundError):
                br.score_pipeline()

    def test_main_dispatches_to_score_pipeline_or_train_pipeline(self):
        """main(): treino e depois score; score_only so score; train_only so treino; ambos juntos e erro."""
        calls: list[str] = []
        with (
            patch.object(br, "train_pipeline", side_effect=lambda: calls.append("train")),
            patch.object(br, "score_pipeline", side_effect=lambda: calls.append("score")),
            patch.object(br, "recalibrate_pipeline", side_effect=lambda: calls.append("recalibrate")),
        ):
            br.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            br.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            br.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                br.main(score_only=True, train_only=True)
            calls.clear()
            br.main(recalibrate=True)
            self.assertEqual(calls, ["recalibrate"])
            for flags in ({"score_only": True}, {"train_only": True}):
                with self.assertRaises(ValueError):
                    br.main(recalibrate=True, **flags)


def _benford_panel(n: int, start: str, end: str, seed: int, deviant: bool = False) -> pd.DataFrame:
    """Painel cujo digito inicial depende da conta (Benford, uniforme, concentrado em 5): regressao aprende."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, size=n), unit="s").normalize()
    conta = rng.choice(["10000", "20000", "30000"], size=n)
    benford = 10.0 ** rng.uniform(1.0, 4.0, size=n)
    uniform = rng.integers(1, 10, size=n) * 10.0 ** rng.integers(1, 4, size=n) + rng.uniform(0.0, 0.9, size=n)
    five = (5.0 + rng.uniform(0.0, 0.99, size=n)) * 10.0 ** rng.integers(1, 4, size=n)
    mont = np.where(conta == "10000", benford, np.where(conta == "20000", uniform, five))
    area = rng.choice(["ADM", "FIN"], size=n)
    if deviant:  # grupo (10000, FIN) passa a ter todos os valores com digito inicial 9
        mask = (conta == "10000") & (area == "FIN")
        mont = np.where(mask, (9.0 + rng.uniform(0.0, 0.99, size=n)) * 10.0 ** rng.integers(1, 4, size=n), mont)
    return pd.DataFrame(
        {
            "id": [f"{seed}-{i}" for i in range(n)],
            "emp": ["E1"] * n,
            "no_doc": [f"D{i}" for i in range(n)],
            "tipo_doc": ["AA"] * n,
            "no_conta_5d": conta,
            "area_depto": area,
            "data_lancto": dates,
            "mont_mi": mont,
            "mont_mi_z": (mont - mont.mean()) / mont.std(),
            "tipo_doc_hot": rng.integers(0, 2, size=n),
        }
    )


class TestBenfordRegressionHoldout(unittest.TestCase):
    """Selecao Ridge vs RF fora da amostra + reajuste final em train+test; diagnostico nao muda o score."""

    def test_fit_regressor_fallback_returns_none_and_train_and_select_handles_empty_train(self):
        self.assertIsNone(br._fit_regressor("fallback_mean", np.zeros((3, 2)), np.zeros((3, 9))))
        out = br._train_and_select(np.empty((0, 2)), np.empty((0, 9)), np.zeros((3, 2)), np.zeros((3, 9)))
        self.assertEqual(out, (None, "fallback_mean", -1.0, -1.0))

    def test_holdout_block_rel_delta_uses_abs_denominator_and_none_when_disabled(self):
        block = br._holdout_diagnostics_block(
            enabled=True,
            threshold_train_only={"1d": 0.2, "2d": 0.4},
            threshold_test_calibrated={"1d": 0.21, "2d": 0.2},
            anomaly_rate_test=0.01,
            n_test=5,
        )
        self.assertAlmostEqual(block["threshold_delta_rel"]["1d"], 0.05)
        self.assertAlmostEqual(block["threshold_delta_rel"]["2d"], 0.5)
        self.assertTrue(block["threshold_stability_warning"])
        disabled = br._holdout_diagnostics_block(enabled=False)
        self.assertFalse(disabled["enabled"])
        self.assertIsNone(disabled["threshold_train_only"])
        self.assertIsNone(disabled["threshold_stability_warning"])

    def _run(self, holdout_enabled: bool, train_only: bool = False) -> tuple[list[tuple[str, int]], int, dict, pd.DataFrame | None, dict]:
        """main() real (treino + score); com train_only so o treino, sem painel_score (SCORE_PATH inexistente)."""
        train = _benford_panel(1600, "2025-01-01", "2025-09-30", seed=1)
        test = _benford_panel(600, "2025-10-01", "2025-12-31", seed=2)
        score = _benford_panel(500, "2026-01-01", "2026-03-31", seed=3, deviant=True)
        fits: list[tuple[str, int]] = []
        mad_calls: list[int] = []
        real_fit = br._fit_regressor
        real_mad = br._compute_residual_mad

        def _spy_fit(model_name, X, y):
            fits.append((str(model_name), int(X.shape[0])))
            return real_fit(model_name, X, y)

        def _spy_mad(**kwargs):
            mad_calls.append(int(kwargs["X"].shape[0]))
            return real_mad(**kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            iqr_path = tmp / "dict_iqr.json"
            iqr_path.write_text(
                json.dumps(
                    {
                        "rows": [{"no_conta_5d": "10000", "area_depto": "ADM", "sign": "positive", "avg": 100.0, "median": 99.0}],
                        "rows_no_conta_1d": [{"no_conta_1d": "3", "sign": "positive", "avg": 90.0, "median": 91.0}],
                    }
                ),
                encoding="utf-8",
            )
            if not train_only:
                score.to_parquet(tmp / "painel_score.parquet", index=False)
            with (
                patch.object(br, "_load_panels", return_value=(train.copy(), test.copy())),
                patch.object(br, "SCORE_PATH", tmp / ("ausente.parquet" if train_only else "painel_score.parquet")),
                patch.object(br, "_fit_regressor", side_effect=_spy_fit),
                patch.object(br, "_compute_residual_mad", side_effect=_spy_mad),
                patch.object(br, "HOLDOUT_DIAGNOSTICS", holdout_enabled),
                patch.object(br, "BENFORDREGRESSION_MIN_LANCAMENTOS", 5),
                patch.object(br, "BENFORDREGRESSION_RF_N_ESTIMATORS", 10),
                # RF com n_jobs > 1 soma as arvores em ordem variavel (diferenca no ultimo ULP entre execucoes).
                patch.object(br, "N_JOBS", 1),
                patch.object(br, "BENFORDREGRESSION_CONTAMINATION", 0.1),
                patch.object(br, "DICT_IQR_PATH", iqr_path),
                patch.object(br, "MODEL_ARTIFACTS_DIR", tmp),
                patch.object(br, "MODEL_PATH", tmp / "benfordregression.joblib"),
                patch.object(br, "MODEL_META_PATH", tmp / "benfordregression_meta.json"),
                patch.object(br, "OUTPUT_DIR", tmp),
                patch.object(br, "OUTPUT_CSV_PATH", tmp / "benfordregression.csv"),
                patch.object(br, "OUTPUT_PARQUET_PATH", tmp / "benfordregression.parquet"),
                patch.object(br, "get_general_logger"),
                patch.object(br, "get_drift_logger"),
                patch.object(br, "log_execution_event"),
                patch.object(br, "log_drift_event"),
            ):
                br.main(train_only=train_only)
            meta = json.loads((tmp / "benfordregression_meta.json").read_text(encoding="utf-8"))
            output = None if train_only else pd.read_parquet(tmp / "benfordregression.parquet")
            payload = joblib.load(tmp / "benfordregression.joblib")
        return fits, len(mad_calls), meta, output, payload

    def test_selection_fits_only_train_and_final_refit_uses_train_plus_test(self):
        fits, mad_calls, meta, _, payload = self._run(holdout_enabled=True)
        n_sel_train = int(meta["selection_train_groups"])
        n_full = int(meta["train_groups"])
        self.assertGreater(n_full, n_sel_train)
        self.assertGreater(int(meta["test_groups"]), 0)
        selection_fits = [f for f in fits if f[1] == n_sel_train]
        final_fits = [f for f in fits if f[1] == n_full]
        self.assertEqual(sorted(selection_fits), sorted([("ridge", n_sel_train), ("random_forest", n_sel_train)] * 2))
        # O tipo escolhido fora da amostra e reajustado em train+test (1d e 2d).
        self.assertIn(meta["model_1d_selected"], ["ridge", "random_forest"])
        self.assertIn(meta["model_2d_selected"], ["ridge", "random_forest"])
        self.assertEqual(sorted(final_fits), sorted([(meta["model_1d_selected"], n_full), (meta["model_2d_selected"], n_full)]))
        self.assertEqual(len(fits), 6)
        self.assertEqual(int(payload["model_1d"].n_features_in_), len(meta["feature_names"]))
        for key in ["r2_1d_ridge_holdout", "r2_1d_rf_holdout", "r2_2d_ridge_holdout", "r2_2d_rf_holdout"]:
            self.assertIn(key, meta)
        block = meta["holdout_diagnostics"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["n_test"], int(meta["test_groups"]))
        self.assertEqual(set(block["threshold_train_only"]), {"1d", "2d", "final"})
        self.assertIsNotNone(block["anomaly_rate_test"])
        self.assertEqual(meta["threshold_test_calibrated_1d"], block["threshold_test_calibrated"]["1d"])
        # thresholds (final e auxiliar) vem de residuos K-fold; so o painel_test usa o residuo do auxiliar (1d, 2d)
        self.assertEqual(mad_calls, 2)
        self.assertEqual(meta["threshold_calibration"]["source"], "residuos_kfold_fora_da_amostra")

    def test_disabled_has_no_extra_fit_and_records_disabled_block(self):
        fits_on, _, _, _, _ = self._run(holdout_enabled=True)
        fits_off, mad_calls, meta, _, _ = self._run(holdout_enabled=False)
        self.assertEqual(fits_off, fits_on)  # selecao fora da amostra independe da flag; nenhum ajuste extra
        self.assertEqual(mad_calls, 0)
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNone(meta["threshold_test_calibrated_1d"])
        self.assertIsNone(meta["threshold_stability_warning"])

    def test_train_only_does_not_read_score_panel(self):
        """--train-only: treina sem painel_score, nao grava saida e o meta nao guarda nada do score."""
        fits, _, meta, output, _ = self._run(holdout_enabled=False, train_only=True)
        self.assertIsNone(output)
        self.assertEqual(len(fits), 6)
        self.assertNotIn("score", meta["input_files"])
        for key in ("score_rows", "anomaly_rows", "score_groups_scored", "exceedance_rate_1d", "drift_stats_all"):
            self.assertNotIn(key, meta)

    def test_score_is_identical_with_flag_on_or_off(self):
        _, _, meta_on, out_on, _ = self._run(holdout_enabled=True)
        _, _, meta_off, out_off, _ = self._run(holdout_enabled=False)
        self.assertEqual(meta_on["threshold_1d"], meta_off["threshold_1d"])
        self.assertEqual(meta_on["threshold_2d"], meta_off["threshold_2d"])
        self.assertEqual(meta_on["threshold_final"], meta_off["threshold_final"])
        self.assertEqual(meta_on["model_1d_selected"], meta_off["model_1d_selected"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on.reset_index(drop=True), out_off.reset_index(drop=True))


def _benford_like_panel(seed: int, months: list[str], n_accounts: int) -> pd.DataFrame:
    """Mesmo processo gerador do experimento da auditoria (audit_group_nn/e2_br.py): valores ~Benford."""
    r = np.random.default_rng(seed)
    parts = []
    for a in range(n_accounts):
        for m in months:
            n = int(r.integers(30, 120))
            parts.append(
                pd.DataFrame(
                    {
                        "no_conta_5d": f"{(a % 9) + 1}{a:04d}",
                        "area_depto": ["ADM", "FIN"][a % 2],
                        "data_lancto": pd.Timestamp(m) + pd.to_timedelta(r.integers(0, 28, n), unit="D"),
                        "mont_mi": np.round(np.exp(r.normal(7, 2.0, n)), 2),
                        "mont_mi_z": r.normal(0, 1, n),
                        "tipo_doc_hot": r.integers(0, 2, n),
                    }
                )
            )
    return br._prepare_reference_keys(pd.concat(parts, ignore_index=True))


def _global_fallback() -> dict:
    return {"account_dept": {}, "account_1d": {}, "global": {"1d": br.BENFORD_UNIVERSAL_1D.tolist(), "2d": br.BENFORD_UNIVERSAL_2D.tolist()}}


class TestBenfordRegressionRound4(unittest.TestCase):
    def test_build_regression_dataset_monthly_groups_from_raw_amount(self):
        """Digitos de mont_mi BRUTO (mont_mi_w ignorado), grupos (conta, area, mes) e features por grupo."""
        df = br._prepare_reference_keys(
            pd.DataFrame(
                {
                    "no_conta_5d": ["12345", "12345", "12345", "12345", "54321", "54321"],
                    "area_depto": ["ADM", "ADM", "ADM", "ADM", "NOVA", "NOVA"],
                    "data_lancto": pd.to_datetime(["2025-01-03", "2025-01-20", "2025-02-01", None, "2025-01-10", "2025-01-11"]),
                    "mont_mi": [123.0, -0.045, 9.0, 7.0, 0.0, np.nan],
                    "mont_mi_w": [999.0, 999.0, 999.0, 999.0, 999.0, 999.0],
                    "mont_mi_z": [1.0, 3.0, -2.0, 0.0, 0.5, 0.5],
                    "tipo_doc_hot": [1, 0, 1, 1, 0, 0],
                }
            )
        )
        common = dict(area_encoder={"ADM": 0, "FIN": 1}, no_conta_1d_map={str(d): d - 1 for d in range(1, 10)}, periods_map={("12345", "ADM"): 7}, aggregate_monthly=True)
        ds = br._build_regression_dataset(df, min_lancamentos=0, **common)
        keys = ds["keys_df"]
        self.assertEqual(keys[["no_conta_5d", "area_depto", "ano_mes"]].values.tolist(), [["12345", "ADM", "2025-01"], ["12345", "ADM", "2025-02"], ["54321", "NOVA", "2025-01"]])
        self.assertEqual(keys["total_validos"].tolist(), [2, 1, 0])  # linha sem data descartada; zero e NaN sem digito
        np.testing.assert_allclose(ds["y_1d"][0], np.eye(9)[0] * 0.5 + np.eye(9)[3] * 0.5)  # 123 -> 1, 0.045 -> 4
        np.testing.assert_allclose(ds["y_2d"][0], np.eye(10)[2] * 0.5 + np.eye(10)[5] * 0.5)
        np.testing.assert_allclose(ds["y_1d"][1], np.eye(9)[8])
        np.testing.assert_allclose(ds["y_1d"][2], np.zeros(9))
        X = ds["X_df"]
        self.assertEqual(list(X.columns), br._build_feature_names(common["area_encoder"], common["no_conta_1d_map"]))
        self.assertAlmostEqual(float(X.loc[0, "log_n_lancamentos"]), float(np.log1p(2)))
        self.assertAlmostEqual(float(X.loc[0, "pct_tipo_doc_auto"]), 0.5)
        self.assertAlmostEqual(float(X.loc[0, "media_mont_mi_z"]), 2.0)
        self.assertAlmostEqual(float(X.loc[1, "sin_mes"]), float(np.sin(2 * np.pi * 2 / 12)))
        self.assertEqual(X["n_periodos_historico"].tolist(), [7.0, 7.0, 0.0])
        self.assertEqual(float(X.loc[0, "area_depto=ADM"]), 1.0)
        self.assertEqual(float(X.loc[2, ["area_depto=ADM", "area_depto=FIN"]].sum()), 0.0)  # area desconhecida -> vetor nulo
        self.assertEqual(float(X.loc[2, "no_conta_1d=5"]), 1.0)
        # min_lancamentos > 0 descarta grupos abaixo do minimo (inclusive os sem digito valido)
        ds_min = br._build_regression_dataset(df, min_lancamentos=2, **common)
        self.assertEqual(ds_min["keys_df"]["ano_mes"].tolist(), ["2025-01"])

    def test_prepare_reference_keys_nan_amount_has_no_sign(self):
        df = pd.DataFrame({"no_conta_5d": ["10000", "10000"], "area_depto": [" ADM ", ""], "data_lancto": ["2025-01-01", "2025-01-02"], "mont_mi": [np.nan, 3.0], "mont_mi_z": [0.0, 0.1]})
        out = br._prepare_reference_keys(df)
        self.assertIsNone(out["sign"].iloc[0])
        self.assertEqual(out["sign"].iloc[1], "positive")
        self.assertEqual(out["area_depto"].tolist(), ["ADM", "AUTO"])

    def test_oof_uses_cross_val_predict_with_the_selected_model_type(self):
        rng = np.random.default_rng(0)
        dataset = {
            "X_df": pd.DataFrame(rng.normal(size=(12, 3)), columns=["a", "b", "c"]),
            "y_1d": np.tile(br.BENFORD_UNIVERSAL_1D, (12, 1)),
            "y_2d": np.tile(br.BENFORD_UNIVERSAL_2D, (12, 1)),
            "keys_df": pd.DataFrame({"no_conta_5d": [f"1{i:04d}" for i in range(12)], "area_depto": "ADM", "ano_mes": "2025-01", "no_conta_1d": "1", "total_validos": 40}),
        }
        seen = []
        real = br.cross_val_predict

        def _spy(estimator, X, y, cv):
            seen.append((type(estimator).__name__, cv.get_n_splits()))
            return real(estimator, X, y, cv=cv)

        with patch.object(br, "cross_val_predict", side_effect=_spy):
            mad_1d, mad_2d, n_splits = br._oof_residual_mads(dataset, model_1d_name="ridge", model_2d_name="random_forest")
        self.assertEqual(seen, [("Ridge", 5), ("RandomForestRegressor", 5)])
        self.assertEqual((mad_1d.shape, mad_2d.shape, n_splits), ((12,), (12,), 5))
        self.assertIsNone(br._oof_residual_mads({**dataset, "X_df": dataset["X_df"].iloc[:1]}, model_1d_name="ridge", model_2d_name="ridge"))

    def test_oof_fallback_mean_predicts_each_group_without_itself(self):
        """fallback_mean: frequencias dos folds de ajuste; grupo unico da conta cai no global (nao em si mesmo)."""
        y_1d = np.tile(np.eye(9)[4], (5, 1))
        y_2d = np.tile(np.eye(10)[0], (5, 1))
        dataset = {
            "X_df": pd.DataFrame({"a": np.arange(5.0)}),
            "y_1d": y_1d,
            "y_2d": y_2d,
            "keys_df": pd.DataFrame({"no_conta_5d": [f"{d}0000" for d in range(1, 6)], "area_depto": "ADM", "ano_mes": "2025-01", "no_conta_1d": [str(d) for d in range(1, 6)], "total_validos": 40}),
        }
        mad_1d, mad_2d, _ = br._oof_residual_mads(dataset, model_1d_name="fallback_mean", model_2d_name="fallback_mean")
        np.testing.assert_allclose(mad_1d, np.mean(np.abs(np.eye(9)[4] - br.BENFORD_UNIVERSAL_1D)))
        np.testing.assert_allclose(mad_2d, np.mean(np.abs(np.eye(10)[0] - br.BENFORD_UNIVERSAL_2D)))
        # dentro da amostra o proprio grupo seria a previsao (MAD 0): era a fonte do vies dos thresholds
        in_sample = br._compute_residual_mad(model=None, model_name="fallback_mean", X=dataset["X_df"].to_numpy(), y_true=y_1d, keys_df=dataset["keys_df"], fallback_dict=br._build_fallback_dict(dataset["keys_df"], y_1d, y_2d), test_name="1d")
        np.testing.assert_allclose(in_sample, 0.0)

    def test_thresholds_from_oof_residuals_match_contamination_out_of_sample(self):
        """Experimento da auditoria: taxa de grupos atipicos num painel novo do mesmo processo ~ contamination."""
        months = [f"2024-{m:02d}-01" for m in range(1, 13)]
        contamination = 0.05
        train = _benford_like_panel(1, months, n_accounts=60)
        area_encoder, digit_map = br._build_label_encoders(train)
        common = dict(area_encoder=area_encoder, no_conta_1d_map=digit_map, periods_map=br._build_periods_history_map(train), aggregate_monthly=True)
        dataset = br._build_regression_dataset(train, min_lancamentos=30, **common)
        fallback = br._build_fallback_dict(dataset["keys_df"], dataset["y_1d"], dataset["y_2d"])
        X = dataset["X_df"].to_numpy(dtype=np.float64)
        fresh = [br._build_regression_dataset(_benford_like_panel(seed, months, n_accounts=60), min_lancamentos=0, **common) for seed in (2, 3)]
        with patch.object(br, "BENFORDREGRESSION_CONTAMINATION", contamination), patch.object(br, "N_JOBS", 1), patch.object(br, "BENFORDREGRESSION_RF_N_ESTIMATORS", 40):
            for name in ("ridge", "random_forest"):
                m1, m2 = br._fit_regressor(name, X, dataset["y_1d"]), br._fit_regressor(name, X, dataset["y_2d"])
                th = br._compute_decision_thresholds(dataset, model_1d=m1, model_1d_name=name, model_2d=m2, model_2d_name=name, fallback_dict=fallback)
                self.assertTrue(th["oof"])
                self.assertAlmostEqual(th["oof_anomaly_rate"], contamination, delta=0.005)
                rates = []
                for ds in fresh:
                    groups = br._score_groups(
                        score_groups_dataset=ds, model_1d=m1, model_1d_name=name, model_2d=m2, model_2d_name=name,
                        threshold_1d=th["threshold_1d"], threshold_2d=th["threshold_2d"], threshold_final=th["threshold_final"],
                        fallback_dict=fallback, min_lancamentos=30,
                    )
                    rates.append(float(groups.loc[groups["total_validos"] >= 30, "atipico"].mean()))
                self.assertLess(abs(float(np.mean(rates)) - contamination), 0.5 * contamination, msg=f"{name}: {rates}")
                # atipico_degree > 1 <=> mean(mad_1d/t1, mad_2d/t2) > threshold_final
                degree = (groups["mad_1d_norm"] + groups["mad_2d_norm"]) / 2.0
                np.testing.assert_allclose(groups["atipico_degree"], degree / th["threshold_final"])

    def test_score_rows_helper_uses_the_month_of_each_row(self):
        months = [f"2024-{m:02d}-01" for m in range(1, 7)]
        train = _benford_like_panel(5, months, n_accounts=12)
        area_encoder, digit_map = br._build_label_encoders(train)
        periods_map = br._build_periods_history_map(train)
        dataset = br._build_regression_dataset(train, area_encoder=area_encoder, no_conta_1d_map=digit_map, periods_map=periods_map, min_lancamentos=30, aggregate_monthly=True)
        fallback = br._build_fallback_dict(dataset["keys_df"], dataset["y_1d"], dataset["y_2d"])
        payload = {
            "model_1d": None,
            "model_2d": None,
            "model_1d_selected": "fallback_mean",
            "model_2d_selected": "fallback_mean",
            "threshold_1d": 0.01,
            "threshold_2d": 0.01,
            "threshold_final": 1.5,
            "fallback_dict": fallback,
            "area_encoder": area_encoder,
            "no_conta_1d_map": digit_map,
            "periods_map": {f"{k[0]}|{k[1]}": v for k, v in periods_map.items()},
            "feature_names": list(dataset["X_df"].columns),
        }
        score = _benford_like_panel(6, ["2025-01-01", "2025-02-01"], n_accounts=12).sample(frac=1.0, random_state=0)
        score.loc[score.index[:3], "data_lancto"] = pd.NaT
        got = br.score_rows_atipico_degree(score, payload)
        prepared = br._prepare_reference_keys(score.reset_index(drop=True))
        groups, counts = br._score_panel_from_payload(prepared, {**payload, "periods_map": br._normalize_periods_map(payload["periods_map"])})
        self.assertEqual(counts["score_groups"], 24)  # 12 contas x 2 meses
        self.assertEqual(counts["score_rows_no_date"], 3)
        expected = prepared.assign(ano_mes=br._ano_mes(prepared["data_lancto"])).merge(groups[["no_conta_5d", "area_depto", "ano_mes", "atipico_degree"]], how="left", on=["no_conta_5d", "area_depto", "ano_mes"])["atipico_degree"].fillna(0.0)
        np.testing.assert_allclose(got, expected.to_numpy())
        self.assertTrue(np.all(got[:3] == 0.0))
        per_month = groups.groupby(["no_conta_5d", "area_depto"])["atipico_degree"].nunique()
        self.assertTrue(bool((per_month == 2).all()))  # meses diferentes -> graus diferentes

    def test_csv_uses_same_brl_format_as_other_models(self):
        df = pd.DataFrame(
            {
                "id": ["1"],
                "data_lancto": pd.to_datetime(["2026-04-03"]),
                "mont_mi": [-1234567.891],
                "mont_mi_z": [np.inf],
                "atipico": np.array([1], dtype=np.int8),
                "atipico_degree": [1.005],
                "is_new_account": [False],
                "avg": [np.nan],
                "median": [2.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "br.csv"
            br._save_csv_brl(df, path)
            row = path.read_text(encoding="utf-8").splitlines()[1].split(";")
        self.assertEqual(row, ["1", "03/04/2026", "-1.234.567,89", "", "1", "1,00", "False", "", "2,00"])


def _runtime_patches(root: Path) -> list:
    art = root / "model_artifacts"
    proc = root / "input" / "processed"
    out = root / "output"
    targets = {
        "TRAIN_PATH": proc / "painel_train.parquet",
        "TEST_PATH": proc / "painel_test.parquet",
        "SCORE_PATH": proc / "painel_score.parquet",
        "DICT_IQR_PATH": art / "dict_iqr.json",
        "MODEL_ARTIFACTS_DIR": art,
        "MODEL_PATH": art / "benfordregression.joblib",
        "MODEL_META_PATH": art / "benfordregression_meta.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "benfordregression.csv",
        "OUTPUT_PARQUET_PATH": out / "benfordregression.parquet",
    }
    patches = [patch.object(br, name, value) for name, value in targets.items()]
    patches += [
        patch.object(br, "get_general_logger", return_value=MagicMock()),
        patch.object(br, "get_drift_logger", return_value=MagicMock()),
        patch.object(br, "log_drift_event"),
        patch.object(br, "BENFORDREGRESSION_RF_N_ESTIMATORS", 20),
    ]
    return patches


class TestBenfordRegressionRecalibrate(unittest.TestCase):
    """--recalibrate: threshold_1d/2d/final (MADs K-fold) recalculados sem retreino nem paineis."""

    NEW_CONTAMINATION = 0.05

    @classmethod
    def setUpClass(cls):
        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from _score_only_fixture import build_runtime_root

        cls._tmp = Path(tempfile.mkdtemp(prefix="breg_recal_"))
        cls.base_root = build_runtime_root(cls._tmp / "base")
        cls._run(cls.base_root, train_only=True)
        cls.fresh_root = cls._tmp / "fresh"
        shutil.copytree(cls.base_root, cls.fresh_root)
        cls._run(cls.fresh_root, patch.object(br, "BENFORDREGRESSION_CONTAMINATION", cls.NEW_CONTAMINATION))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @staticmethod
    def _run(root: Path, *extra, **kwargs) -> None:
        with ExitStack() as stack:
            for p in [*_runtime_patches(root), *extra]:
                stack.enter_context(p)
            with patch("builtins.print"):
                br.main(**kwargs)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    @staticmethod
    def _artifacts(root: Path) -> tuple[dict, dict]:
        payload = joblib.load(root / "model_artifacts" / "benfordregression.joblib")
        meta = json.loads((root / "model_artifacts" / "benfordregression_meta.json").read_text(encoding="utf-8"))
        return payload, meta

    def test_same_contamination_reproduces_training_thresholds(self):
        payload, meta = self._artifacts(self.base_root)
        recal = payload["recalibration"]
        self.assertEqual(recal["schema_version"], 1)
        self.assertEqual(payload["recalibration_schema_version"], 1)
        self.assertEqual(meta["recalibration_schema_version"], 1)
        self.assertEqual(set(recal["reference"]), {"mad_ratio_1d", "mad_ratio_2d"})
        self.assertEqual(recal["reference"]["mad_ratio_1d"].dtype, np.float64)
        self.assertEqual(len(recal["reference"]["mad_ratio_1d"]), meta["train_groups"])
        self.assertEqual(len(recal["total_validos"]), meta["train_groups"])
        self.assertIsNotNone(recal["holdout"])
        contamination = payload["contamination"]
        th = br._thresholds_from_ratios(
            recal["reference"]["mad_ratio_1d"], recal["reference"]["mad_ratio_2d"], contamination, total_validos=recal["total_validos"]
        )
        for key in ("threshold_1d", "threshold_2d", "threshold_final"):
            self.assertEqual(th[key], payload[key], key)
            self.assertEqual(th[key], meta[key], key)
        self.assertEqual(th["oof_anomaly_rate"], meta["threshold_calibration"]["oof_anomaly_rate"])
        self.assertEqual(th["oof_anomaly_rate_by_n"], meta["threshold_calibration"]["oof_anomaly_rate_by_n"])
        with patch.object(br, "BENFORDREGRESSION_CONTAMINATION", contamination):
            holdout = br._holdout_from_ratios(recal["holdout"], contamination)
        self.assertEqual(holdout, meta["holdout_diagnostics"])

    def test_recalibrate_equals_training_from_scratch_and_score_only_output(self):
        root = self._copy_root("recal")
        processed = root / "input" / "processed"
        hidden = self._tmp / "recal_hidden"
        hidden.mkdir()
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (processed / name).rename(hidden / name)
        self._run(root, patch.object(br, "BENFORDREGRESSION_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (hidden / name).rename(processed / name)

        payload, meta = self._artifacts(root)
        fresh_payload, fresh_meta = self._artifacts(self.fresh_root)
        base_payload, _ = self._artifacts(self.base_root)
        self.assertNotEqual(payload["threshold_final"], base_payload["threshold_final"])
        for key in ("threshold_1d", "threshold_2d", "threshold_final", "contamination"):
            self.assertEqual(payload[key], fresh_payload[key], key)
        for key in (
            "threshold_1d",
            "threshold_2d",
            "threshold_final",
            "threshold_calibration",
            "holdout_diagnostics",
            "threshold_test_calibrated_1d",
            "threshold_delta_rel_2d",
            "threshold_stability_warning",
            "contamination",
        ):
            self.assertEqual(meta[key], fresh_meta[key], key)
        self.assertEqual(meta["parameters"]["contamination"], self.NEW_CONTAMINATION)
        self.assertIn("recalibrated_at", meta)
        history = meta["recalibration_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["contamination_anterior"], float(br.BENFORDREGRESSION_CONTAMINATION))
        self.assertEqual(history[0]["threshold_novo"], payload["threshold_final"])

        self._run(root, patch.object(br, "BENFORDREGRESSION_CONTAMINATION", self.NEW_CONTAMINATION), score_only=True)
        expected = pd.read_parquet(self.fresh_root / "output" / "benfordregression.parquet")
        actual = pd.read_parquet(root / "output" / "benfordregression.parquet")
        pd.testing.assert_frame_equal(actual, expected)
        # Decisao por grupo (o painel sintetico de score pode nao ter atipicos no output filtrado).
        groups = {}
        for name, run_root in (("recal", root), ("fresh", self.fresh_root)):
            with ExitStack() as stack:
                for p in _runtime_patches(run_root):
                    stack.enter_context(p)
                art_payload, _ = br._load_score_artifacts()
                score_df = br._prepare_reference_keys(br._load_score_panel())
                groups[name], _ = br._score_panel_from_payload(score_df, art_payload)
        self.assertGreater(len(groups["recal"]), 0)
        pd.testing.assert_frame_equal(groups["recal"], groups["fresh"])

    def test_recalibrate_without_recalibration_block_raises(self):
        root = self._copy_root("legacy")
        model_path = root / "model_artifacts" / "benfordregression.joblib"
        payload = joblib.load(model_path)
        payload.pop("recalibration")
        joblib.dump(payload, model_path)
        with patch("sys.stderr"):
            with self.assertRaises(RuntimeError) as ctx:
                self._run(root, patch.object(br, "BENFORDREGRESSION_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("python src/models/_benfordregression.py", str(ctx.exception))

    def test_recalibrate_rejects_artifact_with_raw_mad_reference(self):
        """Artefato da versao 2 (thresholds sobre o MAD bruto) nao e recalibrado: RuntimeError pedindo retreino."""
        root = self._copy_root("raw_mad")
        model_path = root / "model_artifacts" / "benfordregression.joblib"
        payload = joblib.load(model_path)
        payload["score_only_schema_version"] = 2
        joblib.dump(payload, model_path)
        with patch("sys.stderr"):
            with self.assertRaises(RuntimeError) as ctx:
                self._run(root, patch.object(br, "BENFORDREGRESSION_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("python src/models/_benfordregression.py", str(ctx.exception))
        self.assertIn("E0", str(ctx.exception))

    def test_analyze_contamination_rebuilds_the_training_threshold_from_reference(self):
        """Contrato com analyze_contamination: o degree reconstruido de reference (1d/2d) da o threshold_final."""
        payload, _ = self._artifacts(self.base_root)
        ref = payload["recalibration"]["reference"]
        key_1d = next(k for k in ref if "1d" in k)
        key_2d = next(k for k in ref if "2d" in k)
        c = float(payload["contamination"])
        t1 = br._quantile_threshold(ref[key_1d], c)
        t2 = br._quantile_threshold(ref[key_2d], c)
        degree = br._combined_degree(ref[key_1d], ref[key_2d], t1, t2)
        self.assertEqual(br._quantile_threshold(degree, c), payload["threshold_final"])

    def test_same_contamination_is_noop(self):
        root = self._copy_root("noop")
        art = root / "model_artifacts"
        before = {name: (art / name).read_bytes() for name in ("benfordregression.joblib", "benfordregression_meta.json")}
        with ExitStack() as stack:
            for p in _runtime_patches(root):
                stack.enter_context(p)
            with patch("builtins.print") as print_mock:
                br.main(recalibrate=True)
        self.assertIn("nada a recalibrar", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self.assertEqual({name: (art / name).read_bytes() for name in before}, before)



def _groups_dataset(freqs_1d: np.ndarray, freqs_2d: np.ndarray, total_validos: np.ndarray) -> dict:
    """Dataset de score minimo (so frequencias observadas e total_validos importam com fallback global)."""
    n = len(total_validos)
    return {
        "X_df": pd.DataFrame({"a": np.zeros(n)}),
        "y_1d": np.asarray(freqs_1d, dtype=np.float64),
        "y_2d": np.asarray(freqs_2d, dtype=np.float64),
        "keys_df": pd.DataFrame(
            {"no_conta_5d": [f"1{i:04d}" for i in range(n)], "area_depto": "ADM", "ano_mes": "2025-01", "no_conta_1d": "1", "total_validos": np.asarray(total_validos, dtype=np.int64)}
        ),
    }


_GLOBAL_FALLBACK = {"account_dept": {}, "account_1d": {}, "global": {"1d": br.BENFORD_UNIVERSAL_1D.tolist(), "2d": br.BENFORD_UNIVERSAL_2D.tolist()}}


class TestBenfordRegressionRound6(unittest.TestCase):
    def test_expected_null_mad_matches_multinomial_simulation(self):
        """E0[MAD | n, p_Benford] = media_d sqrt(2 p (1-p) / (pi n)) confere com a simulacao (1d e 2d, n >= 30)."""
        rng = np.random.default_rng(0)
        for test_name, p in (("1d", br.BENFORD_UNIVERSAL_1D), ("2d", br.BENFORD_UNIVERSAL_2D)):
            for n in (30, 100, 1000, 5000):
                sim = float(np.mean(np.abs(rng.multinomial(n, p, size=40000) / n - p).mean(axis=1)))
                expected = float(br._expected_null_mad(np.array([n]), test_name)[0])
                self.assertAlmostEqual(expected / sim, 1.0, delta=0.01, msg=f"{test_name} n={n}")

    def test_mad_ratio_rate_is_uniform_across_group_size_and_large_manipulated_group_is_flagged(self):
        """Auditoria (item 2): com o MAD bruto so grupos pequenos passam do quantil; com MAD / E0 a taxa ~ igual por n."""
        rng = np.random.default_rng(1)
        contamination = 0.05
        sizes = np.repeat([40, 200, 2000], 1500)

        def _sample(ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            f1 = np.vstack([rng.multinomial(n, br.BENFORD_UNIVERSAL_1D) / n for n in ns])
            f2 = np.vstack([rng.multinomial(n, br.BENFORD_UNIVERSAL_2D) / n for n in ns])
            return f1, f2

        f1, f2 = _sample(sizes)
        mad_1d = np.mean(np.abs(f1 - br.BENFORD_UNIVERSAL_1D), axis=1)
        mad_2d = np.mean(np.abs(f2 - br.BENFORD_UNIVERSAL_2D), axis=1)
        # regra antiga (MAD bruto): o quantil unico so marca os grupos de 40 linhas
        raw = br._combined_degree(mad_1d, mad_2d, br._quantile_threshold(mad_1d, contamination), br._quantile_threshold(mad_2d, contamination))
        raw_flag = raw > br._quantile_threshold(raw, contamination)
        self.assertEqual(float(raw_flag[sizes == 2000].mean()), 0.0)
        th = br._thresholds_from_ratios(br._mad_ratio(mad_1d, sizes, "1d"), br._mad_ratio(mad_2d, sizes, "2d"), contamination, total_validos=sizes)
        self.assertEqual(set(th["oof_anomaly_rate_by_n"]), {"<=50", "101-200", "1001-5000"})
        # painel novo do mesmo processo pontuado pela regra do score
        g1, g2 = _sample(sizes)
        with patch.object(br, "BENFORDREGRESSION_CONTAMINATION", contamination):
            groups = br._score_groups(
                score_groups_dataset=_groups_dataset(g1, g2, sizes), model_1d=None, model_1d_name="fallback_mean", model_2d=None,
                model_2d_name="fallback_mean", threshold_1d=th["threshold_1d"], threshold_2d=th["threshold_2d"],
                threshold_final=th["threshold_final"], fallback_dict=_GLOBAL_FALLBACK, min_lancamentos=30,
            )
        for n in (40, 200, 2000):
            rate = float(groups.loc[groups["total_validos"] == n, "atipico"].mean())
            self.assertTrue(0.02 <= rate <= 0.09, msg=f"n={n}: {rate}")
        # grupo grande manipulado (20% dos valores forcados a comecar por 4): MAD bruto pequeno, razao alta
        n_big = 4600
        values = 10 ** rng.uniform(1, 6, n_big)
        force = rng.random(n_big) < 0.20
        values[force] = rng.uniform(40000, 49999, int(force.sum()))
        d1, d2 = br._extract_leading_digits(values)
        big_1d = np.bincount(d1 - 1, minlength=9).reshape(1, -1) / n_big
        big_2d = np.bincount(d2, minlength=10).reshape(1, -1) / n_big
        big = br._score_groups(
            score_groups_dataset=_groups_dataset(big_1d, big_2d, np.array([n_big])), model_1d=None, model_1d_name="fallback_mean",
            model_2d=None, model_2d_name="fallback_mean", threshold_1d=th["threshold_1d"], threshold_2d=th["threshold_2d"],
            threshold_final=th["threshold_final"], fallback_dict=_GLOBAL_FALLBACK, min_lancamentos=30,
        )
        self.assertEqual(int(big["atipico"].iloc[0]), 1)
        self.assertLess(float(big["mad_1d"].iloc[0]), float(br._quantile_threshold(mad_1d, contamination)))

    def test_digits_are_extracted_once_and_reused_by_every_dataset(self):
        """Item 36: digitos extraidos em _prepare_reference_keys; datasets com e sem as colunas sao identicos."""
        months = [f"2024-{m:02d}-01" for m in range(1, 7)]
        raw = _benford_like_panel(3, months, n_accounts=8)
        raw.loc[raw.index[:5], "data_lancto"] = pd.NaT
        raw.loc[raw.index[5:8], "mont_mi"] = [0.0, np.nan, -0.0045]
        prepared = br._prepare_reference_keys(raw)
        d1, d2 = br._extract_leading_digits(prepared["mont_mi"].to_numpy(dtype=np.float64))
        np.testing.assert_array_equal(prepared[br.DIGIT_COLUMNS[0]].to_numpy(), d1)
        np.testing.assert_array_equal(prepared[br.DIGIT_COLUMNS[1]].to_numpy(), d2)
        area_encoder, digit_map = br._build_label_encoders(prepared)
        periods_map = br._build_periods_history_map(prepared)
        common = dict(area_encoder=area_encoder, no_conta_1d_map=digit_map, periods_map=periods_map, min_lancamentos=0, aggregate_monthly=True)
        with patch.object(br, "_extract_leading_digits", side_effect=AssertionError("digitos reextraidos")):
            with_cols = br._build_regression_dataset(prepared, **common)
        without_cols = br._build_regression_dataset(prepared.drop(columns=list(br.DIGIT_COLUMNS)), **common)
        self.assertTrue(with_cols["X_df"].equals(without_cols["X_df"]))
        self.assertTrue(with_cols["keys_df"].equals(without_cols["keys_df"]))
        np.testing.assert_array_equal(with_cols["y_1d"], without_cols["y_1d"])
        np.testing.assert_array_equal(with_cols["y_2d"], without_cols["y_2d"])
        # rotulo do mes e historico de periodos: mesmos valores da formulacao por Period("M")
        dates = prepared["data_lancto"]
        legacy = dates.dt.to_period("M").astype(str).where(dates.notna(), None)
        self.assertTrue(br._ano_mes(dates).equals(legacy))
        work = prepared.loc[dates.notna()]
        legacy_periods = work["data_lancto"].dt.to_period("M").astype(str).groupby([work["no_conta_5d"], work["area_depto"]], sort=False).nunique()
        self.assertEqual(periods_map, {(str(k[0]), str(k[1])): int(v) for k, v in legacy_periods.items()})
        self.assertEqual(with_cols["keys_df"]["ano_mes"].tolist()[:1], [str(legacy.dropna().iloc[0])])

    def test_filter_before_enrichment_gives_the_same_output(self):
        """Item 28: filtrar atipico == 1 antes do enriquecimento produz a mesma saida (DataFrame.equals)."""
        rng = np.random.default_rng(4)
        n = 400
        rows = br._prepare_reference_keys(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n)], "emp": "E1", "no_doc": [f"D{i}" for i in range(n)], "tipo_doc": "AA",
                    "no_conta_5d": rng.choice(["11001", "21002", "99999"], n), "area_depto": rng.choice(["ADM", "FIN", ""], n),
                    "data_lancto": pd.Timestamp("2025-01-01"), "mont_mi": np.where(rng.random(n) < 0.05, np.nan, rng.normal(0, 100, n)),
                    "mont_mi_z": rng.normal(size=n), "tipo_doc_hot": 0,
                }
            )
        )
        rows["atipico"] = (rng.random(n) < 0.1).astype(np.int8)
        rows["atipico_degree"] = rng.random(n)
        rows["is_new_account"] = False
        pair = pd.DataFrame({"no_conta_5d": ["11001", "11001", "21002"], "area_depto": ["ADM", "ADM", "FIN"], "sign": ["positive", "negative", "positive"], "avg": [1.0, 2.0, 3.0], "median": [0.5, 1.5, 2.5]})
        one_d = pd.DataFrame({"no_conta_1d": ["1", "2"], "sign": ["positive", "positive"], "avg": [10.0, 20.0], "median": [5.0, 15.0]})
        before = br._enrich_with_reference_stats(rows, pair, one_d, 7.0, 8.0)
        before = before.loc[before["atipico"] == 1, br.OUTPUT_COLUMNS].copy()
        after = br._enrich_with_reference_stats(rows.loc[rows["atipico"] == 1], pair, one_d, 7.0, 8.0)[br.OUTPUT_COLUMNS].copy()
        self.assertGreater(len(after), 0)
        self.assertTrue(before.reset_index(drop=True).equals(after.reset_index(drop=True)))

    def test_persist_model_is_atomic(self):
        """Falha ao gravar o meta nao deixa payload novo com meta antigo nem arquivos temporarios."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_minimal_model(tmp)
            before = (model_path.read_bytes(), meta_path.read_bytes())
            with patch.object(br.json, "dump", side_effect=OSError("disco cheio")):
                with self.assertRaises(OSError):
                    _persist_minimal_model(tmp)
            self.assertEqual((model_path.read_bytes(), meta_path.read_bytes()), before)
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), sorted([model_path.name, meta_path.name]))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



