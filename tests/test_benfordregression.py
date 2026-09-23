import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
            threshold_1d=0.2,
            threshold_2d=0.3,
            holdout_diagnostics=br._holdout_diagnostics_block(enabled=False),
            train_groups=10,
            test_groups=4,
            score_groups=3,
            score_groups_fallback=0,
            score_groups_zero_validos=0,
            score_rows=100,
            score_rows_after_merge=100,
            anomaly_rows=5,
            anomaly_groups=1,
            train_rows_total=12000,
            drift_stats_all={"count": 3.0, "p95": 1.8},
            drift_stats_anomalies={"count": 1.0, "p95": 2.5},
            feature_names=br._build_feature_names({"ADM": 0, "FIN": 1}, {str(d): d - 1 for d in range(1, 10)}),
            score_groups_below_min=0,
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
            exceedance_rate_1d=0.2,
            exceedance_rate_2d=0.1,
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

    def test_validate_required_columns_accepts_mont_mi_w_and_mont_mi_wz(self):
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
        br._validate_required_columns(df, "painel_ok")

    def test_extract_digits_handles_invalid_and_negative(self):
        self.assertEqual(br._extract_digits(-45.67), (4, 5))
        self.assertEqual(br._extract_digits(0.0045), (4, 5))
        self.assertEqual(br._extract_digits(0.0), (None, None))
        self.assertEqual(br._extract_digits(float("nan")), (None, None))

    def test_extract_digit_frequencies_invalid_position_raises(self):
        with self.assertRaises(ValueError):
            br._extract_digit_frequencies(np.array([1.0, 2.0], dtype=np.float64), digit_position=3)

    def test_extract_digit_frequencies_returns_zero_total_when_no_valid_digits(self):
        freq, total = br._extract_digit_frequencies(np.array([0.0, np.nan], dtype=np.float64), digit_position=1)
        self.assertEqual(total, 0)
        self.assertEqual(freq.shape[0], 9)
        self.assertTrue(np.allclose(freq, 0.0))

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
        X_train = np.array([[0.0] * len(br.FEATURE_NAMES), [1.0] * len(br.FEATURE_NAMES)], dtype=np.float64)
        y_train = np.vstack([br.BENFORD_UNIVERSAL_1D, br.BENFORD_UNIVERSAL_1D]).astype(np.float64)
        X_test = np.empty((0, len(br.FEATURE_NAMES)), dtype=np.float64)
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
        """Verifica que merge por (conta,depto) preserva cardinalidade e propaga score identico."""
        score_df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "no_conta_5d": ["12345", "12345", "99999"],
                "area_depto": ["ADM", "ADM", "FIN"],
            }
        )
        groups = pd.DataFrame(
            {
                "no_conta_5d": ["12345", "99999"],
                "area_depto": ["ADM", "FIN"],
                "atipico": [1, 0],
                "atipico_degree": [2.2, 0.1],
            }
        )
        merged = score_df.merge(groups, on=["no_conta_5d", "area_depto"], how="left", validate="many_to_one")
        self.assertEqual(len(merged), len(score_df))
        vals = merged.loc[merged["no_conta_5d"] == "12345", "atipico_degree"].unique().tolist()
        self.assertEqual(vals, [2.2])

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
                    threshold_1d=0.2,
                    threshold_2d=0.3,
                    holdout_diagnostics=br._holdout_diagnostics_block(
                        enabled=True,
                        threshold_train_only={"1d": 0.2, "2d": 0.3},
                        threshold_test_calibrated={"1d": 0.25, "2d": 0.31},
                        anomaly_rate_test=0.02,
                        n_test=40,
                    ),
                    train_groups=100,
                    test_groups=40,
                    score_groups=30,
                    score_groups_fallback=5,
                    score_groups_zero_validos=2,
                    score_rows=1000,
                    score_rows_after_merge=1000,
                    anomaly_rows=45,
                    anomaly_groups=6,
                    train_rows_total=12000,
                    drift_stats_all={"count": 30.0, "p95": 1.8},
                    drift_stats_anomalies={"count": 6.0, "p95": 2.5},
                    feature_names=br._build_feature_names({"ADM": 0}, {"1": 0}),
                    score_groups_below_min=4,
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
                    exceedance_rate_1d=0.2,
                    exceedance_rate_2d=0.1,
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
                self.assertEqual(int(meta["score_groups_fallback"]), 5)
                self.assertEqual(int(meta["score_groups_zero_validos"]), 2)
                self.assertEqual(int(meta["score_groups_below_min"]), 4)
                self.assertEqual(int(meta["score_rows_after_merge"]), int(meta["score_rows"]))
                self.assertEqual(
                    meta["freq_postprocessing"],
                    "clip[0,1]_renormalize_row_uniform_on_non_positive_or_non_finite_sum",
                )
                self.assertNotIn("threshold_combined", meta)
                self.assertNotIn("benford_universal_1d", meta)
                self.assertEqual(meta["feature_names"], br._build_feature_names({"ADM": 0}, {"1": 0}))
                self.assertEqual(int(meta["parameters"]["min_lancamentos_score"]), int(br.BENFORDREGRESSION_MIN_LANCAMENTOS))
                payload = joblib.load(model_path)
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
            "X_df": pd.DataFrame([{k: 0.0 for k in br.FEATURE_NAMES}]),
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
            patch.object(br, "_load_panels", return_value=(train_df.copy(), train_df.copy(), train_df.copy())),
            patch.object(br, "_validate_required_columns"),
            patch.object(br, "_prepare_reference_keys", side_effect=lambda x: x.copy()),
            patch.object(br, "_build_label_encoders", return_value=({"ADM": 0}, {str(i): i - 1 for i in range(1, 10)})),
            patch.object(br, "_build_periods_history_map", return_value={("12345", "ADM"): 2}),
            patch.object(br, "_build_regression_dataset", side_effect=[dataset, dataset, dataset, dataset]),
            patch.object(br, "_build_fallback_dict", return_value={"account_dept": {}, "account_1d": {}, "global": {"1d": br.BENFORD_UNIVERSAL_1D.tolist(), "2d": br.BENFORD_UNIVERSAL_2D.tolist()}}),
            patch.object(br, "_train_and_select", side_effect=[(None, "fallback_mean", -1.0, -1.0), (None, "fallback_mean", -1.0, -1.0)]),
            patch.object(br, "_compute_residual_mad", return_value=np.array([0.2], dtype=np.float64)),
            patch.object(br, "_score_groups", return_value=score_groups),
            patch.object(br, "_load_iqr_dictionary", return_value=(pd.DataFrame([{"no_conta_5d": "12345", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 10.0}]), pd.DataFrame([{"no_conta_1d": "1", "sign": "positive", "avg": 10.0, "median": 10.0}]))),
            patch.object(br, "_enrich_with_reference_stats", side_effect=lambda result_df, *args, **kwargs: result_df.assign(avg=10.0, median=10.0)),
            patch.object(br, "_persist_model"),
            patch.object(br, "_save_outputs"),
            patch.object(br, "log_drift_event"),
            patch.object(br, "log_execution_event"),
        ):
            br.main()


class TestBenfordRegressionScoreOnly(unittest.TestCase):
    def test_persist_model_writes_score_only_keys_in_payload_and_meta(self):
        """Verifica que o treino persiste as chaves exigidas pelo score-only, mantendo threshold_1d/2d e sem threshold_degree."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _persist_minimal_model(Path(tmpdir))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(int(container["score_only_schema_version"]), 1)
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
        self.assertEqual(int(meta["score_only_schema_version"]), 1)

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
        """Verifica que main(score_only=True) chama score_pipeline e main() chama train_pipeline."""
        with patch.object(br, "score_pipeline") as score_mock, patch.object(br, "train_pipeline") as train_mock:
            br.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()
        with patch.object(br, "score_pipeline") as score_mock, patch.object(br, "train_pipeline") as train_mock:
            br.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()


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

    def _run(self, holdout_enabled: bool) -> tuple[list[tuple[str, int]], int, dict, pd.DataFrame, dict]:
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
            with (
                patch.object(br, "_load_panels", return_value=(train.copy(), test.copy(), score.copy())),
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
                br.train_pipeline()
            meta = json.loads((tmp / "benfordregression_meta.json").read_text(encoding="utf-8"))
            output = pd.read_parquet(tmp / "benfordregression.parquet")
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
        self.assertEqual(set(block["threshold_train_only"]), {"1d", "2d"})
        self.assertIsNotNone(block["anomaly_rate_test"])
        self.assertEqual(meta["threshold_test_calibrated_1d"], block["threshold_test_calibrated"]["1d"])
        self.assertEqual(mad_calls, 6)  # final (2) + auxiliar no painel_train (2) + auxiliar no painel_test (2)

    def test_disabled_has_no_extra_fit_and_records_disabled_block(self):
        fits_on, _, _, _, _ = self._run(holdout_enabled=True)
        fits_off, mad_calls, meta, _, _ = self._run(holdout_enabled=False)
        self.assertEqual(fits_off, fits_on)  # selecao fora da amostra independe da flag; nenhum ajuste extra
        self.assertEqual(mad_calls, 2)
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNone(meta["threshold_test_calibrated_1d"])
        self.assertIsNone(meta["threshold_stability_warning"])

    def test_score_is_identical_with_flag_on_or_off(self):
        _, _, meta_on, out_on, _ = self._run(holdout_enabled=True)
        _, _, meta_off, out_off, _ = self._run(holdout_enabled=False)
        self.assertEqual(meta_on["threshold_1d"], meta_off["threshold_1d"])
        self.assertEqual(meta_on["threshold_2d"], meta_off["threshold_2d"])
        self.assertEqual(meta_on["model_1d_selected"], meta_off["model_1d_selected"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on.reset_index(drop=True), out_off.reset_index(drop=True))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



