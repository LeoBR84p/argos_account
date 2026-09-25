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
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from models import _kdeadaptive as kde


def _training_meta() -> dict:
    """Metadados de treino sinteticos no formato de kde._collect_training_metadata."""
    return {
        "training_rows_total": 12000,
        "training_period_start": "2024-01-01",
        "training_period_end": "2025-12-31",
        "global_avg": 123.45,
        "global_median": 67.89,
        "reference_base_column": "mont_mi",
    }


def _calibration_info() -> dict:
    """Saida sintetica de kde._holdout_decision_thresholds (info)."""
    return {
        "threshold_source": "holdout_painel_test",
        "threshold_global_source": "loo_in_sample",
        "calibration_unit": kde.CALIBRATION_UNIT,
        "calibration_unit_keys": ["no_conta_5d", "area_depto", kde.UNIT_MONTH_COLUMN],
        "n_months": 3,
        "units_no_date_excluded": 0,
        "holdout_groups_with_model": 120,
        "holdout_groups_fallback": 0,
        "min_groups": 20,
        "threshold_loo": 1.0,
        "threshold_global_loo": 1.4,
    }


def _score_group_counts(**overrides) -> dict:
    counts = {
        "score_groups": 1,
        "score_groups_with_model": 1,
        "score_groups_fallback": 0,
        "score_groups_new_account": 0,
        "score_groups_small_history": 0,
        "score_groups_small": 0,
        "score_groups_no_valid_rows": 0,
        "atipico_groups": 1,
    }
    counts.update(overrides)
    return counts


def _persist_minimal_model(tmp: Path, threshold: float = 1.2) -> tuple[Path, Path]:
    """Persiste um artefato minimo via kde._persist_model em `tmp` e devolve (model_path, meta_path)."""
    model_path = tmp / "kdeadaptive.joblib"
    meta_path = tmp / "kdeadaptive_meta.json"
    with patch("models._kdeadaptive.MODEL_ARTIFACTS_DIR", tmp), patch("models._kdeadaptive.MODEL_PATH", model_path), patch("models._kdeadaptive.MODEL_META_PATH", meta_path):
        kde._persist_model(
            kde_models={"12345|ADM": {"n_train": 10}},
            global_kde={"n_train": 50},
            feature_names=kde.KDE_FEATURE_COLUMNS,
            threshold=threshold,
            threshold_global=1.4,
            thresholds_by_size={"enabled": False, "thresholds": {}, "cuts": {}},
            calibration_info=_calibration_info(),
            holdout_diagnostics=kde._holdout_diagnostics_block(enabled=True, threshold_train_only=1.3, threshold_test_calibrated=1.35, anomaly_rate_test=0.05, n_test=40),
            kde_models_trained=1,
            train_groups_fallback=0,
            n_train_distribution={"p25": 10.0, "p50": 20.0, "p75": 30.0, "max": 200.0},
            train_rows_total=12000,
            training_meta=_training_meta(),
        )
    return model_path, meta_path


class TestKDEAdaptive(unittest.TestCase):
    def test_load_columns_include_kde_features(self):
        """Verifica que _read_panel nao descarta features obrigatorias do KDE."""
        for col in kde.KDE_FEATURE_COLUMNS:
            self.assertIn(col, kde.LOAD_COLUMNS)

    def test_score_adaptive_kde_returns_finite_values(self):
        """Verifica estabilidade numerica do score adaptativo (sem nan/-inf) para entradas normais."""
        X_train = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]], dtype=np.float64)
        X_new = np.array([[0.1, 0.2], [0.8, 0.9]], dtype=np.float64)
        h_local = np.array([0.5, 0.6, 0.7], dtype=np.float64)
        log_density = kde._score_adaptive_kde(X_new, X_train, h_local)
        self.assertEqual(log_density.shape[0], 2)
        self.assertTrue(np.all(np.isfinite(log_density)))

    def test_fit_kde_account_handles_zero_variance_scale(self):
        """Verifica que variancia zero por feature usa scale=1.0 sem quebrar o fit, e retorna float32."""
        X = np.array(
            [
                [5.0, 10.0, 2.0],
                [5.0, 11.0, 2.0],
                [5.0, 12.0, 2.0],
            ],
            dtype=np.float64,
        )
        X_scaled, h_local, _, scaler_scale, h_global = kde._fit_kde_account(X, alpha=0.5, h_clip_min=0.1, h_clip_max=10.0)
        self.assertEqual(X_scaled.dtype, np.float32)
        self.assertEqual(h_local.dtype, np.float32)
        self.assertEqual(float(scaler_scale[0]), 1.0)
        self.assertEqual(float(scaler_scale[2]), 1.0)
        self.assertTrue(np.all(np.isfinite(h_local)))
        self.assertGreaterEqual(float(h_global), kde.KDEADAPTIVE_H_GLOBAL_MIN)
        self.assertGreaterEqual(float(np.min(h_local)), kde.KDEADAPTIVE_H_GLOBAL_MIN)

    def test_build_score_groups_new_account_uses_fallback_with_valid_score(self):
        """Verifica conta nova com fallback global e score valido (nao NaN)."""
        df = pd.DataFrame(
            {
                "no_conta_5d": ["99999", "99999"],
                "area_depto": ["NOVO", "NOVO"],
                "data_lancto": pd.to_datetime(["2025-10-01", "2025-10-02"]),
                "sign": ["positive", "positive"],
                "mont_mi_z": [0.1, 0.2],
                "log1p_var_median_3m": [0.3, 0.1],
                "dias_ultimo": [10.0, 11.0],
                "sin_data": [0.5, 0.6],
                "cos_data": [0.8, 0.7],
            }
        )
        global_kde = {
            "X_train_scaled": np.array([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float64),
            "h_local": np.array([0.5, 0.5], dtype=np.float64),
            "scaler_mean": np.zeros((5,), dtype=np.float64),
            "scaler_scale": np.ones((5,), dtype=np.float64),
            "n_train": 2,
            "h_global": 0.5,
        }
        out = kde._build_score_groups(df, kde_models={}, global_kde=global_kde, threshold=1.0, threshold_global=1.0)
        self.assertEqual(len(out), 1)
        self.assertTrue(bool(out.iloc[0]["is_new_account"]))
        self.assertTrue(bool(out.iloc[0]["is_fallback"]))
        self.assertFalse(np.isnan(float(out.iloc[0]["score_raw"])))
        self.assertFalse(np.isnan(float(out.iloc[0]["atipico_degree"])))

    def test_atipico_rule_from_degree(self):
        """Verifica criterio: atipico=1 quando atipico_degree>1.0."""
        df = pd.DataFrame(
            {
                "no_conta_5d": ["10000", "20000"],
                "area_depto": ["ADM", "FIN"],
                "data_lancto": pd.to_datetime(["2025-10-01", "2025-10-01"]),
                "sign": ["positive", "positive"],
                "mont_mi_z": [0.0, 2.0],
                "log1p_var_median_3m": [0.0, 2.0],
                "dias_ultimo": [0.0, 2.0],
                "sin_data": [0.0, 0.9],
                "cos_data": [1.0, -0.9],
            }
        )
        model_entry = {
            "X_train_scaled": np.array([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
            "h_local": np.array([0.2], dtype=np.float64),
            "scaler_mean": np.zeros((5,), dtype=np.float64),
            "scaler_scale": np.ones((5,), dtype=np.float64),
            "n_train": 1,
            "h_global": 0.2,
        }
        kde_models = {
            "10000|ADM": model_entry,
            "20000|FIN": model_entry,
        }
        out = kde._build_score_groups(df, kde_models=kde_models, global_kde=model_entry, threshold=0.3, threshold_global=0.3)
        self.assertEqual(len(out), 2)
        self.assertEqual(int(out.loc[out["no_conta_5d"] == "10000", "atipico"].iloc[0]), 0)
        self.assertEqual(int(out.loc[out["no_conta_5d"] == "20000", "atipico"].iloc[0]), 1)

    def test_group_score_propagation_merge_integrity(self):
        """Verifica propagacao por grupo e integridade de cardinalidade no merge."""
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

    def test_persist_model_records_required_meta_fields(self):
        """Verifica metadados obrigatorios incluindo estabilidade, postprocessing fixo e consistencia de contagens."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "kdeadaptive.joblib"
            meta_path = tmp / "kdeadaptive_meta.json"
            with patch("models._kdeadaptive.MODEL_ARTIFACTS_DIR", tmp), patch("models._kdeadaptive.MODEL_PATH", model_path), patch("models._kdeadaptive.MODEL_META_PATH", meta_path):
                kde._persist_model(
                    kde_models={"12345|ADM": {"n_train": 10}},
                    global_kde={"n_train": 50},
                    feature_names=kde.KDE_FEATURE_COLUMNS,
                    threshold=1.2,
                    threshold_global=1.4,
                    thresholds_by_size={
                        "enabled": True,
                        "basis": "n_rows_valid",
                        "band_max_rows": [5, 50, None],
                        "labels": ["<=5", "6-50", ">=51"],
                        "thresholds": {"<=5": 1.3, "6-50": 1.2, ">=51": 1.1},
                        "counts": {"<=5": 200, "6-50": 200, ">=51": 200},
                        "fallback": {"enabled": False, "reason": "single_band", "thresholds": {"all": 1.4}},
                    },
                    calibration_info=_calibration_info(),
                    holdout_diagnostics=kde._holdout_diagnostics_block(enabled=True, threshold_train_only=1.2, threshold_test_calibrated=1.35, anomaly_rate_test=0.05, n_test=40),
                    kde_models_trained=7,
                    train_groups_fallback=2,
                    n_train_distribution={"p25": 10.0, "p50": 20.0, "p75": 30.0, "max": 200.0},
                    train_rows_total=12000,
                    training_meta=_training_meta(),
                )
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
                self.assertEqual(meta["model_type"], "KDEAdaptive")
                self.assertTrue(bool(meta["threshold_stability_warning"]))  # |1.2 - 1.35| / 1.2 = 0.125
                self.assertAlmostEqual(float(meta["threshold_delta_rel"]), 0.125, places=9)
                self.assertAlmostEqual(float(meta["threshold_test_calibrated"]), 1.35, places=9)
                self.assertTrue(meta["holdout_diagnostics"]["enabled"])
                self.assertAlmostEqual(float(meta["holdout_diagnostics"]["anomaly_rate_test"]), 0.05, places=9)
                self.assertEqual(meta["freq_postprocessing"], "nao_aplicavel_kde_nao_usa_predicao_de_frequencias")
                self.assertEqual(int(meta["kde_models_trained"]), 7)
                self.assertEqual(int(meta["train_groups_fallback"]), 2)
                # contagens do score vao para o log de drift do score, nao para o meta do treino
                for key in ("score_groups", "score_groups_with_model", "score_groups_fallback", "score_groups_small",
                            "score_groups_new_account", "score_groups_small_history", "atipico_groups", "score_rows",
                            "score_rows_after_merge", "anomaly_rows", "anomaly_groups", "drift_stats_all", "drift_stats_anomalies"):
                    self.assertNotIn(key, meta)
                self.assertNotIn("score", meta["input_files"])
                self.assertIn("leave-one-out", meta["threshold_calibration"]["rule"])
                self.assertEqual(meta["threshold_source"], "holdout_painel_test")
                self.assertEqual(meta["threshold_global_source"], "loo_in_sample")
                self.assertEqual(meta["threshold_calibration"]["calibration_unit"], "grupo_mes")
                self.assertEqual(meta["calibration_unit"], "grupo_mes")
                self.assertNotIn("window_months", meta["threshold_calibration"])
                self.assertEqual(meta["scoring_granularity"], "por_conta_depto_mes")
                self.assertIn(kde.UNIT_NO_DATE, meta["no_date_policy"])
                self.assertIn("n_rows_valid", meta["size_buckets_basis"])
                self.assertIn("mont_mi_z", meta["amount_feature"])
                self.assertTrue(bool(meta["thresholds_by_size"]["enabled"]))
                self.assertEqual(meta["parameters"]["unit_rows_band_edges"], list(kde.UNIT_ROWS_BAND_EDGES))
                self.assertEqual(int(meta["parameters"]["unit_rows_band_min_units"]), kde.UNIT_ROWS_BAND_MIN_UNITS)
                self.assertEqual(float(meta["parameters"]["scale_floor_frac"]), float(kde.KDEADAPTIVE_SCALE_FLOOR_FRAC))
                self.assertIn("KDEADAPTIVE_SCALE_FLOOR_FRAC", meta["normalization"])
                self.assertEqual(int(meta["parameters"]["random_state"]), int(kde.KDEADAPTIVE_RANDOM_STATE))
                self.assertIn("score_chunk_size", meta["parameters"])
                self.assertIn("scale_epsilon", meta["parameters"])
                self.assertIn(str(float(kde.KDEADAPTIVE_ALPHA)), meta["bandwidth_strategy"])
                self.assertNotIn("n_kde_models_trained", meta)

    def test_score_panel_groups_returns_valid_arrays(self):
        """Verifica que _score_panel_groups retorna arrays coerentes por grupo sem materializar DataFrame."""
        df = pd.DataFrame(
            {
                "no_conta_5d": ["10000", "10000", "20000"],
                "area_depto": ["ADM", "ADM", "FIN"],
                "sign": ["positive", "negative", "positive"],
                "data_lancto": pd.to_datetime(["2025-10-01", "2025-10-02", "2025-10-03"]),
                "mont_mi_z": [0.1, 0.2, 0.3],
                "log1p_var_median_3m": [0.1, 0.2, 0.3],
                "dias_ultimo": [5.0, 6.0, 7.0],
                "sin_data": [0.3, 0.4, 0.5],
                "cos_data": [0.9, 0.8, 0.7],
            }
        )
        model_entry = {
            "X_train_scaled": np.array([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "h_local": np.array([0.5], dtype=np.float32),
            "scaler_mean": np.zeros(5, dtype=np.float64),
            "scaler_scale": np.ones(5, dtype=np.float64),
            "n_train": 1,
            "h_global": 0.5,
        }
        kde_models = {"10000|ADM": model_entry}
        scored = kde._score_panel_groups(df, kde_models=kde_models, global_kde=model_entry, n_jobs=1)
        scores, is_fallback, n_trains = scored["score_raw"], scored["is_fallback"], scored["n_train"]
        self.assertEqual(scores.shape[0], 2)
        self.assertEqual(is_fallback.shape[0], 2)
        self.assertEqual(n_trains.shape[0], 2)
        self.assertFalse(bool(is_fallback[0]))  # 10000|ADM esta em kde_models
        self.assertTrue(bool(is_fallback[1]))   # 20000|FIN usa fallback
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_compute_thresholds_by_size_from_arrays_matches_structure(self):
        """Faixas por n_rows_valid da unidade: tabela das unidades com modelo e, em "fallback", das em fallback."""
        rng = np.random.default_rng(42)
        n = 3000
        score_raw = rng.uniform(0.5, 5.0, size=n).astype(np.float64)
        is_fallback = np.zeros(n, dtype=bool)
        is_fallback[:600] = True
        n_rows_valid = rng.integers(1, 40, size=n).astype(np.int64)
        result = kde._compute_thresholds_by_size_from_arrays(score_raw, is_fallback, n_rows_valid, contamination=0.05)
        for table in (result, result["fallback"]):
            for key in ("enabled", "reason", "basis", "band_max_rows", "labels", "thresholds", "counts", "min_units_per_band"):
                self.assertIn(key, table)
            self.assertEqual(table["basis"], "n_rows_valid")
            self.assertIsNone(table["band_max_rows"][-1])
            self.assertEqual(list(table["thresholds"]), table["labels"])
            self.assertTrue(all(count >= kde.UNIT_ROWS_BAND_MIN_UNITS for count in table["counts"].values()))
            for v in table["thresholds"].values():
                self.assertTrue(np.isfinite(float(v)) and float(v) > 0.0)
        self.assertTrue(bool(result["enabled"]))
        self.assertEqual(sum(result["counts"].values()), n - 600)
        self.assertEqual(result["fallback"]["reason"], "quantile_by_unit_rows_band")
        self.assertEqual(sum(result["fallback"]["counts"].values()), 600)

    def test_sample_group_indices_respects_cap(self):
        """Verifica amostragem estratificada por mes/sinal com cap respeitado e indices ordenados."""
        idx = np.arange(12, dtype=np.int64)
        data_lancto = pd.Series(pd.to_datetime(["2025-01-01"] * 6 + ["2025-02-01"] * 6))
        sign = pd.Series(["positive", "negative"] * 6)
        months_code, sign_code = kde._stratum_codes(data_lancto, sign)
        out = kde._sample_group_indices_coded(idx, months_code, sign_code, cap=5, random_state=11)
        self.assertLessEqual(len(out), 5)
        self.assertTrue(np.all(np.diff(out) >= 0))
        self.assertTrue(set(out.tolist()).issubset(set(idx.tolist())))

    def test_train_kde_models_returns_models_and_fallback_stats(self):
        """Verifica treino por grupo com fallback para grupos abaixo do minimo e treino global valido."""
        train_full = pd.DataFrame(
            {
                "no_conta_5d": ["10000"] * 5 + ["20000"] * 2,
                "area_depto": ["ADM"] * 5 + ["FIN"] * 2,
                "data_lancto": pd.to_datetime(
                    [
                        "2025-01-01",
                        "2025-01-02",
                        "2025-01-03",
                        "2025-02-01",
                        "2025-02-02",
                        "2025-02-10",
                        "2025-02-11",
                    ]
                ),
                "sign": ["positive", "negative", "positive", "negative", "positive", "positive", "negative"],
                "mont_mi_z": [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 1.0],
                "log1p_var_median_3m": [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 1.0],
                "dias_ultimo": [1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 10.0],
                "sin_data": [0.0, 0.1, 0.2, 0.3, 0.4, 0.8, 0.9],
                "cos_data": [1.0, 0.9, 0.8, 0.7, 0.6, 0.2, 0.1],
            }
        )
        with (
            patch("models._kdeadaptive.KDEADAPTIVE_MIN_LANCAMENTOS", 3),
            patch("models._kdeadaptive.KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT", 4),
            patch("models._kdeadaptive.KDEADAPTIVE_GLOBAL_TRAIN_CAP", 6),
            patch("models._kdeadaptive.KDEADAPTIVE_RANDOM_STATE", 13),
        ):
            kde_models, global_kde, stats = kde._train_kde_models(train_full)

        self.assertEqual(len(kde_models), 1)
        self.assertIn("10000|ADM", kde_models)
        self.assertEqual(int(kde_models["10000|ADM"]["n_train"]), 4)  # cap
        self.assertEqual(int(kde_models["10000|ADM"]["n_obs"]), 5)  # linhas reais
        self.assertEqual(global_kde["train_groups_n_obs"], {"10000|ADM": 5, "20000|FIN": 2})
        self.assertEqual(int(stats["train_groups_fallback"]), 1)
        self.assertGreaterEqual(int(global_kde["n_train"]), 1)
        self.assertIn("p50", stats["n_train_distribution"])

    def test_resolve_feature_series_missing_column_raises(self):
        df = pd.DataFrame({"a": [1.0]})
        with self.assertRaises(KeyError):
            kde._resolve_feature_series(df, "mont_mi_z")

    def test_score_adaptive_kde_raises_on_dim_mismatch(self):
        X_new = np.zeros((2, 3), dtype=np.float64)
        X_train = np.zeros((2, 2), dtype=np.float64)
        with self.assertRaises(ValueError):
            kde._score_adaptive_kde(X_new, X_train, np.ones((2,), dtype=np.float64))

    def test_score_adaptive_kde_raises_on_h_local_mismatch(self):
        X_new = np.zeros((2, 2), dtype=np.float64)
        X_train = np.zeros((3, 2), dtype=np.float64)
        with self.assertRaises(ValueError):
            kde._score_adaptive_kde(X_new, X_train, np.ones((2,), dtype=np.float64))

    def test_band_lookup_disabled_uses_default_threshold(self):
        labels, thresholds = kde._band_lookup(np.array([1, 10]), None, 1.23)
        self.assertEqual(labels.tolist(), ["all", "all"])
        self.assertEqual(thresholds.tolist(), [1.23, 1.23])

    def test_band_lookup_invalid_value_falls_back(self):
        cfg = {"enabled": True, "band_max_rows": [5, None], "labels": ["<=5", ">=6"], "thresholds": {"<=5": "invalid", ">=6": 2.0}}
        labels, thresholds = kde._band_lookup(np.array([1, 5, 6, 900]), cfg, 1.23)
        self.assertEqual(labels.tolist(), ["<=5", "<=5", ">=6", ">=6"])
        self.assertEqual(thresholds.tolist(), [1.23, 1.23, 2.0, 2.0])

    def test_compute_thresholds_by_size_from_arrays_no_individual_groups(self):
        score_raw = np.array([1.0, 2.0], dtype=np.float64)
        is_fallback = np.array([True, True], dtype=bool)
        n_rows_valid = np.array([1, 3], dtype=np.int64)
        out = kde._compute_thresholds_by_size_from_arrays(score_raw, is_fallback, n_rows_valid, contamination=0.05)
        self.assertFalse(bool(out["enabled"]))
        self.assertEqual(out["reason"], "no_units")
        self.assertEqual(out["fallback"]["reason"], "single_band")

    def test_format_brl_series_all_invalid_returns_empty_strings(self):
        s = pd.Series([np.nan, np.inf, -np.inf])
        out = kde._format_brl_series(s)
        self.assertEqual(out.tolist(), ["", "", ""])


class TestKdeadaptiveMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._kdeadaptive.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                kde.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._kdeadaptive.TRAIN_PATH", fake_train):
                with patch("models._kdeadaptive.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        kde.main()

    def test_main_happy_path_with_mocked_pipeline(self):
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

        base_df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E1"],
                "no_doc": ["D1"],
                "tipo_doc": ["A"],
                "no_conta_5d": ["10000"],
                "area_depto": ["ADM"],
                "data_lancto": pd.to_datetime(["2025-01-01"]),
                "mont_mi": [10.0],
                "mont_mi_z": [0.1],
                "tipo_doc_hot": [0],
                "sin_data": [0.0],
                "cos_data": [1.0],
                "dias_ultimo": [1.0],
                "e_primeiro": [0],
                "log1p_var_median_3m": [0.1],
                "no_conta_1d": ["1"],
                "sign": ["positive"],
            }
        )
        group_scores = pd.DataFrame(
            [
                {
                    "no_conta_5d": "10000",
                    "area_depto": "ADM",
                    "mes_lancto": "2025-01",
                    "atipico": 1,
                    "atipico_degree": 1.2,
                    "is_new_account": False,
                    "is_small_group": False,
                    "is_fallback": False,
                    "score_raw": 1.2,
                }
            ]
        )

        with (
            patch.object(kde, "tqdm", _DummyTqdm),
            patch.object(kde, "_load_panels", return_value=(base_df.copy(), base_df.copy())),
            patch.object(kde, "_validate_required_columns"),
            patch.object(kde, "_prepare_reference_keys", side_effect=lambda x: x.copy()),
            patch.object(kde, "_train_kde_models", return_value=({}, {"n_train": 1}, {"kde_models_trained": 0, "train_groups_fallback": 0, "n_train_distribution": {"p25": 1.0, "p50": 1.0, "p75": 1.0, "max": 1.0}})),
            patch.object(kde, "_sampling_plan", return_value={}),
            patch.object(kde, "_loo_unit_arrays", return_value={"score_raw": np.array([1.0]), "is_fallback": np.zeros(1, dtype=bool), "n_obs": np.array([40]), "n_rows_valid": np.array([40])}),
            patch.object(kde, "_compute_holdout_calibration", return_value={"keys": [], "score_raw": np.empty(0), "is_fallback": np.empty(0, dtype=bool), "n_obs": np.empty(0, dtype=np.int64), "n_rows_valid": np.empty(0, dtype=np.int64), "holdout": kde._holdout_diagnostics_block(enabled=False)}),
            patch.object(kde, "_report_problem"),
            patch.object(kde, "_build_score_groups", return_value=group_scores),
            patch.object(kde, "_load_iqr_dictionary", return_value=(pd.DataFrame([{"no_conta_5d": "10000", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 10.0}]), pd.DataFrame([{"no_conta_1d": "1", "sign": "positive", "avg": 10.0, "median": 10.0}]))),
            patch.object(kde, "_build_global_reference_stats", return_value=(10.0, 10.0)),
            patch.object(kde, "_enrich_with_reference_stats", side_effect=lambda result_df, *args, **kwargs: result_df.assign(avg=10.0, median=10.0)),
            patch.object(kde, "_compute_degree_stats", return_value={"count": 1.0, "mean": 1.2, "std": 0.0, "p50": 1.2, "p90": 1.2, "p95": 1.2, "p99": 1.2, "max": 1.2}),
            patch.object(kde, "_persist_model"),
            patch.object(kde, "_save_outputs"),
            patch.object(kde, "log_drift_event"),
            patch.object(kde, "log_execution_event"),
            patch.object(kde, "score_pipeline") as score_mock,
        ):
            kde.main()
        score_mock.assert_called_once_with()


class TestKdeadaptiveScoreOnly(unittest.TestCase):
    def test_persist_model_writes_score_only_keys_in_payload_and_meta(self):
        """Verifica que o treino persiste as chaves exigidas pelo score-only no payload e no meta."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _persist_minimal_model(Path(tmpdir), threshold=1.2)
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(int(container["score_only_schema_version"]), kde.SCORE_ONLY_SCHEMA_VERSION)
            self.assertAlmostEqual(float(container["global_avg"]), 123.45)
            self.assertAlmostEqual(float(container["global_median"]), 67.89)
            self.assertEqual(container["reference_base_column"], "mont_mi")
            self.assertAlmostEqual(float(container["threshold_degree"]), 1.2)
            self.assertAlmostEqual(float(container["threshold"]), 1.2)
            self.assertAlmostEqual(float(container["threshold_global"]), 1.4)
            self.assertIn("thresholds_by_size", container)
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-12-31"})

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
                patch("models._kdeadaptive.MODEL_PATH", model_path),
                patch("models._kdeadaptive.MODEL_META_PATH", meta_path),
                patch("models._kdeadaptive.DICT_IQR_PATH", dict_iqr_path),
                patch("models._kdeadaptive.SCORE_PATH", score_path),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    kde.score_pipeline()
            self.assertIn("score_only_schema_version", str(ctx.exception))
            self.assertIn("Reexecute o treino", str(ctx.exception))
            self.assertEqual(model_path.read_bytes(), model_bytes_before)

    def test_score_pipeline_rejects_previous_schema_version(self):
        """Artefatos das versoes 1 a 3 (3: sem piso de escala nem faixas por n_rows_valid da unidade) exigem retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_minimal_model(tmp)
            dict_iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            dict_iqr_path.touch()
            score_path.touch()
            self.assertEqual(kde.SCORE_ONLY_SCHEMA_VERSION, 4)
            for old_version in (1, 2, 3):
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["score_only_schema_version"] = old_version
                meta_path.write_text(json.dumps(meta), encoding="utf-8")
                with (
                    patch("models._kdeadaptive.MODEL_PATH", model_path),
                    patch("models._kdeadaptive.MODEL_META_PATH", meta_path),
                    patch("models._kdeadaptive.DICT_IQR_PATH", dict_iqr_path),
                    patch("models._kdeadaptive.SCORE_PATH", score_path),
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        kde.score_pipeline()
                self.assertIn("Reexecute o treino", str(ctx.exception))

    def test_score_pipeline_raises_file_not_found_when_artifact_missing(self):
        with patch("models._kdeadaptive.MODEL_PATH", Path("/nonexistent/kdeadaptive.joblib")):
            with self.assertRaises(FileNotFoundError):
                kde.score_pipeline()

    def test_main_dispatches_to_score_pipeline_or_train_pipeline(self):
        """main(): treino e depois score; score_only so score; train_only so treino; ambos juntos e erro."""
        calls: list[str] = []
        with (
            patch.object(kde, "train_pipeline", side_effect=lambda: calls.append("train")),
            patch.object(kde, "score_pipeline", side_effect=lambda: calls.append("score")),
            patch.object(kde, "recalibrate_pipeline", side_effect=lambda: calls.append("recalibrate")),
        ):
            kde.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            kde.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            kde.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                kde.main(score_only=True, train_only=True)
            calls.clear()
            kde.main(recalibrate=True)
            self.assertEqual(calls, ["recalibrate"])
            for flags in ({"score_only": True}, {"train_only": True}):
                with self.assertRaises(ValueError):
                    kde.main(recalibrate=True, **flags)


# ---------------------------------------------------------------------------
# Implementacoes anteriores (pre-vetorizacao), copiadas como referencia de equivalencia.
# ---------------------------------------------------------------------------
def _legacy_sample_group_indices(indices, data_lancto_series, sign_series, cap, random_state):
    idx = np.asarray(indices, dtype=np.int64)
    if cap <= 0 or idx.size <= int(cap):
        return idx.copy()
    rng = np.random.default_rng(int(random_state))
    data_lancto_arr = pd.to_datetime(data_lancto_series, errors="coerce").to_numpy(copy=False)
    sign_arr = sign_series.fillna("unknown").astype(str).to_numpy(copy=False)
    dates_sub = data_lancto_arr[idx]
    months = dates_sub.astype("datetime64[M]")
    months_code = months.astype(np.int64, copy=False)
    sign_code = np.where(sign_arr[idx] == "positive", 1, 0).astype(np.int64, copy=False)
    with np.errstate(over="ignore"):
        stratum_code = (months_code * 3) + sign_code
    _, inverse, counts = np.unique(stratum_code, return_inverse=True, return_counts=True)
    total_rows = int(idx.size)
    quota_float = counts.astype(np.float64) * (float(cap) / float(total_rows))
    quota = np.floor(quota_float).astype(np.int64)
    quota = np.minimum(quota, counts)
    allocated = int(quota.sum())
    remainder = max(int(cap) - allocated, 0)
    if remainder > 0:
        frac = quota_float - np.floor(quota_float)
        order = np.lexsort((-counts, -frac))
        for i in order:
            if remainder <= 0:
                break
            if quota[i] < counts[i]:
                quota[i] += 1
                remainder -= 1
    parts = []
    for stratum_i in range(len(counts)):
        n_take = int(quota[stratum_i])
        if n_take <= 0:
            continue
        members = idx[inverse == stratum_i]
        if n_take >= members.size:
            parts.append(members)
        else:
            pick = rng.choice(members.size, size=n_take, replace=False)
            parts.append(members[pick])
    if not parts:
        return np.empty((0,), dtype=np.int64)
    selected = np.concatenate(parts).astype(np.int64, copy=False)
    if selected.size > int(cap):
        pick = rng.choice(selected.size, size=int(cap), replace=False)
        selected = selected[pick]
    selected.sort(kind="stable")
    return selected


def _legacy_train_kde_models(train_full):
    kde_models = {}
    n_train_values = []
    train_groups_fallback = 0
    work = train_full.reset_index(drop=True)
    X_all_raw, valid_all = kde._extract_kde_features(work, kde.KDE_FEATURE_COLUMNS)
    for (no_conta_5d, area_depto), grp in work.groupby(["no_conta_5d", "area_depto"], sort=False):
        grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
        grp_valid_idx = grp_idx[valid_all[grp_idx]]
        if grp_valid_idx.size < int(kde.KDEADAPTIVE_MIN_LANCAMENTOS):
            train_groups_fallback += 1
            continue
        sampled_idx = _legacy_sample_group_indices(
            grp_valid_idx,
            data_lancto_series=work["data_lancto"],
            sign_series=work["sign"],
            cap=int(kde.KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT),
            random_state=int(kde.KDEADAPTIVE_RANDOM_STATE),
        )
        X_sample = X_all_raw[sampled_idx, :]
        X_scaled, h_local, scaler_mean, scaler_scale, h_global = kde._fit_kde_account(
            X_sample,
            alpha=float(kde.KDEADAPTIVE_ALPHA),
            h_clip_min=float(kde.KDEADAPTIVE_H_CLIP_MIN),
            h_clip_max=float(kde.KDEADAPTIVE_H_CLIP_MAX),
        )
        kde_models[f"{str(no_conta_5d)}|{str(area_depto)}"] = {
            "X_train_scaled": X_scaled,
            "h_local": h_local,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "n_train": int(X_sample.shape[0]),
            "h_global": float(h_global),
        }
        n_train_values.append(int(X_sample.shape[0]))
    X_raw, valid_mask = kde._extract_kde_features(train_full, kde.KDE_FEATURE_COLUMNS)
    valid_idx = np.flatnonzero(valid_mask).astype(np.int64, copy=False)
    sampled_idx = _legacy_sample_group_indices(
        valid_idx,
        data_lancto_series=train_full["data_lancto"],
        sign_series=train_full["sign"],
        cap=int(kde.KDEADAPTIVE_GLOBAL_TRAIN_CAP),
        random_state=int(kde.KDEADAPTIVE_RANDOM_STATE),
    )
    X_sample = X_raw[sampled_idx, :]
    X_scaled, h_local, scaler_mean, scaler_scale, h_global = kde._fit_kde_account(
        X_sample,
        alpha=float(kde.KDEADAPTIVE_ALPHA),
        h_clip_min=float(kde.KDEADAPTIVE_H_CLIP_MIN),
        h_clip_max=float(kde.KDEADAPTIVE_H_CLIP_MAX),
    )
    global_kde = {
        "X_train_scaled": X_scaled,
        "h_local": h_local,
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "n_train": int(X_sample.shape[0]),
        "h_global": float(h_global),
    }
    stats = {
        "kde_models_trained": int(len(kde_models)),
        "train_groups_fallback": int(train_groups_fallback),
        "n_train_distribution": kde._compute_n_train_distribution(np.asarray(n_train_values, dtype=np.float64)),
    }
    return kde_models, global_kde, stats


def _legacy_stream_group_scores(df, *, kde_models, global_kde):
    score_raw_list, is_fallback_list, n_train_list = [], [], []
    work = df.reset_index(drop=True)
    X_all_raw, valid_all = kde._extract_kde_features(work, kde.KDE_FEATURE_COLUMNS)
    work["_mes"] = pd.to_datetime(work["data_lancto"]).dt.to_period("M")
    for (no_conta_5d, area_depto, _mes), grp in work.groupby(["no_conta_5d", "area_depto", "_mes"], sort=False, dropna=False):
        grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
        X_grp_raw = X_all_raw[grp_idx, :]
        grp_valid_mask = valid_all[grp_idx]
        X_score = X_grp_raw[grp_valid_mask, :] if np.any(grp_valid_mask) else X_grp_raw
        key = f"{str(no_conta_5d)}|{str(area_depto)}"
        is_fallback = key not in kde_models
        kde_entry = kde_models.get(key, global_kde)
        n_train = int(kde_entry.get("n_train", 0)) if isinstance(kde_entry, dict) else 0
        score_raw_list.append(float(kde._score_group(X_score, kde_entry)))
        is_fallback_list.append(bool(is_fallback))
        n_train_list.append(int(n_train))
    return np.array(score_raw_list, dtype=np.float64), np.array(is_fallback_list, dtype=bool), np.array(n_train_list, dtype=np.int64)


def _legacy_build_score_groups(df, *, kde_models, global_kde, threshold, threshold_global, thresholds_by_size=None):
    """Laco por unidade (grupo, mes-calendario) de referencia; faixas por n_rows_valid da unidade como no modulo."""
    rows = []
    work = df.reset_index(drop=True)
    X_all_raw, valid_all = kde._extract_kde_features(work, kde.KDE_FEATURE_COLUMNS)
    work["_mes"] = pd.to_datetime(work["data_lancto"]).dt.to_period("M")
    for (no_conta_5d, area_depto, mes), grp in work.groupby(["no_conta_5d", "area_depto", "_mes"], sort=False, dropna=False):
        grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
        X_grp_raw = X_all_raw[grp_idx, :]
        grp_valid_mask = valid_all[grp_idx]
        X_score = X_grp_raw[grp_valid_mask, :] if np.any(grp_valid_mask) else X_grp_raw
        key = f"{str(no_conta_5d)}|{str(area_depto)}"
        is_new_account = bool(key not in kde_models)
        is_fallback = is_new_account
        kde_entry = kde_models.get(key, global_kde)
        n_train = int(kde_entry.get("n_train", 0)) if isinstance(kde_entry, dict) else 0
        n_rows_valid = np.array([int(grp_valid_mask.sum())])
        raw_score = kde._score_group(X_score, kde_entry)
        if is_fallback:
            fallback_table = (thresholds_by_size or {}).get("fallback")
            size_bucket, threshold_used = kde._band_lookup(n_rows_valid, fallback_table, threshold_global)
        else:
            size_bucket, threshold_used = kde._band_lookup(n_rows_valid, thresholds_by_size, threshold)
        size_bucket, threshold_used = size_bucket[0], float(threshold_used[0])
        atipico_degree = float(raw_score / max(threshold_used, 1e-12))
        rows.append(
            {
                "no_conta_5d": str(no_conta_5d),
                "area_depto": str(area_depto),
                "mes_lancto": kde.UNIT_NO_DATE if pd.isna(mes) else str(mes),
                "atipico": int(atipico_degree > 1.0),
                "atipico_degree": atipico_degree,
                "score_raw": float(raw_score),
                "n_train": int(n_train),
                "size_bucket": str(size_bucket),
                "threshold_used": float(threshold_used),
                "is_fallback": bool(is_fallback),
                "is_new_account": bool(is_new_account),
            }
        )
    return pd.DataFrame(rows)


def _synthetic_panel(n_rows: int = 600, seed: int = 7, with_nat: bool = True) -> pd.DataFrame:
    """Painel sintetico ja no formato pos-_prepare_reference_keys (todas as linhas com features finitas)."""
    rng = np.random.default_rng(seed)
    contas = rng.choice(["10000", "20000", "30000", "40000", "50000", "60000", "70000", "80000"], size=n_rows)
    areas = rng.choice(["ADM", "FIN"], size=n_rows)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, size=n_rows), unit="D")
    df = pd.DataFrame(
        {
            "no_conta_5d": contas,
            "area_depto": areas,
            "data_lancto": dates,
            "mont_mi": rng.normal(100.0, 50.0, size=n_rows),
            "mont_mi_z": rng.normal(0.0, 1.0, size=n_rows),
            "log1p_var_median_3m": np.abs(rng.normal(0.0, 0.5, size=n_rows)),
            "dias_ultimo": rng.integers(0, 60, size=n_rows).astype(np.float64),
            "sin_data": rng.uniform(-1.0, 1.0, size=n_rows),
            "cos_data": rng.uniform(-1.0, 1.0, size=n_rows),
        }
    )
    if with_nat:
        df.loc[df.index[:25], "data_lancto"] = pd.NaT
    df["sign"] = np.where(df["mont_mi"] >= 0, "positive", "negative")
    return df


def _assert_kde_entries_equal(test: unittest.TestCase, left: dict, right: dict) -> None:
    """Compara as chaves do KDE de referencia (o modulo acrescenta n_obs e, no global, train_groups_n_obs)."""
    test.assertTrue(set(right.keys()).issubset(set(left.keys())))
    for key in ["X_train_scaled", "h_local", "scaler_mean", "scaler_scale"]:
        np.testing.assert_array_equal(np.asarray(left[key]), np.asarray(right[key]))
    test.assertEqual(int(left["n_train"]), int(right["n_train"]))
    test.assertEqual(float(left["h_global"]), float(right["h_global"]))


class TestKdeadaptiveVectorizedEquivalence(unittest.TestCase):
    """Vetorizacoes/paralelismo devem reproduzir exatamente a implementacao anterior."""

    def _train_patches(self):
        return (
            patch("models._kdeadaptive.KDEADAPTIVE_MIN_LANCAMENTOS", 10),
            patch("models._kdeadaptive.KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT", 20),
            patch("models._kdeadaptive.KDEADAPTIVE_GLOBAL_TRAIN_CAP", 60),
            patch("models._kdeadaptive.KDEADAPTIVE_RANDOM_STATE", 13),
        )

    def test_sample_group_indices_matches_legacy_including_nat(self):
        df = _synthetic_panel(n_rows=400, seed=3, with_nat=True)
        idx_all = np.arange(len(df), dtype=np.int64)
        months_code, sign_code = kde._stratum_codes(df["data_lancto"], df["sign"])
        for cap, rs in [(50, 1), (123, 7), (399, 11), (7, 0)]:
            expected = _legacy_sample_group_indices(idx_all, df["data_lancto"], df["sign"], cap, rs)
            got_coded = kde._sample_group_indices_coded(idx_all, months_code, sign_code, cap=cap, random_state=rs)
            np.testing.assert_array_equal(got_coded, expected)
            self.assertEqual(len(expected), min(cap, len(idx_all)))
        # subconjunto contendo linhas NaT e cap menor que o subconjunto
        subset = np.concatenate([idx_all[:25], idx_all[100:180]])
        expected = _legacy_sample_group_indices(subset, df["data_lancto"], df["sign"], 30, 5)
        np.testing.assert_array_equal(kde._sample_group_indices_coded(subset, months_code, sign_code, cap=30, random_state=5), expected)

    def test_stratum_codes_mark_nat_as_unknown(self):
        df = _synthetic_panel(n_rows=50, seed=1, with_nat=True)
        months_code, sign_code = kde._stratum_codes(df["data_lancto"], df["sign"])
        self.assertTrue(np.all(months_code[:25] == kde._STRATUM_UNKNOWN_MONTH))
        self.assertTrue(np.all(months_code[25:] != kde._STRATUM_UNKNOWN_MONTH))
        self.assertEqual(set(np.unique(sign_code).tolist()) - {0, 1}, set())

    def test_train_kde_models_matches_legacy(self):
        train_full = _synthetic_panel(n_rows=700, seed=21, with_nat=True)
        with self._train_patches()[0], self._train_patches()[1], self._train_patches()[2], self._train_patches()[3]:
            kde_models, global_kde, stats = kde._train_kde_models(train_full)
            legacy_models, legacy_global, legacy_stats = _legacy_train_kde_models(train_full)
        self.assertEqual(set(kde_models.keys()), set(legacy_models.keys()))
        for key in legacy_models:
            _assert_kde_entries_equal(self, kde_models[key], legacy_models[key])
        _assert_kde_entries_equal(self, global_kde, legacy_global)
        self.assertEqual(stats, legacy_stats)

    def test_build_score_groups_and_stream_scores_match_legacy(self):
        train_full = _synthetic_panel(n_rows=700, seed=21, with_nat=False)
        with self._train_patches()[0], self._train_patches()[1], self._train_patches()[2], self._train_patches()[3]:
            kde_models, global_kde, _ = kde._train_kde_models(train_full)
        # remove alguns modelos para forcar fallback global em parte dos grupos
        for key in list(kde_models.keys())[:3]:
            kde_models.pop(key)
        score_df = _synthetic_panel(n_rows=500, seed=99, with_nat=False)
        score_df.loc[score_df.index[:40], "no_conta_5d"] = "99999"  # conta nova -> fallback

        scored = kde._score_panel_groups(score_df, kde_models=kde_models, global_kde=global_kde, n_jobs=1)
        scores, is_fallback, n_train = scored["score_raw"], scored["is_fallback"], scored["n_train"]
        l_scores, l_is_fallback, l_n_train = _legacy_stream_group_scores(score_df, kde_models=kde_models, global_kde=global_kde)
        np.testing.assert_allclose(scores, l_scores, rtol=1e-9, atol=1e-12)
        np.testing.assert_array_equal(is_fallback, l_is_fallback)
        np.testing.assert_array_equal(n_train, l_n_train)

        with patch.object(kde, "UNIT_ROWS_BAND_MIN_UNITS", 4):
            thresholds_by_size = kde._compute_thresholds_by_size_from_arrays(scores, is_fallback, scored["n_rows_valid"], contamination=0.1)
        self.assertTrue(bool(thresholds_by_size["enabled"]))
        got = kde._build_score_groups(
            score_df, kde_models=kde_models, global_kde=global_kde, threshold=1.5, threshold_global=1.7, thresholds_by_size=thresholds_by_size, n_jobs=1
        )
        expected = _legacy_build_score_groups(
            score_df, kde_models=kde_models, global_kde=global_kde, threshold=1.5, threshold_global=1.7, thresholds_by_size=thresholds_by_size
        )
        self.assertEqual(
            got[["no_conta_5d", "area_depto", "mes_lancto"]].values.tolist(), expected[["no_conta_5d", "area_depto", "mes_lancto"]].values.tolist()
        )
        for col in ["score_raw", "atipico_degree", "threshold_used"]:
            np.testing.assert_allclose(got[col].to_numpy(dtype=np.float64), expected[col].to_numpy(dtype=np.float64), rtol=1e-9, atol=1e-12)
        for col in ["atipico", "n_train", "size_bucket", "is_fallback"]:
            self.assertEqual(got[col].tolist(), expected[col].tolist())
        # is_new_account = conta ausente do treino (nao "grupo sem modelo"): so a conta 99999 e nova;
        # os grupos cujos modelos foram removidos continuam com conta conhecida e historico >= minimo.
        self.assertEqual(sorted(got.loc[got["is_new_account"], "no_conta_5d"].unique().tolist()), ["99999"])
        self.assertFalse(bool(got["is_small_group"].any()))
        self.assertTrue(bool(got["is_fallback"].any()) and not bool(got["is_fallback"].all()))
        self.assertEqual(got["n_rows_group"].sum(), len(score_df))
        self.assertEqual(got["n_rows_valid"].tolist(), got["n_rows_group"].tolist())

    def test_score_panel_groups_parallel_matches_sequential(self):
        train_full = _synthetic_panel(n_rows=700, seed=21, with_nat=False)
        with self._train_patches()[0], self._train_patches()[1], self._train_patches()[2], self._train_patches()[3]:
            kde_models, global_kde, _ = kde._train_kde_models(train_full)
        self.assertGreaterEqual(len(kde_models), 6)
        score_df = _synthetic_panel(n_rows=400, seed=5, with_nat=False)
        with patch("models._kdeadaptive.KDEADAPTIVE_PARALLEL_BATCH_GROUPS", 2):
            sequential = kde._score_panel_groups(score_df, kde_models=kde_models, global_kde=global_kde, n_jobs=1)
            parallel = kde._score_panel_groups(score_df, kde_models=kde_models, global_kde=global_kde, n_jobs=2)
        for key in sequential:
            np.testing.assert_array_equal(sequential[key], parallel[key])

    def test_group_without_valid_rows_is_fallback_and_not_scored(self):
        train_full = _synthetic_panel(n_rows=300, seed=2, with_nat=False)
        with self._train_patches()[0], self._train_patches()[1], self._train_patches()[2], self._train_patches()[3]:
            kde_models, global_kde, _ = kde._train_kde_models(train_full)
        score_df = _synthetic_panel(n_rows=120, seed=8, with_nat=False)
        target_key = next(iter(kde_models.keys()))
        conta, area = target_key.split("|")
        mask = (score_df["no_conta_5d"] == conta) & (score_df["area_depto"] == area)
        self.assertGreater(int(mask.sum()), 0)
        score_df.loc[mask, "mont_mi_z"] = np.nan
        out = kde._build_score_groups(score_df, kde_models=kde_models, global_kde=global_kde, threshold=1.0, threshold_global=1.0, n_jobs=1)
        target = out.loc[(out["no_conta_5d"] == conta) & (out["area_depto"] == area)]
        # uma unidade (grupo, mes) por mes com linhas do grupo, todas sem linha valida
        self.assertEqual(len(target), int(score_df.loc[mask, "data_lancto"].dt.to_period("M").nunique()))
        self.assertTrue(target["is_fallback"].astype(bool).all())
        self.assertFalse(target["is_new_account"].astype(bool).any())
        self.assertTrue(np.all(np.isnan(target["score_raw"].to_numpy(dtype=np.float64))))
        self.assertTrue((target["atipico"] == 0).all())
        self.assertTrue((target["n_rows_valid"] == 0).all())
        self.assertEqual(int(target["n_rows_group"].sum()), int(mask.sum()))
        small, no_valid = kde._count_small_groups(out)
        self.assertEqual(no_valid, len(target))
        self.assertGreaterEqual(small, 1)
        others = out.loc[~((out["no_conta_5d"] == conta) & (out["area_depto"] == area))]
        self.assertTrue(np.all(np.isfinite(others["score_raw"].to_numpy(dtype=np.float64))))

    def test_count_small_groups_without_columns_returns_zero(self):
        self.assertEqual(kde._count_small_groups(pd.DataFrame({"atipico": [1]})), (0, 0))

    def test_persist_model_rejects_non_finite_threshold(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                _persist_minimal_model(Path(tmpdir), threshold=float("nan"))


def _holdout_panel(n: int, start: str, end: str, seed: int, shift_account: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, size=n), unit="s").normalize()
    conta = rng.choice(["10000", "20000", "30000"], size=n)
    mont_z = rng.normal(0.0, 1.0, size=n)
    if shift_account is not None:
        mont_z = np.where(conta == shift_account, mont_z + 6.0, mont_z)
    return pd.DataFrame(
        {
            "id": [f"{seed}-{i}" for i in range(n)],
            "emp": ["E1"] * n,
            "no_doc": [f"D{i}" for i in range(n)],
            "tipo_doc": ["AA"] * n,
            "no_conta_5d": conta,
            "area_depto": rng.choice(["ADM", "FIN"], size=n),
            "data_lancto": dates,
            "mont_mi": 100.0 + 30.0 * mont_z,
            "mont_mi_z": mont_z,
            "log1p_var_median_3m": rng.normal(0.0, 0.2, size=n),
            "dias_ultimo": rng.integers(1, 30, size=n).astype(float),
            "sin_data": np.sin(dates.dayofyear.to_numpy() * 2.0 * np.pi / 365.0),
            "cos_data": np.cos(dates.dayofyear.to_numpy() * 2.0 * np.pi / 365.0),
        }
    )


class TestKdeadaptiveHoldoutDiagnostics(unittest.TestCase):
    """Diagnostico fora da amostra: KDEs auxiliares so no painel_train, finais em train+test, score independente da flag."""

    def _run(self, holdout_enabled: bool, train_only: bool = False) -> tuple[list[int], dict, pd.DataFrame | None]:
        """main() real (treino + score); com train_only so o treino, sem painel_score (SCORE_PATH inexistente)."""
        train = _holdout_panel(420, "2025-01-01", "2025-09-30", seed=1)
        test = _holdout_panel(150, "2025-10-01", "2025-12-31", seed=2)
        score = _holdout_panel(150, "2026-01-01", "2026-03-31", seed=3, shift_account="30000")
        fit_rows: list[int] = []
        real_train = kde._train_kde_models

        def _spy_train(df, plan=None):
            fit_rows.append(int(len(df)))
            return real_train(df, plan=plan)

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
                patch.object(kde, "_load_panels", return_value=(train.copy(), test.copy())),
                patch.object(kde, "SCORE_PATH", tmp / ("ausente.parquet" if train_only else "painel_score.parquet")),
                patch.object(kde, "_train_kde_models", side_effect=_spy_train),
                patch.object(kde, "HOLDOUT_DIAGNOSTICS", holdout_enabled),
                patch.object(kde, "DICT_IQR_PATH", iqr_path),
                patch.object(kde, "MODEL_ARTIFACTS_DIR", tmp),
                patch.object(kde, "MODEL_PATH", tmp / "kdeadaptive.joblib"),
                patch.object(kde, "MODEL_META_PATH", tmp / "kdeadaptive_meta.json"),
                patch.object(kde, "OUTPUT_DIR", tmp),
                patch.object(kde, "OUTPUT_CSV_PATH", tmp / "kdeadaptive.csv"),
                patch.object(kde, "OUTPUT_PARQUET_PATH", tmp / "kdeadaptive.parquet"),
                patch.object(kde, "get_general_logger"),
                patch.object(kde, "get_drift_logger"),
                patch.object(kde, "log_execution_event"),
                patch.object(kde, "log_drift_event"),
            ):
                kde.main(train_only=train_only)
            meta = json.loads((tmp / "kdeadaptive_meta.json").read_text(encoding="utf-8"))
            output = None if train_only else pd.read_parquet(tmp / "kdeadaptive.parquet")
        return fit_rows, meta, output

    def test_auxiliary_fit_uses_only_train_rows_and_final_uses_train_plus_test(self):
        fit_rows, meta, _ = self._run(holdout_enabled=True)
        self.assertEqual(fit_rows, [420, 570])  # auxiliar (so painel_train) e final (train+test)
        block = meta["holdout_diagnostics"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["n_test"], 18)  # unidades (conta, depto, mes) do painel_test: 6 grupos x 3 meses
        # 18 unidades < KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS: decisao cai no leave-one-out, registrado no meta
        self.assertEqual(meta["threshold_source"], "loo_in_sample")
        self.assertEqual(meta["threshold"], meta["threshold_calibration"]["threshold_loo"])
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
            self.assertIsNotNone(block[key])
        self.assertEqual(meta["threshold_test_calibrated"], block["threshold_test_calibrated"])

    def test_disabled_still_fits_auxiliary_for_calibration_and_records_disabled_block(self):
        fit_rows, meta, _ = self._run(holdout_enabled=False)
        self.assertEqual(fit_rows, [420, 570])  # o auxiliar calibra a decisao: ajustado mesmo com a flag False
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNone(meta["holdout_diagnostics"]["anomaly_rate_test"])
        self.assertIsNone(meta["threshold_test_calibrated"])

    def test_train_only_does_not_read_score_panel(self):
        """--train-only: treina sem painel_score, nao grava saida e o meta nao guarda nada do score."""
        fit_rows, meta, output = self._run(holdout_enabled=False, train_only=True)
        self.assertIsNone(output)
        self.assertEqual(fit_rows, [420, 570])
        self.assertNotIn("score", meta["input_files"])
        for key in ("score_rows", "anomaly_rows", "score_groups", "drift_stats_all"):
            self.assertNotIn(key, meta)

    def test_sampling_plan_computed_once_per_fitted_panel(self):
        """Item 27: um _sampling_plan para o auxiliar (ajuste + leave-one-out) e um para o final (antes: quatro)."""
        real_plan = kde._sampling_plan
        sizes: list[int] = []

        def _spy_plan(work):
            sizes.append(int(len(work)))
            return real_plan(work)

        with patch.object(kde, "_sampling_plan", side_effect=_spy_plan):
            fit_rows, _, _ = self._run(holdout_enabled=True, train_only=True)
        self.assertEqual(fit_rows, [420, 570])
        self.assertEqual(sizes, [420, 570])

    def test_score_is_identical_with_flag_on_or_off(self):
        _, meta_on, out_on = self._run(holdout_enabled=True)
        _, meta_off, out_off = self._run(holdout_enabled=False)
        self.assertEqual(meta_on["threshold"], meta_off["threshold"])
        self.assertEqual(meta_on["threshold_global"], meta_off["threshold_global"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on.reset_index(drop=True), out_off.reset_index(drop=True))


def _groups_panel(n_groups: int, rows: tuple[int, int], seed: int) -> pd.DataFrame:
    """Mesmo processo gerador do experimento da auditoria (audit_group_nn/e1_kde_insample.py)."""
    r = np.random.default_rng(seed)
    parts = []
    for g in range(n_groups):
        n = int(r.integers(*rows))
        parts.append(
            pd.DataFrame(
                {
                    "no_conta_5d": f"{10000 + g}",
                    "area_depto": "ADM",
                    "data_lancto": pd.Timestamp("2025-01-01") + pd.to_timedelta(r.integers(0, 365, n), unit="D"),
                    "mont_mi": r.normal(100, 10, n),
                    "mont_mi_z": r.normal((g % 7) * 0.3, 1, n),
                    "log1p_var_median_3m": np.abs(r.normal(0, 0.5, n)),
                    "dias_ultimo": r.poisson(5, n).astype(float),
                    "sin_data": r.uniform(-1, 1, n),
                    "cos_data": r.uniform(-1, 1, n),
                }
            )
        )
    df = pd.concat(parts, ignore_index=True)
    df["sign"] = "positive"
    return df


class TestKdeadaptiveLeaveOneOut(unittest.TestCase):
    """Threshold sem auto-inclusao: densidade leave-one-out para as linhas que sao kernels do proprio KDE."""

    def test_loo_density_matches_bruteforce_refit_without_the_point(self):
        """Cada kernel i: soma sem o proprio kernel, normalizacao n-1 e bandas locais refeitas sem i (piloto sem i)."""
        from sklearn.neighbors import KernelDensity

        rng = np.random.default_rng(3)
        X = rng.normal(size=(25, 3))
        entry = kde._kde_entry(X, n_obs=25)
        Xs = np.asarray(entry["X_train_scaled"], dtype=np.float64)
        hg = float(entry["h_global"])
        n, d = Xs.shape
        positions = np.array([0, 7, 24], dtype=np.int64)
        got = kde._loo_log_density(Xs, hg, positions)
        for value, i in zip(got, positions):
            rest = np.delete(Xs, i, axis=0)
            log_pilot = KernelDensity(kernel="gaussian", bandwidth=hg).fit(rest).score_samples(rest)
            lam = np.exp(-kde.KDEADAPTIVE_ALPHA * (log_pilot - log_pilot.mean()))
            h = np.clip(hg * lam, max(hg * kde.KDEADAPTIVE_H_CLIP_MIN, kde.KDEADAPTIVE_H_GLOBAL_MIN), hg * kde.KDEADAPTIVE_H_CLIP_MAX)
            sq = np.sum((rest - Xs[i]) ** 2, axis=1)
            log_k = -0.5 * sq / h**2 - 0.5 * d * np.log(2 * np.pi) - d * np.log(h)
            expected = np.log(np.mean(np.exp(log_k)))
            self.assertAlmostEqual(float(value), float(expected), places=6)
        # sem o proprio kernel a densidade e menor que a com auto-inclusao
        in_sample = kde._score_adaptive_kde(Xs[positions], Xs, np.asarray(entry["h_local"], dtype=np.float64))
        self.assertTrue(np.all(got < in_sample))

    def test_loo_single_kernel_has_no_density(self):
        out = kde._loo_log_density(np.zeros((1, 2)), 0.5, np.array([0]))
        self.assertTrue(np.isneginf(out[0]))

    def test_thresholds_without_self_inclusion_track_out_of_sample_scores(self):
        """Experimento da auditoria: antes, threshold com auto-inclusao -> ~100% dos grupos novos atipicos."""
        train = _groups_panel(160, (30, 60), seed=1)
        fresh = _groups_panel(160, (30, 60), seed=2)  # mesmo processo, sorteio independente
        models, global_kde, _ = kde._train_kde_models(train)
        threshold, threshold_global, by_size, _ = kde._compute_decision_thresholds(train, kde_models=models, global_kde=global_kde, n_jobs=1)
        out = kde._build_score_groups(
            fresh, kde_models=models, global_kde=global_kde, threshold=threshold, threshold_global=threshold_global, thresholds_by_size=by_size, n_jobs=1
        )
        in_sample = kde._score_panel_groups(train, kde_models=models, global_kde=global_kde, n_jobs=1)["score_raw"]
        loo = kde._score_panel_groups(
            train.reset_index(drop=True),
            kde_models=models,
            global_kde=global_kde,
            n_jobs=1,
            self_indices=kde._loo_self_indices(train.reset_index(drop=True), kde_models=models, global_kde=global_kde),
        )["score_raw"]
        fresh_median = float(np.median(out["score_raw"]))
        # score de treino com auto-inclusao fica muito abaixo do de um painel novo; o leave-one-out nao
        self.assertGreater(fresh_median - float(np.median(in_sample)), 1.0)
        self.assertLess(abs(fresh_median - float(np.median(loo))), 0.15)
        # threshold antigo (quantil com auto-inclusao) marcaria a grande maioria das unidades (grupo, mes) novas
        old_threshold = kde._quantile_threshold(in_sample, kde.KDEADAPTIVE_CONTAMINATION)
        self.assertGreater(float((out["score_raw"] > old_threshold).mean()), 0.8)
        rate = float(out["atipico"].mean())
        self.assertLess(rate, 0.4)

    def test_decision_thresholds_reject_panel_different_from_fit(self):
        train = _groups_panel(30, (30, 40), seed=4)
        models, global_kde, _ = kde._train_kde_models(train)
        other = train.copy()
        other["dias_ultimo"] = other["dias_ultimo"] + 1.0
        with self.assertRaises(ValueError):
            kde._compute_decision_thresholds(other, kde_models=models, global_kde=global_kde, n_jobs=1)


class TestKdeadaptiveRound4(unittest.TestCase):
    def test_size_bands_use_unit_rows_and_merge_sparse_bands(self):
        """Faixas por n_rows_valid da unidade; faixas com menos de UNIT_ROWS_BAND_MIN_UNITS unidades sao fundidas."""
        n_rows = np.repeat([1, 2, 4, 8, 40, 500], [250, 250, 50, 180, 300, 90])
        # 4 linhas (50 unidades) fundidas com 6-10 (180); sobra do topo (500 linhas: 90 < 200) fundida com 21-50
        self.assertEqual(kde._merge_row_bands(n_rows, min_units=200), [1, 2, 10, None])
        self.assertEqual(kde._merge_row_bands(np.r_[n_rows, np.full(200, 500)], min_units=200), [1, 2, 10, 50, None])
        self.assertEqual(kde._merge_row_bands(np.array([], dtype=np.int64), min_units=200), [None])
        self.assertEqual(kde._band_labels([1, 2, 10, 50, None]), ["<=1", "2", "3-10", "11-50", ">=51"])
        rng = np.random.default_rng(0)
        scores = rng.normal(5.0, 1.0, size=n_rows.size) / np.sqrt(n_rows)
        with patch.object(kde, "UNIT_ROWS_BAND_MIN_UNITS", 200):
            by_rows = kde._compute_thresholds_by_size_from_arrays(scores, np.zeros(n_rows.size, dtype=bool), n_rows, contamination=0.05)
        self.assertTrue(by_rows["enabled"])
        self.assertEqual(by_rows["basis"], "n_rows_valid")
        self.assertEqual(by_rows["counts"], {"<=1": 250, "2": 250, "3-10": 230, ">=11": 390})
        for label, lo, hi in (("<=1", 1, 1), ("3-10", 3, 10), (">=11", 11, 10**9)):
            band = (n_rows >= lo) & (n_rows <= hi)
            self.assertEqual(by_rows["thresholds"][label], kde._quantile_threshold(scores[band], 0.05))
        labels, thresholds = kde._band_lookup(np.array([1, 3, 10, 11, 5000]), by_rows, 9.9)
        self.assertEqual(labels.tolist(), ["<=1", "3-10", "3-10", ">=11", ">=11"])
        self.assertEqual(thresholds[4], by_rows["thresholds"][">=11"])
        with patch.object(kde, "KDEADAPTIVE_SIZE_BUCKETS_ENABLED", False):
            off = kde._compute_thresholds_by_size_from_arrays(scores, np.zeros(n_rows.size, dtype=bool), n_rows, contamination=0.05)
        self.assertEqual((off["enabled"], off["reason"]), (False, "disabled_by_config"))

    def test_single_band_emits_warning_event(self):
        with patch.object(kde, "log_execution_event") as log_mock, patch("builtins.print") as print_mock:
            kde._warn_if_size_buckets_disabled({"reason": "single_band", "units": 50, "min_units_per_band": 200})
            kde._warn_if_size_buckets_disabled({"reason": "quantile_by_unit_rows_band"})
        self.assertEqual(log_mock.call_count, 1)
        self.assertEqual(print_mock.call_count, 1)
        self.assertIn("n_rows_valid", log_mock.call_args.kwargs["result"])

    def test_scott_bandwidth_ignores_constant_features(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(60, 3))
        with_constants = np.column_stack([X, np.full(60, 7.0), np.zeros(60)])
        *_, h_plain = kde._fit_kde_account(X, alpha=0.5, h_clip_min=0.1, h_clip_max=10.0)
        *_, h_const = kde._fit_kde_account(with_constants, alpha=0.5, h_clip_min=0.1, h_clip_max=10.0)
        self.assertAlmostEqual(h_plain, 60.0 ** (-1.0 / 7.0), places=9)
        self.assertAlmostEqual(h_const, h_plain, places=12)

    def test_is_new_account_and_is_small_group(self):
        train = _groups_panel(1, (40, 41), seed=6)  # 10000|ADM com modelo proprio
        small = _groups_panel(1, (5, 6), seed=7).assign(area_depto="FIN")  # 10000|FIN abaixo do minimo
        train = pd.concat([train, small], ignore_index=True)
        models, global_kde, _ = kde._train_kde_models(train)
        score = pd.concat(
            [
                _groups_panel(1, (5, 6), seed=8),
                _groups_panel(1, (5, 6), seed=9).assign(area_depto="FIN"),
                _groups_panel(1, (5, 6), seed=10).assign(area_depto="NOVA"),
                _groups_panel(1, (5, 6), seed=11).assign(no_conta_5d="77777"),
            ],
            ignore_index=True,
        )
        out = kde._build_score_groups(score, kde_models=models, global_kde=global_kde, threshold=1.0, threshold_global=1.0, n_jobs=1)
        flags = {(r.no_conta_5d, r.area_depto): (bool(r.is_new_account), bool(r.is_small_group), bool(r.is_fallback)) for r in out.itertuples()}
        self.assertEqual(flags[("10000", "ADM")], (False, False, False))
        self.assertEqual(flags[("10000", "FIN")], (False, True, True))
        self.assertEqual(flags[("10000", "NOVA")], (False, False, True))
        self.assertEqual(flags[("77777", "ADM")], (True, False, True))

    def test_validate_required_columns_requires_mont_mi_z_without_fallback(self):
        df = pd.DataFrame(columns=["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "mont_mi", "mont_mi_wz", "log1p_var_median_3m", "dias_ultimo", "sin_data", "cos_data"])
        with patch.object(kde, "log_execution_event") as log_mock, patch("builtins.print"):
            with self.assertRaises(KeyError) as ctx:
                kde._validate_required_columns(df, "painel_score")
        self.assertIn("mont_mi_z", str(ctx.exception))
        self.assertEqual(log_mock.call_count, 1)
        self.assertNotIn("mont_mi_w", kde.LOAD_COLUMNS)
        self.assertNotIn("mont_mi_wz", kde.LOAD_COLUMNS)
        with self.assertRaises(KeyError):
            kde._resolve_feature_series(pd.DataFrame({"mont_mi_wz": [1.0]}), "mont_mi_z")

    def test_prepare_reference_keys_nan_amount_has_no_sign(self):
        df = pd.DataFrame({"no_conta_5d": ["10000", "10000"], "area_depto": ["ADM", None], "data_lancto": ["2025-01-01", "2025-01-02"], "mont_mi": [np.nan, -3.0], "mont_mi_z": [0.0, 0.1]})
        out = kde._prepare_reference_keys(df)
        self.assertIsNone(out["sign"].iloc[0])
        self.assertEqual(out["sign"].iloc[1], "negative")
        self.assertEqual(out["area_depto"].iloc[1], "AUTO")

    def test_csv_uses_same_brl_format_as_other_models(self):
        df = pd.DataFrame(
            {
                "id": ["1"],
                "data_lancto": pd.to_datetime(["2026-04-03"]),
                "mont_mi": [-1234567.891],
                "mont_mi_z": [0.5],
                "atipico": np.array([1], dtype=np.int8),
                "atipico_degree": [1.005],
                "is_new_account": [False],
                "is_small_group": [True],
                "avg": [np.nan],
                "median": [2.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "kde.csv"
            kde._save_csv_brl(df, path)
            row = path.read_text(encoding="utf-8").splitlines()[1].split(";")
        self.assertEqual(row, ["1", "03/04/2026", "-1.234.567,89", "0,50", "1", "1,00", "False", "True", "", "2,00"])


def _dated_groups_panel(n_groups: int, rows: tuple[int, int], seed: int, start: str, days: int) -> pd.DataFrame:
    """_groups_panel com datas restritas a [start, start + days): simula painel_train, painel_test (3 meses) e score (1 mes)."""
    df = _groups_panel(n_groups, rows, seed)
    rng = np.random.default_rng(seed + 1000)
    df["data_lancto"] = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, len(df)), unit="D")
    return df


class TestKdeadaptiveHoldoutCalibration(unittest.TestCase):
    """Threshold de decisao calibrado fora da amostra: unidades (grupo, mes) do painel_test sob o auxiliar."""

    def test_decision_threshold_from_painel_test_tracks_contamination_out_of_sample(self):
        """Experimento da auditoria na proporcao real (21 meses de treino, 3 de teste, score de 1 mes)."""
        train = _dated_groups_panel(150, (84, 168), 1, "2024-01-01", 640)
        test = _dated_groups_panel(150, (12, 24), 5, "2025-10-01", 92)
        calibration = kde._compute_holdout_calibration(train, test, diagnostics=False, n_jobs=1)
        self.assertEqual(calibration["n_months"], 3)
        self.assertEqual(calibration["units_no_date_excluded"], 0)
        self.assertGreater(len(calibration["keys"]), 440)  # ~150 grupos x 3 meses
        full = pd.concat([train, test], ignore_index=True)
        models, global_kde, _ = kde._train_kde_models(full)
        loo = kde._compute_decision_thresholds(full, kde_models=models, global_kde=global_kde, n_jobs=1)
        threshold, threshold_global, by_size, info = kde._holdout_decision_thresholds(calibration, loo_thresholds=loo[:3])
        self.assertEqual(info["threshold_source"], "holdout_painel_test")
        self.assertEqual(info["holdout_groups_with_model"], len(calibration["keys"]))
        self.assertEqual(info["threshold_global_source"], "loo_in_sample")  # nenhuma unidade em fallback
        self.assertEqual(threshold_global, loo[1])
        self.assertAlmostEqual(threshold, kde._quantile_threshold(calibration["score_raw"], kde.KDEADAPTIVE_CONTAMINATION))
        self.assertGreater(threshold, loo[0])
        rates, rates_loo = [], []
        for seed in (2, 3, 4):
            fresh = _dated_groups_panel(150, (4, 8), seed, "2026-04-01", 30)
            out = kde._build_score_groups(fresh, kde_models=models, global_kde=global_kde, threshold=threshold, threshold_global=threshold_global, thresholds_by_size=by_size, n_jobs=1)
            out_loo = kde._build_score_groups(fresh, kde_models=models, global_kde=global_kde, threshold=loo[0], threshold_global=loo[1], thresholds_by_size=loo[2], n_jobs=1)
            rates.append(float(out["atipico"].mean()))
            rates_loo.append(float(out_loo["atipico"].mean()))
        self.assertLess(abs(float(np.mean(rates)) - kde.KDEADAPTIVE_CONTAMINATION), 0.025, msg=str(rates))
        # leave-one-out (mesma unidade grupo x mes, sem o erro de ajuste de cada KDE): otimista, acima do holdout
        self.assertGreater(float(np.mean(rates_loo)), float(np.mean(rates)), msg=f"{rates_loo} vs {rates}")

    def test_few_painel_test_units_fall_back_to_loo_with_warning(self):
        calibration = {"keys": ["1|A"] * 5, "score_raw": np.linspace(1.0, 2.0, 5), "is_fallback": np.zeros(5, dtype=bool), "n_rows_valid": np.full(5, 40), "n_months": 1, "units_no_date_excluded": 0}
        loo_by_size = {"enabled": False, "reason": "no_units", "thresholds": {}, "fallback": {"enabled": False}}
        threshold, threshold_global, by_size, info = kde._holdout_decision_thresholds(calibration, loo_thresholds=(3.0, 4.0, loo_by_size))
        self.assertEqual((threshold, threshold_global, by_size), (3.0, 4.0, loo_by_size))
        self.assertEqual(info["threshold_source"], "loo_in_sample")
        with patch.object(kde, "log_execution_event") as log_mock, patch("builtins.print") as print_mock:
            kde._warn_if_loo_fallback(info)
            kde._warn_if_loo_fallback({"threshold_source": "holdout_painel_test"})
        self.assertEqual(log_mock.call_count, 1)
        self.assertEqual(print_mock.call_count, 1)
        self.assertIn("loo_in_sample", log_mock.call_args.kwargs["result"])

    def test_size_thresholds_use_unit_rows_and_loo_fallback_table(self):
        """Faixas do holdout por n_rows_valid da unidade do painel_test; poucas unidades em fallback -> tabela do LOO."""
        rng = np.random.default_rng(0)
        n_rows = np.repeat([2, 30, 400], 30)
        calibration = {"score_raw": rng.normal(5.0, 1.0, 95), "is_fallback": np.r_[np.zeros(90, dtype=bool), np.ones(5, dtype=bool)], "n_rows_valid": np.r_[n_rows, np.full(5, 3)], "n_months": 1, "units_no_date_excluded": 0}
        loo_table = {"enabled": True, "band_max_rows": [1, None], "labels": ["<=1", ">=2"], "thresholds": {"<=1": 7.0, ">=2": 6.0}}
        with patch.object(kde, "UNIT_ROWS_BAND_MIN_UNITS", 30):
            threshold, threshold_global, by_size, info = kde._holdout_decision_thresholds(calibration, loo_thresholds=(1.0, 2.0, {"fallback": loo_table}))
        self.assertTrue(by_size["enabled"])
        self.assertEqual(by_size["counts"], {"<=2": 30, "3-50": 30, ">=51": 30})
        self.assertEqual(info["threshold_global_source"], "loo_in_sample")
        self.assertEqual(threshold_global, 2.0)
        self.assertEqual(by_size["fallback"], loo_table)
        _, used, _, _ = kde._unit_decisions(np.ones(4), np.array([False, False, True, True]), np.array([2, 400, 1, 9]), threshold=threshold, threshold_global=threshold_global, thresholds_by_size=by_size)
        self.assertEqual(used.tolist(), [by_size["thresholds"]["<=2"], by_size["thresholds"][">=51"], 7.0, 6.0])

    def test_training_does_not_read_score_period(self):
        """Treino apartado do score: o modulo nao importa START_SCORE/END_SCORE e a calibracao nao muda com eles."""
        self.assertFalse(hasattr(kde, "START_SCORE"))
        self.assertFalse(hasattr(kde, "END_SCORE"))
        self.assertFalse(hasattr(kde, "_score_window_months"))
        import config

        train = _dated_groups_panel(30, (40, 60), 1, "2024-01-01", 365)
        test = _dated_groups_panel(30, (6, 12), 5, "2025-01-01", 90)
        base = kde._compute_holdout_calibration(train, test, diagnostics=False, n_jobs=1)
        with patch.object(config, "START_SCORE", "2026-01-01"), patch.object(config, "END_SCORE", "2026-06-30"):
            other = kde._compute_holdout_calibration(train, test, diagnostics=False, n_jobs=1)
        self.assertEqual(base["keys"], other["keys"])
        np.testing.assert_array_equal(base["score_raw"], other["score_raw"])
        self.assertEqual(base["n_months"], 3)

    def test_calibration_excludes_units_without_date(self):
        train = _dated_groups_panel(30, (40, 60), 1, "2024-01-01", 365)
        test = _dated_groups_panel(30, (6, 12), 5, "2025-01-01", 90)
        test.loc[test.index[:15], "data_lancto"] = pd.NaT
        n_groups_with_nat = int(test.iloc[:15][["no_conta_5d", "area_depto"]].drop_duplicates().shape[0])
        calibration = kde._compute_holdout_calibration(train, test, diagnostics=False, n_jobs=1)
        self.assertEqual(calibration["units_no_date_excluded"], n_groups_with_nat)
        full = kde._score_panel_groups(test, kde_models={}, global_kde=kde._train_kde_models(train)[1], n_jobs=1)
        self.assertEqual(len(calibration["keys"]), int(full["has_date"].sum()))


def _six_month_setup():
    """Modelos treinados + painel novo de 6 meses (com contas novas e grupos sem modelo)."""
    train = _dated_groups_panel(40, (40, 80), 1, "2024-01-01", 640)
    models, global_kde, _ = kde._train_kde_models(train)
    threshold, threshold_global, by_size, _ = kde._compute_decision_thresholds(train, kde_models=models, global_kde=global_kde, n_jobs=1)
    for key in list(models.keys())[:4]:
        models.pop(key)  # parte dos grupos em fallback global
    panel = _dated_groups_panel(40, (18, 36), 9, "2026-01-01", 181)  # jan..jun/2026
    panel.loc[panel.index[:30], "no_conta_5d"] = "99999"  # conta nova
    panel["id"] = [f"r{i}" for i in range(len(panel))]
    payload = {"kde_models": models, "global_kde": global_kde, "threshold": threshold, "threshold_global": threshold_global, "thresholds_by_size": by_size}
    return panel, payload


class TestKdeadaptiveMonthUnit(unittest.TestCase):
    """Unidade de decisao fixa (grupo, mes-calendario): score de N meses == concatenacao de N scores mensais."""

    def _score_rows(self, panel: pd.DataFrame, payload: dict, n_jobs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
        groups = kde._build_score_groups(
            panel,
            kde_models=payload["kde_models"],
            global_kde=payload["global_kde"],
            threshold=payload["threshold"],
            threshold_global=payload["threshold_global"],
            thresholds_by_size=payload["thresholds_by_size"],
            n_jobs=n_jobs,
        )
        rows, n_after = kde._merge_group_scores(panel.reset_index(drop=True), groups)
        self.assertEqual(n_after, len(panel))
        return rows, groups

    def test_six_months_at_once_equals_concatenated_monthly_scores(self):
        panel, payload = _six_month_setup()
        months = panel["data_lancto"].dt.to_period("M")
        self.assertEqual(months.nunique(), 6)
        rows_6m, groups_6m = self._score_rows(panel, payload)
        monthly_rows, monthly_groups = [], []
        for month in sorted(months.unique()):
            rows_m, groups_m = self._score_rows(panel.loc[months == month], payload)
            monthly_rows.append(rows_m)
            monthly_groups.append(groups_m)
        rows_concat = pd.concat(monthly_rows, ignore_index=True)
        groups_concat = pd.concat(monthly_groups, ignore_index=True)

        # mesmas linhas, mesmos graus (linha a linha, por id)
        a = rows_6m.set_index("id").sort_index()
        b = rows_concat.set_index("id").sort_index()
        self.assertEqual(a.index.tolist(), b.index.tolist())
        self.assertEqual(len(a), len(panel))
        np.testing.assert_allclose(a["atipico_degree"].to_numpy(dtype=np.float64), b["atipico_degree"].to_numpy(dtype=np.float64), rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(a["score_raw"].to_numpy(dtype=np.float64), b["score_raw"].to_numpy(dtype=np.float64), rtol=1e-12, atol=0.0)
        for col in ["atipico", "is_fallback", "is_new_account", "is_small_group", kde.UNIT_MONTH_COLUMN]:
            self.assertEqual(a[col].tolist(), b[col].tolist(), col)
        self.assertGreater(int(a["atipico"].sum()), 0)
        self.assertTrue(bool(a["is_fallback"].any()) and not bool(a["is_fallback"].all()))

        # mesmas unidades, mesmos scores e thresholds por unidade
        keys = ["no_conta_5d", "area_depto", kde.UNIT_MONTH_COLUMN]
        g6 = groups_6m.sort_values(keys).reset_index(drop=True)
        gc = groups_concat.sort_values(keys).reset_index(drop=True)
        self.assertEqual(g6[keys].values.tolist(), gc[keys].values.tolist())
        self.assertFalse(g6.duplicated(keys).any())
        for col in ["score_raw", "atipico_degree", "threshold_used"]:
            np.testing.assert_allclose(g6[col].to_numpy(dtype=np.float64), gc[col].to_numpy(dtype=np.float64), rtol=1e-12, atol=0.0)
        for col in ["atipico", "n_obs", "n_train", "size_bucket", "n_rows_group", "n_rows_valid", "is_fallback"]:
            self.assertEqual(g6[col].tolist(), gc[col].tolist(), col)

        # helper por linha (usado por consumidores externos) = mesma propagacao
        degree = kde.score_rows_atipico_degree(panel, payload, n_jobs=1)
        np.testing.assert_allclose(degree, rows_6m["atipico_degree"].to_numpy(dtype=np.float64), rtol=0.0, atol=0.0)

    def test_parallel_scoring_matches_sequential_by_unit(self):
        panel, payload = _six_month_setup()
        with patch("models._kdeadaptive.KDEADAPTIVE_PARALLEL_BATCH_GROUPS", 3):
            _, seq = self._score_rows(panel, payload, n_jobs=1)
            _, par = self._score_rows(panel, payload, n_jobs=2)
        pd.testing.assert_frame_equal(seq, par)

    def test_each_row_gets_degree_of_its_month_unit(self):
        panel, payload = _six_month_setup()
        rows, groups = self._score_rows(panel, payload)
        expected_month = rows["data_lancto"].dt.strftime("%Y-%m")
        self.assertEqual(rows[kde.UNIT_MONTH_COLUMN].tolist(), expected_month.tolist())
        lookup = groups.set_index(["no_conta_5d", "area_depto", kde.UNIT_MONTH_COLUMN])["atipico_degree"]
        idx = pd.MultiIndex.from_frame(rows[["no_conta_5d", "area_depto", kde.UNIT_MONTH_COLUMN]])
        np.testing.assert_array_equal(lookup.reindex(idx).to_numpy(dtype=np.float64), rows["atipico_degree"].to_numpy(dtype=np.float64))
        # um mesmo grupo recebe graus diferentes em meses diferentes
        per_group = groups.groupby(["no_conta_5d", "area_depto"])["atipico_degree"].nunique()
        self.assertGreater(int(per_group.max()), 1)

    def test_rows_without_date_form_their_own_unit_and_are_not_dropped(self):
        panel, payload = _six_month_setup()
        panel.loc[panel.index[40:52], "data_lancto"] = pd.NaT
        rows, groups = self._score_rows(panel, payload)
        self.assertEqual(len(rows), len(panel))
        no_date_rows = rows.loc[rows["data_lancto"].isna()]
        self.assertEqual(len(no_date_rows), 12)
        self.assertTrue((no_date_rows[kde.UNIT_MONTH_COLUMN] == kde.UNIT_NO_DATE).all())
        self.assertTrue(np.all(np.isfinite(no_date_rows["score_raw"].to_numpy(dtype=np.float64))))
        counts = kde._score_group_counts(groups)
        n_groups_nat = int(panel.loc[panel["data_lancto"].isna(), ["no_conta_5d", "area_depto"]].drop_duplicates().shape[0])
        self.assertEqual(counts["score_units_no_date"], n_groups_nat)
        self.assertEqual(counts["score_rows_no_date"], 12)
        self.assertEqual(counts["score_accounts_areas"], int(panel[["no_conta_5d", "area_depto"]].drop_duplicates().shape[0]))
        with patch.object(kde, "log_execution_event") as log_mock, patch("builtins.print"):
            kde._warn_if_no_date_units(counts)
            kde._warn_if_no_date_units({"score_units_no_date": 0})
        self.assertEqual(log_mock.call_count, 1)
        self.assertIn(kde.UNIT_NO_DATE, log_mock.call_args.kwargs["result"])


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
        "MODEL_PATH": art / "kdeadaptive.joblib",
        "MODEL_META_PATH": art / "kdeadaptive_meta.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "kdeadaptive.csv",
        "OUTPUT_PARQUET_PATH": out / "kdeadaptive.parquet",
    }
    patches = [patch.object(kde, name, value) for name, value in targets.items()]
    patches += [
        patch.object(kde, "get_general_logger", return_value=MagicMock()),
        patch.object(kde, "get_drift_logger", return_value=MagicMock()),
        patch.object(kde, "log_drift_event"),
        # fixture pequena: faixas de n_rows_valid ativas (sem o patch colapsariam numa so)
        patch.object(kde, "UNIT_ROWS_BAND_MIN_UNITS", 5),
    ]
    return patches


class TestKdeadaptiveRecalibrate(unittest.TestCase):
    """--recalibrate: todos os thresholds (faixas, global, fallback LOO, threshold_source) sem retreino nem paineis."""

    NEW_CONTAMINATION = 0.12

    @classmethod
    def setUpClass(cls):
        from _score_only_fixture import build_runtime_root

        cls._tmp = Path(tempfile.mkdtemp(prefix="kde_recal_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=3000, n_test=900, n_score=500)
        cls._run(cls.base_root, train_only=True)
        cls.fresh_root = cls._tmp / "fresh"
        shutil.copytree(cls.base_root, cls.fresh_root)
        cls._run(cls.fresh_root, patch.object(kde, "KDEADAPTIVE_CONTAMINATION", cls.NEW_CONTAMINATION))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @staticmethod
    def _run(root: Path, *extra, **kwargs) -> None:
        with ExitStack() as stack:
            for p in [*_runtime_patches(root), *extra]:
                stack.enter_context(p)
            with patch("builtins.print"):
                kde.main(**kwargs)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    @staticmethod
    def _artifacts(root: Path) -> tuple[dict, dict]:
        payload = joblib.load(root / "model_artifacts" / "kdeadaptive.joblib")
        meta = json.loads((root / "model_artifacts" / "kdeadaptive_meta.json").read_text(encoding="utf-8"))
        return payload, meta

    def test_same_contamination_reproduces_training_thresholds(self):
        payload, meta = self._artifacts(self.base_root)
        recal = payload["recalibration"]
        self.assertEqual(recal["schema_version"], 1)
        self.assertEqual(payload["recalibration_schema_version"], 1)
        self.assertEqual(meta["recalibration_schema_version"], 1)
        self.assertEqual(recal["reference"]["holdout_score_raw"].dtype, np.float64)
        self.assertEqual(len(recal["reference"]["holdout_score_raw"]), len(recal["holdout_n_rows_valid"]))
        self.assertEqual(len(recal["reference"]["loo_score_raw"]), len(recal["loo_n_rows_valid"]))
        self.assertEqual(len(recal["holdout"]["aux_loo_score_raw"]), len(recal["holdout"]["aux_loo_n_rows_valid"]))
        self.assertTrue(bool(payload["thresholds_by_size"]["enabled"]))
        self.assertGreater(len(payload["thresholds_by_size"]["labels"]), 1)
        contamination = payload["contamination"]
        with patch.object(kde, "KDEADAPTIVE_CONTAMINATION", contamination), patch.object(kde, "UNIT_ROWS_BAND_MIN_UNITS", 5):
            threshold, threshold_global, by_size, info = kde._thresholds_from_recalibration(recal, contamination)
            holdout = kde._recalibrated_holdout(recal, contamination)
        self.assertEqual(threshold, payload["threshold"])
        self.assertEqual(threshold_global, payload["threshold_global"])
        self.assertEqual(by_size, payload["thresholds_by_size"])
        self.assertEqual(info["threshold_source"], meta["threshold_source"])
        self.assertEqual(info["threshold_loo"], meta["threshold_calibration"]["threshold_loo"])
        self.assertEqual(holdout, meta["holdout_diagnostics"])

    def test_loo_fallback_source_is_recalibrated(self):
        """Com poucas unidades no painel_test (min_groups alto), vale o leave-one-out tambem na recalibracao."""
        payload, _ = self._artifacts(self.base_root)
        recal = payload["recalibration"]
        loo_units = {"score_raw": recal["reference"]["loo_score_raw"], "is_fallback": recal["loo_is_fallback"], "n_rows_valid": recal["loo_n_rows_valid"]}
        with patch.object(kde, "SIZE_BUCKET_MIN_GROUPS", 10**9), patch.object(kde, "UNIT_ROWS_BAND_MIN_UNITS", 5):
            threshold, threshold_global, by_size, info = kde._thresholds_from_recalibration(recal, self.NEW_CONTAMINATION)
            expected = kde._decision_thresholds_from_arrays(loo_units, self.NEW_CONTAMINATION)
        self.assertEqual(info["threshold_source"], "loo_in_sample")
        self.assertEqual(info["threshold_global_source"], "loo_in_sample")
        self.assertEqual((threshold, threshold_global, by_size), expected)

    def test_recalibrate_equals_training_from_scratch_and_score_only_output(self):
        root = self._copy_root("recal")
        processed = root / "input" / "processed"
        hidden = self._tmp / "recal_hidden"
        hidden.mkdir()
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (processed / name).rename(hidden / name)
        self._run(root, patch.object(kde, "KDEADAPTIVE_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        for name in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            (hidden / name).rename(processed / name)

        payload, meta = self._artifacts(root)
        fresh_payload, fresh_meta = self._artifacts(self.fresh_root)
        for key in ("threshold", "threshold_global", "thresholds_by_size", "threshold_degree", "contamination"):
            self.assertEqual(payload[key], fresh_payload[key], key)
        for key in (
            "threshold",
            "threshold_global",
            "thresholds_by_size",
            "threshold_source",
            "threshold_global_source",
            "threshold_calibration",
            "holdout_diagnostics",
            "threshold_test_calibrated",
            "threshold_delta_rel",
            "contamination",
        ):
            self.assertEqual(meta[key], fresh_meta[key], key)
        self.assertEqual(meta["parameters"]["contamination"], self.NEW_CONTAMINATION)
        self.assertIn("recalibrated_at", meta)
        history = meta["recalibration_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["contamination_anterior"], float(kde.KDEADAPTIVE_CONTAMINATION))
        self.assertEqual(history[0]["threshold_novo"], payload["threshold"])

        base_payload, _ = self._artifacts(self.base_root)
        self.assertNotEqual(payload["threshold"], base_payload["threshold"])
        self._run(root, patch.object(kde, "KDEADAPTIVE_CONTAMINATION", self.NEW_CONTAMINATION), score_only=True)
        expected = pd.read_parquet(self.fresh_root / "output" / "kdeadaptive.parquet")
        actual = pd.read_parquet(root / "output" / "kdeadaptive.parquet")
        pd.testing.assert_frame_equal(actual, expected)
        # Decisao por unidade (o painel sintetico de score pode nao ter atipicos no output filtrado).
        score_df = kde._prepare_reference_keys(pd.read_parquet(root / "input" / "processed" / "painel_score.parquet"))
        groups = {}
        for name, art in (("recal", payload), ("fresh", fresh_payload)):
            groups[name] = kde._build_score_groups(
                score_df,
                kde_models=art["kde_models"],
                global_kde=art["global_kde"],
                threshold=art["threshold"],
                threshold_global=art["threshold_global"],
                thresholds_by_size=art["thresholds_by_size"],
                n_jobs=1,
            )
        self.assertGreater(len(groups["recal"]), 0)
        pd.testing.assert_frame_equal(groups["recal"], groups["fresh"])

    def test_recalibrate_without_recalibration_block_raises(self):
        root = self._copy_root("legacy")
        model_path = root / "model_artifacts" / "kdeadaptive.joblib"
        payload = joblib.load(model_path)
        payload.pop("recalibration")
        joblib.dump(payload, model_path)
        with patch("sys.stderr"):
            with self.assertRaises(RuntimeError) as ctx:
                self._run(root, patch.object(kde, "KDEADAPTIVE_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("python src/models/_kdeadaptive.py", str(ctx.exception))

    def test_recalibrate_rejects_previous_artifact_version(self):
        """Artefato da versao 3 (sem piso de escala nem faixas por n_rows_valid): RuntimeError pedindo retreino."""
        root = self._copy_root("v3")
        model_path = root / "model_artifacts" / "kdeadaptive.joblib"
        payload = joblib.load(model_path)
        payload["score_only_schema_version"] = 3
        joblib.dump(payload, model_path)
        with patch("sys.stderr"):
            with self.assertRaises(RuntimeError) as ctx:
                self._run(root, patch.object(kde, "KDEADAPTIVE_CONTAMINATION", self.NEW_CONTAMINATION), recalibrate=True)
        self.assertIn("python src/models/_kdeadaptive.py", str(ctx.exception))

    def test_same_contamination_is_noop(self):
        root = self._copy_root("noop")
        art = root / "model_artifacts"
        before = {name: (art / name).read_bytes() for name in ("kdeadaptive.joblib", "kdeadaptive_meta.json")}
        with ExitStack() as stack:
            for p in _runtime_patches(root):
                stack.enter_context(p)
            with patch("builtins.print") as print_mock:
                kde.main(recalibrate=True)
        self.assertIn("nada a recalibrar", " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self.assertEqual({name: (art / name).read_bytes() for name in before}, before)



def _legacy_score_adaptive_kde(X_new_scaled, X_train_scaled, h_local, chunk_size=kde.KDEADAPTIVE_SCORE_CHUNK_SIZE):
    """_score_adaptive_kde anterior (uma matriz temporaria por etapa), referencia bit a bit do item 35."""
    n_train = int(X_train_scaled.shape[0])
    n_features = int(X_train_scaled.shape[1])
    log_norm_const = -0.5 * float(n_features) * np.log(2.0 * np.pi)
    log_n = np.log(float(n_train))
    h_local_arr = np.asarray(h_local, dtype=np.float64).reshape(-1)
    log_h = np.log(h_local_arr.reshape(1, -1))
    inv_h_sq = (1.0 / (h_local_arr * h_local_arr)).reshape(1, -1)
    chunk_step = kde._chunk_rows(n_train, chunk_size)
    x_train_sq_norm = np.sum(X_train_scaled * X_train_scaled, axis=1, dtype=np.float64).reshape(1, -1)
    out = np.empty((X_new_scaled.shape[0],), dtype=np.float64)
    for start_idx in range(0, X_new_scaled.shape[0], chunk_step):
        end_idx = min(start_idx + chunk_step, X_new_scaled.shape[0])
        chunk = X_new_scaled[start_idx:end_idx, :].astype(np.float64, copy=False)
        chunk_sq_norm = np.sum(chunk * chunk, axis=1, dtype=np.float64).reshape(-1, 1)
        dot = chunk @ X_train_scaled.T
        sq_dist_base = np.maximum(chunk_sq_norm + x_train_sq_norm - (2.0 * dot), 0.0)
        log_kernel = -0.5 * (sq_dist_base * inv_h_sq) + log_norm_const - float(n_features) * log_h
        log_contrib = log_kernel - log_n
        max_contrib = np.max(log_contrib, axis=1, keepdims=True)
        out[start_idx:end_idx] = np.log(np.sum(np.exp(log_contrib - max_contrib), axis=1)) + max_contrib.ravel()
    return out


class TestKdeadaptiveRound6(unittest.TestCase):
    def test_scale_floor_makes_constant_columns_continuous_and_unit_invariant(self):
        """Item 3: escala = max(desvio do grupo, FRAC x desvio global); constante = quase constante; dias = semanas."""
        rng = np.random.default_rng(3)
        n = 200
        base = np.column_stack([np.full(n, 0.37), np.abs(rng.normal(0, 0.7, n)), rng.integers(0, 30, n).astype(float), rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)])
        floor = np.array([0.075, 0.02, 0.58, 0.035, 0.035])
        q = base[:1].copy()
        q[0, 0] = 0.37 + 0.001
        dens = {}
        for noise in (0.0, 1e-9, 1e-6):
            X = base.copy()
            X[:, 0] += np.random.default_rng(7).normal(0, 1, n) * noise
            entry = kde._kde_entry(X, n_obs=n, scale_floor=floor)
            self.assertAlmostEqual(float(entry["scaler_scale"][0]), 0.075)
            dens[noise] = float(kde._neg_log_density(q, entry)[0])
        self.assertAlmostEqual(dens[0.0], dens[1e-9], places=6)
        self.assertAlmostEqual(dens[0.0], dens[1e-6], places=3)
        # sem piso (comportamento anterior): quase constante explode o grau
        no_floor = base.copy()
        no_floor[:, 0] += np.random.default_rng(7).normal(0, 1, n) * 1e-9
        self.assertGreater(float(kde._neg_log_density(q, kde._kde_entry(no_floor, n_obs=n))[0]), 1e6)
        # coluna constante no grupo: mudar a unidade (dias -> semanas) nao muda o grau
        X = base.copy()
        X[:, 0] = rng.normal(0, 1, n)
        X[:, 2] = 1.0
        point = X[:1].copy()
        point[0, 2] = 3.0
        weeks = np.array([1.0, 1.0, 1.0 / 7.0, 1.0, 1.0])
        days = float(kde._neg_log_density(point, kde._kde_entry(X, n_obs=n, scale_floor=floor))[0])
        in_weeks = float(kde._neg_log_density(point * weeks, kde._kde_entry(X * weeks, n_obs=n, scale_floor=floor * weeks))[0])
        self.assertAlmostEqual(days, in_weeks, places=9)
        before_days = float(kde._neg_log_density(point, kde._kde_entry(X, n_obs=n))[0])
        before_weeks = float(kde._neg_log_density(point * weeks, kde._kde_entry(X * weeks, n_obs=n))[0])
        self.assertGreater(abs(before_days - before_weeks), 1.0)

    def test_train_uses_global_feature_scale_floor(self):
        panel = _synthetic_panel(n_rows=700, seed=21, with_nat=False)
        panel.loc[(panel["no_conta_5d"] == "10000") & (panel["area_depto"] == "ADM"), "dias_ultimo"] = 4.0
        with patch.object(kde, "KDEADAPTIVE_MIN_LANCAMENTOS", 10):
            models, global_kde, _ = kde._train_kde_models(panel)
        X, valid = kde._extract_kde_features(panel, kde.KDE_FEATURE_COLUMNS)
        expected_floor = kde.KDEADAPTIVE_SCALE_FLOOR_FRAC * X[valid].std(axis=0)
        np.testing.assert_allclose(global_kde["scale_floor"], expected_floor, rtol=1e-12)
        self.assertAlmostEqual(float(models["10000|ADM"]["scaler_scale"][2]), float(expected_floor[2]), places=12)
        for entry in models.values():
            self.assertTrue(np.all(np.asarray(entry["scaler_scale"]) >= expected_floor - 1e-15))

    def test_unit_row_bands_equalize_rate_of_mean_scores(self):
        """Item 7: score_raw = media de n linhas; quantil unico marca as unidades pequenas, por faixa a taxa ~ c."""
        rng = np.random.default_rng(0)
        c = 0.05
        sizes = np.repeat([1, 3, 30, 300], 600)

        def _unit_scores(ns):
            return np.array([rng.gamma(2.0, 1.0, int(k)).mean() for k in ns])

        reference, fresh = _unit_scores(sizes), _unit_scores(sizes)
        is_fb = np.zeros(sizes.size, dtype=bool)
        pooled = kde._quantile_threshold(reference, c)
        self.assertGreater(float((fresh[sizes == 1] > pooled).mean()), 3 * c)
        self.assertEqual(float((fresh[sizes == 300] > pooled).mean()), 0.0)
        by_size = kde._compute_thresholds_by_size_from_arrays(reference, is_fb, sizes, c)
        self.assertEqual(by_size["labels"], ["<=1", "2-3", "4-50", ">=51"])
        _, _, _, atipico = kde._unit_decisions(fresh, is_fb, sizes, threshold=pooled, threshold_global=pooled, thresholds_by_size=by_size)
        for n in (1, 3, 30, 300):
            rate = float(atipico[sizes == n].mean())
            self.assertTrue(0.02 <= rate <= 0.09, msg=f"n={n}: {rate}")

    def test_inplace_score_adaptive_kde_is_bitwise_identical(self):
        """Item 35: buffers in-place, mesma ordem de operacoes -> resultado bit a bit igual ao anterior."""
        rng = np.random.default_rng(11)
        X_train = rng.normal(size=(700, 5)).astype(np.float32).astype(np.float64)
        h = rng.uniform(0.05, 1.0, 700).astype(np.float32)
        X_new = rng.normal(size=(3000, 5)) * 1.5
        for chunk in (2048, 97):
            np.testing.assert_array_equal(kde._score_adaptive_kde(X_new, X_train, h, chunk), _legacy_score_adaptive_kde(X_new, X_train, h, chunk))

    def test_fallback_rows_scored_in_parallel_batches_match_sequential(self):
        """Item 35: lotes paralelos contra o KDE global; so o arredondamento do BLAS muda (<= 1e-12)."""
        rng = np.random.default_rng(1)
        global_kde = kde._kde_entry(rng.normal(size=(3000, 5)), n_obs=3000)
        X = rng.normal(size=(20000, 5)) * 1.3
        self_index = np.full(20000, -1, dtype=np.int64)
        self_index[:50] = np.arange(50)
        sequential = kde._neg_log_density(X, global_kde, None)
        sequential_loo = kde._neg_log_density(X, global_kde, self_index)
        calls = []
        real_parallel = kde.Parallel

        class _SpyParallel(real_parallel):
            def __call__(self, iterable):
                tasks = list(iterable)
                calls.append(len(tasks))
                return super().__call__(tasks)

        with patch.object(kde, "Parallel", _SpyParallel):
            parallel = kde._fallback_neg_log_density(X, global_kde, None, n_jobs=3)
            parallel_loo = kde._fallback_neg_log_density(X, global_kde, self_index, n_jobs=3)
            single = kde._fallback_neg_log_density(X, global_kde, None, n_jobs=1)
        self.assertEqual(calls, [2, 2])  # 20 mil linhas / (4 blocos internos de 1864 linhas) -> 2 lotes
        np.testing.assert_array_equal(single, sequential)
        np.testing.assert_allclose(parallel, sequential, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(parallel_loo, sequential_loo, rtol=0.0, atol=1e-12)

    def test_positional_and_sampling_plan_reuse_are_identical(self):
        """Item 27: sem reset_index quando o indice ja e RangeIndex(0, n); plano de amostragem reaproveitado."""
        panel = _synthetic_panel(n_rows=600, seed=4, with_nat=True)
        self.assertIs(kde._positional(panel), panel)
        shifted = panel.set_axis(np.arange(len(panel)) + 5)
        self.assertTrue(kde._positional(shifted).index.equals(pd.RangeIndex(len(panel))))
        with patch.object(kde, "KDEADAPTIVE_MIN_LANCAMENTOS", 10), patch.object(kde, "KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT", 30):
            plan = kde._sampling_plan(panel)
            models_a, global_a, stats_a = kde._train_kde_models(panel)
            models_b, global_b, stats_b = kde._train_kde_models(panel, plan=plan)
            loo_a = kde._loo_unit_arrays(panel, kde_models=models_a, global_kde=global_a, n_jobs=1)
            with patch.object(kde, "_sampling_plan", side_effect=AssertionError("plano recalculado")):
                loo_b = kde._loo_unit_arrays(panel, kde_models=models_b, global_kde=global_b, n_jobs=1, plan=plan)
        self.assertEqual(stats_a, stats_b)
        for key in models_a:
            _assert_kde_entries_equal(self, models_a[key], models_b[key])
        _assert_kde_entries_equal(self, global_a, global_b)
        for key in loo_a:
            np.testing.assert_array_equal(loo_a[key], loo_b[key])

    def test_filter_before_enrichment_gives_the_same_output(self):
        """Item 28: filtrar atipico == 1 antes do enriquecimento produz a mesma saida (DataFrame.equals)."""
        panel, payload = _six_month_setup()
        panel = panel.assign(emp="E1", no_doc="D", tipo_doc="AA", mont_mi=np.where(np.arange(len(panel)) % 17 == 0, np.nan, panel["mont_mi"]))
        prepared = kde._prepare_reference_keys(panel)
        groups = kde._build_score_groups(prepared, kde_models=payload["kde_models"], global_kde=payload["global_kde"], threshold=payload["threshold"], threshold_global=payload["threshold_global"], thresholds_by_size=payload["thresholds_by_size"], n_jobs=1)
        rows, _ = kde._merge_group_scores(prepared, groups)
        self.assertGreater(int((rows["atipico"] == 1).sum()), 0)
        pair = pd.DataFrame({"no_conta_5d": ["10000", "10001"], "area_depto": ["ADM", "ADM"], "sign": ["positive", "positive"], "avg": [1.0, 2.0], "median": [0.5, 1.5]})
        one_d = pd.DataFrame({"no_conta_1d": ["1"], "sign": ["positive"], "avg": [10.0], "median": [5.0]})
        before = kde._enrich_with_reference_stats(rows, pair, one_d, 7.0, 8.0)
        before = before.loc[before["atipico"] == 1, kde.OUTPUT_COLUMNS].copy()
        after = kde._enrich_with_reference_stats(rows.loc[rows["atipico"] == 1], pair, one_d, 7.0, 8.0)[kde.OUTPUT_COLUMNS].copy()
        self.assertTrue(before.reset_index(drop=True).equals(after.reset_index(drop=True)))

    def test_persist_model_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_minimal_model(tmp)
            before = (model_path.read_bytes(), meta_path.read_bytes())
            with patch.object(kde.json, "dump", side_effect=OSError("disco cheio")):
                with self.assertRaises(OSError):
                    _persist_minimal_model(tmp, threshold=1.3)
            self.assertEqual((model_path.read_bytes(), meta_path.read_bytes()), before)
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), sorted([model_path.name, meta_path.name]))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



