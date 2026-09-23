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

from models import _kdeadaptive as kde


def _training_meta() -> dict:
    """Metadados de treino sinteticos no formato de kde._collect_training_metadata."""
    return {
        "training_rows_total": 12000,
        "training_period_start": "2024-01-01",
        "training_period_end": "2025-12-31",
        "global_avg": 123.45,
        "global_median": 67.89,
        "reference_base_column": "mont_mi_w",
    }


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
            holdout_diagnostics=kde._holdout_diagnostics_block(enabled=True, threshold_train_only=1.3, threshold_test_calibrated=1.35, anomaly_rate_test=0.05, n_test=40),
            kde_models_trained=1,
            train_groups_fallback=0,
            n_train_distribution={"p25": 10.0, "p50": 20.0, "p75": 30.0, "max": 200.0},
            score_groups=1,
            score_groups_with_model=1,
            score_groups_fallback=0,
            score_groups_small=0,
            score_groups_no_valid_rows=0,
            score_rows=10,
            score_rows_after_merge=10,
            anomaly_rows=1,
            anomaly_groups=1,
            train_rows_total=12000,
            drift_stats_all={"count": 1.0, "p95": 1.8},
            drift_stats_anomalies={"count": 1.0, "p95": 2.6},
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
                        "cuts": {"q1": 0.33, "q2": 0.66, "cut_n_train_small_max": 12, "cut_n_train_medium_max": 30},
                        "thresholds": {"small": 1.1, "medium": 1.2, "large": 1.3},
                        "bucket_counts": {"small": 20, "medium": 20, "large": 20},
                        "fallback_counts": {"small": 0, "medium": 0, "large": 0},
                    },
                    holdout_diagnostics=kde._holdout_diagnostics_block(enabled=True, threshold_train_only=1.2, threshold_test_calibrated=1.35, anomaly_rate_test=0.05, n_test=40),
                    kde_models_trained=7,
                    train_groups_fallback=2,
                    n_train_distribution={"p25": 10.0, "p50": 20.0, "p75": 30.0, "max": 200.0},
                    score_groups=10,
                    score_groups_with_model=7,
                    score_groups_fallback=3,
                    score_groups_small=1,
                    score_groups_no_valid_rows=0,
                    score_rows=1000,
                    score_rows_after_merge=1000,
                    anomaly_rows=80,
                    anomaly_groups=9,
                    train_rows_total=12000,
                    drift_stats_all={"count": 10.0, "p95": 1.8},
                    drift_stats_anomalies={"count": 9.0, "p95": 2.6},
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
                self.assertEqual(int(meta["score_groups_with_model"]) + int(meta["score_groups_fallback"]), int(meta["score_groups"]))
                self.assertEqual(int(meta["score_groups_with_model"]), 7)
                self.assertEqual(int(meta["kde_models_trained"]), 7)
                self.assertEqual(int(meta["train_groups_fallback"]), 2)
                self.assertEqual(int(meta["score_groups_small"]), 1)
                self.assertTrue(bool(meta["thresholds_by_size"]["enabled"]))
                self.assertIn("size_bucket_q1", meta["parameters"])
                self.assertEqual(int(meta["parameters"]["random_state"]), int(kde.KDEADAPTIVE_RANDOM_STATE))
                self.assertIn("score_chunk_size", meta["parameters"])
                self.assertIn("scale_epsilon", meta["parameters"])
                self.assertIn(str(float(kde.KDEADAPTIVE_ALPHA)), meta["bandwidth_strategy"])
                self.assertNotIn("n_kde_models_trained", meta)

    def test_stream_group_scores_returns_valid_arrays(self):
        """Verifica que _stream_group_scores retorna 3 arrays coerentes sem materializar DataFrame."""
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
        scores, is_fallback, n_trains = kde._stream_group_scores(df, kde_models=kde_models, global_kde=model_entry)
        self.assertEqual(scores.shape[0], 2)
        self.assertEqual(is_fallback.shape[0], 2)
        self.assertEqual(n_trains.shape[0], 2)
        self.assertFalse(bool(is_fallback[0]))  # 10000|ADM esta em kde_models
        self.assertTrue(bool(is_fallback[1]))   # 20000|FIN usa fallback
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_compute_thresholds_by_size_from_arrays_matches_structure(self):
        """Verifica que _compute_thresholds_by_size_from_arrays retorna estrutura compativel com a variante DataFrame."""
        rng = np.random.default_rng(42)
        n = 100
        score_raw = rng.uniform(0.5, 5.0, size=n).astype(np.float64)
        is_fallback = np.zeros(n, dtype=bool)
        is_fallback[:10] = True
        n_train = rng.integers(10, 300, size=n).astype(np.int64)
        result = kde._compute_thresholds_by_size_from_arrays(score_raw, is_fallback, n_train, contamination=0.05)
        self.assertIn("enabled", result)
        self.assertIn("cuts", result)
        self.assertIn("thresholds", result)
        self.assertIn("counts", result)
        for bucket in ["small", "medium", "large"]:
            self.assertIn(bucket, result["thresholds"])
            self.assertIn(bucket, result["counts"])
        for v in result["thresholds"].values():
            self.assertTrue(np.isfinite(float(v)) and float(v) > 0.0)

    def test_sample_group_indices_respects_cap(self):
        """Verifica amostragem estratificada por mes/sinal com cap respeitado e indices ordenados."""
        idx = np.arange(12, dtype=np.int64)
        data_lancto = pd.Series(pd.to_datetime(["2025-01-01"] * 6 + ["2025-02-01"] * 6))
        sign = pd.Series(["positive", "negative"] * 6)
        out = kde._sample_group_indices(
            idx,
            data_lancto_series=data_lancto,
            sign_series=sign,
            cap=5,
            random_state=11,
        )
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

    def test_size_bucket_for_n_train_thresholds_disabled_defaults_medium(self):
        self.assertEqual(kde._size_bucket_for_n_train(10, None), kde.SIZE_BUCKET_MEDIUM)

    def test_threshold_for_size_bucket_invalid_value_falls_back(self):
        cfg = {"enabled": True, "thresholds": {kde.SIZE_BUCKET_SMALL: "invalid"}}
        val = kde._threshold_for_size_bucket(kde.SIZE_BUCKET_SMALL, 1.23, cfg)
        self.assertEqual(val, 1.23)

    def test_compute_thresholds_by_size_from_arrays_no_individual_groups(self):
        score_raw = np.array([1.0, 2.0], dtype=np.float64)
        is_fallback = np.array([True, True], dtype=bool)
        n_train = np.array([0, 0], dtype=np.int64)
        out = kde._compute_thresholds_by_size_from_arrays(score_raw, is_fallback, n_train, contamination=0.05)
        self.assertFalse(bool(out["enabled"]))
        self.assertEqual(out["reason"], "no_individual_groups")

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
                    "atipico": 1,
                    "atipico_degree": 1.2,
                    "is_new_account": False,
                    "is_fallback": False,
                    "score_raw": 1.2,
                }
            ]
        )

        with (
            patch.object(kde, "tqdm", _DummyTqdm),
            patch.object(kde, "_load_panels", return_value=(base_df.copy(), base_df.copy(), base_df.copy())),
            patch.object(kde, "_validate_required_columns"),
            patch.object(kde, "_prepare_reference_keys", side_effect=lambda x: x.copy()),
            patch.object(kde, "_train_kde_models", return_value=({}, {"n_train": 1}, {"kde_models_trained": 0, "train_groups_fallback": 0, "n_train_distribution": {"p25": 1.0, "p50": 1.0, "p75": 1.0, "max": 1.0}})),
            patch.object(kde, "_stream_group_scores", return_value=(np.array([1.0], dtype=np.float64), np.array([False], dtype=bool), np.array([5], dtype=np.int64))),
            patch.object(kde, "_compute_thresholds_by_size_from_arrays", return_value={"enabled": False, "thresholds": {}, "cuts": {}}),
            patch.object(kde, "_build_score_groups", return_value=group_scores),
            patch.object(kde, "_load_iqr_dictionary", return_value=(pd.DataFrame([{"no_conta_5d": "10000", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 10.0}]), pd.DataFrame([{"no_conta_1d": "1", "sign": "positive", "avg": 10.0, "median": 10.0}]))),
            patch.object(kde, "_build_global_reference_stats", return_value=(10.0, 10.0)),
            patch.object(kde, "_enrich_with_reference_stats", side_effect=lambda result_df, *args, **kwargs: result_df.assign(avg=10.0, median=10.0)),
            patch.object(kde, "_compute_degree_stats", return_value={"count": 1.0, "mean": 1.2, "std": 0.0, "p50": 1.2, "p90": 1.2, "p95": 1.2, "p99": 1.2, "max": 1.2}),
            patch.object(kde, "_persist_model"),
            patch.object(kde, "_save_outputs"),
            patch.object(kde, "log_drift_event"),
            patch.object(kde, "log_execution_event"),
        ):
            kde.main()


class TestKdeadaptiveScoreOnly(unittest.TestCase):
    def test_persist_model_writes_score_only_keys_in_payload_and_meta(self):
        """Verifica que o treino persiste as chaves exigidas pelo score-only no payload e no meta."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _persist_minimal_model(Path(tmpdir), threshold=1.2)
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(int(container["score_only_schema_version"]), 1)
            self.assertAlmostEqual(float(container["global_avg"]), 123.45)
            self.assertAlmostEqual(float(container["global_median"]), 67.89)
            self.assertEqual(container["reference_base_column"], "mont_mi_w")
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

    def test_score_pipeline_raises_file_not_found_when_artifact_missing(self):
        with patch("models._kdeadaptive.MODEL_PATH", Path("/nonexistent/kdeadaptive.joblib")):
            with self.assertRaises(FileNotFoundError):
                kde.score_pipeline()

    def test_main_dispatches_to_score_pipeline_or_train_pipeline(self):
        """Verifica que main(score_only=True) chama score_pipeline e main() chama train_pipeline."""
        with patch.object(kde, "score_pipeline") as score_mock, patch.object(kde, "train_pipeline") as train_mock:
            kde.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()
        with patch.object(kde, "score_pipeline") as score_mock, patch.object(kde, "train_pipeline") as train_mock:
            kde.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()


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
    for (no_conta_5d, area_depto), grp in work.groupby(["no_conta_5d", "area_depto"], sort=False):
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
    rows = []
    work = df.reset_index(drop=True)
    X_all_raw, valid_all = kde._extract_kde_features(work, kde.KDE_FEATURE_COLUMNS)
    for (no_conta_5d, area_depto), grp in work.groupby(["no_conta_5d", "area_depto"], sort=False):
        grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
        X_grp_raw = X_all_raw[grp_idx, :]
        grp_valid_mask = valid_all[grp_idx]
        X_score = X_grp_raw[grp_valid_mask, :] if np.any(grp_valid_mask) else X_grp_raw
        key = f"{str(no_conta_5d)}|{str(area_depto)}"
        is_new_account = bool(key not in kde_models)
        is_fallback = is_new_account
        kde_entry = kde_models.get(key, global_kde)
        n_train = int(kde_entry.get("n_train", 0)) if isinstance(kde_entry, dict) else 0
        size_bucket = kde._size_bucket_for_n_train(n_train, thresholds_by_size)
        raw_score = kde._score_group(X_score, kde_entry)
        if is_fallback:
            threshold_used = float(threshold_global)
        else:
            threshold_used = float(kde._threshold_for_size_bucket(size_bucket, threshold, thresholds_by_size))
        atipico_degree = float(raw_score / max(threshold_used, 1e-12))
        rows.append(
            {
                "no_conta_5d": str(no_conta_5d),
                "area_depto": str(area_depto),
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
    test.assertEqual(set(left.keys()), set(right.keys()))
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
            got_wrapper = kde._sample_group_indices(idx_all, df["data_lancto"], df["sign"], cap, rs)
            got_coded = kde._sample_group_indices_coded(idx_all, months_code, sign_code, cap=cap, random_state=rs)
            np.testing.assert_array_equal(got_wrapper, expected)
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

        scores, is_fallback, n_train = kde._stream_group_scores(score_df, kde_models=kde_models, global_kde=global_kde, n_jobs=1)
        l_scores, l_is_fallback, l_n_train = _legacy_stream_group_scores(score_df, kde_models=kde_models, global_kde=global_kde)
        np.testing.assert_allclose(scores, l_scores, rtol=1e-9, atol=1e-12)
        np.testing.assert_array_equal(is_fallback, l_is_fallback)
        np.testing.assert_array_equal(n_train, l_n_train)

        thresholds_by_size = kde._compute_thresholds_by_size_from_arrays(scores, is_fallback, n_train, contamination=0.1)
        got = kde._build_score_groups(
            score_df, kde_models=kde_models, global_kde=global_kde, threshold=1.5, threshold_global=1.7, thresholds_by_size=thresholds_by_size, n_jobs=1
        )
        expected = _legacy_build_score_groups(
            score_df, kde_models=kde_models, global_kde=global_kde, threshold=1.5, threshold_global=1.7, thresholds_by_size=thresholds_by_size
        )
        self.assertEqual(got[["no_conta_5d", "area_depto"]].values.tolist(), expected[["no_conta_5d", "area_depto"]].values.tolist())
        for col in ["score_raw", "atipico_degree", "threshold_used"]:
            np.testing.assert_allclose(got[col].to_numpy(dtype=np.float64), expected[col].to_numpy(dtype=np.float64), rtol=1e-9, atol=1e-12)
        for col in ["atipico", "n_train", "size_bucket", "is_fallback", "is_new_account"]:
            self.assertEqual(got[col].tolist(), expected[col].tolist())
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
        row = out.loc[(out["no_conta_5d"] == conta) & (out["area_depto"] == area)].iloc[0]
        self.assertTrue(bool(row["is_fallback"]))
        self.assertFalse(bool(row["is_new_account"]))
        self.assertTrue(np.isnan(float(row["score_raw"])))
        self.assertEqual(int(row["atipico"]), 0)
        self.assertEqual(int(row["n_rows_valid"]), 0)
        self.assertGreater(int(row["n_rows_group"]), 0)
        small, no_valid = kde._count_small_groups(out)
        self.assertEqual(no_valid, 1)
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

    def _run(self, holdout_enabled: bool) -> tuple[list[int], dict, pd.DataFrame]:
        train = _holdout_panel(420, "2025-01-01", "2025-09-30", seed=1)
        test = _holdout_panel(150, "2025-10-01", "2025-12-31", seed=2)
        score = _holdout_panel(150, "2026-01-01", "2026-03-31", seed=3, shift_account="30000")
        fit_rows: list[int] = []
        real_train = kde._train_kde_models

        def _spy_train(df):
            fit_rows.append(int(len(df)))
            return real_train(df)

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
                patch.object(kde, "_load_panels", return_value=(train.copy(), test.copy(), score.copy())),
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
                kde.train_pipeline()
            meta = json.loads((tmp / "kdeadaptive_meta.json").read_text(encoding="utf-8"))
            output = pd.read_parquet(tmp / "kdeadaptive.parquet")
        return fit_rows, meta, output

    def test_auxiliary_fit_uses_only_train_rows_and_final_uses_train_plus_test(self):
        fit_rows, meta, _ = self._run(holdout_enabled=True)
        self.assertEqual(fit_rows, [420, 570])  # auxiliar (so painel_train) e final (train+test)
        block = meta["holdout_diagnostics"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["n_test"], 6)  # grupos (conta, depto) do painel_test
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
            self.assertIsNotNone(block[key])
        self.assertEqual(meta["threshold_test_calibrated"], block["threshold_test_calibrated"])

    def test_disabled_skips_auxiliary_fit_and_records_disabled_block(self):
        fit_rows, meta, _ = self._run(holdout_enabled=False)
        self.assertEqual(fit_rows, [570])
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNone(meta["holdout_diagnostics"]["anomaly_rate_test"])
        self.assertIsNone(meta["threshold_test_calibrated"])

    def test_score_is_identical_with_flag_on_or_off(self):
        _, meta_on, out_on = self._run(holdout_enabled=True)
        _, meta_off, out_off = self._run(holdout_enabled=False)
        self.assertEqual(meta_on["threshold"], meta_off["threshold"])
        self.assertEqual(meta_on["threshold_global"], meta_off["threshold_global"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on.reset_index(drop=True), out_off.reset_index(drop=True))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



