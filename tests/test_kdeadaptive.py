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
            threshold_test_calibrated=1.35,
            threshold_delta_abs=0.15,
            threshold_delta_rel=0.125,
            threshold_stability_warning=False,
            n_kde_models_trained=1,
            n_kde_models_fallback=0,
            score_groups_individual=1,
            n_train_distribution={"p25": 10.0, "p50": 20.0, "p75": 30.0, "max": 200.0},
            score_groups=1,
            score_groups_fallback=0,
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
                    threshold_test_calibrated=1.35,
                    threshold_delta_abs=0.15,
                    threshold_delta_rel=0.125,
                    threshold_stability_warning=True,
                    n_kde_models_trained=7,
                    n_kde_models_fallback=3,
                    score_groups_individual=7,
                    n_train_distribution={"p25": 10.0, "p50": 20.0, "p75": 30.0, "max": 200.0},
                    score_groups=10,
                    score_groups_fallback=3,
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
                self.assertTrue(bool(meta["threshold_stability_warning"]))
                self.assertEqual(meta["freq_postprocessing"], "nao_aplicavel_kde_nao_usa_predicao_de_frequencias")
                self.assertEqual(int(meta["n_kde_models_trained"]) + int(meta["n_kde_models_fallback"]), int(meta["score_groups"]))
                self.assertEqual(int(meta["score_groups_individual"]), 7)
                self.assertTrue(bool(meta["thresholds_by_size"]["enabled"]))
                self.assertIn("size_bucket_q1", meta["parameters"])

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


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



