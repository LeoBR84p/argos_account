import io
import json
import logging
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# _fastabod nao importa pyod: o score usa models._abod_core.AbodVectorized.
from models import _fastabod as fastabod
from models._abod_core import AbodVectorized
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _identity_scaler(n_features: int = 7) -> StandardScaler:
    """StandardScaler ajustado de forma que transform(X) == X (media 0, escala 1)."""
    scaler = StandardScaler().fit(np.array([[-1.0] * n_features, [1.0] * n_features]))
    scaler.mean_ = np.zeros(n_features)
    scaler.scale_ = np.ones(n_features)
    return scaler


def _holdout_panel(n: int, seed: int, start: str, days: int, z_shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, size=n), unit="D")
    return pd.DataFrame(
        {
            "id": [f"{seed}-{i}" for i in range(n)],
            "emp": ["E1"] * n,
            "no_doc": [f"D{seed}-{i}" for i in range(n)],
            "tipo_doc": ["AA"] * n,
            "no_conta_5d": rng.choice(["11001", "21002"], size=n),
            "area_depto": ["ADM"] * n,
            "data_lancto": dates,
            "mont_mi": rng.normal(100.0, 10.0, size=n),
            "mont_mi_z": rng.normal(size=n) + z_shift,
            "tipo_doc_hot": rng.integers(0, 2, size=n).astype(float),
            "sin_data": rng.uniform(-1.0, 1.0, size=n),
            "cos_data": rng.uniform(-1.0, 1.0, size=n),
            "dias_ultimo": rng.integers(1, 30, size=n).astype(float),
            "e_primeiro": rng.integers(0, 2, size=n).astype(float),
            "log1p_var_median_3m": rng.normal(0.0, 0.1, size=n),
        }
    )


_HOLDOUT_IQR_PAYLOAD = {
    "feature": "mont_mi",
    "rows": [{"no_conta_5d": "11001", "area_depto": "ADM", "sign": "positive", "avg": 100.0, "median": 99.0}],
    "rows_no_conta_1d": [
        {"no_conta_1d": "1", "sign": "positive", "avg": 100.0, "median": 99.0},
        {"no_conta_1d": "2", "sign": "positive", "avg": 100.0, "median": 99.0},
    ],
}
# painel_test com mont_mi_z deslocado: permite verificar que o auxiliar nao viu nenhuma linha do painel_test
_HOLDOUT_TEST_SHIFT = 50.0
_HOLDOUT_N_TRAIN = 120
_HOLDOUT_N_TEST = 40


class _FakeHoldoutModel:
    """Modelo deterministico: grau = soma das features; threshold_ = quantil (1 - contamination) do treino."""

    def __init__(self, X: np.ndarray, contamination: float):
        X = np.asarray(X, dtype=np.float64)
        self.decision_scores_ = X.sum(axis=1)
        self.threshold_ = float(np.quantile(self.decision_scores_, 1.0 - contamination))
        self.location_ = X.mean(axis=0)
        self.covariance_ = np.eye(X.shape[1])

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64).sum(axis=1)


def _run_fastabod_train_pipeline(tmp: Path, holdout_enabled: bool, train_only: bool = False) -> tuple[list[np.ndarray], pd.DataFrame | None, dict]:
    """Executa o main() real (treino + score; so treino com train_only, sem painel_score) em diretorio temporario;
    devolve (matrizes recebidas pelo fit, saida ou None, meta)."""
    train_path, test_path, score_path = tmp / "train.parquet", tmp / "test.parquet", tmp / "score.parquet"
    iqr_path = tmp / "dict_iqr.json"
    _holdout_panel(_HOLDOUT_N_TRAIN, 1, "2024-01-01", 270).to_parquet(train_path, index=False)
    _holdout_panel(_HOLDOUT_N_TEST, 2, "2024-10-01", 90, z_shift=_HOLDOUT_TEST_SHIFT).to_parquet(test_path, index=False)
    score = _holdout_panel(60, 3, "2025-01-01", 90)
    # linhas extremas garantem atipicos na saida
    score.loc[score.index[:5], "mont_mi_z"] = 500.0
    score.to_parquet(score_path, index=False)
    iqr_path.write_text(json.dumps(_HOLDOUT_IQR_PAYLOAD), encoding="utf-8")
    fit_inputs: list[np.ndarray] = []

    def _spy_fit(X):
        fit_inputs.append(np.array(X, copy=True))
        return _FakeHoldoutModel(X, float(fastabod.FABOD_CONTAMINATION))

    null_logger = logging.getLogger("fastabod_holdout_test")
    null_logger.addHandler(logging.NullHandler())
    null_logger.propagate = False
    patchers = [
        patch.object(fastabod, "TRAIN_PATH", train_path),
        patch.object(fastabod, "TEST_PATH", test_path),
        patch.object(fastabod, "SCORE_PATH", tmp / "ausente.parquet" if train_only else score_path),
        patch.object(fastabod, "DICT_IQR_PATH", iqr_path),
        patch.object(fastabod, "MODEL_PATH", tmp / "model.joblib"),
        patch.object(fastabod, "MODEL_META_PATH", tmp / "meta.json"),
        patch.object(fastabod, "OUTPUT_CSV_PATH", tmp / "out.csv"),
        patch.object(fastabod, "OUTPUT_PARQUET_PATH", tmp / "out.parquet"),
        patch.object(fastabod, "MODEL_ARTIFACTS_DIR", tmp),
        patch.object(fastabod, "OUTPUT_DIR", tmp),
        patch.object(fastabod, "HOLDOUT_DIAGNOSTICS", holdout_enabled),
        patch.object(fastabod, "get_general_logger", return_value=null_logger),
        patch.object(fastabod, "get_drift_logger", return_value=null_logger),
        patch.object(fastabod, "_fit_fabod", side_effect=_spy_fit),
    ]
    with ExitStack() as stack:
        for p in patchers:
            stack.enter_context(p)
        stack.enter_context(redirect_stdout(io.StringIO()))
        fastabod.main(train_only=train_only)
    output = None if train_only else pd.read_parquet(tmp / "out.parquet")
    meta = json.loads((tmp / "meta.json").read_text(encoding="utf-8"))
    return fit_inputs, output, meta


class _DummyABOD:
    def __init__(self, threshold: float, decisions: list[float], n_duplicates_removed: int = 0):
        self.threshold_ = float(threshold)
        self.decision_scores_ = np.asarray(decisions, dtype=np.float64)
        self.n_duplicates_removed_ = int(n_duplicates_removed)
        self.n_train_ = int(len(decisions))
        self.n_neighbors_ = 10


def _training_meta() -> dict:
    return {
        "training_rows_total": 1000,
        "training_rows_fit": 1000,
        "training_period_start": "2024-01-01",
        "training_period_end": "2025-09-30",
        "global_avg": 12.5,
        "global_median": 9.75,
    }


def _persist_kwargs(model, **overrides) -> dict:
    kwargs = dict(
        model=model,
        scaler=_identity_scaler(),
        feature_names=list(fastabod.FEATURE_NAMES),
        training_meta=_training_meta(),
        holdout=fastabod._build_holdout_diagnostics(
            enabled=True,
            threshold_train_only=-0.0007,
            threshold_test_calibrated=-0.0006,
            anomaly_rate_test=0.003,
            n_test=400,
            n_test_scored=400,
        ),
    )
    kwargs.update(overrides)
    return kwargs


class TestFastABOD(unittest.TestCase):
    def _build_minimal_score_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "emp": ["E1", "E1", "E1"],
                "no_doc": ["D1", "D2", "D3"],
                "tipo_doc": ["AA", "AA", "AA"],
                "no_conta_5d": ["10000", "10000", "10000"],
                "area_depto": ["ADM", "ADM", "ADM"],
                "data_lancto": pd.to_datetime(["2025-10-01", "2025-10-02", "2025-10-03"]),
                "mont_mi": [10.0, 20.0, 30.0],
                "mont_mi_z": [0.0, 1.0, 2.0],
                "tipo_doc_hot": [0, 1, 1],
                "sin_data": [0.1, 0.2, 0.3],
                "cos_data": [0.9, 0.8, 0.7],
                "dias_ultimo": [1.0, 2.0, 3.0],
                "e_primeiro": [0, 1, 0],
                "log1p_var_median_3m": [0.05, 0.06, 0.07],
                "no_conta_1d": ["1", "1", "1"],
                "sign": ["positive", "positive", "positive"],
            }
        )

    def test_predict_fastabod_rule_and_degree_signal(self):
        """Verifica regra oficial: atipico=1 quando atipico_degree > threshold_train_model, sem negar score."""
        score_df = self._build_minimal_score_df()

        class Model:
            def decision_function(self, X):
                return np.array([-0.004, -0.001, -0.0005], dtype=np.float64)

        out = fastabod._predict_fabod(
            model=Model(),
            scaler=_identity_scaler(),
            score_df=score_df,
            threshold_train_model=-0.0015,
        )
        self.assertTrue((out["atipico"] == np.array([0, 1, 1], dtype=np.int8)).all())
        self.assertTrue(
            np.allclose(
                out["atipico_degree"].to_numpy(dtype=np.float32),
                np.array([-0.004, -0.001, -0.0005], dtype=np.float32),
            )
        )

    def test_predict_fastabod_nan_scores_are_not_atipico_and_are_counted(self):
        """Verifica que score NaN (menos de 2 pares validos) vira atipico=0 e e contado em score_nan_rows."""
        score_df = self._build_minimal_score_df()

        class Model:
            def decision_function(self, X):
                return np.array([np.nan, -0.001, np.nan], dtype=np.float64)

        out = fastabod._predict_fabod(model=Model(), scaler=_identity_scaler(), score_df=score_df, threshold_train_model=-999.0)
        self.assertEqual(out["atipico"].tolist(), [0, 1, 0])
        self.assertEqual(fastabod._count_nan_scores(out), 2)

    def test_fit_fabod_uses_abod_vectorized_and_is_picklable(self):
        """Verifica que _fit_fabod devolve AbodVectorized com threshold finito, dedup e round-trip por joblib."""
        rng = np.random.default_rng(107)
        X_train = rng.normal(size=(120, 7))
        X_train = np.vstack([X_train, X_train[:5]])
        model = fastabod._fit_fabod(X_train)
        self.assertIsInstance(model, AbodVectorized)
        self.assertEqual(model.n_duplicates_removed_, 5)
        self.assertEqual(model.n_train_, 120)
        self.assertTrue(np.isfinite(model.threshold_))
        self.assertLessEqual(model.threshold_, 0.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "m.joblib"
            joblib.dump({"model": model}, path)
            loaded = joblib.load(path)["model"]
        X_score = rng.normal(size=(30, 7))
        np.testing.assert_allclose(loaded.decision_function(X_score), model.decision_function(X_score), rtol=0.0, atol=0.0)

    def test_fit_fabod_raises_when_threshold_not_finite(self):
        """Verifica ValueError quando o threshold do treino nao e finito."""

        class _NanAbod:
            def __init__(self, **kwargs):
                _ = kwargs
                self.threshold_ = float("nan")

            def fit(self, X):
                return self

        with patch("models._fastabod.AbodVectorized", _NanAbod):
            with self.assertRaises(ValueError):
                fastabod._fit_fabod(np.zeros((10, 7)))
        with patch("models._fastabod.FABOD_METHOD", "default"):
            with self.assertRaises(ValueError):
                fastabod._fit_fabod(np.zeros((10, 7)))

    def test_calibrate_threshold_test_outputs(self):
        """Verifica threshold calibrado (quantil 1 - contamination), n_test_scored e anomaly_rate_test vs threshold do auxiliar."""
        test_df = self._build_minimal_score_df()
        decisions = np.array([-0.004, np.nan, -0.001], dtype=np.float64)

        class Model:
            def decision_function(self, X):
                return decisions[: len(X)]

        with patch("models._fastabod.FABOD_CONTAMINATION", 0.25):
            threshold, n_test, rate = fastabod._calibrate_threshold_test(Model(), _identity_scaler(), test_df, -0.002)
        finite = decisions[np.isfinite(decisions)]
        self.assertEqual(n_test, int(finite.size))
        self.assertAlmostEqual(threshold, float(np.quantile(finite, 0.75)), places=10)
        # fracao sobre todo o painel_test; NaN nunca conta como atipico
        self.assertAlmostEqual(rate, float(np.sum(finite > -0.002)) / len(decisions), places=10)
        self.assertEqual(fastabod._calibrate_threshold_test(Model(), _identity_scaler(), test_df.iloc[0:0], -0.002), (None, 0, None))

    def test_build_holdout_diagnostics_disabled_is_null(self):
        """HOLDOUT_DIAGNOSTICS=False: bloco com enabled=False e diagnosticos nulos."""
        disabled = fastabod._build_holdout_diagnostics(enabled=False)
        self.assertFalse(disabled["enabled"])
        self.assertEqual(disabled["holdout_months"], fastabod.TEST_HOLDOUT_MONTHS)
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs",
                    "threshold_delta_rel", "threshold_stability_warning", "n_test", "n_test_scored"]:
            self.assertIsNone(disabled[key])

    def test_batch_scoring_matches_full_scoring(self):
        """Verifica que batch scoring produz os mesmos graus do score completo."""
        score_df = self._build_minimal_score_df().loc[np.arange(3).repeat(100)].reset_index(drop=True)

        class Model:
            def decision_function(self, X):
                return -np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1) / 1000.0

        with patch("models._fastabod.FABOD_SCORE_BATCH_SIZE", 50):
            out_batch = fastabod._predict_fabod(
                model=Model(),
                scaler=_identity_scaler(),
                score_df=score_df,
                threshold_train_model=-999.0,
            )

        X_full, _ = fastabod._prepare_scalar_matrix(score_df)
        self.assertEqual(X_full.dtype, np.float64)
        full_decision = Model().decision_function(X_full).astype(np.float32)
        self.assertTrue(np.allclose(out_batch["atipico_degree"].to_numpy(dtype=np.float32), full_decision))

    def test_prepare_scalar_matrix_without_embeddings(self):
        """Verifica que matriz do FastABOD usa apenas 7 features escalares em float64."""
        df = self._build_minimal_score_df()
        X, feature_names = fastabod._prepare_scalar_matrix(df)
        self.assertEqual(X.shape[1], 7)
        self.assertEqual(X.dtype, np.float64)
        self.assertEqual(len(feature_names), 7)
        self.assertEqual(feature_names, list(fastabod.FEATURE_NAMES))
        with self.assertRaises(KeyError):
            fastabod._prepare_scalar_matrix(df.drop(columns=["mont_mi_z"]).assign(mont_mi_wz=1.0))

    def test_predict_applies_training_scaler_before_abod(self):
        """O ABOD recebe as features padronizadas pelo scaler do treino (media/desvio do treino, nao do score);
        mont_mi_z (coluna 0) passa sem reescala (ja na regua winsorizada do painel_train)."""
        score_df = self._build_minimal_score_df()
        X_raw, _ = fastabod._prepare_scalar_matrix(score_df)
        rng = np.random.default_rng(3)
        X_train = rng.normal(loc=5.0, scale=[1, 0.5, 0.7, 0.7, 40.0, 0.3, 0.2], size=(200, 7))
        scaler = fastabod._fit_feature_scaler(X_train)
        seen: list[np.ndarray] = []

        class Model:
            def decision_function(self, X):
                seen.append(np.array(X, copy=True))
                return np.zeros(len(X))

        fastabod._predict_fabod(model=Model(), scaler=scaler, score_df=score_df, threshold_train_model=0.0)
        expected = (X_raw - X_train.mean(axis=0)) / X_train.std(axis=0)
        expected[:, fastabod.FEATURE_NAMES.index("mont_mi_z")] = X_raw[:, fastabod.FEATURE_NAMES.index("mont_mi_z")]
        np.testing.assert_allclose(seen[0], expected, rtol=1e-12)

    def test_feature_scaler_constant_column_gets_unit_scale(self):
        X = np.column_stack([np.arange(10.0), np.full(10, 3.0)])
        scaler = fastabod._fit_feature_scaler(X)
        self.assertEqual(float(scaler.scale_[1]), 1.0)
        np.testing.assert_allclose(fastabod._scale_features(scaler, X)[:, 1], 0.0)

    def test_standardization_removes_dias_ultimo_dominance(self):
        """Evidencia (audit_scalar/e5_abod.py): sem escala, dias_ultimo (dias) explica quase toda a distancia aos
        vizinhos usados pelo ABOD; com o scaler do modulo, nenhuma feature domina."""
        rng = np.random.default_rng(3)
        n = 1500
        X = np.column_stack([
            rng.normal(size=n), (rng.random(n) < 0.7).astype(float), np.sin(rng.uniform(0, 2 * np.pi, n)),
            np.cos(rng.uniform(0, 2 * np.pi, n)), rng.exponential(60, n).round(), (rng.random(n) < 0.05).astype(float),
            rng.normal(size=n),
        ])

        def _dias_share(M: np.ndarray) -> float:
            ind = NearestNeighbors(n_neighbors=11).fit(M).kneighbors(M, return_distance=False)[:, 1:]
            diff2 = (M[ind] - M[:, None, :]) ** 2
            return float(diff2[..., 4].sum() / diff2.sum())

        self.assertGreater(_dias_share(X), 0.8)
        scaled = fastabod._scale_features(fastabod._fit_feature_scaler(X), X)
        self.assertLess(_dias_share(scaled), 0.4)

    def test_compute_threshold_delta_uses_abs_negative_denominator(self):
        """Verifica formula com threshold negativo: delta_rel = abs(delta)/abs(threshold_train_model)."""
        delta_abs, delta_rel = fastabod._compute_threshold_delta(-0.0008, -0.0006)
        self.assertAlmostEqual(delta_abs, 0.0002, places=8)
        self.assertAlmostEqual(delta_rel, 0.25, places=8)
        self.assertEqual(fastabod._compute_threshold_delta(0.0, -0.1)[1], 0.0)

    def test_no_score_samples_or_pyod_in_module(self):
        """Verifica contrato: modulo usa apenas decision_function, sem score_samples, sem pyod e sem supressao de warnings."""
        module_text = (SRC / "models" / "_fastabod.py").read_text(encoding="utf-8")
        self.assertNotIn("score_samples(", module_text)
        self.assertNotIn("pyod", module_text)
        self.assertNotIn("catch_warnings", module_text)
        self.assertIn("from models._abod_core import AbodVectorized", module_text)

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios incluindo anomaly_degree_definition, dedup, sem contagens do score e sem afirmacoes empiricas."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "fastabod.joblib"
            meta_path = tmp / "fastabod_meta.json"
            model = _DummyABOD(threshold=-0.0007, decisions=[-0.004, -0.002, -0.0006], n_duplicates_removed=4)
            with patch("models._fastabod.MODEL_ARTIFACTS_DIR", tmp), patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path):
                fastabod._persist_model(**_persist_kwargs(model, feature_names=["f1", "f2", "f3", "f4", "f5", "f6", "f7"]))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "FastABOD")
            self.assertEqual(meta["anomaly_degree_definition"], "-Var(wcos) sobre pares de k vizinhos")
            self.assertNotIn("score_definition", meta)
            self.assertIn("AbodVectorized", meta["implementation"])
            self.assertIn("signal_note", meta)
            self.assertIn("complementarity_note", meta)
            self.assertNotIn("~0.9", meta["complementarity_note"])
            self.assertIn("embedding_dicts_required", meta)
            self.assertEqual(meta["embedding_dicts_required"], [])
            self.assertEqual(meta["n_duplicates_removed"], 4)
            self.assertEqual(meta["n_train_distinct"], 3)
            # contagens do score (score_nan_rows etc.) vao para o log de drift do score, nao para o meta do treino
            for key in ("score_nan_rows", "score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
                self.assertNotIn(key, meta)
            self.assertEqual(meta["parameters"]["algorithm"], fastabod.FABOD_ALGORITHM)
            self.assertEqual(meta["parameters"]["matrix_dtype"], "float64")
            self.assertAlmostEqual(float(meta["threshold_degree"]), -0.0007)
            for removed in ("anomaly_rate_train", "threshold_train_model", "threshold_test_calibrated", "n_test_calibrated",
                            "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel", "threshold_stability_warning",
                            "reference_base_column"):
                self.assertNotIn(removed, meta)
            holdout = meta["holdout_diagnostics"]
            self.assertTrue(holdout["enabled"])
            self.assertEqual(holdout["method"], fastabod.HOLDOUT_METHOD_NOTE)
            self.assertAlmostEqual(float(holdout["threshold_train_only"]), -0.0007)
            self.assertAlmostEqual(float(holdout["threshold_test_calibrated"]), -0.0006)
            self.assertAlmostEqual(float(holdout["threshold_delta_abs"]), abs(-0.0007 - (-0.0006)))
            self.assertAlmostEqual(float(holdout["threshold_delta_rel"]), abs(-0.0007 - (-0.0006)) / abs(-0.0007))
            self.assertAlmostEqual(float(holdout["anomaly_rate_test"]), 0.0030)
            self.assertEqual(holdout["n_test_scored"], 400)
            self.assertEqual(holdout["n_test"], 400)
            # scaler persistido (lido tambem pelo analyze_contamination)
            self.assertIsInstance(payload["feature_scaler"], StandardScaler)
            self.assertEqual(payload["scaled_feature_names"], ["f1", "f2", "f3", "f4", "f5", "f6", "f7"])
            self.assertEqual(sorted(meta["feature_scaling"]["scale"]), sorted(["f1", "f2", "f3", "f4", "f5", "f6", "f7"]))

    def test_persist_model_rejects_non_finite_threshold(self):
        """Verifica que threshold NaN aborta a persistencia (nunca grava NaN no meta)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch("models._fastabod.MODEL_ARTIFACTS_DIR", tmp), patch("models._fastabod.MODEL_PATH", tmp / "m.joblib"), patch("models._fastabod.MODEL_META_PATH", tmp / "m.json"):
                with self.assertRaises(ValueError):
                    fastabod._persist_model(**_persist_kwargs(_DummyABOD(threshold=float("nan"), decisions=[-0.1])))
                with self.assertRaises(KeyError):
                    fastabod._persist_model(**_persist_kwargs(_DummyABOD(threshold=-0.1, decisions=[-0.1]), training_meta={"training_rows_total": 1}))

    def _perf_score_1m_points(self):
        """Opcional: benchmark local do score de 1M pontos (nao executado por descoberta padrao)."""
        rng = np.random.default_rng(107)
        X_train = rng.normal(size=(20_000, 7))
        X_score = rng.normal(size=(1_000_000, 7))
        model = fastabod._fit_fabod(X_train)
        all_scores = model.decision_function(X_score)
        self.assertEqual(all_scores.shape[0], 1_000_000)


class TestFastabodMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._fastabod.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                fastabod.main()

    def test_raises_when_test_panel_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._fastabod.TRAIN_PATH", fake_train):
                with patch("models._fastabod.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        fastabod.main()


class TestFastabodScoreOnly(unittest.TestCase):
    def _persist_dummy(self, tmp: Path, model) -> tuple[Path, Path]:
        model_path = tmp / "fastabod.joblib"
        meta_path = tmp / "fastabod_meta.json"
        with patch("models._fastabod.MODEL_ARTIFACTS_DIR", tmp), patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path):
            fastabod._persist_model(**_persist_kwargs(model))
        return model_path, meta_path

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que _persist_model grava as chaves de score-only no payload joblib e no meta.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = self._persist_dummy(tmp, _DummyABOD(threshold=-0.0007, decisions=[-0.004, -0.002, -0.0006]))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], fastabod.SCORE_ONLY_SCHEMA_VERSION)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5)
            self.assertAlmostEqual(float(container["global_median"]), 9.75)
            self.assertAlmostEqual(float(container["threshold_degree"]), -0.0007)
            self.assertNotIn("reference_base_column", container)
        self.assertEqual(fastabod.SCORE_ONLY_SCHEMA_VERSION, 2)
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertEqual(payload["feature_names"], list(fastabod.FEATURE_NAMES))
        self.assertEqual(payload["scaled_feature_names"], list(fastabod.FEATURE_NAMES))
        self.assertIsInstance(payload["feature_scaler"], StandardScaler)
        self.assertNotIn("scalar_features", payload)
        self.assertNotIn("fill_values", payload)

    def test_load_score_artifact_requires_feature_scaler(self):
        """Artefato sem feature_scaler (treinado antes da padronizacao) exige retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = self._persist_dummy(tmp, _DummyABOD(threshold=-0.0007, decisions=[-0.004, -0.002, -0.0006]))
            iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            iqr_path.write_text("{}", encoding="utf-8")
            score_path.touch()
            with patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path), \
                patch("models._fastabod.DICT_IQR_PATH", iqr_path), patch("models._fastabod.SCORE_PATH", score_path):
                _, payload = fastabod._load_score_artifact()
                self.assertIsInstance(payload["feature_scaler"], StandardScaler)
                del payload["feature_scaler"]
                joblib.dump(payload, model_path)
                with self.assertRaises(RuntimeError) as ctx:
                    fastabod._load_score_artifact()
        self.assertIn("feature_scaler", str(ctx.exception))

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que score_pipeline falha pedindo retreino quando o meta nao tem score_only_schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "fastabod.joblib"
            meta_path = tmp / "fastabod_meta.json"
            iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            for path in (model_path, iqr_path, score_path):
                path.touch()
            meta_path.write_text(
                json.dumps({"model_type": "FastABOD", "threshold_train_model": -0.0007, "global_avg": 1.0, "global_median": 1.0}),
                encoding="utf-8",
            )
            with patch("models._fastabod.MODEL_PATH", model_path), patch("models._fastabod.MODEL_META_PATH", meta_path), patch("models._fastabod.DICT_IQR_PATH", iqr_path), patch("models._fastabod.SCORE_PATH", score_path):
                with self.assertRaises(RuntimeError) as ctx:
                    fastabod.score_pipeline()
        message = str(ctx.exception)
        self.assertIn("score_only_schema_version", message)
        self.assertIn("Reexecute o treino", message)

    def test_score_pipeline_raises_when_inputs_missing(self):
        """Verifica que score_pipeline exige artefato, meta, dict_iqr e painel_score."""
        with patch("models._fastabod.MODEL_PATH", Path("/nonexistent/fastabod.joblib")):
            with self.assertRaises(FileNotFoundError):
                fastabod.score_pipeline()

    def test_main_dispatches_train_or_score_pipeline(self):
        """main(): treino e depois score; score_only so score; train_only so treino; ambos juntos e erro."""
        calls: list[str] = []
        with patch("models._fastabod.train_pipeline", side_effect=lambda: calls.append("train")), patch("models._fastabod.score_pipeline", side_effect=lambda: calls.append("score")):
            fastabod.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            fastabod.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            fastabod.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                fastabod.main(score_only=True, train_only=True)

    def test_train_only_does_not_read_score_panel(self):
        """--train-only: treina sem painel_score (SCORE_PATH inexistente), nao grava saida e o meta nao guarda nada do score."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fit_inputs, output, meta = _run_fastabod_train_pipeline(Path(tmpdir), holdout_enabled=False, train_only=True)
            self.assertFalse((Path(tmpdir) / "out.parquet").exists())
        self.assertIsNone(output)
        self.assertEqual(len(fit_inputs), 1)
        self.assertNotIn("score", meta["input_files"])
        for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
            self.assertNotIn(key, meta)


class TestFastABODHoldoutDiagnostics(unittest.TestCase):
    def test_auxiliary_fit_uses_only_train_panel(self):
        """HOLDOUT_DIAGNOSTICS=True: modelo final ajustado em train+test e auxiliar SO no painel_train."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fit_inputs, _, meta = _run_fastabod_train_pipeline(Path(tmpdir), holdout_enabled=True)
        self.assertEqual(len(fit_inputs), 2)
        final_X, aux_X = fit_inputs
        self.assertEqual(final_X.shape[0], _HOLDOUT_N_TRAIN + _HOLDOUT_N_TEST)
        self.assertEqual(aux_X.shape[0], _HOLDOUT_N_TRAIN)
        # o ABOD recebe matrizes padronizadas: o auxiliar tem scaler proprio ajustado so no painel_train
        np.testing.assert_allclose(aux_X.mean(axis=0)[[2, 3, 4, 6]], 0.0, atol=1e-9)
        np.testing.assert_allclose(final_X.mean(axis=0)[[2, 3, 4, 6]], 0.0, atol=1e-9)
        # coluna 0 = mont_mi_z em passthrough (identidade no scaler); so o final ve o painel_test deslocado
        # (+_HOLDOUT_TEST_SHIFT): cauda de 40 linhas separada
        self.assertLess(float(aux_X[:, 0].max()), 5.0)
        self.assertEqual(int((final_X[:, 0] > _HOLDOUT_TEST_SHIFT / 2).sum()), _HOLDOUT_N_TEST)
        holdout = meta["holdout_diagnostics"]
        self.assertTrue(holdout["enabled"])
        self.assertEqual(holdout["n_test"], _HOLDOUT_N_TEST)
        self.assertEqual(holdout["holdout_months"], fastabod.TEST_HOLDOUT_MONTHS)
        self.assertIsNotNone(holdout["threshold_train_only"])
        self.assertIsNotNone(holdout["threshold_test_calibrated"])
        # painel_test deslocado (deriva): taxa fora da amostra acima da contamination configurada
        self.assertGreater(float(holdout["anomaly_rate_test"]), float(holdout["contamination"]))
        self.assertLessEqual(float(holdout["anomaly_rate_test"]), 1.0)
        self.assertEqual(holdout["n_test_scored"], _HOLDOUT_N_TEST)
        self.assertAlmostEqual(
            float(holdout["threshold_delta_abs"]),
            abs(float(holdout["threshold_train_only"]) - float(holdout["threshold_test_calibrated"])),
            places=8,
        )

    def test_disabled_skips_auxiliary_fit(self):
        """HOLDOUT_DIAGNOSTICS=False: um unico ajuste e diagnosticos nulos no meta."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fit_inputs, _, meta = _run_fastabod_train_pipeline(Path(tmpdir), holdout_enabled=False)
        self.assertEqual(len(fit_inputs), 1)
        self.assertEqual(fit_inputs[0].shape[0], _HOLDOUT_N_TRAIN + _HOLDOUT_N_TEST)
        holdout = meta["holdout_diagnostics"]
        self.assertFalse(holdout["enabled"])
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs",
                    "threshold_delta_rel", "threshold_stability_warning"]:
            self.assertIsNone(holdout[key])

    def test_score_identical_with_or_without_diagnostics(self):
        """O score (atipico e threshold de decisao) nao depende de HOLDOUT_DIAGNOSTICS."""
        with tempfile.TemporaryDirectory() as tmp_on, tempfile.TemporaryDirectory() as tmp_off:
            _, out_on, meta_on = _run_fastabod_train_pipeline(Path(tmp_on), holdout_enabled=True)
            _, out_off, meta_off = _run_fastabod_train_pipeline(Path(tmp_off), holdout_enabled=False)
        self.assertEqual(meta_on["threshold_degree"], meta_off["threshold_degree"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on, out_off)


class TestFastABODMontMiZPassthrough(unittest.TestCase):
    """mont_mi_z ja vem padronizado pela regua winsorizada do painel_train: fica fora da reescala (identidade)."""

    def test_scaler_identity_on_mont_mi_z_and_score_only_roundtrip(self):
        import analyze_contamination as ac

        rng = np.random.default_rng(5)
        df = _holdout_panel(600, 5, "2024-01-01", 365)
        tail = rng.random(len(df)) < 0.01
        df.loc[tail, "mont_mi_z"] = rng.choice([-1.0, 1.0], int(tail.sum())) * rng.uniform(200.0, 5000.0, int(tail.sum()))
        X_raw, names = fastabod._prepare_scalar_matrix(df)
        scaler = fastabod._fit_feature_scaler(X_raw)
        z_idx = fastabod.FEATURE_NAMES.index("mont_mi_z")
        self.assertEqual(fastabod.PASSTHROUGH_FEATURES, ["mont_mi_z"])
        self.assertEqual(int(scaler.n_features_in_), len(fastabod.FEATURE_NAMES))
        self.assertEqual((float(scaler.mean_[z_idx]), float(scaler.scale_[z_idx]), float(scaler.var_[z_idx])), (0.0, 1.0, 1.0))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "payload.joblib"
            joblib.dump({"feature_scaler": scaler, "scaled_feature_names": list(names), "feature_names": list(names)}, path)
            payload = joblib.load(path)
        X_module = fastabod._scale_features(payload["feature_scaler"], X_raw)
        np.testing.assert_array_equal(X_module[:, z_idx], X_raw[:, z_idx])
        others = [i for i in range(len(names)) if i != z_idx]
        np.testing.assert_allclose(X_module[:, others].mean(axis=0), 0.0, atol=1e-9)
        # analyze_contamination (grupo A) aplica o mesmo scaler persistido (contrato de 7 colunas inalterado)
        X_ac = ac._apply_feature_scaler("fastabod", payload, ac._prepare_scalar_matrix(df), list(ac.SCALAR_FEATURES))
        np.testing.assert_allclose(X_ac, X_module, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
