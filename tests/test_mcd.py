import io
import json
import logging
import sys
import tempfile
import unittest
import warnings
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

# pyod real (instalado no .venv): nenhum stub em sys.modules
from models import _mcd as mcd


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


def _run_mcd_train_pipeline(tmp: Path, holdout_enabled: bool) -> tuple[list[np.ndarray], pd.DataFrame, dict]:
    """Executa o main() real (treino + score) em diretorio temporario; devolve (matrizes recebidas pelo fit, saida, meta)."""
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
        return _FakeHoldoutModel(X, float(mcd.MCD_CONTAMINATION))

    null_logger = logging.getLogger("mcd_holdout_test")
    null_logger.addHandler(logging.NullHandler())
    null_logger.propagate = False
    patchers = [
        patch.object(mcd, "TRAIN_PATH", train_path),
        patch.object(mcd, "TEST_PATH", test_path),
        patch.object(mcd, "SCORE_PATH", score_path),
        patch.object(mcd, "DICT_IQR_PATH", iqr_path),
        patch.object(mcd, "MODEL_PATH", tmp / "model.joblib"),
        patch.object(mcd, "MODEL_META_PATH", tmp / "meta.json"),
        patch.object(mcd, "OUTPUT_CSV_PATH", tmp / "out.csv"),
        patch.object(mcd, "OUTPUT_PARQUET_PATH", tmp / "out.parquet"),
        patch.object(mcd, "MODEL_ARTIFACTS_DIR", tmp),
        patch.object(mcd, "OUTPUT_DIR", tmp),
        patch.object(mcd, "HOLDOUT_DIAGNOSTICS", holdout_enabled),
        patch.object(mcd, "get_general_logger", return_value=null_logger),
        patch.object(mcd, "get_drift_logger", return_value=null_logger),
        patch.object(mcd, "_fit_mcd", side_effect=_spy_fit),
    ]
    with ExitStack() as stack:
        for p in patchers:
            stack.enter_context(p)
        stack.enter_context(redirect_stdout(io.StringIO()))
        mcd.main()
    output = pd.read_parquet(tmp / "out.parquet")
    meta = json.loads((tmp / "meta.json").read_text(encoding="utf-8"))
    return fit_inputs, output, meta


class _DummyMCD:
    def __init__(
        self,
        threshold: float,
        decisions: list[float],
        location: list[float],
        covariance: np.ndarray,
        raw_support: list[bool] | None = None,
        support: list[bool] | None = None,
    ):
        self.threshold_ = float(threshold)
        self.decision_scores_ = np.asarray(decisions, dtype=np.float64)
        self.location_ = np.asarray(location, dtype=np.float64)
        self.covariance_ = np.asarray(covariance, dtype=np.float64)
        if raw_support is not None:
            self.raw_support_ = np.asarray(raw_support, dtype=bool)
        if support is not None:
            self.support_ = np.asarray(support, dtype=bool)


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
        feature_names=list(mcd.FEATURE_NAMES),
        training_meta=_training_meta(),
        holdout=mcd._build_holdout_diagnostics(
            enabled=True,
            threshold_train_only=8.5,
            threshold_test_calibrated=9.0,
            anomaly_rate_test=0.003,
            n_test=400,
            n_test_scored=400,
        ),
    )
    kwargs.update(overrides)
    return kwargs


def _legacy_downsample(train_full: pd.DataFrame, cap: int, random_state: int) -> pd.DataFrame:
    """Implementacao anterior (com train_full.copy() e groupby -> grp.sample), mantida como referencia."""
    if cap <= 0 or len(train_full) <= cap:
        return train_full
    work = train_full.copy()
    work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
    work["period_ym"] = work["data_lancto"].dt.to_period("M").astype(str)
    work["no_conta_1d"] = work["no_conta_5d"].astype(str).str[0]
    work["stratum"] = work["period_ym"].fillna("unknown") + "|" + work["no_conta_1d"].fillna("?")
    total_rows = len(work)
    by_stratum = work.groupby("stratum", sort=False).size().reset_index(name="n")
    target = int(cap)
    by_stratum["quota_float"] = by_stratum["n"] * (target / total_rows)
    by_stratum["quota"] = np.floor(by_stratum["quota_float"]).astype(int)
    by_stratum["quota"] = by_stratum[["quota", "n"]].min(axis=1)
    allocated = int(by_stratum["quota"].sum())
    remainder = max(target - allocated, 0)
    if remainder > 0:
        by_stratum["frac"] = by_stratum["quota_float"] - np.floor(by_stratum["quota_float"])
        by_stratum = by_stratum.sort_values(by=["frac", "n"], ascending=[False, False], kind="stable").reset_index(drop=True)
        quota_arr = by_stratum["quota"].to_numpy(dtype=np.int64, copy=True)
        n_arr = by_stratum["n"].to_numpy(dtype=np.int64, copy=False)
        for i in range(len(quota_arr)):
            if remainder <= 0:
                break
            if quota_arr[i] < n_arr[i]:
                quota_arr[i] += 1
                remainder -= 1
        by_stratum["quota"] = quota_arr
    quota_map = dict(zip(by_stratum["stratum"].astype(str).tolist(), by_stratum["quota"].astype(int).tolist()))
    parts = []
    for stratum, grp in work.groupby("stratum", sort=False):
        n_take = int(quota_map.get(str(stratum), 0))
        if n_take <= 0:
            continue
        if n_take >= len(grp):
            parts.append(grp)
        else:
            parts.append(grp.sample(n=n_take, random_state=random_state))
    sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=random_state)
    sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
    return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


def _legacy_format_brl_number(value) -> str:
    if pd.isna(value):
        return ""
    num = float(value)
    us = f"{num:,.2f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


def _synthetic_train(n: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D")
    conta = rng.choice(["11001", "21002", "31003", "41004"], size=n)
    return pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "no_conta_5d": conta,
            "no_conta_1d": [c[0] for c in conta],
            "data_lancto": dates,
            "mont_mi": rng.normal(size=n),
        }
    )


class TestMCD(unittest.TestCase):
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

    def test_predict_mcd_rule_and_degree_signal(self):
        """Verifica regra oficial: atipico=1 quando atipico_degree > threshold_train_model, sem negar score."""
        score_df = self._build_minimal_score_df()

        class Model:
            def decision_function(self, X):
                return np.array([2.0, 5.1, 9.8], dtype=np.float64)

        out = mcd._predict_mcd(
            model=Model(),
            score_df=score_df,
            threshold_train_model=5.0,
        )
        self.assertTrue((out["atipico"] == np.array([0, 1, 1], dtype=np.int8)).all())
        self.assertTrue(np.allclose(out["atipico_degree"].to_numpy(dtype=np.float32), np.array([2.0, 5.1, 9.8], dtype=np.float32)))
        self.assertEqual(str(out["atipico_degree"].dtype), "float32")

    def test_predict_mcd_compares_in_float64_and_nan_is_not_atipico(self):
        """Verifica comparacao em float64 (antes do cast para float32) e que score NaN nunca vira atipico."""
        score_df = self._build_minimal_score_df()
        threshold = 5.0

        class Model:
            def decision_function(self, X):
                # 5.0000001 > 5.0 em float64, mas colapsa para 5.0 em float32
                return np.array([5.0000001, np.nan, 4.9999999], dtype=np.float64)

        out = mcd._predict_mcd(model=Model(), score_df=score_df, threshold_train_model=threshold)
        self.assertEqual(out["atipico"].tolist(), [1, 0, 0])
        self.assertTrue(np.isnan(out["atipico_degree"].iloc[1]))

    def test_calibrate_threshold_test_outputs(self):
        """Verifica threshold calibrado (quantil 1 - contamination), n_test_scored e anomaly_rate_test vs threshold do auxiliar."""
        test_df = self._build_minimal_score_df()
        decisions = np.array([1.0, np.nan, 5.0], dtype=np.float64)

        class Model:
            def decision_function(self, X):
                return decisions[: len(X)]

        with patch("models._mcd.MCD_CONTAMINATION", 0.25):
            scores = mcd._holdout_test_scores(Model(), test_df)
            threshold, n_test, rate = mcd._calibrate_threshold_test(scores, 2.0)
        np.testing.assert_array_equal(scores, decisions)
        finite = decisions[np.isfinite(decisions)]
        self.assertEqual(n_test, int(finite.size))
        self.assertAlmostEqual(threshold, float(np.quantile(finite, 0.75)), places=10)
        # fracao sobre todo o painel_test; NaN nunca conta como atipico
        self.assertAlmostEqual(rate, float(np.sum(finite > 2.0)) / len(decisions), places=10)
        empty = mcd._holdout_test_scores(Model(), test_df.iloc[0:0])
        self.assertEqual(empty.size, 0)
        self.assertEqual(mcd._calibrate_threshold_test(empty, 2.0), (None, 0, None))

    def test_build_holdout_diagnostics_disabled_is_null(self):
        """HOLDOUT_DIAGNOSTICS=False: bloco com enabled=False e diagnosticos nulos."""
        disabled = mcd._build_holdout_diagnostics(enabled=False)
        self.assertFalse(disabled["enabled"])
        self.assertEqual(disabled["holdout_months"], mcd.TEST_HOLDOUT_MONTHS)
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs",
                    "threshold_delta_rel", "threshold_stability_warning", "n_test", "n_test_scored"]:
            self.assertIsNone(disabled[key])

    def test_batch_scoring_matches_full_scoring(self):
        """Verifica que batch scoring produz os mesmos graus do score completo."""
        score_df = self._build_minimal_score_df().loc[np.arange(3).repeat(100)].reset_index(drop=True)

        class Model:
            def decision_function(self, X):
                Xn = np.asarray(X, dtype=np.float64)
                return np.sum(Xn * Xn, axis=1)

        with patch("models._mcd.MCD_SCORE_BATCH_SIZE", 50):
            out_batch = mcd._predict_mcd(
                model=Model(),
                score_df=score_df,
                threshold_train_model=0.0,
            )

        X_full, _ = mcd._prepare_scalar_matrix(score_df)
        full_decision = Model().decision_function(X_full).astype(np.float32)
        self.assertTrue(np.allclose(out_batch["atipico_degree"].to_numpy(dtype=np.float32), full_decision))

    def test_prepare_scalar_matrix_without_embeddings_in_float64(self):
        """Matriz do MCD: 5 features CONTINUAS (sem tipo_doc_hot/e_primeiro), float64 por padrao, com fill e clip."""
        df = self._build_minimal_score_df()
        df.loc[0, "dias_ultimo"] = np.nan
        df.loc[1, "mont_mi_z"] = np.inf
        X, feature_names = mcd._prepare_scalar_matrix(df)
        self.assertEqual(X.shape[1], 5)
        self.assertEqual(X.dtype, np.float64)
        self.assertEqual(feature_names, ["mont_mi_z", "sin_data", "cos_data", "dias_ultimo", "log1p_var_median_3m"])
        self.assertNotIn("tipo_doc_hot", feature_names)
        self.assertNotIn("e_primeiro", feature_names)
        self.assertEqual(X[0, 3], -1.0)
        self.assertEqual(X[1, 0], 0.0)
        self.assertTrue(np.isfinite(X).all())
        X32, _ = mcd._prepare_scalar_matrix(df, dtype=np.float32)
        self.assertEqual(X32.dtype, np.float32)

    def test_compute_threshold_delta_uses_abs_denominator(self):
        """Verifica delta_rel = abs(delta)/abs(threshold_train_model) e guarda para threshold zero."""
        delta_abs, delta_rel = mcd._compute_threshold_delta(8.0, 9.2)
        self.assertAlmostEqual(delta_abs, 1.2, places=8)
        self.assertAlmostEqual(delta_rel, 0.15, places=8)
        delta_abs, delta_rel = mcd._compute_threshold_delta(0.0, 1.0)
        self.assertAlmostEqual(delta_abs, 1.0, places=8)
        self.assertEqual(delta_rel, 0.0)

    def test_no_score_samples_in_module(self):
        """Verifica contrato: modulo usa apenas decision_function e nao score_samples."""
        module_text = (SRC / "models" / "_mcd.py").read_text(encoding="utf-8")
        self.assertNotIn("score_samples(", module_text)

    def test_validate_required_columns_requires_amount_base(self):
        """Contrato de montante: mont_mi e mont_mi_z obrigatorios; as colunas winsorizadas nao os substituem."""
        df = self._build_minimal_score_df()
        mcd._validate_required_columns(df, "painel")
        # binarias nao sao mais usadas pelo MCD
        mcd._validate_required_columns(df.drop(columns=["tipo_doc_hot", "e_primeiro"]), "painel")
        with self.assertRaises(KeyError):
            mcd._validate_required_columns(df.drop(columns=["mont_mi"]).assign(mont_mi_w=1.0), "painel")
        with self.assertRaises(KeyError):
            mcd._validate_required_columns(df.drop(columns=["mont_mi_z"]).assign(mont_mi_wz=1.0), "painel")
        self.assertNotIn("sign", mcd.LOAD_COLUMNS)
        self.assertNotIn("no_conta_1d", mcd.LOAD_COLUMNS)
        self.assertNotIn("mont_mi_wz", mcd.LOAD_COLUMNS)

    def test_sign_and_global_stats_from_raw_mont_mi(self):
        """sign e estatisticas globais vem do mont_mi bruto; mont_mi NaN fica sem sinal."""
        df = pd.DataFrame(
            {
                "no_conta_5d": ["11001", "21002", "31003"],
                "area_depto": [" ADM ", None, "FIN"],
                "data_lancto": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-03-01"]),
                "mont_mi": [10.0, -30.0, np.nan],
            }
        )
        prepared = mcd._prepare_reference_keys(df)
        self.assertEqual(prepared["area_depto"].tolist(), ["ADM", "AUTO", "FIN"])
        self.assertEqual(prepared["sign"].tolist()[:2], ["positive", "negative"])
        self.assertTrue(pd.isna(prepared["sign"].iloc[2]))
        meta = mcd._collect_training_metadata(prepared)
        self.assertNotIn("reference_base_column", meta)
        self.assertAlmostEqual(meta["global_avg"], -10.0)
        self.assertAlmostEqual(meta["global_median"], -10.0)
        with self.assertRaises(KeyError):
            mcd._prepare_reference_keys(df.drop(columns=["mont_mi"]).assign(mont_mi_w=1.0))

    def test_binary_features_no_longer_force_minority_class_as_outlier(self):
        """Evidencia (audit_scalar/e3_mcd.py): com e_primeiro binaria na matriz, o subconjunto h do FAST-MCD so tem
        e_primeiro=0 e toda linha com e_primeiro=1 recebe distancia enorme. Sem binarias, as duas classes pontuam igual."""
        rng = np.random.default_rng(2)
        n = 3000
        rare = rng.random(n) < 0.2
        df = pd.DataFrame(
            {
                "mont_mi_z": rng.normal(size=n),
                "tipo_doc_hot": (rng.random(n) < 0.7).astype(float),
                "sin_data": np.sin(rng.uniform(0, 2 * np.pi, n)),
                "cos_data": np.cos(rng.uniform(0, 2 * np.pi, n)),
                "dias_ultimo": rng.exponential(20, n),
                "e_primeiro": rare.astype(float),
                "log1p_var_median_3m": rng.normal(size=n),
            }
        )
        X, _ = mcd._prepare_scalar_matrix(df)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = mcd._fit_mcd(X)
        scores = np.asarray(model.decision_scores_, dtype=np.float64)
        # com e_primeiro na matriz: 0 linhas raras no subconjunto h e mediana ~1.9x maior (n=3000)
        self.assertGreater(float(np.asarray(model.raw_support_)[rare].mean()), 0.2)
        ratio = float(np.median(scores[rare]) / np.median(scores[~rare]))
        self.assertLess(ratio, 1.3)

    def test_validate_score_artifact_checks_real_panel(self):
        """Score-only: feature_names do artefato vs modulo; features presentes com valores finitos; constante so avisa."""
        df = self._build_minimal_score_df()
        payload = {"feature_names": list(mcd.FEATURE_NAMES)}
        with patch.object(mcd, "_warn_event") as warn:
            mcd._validate_score_artifact(payload, df)
        warn.assert_not_called()
        with self.assertRaises(ValueError):
            mcd._validate_score_artifact({"feature_names": list(mcd.FEATURE_NAMES) + ["tipo_doc_hot"]}, df)
        with self.assertRaises(ValueError):
            mcd._validate_score_artifact(payload, df.drop(columns=["cos_data"]))
        with self.assertRaises(ValueError):
            mcd._validate_score_artifact(payload, df.assign(log1p_var_median_3m=np.nan))
        with patch.object(mcd, "_warn_event") as warn:
            mcd._validate_score_artifact(payload, df.assign(sin_data=0.5))
        warn.assert_called_once()
        self.assertIn("sin_data", str(warn.call_args))

    def test_downsample_matches_legacy_implementation(self):
        """Verifica que o downsample sem copia amostra EXATAMENTE as mesmas linhas da implementacao anterior."""
        df = _synthetic_train(400)
        for cap in (37, 120, 399):
            with patch("models._mcd.MCD_TRAINING_ROWS_CAP", cap):
                new = mcd._downsample_training_frame(df)
            legacy = _legacy_downsample(df, cap, mcd.MCD_RANDOM_STATE)
            self.assertEqual(len(new), cap)
            pd.testing.assert_frame_equal(new, legacy)
        with patch("models._mcd.MCD_TRAINING_ROWS_CAP", 0):
            self.assertIs(mcd._downsample_training_frame(df), df)

    def test_format_brl_series_matches_legacy_formatter(self):
        """Verifica formatacao BRL vetorizada igual a funcao anterior por valor (inclui NaN e negativos)."""
        series = pd.Series([1234567.891, -0.5, 0.0, np.nan, 1e9, 12.345, None])
        expected = [_legacy_format_brl_number(v) for v in series]
        self.assertEqual(mcd._format_brl_series(series).tolist(), expected)

    def test_safe_covariance_det_none_when_singular(self):
        """Verifica que covariancia singular devolve None (nao um valor inventado) e regular devolve o det."""
        singular = _DummyMCD(threshold=1.0, decisions=[1.0], location=[0.0] * 2, covariance=np.array([[1.0, 1.0], [1.0, 1.0]]))
        self.assertIsNone(mcd._safe_covariance_det(singular))
        regular = _DummyMCD(threshold=1.0, decisions=[1.0], location=[0.0] * 2, covariance=np.diag([2.0, 3.0]))
        self.assertAlmostEqual(mcd._safe_covariance_det(regular), 6.0)

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios incluindo location_robust, covariance_det, suportes observados e notas."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "mcd.joblib"
            meta_path = tmp / "mcd_meta.json"
            covariance = np.eye(5, dtype=np.float64) * 2.0
            model = _DummyMCD(
                threshold=8.5,
                decisions=[1.0, 2.0, 10.0],
                location=[0.1, 0.2, -0.1, 0.0, 0.3],
                covariance=covariance,
                raw_support=[True, True, False, True],
                support=[True, True, True, True],
            )
            with patch("models._mcd.MODEL_ARTIFACTS_DIR", tmp), patch("models._mcd.MODEL_PATH", model_path), patch("models._mcd.MODEL_META_PATH", meta_path):
                mcd._persist_model(**_persist_kwargs(model, feature_names=["f1", "f2", "f3", "f4", "f5"]))
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "MCD")
            self.assertIn("location_robust", meta)
            self.assertIn("covariance_det", meta)
            self.assertIn("covariance_condition_number", meta)
            self.assertIn("covariance_logdet", meta)
            self.assertIn("gaussian_assumption_note", meta)
            self.assertIn("anomaly_degree_definition", meta)
            self.assertNotIn("score_definition", meta)
            self.assertIn("ao quadrado", meta["anomaly_degree_definition"])
            self.assertIn("signal_note", meta)
            self.assertIn("complementarity_note", meta)
            self.assertIn("embedding_dicts_required", meta)
            self.assertEqual(meta["h_subset_size"], 3)
            self.assertEqual(meta["reweighted_support_size"], 4)
            self.assertEqual(meta["training_rows_fit"], 1000)
            self.assertEqual(meta["parameters"]["matrix_dtype"], "float64")
            self.assertEqual(meta["embedding_dicts_required"], [])
            self.assertEqual(len(meta["location_robust"]), 5)
            self.assertGreater(float(meta["covariance_det"]), 0.0)
            self.assertTrue(np.isfinite(float(meta["covariance_condition_number"])))
            self.assertTrue(np.isfinite(float(meta["covariance_logdet"])))
            self.assertGreater(float(meta["threshold_degree"]), 0.0)
            self.assertEqual(meta["excluded_binary_features"], ["tipo_doc_hot", "e_primeiro"])
            self.assertIn("binaria", meta["feature_selection_note"])
            # anomaly_rate_train (tautologica) e chaves duplicadas do bloco holdout removidas
            for removed in ("anomaly_rate_train", "threshold_train_model", "threshold_test_calibrated", "n_test_calibrated",
                            "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel", "threshold_stability_warning",
                            "reference_base_column"):
                self.assertNotIn(removed, meta)
            holdout = meta["holdout_diagnostics"]
            self.assertTrue(holdout["enabled"])
            self.assertEqual(holdout["method"], mcd.HOLDOUT_METHOD_NOTE)
            self.assertAlmostEqual(float(holdout["threshold_train_only"]), 8.5)
            self.assertAlmostEqual(float(holdout["threshold_test_calibrated"]), 9.0)
            self.assertAlmostEqual(float(holdout["threshold_delta_abs"]), abs(8.5 - (9.0)))
            self.assertAlmostEqual(float(holdout["threshold_delta_rel"]), abs(8.5 - (9.0)) / abs(8.5))
            self.assertAlmostEqual(float(holdout["anomaly_rate_test"]), 0.0030)
            self.assertEqual(holdout["n_test_scored"], 400)
            self.assertEqual(holdout["n_test"], 400)

    def test_persist_model_singular_covariance_writes_null_not_nan(self):
        """Verifica que diagnosticos nao finitos viram null e que thresholds nao finitos abortam a persistencia."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "mcd.joblib"
            meta_path = tmp / "mcd_meta.json"
            singular = _DummyMCD(threshold=8.5, decisions=[1.0], location=[0.0] * 5, covariance=np.ones((5, 5)))
            with patch("models._mcd.MODEL_ARTIFACTS_DIR", tmp), patch("models._mcd.MODEL_PATH", model_path), patch("models._mcd.MODEL_META_PATH", meta_path):
                mcd._persist_model(**_persist_kwargs(singular))
                meta_text = meta_path.read_text(encoding="utf-8")
                self.assertNotIn("NaN", meta_text)
                self.assertNotIn("Infinity", meta_text)
                meta = json.loads(meta_text)
                self.assertIsNone(meta["covariance_det"])
                self.assertIsNone(meta["h_subset_size"])

                nan_model = _DummyMCD(threshold=float("nan"), decisions=[1.0], location=[0.0] * 5, covariance=np.eye(5))
                with self.assertRaises(ValueError):
                    mcd._persist_model(**_persist_kwargs(nan_model))
                with self.assertRaises(ValueError):
                    bad_holdout = dict(_persist_kwargs(singular)["holdout"], threshold_test_calibrated=float("inf"))
                    mcd._persist_model(**_persist_kwargs(singular, holdout=bad_holdout))
                with self.assertRaises(KeyError):
                    mcd._persist_model(**_persist_kwargs(singular, training_meta={"training_rows_total": 1}))

    def _perf_score_1m_points(self):
        """Opcional: benchmark local do score de 1M pontos (nao executado por descoberta padrao)."""
        rng = np.random.default_rng(113)
        X_train = rng.normal(size=(20_000, 5)).astype(np.float64)
        X_score = rng.normal(size=(1_000_000, 5)).astype(np.float64)
        model = mcd._fit_mcd(X_train)
        with patch("models._mcd.MCD_SCORE_BATCH_SIZE", 250_000):
            degrees = []
            for start in range(0, len(X_score), mcd.MCD_SCORE_BATCH_SIZE):
                stop = min(start + mcd.MCD_SCORE_BATCH_SIZE, len(X_score))
                degrees.append(model.decision_function(X_score[start:stop]))
        all_scores = np.concatenate(degrees, axis=0)
        self.assertEqual(all_scores.shape[0], 1_000_000)
        self.assertTrue(np.allclose(all_scores[:100], model.decision_function(X_score[:100])))


class TestMcdMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._mcd.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                mcd.main()

    def test_raises_when_test_panel_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._mcd.TRAIN_PATH", fake_train):
                with patch("models._mcd.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        mcd.main()


class TestMcdScoreOnly(unittest.TestCase):
    def _persist_dummy(self, tmp: Path, model) -> tuple[Path, Path]:
        model_path = tmp / "mcd.joblib"
        meta_path = tmp / "mcd_meta.json"
        with patch("models._mcd.MODEL_ARTIFACTS_DIR", tmp), patch("models._mcd.MODEL_PATH", model_path), patch("models._mcd.MODEL_META_PATH", meta_path):
            mcd._persist_model(**_persist_kwargs(model))
        return model_path, meta_path

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que _persist_model grava as chaves de score-only no payload joblib e no meta.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = self._persist_dummy(tmp, _DummyMCD(threshold=8.5, decisions=[1.0, 2.0, 10.0], location=[0.0] * 5, covariance=np.eye(5, dtype=np.float64)))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], mcd.SCORE_ONLY_SCHEMA_VERSION)
            self.assertAlmostEqual(float(container["global_avg"]), 12.5)
            self.assertAlmostEqual(float(container["global_median"]), 9.75)
            self.assertAlmostEqual(float(container["threshold_degree"]), 8.5)
            self.assertNotIn("reference_base_column", container)
        self.assertEqual(mcd.SCORE_ONLY_SCHEMA_VERSION, 2)
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertEqual(payload["feature_names"], list(mcd.FEATURE_NAMES))
        # scalar_features (constante comparada com constante) e fill_values (nao lido) sairam do payload
        self.assertNotIn("scalar_features", payload)
        self.assertNotIn("fill_values", payload)
        self.assertEqual(meta["feature_fill_values"]["dias_ultimo"], -1.0)

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que score_pipeline falha pedindo retreino quando o meta nao tem score_only_schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "mcd.joblib"
            meta_path = tmp / "mcd_meta.json"
            iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            for path in (model_path, iqr_path, score_path):
                path.touch()
            meta_path.write_text(
                json.dumps({"model_type": "MCD", "threshold_train_model": 8.5, "global_avg": 1.0, "global_median": 1.0}),
                encoding="utf-8",
            )
            with patch("models._mcd.MODEL_PATH", model_path), patch("models._mcd.MODEL_META_PATH", meta_path), patch("models._mcd.DICT_IQR_PATH", iqr_path), patch("models._mcd.SCORE_PATH", score_path):
                with self.assertRaises(RuntimeError) as ctx:
                    mcd.score_pipeline()
        message = str(ctx.exception)
        self.assertIn("score_only_schema_version", message)
        self.assertIn("Reexecute o treino", message)

    def test_score_pipeline_raises_when_inputs_missing(self):
        """Verifica que score_pipeline exige artefato, meta, dict_iqr e painel_score."""
        with patch("models._mcd.MODEL_PATH", Path("/nonexistent/mcd.joblib")):
            with self.assertRaises(FileNotFoundError):
                mcd.score_pipeline()

    def test_main_dispatches_train_or_score_pipeline(self):
        """main(): treino e depois score; score_only so score; train_only so treino; ambos juntos e erro."""
        calls: list[str] = []
        with patch("models._mcd.train_pipeline", side_effect=lambda: calls.append("train")), patch("models._mcd.score_pipeline", side_effect=lambda: calls.append("score")):
            mcd.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            mcd.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            mcd.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                mcd.main(score_only=True, train_only=True)

    def test_train_pipeline_does_not_read_score_panel(self):
        """--train-only: treina sem painel_score; o meta nao guarda nada derivado do score."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path, test_path, iqr_path = tmp / "train.parquet", tmp / "test.parquet", tmp / "dict_iqr.json"
            _holdout_panel(_HOLDOUT_N_TRAIN, 1, "2024-01-01", 270).to_parquet(train_path, index=False)
            _holdout_panel(_HOLDOUT_N_TEST, 2, "2024-10-01", 90).to_parquet(test_path, index=False)
            iqr_path.write_text(json.dumps(_HOLDOUT_IQR_PAYLOAD), encoding="utf-8")
            null_logger = logging.getLogger("mcd_train_only_test")
            null_logger.addHandler(logging.NullHandler())
            null_logger.propagate = False
            with ExitStack() as stack:
                for target, value in [
                    ("TRAIN_PATH", train_path), ("TEST_PATH", test_path), ("SCORE_PATH", tmp / "ausente.parquet"),
                    ("DICT_IQR_PATH", iqr_path), ("MODEL_PATH", tmp / "model.joblib"), ("MODEL_META_PATH", tmp / "meta.json"),
                    ("OUTPUT_PARQUET_PATH", tmp / "out.parquet"), ("MODEL_ARTIFACTS_DIR", tmp), ("OUTPUT_DIR", tmp),
                ]:
                    stack.enter_context(patch.object(mcd, target, value))
                stack.enter_context(patch.object(mcd, "get_general_logger", return_value=null_logger))
                stack.enter_context(patch.object(mcd, "_fit_mcd", side_effect=lambda X: _FakeHoldoutModel(X, float(mcd.MCD_CONTAMINATION))))
                stack.enter_context(redirect_stdout(io.StringIO()))
                mcd.main(train_only=True)
            meta = json.loads((tmp / "meta.json").read_text(encoding="utf-8"))
            self.assertFalse((tmp / "out.parquet").exists())
        self.assertNotIn("score", meta["input_files"])
        for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
            self.assertNotIn(key, meta)


class TestMCDHoldoutDiagnostics(unittest.TestCase):
    def test_auxiliary_fit_uses_only_train_panel(self):
        """HOLDOUT_DIAGNOSTICS=True: modelo final ajustado em train+test e auxiliar SO no painel_train."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fit_inputs, _, meta = _run_mcd_train_pipeline(Path(tmpdir), holdout_enabled=True)
        self.assertEqual(len(fit_inputs), 2)
        final_X, aux_X = fit_inputs
        self.assertEqual(final_X.shape[0], _HOLDOUT_N_TRAIN + _HOLDOUT_N_TEST)
        self.assertEqual(aux_X.shape[0], _HOLDOUT_N_TRAIN)
        # coluna 0 = mont_mi_z; o painel_test esta deslocado em +_HOLDOUT_TEST_SHIFT
        self.assertLess(float(aux_X[:, 0].max()), _HOLDOUT_TEST_SHIFT / 2)
        self.assertGreater(float(final_X[:, 0].max()), _HOLDOUT_TEST_SHIFT / 2)
        holdout = meta["holdout_diagnostics"]
        self.assertTrue(holdout["enabled"])
        self.assertEqual(holdout["n_test"], _HOLDOUT_N_TEST)
        self.assertEqual(holdout["holdout_months"], mcd.TEST_HOLDOUT_MONTHS)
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
            fit_inputs, _, meta = _run_mcd_train_pipeline(Path(tmpdir), holdout_enabled=False)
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
            _, out_on, meta_on = _run_mcd_train_pipeline(Path(tmp_on), holdout_enabled=True)
            _, out_off, meta_off = _run_mcd_train_pipeline(Path(tmp_off), holdout_enabled=False)
        self.assertEqual(meta_on["threshold_degree"], meta_off["threshold_degree"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on, out_off)


_RECAL_C0 = 0.05
_RECAL_C1 = 0.2


def _recal_write_inputs(tmp: Path) -> None:
    _holdout_panel(_HOLDOUT_N_TRAIN, 1, "2024-01-01", 270).to_parquet(tmp / "train.parquet", index=False)
    _holdout_panel(_HOLDOUT_N_TEST, 2, "2024-10-01", 90, z_shift=_HOLDOUT_TEST_SHIFT).to_parquet(tmp / "test.parquet", index=False)
    score = _holdout_panel(60, 3, "2025-01-01", 90)
    score.loc[score.index[:5], "mont_mi_z"] = 500.0
    score.to_parquet(tmp / "score.parquet", index=False)
    (tmp / "dict_iqr.json").write_text(json.dumps(_HOLDOUT_IQR_PAYLOAD), encoding="utf-8")


def _recal_run(tmp: Path, contamination: float, **mode) -> str:
    """main(**mode) real com artefatos em tmp e MCD_CONTAMINATION = contamination; devolve o stdout."""
    null_logger = logging.getLogger("mcd_recalibrate_test")
    null_logger.addHandler(logging.NullHandler())
    null_logger.propagate = False
    buffer = io.StringIO()
    with ExitStack() as stack:
        for target, value in [
            ("TRAIN_PATH", tmp / "train.parquet"), ("TEST_PATH", tmp / "test.parquet"), ("SCORE_PATH", tmp / "score.parquet"),
            ("DICT_IQR_PATH", tmp / "dict_iqr.json"), ("MODEL_PATH", tmp / "model.joblib"), ("MODEL_META_PATH", tmp / "meta.json"),
            ("OUTPUT_CSV_PATH", tmp / "out.csv"), ("OUTPUT_PARQUET_PATH", tmp / "out.parquet"), ("MODEL_ARTIFACTS_DIR", tmp),
            ("OUTPUT_DIR", tmp), ("HOLDOUT_DIAGNOSTICS", True), ("MCD_CONTAMINATION", contamination),
        ]:
            stack.enter_context(patch.object(mcd, target, value))
        stack.enter_context(patch.object(mcd, "get_general_logger", return_value=null_logger))
        stack.enter_context(patch.object(mcd, "get_drift_logger", return_value=null_logger))
        stack.enter_context(redirect_stdout(buffer))
        mcd.main(**mode)
    return buffer.getvalue()


def _recal_meta(tmp: Path) -> dict:
    return json.loads((tmp / "meta.json").read_text(encoding="utf-8"))


class TestMCDRecalibrate(unittest.TestCase):
    def test_training_persists_reference_that_reproduces_threshold(self):
        """recalibration no payload: reference['train'] reproduz exatamente o threshold do treino (e o holdout)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _recal_write_inputs(tmp)
            _recal_run(tmp, _RECAL_C0, train_only=True)
            payload = mcd.joblib.load(tmp / "model.joblib")
            meta = _recal_meta(tmp)
        recalibration = payload["recalibration"]
        self.assertEqual(payload["recalibration_schema_version"], 1)
        self.assertEqual(meta["recalibration_schema_version"], 1)
        self.assertEqual(recalibration["schema_version"], 1)
        self.assertEqual(recalibration["degree_orientation"], "maior = mais atipico")
        self.assertIn("percentile", recalibration["rule"])
        reference = recalibration["reference"]["train"]
        self.assertEqual(reference.dtype, np.float64)
        self.assertEqual(reference.shape[0], _HOLDOUT_N_TRAIN + _HOLDOUT_N_TEST)
        self.assertEqual(mcd._threshold_from_reference(reference, _RECAL_C0), payload["threshold_degree"])
        self.assertEqual(payload["threshold_degree"], meta["threshold_degree"])
        self.assertEqual(payload["contamination"], _RECAL_C0)
        self.assertEqual(meta["contamination"], _RECAL_C0)
        self.assertEqual(recalibration["holdout"]["train"].shape[0], _HOLDOUT_N_TRAIN)
        self.assertEqual(recalibration["holdout"]["test"].shape[0], _HOLDOUT_N_TEST)
        with patch.object(mcd, "MCD_CONTAMINATION", _RECAL_C0):
            rebuilt = mcd._recalibrate_holdout(recalibration["holdout"], meta["holdout_diagnostics"])
        self.assertEqual(rebuilt, meta["holdout_diagnostics"])

    def test_recalibrate_equals_training_from_scratch(self):
        """treino(c0) + --recalibrate(c1) == treino(c1): mesmo limite, mesmo holdout e mesmo output do score-only."""
        with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
            tmp_a, tmp_b = Path(dir_a), Path(dir_b)
            _recal_write_inputs(tmp_a)
            _recal_write_inputs(tmp_b)
            _recal_run(tmp_a, _RECAL_C0, train_only=True)
            warned = _recal_run(tmp_a, _RECAL_C1, score_only=True)
            self.assertIn("--recalibrate", warned)
            threshold_c0 = _recal_meta(tmp_a)["threshold_degree"]
            printed = _recal_run(tmp_a, _RECAL_C1, recalibrate=True)
            self.assertIn("Recalibracao MCD", printed)
            after = _recal_run(tmp_a, _RECAL_C1, score_only=True)
            self.assertNotIn("AVISO", after)
            out_a = pd.read_parquet(tmp_a / "out.parquet")
            payload_a, meta_a = mcd.joblib.load(tmp_a / "model.joblib"), _recal_meta(tmp_a)
            _recal_run(tmp_b, _RECAL_C1, train_only=True)
            _recal_run(tmp_b, _RECAL_C1, score_only=True)
            out_b = pd.read_parquet(tmp_b / "out.parquet")
            payload_b, meta_b = mcd.joblib.load(tmp_b / "model.joblib"), _recal_meta(tmp_b)
        self.assertNotEqual(threshold_c0, meta_a["threshold_degree"])
        self.assertEqual(payload_a["threshold_degree"], payload_b["threshold_degree"])
        self.assertEqual(meta_a["threshold_degree"], meta_b["threshold_degree"])
        self.assertEqual(payload_a["model"].threshold_, payload_b["model"].threshold_)
        self.assertEqual(meta_a["parameters"]["contamination"], _RECAL_C1)
        self.assertEqual(meta_a["contamination"], _RECAL_C1)
        self.assertEqual(payload_a["contamination"], _RECAL_C1)
        self.assertEqual(meta_a["holdout_diagnostics"], meta_b["holdout_diagnostics"])
        self.assertGreater(len(out_a), 0)
        pd.testing.assert_frame_equal(out_a, out_b)
        history = meta_a["recalibration_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["contamination_anterior"], _RECAL_C0)
        self.assertEqual(history[0]["threshold_anterior"], threshold_c0)
        self.assertEqual(history[0]["contamination_nova"], _RECAL_C1)
        self.assertEqual(history[0]["threshold_novo"], meta_b["threshold_degree"])
        self.assertEqual(meta_a["recalibrated_at"], history[0]["at"])

    def test_recalibrate_does_not_read_panels(self):
        """--recalibrate sem painel_train/test/score (nem dict_iqr) presentes: so o artefato e lido."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _recal_write_inputs(tmp)
            _recal_run(tmp, _RECAL_C0, train_only=True)
            for name in ["train.parquet", "test.parquet", "score.parquet", "dict_iqr.json"]:
                (tmp / name).unlink()
            with patch.object(mcd, "_read_panel", side_effect=AssertionError("painel lido no --recalibrate")):
                _recal_run(tmp, _RECAL_C1, recalibrate=True)
            self.assertFalse((tmp / "out.parquet").exists())
            self.assertEqual([p.name for p in tmp.iterdir() if p.name.endswith(".tmp")], [])
            meta = _recal_meta(tmp)
        self.assertEqual(meta["parameters"]["contamination"], _RECAL_C1)

    def test_recalibrate_without_recalibration_raises(self):
        """Artefato sem `recalibration` (ou com outro schema) -> RuntimeError pedindo retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _recal_write_inputs(tmp)
            _recal_run(tmp, _RECAL_C0, train_only=True)
            payload = mcd.joblib.load(tmp / "model.joblib")
            payload["recalibration"]["schema_version"] = 99
            mcd.joblib.dump(payload, tmp / "model.joblib")
            with self.assertRaises(RuntimeError) as ctx:
                _recal_run(tmp, _RECAL_C1, recalibrate=True)
            self.assertIn("Reexecute o treino", str(ctx.exception))
            payload.pop("recalibration")
            mcd.joblib.dump(payload, tmp / "model.joblib")
            with self.assertRaises(RuntimeError):
                _recal_run(tmp, _RECAL_C1, recalibrate=True)

    def test_recalibrate_noop_when_contamination_unchanged(self):
        """Contamination do config igual a do artefato: nada e regravado."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _recal_write_inputs(tmp)
            _recal_run(tmp, _RECAL_C0, train_only=True)
            before = {name: (tmp / name).read_bytes() for name in ["model.joblib", "meta.json"]}
            printed = _recal_run(tmp, _RECAL_C0, recalibrate=True)
            after = {name: (tmp / name).read_bytes() for name in ["model.joblib", "meta.json"]}
        self.assertIn("nada a recalibrar", printed)
        self.assertEqual(before, after)

    def test_main_rejects_recalibrate_with_other_modes(self):
        for kwargs in ({"recalibrate": True, "score_only": True}, {"recalibrate": True, "train_only": True}):
            with self.assertRaises(ValueError):
                mcd.main(**kwargs)


def _failing_json_dump(obj, fp, **kwargs):
    """Simula queda no meio da escrita do meta: grava um pedaco do JSON e levanta."""
    fp.write('{"model_type": "X", "thre')
    raise OSError("simulado: processo interrompido durante a escrita do meta")


class TestMcdRound6(unittest.TestCase):
    """Rodada 6: escrita atomica do artefato (item 21) e treino sem _prepare_reference_keys (item 34)."""

    def _artifact_bytes(self, tmp: Path) -> tuple[bytes, bytes]:
        return (tmp / "model.joblib").read_bytes(), (tmp / "meta.json").read_bytes()

    def test_persist_failure_keeps_previous_artifact_pair(self):
        """Falha na escrita do meta (ou do payload) durante o retreino nao deixa payload novo com meta antigo/truncado."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _recal_write_inputs(tmp)
            _recal_run(tmp, _RECAL_C0, train_only=True)
            before = self._artifact_bytes(tmp)
            with patch.object(mcd.json, "dump", side_effect=_failing_json_dump):
                with self.assertRaises(OSError):
                    _recal_run(tmp, _RECAL_C1, train_only=True)
            self.assertEqual(self._artifact_bytes(tmp), before)
            with patch.object(mcd.joblib, "dump", side_effect=OSError("simulado: disco cheio no payload")):
                with self.assertRaises(OSError):
                    _recal_run(tmp, _RECAL_C1, train_only=True)
            self.assertEqual(self._artifact_bytes(tmp), before)
            self.assertEqual(sorted(p.name for p in tmp.iterdir() if p.name.endswith(".tmp")), [])
            meta = json.loads((tmp / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(float(meta["contamination"]), _RECAL_C0)
            # o par anterior continua pontuando
            _recal_run(tmp, _RECAL_C0, score_only=True)

    def test_training_does_not_prepare_reference_keys(self):
        """_prepare_reference_keys (sign/no_conta_1d/area_depto) so no score; treino e auxiliar usam o painel lido."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _recal_write_inputs(tmp)
            with patch.object(mcd, "_prepare_reference_keys", wraps=mcd._prepare_reference_keys) as spy:
                _recal_run(tmp, _RECAL_C0, train_only=True)
                self.assertEqual(spy.call_count, 0)
                _recal_run(tmp, _RECAL_C0, score_only=True)
                self.assertEqual(spy.call_count, 1)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
