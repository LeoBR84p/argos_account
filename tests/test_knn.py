import json
import shutil
import sys
import tempfile
import unittest
import warnings
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(SRC), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import _knn as knn  # noqa: E402
from config import KNN_CONTAMINATION  # noqa: E402
from _score_only_fixture import build_runtime_root  # noqa: E402


# --- Implementacoes anteriores (referencia para os testes de equivalencia numerica) ---
def _legacy_normalize_category(value, fill_auto):
    if pd.isna(value):
        return "AUTO" if fill_auto else "OOV"
    text = str(value).strip()
    if not text:
        return "AUTO" if fill_auto else "OOV"
    return text


def _legacy_extract_embedding_matrix(series, category_to_vector, embedding_dim, fill_auto):
    fallback_oov = np.asarray(category_to_vector["OOV"], dtype=np.float32)
    normalized = series.map(lambda raw: _legacy_normalize_category(raw, fill_auto=fill_auto)).astype(str)
    mapped = normalized.map(category_to_vector)
    values = mapped.to_numpy(dtype=object)
    missing_mask = mapped.isna().to_numpy()
    rows = np.empty((len(series), embedding_dim), dtype=np.float32)
    rows[missing_mask] = fallback_oov
    if (~missing_mask).any():
        rows[~missing_mask] = np.asarray(list(values[~missing_mask]), dtype=np.float32)
    return rows


def _legacy_downsample_training_frame(train_full, cap, random_state):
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
    remainder = max(target - int(by_stratum["quota"].sum()), 0)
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
        parts.append(grp if n_take >= len(grp) else grp.sample(n=n_take, random_state=random_state))
    sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=random_state)
    sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
    return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


def _legacy_format_brl_number(value):
    if pd.isna(value):
        return ""
    us = f"{float(value):,.2f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


def _synthetic_training_frame(n: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.integers(pd.Timestamp("2024-01-01").value // 10**9, pd.Timestamp("2024-06-30").value // 10**9, size=n), unit="s").normalize()
    df = pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "data_lancto": dates,
            "no_conta_5d": rng.choice(["11001", "21002", "31003", "41004"], size=n),
            "mont_mi": rng.normal(size=n),
        }
    )
    df.loc[df.index[:7], "data_lancto"] = pd.NaT  # estrato de data invalida
    return df


class _DummyKNN:
    def __init__(self, threshold: float, decisions: list[float]):
        self.threshold_ = float(threshold)
        self.decision_scores_ = np.asarray(decisions, dtype=np.float64)


def _dummy_scaler() -> Any:
    rng = np.random.default_rng(0)
    return knn.StandardScaler().fit(rng.normal(size=(20, len(knn.SCALAR_FEATURES))))


class TestKNN(unittest.TestCase):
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

    def _build_embedding_dicts(self) -> tuple[dict, dict]:
        account_dict = {
            "embedding_dim": 10,
            "category_to_vector": {
                "OOV": [0.0] * 10,
                "AUTO": [0.0] * 10,
                "10000": [0.1] * 10,
            },
        }
        unit_dict = {
            "embedding_dim": 10,
            "category_to_vector": {
                "OOV": [0.0] * 10,
                "AUTO": [0.0] * 10,
                "ADM": [0.2] * 10,
            },
        }
        return account_dict, unit_dict

    def test_predict_knn_rule_and_degree_signal(self):
        """Verifica regra oficial: atipico=1 quando atipico_degree > threshold_train_model, sem negar score."""
        score_df = self._build_minimal_score_df()
        account_dict, unit_dict = self._build_embedding_dicts()

        class Model:
            def decision_function(self, X):
                return np.array([0.2, 0.8, 1.6], dtype=np.float64)

        out = knn._predict_knn(
            model=Model(),
            score_df=score_df,
            account_dict=account_dict,
            unit_dict=unit_dict,
            feature_scaler=None,
            threshold_train_model=0.75,
        )
        self.assertTrue((out["atipico"] == np.array([0, 1, 1], dtype=np.int8)).all())
        self.assertTrue(np.allclose(out["atipico_degree"].to_numpy(dtype=np.float32), np.array([0.2, 0.8, 1.6], dtype=np.float32)))

    def test_score_holdout_panel_and_holdout_from_degrees(self):
        """Graus do painel_test pelo auxiliar (score em lotes) e bloco: quantil, n_test e taxa acima do threshold do auxiliar."""
        test_df = self._build_minimal_score_df().loc[np.arange(3).repeat(2)].reset_index(drop=True)
        account_dict, unit_dict = self._build_embedding_dicts()

        class Model:
            threshold_ = 0.0

            def decision_function(self, X):
                return np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1)

        X_full, _, _ = knn._prepare_model_matrix(test_df, account_dict, unit_dict, None)
        scores = Model().decision_function(X_full)
        with patch("models._knn.KNN_SCORE_BATCH_SIZE", 4):
            test_degree = knn._score_holdout_panel(Model(), test_df.copy(), account_dict, unit_dict, None)
        np.testing.assert_array_equal(test_degree, scores.astype(np.float32))
        aux_train_degree = np.array([0.1, 0.2, 0.3, 5.0], dtype=np.float64)
        block = knn._holdout_from_degrees({"aux_train_degree": aux_train_degree, "test_degree": test_degree}, 0.25)
        threshold_train_only = float(np.percentile(aux_train_degree, 75.0))
        degrees = test_degree.astype(np.float64)
        self.assertEqual(block["threshold_train_only"], threshold_train_only)
        self.assertEqual(block["n_test"], 6)
        self.assertEqual(block["threshold_test_calibrated"], float(np.quantile(degrees, 0.75)))
        self.assertEqual(block["anomaly_rate_test"], float((degrees > threshold_train_only).mean()))

        class _WrongSize:
            threshold_ = 0.0

            def decision_function(self, X):
                return np.zeros(len(X) + 1, dtype=np.float64)

        with self.assertRaises(ValueError):
            knn._score_holdout_panel(_WrongSize(), test_df.copy(), account_dict, unit_dict, None)

    def test_holdout_block_uses_abs_denominator_and_none_when_disabled(self):
        block = knn._holdout_diagnostics_block(enabled=True, threshold_train_only=-2.0, threshold_test_calibrated=-1.0, anomaly_rate_test=0.01, n_test=10)
        self.assertAlmostEqual(block["threshold_delta_abs"], 1.0)
        self.assertAlmostEqual(block["threshold_delta_rel"], 0.5)
        self.assertTrue(block["threshold_stability_warning"])
        self.assertIsNone(block["skipped_reason"])
        self.assertEqual(block["holdout_months"], int(knn.TEST_HOLDOUT_MONTHS))
        disabled = knn._holdout_diagnostics_block(enabled=False)
        self.assertFalse(disabled["enabled"])
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel", "threshold_stability_warning", "n_test"]:
            self.assertIsNone(disabled[key])

    def test_holdout_block_stability_warning_follows_config_limit(self):
        """Delta relativo acima/abaixo de KNN_THRESHOLD_STABILITY_ALERT liga/desliga o alerta do modulo."""
        alert = float(knn.KNN_THRESHOLD_STABILITY_ALERT)
        above = knn._holdout_diagnostics_block(enabled=True, threshold_train_only=1.0, threshold_test_calibrated=1.0 + 2 * alert, anomaly_rate_test=0.0, n_test=5)
        below = knn._holdout_diagnostics_block(enabled=True, threshold_train_only=1.0, threshold_test_calibrated=1.0 + alert / 2, anomaly_rate_test=0.0, n_test=5)
        self.assertIs(above["threshold_stability_warning"], True)
        self.assertIs(below["threshold_stability_warning"], False)

    def test_fit_knn_threshold_and_train_rate_follow_contamination(self):
        """kNN real: threshold_ = quantil 1-contamination de decision_scores_; taxa de ajuste ~ contamination."""
        rng = np.random.default_rng(5)
        X = rng.normal(size=(2000, 6)).astype(np.float32)
        model = knn._fit_knn(X)
        scores = np.asarray(model.decision_scores_, dtype=np.float64)
        self.assertAlmostEqual(float(model.threshold_), float(np.percentile(scores, 100 * (1 - float(knn.KNN_CONTAMINATION)))), places=10)
        self.assertLessEqual(abs(float((scores > model.threshold_).mean()) - float(knn.KNN_CONTAMINATION)), 0.001)
        # decision_function consulta o NearestNeighbors ajustado (k-esima distancia).
        dist, _ = model.neigh_.kneighbors(X[:5], n_neighbors=int(knn.KNN_N_NEIGHBORS))
        np.testing.assert_allclose(model.decision_function(X[:5]), dist[:, -1])

    def test_fit_knn_brute_drops_unused_balltree_without_future_warning(self):
        """Com algorithm=brute o BallTree extra do pyod (tree_) nao fica no modelo e o FutureWarning e suprimido."""
        X = np.random.default_rng(1).normal(size=(200, 4)).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            model = knn._fit_knn(X)
        self.assertEqual(str(knn.KNN_ALGORITHM), "brute")
        self.assertIsNone(model.neigh_._tree)
        self.assertFalse(hasattr(model, "tree_"))
        self.assertEqual(model.decision_function(X[:3]).shape, (3,))

    def test_batch_scoring_matches_full_scoring(self):
        """Verifica que batch scoring produz os mesmos graus do score completo."""
        score_df = self._build_minimal_score_df().loc[np.arange(3).repeat(100)].reset_index(drop=True)
        account_dict, unit_dict = self._build_embedding_dicts()

        class Model:
            def decision_function(self, X):
                # deterministico por linha: soma absoluta das features
                return np.abs(np.asarray(X, dtype=np.float64)).sum(axis=1)

        scaler = knn._fit_feature_scaler(score_df)
        with patch("models._knn.KNN_SCORE_BATCH_SIZE", 50):
            out_batch = knn._predict_knn(
                model=Model(),
                score_df=score_df.copy(),
                account_dict=account_dict,
                unit_dict=unit_dict,
                feature_scaler=scaler,
                threshold_train_model=0.0,
            )

        X_full, _, _ = knn._prepare_model_matrix(score_df, account_dict, unit_dict, scaler)
        full_decision = Model().decision_function(X_full).astype(np.float32)
        self.assertTrue(np.allclose(out_batch["atipico_degree"].to_numpy(dtype=np.float32), full_decision))

    def test_no_score_samples_in_module(self):
        """Verifica contrato: modulo usa decision_function e nao score_samples."""
        module_text = (SRC / "models" / "_knn.py").read_text(encoding="utf-8")
        self.assertNotIn("score_samples(", module_text)

    def test_persist_model_meta_required_fields(self):
        """Verifica metadados obrigatorios (sem notas de sinal falsas) e o bloco de diagnostico fora da amostra."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meta_path = tmp / "knn_meta.json"
            _persist_dummy(tmp)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            self.assertEqual(meta["model_type"], "kNN")
            self.assertIn("score_definition", meta)
            self.assertNotIn("signal_note", meta)  # afirmava sinal oposto ao IF/EIF (falso: todos maior = mais anomalo)
            self.assertNotIn("complementarity_note", meta)
            self.assertAlmostEqual(float(meta["anomaly_rate_test"]), 0.004, places=8)
            self.assertTrue(meta["holdout_diagnostics"]["enabled"])
            self.assertAlmostEqual(float(meta["holdout_diagnostics"]["threshold_train_only"]), 0.5, places=8)
            self.assertAlmostEqual(float(meta["threshold_test_calibrated"]), 0.6, places=8)
            self.assertNotIn("in-sample", json.dumps(meta))
            self.assertEqual(meta["embedding_dicts_required"], ["dict_account_ik.json", "dict_unit_ik.json"])
            self.assertEqual(int(meta["n_test_calibrated"]), 400)
            self.assertEqual(int(meta["training_rows_fit"]), 800)
            self.assertTrue(bool(meta["threshold_stability_warning"]))
            self.assertNotIn("leaf_size", meta["parameters"])  # brute: leaf_size nao se aplica
            self.assertEqual(meta["feature_scaling"]["method"], "StandardScaler")
            self.assertEqual(meta["feature_scaling"]["features_scaled"], [f for f in knn.SCALAR_FEATURES if f != "mont_mi_z"])
            self.assertEqual(meta["feature_scaling"]["passthrough_features"], ["mont_mi_z"])
            self.assertIn("winsorizada", meta["feature_scaling"]["passthrough_note"])
            self.assertEqual(meta["embedding_dict_sha256"], {"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64})

    def test_persist_model_rejects_non_finite_threshold(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch("models._knn.MODEL_ARTIFACTS_DIR", tmp), patch("models._knn.MODEL_PATH", tmp / "m.joblib"), patch("models._knn.MODEL_META_PATH", tmp / "m.json"):
                with self.assertRaises(ValueError):
                    knn._persist_model(
                        model=_DummyKNN(threshold=float("nan"), decisions=[0.1]),
                        feature_scaler=_dummy_scaler(),
                        feature_names=["f0"],
                        embedding_sizes={"no_conta_5d": 1, "area_depto": 1},
                        embedding_meta={"account_dim": 1, "unit_dim": 1, "account_categories": 1, "unit_categories": 1},
                        embedding_hashes={"dict_account_ik": "a", "dict_unit_ik": "b"},
                        training_meta={"training_rows_total": 10, "training_rows_fit": 10, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0},
                        threshold_train_model=float("nan"),
                        anomaly_rate_train=0.0,
                        holdout_diagnostics=knn._holdout_diagnostics_block(enabled=False),
                    )


def _persist_dummy(tmp: Path) -> tuple[Path, Path]:
    model_path = tmp / "knn.joblib"
    meta_path = tmp / "knn_meta.json"
    model = _DummyKNN(threshold=0.5, decisions=[0.1, 0.2, 0.8, 0.9])
    with patch("models._knn.MODEL_ARTIFACTS_DIR", tmp), patch("models._knn.MODEL_PATH", model_path), patch("models._knn.MODEL_META_PATH", meta_path):
        knn._persist_model(
            model=model,
            feature_scaler=_dummy_scaler(),
            feature_names=[f"f{i}" for i in range(27)],
            embedding_sizes={"no_conta_5d": 10, "area_depto": 10},
            embedding_meta={"account_dim": 10, "unit_dim": 10, "account_categories": 100, "unit_categories": 20},
            embedding_hashes={"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64},
            training_meta={"training_rows_total": 1000, "training_rows_fit": 800, "training_period_start": "2024-01-01", "training_period_end": "2025-09-30", "global_avg": 12.5, "global_median": 9.0},
            threshold_train_model=0.5,
            anomaly_rate_train=0.003,
            holdout_diagnostics=knn._holdout_diagnostics_block(enabled=True, threshold_train_only=0.5, threshold_test_calibrated=0.6, anomaly_rate_test=0.004, n_test=400),
        )
    return model_path, meta_path


class TestKnnVectorizedEquivalence(unittest.TestCase):
    """Otimizacoes devem ser numericamente identicas as implementacoes anteriores."""

    def test_normalize_category_series_matches_scalar(self):
        series = pd.Series([" A ", "", None, np.nan, 12345, 1.5, pd.NA, "  ", "x y"], dtype=object)
        for fill_auto in (True, False):
            expected = series.map(lambda v: _legacy_normalize_category(v, fill_auto)).tolist()
            self.assertEqual(knn._normalize_category_series(series, fill_auto).tolist(), expected)
        cat = pd.Series(["B", None, ""], dtype="category")
        self.assertEqual(knn._normalize_category_series(cat, True).tolist(), ["B", "AUTO", "AUTO"])

    def test_extract_embedding_matrix_matches_legacy(self):
        rng = np.random.default_rng(3)
        c2v = {tok: [float(x) for x in rng.normal(size=4)] for tok in ["OOV", "AUTO", "A", "B", "C"]}
        series = pd.Series(["A", "B", "", None, "Z", " C ", "A", np.nan] * 25, dtype=object)
        for fill_auto in (True, False):
            legacy = _legacy_extract_embedding_matrix(series, c2v, 4, fill_auto)
            new = knn._extract_embedding_matrix(series, {"embedding_dim": 4, "category_to_vector": c2v}, fill_auto=fill_auto)
            self.assertEqual(new.dtype, np.float32)
            self.assertTrue(np.array_equal(new, legacy))
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "d.json"
            p.write_text(json.dumps({"category_to_vector": c2v}), encoding="utf-8")
            loaded = knn._load_embedding_dictionary(p, "f")
        self.assertEqual(loaded["matrix"].shape, (5, 4))
        self.assertEqual(len(loaded["sha256"]), 64)
        self.assertTrue(np.array_equal(knn._extract_embedding_matrix(series, loaded, fill_auto=False), _legacy_extract_embedding_matrix(series, c2v, 4, False)))

    def test_extract_embedding_matrix_raises_on_dim_mismatch(self):
        with self.assertRaises(ValueError):
            knn._extract_embedding_matrix(pd.Series(["A"]), {"embedding_dim": 2, "category_to_vector": {"OOV": [0.0], "A": [1.0]}}, fill_auto=False)

    def test_downsample_training_frame_matches_legacy(self):
        df = _synthetic_training_frame()
        for cap in (50, 123, 399):
            with patch("models._knn.KNN_TRAINING_ROWS_CAP", cap):
                new = knn._downsample_training_frame(df)
            legacy = _legacy_downsample_training_frame(df, cap, knn.KNN_RANDOM_STATE).drop(columns=["no_conta_1d"], errors="ignore")
            self.assertEqual(len(new), cap)
            pd.testing.assert_frame_equal(new.reset_index(drop=True), legacy.reset_index(drop=True))
        with patch("models._knn.KNN_TRAINING_ROWS_CAP", 1000):
            self.assertIs(knn._downsample_training_frame(df), df)

    def test_stratified_sample_respects_cap_and_is_deterministic(self):
        """Amostra do diagnostico: <= cap, deterministica pela seed, subconjunto na ordem original; sem cap = proprio df."""
        df = _synthetic_training_frame()
        for cap in (1, 37, 250):
            first = knn._stratified_sample(df, cap, knn.KNN_RANDOM_STATE)
            second = knn._stratified_sample(df, cap, knn.KNN_RANDOM_STATE)
            self.assertEqual(len(first), cap)
            pd.testing.assert_frame_equal(first, second)
            positions = pd.Index(df["id"]).get_indexer(first["id"])
            self.assertTrue((positions >= 0).all())  # subconjunto do painel
            self.assertTrue(np.all(np.diff(positions) > 0))  # ordem original preservada
        self.assertFalse(knn._stratified_sample(df, 37, knn.KNN_RANDOM_STATE)["id"].equals(knn._stratified_sample(df, 37, knn.KNN_RANDOM_STATE + 1)["id"]))
        for cap in (0, -1, len(df), len(df) + 1):
            self.assertIs(knn._stratified_sample(df, cap, knn.KNN_RANDOM_STATE), df)
        # O ajuste do modelo final segue identico: _downsample_training_frame = _stratified_sample(KNN_TRAINING_ROWS_CAP)
        with patch("models._knn.KNN_TRAINING_ROWS_CAP", 123):
            pd.testing.assert_frame_equal(knn._downsample_training_frame(df), knn._stratified_sample(df, 123, knn.KNN_RANDOM_STATE))

    def test_stratum_labels_treat_invalid_date_and_null_account(self):
        df = pd.DataFrame({"data_lancto": [pd.NaT, "2024-03-05", "2024-03-06"], "no_conta_5d": ["11001", None, "21002"]})
        self.assertEqual(knn._stratum_labels(df).tolist(), ["unknown|1", "2024-03|?", "2024-03|2"])

    def test_format_brl_series_matches_legacy(self):
        series = pd.Series([0.0, 1.5, -1234567.891, np.nan, 1e12, 0.005, -0.5, None], dtype=object)
        expected = series.map(_legacy_format_brl_number).tolist()
        self.assertEqual(knn._format_brl_series(series).tolist(), expected)
        self.assertEqual(expected[2], "-1.234.567,89")

    def test_build_global_reference_stats_uses_raw_amount(self):
        df = pd.DataFrame({"mont_mi": [1.0, 3.0], "mont_mi_w": [100.0, 300.0]})
        self.assertEqual(knn._build_global_reference_stats(df), (2.0, 2.0))
        self.assertEqual(knn.REFERENCE_BASE_COLUMN, "mont_mi")

    def test_validate_required_columns_requires_feature_columns(self):
        base = TestKNN()._build_minimal_score_df()
        knn._validate_required_columns(base, "painel")
        with self.assertRaises(KeyError):
            knn._validate_required_columns(base.drop(columns=["dias_ultimo"]), "painel")
        with self.assertRaises(KeyError):
            knn._validate_required_columns(base.drop(columns=["mont_mi"]), "painel")

    def test_mont_mi_z_required_without_winsorized_fallback(self):
        """Contrato: o modelo le mont_mi_z (bruto padronizado) no treino e no score; mont_mi_wz nao substitui."""
        base = TestKNN()._build_minimal_score_df().drop(columns=["mont_mi_z"]).assign(mont_mi_wz=0.0)
        with self.assertRaises(KeyError) as ctx:
            knn._validate_required_columns(base, "painel_train")
        self.assertIn("mont_mi_z", str(ctx.exception))
        self.assertNotIn("mont_mi_wz", knn.LOAD_COLUMNS)
        self.assertNotIn("mont_mi_w", knn.LOAD_COLUMNS)


class TestKnnReferenceKeys(unittest.TestCase):
    def test_nan_amount_has_null_sign_and_null_account_stays_null(self):
        df = pd.DataFrame(
            {
                "no_conta_5d": pd.Series(["11001", None, " 21002 ", ""], dtype=object),
                "area_depto": ["ADM", None, "", "FIN"],
                "mont_mi": [5.0, np.nan, -2.0, 0.0],
            }
        )
        out = knn._prepare_reference_keys(df)
        self.assertEqual(out["sign"].tolist(), ["positive", None, "negative", "positive"])
        self.assertEqual(out["no_conta_5d"].tolist(), ["11001", None, "21002", None])
        self.assertEqual(out["no_conta_1d"].tolist(), ["1", None, "2", None])
        self.assertEqual(out["area_depto"].tolist(), ["ADM", "AUTO", "AUTO", "FIN"])
        # sem sinal/conta: sem match no dict_iqr -> media/mediana globais (nunca o grupo 'negative' ou 'N').
        pair = pd.DataFrame({"no_conta_5d": ["11001"], "area_depto": ["ADM"], "sign": ["negative"], "avg": [1.0], "median": [1.0]})
        one = pd.DataFrame({"no_conta_1d": ["N"], "sign": ["negative"], "avg": [7.0], "median": [7.0]})
        enriched = knn._enrich_with_reference_stats(out, pair, one, global_avg=99.0, global_median=98.0)
        self.assertEqual(enriched.loc[1, "avg"], 99.0)
        self.assertEqual(enriched.loc[1, "median"], 98.0)


class TestKnnScaling(unittest.TestCase):
    def test_scaler_fitted_on_fit_rows_and_constant_column_has_unit_scale(self):
        df = TestKNN()._build_minimal_score_df()
        df["e_primeiro"] = 0
        scaler = knn._fit_feature_scaler(df)
        idx = knn.SCALAR_FEATURES.index("e_primeiro")
        self.assertEqual(float(scaler.scale_[idx]), 1.0)
        acc, unit = TestKNN()._build_embedding_dicts()
        X, _, _ = knn._prepare_model_matrix(df, acc, unit, scaler)
        z_idx = knn.SCALAR_FEATURES.index("mont_mi_z")
        scaled_cols = [i for i in range(len(knn.SCALAR_FEATURES)) if i != z_idx]
        np.testing.assert_allclose(X[:, scaled_cols].mean(axis=0), 0.0, atol=1e-6)
        # mont_mi_z passthrough: ja padronizado pela regua winsorizada do painel_train
        np.testing.assert_allclose(X[:, z_idx], df["mont_mi_z"].to_numpy(dtype=np.float32), atol=1e-6)
        # embeddings nao sao padronizados
        np.testing.assert_allclose(X[:, len(knn.SCALAR_FEATURES) : len(knn.SCALAR_FEATURES) + 10], 0.1, atol=1e-7)
        with self.assertRaises(ValueError):
            knn._fit_feature_scaler(df.iloc[0:0])
        empty, _, _ = knn._prepare_model_matrix(df.iloc[0:0], acc, unit, scaler)
        self.assertEqual(empty.shape, (0, 27))

    def test_knn_not_dominated_by_dias_ultimo(self):
        """Experimento do relatorio: sem padronizacao a distancia e dominada por dias_ultimo (em dias) e os 20 maiores
        graus sao todos caudas de dias_ultimo; com o StandardScaler do modulo os 20 montantes extremos plantados
        (|mont_mi_z| = 6, dias_ultimo tipico) voltam ao topo."""
        train, planted = _dias_dominance_panel()
        acc, unit = TestKNN()._build_embedding_dicts()
        recall = {}
        for label, scaler in (("raw", None), ("scaled", knn._fit_feature_scaler(train))):
            X_fit, _, _ = knn._prepare_model_matrix(train, acc, unit, scaler)
            model = knn._fit_knn(X_fit)
            top = np.argsort(-np.asarray(model.decision_scores_))[: len(planted)]
            recall[label] = len(set(top.tolist()) & set(planted.tolist())) / len(planted)
        self.assertLessEqual(recall["raw"], 0.2)
        self.assertGreaterEqual(recall["scaled"], 0.7)


def _dias_dominance_panel(n: int = 2000, seed: int = 11) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    train = pd.DataFrame(
        {
            "no_conta_5d": ["10000"] * n,
            "area_depto": ["ADM"] * n,
            "mont_mi": rng.normal(size=n),
            "mont_mi_z": rng.normal(size=n),
            "tipo_doc_hot": rng.integers(0, 2, size=n),
            "sin_data": rng.uniform(-1, 1, size=n),
            "cos_data": rng.uniform(-1, 1, size=n),
            "dias_ultimo": rng.exponential(scale=365.0, size=n).round(),
            "e_primeiro": np.zeros(n, dtype=int),
            "log1p_var_median_3m": rng.normal(0.3, 0.2, size=n),
        }
    )
    planted = np.arange(20)
    train.loc[planted, "mont_mi_z"] = np.where(planted % 2 == 0, 6.0, -6.0)
    train.loc[planted, "dias_ultimo"] = float(train["dias_ultimo"].median())
    return train, planted


class TestKnnScoreOnly(unittest.TestCase):
    def test_persist_model_writes_score_only_keys(self):
        """Verifica que payload e meta persistem as chaves exigidas pelo modo score-only (schema 2)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path, meta_path = _persist_dummy(Path(tmpdir))
            payload = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)

        for obj in (payload, meta):
            self.assertEqual(obj["score_only_schema_version"], knn.SCORE_ONLY_SCHEMA_VERSION)
            self.assertGreaterEqual(obj["score_only_schema_version"], 2)
            self.assertAlmostEqual(obj["threshold_degree"], 0.5, places=8)
            self.assertAlmostEqual(obj["global_avg"], 12.5, places=8)
            self.assertAlmostEqual(obj["global_median"], 9.0, places=8)
            self.assertEqual(obj["reference_base_column"], "mont_mi")
            self.assertEqual(obj["embedding_dict_sha256"], {"dict_account_ik": "a" * 64, "dict_unit_ik": "b" * 64})
        self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2025-09-30"})
        self.assertAlmostEqual(payload["contamination"], float(knn.KNN_CONTAMINATION))
        self.assertEqual(payload["scaled_feature_names"], knn.SCALAR_FEATURES)
        self.assertIsInstance(payload["feature_scaler"], knn.StandardScaler)
        self.assertNotIn("fill_values", payload)

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que artefato antigo (sem score_only_schema_version) falha pedindo retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = _persist_dummy(tmp)
            with open(meta_path, "r", encoding="utf-8-sig") as fp:
                meta = json.load(fp)
            meta.pop("score_only_schema_version", None)
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

            score = tmp / "score.parquet"
            dict_iqr = tmp / "dict_iqr.json"
            dict_acc = tmp / "dict_account.json"
            dict_unit = tmp / "dict_unit.json"
            for p in [score, dict_iqr, dict_acc, dict_unit]:
                p.write_text("ok", encoding="utf-8")

            with (
                patch("models._knn.MODEL_PATH", model_path),
                patch("models._knn.MODEL_META_PATH", meta_path),
                patch("models._knn.SCORE_PATH", score),
                patch("models._knn.DICT_IQR_PATH", dict_iqr),
                patch("models._knn.DICT_ACCOUNT_IK_PATH", dict_acc),
                patch("models._knn.DICT_UNIT_IK_PATH", dict_unit),
                patch("models._knn.get_general_logger", return_value=MagicMock()),
                patch("models._knn.get_drift_logger", return_value=MagicMock()),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    knn.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        with patch("models._knn.MODEL_PATH", Path("/nonexistent/knn.joblib")):
            with self.assertRaises(FileNotFoundError):
                knn.score_pipeline()

    def test_main_dispatches_by_mode(self):
        """Padrao: train_pipeline e depois score_pipeline; score_only so pontua; train_only so treina."""
        calls: list[str] = []
        with (
            patch("models._knn.train_pipeline", side_effect=lambda: calls.append("train")),
            patch("models._knn.score_pipeline", side_effect=lambda: calls.append("score")),
        ):
            knn.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            knn.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            knn.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                knn.main(score_only=True, train_only=True)
        calls.clear()
        with (
            patch("models._knn.train_pipeline", side_effect=lambda: calls.append("train")),
            patch("models._knn.score_pipeline", side_effect=lambda: calls.append("score")),
            patch("models._knn.recalibrate_pipeline", side_effect=lambda: calls.append("recalibrate")),
        ):
            knn.main(recalibrate=True)
            self.assertEqual(calls, ["recalibrate"])
            for flags in ({"score_only": True}, {"train_only": True}):
                with self.assertRaises(ValueError):
                    knn.main(recalibrate=True, **flags)


class TestKnnMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._knn.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                knn.main()

    def test_raises_when_test_panel_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._knn.TRAIN_PATH", fake_train):
                with patch("models._knn.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        knn.main()


class TestKnnAdditionalBranches(unittest.TestCase):
    def test_validate_required_columns_missing_mont_variants(self):
        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E"],
                "no_doc": ["D"],
                "tipo_doc": ["T"],
                "no_conta_5d": ["12345"],
                "area_depto": ["A"],
                "data_lancto": ["2026-01-01"],
                "log1p_var_median_3m": [0.1],
            }
        )
        with self.assertRaises(KeyError):
            knn._validate_required_columns(df, "painel")

    def test_prepare_reference_keys_raises_without_mont_columns(self):
        df = pd.DataFrame({"no_conta_5d": ["12345"], "area_depto": ["A"]})
        with self.assertRaises(KeyError):
            knn._prepare_reference_keys(df)

    def test_holdout_panel_edge_cases(self):
        """painel_test vazio ou so com graus NaN: n_test = 0 e quantil/taxa None (threshold do auxiliar mantido)."""
        account_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "10000": [0.1] * 10}}
        unit_dict = {"embedding_dim": 10, "category_to_vector": {"OOV": [0.0] * 10, "AUTO": [0.0] * 10, "ADM": [0.2] * 10}}

        self.assertEqual(knn._score_holdout_panel(object(), pd.DataFrame(), account_dict, unit_dict, None).size, 0)

        df = TestKNN()._build_minimal_score_df().head(1)

        class _BadModel:
            threshold_ = 0.0

            def decision_function(self, X):
                _ = X
                return np.array([np.nan], dtype=np.float64)

        test_degree = knn._score_holdout_panel(_BadModel(), df, account_dict, unit_dict, None)
        block = knn._holdout_from_degrees({"aux_train_degree": np.array([1.0, 2.0]), "test_degree": test_degree}, 0.1)
        self.assertEqual(block["n_test"], 0)
        self.assertIsNone(block["threshold_test_calibrated"])
        self.assertIsNone(block["anomaly_rate_test"])
        self.assertIsNotNone(block["threshold_train_only"])

    def test_holdout_skipped_when_train_panel_smaller_than_k_plus_1(self):
        """painel_train com < n_neighbors+1 linhas: diagnostico pulado (sem ajustar o auxiliar), treino nao aborta."""
        df = knn._prepare_reference_keys(TestKNN()._build_minimal_score_df())
        acc, unit = TestKNN()._build_embedding_dicts()
        with patch("models._knn._fit_knn") as fit_mock:
            block, degrees = knn._compute_holdout_diagnostics(df, df.copy(), acc, unit)
            empty_block, empty_degrees = knn._compute_holdout_diagnostics(df.iloc[0:0], df.copy(), acc, unit)
        fit_mock.assert_not_called()
        self.assertIsNone(degrees)
        self.assertIsNone(empty_degrees)
        for b in (block, empty_block):
            self.assertTrue(b["enabled"])
            self.assertIn("n_neighbors + 1", b["skipped_reason"])
            self.assertIsNone(b["threshold_train_only"])
        self.assertTrue(knn._format_holdout_log(block).startswith("diagnostico pulado"))

    def test_load_embedding_dictionary_error_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "d.json"

            p.write_text(json.dumps({"x": 1}), encoding="utf-8")
            with self.assertRaises(KeyError):
                knn._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"AUTO": [0.0]}}), encoding="utf-8")
            with self.assertRaises(KeyError):
                knn._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"OOV": "bad", "AUTO": [0.0]}}), encoding="utf-8")
            with self.assertRaises(TypeError):
                knn._load_embedding_dictionary(p, "f")

            p.write_text(json.dumps({"category_to_vector": {"OOV": [0.0], "AUTO": [0.0, 1.0]}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                knn._load_embedding_dictionary(p, "f")

    def test_load_iqr_dictionary_error_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "iqr.json"
            p.write_text(json.dumps({"rows": [{"no_conta_5d": "1"}], "rows_no_conta_1d": []}), encoding="utf-8")
            with self.assertRaises(KeyError):
                knn._load_iqr_dictionary(p)

            p.write_text(
                json.dumps(
                    {
                        "rows": [{"no_conta_5d": "1", "area_depto": "A", "sign": "positive", "avg": 1.0, "median": 1.0}],
                        "rows_no_conta_1d": [{"no_conta_1d": "1"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(KeyError):
                knn._load_iqr_dictionary(p)

    def test_build_global_reference_stats_empty(self):
        avg, med = knn._build_global_reference_stats(pd.DataFrame({"mont_mi": [np.nan]}))
        self.assertEqual((avg, med), (0.0, 0.0))

    def test_fit_knn_builds_model_with_expected_kwargs(self):
        class _FakeKNN:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            def fit(self, X):
                self.fitted = np.asarray(X)
                self.threshold_ = 0.1
                self.decision_scores_ = np.array([0.1], dtype=np.float64)
                return self

        with patch("models._knn.KNN", _FakeKNN):
            model = knn._fit_knn(np.zeros((4, 3), dtype=np.float32))
        model_any = cast(Any, model)
        self.assertIn("n_neighbors", model_any.kwargs)
        self.assertIn("contamination", model_any.kwargs)
        self.assertIn("algorithm", model_any.kwargs)

    def test_load_panels_success(self):
        """_load_panels le so train/test: painel_score e dict_iqr ausentes nao sao exigidos no treino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train = tmp / "train.parquet"
            test = tmp / "test.parquet"
            dict_acc = tmp / "dict_account.json"
            dict_unit = tmp / "dict_unit.json"
            for p in [train, test, dict_acc, dict_unit]:
                p.write_text("ok", encoding="utf-8")

            marker_train = pd.DataFrame({"id": ["1"]})
            marker_test = pd.DataFrame({"id": ["2"]})

            with (
                patch("models._knn.TRAIN_PATH", train),
                patch("models._knn.TEST_PATH", test),
                patch("models._knn.SCORE_PATH", tmp / "ausente_score.parquet"),
                patch("models._knn.DICT_IQR_PATH", tmp / "ausente_dict_iqr.json"),
                patch("models._knn.DICT_ACCOUNT_IK_PATH", dict_acc),
                patch("models._knn.DICT_UNIT_IK_PATH", dict_unit),
                patch("models._knn._read_panel", side_effect=[marker_train, marker_test]) as read_mock,
            ):
                train_df, test_df = knn._load_panels()

            self.assertEqual(train_df.iloc[0]["id"], "1")
            self.assertEqual(test_df.iloc[0]["id"], "2")
            self.assertEqual(read_mock.call_count, 2)

    def test_enrich_with_reference_stats_uses_fallback(self):
        result_df = pd.DataFrame(
            {
                "no_conta_5d": ["10000", "20000"],
                "area_depto": ["ADM", "ADM"],
                "no_conta_1d": ["1", "2"],
                "sign": ["positive", "positive"],
            }
        )
        pair_df = pd.DataFrame({"no_conta_5d": ["10000"], "area_depto": ["ADM"], "sign": ["positive"], "avg": [10.0], "median": [11.0]})
        one_df = pd.DataFrame({"no_conta_1d": ["2"], "sign": ["positive"], "avg": [20.0], "median": [21.0]})

        out = knn._enrich_with_reference_stats(result_df, pair_df, one_df, global_avg=30.0, global_median=31.0)
        self.assertEqual(out["avg"].tolist(), [10.0, 20.0])
        self.assertEqual(out["median"].tolist(), [11.0, 21.0])

    def test_save_outputs_writes_files(self):
        df = pd.DataFrame(
            {
                "id": ["1"],
                "emp": ["E"],
                "no_doc": ["D"],
                "tipo_doc": ["T"],
                "no_conta_5d": ["10000"],
                "area_depto": ["ADM"],
                "data_lancto": pd.to_datetime(["2026-01-01"]),
                "mont_mi": [1.0],
                "mont_mi_z": [0.1],
                "atipico": [1],
                "atipico_degree": [1.2],
                "avg": [1.0],
                "median": [1.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_csv = tmp / "knn.csv"
            out_parquet = tmp / "knn.parquet"
            with patch("models._knn.OUTPUT_DIR", tmp), patch("models._knn.OUTPUT_CSV_PATH", out_csv), patch("models._knn.OUTPUT_PARQUET_PATH", out_parquet):
                knn._save_outputs(df)
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_parquet.exists())


class _FakeKnnModel:
    """kNN falso e deterministico (distancia ao centro do ajuste); picklable para o joblib do _persist_model."""

    def __init__(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.center_ = X.mean(axis=0)
        self.n_fit_ = int(X.shape[0])
        self.decision_scores_ = self.decision_function(X)
        self.threshold_ = float(np.quantile(self.decision_scores_, 1.0 - float(knn.KNN_CONTAMINATION)))

    def decision_function(self, X):
        return np.linalg.norm(np.asarray(X, dtype=np.float64) - self.center_, axis=1)


def _pipeline_panel(n: int, start: str, end: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, size=n), unit="s").normalize()
    mont = rng.normal(100.0, 30.0, size=n)
    return pd.DataFrame(
        {
            "id": [f"{seed}-{i}" for i in range(n)],
            "emp": ["E1"] * n,
            "no_doc": [f"D{i}" for i in range(n)],
            "tipo_doc": ["AA"] * n,
            "no_conta_5d": rng.choice(["10000", "20000"], size=n),
            "area_depto": rng.choice(["ADM", "FIN"], size=n),
            "data_lancto": dates,
            "mont_mi": mont,
            "mont_mi_z": (mont - 100.0) / 30.0,
            "tipo_doc_hot": rng.integers(0, 2, size=n),
            "sin_data": np.sin(np.arange(n)),
            "cos_data": np.cos(np.arange(n)),
            "dias_ultimo": rng.integers(1, 30, size=n).astype(float),
            "e_primeiro": rng.integers(0, 2, size=n),
            "log1p_var_median_3m": rng.normal(0.0, 0.2, size=n),
        }
    )


class TestKnnFormatBrlEmpty(unittest.TestCase):
    def test_format_brl_series_empty_or_all_nan(self):
        """Execucao sem atipicos: serie vazia ou so NaN nao quebra o CSV BRL."""
        self.assertEqual(knn._format_brl_series(pd.Series([], dtype=float)).tolist(), [])
        self.assertEqual(knn._format_brl_series(pd.Series([np.nan, None], dtype=object)).tolist(), ["", ""])


class TestKnnHoldoutDiagnostics(unittest.TestCase):
    """Diagnostico fora da amostra: auxiliar so no painel_train, final em train+test, score independente da flag."""

    def _run(self, holdout_enabled: bool, extra: tuple = ()) -> tuple[list[int], dict, pd.DataFrame]:
        """Treino (sem painel_score) + score pelo main() padrao; `extra` sao patches adicionais."""
        train = _pipeline_panel(60, "2025-01-01", "2025-09-30", seed=1)
        test = _pipeline_panel(25, "2025-10-01", "2025-12-31", seed=2)
        score = _pipeline_panel(30, "2026-01-01", "2026-03-31", seed=3)
        emb = {"OOV": [0.0, 0.0], "AUTO": [0.0, 0.0], "10000": [0.3, -0.2], "20000": [-0.1, 0.4], "ADM": [0.2, 0.1], "FIN": [-0.3, 0.2]}
        fit_rows: list[int] = []

        def _spy_fit(X):
            fit_rows.append(int(X.shape[0]))
            return _FakeKnnModel(X)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_path = tmp / "emb.json"
            dict_path.write_text(json.dumps({"category_to_vector": emb}), encoding="utf-8")
            iqr_path = tmp / "dict_iqr.json"
            iqr_path.write_text(
                json.dumps(
                    {
                        "rows": [{"no_conta_5d": "10000", "area_depto": "ADM", "sign": "positive", "avg": 100.0, "median": 99.0}],
                        "rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "avg": 90.0, "median": 91.0}],
                    }
                ),
                encoding="utf-8",
            )
            score_path = tmp / "painel_score.parquet"
            score.to_parquet(score_path, index=False)
            with (
                patch("models._knn._load_panels", return_value=(train.copy(), test.copy())),
                patch("models._knn.SCORE_PATH", score_path),
                patch("models._knn._fit_knn", side_effect=_spy_fit),
                patch("models._knn.HOLDOUT_DIAGNOSTICS", holdout_enabled),
                patch("models._knn.KNN_TRAINING_ROWS_CAP", 0),
                patch("models._knn.DICT_ACCOUNT_IK_PATH", dict_path),
                patch("models._knn.DICT_UNIT_IK_PATH", dict_path),
                patch("models._knn.DICT_IQR_PATH", iqr_path),
                patch("models._knn.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._knn.MODEL_PATH", tmp / "knn.joblib"),
                patch("models._knn.MODEL_META_PATH", tmp / "knn_meta.json"),
                patch("models._knn.OUTPUT_DIR", tmp),
                patch("models._knn.OUTPUT_CSV_PATH", tmp / "knn.csv"),
                patch("models._knn.OUTPUT_PARQUET_PATH", tmp / "knn.parquet"),
                patch("models._knn.get_general_logger"),
                patch("models._knn.get_drift_logger"),
                patch("models._knn.log_execution_event"),
                patch("models._knn.log_drift_event"),
                ExitStack() as stack,
            ):
                for extra_patch in extra:
                    stack.enter_context(extra_patch)
                knn.main()
            meta = json.loads((tmp / "knn_meta.json").read_text(encoding="utf-8"))
            output = pd.read_parquet(tmp / "knn.parquet")
        return fit_rows, meta, output

    def test_auxiliary_fit_uses_only_train_rows_and_final_uses_train_plus_test(self):
        fit_rows, meta, _ = self._run(holdout_enabled=True)
        self.assertEqual(fit_rows, [60, 85])  # auxiliar (so painel_train) e final (train+test)
        block = meta["holdout_diagnostics"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["n_test"], 25)
        self.assertEqual(block["holdout_months"], int(knn.TEST_HOLDOUT_MONTHS))
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel"]:
            self.assertIsNotNone(block[key])
        self.assertEqual(meta["threshold_test_calibrated"], block["threshold_test_calibrated"])
        self.assertNotEqual(block["threshold_train_only"], meta["threshold_degree"])
        # Caps nao atingidos: painel_train e painel_test inteiros (mesmo diagnostico de antes da amostragem).
        self.assertEqual((block["train_rows_total"], block["train_rows_used"]), (60, 60))
        self.assertEqual((block["test_rows_total"], block["test_rows_scored"]), (25, 25))
        self.assertEqual(block["sampling_seed"], int(knn.KNN_RANDOM_STATE))
        self.assertEqual(block["test_sample_cap"], int(knn.KNN_HOLDOUT_TEST_SAMPLE))

    def test_holdout_test_sample_cap_and_meta_records_sizes(self):
        """KNN_HOLDOUT_TEST_SAMPLE atingido: auxiliar pontua so a amostra; modelo final, threshold e score nao mudam."""
        fit_rows, meta, out = self._run(holdout_enabled=True, extra=(patch("models._knn.KNN_HOLDOUT_TEST_SAMPLE", 10),))
        self.assertEqual(fit_rows, [60, 85])
        block = meta["holdout_diagnostics"]
        self.assertEqual((block["train_rows_total"], block["train_rows_used"]), (60, 60))
        self.assertEqual((block["test_rows_total"], block["test_rows_scored"]), (25, 10))
        self.assertEqual(block["n_test"], 10)
        self.assertEqual(block["test_sample_cap"], 10)
        self.assertEqual(block["sampling_seed"], int(knn.KNN_RANDOM_STATE))
        self.assertIn("estratificadas", block["sampling"])
        self.assertEqual(meta["anomaly_rate_test"], block["anomaly_rate_test"])
        self.assertIn("test_rows_scored=10/25", knn._format_holdout_log(block))
        _, meta_again, _ = self._run(holdout_enabled=True, extra=(patch("models._knn.KNN_HOLDOUT_TEST_SAMPLE", 10),))
        for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "n_test", "test_rows_scored"]:
            self.assertEqual(meta_again["holdout_diagnostics"][key], block[key])
        _, meta_off, out_off = self._run(holdout_enabled=False)
        self.assertEqual(meta["threshold_degree"], meta_off["threshold_degree"])
        pd.testing.assert_frame_equal(out.reset_index(drop=True), out_off.reset_index(drop=True))

    def test_disabled_skips_auxiliary_fit_and_records_disabled_block(self):
        fit_rows, meta, _ = self._run(holdout_enabled=False)
        self.assertEqual(fit_rows, [85])
        self.assertFalse(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNone(meta["holdout_diagnostics"]["threshold_test_calibrated"])
        self.assertIsNone(meta["threshold_test_calibrated"])
        for key in ["sampling_seed", "train_rows_used", "test_rows_total", "test_rows_scored"]:
            self.assertIsNone(meta["holdout_diagnostics"][key])
        self.assertIsNone(meta["anomaly_rate_test"])

    def test_score_is_identical_with_flag_on_or_off(self):
        _, meta_on, out_on = self._run(holdout_enabled=True)
        _, meta_off, out_off = self._run(holdout_enabled=False)
        self.assertEqual(meta_on["threshold_degree"], meta_off["threshold_degree"])
        self.assertGreater(len(out_on), 0)
        pd.testing.assert_frame_equal(out_on.reset_index(drop=True), out_off.reset_index(drop=True))


def _runtime_patches(root: Path, drift_mock: MagicMock) -> list[Any]:
    art = root / "model_artifacts"
    proc = root / "input" / "processed"
    out = root / "output"
    targets = {
        "TRAIN_PATH": proc / "painel_train.parquet",
        "TEST_PATH": proc / "painel_test.parquet",
        "SCORE_PATH": proc / "painel_score.parquet",
        "DICT_IQR_PATH": art / "dict_iqr.json",
        "DICT_ACCOUNT_IK_PATH": art / "dict_account_ik.json",
        "DICT_UNIT_IK_PATH": art / "dict_unit_ik.json",
        "DICT_ACCOUNT_IK_TRAIN_PATH": art / "dict_account_ik_train.json",
        "DICT_UNIT_IK_TRAIN_PATH": art / "dict_unit_ik_train.json",
        "MODEL_ARTIFACTS_DIR": art,
        "MODEL_PATH": art / "knn.joblib",
        "MODEL_META_PATH": art / "knn_meta.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "knn.csv",
        "OUTPUT_PARQUET_PATH": out / "knn.parquet",
    }
    patches = [patch(f"models._knn.{name}", value) for name, value in targets.items()]
    patches += [
        patch("models._knn.get_general_logger", return_value=MagicMock()),
        patch("models._knn.get_drift_logger", return_value=MagicMock()),
        patch("models._knn.log_drift_event", drift_mock),
    ]
    return patches


class TestKnnRuntimeScoreOnly(unittest.TestCase):
    """Treino real + score-only em runtime sintetico (fixture de tests/_score_only_fixture.py)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="knn_rt_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        with ExitStack() as stack:
            for p in _runtime_patches(cls.base_root, MagicMock()):
                stack.enter_context(p)
            knn.main()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    def _score_only(self, root: Path, *extra: Any) -> MagicMock:
        drift = MagicMock()
        with ExitStack() as stack:
            for p in [*_runtime_patches(root, drift), *extra]:
                stack.enter_context(p)
            knn.score_pipeline()
        return drift

    def test_artifact_has_scaler_hashes_and_holdout(self):
        payload = joblib.load(self.base_root / "model_artifacts" / "knn.joblib")
        meta = json.loads((self.base_root / "model_artifacts" / "knn_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["feature_scaler"].n_features_in_, len(knn.SCALAR_FEATURES))
        self.assertFalse(hasattr(payload["model"], "tree_"))
        self.assertEqual(len(payload["embedding_dict_sha256"]["dict_account_ik"]), 64)
        self.assertTrue(meta["holdout_diagnostics"]["enabled"])
        self.assertIsNotNone(meta["holdout_diagnostics"]["anomaly_rate_test"])

    def test_contamination_change_warns_and_drift_logs_artifact_value(self):
        root = self._copy_root("contam")
        artifact_contamination = float(joblib.load(root / "model_artifacts" / "knn.joblib")["contamination"])
        with patch("builtins.print") as print_mock:
            drift = self._score_only(root, patch("models._knn.KNN_CONTAMINATION", 0.10))
        printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
        self.assertIn("AVISO", printed)
        self.assertIn("contamination", printed)
        extra = drift.call_args.kwargs["extra"]
        self.assertEqual(extra["contamination"], artifact_contamination)
        self.assertEqual(extra["config_contamination"], 0.10)

    def test_score_only_fails_when_ik_dict_changes(self):
        root = self._copy_root("swap")
        dict_path = root / "model_artifacts" / "dict_unit_ik.json"
        payload = json.loads(dict_path.read_text(encoding="utf-8"))
        payload["category_to_vector"]["ADM"] = [v + 1.0 for v in payload["category_to_vector"]["ADM"]]
        dict_path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(RuntimeError) as ctx:
            with patch("sys.stderr"):
                self._score_only(root)
        self.assertIn("dict_unit_ik", str(ctx.exception))
        self.assertIn("Reexecute o treino", str(ctx.exception))

    def test_score_only_empty_panel_writes_empty_output(self):
        root = self._copy_root("empty")
        score_path = root / "input" / "processed" / "painel_score.parquet"
        pd.read_parquet(score_path).iloc[0:0].to_parquet(score_path, index=False)
        out_parquet = root / "output" / "knn.parquet"
        self.assertGreater(len(pd.read_parquet(out_parquet)), 0)  # saida antiga do treino
        self._score_only(root)
        self.assertEqual(len(pd.read_parquet(out_parquet)), 0)

    def test_train_with_tiny_train_panel_skips_holdout_and_finishes(self):
        root = self._copy_root("tiny")
        train_path = root / "input" / "processed" / "painel_train.parquet"
        pd.read_parquet(train_path).head(10).to_parquet(train_path, index=False)
        with ExitStack() as stack:
            for p in _runtime_patches(root, MagicMock()):
                stack.enter_context(p)
            knn.train_pipeline()
        meta = json.loads((root / "model_artifacts" / "knn_meta.json").read_text(encoding="utf-8"))
        self.assertIn("n_neighbors + 1", meta["holdout_diagnostics"]["skipped_reason"])
        self.assertIsNone(meta["holdout_diagnostics"]["threshold_train_only"])
        self.assertEqual(meta["holdout_diagnostics"]["train_rows_used"], 10)
        self.assertEqual(meta["holdout_diagnostics"]["test_rows_scored"], 0)

    def _main(self, root: Path, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in _runtime_patches(root, MagicMock()):
                stack.enter_context(p)
            knn.main(**kwargs)

    def test_train_only_without_score_panel(self):
        """--train-only treina e persiste o artefato sem painel_score e sem gravar saidas nem contagens do score."""
        root = self._copy_root("train_only")
        (root / "input" / "processed" / "painel_score.parquet").unlink()
        for name in ("knn.joblib", "knn_meta.json", "../output/knn.parquet", "../output/knn.csv"):
            (root / "model_artifacts" / name).unlink()
        self._main(root, train_only=True)
        self.assertTrue((root / "model_artifacts" / "knn.joblib").exists())
        self.assertFalse((root / "output" / "knn.parquet").exists())
        meta = json.loads((root / "model_artifacts" / "knn_meta.json").read_text(encoding="utf-8"))
        for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
            self.assertNotIn(key, meta)
        self.assertNotIn("painel_score", json.dumps(meta))

    def test_train_only_then_score_only_matches_default(self):
        default_root = self._copy_root("default_run")
        split_root = self._copy_root("split_run")
        (split_root / "output" / "knn.parquet").unlink()
        self._main(default_root)
        self._main(split_root, train_only=True)
        self.assertFalse((split_root / "output" / "knn.parquet").exists())
        self._main(split_root, score_only=True)
        expected = pd.read_parquet(default_root / "output" / "knn.parquet")
        actual = pd.read_parquet(split_root / "output" / "knn.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual((split_root / "output" / "knn.csv").read_bytes(), (default_root / "output" / "knn.csv").read_bytes())


class TestKnnHoldoutSamplingKeepsFinalModel(unittest.TestCase):
    """kNN real (fixture pequena): a amostragem do painel_test no diagnostico nao altera modelo final, threshold nem score.

    Cap nao atingido -> diagnostico igual ao calculo anterior (painel_test inteiro pontuado pelo auxiliar).
    """

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="knn_hs_"))
        cls.root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        cls.runs = {
            "off": cls._train(patch("models._knn.HOLDOUT_DIAGNOSTICS", False)),
            "no_cap_hit": cls._train(),
            "cap_hit": cls._train(patch("models._knn.KNN_HOLDOUT_TEST_SAMPLE", 80)),
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @classmethod
    def _train(cls, *extra: Any) -> tuple[dict, dict, pd.DataFrame]:
        with ExitStack() as stack:
            for p in [*_runtime_patches(cls.root, MagicMock()), *extra]:
                stack.enter_context(p)
            knn.main()
        art = cls.root / "model_artifacts"
        payload = joblib.load(art / "knn.joblib")
        meta = json.loads((art / "knn_meta.json").read_text(encoding="utf-8"))
        return payload, meta, pd.read_parquet(cls.root / "output" / "knn.parquet")

    def test_final_payload_threshold_and_score_identical(self):
        ref_payload, ref_meta, ref_out = self.runs["off"]
        for name in ("no_cap_hit", "cap_hit"):
            payload, meta, out = self.runs[name]
            with self.subTest(run=name):
                self.assertEqual(payload["threshold_degree"], ref_payload["threshold_degree"])
                self.assertEqual(meta["threshold_degree"], ref_meta["threshold_degree"])
                self.assertEqual(payload["model"].threshold_, ref_payload["model"].threshold_)
                np.testing.assert_array_equal(payload["model"].decision_scores_, ref_payload["model"].decision_scores_)
                np.testing.assert_array_equal(payload["feature_scaler"].mean_, ref_payload["feature_scaler"].mean_)
                np.testing.assert_array_equal(payload["feature_scaler"].scale_, ref_payload["feature_scaler"].scale_)
                self.assertEqual(meta["training_rows_fit"], ref_meta["training_rows_fit"])
                self.assertGreater(len(out), 0)
                pd.testing.assert_frame_equal(out.reset_index(drop=True), ref_out.reset_index(drop=True))

    def test_holdout_without_cap_hit_matches_full_panel_diagnostic(self):
        block = self.runs["no_cap_hit"][1]["holdout_diagnostics"]
        self.assertEqual((block["train_rows_used"], block["train_rows_total"]), (900, 900))
        self.assertEqual((block["test_rows_scored"], block["test_rows_total"]), (300, 300))
        # Calculo anterior a amostragem: auxiliar no painel_train (cap de ajuste) e painel_test inteiro pontuado.
        proc = self.root / "input" / "processed"
        # Contrato C1: o auxiliar usa os dicionarios IK ajustados so no painel_train.
        self.assertEqual(block["holdout_ik_dicts"], knn.HOLDOUT_IK_DICTS_TRAIN)
        acc = knn._load_embedding_dictionary(self.root / "model_artifacts" / "dict_account_ik_train.json", "no_conta_5d")
        unit = knn._load_embedding_dictionary(self.root / "model_artifacts" / "dict_unit_ik_train.json", "area_depto")
        train_df = knn._prepare_reference_keys(knn._read_panel(proc / "painel_train.parquet"))
        test_df = knn._prepare_reference_keys(knn._read_panel(proc / "painel_test.parquet"))
        scaler = knn._fit_feature_scaler(train_df)
        X_aux, _, _ = knn._prepare_model_matrix(train_df, acc, unit, scaler)
        aux = knn._fit_knn(X_aux)
        scored = knn._predict_knn(model=aux, score_df=test_df, account_dict=acc, unit_dict=unit, feature_scaler=scaler, threshold_train_model=float(aux.threshold_))
        degrees = scored["atipico_degree"].to_numpy(dtype=np.float64)
        self.assertEqual(block["threshold_train_only"], float(aux.threshold_))
        self.assertEqual(block["threshold_test_calibrated"], float(np.quantile(degrees, 1.0 - float(knn.KNN_CONTAMINATION))))
        self.assertEqual(block["anomaly_rate_test"], float((degrees > float(aux.threshold_)).mean()))
        self.assertEqual(block["n_test"], 300)

    def test_holdout_with_cap_hit_records_sample_sizes(self):
        meta = self.runs["cap_hit"][1]
        block = meta["holdout_diagnostics"]
        self.assertIsNone(block["skipped_reason"])
        self.assertEqual((block["train_rows_used"], block["train_rows_total"]), (900, 900))
        self.assertEqual((block["test_rows_scored"], block["test_rows_total"]), (80, 300))
        self.assertEqual(block["n_test"], 80)
        self.assertEqual(block["sampling_seed"], int(knn.KNN_RANDOM_STATE))
        self.assertEqual(meta["threshold_test_calibrated"], block["threshold_test_calibrated"])


class TestKnnRecalibrate(unittest.TestCase):
    """--recalibrate: threshold recalculado com a contamination do config, sem retreino nem paineis (contrato RECALIBRATE)."""

    C_NEW = 0.05

    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="knn_recal_"))
        cls.base_root = build_runtime_root(cls._tmp / "base", n_train=900, n_test=300, n_score=200)
        cls._main(cls.base_root, train_only=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @classmethod
    def _main(cls, root: Path, *extra: Any, **kwargs: Any) -> None:
        with ExitStack() as stack:
            for p in [*_runtime_patches(root, MagicMock()), *extra]:
                stack.enter_context(p)
            knn.main(**kwargs)

    def _copy_root(self, name: str) -> Path:
        root = self._tmp / name
        shutil.copytree(self.base_root, root)
        return root

    @staticmethod
    def _artifacts(root: Path) -> tuple[dict, dict]:
        art = root / "model_artifacts"
        return joblib.load(art / "knn.joblib"), json.loads((art / "knn_meta.json").read_text(encoding="utf-8"))

    def test_payload_has_recalibration_and_same_contamination_reproduces_threshold(self):
        payload, meta = self._artifacts(self.base_root)
        recal = payload["recalibration"]
        self.assertEqual((recal["schema_version"], payload["recalibration_schema_version"], meta["recalibration_schema_version"]), (1, 1, 1))
        self.assertEqual(recal["degree_orientation"], "maior = mais atipico")
        self.assertEqual(recal["rule"], knn.RECALIBRATION_RULE)
        self.assertEqual(meta["contamination"], float(KNN_CONTAMINATION))
        reference = recal["reference"]["train_degree"]
        self.assertEqual(reference.size, meta["training_rows_fit"])
        self.assertEqual(reference.dtype, np.float64)
        np.testing.assert_array_equal(reference, payload["model"].decision_scores_)
        threshold = knn._threshold_from_reference(reference, float(KNN_CONTAMINATION))
        self.assertEqual(threshold, payload["threshold_degree"])
        self.assertEqual(threshold, payload["model"].threshold_)
        # formula do pyod 2.0.7 (BaseDetector._process_decision_scores)
        self.assertEqual(threshold, float(np.percentile(payload["model"].decision_scores_, 100 * (1 - float(KNN_CONTAMINATION)))))
        # Holdout: graus do auxiliar (amostras) reproduzem o bloco do meta com a mesma funcao do treino.
        holdout = recal["holdout"]
        self.assertEqual(holdout["aux_train_degree"].size, meta["holdout_diagnostics"]["train_rows_used"])
        self.assertEqual(holdout["test_degree"].size, meta["holdout_diagnostics"]["test_rows_scored"])
        recomputed = knn._holdout_from_degrees(holdout, float(KNN_CONTAMINATION))
        for key in knn.HOLDOUT_CONTAMINATION_KEYS:
            self.assertEqual(recomputed[key], meta["holdout_diagnostics"][key], key)

    def test_recalibrate_equals_training_from_scratch_and_score_only_output(self):
        recal_root = self._copy_root("recal")
        scratch_root = self._copy_root("scratch")
        new_c = patch("models._knn.KNN_CONTAMINATION", self.C_NEW)
        with patch("builtins.print") as print_mock:
            self._main(recal_root, new_c, recalibrate=True)
        self.assertTrue(any("Recalibrado" in str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self._main(scratch_root, patch("models._knn.KNN_CONTAMINATION", self.C_NEW), train_only=True)
        rp, rm = self._artifacts(recal_root)
        sp, sm = self._artifacts(scratch_root)
        self.assertEqual(rp["contamination"], self.C_NEW)
        self.assertEqual(rp["threshold_degree"], sp["threshold_degree"])
        self.assertEqual(rm["threshold_degree"], sm["threshold_degree"])
        self.assertEqual(rm["parameters"]["contamination"], sm["parameters"]["contamination"])
        self.assertEqual(rm["holdout_diagnostics"], sm["holdout_diagnostics"])
        self.assertNotEqual(rm["threshold_degree"], self._artifacts(self.base_root)[1]["threshold_degree"])
        self._assert_same_model(rp["model"], sp["model"], rm, sm)
        history = rm["recalibration_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["contamination_anterior"], float(KNN_CONTAMINATION))
        self.assertEqual(history[0]["contamination_nova"], self.C_NEW)
        self.assertEqual(history[0]["threshold_novo"], rm["threshold_degree"])
        self.assertEqual(rm["recalibrated_at"], history[0]["at"])
        # score-only apos recalibrar: mesma saida do treino do zero e sem aviso de contamination.
        with patch("builtins.print") as print_mock:
            self._main(recal_root, patch("models._knn.KNN_CONTAMINATION", self.C_NEW), score_only=True)
        self.assertFalse(any("AVISO" in str(c.args[0]) and "contamination" in str(c.args[0]) for c in print_mock.call_args_list if c.args))
        self._main(scratch_root, patch("models._knn.KNN_CONTAMINATION", self.C_NEW), score_only=True)
        expected = pd.read_parquet(scratch_root / "output" / "knn.parquet")
        actual = pd.read_parquet(recal_root / "output" / "knn.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual((recal_root / "output" / "knn.csv").read_bytes(), (scratch_root / "output" / "knn.csv").read_bytes())
        self.assertFalse(list((recal_root / "model_artifacts").glob("*.tmp")))

    def _assert_same_model(self, recal_model, scratch_model, recal_meta, scratch_meta):
        self.assertEqual(recal_model.threshold_, scratch_model.threshold_)
        self.assertEqual(recal_model.contamination, scratch_model.contamination)
        np.testing.assert_array_equal(recal_model.labels_, scratch_model.labels_)
        for key in ["threshold_train_model", "anomaly_rate_train", "contamination", "threshold_test_calibrated", "n_test_calibrated", "anomaly_rate_test", "threshold_delta_abs", "threshold_delta_rel", "threshold_stability_warning"]:
            self.assertEqual(recal_meta[key], scratch_meta[key], key)

    def test_recalibrate_does_not_read_panels(self):
        root = self._copy_root("no_panels")
        for panel in (root / "input" / "processed").glob("*.parquet"):
            panel.unlink()
        out_before = {p.name: p.read_bytes() for p in (root / "output").glob("knn.*")}
        with (
            patch("models._knn._read_panel", side_effect=AssertionError("painel lido no --recalibrate")),
            patch("builtins.print"),
        ):
            self._main(root, patch("models._knn.KNN_CONTAMINATION", self.C_NEW), recalibrate=True)
        self.assertEqual(self._artifacts(root)[0]["contamination"], self.C_NEW)
        self.assertEqual({p.name: p.read_bytes() for p in (root / "output").glob("knn.*")}, out_before)

    def test_artifact_without_recalibration_raises(self):
        root = self._copy_root("legacy")
        model_path = root / "model_artifacts" / "knn.joblib"
        payload = joblib.load(model_path)
        del payload["recalibration"]
        joblib.dump(payload, model_path)
        with self.assertRaises(RuntimeError) as ctx, patch("sys.stderr"):
            self._main(root, patch("models._knn.KNN_CONTAMINATION", self.C_NEW), recalibrate=True)
        self.assertIn("recalibration", str(ctx.exception))
        self.assertIn("Reexecute o treino", str(ctx.exception))

    def test_noop_when_contamination_equal(self):
        root = self._copy_root("noop")
        art = root / "model_artifacts"
        before = {name: (art / name).read_bytes() for name in ("knn.joblib", "knn_meta.json")}
        with patch("builtins.print") as print_mock:
            self._main(root, recalibrate=True)
        self.assertEqual({name: (art / name).read_bytes() for name in ("knn.joblib", "knn_meta.json")}, before)
        self.assertTrue(any("nada a recalibrar" in str(c.args[0]) for c in print_mock.call_args_list if c.args))


def _heavy_tail_panel(n: int, seed: int, n_plant: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Painel sintetico: mont_mi_z ~ N(0,1) (regua robusta), 0.5% de cauda com |z| em [200, 5000] e, opcionalmente,
    n_plant desvios moderados plantados (|z| ~ U(4, 6), demais features tipicas)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    tail = rng.random(n) < 0.005
    z[tail] = rng.choice([-1.0, 1.0], int(tail.sum())) * np.exp(rng.uniform(np.log(200.0), np.log(5000.0), int(tail.sum())))
    planted = rng.choice(np.flatnonzero(~tail), n_plant, replace=False) if n_plant else np.array([], dtype=int)
    z[planted] = rng.choice([-1.0, 1.0], n_plant) * rng.uniform(4.0, 6.0, n_plant)
    df = pd.DataFrame(
        {
            "no_conta_5d": ["10000"] * n,
            "area_depto": ["ADM"] * n,
            "mont_mi": 100.0 + 10.0 * z,
            "mont_mi_z": z,
            "tipo_doc_hot": (rng.random(n) < 0.7).astype(float),
            "sin_data": np.sin(rng.uniform(0, 2 * np.pi, n)),
            "cos_data": np.cos(rng.uniform(0, 2 * np.pi, n)),
            "dias_ultimo": rng.exponential(30.0, n).round(),
            "e_primeiro": (rng.random(n) < 0.05).astype(float),
            "log1p_var_median_3m": rng.normal(0.0, 0.3, n),
        }
    )
    return df, planted


class TestKnnMontMiZPassthrough(unittest.TestCase):
    """mont_mi_z ja vem padronizado pela regua winsorizada do painel_train: fica fora da reescala (identidade)."""

    def test_scaler_identity_on_mont_mi_z_and_score_only_roundtrip(self):
        df, _ = _heavy_tail_panel(600, seed=5)
        df = knn._prepare_reference_keys(df)
        scaler = knn._fit_feature_scaler(df)
        z_idx = knn.SCALAR_FEATURES.index("mont_mi_z")
        self.assertEqual(knn.PASSTHROUGH_FEATURES, ["mont_mi_z"])
        self.assertEqual(int(scaler.n_features_in_), len(knn.SCALAR_FEATURES))
        self.assertEqual((float(scaler.mean_[z_idx]), float(scaler.scale_[z_idx]), float(scaler.var_[z_idx])), (0.0, 1.0, 1.0))
        dias_idx = knn.SCALAR_FEATURES.index("dias_ultimo")
        self.assertGreater(float(scaler.scale_[dias_idx]), 10.0)  # demais escalares continuam padronizadas
        acc, unit = TestKNN()._build_embedding_dicts()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "payload.joblib"
            joblib.dump({"feature_scaler": scaler, "scaled_feature_names": list(knn.SCALAR_FEATURES)}, path)
            payload = joblib.load(path)
        loaded = payload["feature_scaler"]
        self.assertEqual((float(loaded.mean_[z_idx]), float(loaded.scale_[z_idx])), (0.0, 1.0))
        X_module, _, _ = knn._prepare_model_matrix(df, acc, unit, loaded)
        raw, _, _ = knn._prepare_model_matrix(df, acc, unit, None)
        np.testing.assert_array_equal(X_module[:, z_idx], raw[:, z_idx])
        # analyze_contamination nao reaplica o scaler: le os graus de recalibration.reference do artefato.

    def test_passthrough_recovers_moderate_amount_deviations(self):
        """Evidencia (scratchpad passthrough/evidence_knn_lof.py): com cauda pesada (|z| em milhares) o desvio bruto
        de mont_mi_z (~140) comprime |z| ~ 4-6 para ~0.04 e os desvios moderados plantados somem do topo; com
        mont_mi_z em passthrough eles entram no topo (top-K, K = contamination * n_score)."""
        train, _ = _heavy_tail_panel(3000, seed=21)
        score, planted = _heavy_tail_panel(1500, seed=22, n_plant=20)
        train = knn._prepare_reference_keys(train)
        acc, unit = TestKNN()._build_embedding_dicts()
        k = int(np.ceil(float(knn.KNN_CONTAMINATION) * len(score)))
        hits = {}
        for label in ("antes", "depois"):
            scaler = knn.StandardScaler().fit(knn._scalar_matrix(train)) if label == "antes" else knn._fit_feature_scaler(train)
            X_fit, _, _ = knn._prepare_model_matrix(train, acc, unit, scaler)
            model = knn._fit_knn(X_fit)
            X_score, _, _ = knn._prepare_model_matrix(knn._prepare_reference_keys(score.copy()), acc, unit, scaler)
            degree = np.asarray(model.decision_function(X_score), dtype=np.float64)
            top = np.argsort(-degree, kind="stable")[:k]
            hits[label] = len(set(top.tolist()) & set(planted.tolist()))
        self.assertLessEqual(hits["antes"], 4, msg=hits)
        self.assertGreaterEqual(hits["depois"], 12, msg=hits)
        self.assertGreaterEqual(hits["depois"] - hits["antes"], 10, msg=hits)

def _write_ik_dict_r6(path: Path, dim: int, scale: float) -> None:
    c2v = {"OOV": [0.0] * dim, "AUTO": [0.0] * dim, "10000": [scale] * dim}
    path.write_text(json.dumps({"category_to_vector": c2v}), encoding="utf-8")


def _ik_dict_pair_r6(tmp: Path, suffix: str, scale: float) -> tuple[Path, Path]:
    acc = tmp / f"dict_account_ik{suffix}.json"
    unit = tmp / f"dict_unit_ik{suffix}.json"
    _write_ik_dict_r6(acc, 3, scale)
    _write_ik_dict_r6(unit, 2, scale)
    return acc, unit


class TestKnnRound6(unittest.TestCase):
    """Rodada 6: dicts IK so do painel_train (C1), busca por blocos e dedup no score, escrita atomica."""

    def test_holdout_uses_train_only_ik_dicts_when_present(self):
        """Contrato C1: o auxiliar do diagnostico usa dict_*_ik_train.json e o meta registra a origem."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            train_acc, train_unit = _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = knn._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = knn._load_embedding_dictionary(full_unit, "area_depto")
            with patch("models._knn.DICT_ACCOUNT_IK_TRAIN_PATH", train_acc), patch("models._knn.DICT_UNIT_IK_TRAIN_PATH", train_unit):
                h_acc, h_unit, info = knn._load_holdout_embedding_dictionaries(account, unit)
            self.assertEqual(info["holdout_ik_dicts"], knn.HOLDOUT_IK_DICTS_TRAIN)
            self.assertEqual(h_acc["category_to_vector"]["10000"], [2.0] * 3)
            self.assertEqual(h_unit["category_to_vector"]["10000"], [2.0] * 2)
            self.assertEqual(info["holdout_ik_dicts_sha256"], knn._embedding_hashes(h_acc, h_unit))
            self.assertNotEqual(info["holdout_ik_dicts_sha256"], knn._embedding_hashes(account, unit))

    def test_holdout_falls_back_to_full_ik_dicts_with_warning(self):
        """Sem os dicts so do painel_train: dicionarios completos e holdout_ik_dicts = 'train+test (otimista)'."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_acc, full_unit = _ik_dict_pair_r6(tmp, "", 1.0)
            _ik_dict_pair_r6(tmp, "_train", 2.0)
            account = knn._load_embedding_dictionary(full_acc, "no_conta_5d")
            unit = knn._load_embedding_dictionary(full_unit, "area_depto")
            # so um dos dois presente tambem cai no fallback
            with patch("models._knn.DICT_ACCOUNT_IK_TRAIN_PATH", tmp / "dict_account_ik_train.json"), patch("models._knn.DICT_UNIT_IK_TRAIN_PATH", tmp / "ausente.json"):
                h_acc, h_unit, info = knn._load_holdout_embedding_dictionaries(account, unit)
                message = knn._holdout_ik_fallback_message()
        self.assertIs(h_acc, account)
        self.assertIs(h_unit, unit)
        self.assertEqual(info["holdout_ik_dicts"], "train+test (otimista)")
        self.assertIn("ausente.json", message)
        self.assertNotIn("dict_account_ik_train.json", message)

    def test_persist_model_is_atomic(self):
        """Falha ao gravar o meta nao altera o artefato anterior nem deixa temporarios (tmp + os.replace, meta por ultimo)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path, meta_path = tmp / "knn.joblib", tmp / "knn_meta.json"
            model_path.write_bytes(b"payload antigo")
            meta_path.write_text("meta antigo", encoding="utf-8")
            replaced: list[str] = []
            real_replace = knn.os.replace
            with (
                patch("models._knn.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._knn.MODEL_PATH", model_path),
                patch("models._knn.MODEL_META_PATH", meta_path),
                patch("models._knn.json.dump", side_effect=OSError("disco cheio")),
            ):
                with self.assertRaises(OSError):
                    _persist_dummy(tmp)
            self.assertEqual(model_path.read_bytes(), b"payload antigo")
            self.assertEqual(meta_path.read_text(encoding="utf-8"), "meta antigo")
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), sorted([model_path.name, meta_path.name]))
            with (
                patch("models._knn.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._knn.MODEL_PATH", model_path),
                patch("models._knn.MODEL_META_PATH", meta_path),
                patch("models._knn.os.replace", side_effect=lambda a, b: (replaced.append(Path(b).name), real_replace(a, b))),
            ):
                _persist_dummy(tmp)
            self.assertEqual(replaced, [model_path.name, meta_path.name])
            joblib.load(model_path)
            json.loads(meta_path.read_text(encoding="utf-8"))

    def test_decision_function_dedup_and_block_search_bitwise_identical(self):
        """Itens 26/37: com ou sem busca por blocos, o score deduplicado e identico ao decision_function do pyod."""
        from test_neighbors_core import _embedding_frame

        Xtr, Xq = _embedding_frame(n_train=5000, n_query=3000, seed=4)
        with patch("models._knn.KNN_N_NEIGHBORS", 10):
            model = knn._fit_knn(Xtr)
        with knn._thread_limits():
            reference = np.asarray(model.decision_function(Xq), dtype=np.float64)
        calls: list[int] = []
        real_decision = model.decision_function

        def _spy(X):
            calls.append(len(X))
            return real_decision(X)

        with patch.object(model, "decision_function", side_effect=_spy), patch("models._knn.KNN_BLOCK_SEARCH", False):
            plain = knn._decision_function_batched(model, Xq)
        self.assertEqual(calls, [len(np.unique(Xq, axis=0))])
        np.testing.assert_array_equal(plain, reference)
        with patch.object(model, "decision_function", side_effect=AssertionError("busca por blocos nao usa o pyod")), patch("models._knn.KNN_BLOCK_SEARCH", True):
            block = knn._decision_function_batched(model, Xq)
        np.testing.assert_array_equal(block, reference)

    def test_meta_records_effective_algorithm(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            X = np.random.default_rng(5).normal(size=(200, 21)).astype(np.float32)
            with patch("models._knn.KNN_ALGORITHM", "auto"):
                model = knn._fit_knn(X)
            self.assertEqual(model.neigh_._fit_method, "brute")
            with (
                patch("models._knn.KNN_ALGORITHM", "auto"),
                patch("models._knn.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._knn.MODEL_PATH", tmp / "knn.joblib"),
                patch("models._knn.MODEL_META_PATH", tmp / "knn_meta.json"),
            ):
                knn._persist_model(
                    model=model,
                    feature_scaler=_dummy_scaler(),
                    feature_names=["f0"],
                    embedding_sizes={"no_conta_5d": 1, "area_depto": 1},
                    embedding_meta={"account_dim": 1, "unit_dim": 1, "account_categories": 1, "unit_categories": 1},
                    embedding_hashes={"dict_account_ik": "a", "dict_unit_ik": "b"},
                    training_meta={"training_rows_total": 200, "training_rows_fit": 200, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0},
                    threshold_train_model=float(model.threshold_),
                    anomaly_rate_train=0.0,
                    holdout_diagnostics=knn._holdout_diagnostics_block(enabled=False),
                )
            meta = json.loads((tmp / "knn_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["parameters"]["algorithm_effective"], "brute")
        self.assertNotIn("leaf_size", meta["parameters"])


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
