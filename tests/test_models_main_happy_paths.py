from __future__ import annotations

import inspect
import json
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Minimal pyod stubs to keep imports deterministic in isolated runs.
fake_pyod = types.ModuleType("pyod")
setattr(fake_pyod, "__version__", "2.0.7")
fake_pyod_models = types.ModuleType("pyod.models")
fake_pyod_models.__path__ = []
for _name, _cls in [
    ("copod", "COPOD"),
    ("ecod", "ECOD"),
    ("hbos", "HBOS"),
    ("abod", "ABOD"),
    ("gmm", "GMM"),
    ("knn", "KNN"),
    ("mcd", "MCD"),
]:
    m = types.ModuleType(f"pyod.models.{_name}")
    setattr(m, _cls, object)
    sys.modules.setdefault(f"pyod.models.{_name}", m)
sys.modules.setdefault("pyod", fake_pyod)
sys.modules.setdefault("pyod.models", fake_pyod_models)

fake_shap = types.ModuleType("shap")
setattr(fake_shap, "GradientExplainer", object)
sys.modules.setdefault("shap", fake_shap)

from models import _autoencoder as ae
from models import _benford as ben
from models import _benfordregression as breg
from models import _copod as copod
from models import _ecod as ecod
from models import _eif as eif
from models import _fastabod as fabod
from models import _gmm as gmm
from models import _hbos as hbos
from models import _isoforest as isofor
from models import _kdeadaptive as kde
from models import _knn as knn
from models import _lof as lof
from models import _mcd as mcd
from models import _tcnautoencoder as tcn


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

    def set_postfix_str(self, text):
        _ = text


def _base_df(n: int = 4) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    binary = [(i % 2) for i in range(n)]
    return pd.DataFrame(
        {
            "id": [str(i + 1) for i in range(n)],
            "emp": ["E1"] * n,
            "no_doc": [f"D{i + 1}" for i in range(n)],
            "tipo_doc": ["AA"] * n,
            "no_conta": ["12345"] * n,
            "no_conta_5d": ["12345"] * n,
            "area_depto": ["ADM"] * n,
            "data_lancto": dates,
            "mont_mi": np.linspace(10.0, 10.0 + n - 1, n),
            "mont_mi_w": np.linspace(10.0, 10.0 + n - 1, n),
            "mont_mi_z": np.linspace(0.1, 0.1 * n, n),
            "mont_mi_wz": np.linspace(0.1, 0.1 * n, n),
            "tipo_doc_hot": binary,
            "sin_data": np.linspace(0.1, 0.4, n),
            "cos_data": np.linspace(0.9, 0.6, n),
            "dias_ultimo": np.linspace(1.0, float(n), n),
            "e_primeiro": binary,
            "log1p_var_median_3m": np.linspace(0.01, 0.04, n),
            "sign": ["positive"] * n,
        }
    )


def _split_train_score(mod) -> bool:
    """Modulo ja no contrato treino/score apartados: main(train_only=...) e _load_panels -> (train, test)."""
    return "train_only" in inspect.signature(mod.main).parameters


def _result_df(n: int = 3) -> pd.DataFrame:
    df = _base_df(n).copy()
    df["atipico"] = [1] * n
    df["atipico_degree"] = np.linspace(1.0, 2.0, n)
    df["is_fallback"] = [False] * n
    df["is_new_account"] = [False] * n
    df["score_raw"] = np.linspace(0.9, 1.1, n)
    return df


class TestModelsMainHappyPaths(unittest.TestCase):
    def test_benford_main_happy_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = tmp / "ledger.parquet"
            out_csv = tmp / "benford.csv"
            out_parquet = tmp / "benford.parquet"
            out_json = tmp / "benford.json"
            _base_df(6).to_parquet(raw, index=False)
            with (
                patch("models._benford.RAW_LEDGER_PATH", raw),
                patch("models._benford.BENFORD_OUTPUT_CSV_PATH", out_csv),
                patch("models._benford.BENFORD_OUTPUT_PARQUET_PATH", out_parquet),
                patch("models._benford.BENFORD_RESULT_JSON_PATH", out_json),
                patch("models._benford.START_TRAIN", "2026-01-01"),
                patch("models._benford.END_SCORE", "2026-12-31"),
                patch("models._benford.tqdm", _DummyTqdm),
            ):
                ben.main()
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_parquet.exists())
            self.assertTrue(out_json.exists())

    def test_benfordregression_main_happy_path(self):
        train = _base_df(4)
        test = _base_df(3)
        score = _base_df(3)
        ds_train = {
            "X_df": pd.DataFrame([{k: 0.1 for k in breg.BASE_FEATURE_NAMES}]),
            "keys_df": pd.DataFrame([{"no_conta_5d": "12345", "area_depto": "ADM", "ano_mes": "2026-01", "no_conta_1d": "1", "total_validos": 1}]),
            "y_1d": np.full((1, 9), 1 / 9, dtype=np.float64),
            "y_2d": np.full((1, 10), 1 / 10, dtype=np.float64),
        }
        ds_score = {
            "X_df": pd.DataFrame([{k: 0.1 for k in breg.BASE_FEATURE_NAMES}]),
            "keys_df": pd.DataFrame([{"no_conta_5d": "12345", "area_depto": "ADM", "ano_mes": "score_full", "no_conta_1d": "1", "total_validos": 1}]),
            "y_1d": np.full((1, 9), 1 / 9, dtype=np.float64),
            "y_2d": np.full((1, 10), 1 / 10, dtype=np.float64),
        }
        score_groups_df = pd.DataFrame(
            [
                {
                    "no_conta_5d": "12345",
                    "area_depto": "ADM",
                    "ano_mes": "2026-01",
                    "total_validos": 40,
                    "atipico": 1,
                    "atipico_degree": 1.5,
                    "mad_1d": 0.1,
                    "mad_2d": 0.1,
                    "mad_1d_norm": 1.1,
                    "mad_2d_norm": 1.1,
                    "is_fallback": False,
                    "is_new_account": False,
                    "avg": 1.0,
                    "median": 1.0,
                }
            ]
        )
        patchers = [
            patch("models._benfordregression.tqdm", _DummyTqdm),
            patch("models._benfordregression._load_panels", return_value=(train, test)),
            patch("models._benfordregression._validate_required_columns"),
            patch("models._benfordregression._prepare_reference_keys", side_effect=lambda x: x),
            patch("models._benfordregression._build_label_encoders", return_value=({"ADM": 0}, {"1": 0})),
            patch("models._benfordregression._build_periods_history_map", return_value={}),
            patch("models._benfordregression._build_regression_dataset", side_effect=[ds_train, ds_train, ds_train, ds_score]),
            patch("models._benfordregression._build_fallback_dict", return_value={"account_dept": {}, "account_1d": {}, "global": {"1d": breg.BENFORD_UNIVERSAL_1D.tolist(), "2d": breg.BENFORD_UNIVERSAL_2D.tolist()}}),
            patch("models._benfordregression._train_and_select", return_value=(None, "fallback_mean", -1.0, -1.0)),
            patch("models._benfordregression._compute_residual_mad", return_value=np.array([0.1], dtype=np.float64)),
            patch("models._benfordregression._quantile_threshold", return_value=0.1),
            patch("models._benfordregression._score_groups", return_value=score_groups_df),
            patch("models._benfordregression._load_iqr_dictionary", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch(
                "models._benfordregression._enrich_with_reference_stats",
                side_effect=lambda df, *args, **kwargs: df.assign(avg=1.0, median=1.0),
            ),
            patch("models._benfordregression._compute_degree_stats", return_value={"count": 1.0, "p95": 1.0, "p99": 1.0}),
            patch("models._benfordregression._persist_model"),
            patch("models._benfordregression._save_outputs"),
            patch("models._benfordregression.score_pipeline"),
        ]
        with ExitStack() as stack:
            for p in patchers:
                stack.enter_context(p)
            breg.main()

    def test_tabular_models_main_happy_path(self):
        train, test, score = _base_df(4), _base_df(3), _base_df(3)
        result = _result_df(3)

        copod_model = types.SimpleNamespace(threshold_=0.5, n_jobs=-1, decision_scores_=np.array([0.1]))

        det = types.SimpleNamespace(
            converged_=True,
            bic=lambda _x: 1.0,
            aic=lambda _x: 1.0,
        )
        gmm_model = types.SimpleNamespace(
            threshold_=0.5,
            decision_scores_=np.array([0.1]),
            weights_=np.array([1.0]),
            n_iter_=1,
            lower_bound_=-1.0,
            detector_=det,
        )

        simple_model = types.SimpleNamespace(
            threshold_=0.5,
            decision_scores_=np.array([0.1]),
            location_=np.zeros((7,)),
            covariance_=np.eye(7),
        )

        modules = [
            (copod, {"_fit_copod": copod_model, "_score_copod": (result, 0.5), "_score_holdout_test": np.array([0.1, 0.2, 0.3])}),
            (ecod, {"_fit_ecod": simple_model, "_predict_ecod": (result, 0.5), "_score_holdout_test": np.array([0.1, 0.2, 0.3])}),
            (eif, {"_predict_eif": result}),
            (hbos, {"_fit_hbos": (simple_model, "auto", "2.0.7"), "_predict_hbos": (result, 0.5), "_score_holdout_test": np.array([0.1, 0.2, 0.3])}),
            (fabod, {"_fit_fabod": simple_model, "_predict_fabod": result, "_holdout_test_scores": np.array([0.1, 0.2, 0.3])}),
            (gmm, {"_fit_gmm": (gmm_model, {"n_components_selected": 1, "candidates": [1], "bic_by_k": {"1": 1.0}, "aic_by_k": {"1": 1.0}, "converged_by_k": {"1": True}}), "_predict_gmm": result, "_holdout_test_scores": np.array([0.1, 0.2, 0.3])}),
            (mcd, {"_fit_mcd": simple_model, "_predict_mcd": result, "_holdout_test_scores": np.array([0.1, 0.2, 0.3])}),
            (knn, {"_fit_knn": simple_model, "_predict_knn": result}),
            (lof, {"_fit_lof": types.SimpleNamespace(offset_=np.float32(-0.5), negative_outlier_factor_=np.array([-0.1], dtype=np.float32)), "_predict_lof": (result, 0.5)}),
            (isofor, {"_fit_isolation_forest": (simple_model, 1, np.array([0.1, 0.2, 0.3])), "_predict_isolation_forest": (result, 0.5)}),
        ]

        for mod, cfg in modules:
            with self.subTest(module=mod.__name__):
                patches = [
                    patch.object(mod, "tqdm", _DummyTqdm),
                    patch.object(mod, "_load_panels", return_value=(train, test) if _split_train_score(mod) else (train, test, score)),
                    # treino e score apartados: o score (painel_score + artefato) e coberto nos testes de cada modelo
                    patch.object(mod, "score_pipeline"),
                    patch.object(mod, "_validate_required_columns"),
                    patch.object(mod, "_prepare_reference_keys", side_effect=lambda x: x),
                    patch.object(mod, "_collect_training_metadata", return_value={"training_rows_total": len(train), "global_avg": 1.0, "global_median": 1.0}),
                    patch.object(mod, "_downsample_training_frame", side_effect=lambda x: x),
                    patch.object(mod, "_compute_degree_stats", return_value={"count": 1.0, "p50": 1.0, "p90": 1.0, "p95": 1.0, "p99": 1.0, "max": 1.0}),
                    patch.object(mod, "_load_iqr_dictionary", return_value=(pd.DataFrame(), pd.DataFrame())),
                    patch.object(mod, "_enrich_with_reference_stats", side_effect=lambda df, *args, **kwargs: df),
                    patch.object(mod, "_persist_model"),
                    patch.object(mod, "_save_outputs"),
                ]
                if hasattr(mod, "_prepare_scalar_matrix"):
                    patches.append(patch.object(mod, "_prepare_scalar_matrix", return_value=(np.ones((3, 4), dtype=np.float32), ["f1", "f2", "f3", "f4"])))
                if hasattr(mod, "_select_active_features"):
                    patches.append(
                        patch.object(
                            mod,
                            "_select_active_features",
                            return_value=(np.ones((3, 2), dtype=np.float32), ["f1", "f2"], [], [True, True], {"f1": 1.0, "f2": 1.0}),
                        )
                    )
                if hasattr(mod, "_prepare_model_matrix"):
                    patches.append(patch.object(mod, "_prepare_model_matrix", return_value=(np.ones((3, 4), dtype=np.float32), ["f1", "f2", "f3", "f4"], {"a": 2, "b": 2})))
                if hasattr(mod, "_load_embedding_dictionary"):
                    patches.append(patch.object(mod, "_load_embedding_dictionary", return_value={"embedding_dim": 2, "total_categories": 3, "category_to_vector": {"OOV": [0.0, 0.0], "AUTO": [0.0, 0.0], "12345": [0.1, 0.1], "ADM": [0.2, 0.2]}, "sha256": "0" * 64}))
                if hasattr(mod, "_load_holdout_embedding_dictionaries"):
                    # lof/knn/eif/isoforest (contrato C1): dicts IK so do painel_train ausentes -> dicionarios completos
                    patches.append(patch.object(mod, "DICT_ACCOUNT_IK_TRAIN_PATH", Path("/nonexistent/dict_account_ik_train.json")))
                    patches.append(patch.object(mod, "DICT_UNIT_IK_TRAIN_PATH", Path("/nonexistent/dict_unit_ik_train.json")))
                if hasattr(mod, "_calibrate_threshold_test"):
                    if mod.__name__.endswith("_hbos"):
                        patches.append(patch.object(mod, "_calibrate_threshold_test", return_value=0.4))
                    elif mod.__name__.endswith("_copod"):
                        patches.append(patch.object(mod, "_calibrate_threshold_test", return_value=0.4))
                    elif mod.__name__.endswith("_lof"):
                        patches.append(patch.object(mod, "_fit_log1p_robust_scaler", return_value=(object(), {"center": 0.0, "scale": 1.0})))
                    elif mod.__name__.endswith("_knn"):
                        patches.append(patch.object(mod, "_calibrate_threshold_test", return_value=(0.4, 3)))
                    else:
                        patches.append(patch.object(mod, "_calibrate_threshold_test", return_value=(0.4, 3, 0.1)))
                if mod is eif:
                    eif_model = types.SimpleNamespace(
                        max_samples_resolved=8,
                        fit=lambda *_args, **_kwargs: None,
                        decision_function=lambda X: np.zeros((len(X),), dtype=np.float32),
                    )
                    patches.append(patch.object(mod, "ExtendedIsolationForest", return_value=eif_model))
                if mod is kde:
                    continue

                # model-specific training/scoring hooks
                for name, value in cfg.items():
                    patches.append(patch.object(mod, name, return_value=value))

                if hasattr(mod, "OUTPUT_COLUMNS"):
                    patches.append(patch.object(mod, "OUTPUT_COLUMNS", ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "mont_mi", "mont_mi_z", "atipico", "atipico_degree"]))

                with ExitStack() as stack:
                    for p in patches:
                        stack.enter_context(p)
                    mod.main()

    def test_kdeadaptive_main_happy_path(self):
        train, test, score = _base_df(4), _base_df(3), _base_df(3)
        score_groups = pd.DataFrame(
            [
                {
                    "no_conta_5d": "12345",
                    "area_depto": "ADM",
                    "mes_lancto": "2026-01",
                    "atipico": 1,
                    "atipico_degree": 1.2,
                    "is_new_account": False,
                    "is_small_group": False,
                    "is_fallback": False,
                    "score_raw": 1.1,
                }
            ]
        )
        patchers = [
            patch("models._kdeadaptive.tqdm", _DummyTqdm),
            patch("models._kdeadaptive._load_panels", return_value=(train, test)),
            patch("models._kdeadaptive._validate_required_columns"),
            patch("models._kdeadaptive._prepare_reference_keys", side_effect=lambda x: x),
            patch(
                "models._kdeadaptive._train_kde_models",
                return_value=(
                    {},
                    {"dummy": 1},
                    {
                        "kde_models_trained": 0,
                        "train_groups_fallback": 0,
                        "n_train_distribution": {"p25": 1.0},
                    },
                ),
            ),
            patch("models._kdeadaptive._sampling_plan", return_value={}),
            patch("models._kdeadaptive._loo_unit_arrays", return_value={"score_raw": np.array([1.0]), "is_fallback": np.zeros(1, dtype=bool), "n_obs": np.array([40]), "n_rows_valid": np.array([40])}),
            patch("models._kdeadaptive._compute_holdout_calibration", return_value={"keys": [], "score_raw": np.empty(0), "is_fallback": np.empty(0, dtype=bool), "n_obs": np.empty(0, dtype=np.int64), "n_rows_valid": np.empty(0, dtype=np.int64), "holdout": kde._holdout_diagnostics_block(enabled=False)}),
            patch("models._kdeadaptive._report_problem"),
            patch("models._kdeadaptive._build_score_groups", return_value=score_groups),
            patch("models._kdeadaptive._load_iqr_dictionary", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch("models._kdeadaptive._build_global_reference_stats", return_value=(1.0, 1.0)),
            patch("models._kdeadaptive._enrich_with_reference_stats", side_effect=lambda df, *args, **kwargs: df),
            patch("models._kdeadaptive._compute_degree_stats", return_value={"count": 1.0, "p95": 1.0}),
            patch("models._kdeadaptive._persist_model"),
            patch("models._kdeadaptive._save_outputs"),
            patch("models._kdeadaptive.OUTPUT_COLUMNS", ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "mont_mi", "mont_mi_z", "atipico", "atipico_degree"]),
            patch("models._kdeadaptive.score_pipeline"),
        ]
        with ExitStack() as stack:
            for p in patchers:
                stack.enter_context(p)
            kde.main()

    def test_shared_helpers_for_remaining_models(self):
        modules = [breg, copod, ecod, eif, fabod, gmm, hbos, isofor, kde, knn, lof, mcd]

        valid_iqr_payload = {
            "rows": [
                {
                    "no_conta_5d": "12345",
                    "area_depto": "ADM",
                    "sign": "positive",
                    "avg": 10.0,
                    "median": 9.0,
                }
            ],
            "rows_no_conta_1d": [
                {
                    "no_conta_1d": "1",
                    "sign": "positive",
                    "avg": 11.0,
                    "median": 10.0,
                }
            ],
        }

        for mod in modules:
            with self.subTest(module=mod.__name__):
                df = _base_df(10).copy()
                prepared = mod._prepare_reference_keys(df)
                self.assertIn("no_conta_1d", prepared.columns)
                self.assertIn("sign", prepared.columns)

                without_base = df.drop(columns=["mont_mi", "mont_mi_w"])
                with self.assertRaises(KeyError):
                    mod._prepare_reference_keys(without_base)

                mod._validate_required_columns(df, "panel")

                with self.assertRaises(KeyError):
                    mod._validate_required_columns(df.drop(columns=["id"]), "panel")

                cap_attr = next((name for name in dir(mod) if name.endswith("_TRAINING_ROWS_CAP")), None)
                if cap_attr is not None:
                    with patch.object(mod, cap_attr, 5):
                        sampled = mod._downsample_training_frame(df)
                    self.assertLessEqual(len(sampled), 5)

                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    train_path = tmp / "train.parquet"
                    test_path = tmp / "test.parquet"
                    score_path = tmp / "score.parquet"
                    iqr_path = tmp / "dict_iqr.json"
                    emb_account = tmp / "dict_account_ik.json"
                    emb_unit = tmp / "dict_unit_ik.json"

                    df.to_parquet(train_path, index=False)
                    df.to_parquet(test_path, index=False)
                    df.to_parquet(score_path, index=False)
                    iqr_path.write_text(json.dumps(valid_iqr_payload), encoding="utf-8")
                    emb_account.write_text("{}", encoding="utf-8")
                    emb_unit.write_text("{}", encoding="utf-8")

                    patchers = [
                        patch.object(mod, "TRAIN_PATH", train_path),
                        patch.object(mod, "TEST_PATH", test_path),
                        patch.object(mod, "SCORE_PATH", score_path),
                        patch.object(mod, "DICT_IQR_PATH", iqr_path),
                    ]
                    if hasattr(mod, "DICT_ACCOUNT_IK_PATH"):
                        patchers.append(patch.object(mod, "DICT_ACCOUNT_IK_PATH", emb_account))
                    if hasattr(mod, "DICT_UNIT_IK_PATH"):
                        patchers.append(patch.object(mod, "DICT_UNIT_IK_PATH", emb_unit))

                    with ExitStack() as stack:
                        for p in patchers:
                            stack.enter_context(p)
                        panels = mod._load_panels()
                        # (train, test) nos modulos com treino apartado do score; (train, test, score) nos demais
                        self.assertEqual(len(panels), 2 if _split_train_score(mod) else 3)
                        for panel in panels:
                            self.assertEqual(len(panel), len(df))

                    pair_df, one_d_df = mod._load_iqr_dictionary(iqr_path)
                    self.assertEqual(len(pair_df), 1)
                    self.assertEqual(len(one_d_df), 1)

                    bad_iqr = tmp / "dict_iqr_bad.json"
                    bad_iqr.write_text(json.dumps({"rows": [{"no_conta_5d": "12345"}], "rows_no_conta_1d": [{"no_conta_1d": "1"}]}), encoding="utf-8")
                    with self.assertRaises(KeyError):
                        mod._load_iqr_dictionary(bad_iqr)

    def test_autoencoder_main_happy_path(self):
        train, test, score = _base_df(4), _base_df(3), _base_df(3)

        class _Model:
            def __init__(self):
                self.account_embedding = types.SimpleNamespace(weight=torch.zeros((2, 2), dtype=torch.float32))
                self.unit_embedding = types.SimpleNamespace(weight=torch.zeros((2, 2), dtype=torch.float32))

            def to(self, _device):
                return self

        patchers = [
            patch("models._autoencoder.tqdm", _DummyTqdm),
            patch("models._autoencoder._seed_everything"),
            patch("models._autoencoder._load_panels", return_value=(train, test)),
            patch("models._autoencoder._validate_required_columns"),
            patch("models._autoencoder._prepare_reference_keys", side_effect=lambda x: x),
            patch("models._autoencoder._build_vocabs_from_train", return_value=({"OOV": 0, "12345": 1}, {"OOV": 0, "AUTO": 1, "ADM": 2})),
            patch(
                "models._autoencoder._prepare_scalar_matrix",
                side_effect=[
                    (np.ones((4, 3), dtype=np.float32), ["f1", "f2", "f3"]),
                    (np.ones((3, 3), dtype=np.float32), ["f1", "f2", "f3"]),
                ],
            ),
            patch(
                "models._autoencoder._map_category_to_index",
                side_effect=lambda values, *args, **kwargs: np.zeros(len(values), dtype=np.int64),
            ),
            patch("models._autoencoder.Autoencoder", return_value=_Model()),
            patch("models._autoencoder._maybe_warm_start", return_value={"warm_start_used": False}),
            patch("models._autoencoder._train_autoencoder", return_value={"epochs_ran": 1, "best_epoch": 1, "best_val_loss": 0.1}),
            patch("models._autoencoder._compute_reconstruction_errors", side_effect=[np.array([0.1, 0.2], dtype=np.float32)]),
            patch("models._autoencoder._calibrate_threshold", return_value=0.5),
            patch("models._autoencoder._compute_degree_stats", return_value={"count": 1.0, "p50": 1.0, "p90": 1.0, "p95": 1.0, "p99": 1.0, "max": 1.0}),
            patch("models._autoencoder._load_iqr_dictionary", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch("models._autoencoder._build_global_reference_stats", return_value=(1.0, 1.0)),
            patch("models._autoencoder._enrich_with_reference_stats", side_effect=lambda df, *args, **kwargs: df),
            patch("models._autoencoder._compose_dense_numpy", return_value=np.ones((2, 3), dtype=np.float32)),
            patch("models._autoencoder._compute_shap_values_dense", return_value=np.ones((2, 3), dtype=np.float32)),
            patch("models._autoencoder._save_embedding_dict"),
            patch("models._autoencoder._persist_model"),
            patch("models._autoencoder._save_outputs"),
        ]
        with ExitStack() as stack:
            for p in patchers:
                stack.enter_context(p)
            # treino apartado do score: o treino nao le painel_score; o score e coberto em tests/test_autoencoder.py
            score_mock = stack.enter_context(patch("models._autoencoder.score_pipeline"))
            ae.main()
            score_mock.assert_called_once_with()

    def test_tcn_main_happy_path(self):
        train, test, score = _base_df(4), _base_df(3), _base_df(3)

        class _DummyDataset:
            def __init__(self, *args):
                _ = args
                self.count = 1

            def materialize_by_indices(self, idx):
                n = len(idx)
                return (
                    np.ones((n, 2, 2), dtype=np.float32),
                    np.zeros((n, 2), dtype=np.int64),
                    np.zeros((n, 2), dtype=np.int64),
                )

        class _Model:
            input_dim = 2

            def __init__(self):
                self.account_embedding = types.SimpleNamespace(weight=torch.zeros((2, 2), dtype=torch.float32))
                self.unit_embedding = types.SimpleNamespace(weight=torch.zeros((2, 2), dtype=torch.float32))

            def to(self, _device):
                return self

            def compose_input(self, scalar, account, unit):
                _ = account, unit
                return scalar

        spec = tcn.SlidingWindowSpec(
            sorted_row_idx=np.array([0, 1, 2], dtype=np.int64),
            endpoint_sorted_pos=np.array([1, 2], dtype=np.int64),
            endpoint_row_idx=np.array([1, 2], dtype=np.int64),
            sequence_length=2,
        )
        dref = tcn.DenseMatrixRef(Path("dummy.npy"), (4, 2), "float32")
        iref = tcn.IndexVectorRef(Path("dummy_idx.npy"), (4,), "int64")

        patchers = [
            patch("models._tcnautoencoder.tqdm", _DummyTqdm),
            patch("models._tcnautoencoder._configure_torch_threads", return_value={"num_threads": 1, "num_interop_threads": 1}),
            patch("models._tcnautoencoder._seed_everything"),
            patch("models._tcnautoencoder._prompt_checkpoint_resume", return_value=False),
            patch("models._tcnautoencoder._compute_data_fingerprint", return_value="fp_test"),
            patch("models._tcnautoencoder._load_panels", return_value=(train, test)),
            patch("models._tcnautoencoder._validate_required_columns"),
            patch("models._tcnautoencoder._prepare_reference_keys", side_effect=lambda x: x),
            patch("models._tcnautoencoder._build_vocabs_from_train", return_value=({"OOV": 0, "12345": 1}, {"OOV": 0, "AUTO": 1, "ADM": 2})),
            patch(
                "models._tcnautoencoder._prepare_scalar_matrix",
                side_effect=[
                    (np.ones((4, 2), dtype=np.float32), ["f1", "f2"]),
                    (np.ones((3, 2), dtype=np.float32), ["f1", "f2"]),
                ],
            ),
            patch("models._tcnautoencoder._map_category_to_index", return_value=np.array([0, 1, 0, 1], dtype=np.int64)),
            patch("models._tcnautoencoder._save_dense_matrix_to_npy", return_value=dref),
            patch("models._tcnautoencoder._save_index_vector_to_npy", return_value=iref),
            patch("models._tcnautoencoder._build_global_reference_stats", return_value=(1.0, 1.0)),
            patch("models._tcnautoencoder._build_sliding_windows", return_value=spec),
            patch("models._tcnautoencoder._save_preproc_cache"),
            patch("models._tcnautoencoder.SlidingWindowDataset", _DummyDataset),
            patch("models._tcnautoencoder.TcnAutoencoder", return_value=_Model()),
            patch("models._tcnautoencoder._train_model", return_value={"epochs_ran": 1, "best_epoch": 1, "best_val_loss": 0.1}),
            patch("models._tcnautoencoder._attach_context", side_effect=lambda context_df, period_df, seq: (period_df, 0)),
            patch("models._tcnautoencoder._compute_row_errors", side_effect=[np.array([0.1, 0.2, 0.3], dtype=np.float32)]),
            patch("models._tcnautoencoder._row_positions", return_value=np.array([0, 1, 1], dtype=np.int64)),
            patch(
                "models._tcnautoencoder._calibrate_position_thresholds",
                return_value=(np.full(tcn.TCN_AUTOENCODER_CONFIG.sequence_length, 0.5), np.zeros(tcn.TCN_AUTOENCODER_CONFIG.sequence_length, dtype=np.int64), ["posicao"] * tcn.TCN_AUTOENCODER_CONFIG.sequence_length),
            ),
            patch("models._tcnautoencoder._compute_degree_stats", return_value={"count": 1.0, "p50": 1.0, "p90": 1.0, "p95": 1.0, "p99": 1.0, "max": 1.0}),
            patch("models._tcnautoencoder._read_panel", return_value=score),
            patch("models._tcnautoencoder._load_iqr_dictionary", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch("models._tcnautoencoder._enrich_with_reference_stats", side_effect=lambda df, *args, **kwargs: df),
            patch("models._tcnautoencoder._compute_shap_values_temporal", return_value=(np.ones((1, 2), dtype=np.float32), np.array([0], dtype=np.int32), np.array([1.0], dtype=np.float32))),
            patch("models._tcnautoencoder._save_embedding_dict"),
            patch("models._tcnautoencoder._persist_model"),
            patch("models._tcnautoencoder._save_outputs"),
        ]
        with ExitStack() as stack:
            for p in patchers:
                stack.enter_context(p)
            # treino apartado do score: o treino nao le painel_score; o score e coberto em tests/test_tcn_autoencoder.py
            score_mock = stack.enter_context(patch("models._tcnautoencoder.score_pipeline"))
            tcn.main()
            score_mock.assert_called_once_with()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
