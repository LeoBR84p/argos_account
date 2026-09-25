import io
import json
import logging
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


class DummyECOD:
    """Modelo substituto (soma das features) para testar o fluxo do modulo sem depender do scorer real."""

    def __init__(self, contamination: float = 0.1, n_jobs: int = 1):
        self.contamination = contamination
        self.n_jobs = n_jobs
        self.threshold_ = 0.0
        self.decision_scores_ = np.array([], dtype=np.float32)

    def fit(self, X: np.ndarray) -> "DummyECOD":
        scores = np.asarray(X, dtype=np.float32).sum(axis=1)
        self.decision_scores_ = scores
        self.threshold_ = 0.0 if scores.size == 0 else float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32).sum(axis=1)


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import _ecod as ecod


def _legacy_downsample_training_frame(train_full: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Copia da implementacao anterior (com train_full.copy()) usada como referencia de igualdade."""
    if cap <= 0 or len(train_full) <= cap:
        return train_full
    if "data_lancto" not in train_full.columns or "no_conta_5d" not in train_full.columns:
        return train_full.sample(n=cap, random_state=seed).sort_index(kind="stable").reset_index(drop=True)
    work = train_full.copy()
    work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
    work["period_ym"] = work["data_lancto"].dt.to_period("M").astype(str)
    work["no_conta_1d"] = work["no_conta_5d"].astype(str).str[0]
    work["stratum"] = work["period_ym"].fillna("unknown") + "|" + work["no_conta_1d"].fillna("?")
    total_rows = len(work)
    if total_rows == 0:
        return work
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
        for idx in range(len(quota_arr)):
            if remainder <= 0:
                break
            if quota_arr[idx] < n_arr[idx]:
                quota_arr[idx] += 1
                remainder -= 1
        by_stratum["quota"] = quota_arr
    quota_map = dict(zip(by_stratum["stratum"].astype(str).tolist(), by_stratum["quota"].to_numpy(dtype=np.int64, copy=False).tolist()))
    parts = []
    for stratum, grp in work.groupby("stratum", sort=False):
        n_take = quota_map.get(str(stratum), 0)
        if n_take <= 0:
            continue
        if n_take >= len(grp):
            parts.append(grp)
        else:
            parts.append(grp.sample(n=n_take, random_state=seed))
    sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=seed)
    sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
    return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


def _legacy_format_brl_number(value) -> str:
    if pd.isna(value):
        return ""
    num = float(value)
    us = f"{num:,.2f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


def _synthetic_training_frame(n: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 400, size=n), unit="D")
    df = pd.DataFrame(
        {
            "no_conta_5d": rng.choice(["11001", "21002", "31003", "41004"], size=n),
            "data_lancto": dates,
            "mont_mi_z": rng.normal(size=n),
        }
    )
    df.loc[df.index[:5], "data_lancto"] = pd.NaT
    df["no_conta_5d"] = df["no_conta_5d"].astype(str)
    df["no_conta_1d"] = df["no_conta_5d"].str[0]
    return df


class TestEcod(unittest.TestCase):
    def test_prepare_scalar_matrix_requires_mont_mi_z(self):
        """Contrato de montante: SEM fallback para mont_mi_wz; mont_mi_z ausente -> KeyError; presente -> coluna 0."""
        df = pd.DataFrame(
            {
                "mont_mi_wz": [1.0, 2.0],
                "tipo_doc_hot": [0, 1],
                "sin_data": [0.0, 1.0],
                "cos_data": [1.0, 0.0],
                "dias_ultimo": [5, 6],
                "e_primeiro": [0, 1],
                "log1p_var_median_3m": [0.3, 0.4],
            }
        )
        with self.assertRaises(KeyError) as ctx:
            ecod._prepare_scalar_matrix(df)
        self.assertIn("mont_mi_z", str(ctx.exception))
        df["mont_mi_z"] = [3.0, 4.0]
        matrix, feature_names = ecod._prepare_scalar_matrix(df)
        self.assertEqual(matrix.shape, (2, len(feature_names)))
        self.assertAlmostEqual(float(matrix[0, 0]), 3.0, places=4)

    def test_prepare_scalar_matrix_applies_clip(self):
        """Verifica clipping de magnitude identico ao contrato dos demais modulos."""
        df = pd.DataFrame(
            {
                "mont_mi_z": [ecod.FEATURE_ABS_CLIP * 4.0],
                "tipo_doc_hot": [0.0],
                "sin_data": [0.0],
                "cos_data": [0.0],
                "dias_ultimo": [0.0],
                "e_primeiro": [0.0],
                "log1p_var_median_3m": [0.0],
            }
        )
        matrix, _ = ecod._prepare_scalar_matrix(df)
        self.assertAlmostEqual(float(matrix[0, 0]), float(ecod.FEATURE_ABS_CLIP), places=4)

    def test_select_active_features_excludes_zero_variance(self):
        """Verifica exclusao de colunas com variancia zero e persistencia do mask."""
        matrix = np.array(
            [
                [1.0, 0.0, 3.0],
                [2.0, 0.0, 5.0],
                [4.0, 0.0, 7.0],
            ],
            dtype=np.float32,
        )
        filtered, active, excluded, active_mask, variances = ecod._select_active_features(
            matrix,
            ["a", "b", "c"],
            variance_epsilon=1e-12,
        )
        self.assertEqual(filtered.shape, (3, 2))
        self.assertEqual(active, ["a", "c"])
        self.assertEqual(excluded, ["b"])
        self.assertEqual(active_mask, [True, False, True])
        self.assertAlmostEqual(variances["b"], 0.0, places=8)

    def test_predict_ecod_batches(self):
        """Verifica score em lotes com threshold derivado do modelo."""
        model = DummyECOD(contamination=0.25)
        model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
        score_df = pd.DataFrame(
            {
                "mont_mi_z": [0.0, 2.0, 8.0],
                "tipo_doc_hot": [0.0, 1.0, 1.0],
                "sin_data": [0.0, 0.0, 0.0],
                "cos_data": [0.0, 0.0, 0.0],
                "dias_ultimo": [0.0, 0.0, 0.0],
                "e_primeiro": [0.0, 0.0, 0.0],
                "log1p_var_median_3m": [0.0, 0.0, 0.0],
            }
        )
        with patch("models._ecod.ECOD_SCORE_BATCH_SIZE", 2):
            out, threshold = ecod._predict_ecod(model, score_df, ["mont_mi_z", "tipo_doc_hot"])
        self.assertAlmostEqual(threshold, model.threshold_, places=4)
        self.assertEqual(out["atipico"].tolist(), [0, 0, 1])

    def test_downsample_training_frame_stratified(self):
        """Verifica amostragem estratificada proporcional por periodo e no_conta_1d."""
        df = pd.DataFrame(
            {
                "data_lancto": ["2024-01-01"] * 8 + ["2024-02-01"] * 2,
                "no_conta_5d": ["10000"] * 8 + ["20000"] * 2,
            }
        )
        with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 5):
            sampled = ecod._downsample_training_frame(df)
        self.assertEqual(len(sampled), 5)
        strata = (
            pd.to_datetime(sampled["data_lancto"]).dt.to_period("M").astype(str)
            + "|"
            + sampled["no_conta_5d"].astype(str).str[0]
        )
        counts = strata.value_counts().to_dict()
        self.assertEqual(counts.get("2024-01|1", 0), 4)
        self.assertEqual(counts.get("2024-02|2", 0), 1)

    def test_compute_degree_stats(self):
        """Verifica estatisticas com filtragem de valores nao finitos e caso vazio."""
        stats = ecod._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["mean"], 1.5, places=4)
        empty = ecod._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)
        self.assertEqual(empty["max"], 0.0)

    def test_persist_model_records_active_mask(self):
        """Verifica persistencia do payload com active_mask e metadados coerentes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "ecod.joblib"
            meta_path = tmp / "ecod_meta.json"
            with patch("models._ecod.MODEL_ARTIFACTS_DIR", tmp), patch("models._ecod.MODEL_PATH", model_path), patch("models._ecod.MODEL_META_PATH", meta_path):
                ecod._persist_model(
                    model=DummyECOD(contamination=0.2),
                    feature_names=["a", "b"],
                    active_features=["a"],
                    excluded_features=["b"],
                    active_mask=[True, False],
                    feature_variances={"a": 1.0, "b": 0.0},
                    training_meta={
                        "training_rows_total": 10,
                        "training_period_start": "2024-01-01",
                        "training_period_end": "2024-01-31",
                        "global_avg": 5.0,
                        "global_median": 4.0,
                    },
                    threshold_degree=0.75,
                    holdout=ecod._build_holdout_diagnostics(enabled=False),
                    train_rows_after_downsampling=6,
                )
                payload = ecod.joblib.load(model_path)
                self.assertEqual(payload["active_mask"], [True, False])
                self.assertEqual(payload["excluded_features"], ["b"])
                self.assertNotIn("features_dropped_constant", payload)
                with open(meta_path, "r", encoding="utf-8-sig") as fp:
                    meta = json.load(fp)
                self.assertEqual(meta["active_mask"], [True, False])
                self.assertEqual(meta["excluded_features"], ["b"])
                self.assertNotIn("features_dropped_constant", meta)
                for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
                    self.assertNotIn(key, meta)
                self.assertEqual(meta["training_rows_fit"], 6)
                self.assertNotIn("train_rows_after_downsampling", meta)
                self.assertNotIn("threshold_degree", meta["parameters"])
                self.assertNotIn("fill_values", payload)
                self.assertEqual(meta["feature_fill_values"], {})


class TestEcodResolveFeatureSeries(unittest.TestCase):
	def test_no_fallback_to_mont_mi_wz(self):
		"""Contrato de montante: treino e score usam mont_mi_z; mont_mi_wz nao substitui a coluna ausente."""
		df = pd.DataFrame({"mont_mi_wz": [1.0, 2.0]})
		with self.assertRaises(KeyError):
			ecod._resolve_feature_series(df, "mont_mi_z")
		self.assertEqual(list(ecod._resolve_feature_series(df.assign(mont_mi_z=[5.0, 6.0]), "mont_mi_z")), [5.0, 6.0])

	def test_raises_when_column_missing(self):
		df = pd.DataFrame({"other_col": [1.0]})
		with self.assertRaises(KeyError):
			ecod._resolve_feature_series(df, "mont_mi_z")

	def test_uses_direct_column_for_other_features(self):
		df = pd.DataFrame({"tipo_doc_hot": [0.0, 1.0]})
		result = ecod._resolve_feature_series(df, "tipo_doc_hot")
		self.assertEqual(list(result), [0.0, 1.0])


class TestEcodDownsampleTrainingFrame(unittest.TestCase):
	def _base_df(self, n: int) -> pd.DataFrame:
		return pd.DataFrame({
			"no_conta_5d": [f"1000{i % 5}" for i in range(n)],
			"data_lancto": pd.date_range("2024-01-01", periods=n, freq="D"),
			"mont_mi_z": [float(i) for i in range(n)],
		})

	def test_no_downsample_when_under_cap(self):
		df = self._base_df(10)
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 100):
			result = ecod._downsample_training_frame(df)
		self.assertEqual(len(result), 10)

	def test_no_downsample_when_cap_is_zero(self):
		df = self._base_df(10)
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 0):
			result = ecod._downsample_training_frame(df)
		self.assertEqual(len(result), 10)

	def test_downsamples_to_cap(self):
		df = self._base_df(200)
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 50):
			result = ecod._downsample_training_frame(df)
		self.assertLessEqual(len(result), 55)  # may be slightly over due to rounding

	def test_fallback_when_date_columns_missing(self):
		df = pd.DataFrame({"mont_mi_z": range(200)})
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 50):
			result = ecod._downsample_training_frame(df)
		self.assertEqual(len(result), 50)


class TestEcodMainRaisesWhenMissing(unittest.TestCase):
	def test_raises_when_train_panel_missing(self):
		with patch("models._ecod.TRAIN_PATH", Path("/nonexistent/train.parquet")):
			with self.assertRaises(FileNotFoundError):
				ecod.main()

	def test_raises_when_test_panel_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			train = Path(tmpdir) / "train.parquet"
			pd.DataFrame({"id": ["1"]}).to_parquet(train)
			with patch("models._ecod.TRAIN_PATH", train), \
				patch("models._ecod.TEST_PATH", Path("/nonexistent/test.parquet")):
				with self.assertRaises(FileNotFoundError):
					ecod.main()

	def test_raises_when_score_panel_missing(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			train = Path(tmpdir) / "train.parquet"
			test = Path(tmpdir) / "test.parquet"
			pd.DataFrame({"id": ["1"]}).to_parquet(train)
			pd.DataFrame({"id": ["1"]}).to_parquet(test)
			with patch("models._ecod.TRAIN_PATH", train), \
				patch("models._ecod.TEST_PATH", test), \
				patch("models._ecod.SCORE_PATH", Path("/nonexistent/score.parquet")):
				with self.assertRaises(FileNotFoundError):
					ecod.main(score_only=True)


class TestEcodScoreOnly(unittest.TestCase):
	def _training_meta(self) -> dict:
		return {
			"training_rows_total": 10,
			"training_period_start": "2024-01-01",
			"training_period_end": "2024-01-31",
			"global_avg": 5.0,
			"global_median": 4.0,
		}

	def test_persist_model_writes_score_only_keys(self):
		"""Verifica chaves novas do score-only no payload e no meta e limpeza de atributos transitorios."""
		model = DummyECOD(contamination=0.2)
		model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path = tmp / "ecod.joblib"
			meta_path = tmp / "ecod_meta.json"
			with patch("models._ecod.MODEL_ARTIFACTS_DIR", tmp), patch("models._ecod.MODEL_PATH", model_path), patch("models._ecod.MODEL_META_PATH", meta_path):
				ecod._persist_model(
					model=model,
					feature_names=["a", "b"],
					active_features=["a"],
					excluded_features=["b"],
					active_mask=[True, False],
					feature_variances={"a": 1.0, "b": 0.0},
					training_meta=self._training_meta(),
					threshold_degree=float(model.threshold_),
					holdout=ecod._build_holdout_diagnostics(enabled=False),
					train_rows_after_downsampling=6,
				)
				payload = ecod.joblib.load(model_path)
				with open(meta_path, "r", encoding="utf-8-sig") as fp:
					meta = json.load(fp)
		for store in (payload, meta):
			self.assertEqual(store["score_only_schema_version"], ecod.SCORE_ONLY_SCHEMA_VERSION)
			self.assertAlmostEqual(float(store["global_avg"]), 5.0, places=6)
			self.assertAlmostEqual(float(store["global_median"]), 4.0, places=6)
			self.assertAlmostEqual(float(store["threshold_degree"]), float(model.threshold_), places=6)
		self.assertEqual(meta["training_period"], {"start": "2024-01-01", "end": "2024-01-31"})
		self.assertEqual(meta["implementation"], ecod.IMPLEMENTATION_NOTE)
		self.assertIsNone(meta["parameters"]["n_jobs"])
		self.assertEqual(ecod.SCORE_ONLY_SCHEMA_VERSION, 4)
		self.assertNotIn("reference_base_column", meta)
		self.assertIn("mont_mi_z", meta["amount_contract"])
		self.assertFalse(meta["holdout_diagnostics"]["enabled"])

	def test_score_pipeline_raises_without_schema_version(self):
		"""Verifica falha clara pedindo retreino quando o meta nao tem score_only_schema_version."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			model_path = tmp / "ecod.joblib"
			meta_path = tmp / "ecod_meta.json"
			dict_path = tmp / "dict_iqr.json"
			score_path = tmp / "painel_score.parquet"
			model_path.write_bytes(b"")
			dict_path.write_text("{}", encoding="utf-8")
			pd.DataFrame({"id": ["1"]}).to_parquet(score_path)
			meta_path.write_text(
				json.dumps({"model_type": "ECOD", "global_avg": 1.0, "global_median": 1.0, "threshold_degree": 0.5}),
				encoding="utf-8",
			)
			with patch("models._ecod.MODEL_PATH", model_path), patch("models._ecod.MODEL_META_PATH", meta_path), \
				patch("models._ecod.DICT_IQR_PATH", dict_path), patch("models._ecod.SCORE_PATH", score_path):
				with self.assertRaises(RuntimeError) as ctx:
					ecod.score_pipeline()
		self.assertIn("score_only_schema_version", str(ctx.exception))
		self.assertIn("python src/models/_ecod.py", str(ctx.exception))

	def test_main_dispatches_to_pipelines(self):
		"""main(): treino e depois score; score_only so score; train_only so treino; ambos juntos e erro."""
		calls: list[str] = []
		with patch("models._ecod.train_pipeline", side_effect=lambda: calls.append("train")), patch("models._ecod.score_pipeline", side_effect=lambda: calls.append("score")):
			ecod.main()
			self.assertEqual(calls, ["train", "score"])
			calls.clear()
			ecod.main(score_only=True)
			self.assertEqual(calls, ["score"])
			calls.clear()
			ecod.main(train_only=True)
			self.assertEqual(calls, ["train"])
			with self.assertRaises(ValueError):
				ecod.main(score_only=True, train_only=True)

	def test_train_only_does_not_read_score_panel(self):
		"""--train-only: treina sem painel_score (SCORE_PATH inexistente), nao grava saida e o meta nao guarda nada do score."""
		with tempfile.TemporaryDirectory() as tmpdir:
			fit_inputs, output, meta = _run_ecod_train_pipeline(Path(tmpdir), holdout_enabled=False, train_only=True)
			self.assertFalse((Path(tmpdir) / "out.parquet").exists())
		self.assertIsNone(output)
		self.assertEqual(len(fit_inputs), 1)
		self.assertNotIn("score", meta["input_files"])
		for key in ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies"):
			self.assertNotIn(key, meta)


class TestEcodFixes(unittest.TestCase):
	def test_downsample_matches_legacy_implementation(self):
		"""C5: amostragem sem copia devolve exatamente as mesmas linhas da implementacao anterior."""
		df = _synthetic_training_frame()
		for cap in (50, 137, 399):
			with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", cap), patch("models._ecod.ECOD_RANDOM_STATE", 67):
				new = ecod._downsample_training_frame(df)
			old = _legacy_downsample_training_frame(df, cap, 67)
			pd.testing.assert_frame_equal(new, old)
		self.assertNotIn("stratum", df.columns)

	def test_downsample_without_no_conta_1d_column(self):
		"""A versao antiga adicionava no_conta_1d ao resultado; a nova nao altera colunas."""
		df = _synthetic_training_frame().drop(columns=["no_conta_1d"])
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 80), patch("models._ecod.ECOD_RANDOM_STATE", 67):
			new = ecod._downsample_training_frame(df)
		old = _legacy_downsample_training_frame(df, 80, 67).drop(columns=["no_conta_1d"])
		pd.testing.assert_frame_equal(new, old)

	def test_format_brl_series_matches_legacy(self):
		"""C10: formatacao BRL vetorizada identica a antiga, incluindo NaN e negativos."""
		series = pd.Series([0.0, 1234.5, -1234567.891, np.nan, 0.005, 1e12, -0.5, None])
		expected = series.map(_legacy_format_brl_number).tolist()
		self.assertEqual(ecod._format_brl_series(series).tolist(), expected)

	def test_validate_required_columns_requires_used_features(self):
		"""C7: todas as features usadas sao obrigatorias; contrato de montante exige mont_mi e mont_mi_z (sem mont_mi_w/wz)."""
		base = {
			"id": ["1"], "emp": ["E"], "no_doc": ["D"], "tipo_doc": ["AA"], "no_conta_5d": ["11001"],
			"area_depto": ["ADM"], "data_lancto": ["2024-01-01"], "tipo_doc_hot": [0], "sin_data": [0.0],
			"cos_data": [1.0], "dias_ultimo": [1], "e_primeiro": [0], "log1p_var_median_3m": [0.1],
			"mont_mi_z": [0.1], "mont_mi": [10.0],
		}
		ecod._validate_required_columns(pd.DataFrame(base), "ok")
		with self.assertRaises(KeyError):
			ecod._validate_required_columns(pd.DataFrame({k: v for k, v in base.items() if k != "e_primeiro"}), "x")
		# sin_data/cos_data fora das features do ECOD: nao sao obrigatorias nem lidas
		ecod._validate_required_columns(pd.DataFrame({k: v for k, v in base.items() if k not in ("sin_data", "cos_data")}), "ok")
		self.assertNotIn("sin_data", ecod.LOAD_COLUMNS)
		self.assertNotIn("cos_data", ecod.LOAD_COLUMNS)
		for amount in ("mont_mi", "mont_mi_z"):
			legacy = {k: v for k, v in base.items() if k != amount}
			legacy["mont_mi_w" if amount == "mont_mi" else "mont_mi_wz"] = [1.0]
			with self.assertRaises(KeyError):
				ecod._validate_required_columns(pd.DataFrame(legacy), "x")
		self.assertNotIn("sign", ecod.LOAD_COLUMNS)
		self.assertNotIn("no_conta_1d", ecod.LOAD_COLUMNS)
		self.assertNotIn("mont_mi_w", ecod.LOAD_COLUMNS)
		self.assertNotIn("mont_mi_wz", ecod.LOAD_COLUMNS)

	def test_sign_from_raw_mont_mi_and_nan_without_sign(self):
		"""sign vem do mont_mi bruto; NaN fica sem sinal (nao vira 'negative')."""
		df = pd.DataFrame({"no_conta_5d": ["11001"] * 3, "area_depto": [" ADM ", None, ""], "mont_mi": [5.0, -2.0, np.nan]})
		out = ecod._prepare_reference_keys(df)
		self.assertEqual(out["sign"].tolist()[:2], ["positive", "negative"])
		self.assertTrue(pd.isna(out["sign"].iloc[2]))
		self.assertEqual(out["area_depto"].tolist(), ["ADM", "AUTO", "AUTO"])
		with self.assertRaises(KeyError):
			ecod._prepare_reference_keys(df.drop(columns=["mont_mi"]).assign(mont_mi_w=[1.0, 2.0, 3.0]))

	def test_predict_assigns_in_place_and_compares_in_float64(self):
		"""C3/C9: sem copia do painel; comparacao com threshold em float64."""
		model = DummyECOD(contamination=0.25)
		model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
		score_df = pd.DataFrame({"mont_mi_z": [0.0, 2.0, 8.0], "tipo_doc_hot": [0.0, 1.0, 1.0]})
		out, threshold = ecod._predict_ecod(model, score_df, ["mont_mi_z", "tipo_doc_hot"])
		self.assertIs(out, score_df)
		self.assertEqual(out["atipico_degree"].dtype, np.float32)
		self.assertEqual(out["atipico"].tolist(), [0, 0, 1])
		self.assertAlmostEqual(threshold, model.threshold_, places=6)

	def test_enrich_anomalies_filters_before_merge(self):
		"""C4: apenas linhas com atipico == 1 chegam aos merges."""
		result_df = pd.DataFrame(
			{
				"id": ["1", "2", "3"], "emp": ["E"] * 3, "no_doc": ["D"] * 3, "tipo_doc": ["AA"] * 3,
				"no_conta_5d": ["11001"] * 3, "area_depto": ["ADM"] * 3, "data_lancto": ["2024-01-01"] * 3,
				"mont_mi": [1.0, 2.0, 3.0], "mont_mi_z": [0.1, 0.2, 0.3], "no_conta_1d": ["1"] * 3,
				"sign": ["positive"] * 3, "atipico": [0, 1, 1], "atipico_degree": [0.1, 0.9, 1.5],
			}
		)
		seen: list[int] = []

		def _fake_enrich(df, *args, **kwargs):
			seen.append(len(df))
			return df.assign(avg=1.0, median=1.0)

		with patch("models._ecod._load_iqr_dictionary", return_value=(pd.DataFrame(), pd.DataFrame())), \
			patch("models._ecod._enrich_with_reference_stats", side_effect=_fake_enrich):
			out = ecod._enrich_anomalies(result_df, 1.0, 1.0)
		self.assertEqual(seen, [2])
		self.assertEqual(out["id"].tolist(), ["2", "3"])
		self.assertEqual(list(out.columns), ecod.OUTPUT_COLUMNS)

	def test_persist_model_rejects_non_finite_threshold(self):
		"""C12: threshold/estatisticas nao finitos nao vao para o meta."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			with patch("models._ecod.MODEL_ARTIFACTS_DIR", tmp), patch("models._ecod.MODEL_PATH", tmp / "m.joblib"), \
				patch("models._ecod.MODEL_META_PATH", tmp / "m.json"):
				with self.assertRaises(ValueError):
					ecod._persist_model(
						model=DummyECOD(), feature_names=["a"], active_features=["a"], excluded_features=[],
						active_mask=[True], feature_variances={"a": 1.0},
						training_meta={"training_rows_total": 1, "training_period_start": None, "training_period_end": None, "global_avg": 1.0, "global_median": 1.0},
						threshold_degree=float("nan"), holdout=ecod._build_holdout_diagnostics(enabled=False),
						train_rows_after_downsampling=1,
					)

	def test_fit_ecod_returns_ecdf_scorer(self):
		"""O fit usa EcdfOutlierScorer (ECDF do treino), nao o objeto pyod."""
		X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0], [10.0, 5.0]], dtype=np.float32)
		model = ecod._fit_ecod(X)
		self.assertEqual(type(model).__name__, "EcdfOutlierScorer")
		self.assertEqual(model.mode, "ecod")
		self.assertTrue(np.isfinite(model.threshold_))
		np.testing.assert_array_equal(model.decision_function(X), model.decision_scores_)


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


def _run_ecod_train_pipeline(tmp: Path, holdout_enabled: bool, train_only: bool = False) -> tuple[list[np.ndarray], pd.DataFrame | None, dict]:
	"""Executa o main() real (treino + score; so treino com train_only, sem painel_score) em diretorio temporario;
	devolve (matrizes recebidas pelo fit, saida ou None, meta)."""
	train_path, test_path, score_path = tmp / "train.parquet", tmp / "test.parquet", tmp / "score.parquet"
	iqr_path = tmp / "dict_iqr.json"
	_holdout_panel(_HOLDOUT_N_TRAIN, 1, "2024-01-01", 270).to_parquet(train_path, index=False)
	_holdout_panel(_HOLDOUT_N_TEST, 2, "2024-10-01", 90, z_shift=_HOLDOUT_TEST_SHIFT).to_parquet(test_path, index=False)
	score = _holdout_panel(60, 3, "2025-01-01", 90)
	score.loc[score.index[:5], "mont_mi_z"] = 500.0
	score.to_parquet(score_path, index=False)
	iqr_path.write_text(json.dumps(_HOLDOUT_IQR_PAYLOAD), encoding="utf-8")
	fit_inputs: list[np.ndarray] = []
	real_fit = ecod._fit_ecod

	def _spy_fit(X):
		fit_inputs.append(np.array(X, copy=True))
		return real_fit(X)

	null_logger = logging.getLogger("ecod_holdout_test")
	null_logger.addHandler(logging.NullHandler())
	null_logger.propagate = False
	patchers = [
		patch.object(ecod, "TRAIN_PATH", train_path),
		patch.object(ecod, "TEST_PATH", test_path),
		patch.object(ecod, "SCORE_PATH", tmp / "ausente.parquet" if train_only else score_path),
		patch.object(ecod, "DICT_IQR_PATH", iqr_path),
		patch.object(ecod, "MODEL_PATH", tmp / "model.joblib"),
		patch.object(ecod, "MODEL_META_PATH", tmp / "meta.json"),
		patch.object(ecod, "OUTPUT_CSV_PATH", tmp / "out.csv"),
		patch.object(ecod, "OUTPUT_PARQUET_PATH", tmp / "out.parquet"),
		patch.object(ecod, "MODEL_ARTIFACTS_DIR", tmp),
		patch.object(ecod, "OUTPUT_DIR", tmp),
		patch.object(ecod, "HOLDOUT_DIAGNOSTICS", holdout_enabled),
		patch.object(ecod, "get_general_logger", return_value=null_logger),
		patch.object(ecod, "get_drift_logger", return_value=null_logger),
		patch.object(ecod, "_fit_ecod", side_effect=_spy_fit),
	]
	with ExitStack() as stack:
		for p in patchers:
			stack.enter_context(p)
		stack.enter_context(redirect_stdout(io.StringIO()))
		ecod.main(train_only=train_only)
	output = None if train_only else pd.read_parquet(tmp / "out.parquet")
	meta = json.loads((tmp / "meta.json").read_text(encoding="utf-8"))
	return fit_inputs, output, meta


class TestEcodHoldoutDiagnostics(unittest.TestCase):
	def test_auxiliary_fit_uses_only_train_panel(self):
		"""HOLDOUT_DIAGNOSTICS=True: modelo final em train+test e auxiliar SO no painel_train (padrao COPOD/HBOS)."""
		with tempfile.TemporaryDirectory() as tmpdir:
			fit_inputs, _, meta = _run_ecod_train_pipeline(Path(tmpdir), holdout_enabled=True)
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
		self.assertEqual(holdout["holdout_months"], ecod.TEST_HOLDOUT_MONTHS)
		self.assertIsNotNone(holdout["threshold_train_only"])
		self.assertIsNotNone(holdout["threshold_test_calibrated"])
		# painel_test deslocado (deriva): taxa fora da amostra acima da contamination configurada
		self.assertGreater(float(holdout["anomaly_rate_test"]), float(holdout["contamination"]))
		self.assertAlmostEqual(
			float(holdout["threshold_delta_abs"]),
			abs(float(holdout["threshold_train_only"]) - float(holdout["threshold_test_calibrated"])),
			places=8,
		)
		self.assertEqual(holdout["stability_alert"], ecod.ECOD_THRESHOLD_STABILITY_ALERT)

	def test_disabled_skips_auxiliary_fit(self):
		"""HOLDOUT_DIAGNOSTICS=False: um unico ajuste e diagnosticos nulos no meta."""
		with tempfile.TemporaryDirectory() as tmpdir:
			fit_inputs, _, meta = _run_ecod_train_pipeline(Path(tmpdir), holdout_enabled=False)
		self.assertEqual(len(fit_inputs), 1)
		holdout = meta["holdout_diagnostics"]
		self.assertFalse(holdout["enabled"])
		for key in ["threshold_train_only", "threshold_test_calibrated", "anomaly_rate_test", "threshold_delta_abs",
					"threshold_delta_rel", "threshold_stability_warning"]:
			self.assertIsNone(holdout[key])

	def test_score_identical_with_or_without_diagnostics(self):
		"""O score (atipico e threshold de decisao) nao depende de HOLDOUT_DIAGNOSTICS."""
		with tempfile.TemporaryDirectory() as tmp_on, tempfile.TemporaryDirectory() as tmp_off:
			_, out_on, meta_on = _run_ecod_train_pipeline(Path(tmp_on), holdout_enabled=True)
			_, out_off, meta_off = _run_ecod_train_pipeline(Path(tmp_off), holdout_enabled=False)
		self.assertEqual(meta_on["threshold_degree"], meta_off["threshold_degree"])
		self.assertGreater(len(out_on), 0)
		pd.testing.assert_frame_equal(out_on, out_off)

	def test_score_holdout_test_quantile_and_rate(self):
		"""threshold calibrado = quantil (1 - contamination) dos graus do painel_test; taxa vs threshold do auxiliar."""
		model = DummyECOD(contamination=0.25)
		model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [5.0, 5.0]], dtype=np.float32))
		test_df = pd.DataFrame({"mont_mi_z": [0.0, 2.0, 8.0], "tipo_doc_hot": [0.0, 1.0, 1.0]})
		with patch("models._ecod.ECOD_CONTAMINATION", 0.25):
			degree = ecod._score_holdout_test(model, test_df, ["mont_mi_z", "tipo_doc_hot"])
			threshold, rate = ecod._summarize_holdout_test(degree, model.threshold_)
		degrees = np.array([0.0, 3.0, 9.0])
		np.testing.assert_allclose(degree, degrees)
		self.assertEqual(degree.dtype, np.float64)
		self.assertAlmostEqual(threshold, float(np.quantile(degrees, 0.75)), places=5)
		self.assertAlmostEqual(rate, float((degrees > model.threshold_).mean()), places=8)
		self.assertNotIn("atipico", test_df.columns)
		empty = ecod._score_holdout_test(model, test_df.iloc[0:0], ["mont_mi_z", "tipo_doc_hot"])
		self.assertEqual(empty.size, 0)
		self.assertEqual(ecod._summarize_holdout_test(empty, 1.0), (None, None))


class TestEcodDownsampleNaT(unittest.TestCase):
	def test_nat_rows_form_unknown_stratum_with_same_rows_as_legacy(self):
		"""Datas NaT formam o estrato 'unknown' (antes caiam em 'NaT' e o fillna era morto); linhas amostradas identicas."""
		df = _synthetic_training_frame()
		with patch("models._ecod.ECOD_TRAINING_ROWS_CAP", 137), patch("models._ecod.ECOD_RANDOM_STATE", 67):
			new = ecod._downsample_training_frame(df)
		pd.testing.assert_frame_equal(new, _legacy_downsample_training_frame(df, 137, 67))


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
	"""main(**mode) real com artefatos em tmp e ECOD_CONTAMINATION = contamination; devolve o stdout."""
	null_logger = logging.getLogger("ecod_recalibrate_test")
	null_logger.addHandler(logging.NullHandler())
	null_logger.propagate = False
	buffer = io.StringIO()
	with ExitStack() as stack:
		for target, value in [
			("TRAIN_PATH", tmp / "train.parquet"), ("TEST_PATH", tmp / "test.parquet"), ("SCORE_PATH", tmp / "score.parquet"),
			("DICT_IQR_PATH", tmp / "dict_iqr.json"), ("MODEL_PATH", tmp / "model.joblib"), ("MODEL_META_PATH", tmp / "meta.json"),
			("OUTPUT_CSV_PATH", tmp / "out.csv"), ("OUTPUT_PARQUET_PATH", tmp / "out.parquet"), ("MODEL_ARTIFACTS_DIR", tmp),
			("OUTPUT_DIR", tmp), ("HOLDOUT_DIAGNOSTICS", True), ("ECOD_CONTAMINATION", contamination),
		]:
			stack.enter_context(patch.object(ecod, target, value))
		stack.enter_context(patch.object(ecod, "get_general_logger", return_value=null_logger))
		stack.enter_context(patch.object(ecod, "get_drift_logger", return_value=null_logger))
		stack.enter_context(redirect_stdout(buffer))
		ecod.main(**mode)
	return buffer.getvalue()


def _recal_meta(tmp: Path) -> dict:
	return json.loads((tmp / "meta.json").read_text(encoding="utf-8"))


class TestEcodRecalibrate(unittest.TestCase):
	def test_training_persists_reference_that_reproduces_threshold(self):
		"""recalibration no payload: reference['train'] reproduz exatamente o threshold do treino (e o holdout)."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			payload = ecod.joblib.load(tmp / "model.joblib")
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
		self.assertEqual(ecod._threshold_from_reference(reference, _RECAL_C0), payload["threshold_degree"])
		self.assertEqual(payload["threshold_degree"], meta["threshold_degree"])
		self.assertEqual(payload["contamination"], _RECAL_C0)
		self.assertEqual(meta["contamination"], _RECAL_C0)
		self.assertEqual(recalibration["holdout"]["train"].shape[0], _HOLDOUT_N_TRAIN)
		self.assertEqual(recalibration["holdout"]["test"].shape[0], _HOLDOUT_N_TEST)
		with patch.object(ecod, "ECOD_CONTAMINATION", _RECAL_C0):
			rebuilt = ecod._recalibrate_holdout(recalibration["holdout"], meta["holdout_diagnostics"])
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
			self.assertIn("Recalibracao ECOD", printed)
			after = _recal_run(tmp_a, _RECAL_C1, score_only=True)
			self.assertNotIn("AVISO", after)
			out_a = pd.read_parquet(tmp_a / "out.parquet")
			payload_a, meta_a = ecod.joblib.load(tmp_a / "model.joblib"), _recal_meta(tmp_a)
			_recal_run(tmp_b, _RECAL_C1, train_only=True)
			_recal_run(tmp_b, _RECAL_C1, score_only=True)
			out_b = pd.read_parquet(tmp_b / "out.parquet")
			payload_b, meta_b = ecod.joblib.load(tmp_b / "model.joblib"), _recal_meta(tmp_b)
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
			with patch.object(ecod, "_read_panel", side_effect=AssertionError("painel lido no --recalibrate")):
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
			payload = ecod.joblib.load(tmp / "model.joblib")
			payload["recalibration"]["schema_version"] = 99
			ecod.joblib.dump(payload, tmp / "model.joblib")
			with self.assertRaises(RuntimeError) as ctx:
				_recal_run(tmp, _RECAL_C1, recalibrate=True)
			self.assertIn("Reexecute o treino", str(ctx.exception))
			payload.pop("recalibration")
			ecod.joblib.dump(payload, tmp / "model.joblib")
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
				ecod.main(**kwargs)


def _failing_json_dump(obj, fp, **kwargs):
	"""Simula queda no meio da escrita do meta: grava um pedaco do JSON e levanta."""
	fp.write('{"model_type": "X", "thre')
	raise OSError("simulado: processo interrompido durante a escrita do meta")


class TestEcodRound6(unittest.TestCase):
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
			with patch.object(ecod.json, "dump", side_effect=_failing_json_dump):
				with self.assertRaises(OSError):
					_recal_run(tmp, _RECAL_C1, train_only=True)
			self.assertEqual(self._artifact_bytes(tmp), before)
			with patch.object(ecod.joblib, "dump", side_effect=OSError("simulado: disco cheio no payload")):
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
			with patch.object(ecod, "_prepare_reference_keys", wraps=ecod._prepare_reference_keys) as spy:
				_recal_run(tmp, _RECAL_C0, train_only=True)
				self.assertEqual(spy.call_count, 0)
				_recal_run(tmp, _RECAL_C0, score_only=True)
				self.assertEqual(spy.call_count, 1)

	def test_score_rejects_active_feature_without_finite_values(self):
		"""painel_score com feature ativa toda NaN/texto: ValueError antes de pontuar (antes virava fill value calado)."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			score = pd.read_parquet(tmp / "score.parquet")
			for broken in (np.nan, "quebrado"):
				score.assign(mont_mi_z=broken).to_parquet(tmp / "score.parquet", index=False)
				with self.assertRaises(ValueError) as ctx:
					_recal_run(tmp, _RECAL_C0, score_only=True)
				self.assertIn("mont_mi_z", str(ctx.exception))
				self.assertFalse((tmp / "out.parquet").exists())

	def test_score_warns_on_constant_active_feature(self):
		"""Feature ativa constante no painel_score: pontua, com aviso + evento score_feature_constante."""
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			score = pd.read_parquet(tmp / "score.parquet")
			score.assign(mont_mi_z=1.5).to_parquet(tmp / "score.parquet", index=False)
			with patch.object(ecod, "log_execution_event") as log_mock:
				stdout = _recal_run(tmp, _RECAL_C0, score_only=True)
			self.assertIn("features constantes no painel_score", stdout)
			events = [json.loads(c.kwargs["result"]) for c in log_mock.call_args_list if "aviso - score_feature_constante" in str(c.kwargs.get("process_step"))]
			self.assertEqual(len(events), 1)
			self.assertEqual(events[0]["features"], ["mont_mi_z"])
			self.assertTrue((tmp / "out.parquet").exists())

	def test_dates_do_not_change_score(self):
		"""Item 1: sin_data/cos_data fora das features; mudar so a data codificada nao muda nenhum grau."""
		self.assertNotIn("sin_data", ecod.ECOD_FEATURE_COLUMNS)
		self.assertNotIn("cos_data", ecod.ECOD_FEATURE_COLUMNS)
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			_recal_write_inputs(tmp)
			_recal_run(tmp, _RECAL_C0, train_only=True)
			payload = ecod.joblib.load(tmp / "model.joblib")
			self.assertEqual(list(payload["feature_names"]), list(ecod.ECOD_FEATURE_COLUMNS))
			score = pd.read_parquet(tmp / "score.parquet")
			_recal_run(tmp, _RECAL_C0, score_only=True)
			out_a = pd.read_parquet(tmp / "out.parquet")
			score.assign(sin_data=-score["sin_data"], cos_data=0.999).to_parquet(tmp / "score.parquet", index=False)
			_recal_run(tmp, _RECAL_C0, score_only=True)
			out_b = pd.read_parquet(tmp / "out.parquet")
			self.assertGreater(len(out_a), 0)
			pd.testing.assert_frame_equal(out_a, out_b)


if __name__ == "__main__":
	__import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
