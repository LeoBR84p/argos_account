import sys
import unittest
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

sys.modules.setdefault("shap", MagicMock())
from models import _autoencoder as autoencoder
class _DummyAE:
    def __init__(self):
        self.loaded = False

    def load_state_dict(self, state_dict, strict=True):
        if state_dict == "bad":
            raise RuntimeError("bad state")
        self.loaded = True

    def eval(self):
        return self

    def __call__(self, scalar_x, account_idx, unit_idx):
        recon = scalar_x + 1.0
        target = scalar_x
        return recon, target


class TestAutoencoder(unittest.TestCase):
    def test_autoencoder_forward_paths(self):
        """Verifica formas de saida nos caminhos compose_input, forward e forward_dense."""
        model = autoencoder.Autoencoder(
            scalar_dim=3,
            account_vocab_size=4,
            unit_vocab_size=5,
            layer_dims=[6],
            bottleneck_dim=2,
            dropout_rate=0.0,
        )
        scalar = torch.ones((2, 3), dtype=torch.float32)
        account_idx = torch.tensor([0, 1], dtype=torch.long)
        unit_idx = torch.tensor([1, 2], dtype=torch.long)

        x_full = model.compose_input(scalar, account_idx, unit_idx)
        self.assertEqual(tuple(x_full.shape), (2, model.input_dim))

        recon, target = model(scalar, account_idx, unit_idx)
        self.assertEqual(tuple(recon.shape), (2, 3))
        self.assertEqual(tuple(target.shape), (2, 3))

        recon_dense = model.forward_dense(x_full)
        self.assertEqual(tuple(recon_dense.shape), (2, 3))

    def test_reconstruction_error_dense_model_forward(self):
        """Verifica saida do wrapper denso de erro de reconstrucao."""
        base_model = autoencoder.Autoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            layer_dims=[4],
            bottleneck_dim=2,
            dropout_rate=0.0,
        )
        dense_model = autoencoder.ReconstructionErrorDenseModel(base_model)
        x_full = torch.ones((3, base_model.input_dim), dtype=torch.float32)
        errors = dense_model(x_full)

        self.assertEqual(tuple(errors.shape), (3, 1))
        self.assertTrue(torch.isfinite(errors).all().item())

    def test_normalize_category(self):
        """Verifica mapeamento de categoria para tokens AUTO/OOV no autoencoder."""
        self.assertEqual(autoencoder._normalize_category(None, True), "AUTO")
        self.assertEqual(autoencoder._normalize_category(None, False), "OOV")
        self.assertEqual(autoencoder._normalize_category("", True), "AUTO")
        self.assertEqual(autoencoder._normalize_category(" AB ", False), "AB")

    def test_to_float32_feature(self):
        """Verifica limpeza de NaN e infinitos para vetor float32."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = autoencoder._to_float32_feature(s, fill_value=-2.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -2.0, -2.0, -2.0], dtype=np.float32), decimal=4)

    def test_prepare_scalar_matrix(self):
        """Verifica matriz escalar com shape esperado, clipping e tratamento de NaN."""
        df = pd.DataFrame(
            {
                "mont_mi_z": [np.nan, 1e9],
                "tipo_doc_hot": [1, 0],
                "sin_data": [0.1, 0.2],
                "cos_data": [0.3, 0.4],
                "dias_ultimo": [1, np.nan],
                "e_primeiro": [1, 0],
                "log1p_var_median_3m": [0.5, 0.6],
            }
        )
        m, names = autoencoder._prepare_scalar_matrix(df)
        self.assertEqual(m.shape, (2, 7))
        self.assertEqual(len(names), 7)
        self.assertTrue(np.isfinite(m).all())
        self.assertLessEqual(float(np.max(np.abs(m))), float(autoencoder.FEATURE_ABS_CLIP))

    def test_map_category_to_index(self):
        """Verifica mapeamento de token conhecido, ausente e AUTO para indices corretos."""
        vocab = {"OOV": 0, "AUTO": 1, "A": 2}
        s = pd.Series(["A", "X", None])
        out1 = autoencoder._map_category_to_index(s, vocab, fill_auto=False)
        out2 = autoencoder._map_category_to_index(s, vocab, fill_auto=True)
        assert_array_almost_equal(out1, np.array([2, 0, 0], dtype=np.int64), decimal=0)
        assert_array_almost_equal(out2, np.array([2, 0, 1], dtype=np.int64), decimal=0)

    def test_build_vocabs_from_train(self):
        """Verifica vocabulos com OOV no indice zero e token AUTO no vocab de unidade."""
        df = pd.DataFrame({"no_conta_5d": ["10000", "20000"], "area_depto": ["A", None]})
        av, uv = autoencoder._build_vocabs_from_train(df)
        self.assertEqual(av["OOV"], 0)
        self.assertEqual(uv["OOV"], 0)
        self.assertIn("AUTO", uv)
        self.assertIn("10000", av)

    def test_calibrate_threshold(self):
        """Verifica threshold por quantil e fallback infinito para vetor vazio."""
        vals = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        q = autoencoder._calibrate_threshold(vals, anomaly_significance_level=0.5)
        self.assertAlmostEqual(q, 1.5, places=4)
        self.assertEqual(autoencoder._calibrate_threshold(np.array([], dtype=np.float32), 0.005), float("inf"))

    def test_compute_degree_stats(self):
        """Verifica estatisticas de grau com filtro de nao finitos e vetor vazio."""
        stats = autoencoder._compute_degree_stats(np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64))
        self.assertAlmostEqual(stats["count"], 2.0, places=4)
        self.assertAlmostEqual(stats["p50"], 1.5, places=4)
        empty = autoencoder._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)

    def test_apply_noise_on_batch(self):
        """Verifica aplicacao de ruido com fraction zero e total preservando shape."""
        x = torch.zeros((4, 3), dtype=torch.float32)
        same = autoencoder._apply_noise_on_batch(x, fraction=0.0, noise_std=1.0)
        self.assertTrue(torch.equal(same, x))
        noisy = autoencoder._apply_noise_on_batch(x, fraction=1.0, noise_std=1.0)
        self.assertEqual(tuple(noisy.shape), (4, 3))
        self.assertFalse(torch.equal(noisy, x))

    def test_maybe_warm_start(self):
        """Verifica warm start desabilitado, valido e invalido com modo estrito."""
        model = _DummyAE()
        info = autoencoder._maybe_warm_start(cast(Any, model), Path("x.pt"), strict_warm_start=False, warm_start=False, device=torch.device("cpu"))
        self.assertFalse(info["warm_start_used"])

        with patch("pathlib.Path.exists", return_value=True), patch("models._autoencoder.torch.load", return_value={"state_dict": {"w": 1}}):
            info2 = autoencoder._maybe_warm_start(cast(Any, model), Path("x.pt"), strict_warm_start=False, warm_start=True, device=torch.device("cpu"))
        self.assertTrue(info2["warm_start_used"])

        bad_model = _DummyAE()
        with patch("pathlib.Path.exists", return_value=True), patch("models._autoencoder.torch.load", return_value={"state_dict": "bad"}):
            with self.assertRaises(RuntimeError):
                autoencoder._maybe_warm_start(cast(Any, bad_model), Path("x.pt"), strict_warm_start=True, warm_start=True, device=torch.device("cpu"))

    def test_compute_reconstruction_errors(self):
        """Verifica calculo de erro de reconstrucao com shape e dtype corretos."""
        model = _DummyAE()
        scalar = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        idx = np.array([0, 1], dtype=np.int64)
        out = autoencoder._compute_reconstruction_errors(cast(Any, model), scalar, idx, idx, batch_size=1, device=torch.device("cpu"), progress_desc="x")
        self.assertEqual(out.shape, (2,))
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0]), 1.0, places=4)

    def test_train_autoencoder_one_epoch(self):
        """Executa treino minimo para cobrir loop de treinamento e checkpoint."""

        class _IterTqdm:
            def __init__(self, iterable, *args, **kwargs):
                self._iterable = iterable
                _ = args, kwargs

            def __iter__(self):
                return iter(self._iterable)

            def set_postfix_str(self, text):
                _ = text

        def _tqdm_passthrough(iterable, *args, **kwargs):
            return _IterTqdm(iterable, *args, **kwargs)

        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG,
            epochs=1,
            batch_size=2,
            train_num_workers=0,
            batch_progress=False,
            log_epoch_metrics=False,
            early_stopping_patience=1,
            noise_fraction_train=0.0,
            noise_std=0.0,
        )
        model = autoencoder.Autoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            layer_dims=[4],
            bottleneck_dim=2,
            dropout_rate=0.0,
        )
        train_scalar = np.ones((6, 2), dtype=np.float32)
        val_scalar = np.ones((4, 2), dtype=np.float32)
        train_idx = np.zeros((6,), dtype=np.int64)
        val_idx = np.zeros((4,), dtype=np.int64)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "checkpoint.pt"
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", ckpt),
                patch("models._autoencoder.tqdm", _tqdm_passthrough),
                patch("models._autoencoder.log_execution_event"),
            ):
                history = autoencoder._train_autoencoder(
                    model,
                    train_scalar,
                    train_idx,
                    train_idx,
                    val_scalar,
                    val_idx,
                    val_idx,
                    cfg,
                    torch.device("cpu"),
                    logger=object(),
                )
        self.assertEqual(history["epochs_ran"], 1)
        self.assertGreaterEqual(history["best_epoch"], 1)

    def test_train_autoencoder_resumes_from_checkpoint(self):
        """Verifica retomada de treino quando checkpoint valido existe."""

        class _IterTqdm:
            def __init__(self, iterable, *args, **kwargs):
                self._iterable = iterable
                _ = args, kwargs

            def __iter__(self):
                return iter(self._iterable)

            def set_postfix_str(self, text):
                _ = text

        def _tqdm_passthrough(iterable, *args, **kwargs):
            return _IterTqdm(iterable, *args, **kwargs)

        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG,
            epochs=1,
            batch_size=2,
            train_num_workers=0,
            batch_progress=False,
            log_epoch_metrics=False,
            early_stopping_patience=1,
            noise_fraction_train=0.0,
            noise_std=0.0,
        )
        model = autoencoder.Autoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            layer_dims=[4],
            bottleneck_dim=2,
            dropout_rate=0.0,
        )
        train_scalar = np.ones((6, 2), dtype=np.float32)
        val_scalar = np.ones((4, 2), dtype=np.float32)
        train_idx = np.zeros((6,), dtype=np.int64)
        val_idx = np.zeros((4,), dtype=np.int64)

        optimizer = autoencoder.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = autoencoder.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg.scheduler_factor,
            patience=cfg.scheduler_patience,
        )
        checkpoint_payload = {
            "epoch": 0,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": 0.1,
            "best_epoch": 1,
            "patience_counter": 0,
            "history": [{"epoch": 1, "train_loss": 0.2, "val_loss": 0.1}],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "checkpoint.pt"
            ckpt.touch()
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", ckpt),
                patch("models._autoencoder.tqdm", _tqdm_passthrough),
                patch("models._autoencoder.torch.load", return_value=checkpoint_payload),
                patch("models._autoencoder.log_execution_event"),
            ):
                history = autoencoder._train_autoencoder(
                    model,
                    train_scalar,
                    train_idx,
                    train_idx,
                    val_scalar,
                    val_idx,
                    val_idx,
                    cfg,
                    torch.device("cpu"),
                    logger=object(),
                )
        self.assertGreaterEqual(history["epochs_ran"], 1)

    def test_train_autoencoder_invalid_checkpoint_falls_back(self):
        """Verifica fallback para treino do zero quando checkpoint esta invalido."""

        class _IterTqdm:
            def __init__(self, iterable, *args, **kwargs):
                self._iterable = iterable
                _ = args, kwargs

            def __iter__(self):
                return iter(self._iterable)

            def set_postfix_str(self, text):
                _ = text

        def _tqdm_passthrough(iterable, *args, **kwargs):
            return _IterTqdm(iterable, *args, **kwargs)

        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG,
            epochs=1,
            batch_size=2,
            train_num_workers=0,
            batch_progress=False,
            log_epoch_metrics=False,
            early_stopping_patience=1,
            noise_fraction_train=0.0,
            noise_std=0.0,
        )
        model = autoencoder.Autoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            layer_dims=[4],
            bottleneck_dim=2,
            dropout_rate=0.0,
        )
        train_scalar = np.ones((4, 2), dtype=np.float32)
        val_scalar = np.ones((2, 2), dtype=np.float32)
        train_idx = np.zeros((4,), dtype=np.int64)
        val_idx = np.zeros((2,), dtype=np.int64)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "checkpoint.pt"
            ckpt.touch()
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", ckpt),
                patch("models._autoencoder.tqdm", _tqdm_passthrough),
                patch("models._autoencoder.torch.load", side_effect=RuntimeError("bad checkpoint")),
                patch("models._autoencoder.log_execution_event"),
            ):
                history = autoencoder._train_autoencoder(
                    model,
                    train_scalar,
                    train_idx,
                    train_idx,
                    val_scalar,
                    val_idx,
                    val_idx,
                    cfg,
                    torch.device("cpu"),
                    logger=object(),
                )
        self.assertEqual(history["epochs_ran"], 1)

    def test_embedding_dict_iqr_enrich_and_persist_outputs(self):
        """Cobre serializacao de dicionarios, IQR, enrich, persistencia de modelo e saida."""
        vocab = {"OOV": 0, "AUTO": 1, "A": 2}
        weights = np.array([[0.0, 0.0], [0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        payload = {
            "rows": [{"no_conta_5d": "12345", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 9.0}],
            "rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "avg": 8.0, "median": 7.0}],
        }
        result_df = pd.DataFrame(
            [{"no_conta_5d": "12345", "area_depto": "ADM", "no_conta_1d": "1", "sign": "positive", "atipico": 1, "atipico_degree": 1.2}]
        )
        model = autoencoder.Autoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            layer_dims=[4],
            bottleneck_dim=2,
            dropout_rate=0.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            emb_path = tmp / "dict.json"
            iqr_path = tmp / "iqr.json"
            model_path = tmp / "model.pt"
            meta_path = tmp / "meta.json"
            out_csv = tmp / "out.csv"
            out_parquet = tmp / "out.parquet"

            iqr_path.write_text(json.dumps(payload), encoding="utf-8")

            with (
                patch("models._autoencoder.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._autoencoder.MODEL_PATH", model_path),
                patch("models._autoencoder.MODEL_META_PATH", meta_path),
                patch("models._autoencoder.OUTPUT_DIR", tmp),
                patch("models._autoencoder.OUTPUT_CSV_PATH", out_csv),
                patch("models._autoencoder.OUTPUT_PARQUET_PATH", out_parquet),
                patch("models._autoencoder.TRAIN_PATH", tmp / "train.parquet"),
                patch("models._autoencoder.TEST_PATH", tmp / "test.parquet"),
                patch("models._autoencoder.SCORE_PATH", tmp / "score.parquet"),
                patch("models._autoencoder.DICT_IQR_PATH", iqr_path),
            ):
                autoencoder._save_embedding_dict(emb_path, "no_conta_5d", vocab, weights)
                self.assertTrue(emb_path.exists())

                pair_df, d1_df = autoencoder._load_iqr_dictionary(iqr_path)
                enriched = autoencoder._enrich_with_reference_stats(result_df, pair_df, d1_df, global_avg=1.0, global_median=1.0)
                self.assertIn("avg", enriched.columns)
                self.assertIn("median", enriched.columns)

                autoencoder._persist_model(
                    model=model,
                    feature_names=["f1", "f2"],
                    threshold=0.5,
                    cfg=autoencoder.AUTOENCODER_CONFIG,
                    train_history={"epochs_ran": 1},
                    warm_start_info={"warm_start_used": False},
                )
                self.assertTrue(model_path.exists())
                self.assertTrue(meta_path.exists())

                autoencoder._save_outputs(enriched)
                self.assertTrue(out_csv.exists())
                self.assertTrue(out_parquet.exists())


class TestAutoencoderScoreOnly(unittest.TestCase):
    def _small_model(self):
        return autoencoder.Autoencoder(
            scalar_dim=len(autoencoder.SCALAR_FEATURES),
            account_vocab_size=3,
            unit_vocab_size=3,
            layer_dims=[4],
            bottleneck_dim=2,
            dropout_rate=0.0,
        )

    def _score_df(self, n: int = 4) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": [str(i) for i in range(n)],
                "emp": ["E1"] * n,
                "no_doc": [f"D{i}" for i in range(n)],
                "tipo_doc": ["AA"] * n,
                "no_conta_5d": ["12345", "12345", "99999", "12345"][:n],
                "area_depto": ["ADM", None, "ADM", "ZZZ"][:n],
                "data_lancto": pd.date_range("2026-04-01", periods=n, freq="D"),
                "mont_mi": [10.0, -5.0, 1e6, 2.0][:n],
                "mont_mi_z": [0.1, -0.2, 50.0, 0.0][:n],
                "tipo_doc_hot": [0, 1, 0, 1][:n],
                "sin_data": [0.1] * n,
                "cos_data": [0.9] * n,
                "dias_ultimo": [1.0, np.nan, 3.0, 4.0][:n],
                "e_primeiro": [0, 1, 0, 0][:n],
                "log1p_var_median_3m": [0.1] * n,
            }
        )

    def test_persist_model_writes_score_only_keys(self):
        """(a) _persist_model grava as chaves novas no payload (.pt) e no meta."""
        model = self._small_model()
        background = np.ones((5, model.input_dim), dtype=np.float32)
        training_meta = {
            "global_avg": 12.5,
            "global_median": 9.0,
            "reference_base_column": "mont_mi_w",
            "training_period": {"start": "2024-01-01", "end": "2025-12-31"},
            "shap_background": background,
            "shap_background_indices": np.arange(5, dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "model.pt"
            meta_path = tmp / "meta.json"
            with (
                patch("models._autoencoder.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._autoencoder.MODEL_PATH", model_path),
                patch("models._autoencoder.MODEL_META_PATH", meta_path),
            ):
                autoencoder._persist_model(
                    model=model,
                    feature_names=list(autoencoder.SCALAR_FEATURES),
                    threshold=0.5,
                    cfg=autoencoder.AUTOENCODER_CONFIG,
                    train_history={"epochs_ran": 1},
                    warm_start_info={"warm_start_used": False},
                    training_meta=training_meta,
                )
            payload = torch.load(model_path, map_location="cpu", weights_only=False)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        for container in (payload, meta):
            self.assertEqual(container["score_only_schema_version"], 1)
            self.assertAlmostEqual(container["global_avg"], 12.5, places=6)
            self.assertAlmostEqual(container["global_median"], 9.0, places=6)
            self.assertEqual(container["reference_base_column"], "mont_mi_w")
            self.assertEqual(container["training_period"], {"start": "2024-01-01", "end": "2025-12-31"})
            self.assertAlmostEqual(container["threshold"], 0.5, places=6)
        self.assertEqual(payload["shap_background"].dtype, np.float32)
        assert_array_almost_equal(payload["shap_background"], background, decimal=6)
        self.assertEqual(payload["shap_background_indices"].tolist(), list(range(5)))
        self.assertEqual(meta["shap_background_rows"], 5)
        self.assertNotIn("shap_background", meta)

    def test_score_pipeline_raises_without_schema_version(self):
        """(b) score_pipeline levanta RuntimeError quando o meta nao tem score_only_schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            files = {
                "model": tmp / "model.pt",
                "meta": tmp / "meta.json",
                "iqr": tmp / "iqr.json",
                "score": tmp / "score.parquet",
                "acc": tmp / "acc.json",
                "unit": tmp / "unit.json",
            }
            for path in files.values():
                path.touch()
            files["meta"].write_text(json.dumps({"threshold": 0.5, "global_avg": 1.0, "global_median": 1.0}), encoding="utf-8")
            with (
                patch("models._autoencoder.MODEL_PATH", files["model"]),
                patch("models._autoencoder.MODEL_META_PATH", files["meta"]),
                patch("models._autoencoder.DICT_IQR_PATH", files["iqr"]),
                patch("models._autoencoder.SCORE_PATH", files["score"]),
                patch("models._autoencoder.DICT_ACCOUNT_AUTOENCODER_PATH", files["acc"]),
                patch("models._autoencoder.DICT_UNIT_AUTOENCODER_PATH", files["unit"]),
                patch("models._autoencoder.log_execution_event"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    autoencoder.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))
        self.assertIn("Reexecute o treino", str(ctx.exception))

    def test_score_pipeline_raises_when_artifact_missing(self):
        """score_pipeline levanta FileNotFoundError com o caminho quando o .pt nao existe."""
        with patch("models._autoencoder.MODEL_PATH", Path("/nonexistent/autoencoder.pt")):
            with self.assertRaises(FileNotFoundError) as ctx:
                autoencoder.score_pipeline()
        self.assertIn("/nonexistent/autoencoder.pt", str(ctx.exception))

    def test_main_dispatches_to_pipelines(self):
        """(c) main(score_only=True) chama score_pipeline e main() chama train_pipeline."""
        with patch("models._autoencoder.score_pipeline") as score_mock, patch("models._autoencoder.train_pipeline") as train_mock:
            autoencoder.main(score_only=True)
            score_mock.assert_called_once_with()
            train_mock.assert_not_called()

        with patch("models._autoencoder.score_pipeline") as score_mock, patch("models._autoencoder.train_pipeline") as train_mock:
            autoencoder.main()
            train_mock.assert_called_once_with()
            score_mock.assert_not_called()

    def test_score_pipeline_rebuilds_model_and_skips_shap_without_background(self):
        """score_pipeline reconstroi o modelo de um .pt sintetico e pula SHAP sem background nem painel_train."""
        torch.manual_seed(0)
        model = self._small_model()
        account_vocab = {"OOV": 0, "12345": 1, "54321": 2}
        unit_vocab = {"OOV": 0, "AUTO": 1, "ADM": 2}
        iqr_payload = {
            "rows": [{"no_conta_5d": "12345", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 9.0}],
            "rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "avg": 8.0, "median": 7.0}],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "autoencoder.pt"
            meta_path = tmp / "autoencoder_meta.json"
            iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "painel_score.parquet"
            acc_path = tmp / "dict_account.json"
            unit_path = tmp / "dict_unit.json"
            out_csv = tmp / "out.csv"
            out_parquet = tmp / "out.parquet"

            iqr_path.write_text(json.dumps(iqr_payload), encoding="utf-8")
            self._score_df(4).to_parquet(score_path, index=False)
            with (
                patch("models._autoencoder.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._autoencoder.MODEL_PATH", model_path),
                patch("models._autoencoder.MODEL_META_PATH", meta_path),
            ):
                autoencoder._save_embedding_dict(acc_path, "no_conta_5d", account_vocab, model.account_embedding.weight.detach().numpy())
                autoencoder._save_embedding_dict(unit_path, "area_depto", unit_vocab, model.unit_embedding.weight.detach().numpy())
                autoencoder._persist_model(
                    model=model,
                    feature_names=list(autoencoder.SCALAR_FEATURES),
                    threshold=0.0,
                    cfg=replace(autoencoder.AUTOENCODER_CONFIG, layer_dims=[4], bottleneck_dim=2, dropout_rate=0.0),
                    train_history={"epochs_ran": 1},
                    warm_start_info={"warm_start_used": False},
                    training_meta={"global_avg": 3.0, "global_median": 2.0, "reference_base_column": "mont_mi_w"},
                )
            # Remove o background persistido para exercitar o caminho sem SHAP.
            payload = torch.load(model_path, map_location="cpu", weights_only=False)
            self.assertNotIn("shap_background", payload)

            shap_mock = MagicMock(side_effect=AssertionError("SHAP nao deveria ser chamado sem background"))
            with (
                patch("models._autoencoder.MODEL_PATH", model_path),
                patch("models._autoencoder.MODEL_META_PATH", meta_path),
                patch("models._autoencoder.DICT_IQR_PATH", iqr_path),
                patch("models._autoencoder.SCORE_PATH", score_path),
                patch("models._autoencoder.TRAIN_PATH", tmp / "painel_train_inexistente.parquet"),
                patch("models._autoencoder.DICT_ACCOUNT_AUTOENCODER_PATH", acc_path),
                patch("models._autoencoder.DICT_UNIT_AUTOENCODER_PATH", unit_path),
                patch("models._autoencoder.OUTPUT_DIR", tmp),
                patch("models._autoencoder.OUTPUT_CSV_PATH", out_csv),
                patch("models._autoencoder.OUTPUT_PARQUET_PATH", out_parquet),
                patch("models._autoencoder._compute_shap_values_dense", shap_mock),
                patch("models._autoencoder.log_execution_event"),
                patch("models._autoencoder.log_drift_event"),
            ):
                autoencoder.score_pipeline()

            self.assertTrue(out_csv.exists())
            self.assertTrue(out_parquet.exists())
            out_df = pd.read_parquet(out_parquet)

        # threshold=0.0 -> todos os registros com erro positivo sao atipicos.
        self.assertEqual(len(out_df), 4)
        self.assertTrue((out_df["atipico"] == 1).all())
        shap_cols = [f"shap_{name}" for name in autoencoder.SCALAR_FEATURES]
        self.assertEqual(list(out_df.columns), autoencoder.OUTPUT_BASE_COLUMNS + shap_cols)
        self.assertTrue(out_df[shap_cols].isna().all().all())
        # Enriquecimento: par conhecido usa dict_iqr; conta desconhecida com sign positive cai no global do meta.
        self.assertAlmostEqual(float(out_df.loc[out_df["id"] == "0", "avg"].iloc[0]), 10.0, places=6)
        self.assertAlmostEqual(float(out_df.loc[out_df["id"] == "2", "avg"].iloc[0]), 3.0, places=6)
        shap_mock.assert_not_called()


class TestAutoencoderMainRaisesWhenMissing(unittest.TestCase):
    def test_raises_when_train_panel_missing(self):
        with patch("models._autoencoder.TRAIN_PATH", Path("/nonexistent/train.parquet")):
            with self.assertRaises(FileNotFoundError):
                autoencoder.main()

    def test_raises_when_test_panel_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_train = Path(tmpdir) / "train.parquet"
            fake_train.touch()
            with patch("models._autoencoder.TRAIN_PATH", fake_train):
                with patch("models._autoencoder.TEST_PATH", Path("/nonexistent/test.parquet")):
                    with self.assertRaises(FileNotFoundError):
                        autoencoder.main()


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



