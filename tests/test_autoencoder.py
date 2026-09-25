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
        return scalar_x + 1.0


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

        recon = model(scalar, account_idx, unit_idx)
        self.assertIsInstance(recon, torch.Tensor)
        self.assertEqual(tuple(recon.shape), (2, 3))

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

    def test_normalize_category_series(self):
        """Verifica mapeamento de categoria para tokens AUTO/OOV no autoencoder (versao escalar removida por nao ter uso)."""
        s = pd.Series([None, "", " AB "])
        self.assertEqual(autoencoder._normalize_category_series(s, True).tolist(), ["AUTO", "AUTO", "AB"])
        self.assertEqual(autoencoder._normalize_category_series(s, False).tolist(), ["OOV", "OOV", "AB"])
        self.assertFalse(hasattr(autoencoder, "_normalize_category"))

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
        """Checkpoint com o mesmo fingerprint (mesmos dados/config/esquema) e retomado: historico vem do checkpoint."""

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
            "fingerprint": autoencoder._checkpoint_fingerprint(model, (train_scalar, train_idx, train_idx, val_scalar, val_idx, val_idx), cfg),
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
        # epoch 0 concluida no checkpoint e epochs=1: nenhuma epoca nova; historico e best_val vem do checkpoint.
        self.assertEqual(history["epochs_ran"], 1)
        self.assertAlmostEqual(history["history"][0]["train_loss"], 0.2)
        self.assertAlmostEqual(history["best_val_loss"], 0.1)

    @staticmethod
    def _synthetic_accounts(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dados da evidencia e4_ae: montante depende da conta (1..5); indice 0 (OOV) nunca aparece nos dados."""
        rng = np.random.default_rng(seed)
        x = rng.normal(0, 1, (n, 7)).astype(np.float32)
        acc = rng.integers(1, 6, n).astype(np.int64)
        x[:, 0] += acc * 0.8
        unit = rng.integers(1, 3, n).astype(np.int64)
        return x, acc, unit

    def test_train_autoencoder_ignores_stale_checkpoint(self):
        """Evidencia e4_ae (E5): checkpoint de outra execucao (sem fingerprint ou com fingerprint diferente, best_state
        zerado, epoca final) e ignorado com aviso; o treino roda do zero e os pesos finais nao sao os zeros dele."""
        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG, epochs=2, batch_size=64, train_num_workers=0, batch_progress=False,
            log_epoch_metrics=False, early_stopping_patience=5,
        )
        x, acc, unit = self._synthetic_accounts(256, 0)
        xv, accv, unitv = self._synthetic_accounts(64, 1)
        model = autoencoder.Autoencoder(7, 6, 3, [8], 3, 0.0)
        bogus = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        optimizer = autoencoder.AdamW(model.parameters(), lr=1e-3)
        scheduler = autoencoder.ReduceLROnPlateau(optimizer)
        stale = {
            "epoch": cfg.epochs - 1, "best_val_loss": 1e-9, "best_epoch": 1, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "best_state_dict": bogus, "train_rows": 12345, "val_rows": 1,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "ckpt.pt"
            for label, payload in (("sem fingerprint", stale), ("fingerprint diferente", {**stale, "fingerprint": "0" * 64})):
                with self.subTest(label):
                    torch.save(payload, ckpt)
                    fresh = autoencoder.Autoencoder(7, 6, 3, [8], 3, 0.0)
                    with (
                        patch("models._autoencoder.CHECKPOINT_PATH", ckpt),
                        patch("models._autoencoder.log_execution_event") as log_mock,
                    ):
                        history = autoencoder._train_autoencoder(fresh, x, acc, unit, xv, accv, unitv, cfg, torch.device("cpu"), logger=object())
                    self.assertEqual(history["epochs_ran"], cfg.epochs)
                    self.assertGreater(history["best_val_loss"], 1e-6)
                    self.assertFalse(all(float(v.abs().sum()) == 0 for v in fresh.state_dict().values() if v.dtype.is_floating_point))
                    warnings = [c.kwargs["result"] for c in log_mock.call_args_list if "ignorado" in str(c.kwargs.get("result", ""))]
                    self.assertEqual(len(warnings), 1)
                    self.assertTrue(warnings[0].startswith("aviso:"))
                    # O checkpoint so e removido por train_pipeline depois de _persist_model (item 22).
                    self.assertTrue(ckpt.exists())

    def test_checkpoint_fingerprint_changes_with_data_and_config(self):
        """Fingerprint deterministico; muda com os dados e a config de treino, nao com campos de execucao."""
        cfg = autoencoder.AUTOENCODER_CONFIG
        model = autoencoder.Autoencoder(7, 6, 3, [8], 3, 0.0)
        x, acc, unit = self._synthetic_accounts(32, 0)
        arrays = (x, acc, unit, x, acc, unit)
        fp = autoencoder._checkpoint_fingerprint(model, arrays, cfg)
        self.assertEqual(fp, autoencoder._checkpoint_fingerprint(model, arrays, cfg))
        x2 = x.copy()
        x2[0, 0] += 1.0
        self.assertNotEqual(fp, autoencoder._checkpoint_fingerprint(model, (x2, acc, unit, x, acc, unit), cfg))
        self.assertNotEqual(fp, autoencoder._checkpoint_fingerprint(model, arrays, replace(cfg, learning_rate=0.5)))
        self.assertEqual(fp, autoencoder._checkpoint_fingerprint(model, arrays, replace(cfg, batch_progress=True, score_batch_size=3)))

    def test_apply_oov_dropout(self):
        """OOV no treino: ~rate das linhas trocadas pelo indice OOV, sorteio reprodutivel, entrada intacta, rate 0 = identidade."""
        idx = torch.full((5000,), 4, dtype=torch.long)
        out1 = autoencoder._apply_oov_dropout(idx, 0.01, torch.Generator().manual_seed(9))
        out2 = autoencoder._apply_oov_dropout(idx, 0.01, torch.Generator().manual_seed(9))
        self.assertTrue(torch.equal(out1, out2))
        self.assertTrue(bool((idx == 4).all()))
        n_oov = int((out1 == autoencoder.OOV_INDEX).sum())
        self.assertTrue(20 <= n_oov <= 80, n_oov)
        self.assertIs(autoencoder._apply_oov_dropout(idx, 0.0, torch.Generator()), idx)

    def test_training_updates_oov_embedding(self):
        """Evidencia e4_ae: sem OOV no treino o embedding OOV (indice 0) nunca recebia gradiente (com weight_decay 0 ficava
        identico ao inicial); com a troca de ~1% dos indices por OOV ele passa a ser treinado."""
        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG, epochs=2, batch_size=256, train_num_workers=0, batch_progress=False,
            log_epoch_metrics=False, weight_decay=0.0,
        )
        x, acc, unit = self._synthetic_accounts(3000, 0)
        xv, accv, unitv = self._synthetic_accounts(500, 1)
        torch.manual_seed(0)
        model = autoencoder.Autoencoder(7, 6, 3, cfg.layer_dims, cfg.bottleneck_dim, cfg.dropout_rate)
        w0 = model.account_embedding.weight.detach().clone()
        u0 = model.unit_embedding.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", Path(tmpdir) / "ckpt.pt"),
                patch("models._autoencoder.log_execution_event"),
            ):
                history = autoencoder._train_autoencoder(model, x, acc, unit, xv, accv, unitv, cfg, torch.device("cpu"), logger=object())
        self.assertEqual(history["oov_train_rate"], autoencoder.OOV_TRAIN_RATE)
        self.assertGreater(float((model.account_embedding.weight.detach()[0] - w0[0]).norm()), 1e-4)
        self.assertGreater(float((model.unit_embedding.weight.detach()[0] - u0[0]).norm()), 1e-4)
        with tempfile.TemporaryDirectory() as tmpdir:
            torch.manual_seed(0)
            model_no_oov = autoencoder.Autoencoder(7, 6, 3, cfg.layer_dims, cfg.bottleneck_dim, cfg.dropout_rate)
            w0_no = model_no_oov.account_embedding.weight.detach().clone()
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", Path(tmpdir) / "ckpt.pt"),
                patch("models._autoencoder.log_execution_event"),
                patch("models._autoencoder.OOV_TRAIN_RATE", 0.0),
            ):
                autoencoder._train_autoencoder(model_no_oov, x, acc, unit, xv, accv, unitv, cfg, torch.device("cpu"), logger=object())
        self.assertEqual(float((model_no_oov.account_embedding.weight.detach()[0] - w0_no[0]).norm()), 0.0)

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
        n_feat = len(autoencoder.SCALAR_FEATURES)
        training_meta = {
            "global_avg": 12.5,
            "global_median": 9.0,
            "training_period": {"start": "2024-01-01", "end": "2025-12-31"},
            "feature_mean": np.full(n_feat, 0.5, dtype=np.float32),
            "feature_std": np.full(n_feat, 2.0, dtype=np.float32),
            "standardize_features": True,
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
            self.assertEqual(container["score_only_schema_version"], autoencoder.SCORE_ONLY_SCHEMA_VERSION)
            self.assertAlmostEqual(container["global_avg"], 12.5, places=6)
            self.assertAlmostEqual(container["global_median"], 9.0, places=6)
            self.assertEqual(container["reference_base_column"], "mont_mi")
            self.assertEqual(container["amount_feature_column"], "mont_mi_z")
            self.assertEqual(container["training_period"], {"start": "2024-01-01", "end": "2025-12-31"})
            self.assertAlmostEqual(container["threshold"], 0.5, places=6)
            self.assertTrue(container["standardize_features"])
            assert_array_almost_equal(np.asarray(container["feature_mean"], dtype=np.float32), np.full(n_feat, 0.5), decimal=6)
            assert_array_almost_equal(np.asarray(container["feature_std"], dtype=np.float32), np.full(n_feat, 2.0), decimal=6)
        self.assertEqual(payload["feature_mean"].dtype, np.float32)
        self.assertEqual(payload["shap_background"].dtype, np.float32)
        assert_array_almost_equal(payload["shap_background"], background, decimal=6)
        self.assertEqual(payload["shap_background_indices"].tolist(), list(range(5)))
        self.assertEqual(meta["shap_background_rows"], 5)
        self.assertNotIn("shap_background", meta)
        self.assertIn("shap_scope", meta)
        self.assertIn("padronizado", meta["shap_scope"])

    def test_persist_model_rejects_non_finite_values(self):
        """_persist_model falha com ValueError para threshold nao finito e desvio <= 0; nunca grava NaN no JSON."""
        model = self._small_model()
        n_feat = len(autoencoder.SCALAR_FEATURES)
        base_meta = {
            "global_avg": 1.0,
            "global_median": 1.0,
            "reference_base_column": "mont_mi_w",
            "feature_mean": np.zeros(n_feat, dtype=np.float32),
            "feature_std": np.ones(n_feat, dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with (
                patch("models._autoencoder.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._autoencoder.MODEL_PATH", tmp / "model.pt"),
                patch("models._autoencoder.MODEL_META_PATH", tmp / "meta.json"),
            ):
                with self.assertRaises(ValueError):
                    autoencoder._persist_model(model, list(autoencoder.SCALAR_FEATURES), float("inf"), autoencoder.AUTOENCODER_CONFIG, {}, {}, training_meta=base_meta)
                bad_std = dict(base_meta, feature_std=np.zeros(n_feat, dtype=np.float32))
                with self.assertRaises(ValueError):
                    autoencoder._persist_model(model, list(autoencoder.SCALAR_FEATURES), 0.5, autoencoder.AUTOENCODER_CONFIG, {}, {}, training_meta=bad_std)
                # Historico com best_val_loss=inf (nenhuma epoca valida) vira null, nao "Infinity".
                autoencoder._persist_model(
                    model, list(autoencoder.SCALAR_FEATURES), 0.5, autoencoder.AUTOENCODER_CONFIG,
                    {"epochs_ran": 0, "best_val_loss": float("inf")}, {}, training_meta=base_meta,
                )
                text = (tmp / "meta.json").read_text(encoding="utf-8")
        self.assertNotIn("Infinity", text)
        self.assertIsNone(json.loads(text)["train"]["best_val_loss"])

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
            files["meta"].write_text(
                json.dumps({"threshold": 0.5, "global_avg": 1.0, "global_median": 1.0, "feature_mean": [0.0], "feature_std": [1.0]}),
                encoding="utf-8",
            )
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
        """(c) Padrao: train_pipeline e depois score_pipeline; score_only so pontua; train_only so treina."""
        calls: list[str] = []
        with (
            patch("models._autoencoder.train_pipeline", side_effect=lambda: calls.append("train")),
            patch("models._autoencoder.score_pipeline", side_effect=lambda: calls.append("score")),
        ):
            autoencoder.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            autoencoder.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            autoencoder.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                autoencoder.main(score_only=True, train_only=True)

    def test_score_pipeline_rebuilds_model_and_skips_shap_without_background(self):
        """score_pipeline reconstroi o modelo de um .pt sintetico e pula SHAP (com aviso) sem background persistido."""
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
                    training_meta={
                        "global_avg": 3.0,
                        "global_median": 2.0,
                        # mont_mi_z (coluna 0) fica fora da padronizacao: 0/1
                        "feature_mean": np.array([0.0] + [0.25] * (len(autoencoder.SCALAR_FEATURES) - 1), dtype=np.float32),
                        "feature_std": np.array([1.0] + [4.0] * (len(autoencoder.SCALAR_FEATURES) - 1), dtype=np.float32),
                    },
                )
            # Sem background persistido: exercita o caminho sem SHAP.
            payload = torch.load(model_path, map_location="cpu", weights_only=False)
            self.assertNotIn("shap_background", payload)
            self.assertEqual(payload["score_only_schema_version"], autoencoder.SCORE_ONLY_SCHEMA_VERSION)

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

    def test_score_pipeline_applies_persisted_scaler(self):
        """score_pipeline reproduz o erro calculado manualmente com (x - feature_mean) / feature_std do artefato."""
        torch.manual_seed(1)
        model = self._small_model()
        n_feat = len(autoencoder.SCALAR_FEATURES)
        feature_mean = np.linspace(-1.0, 1.0, n_feat).astype(np.float32)
        feature_std = np.linspace(0.5, 3.0, n_feat).astype(np.float32)
        feature_mean[0], feature_std[0] = 0.0, 1.0  # mont_mi_z fora da padronizacao
        account_vocab = {"OOV": 0, "12345": 1, "54321": 2}
        unit_vocab = {"OOV": 0, "AUTO": 1, "ADM": 2}
        iqr_payload = {"rows": [], "rows_no_conta_1d": []}
        iqr_payload["rows"] = [{"no_conta_5d": "x", "area_depto": "x", "sign": "positive", "avg": 1.0, "median": 1.0}]
        iqr_payload["rows_no_conta_1d"] = [{"no_conta_1d": "x", "sign": "positive", "avg": 1.0, "median": 1.0}]
        score_df = self._score_df(4)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paths = {
                "model": tmp / "autoencoder.pt", "meta": tmp / "meta.json", "iqr": tmp / "iqr.json",
                "score": tmp / "score.parquet", "acc": tmp / "acc.json", "unit": tmp / "unit.json",
                "csv": tmp / "out.csv", "parquet": tmp / "out.parquet",
            }
            paths["iqr"].write_text(json.dumps(iqr_payload), encoding="utf-8")
            score_df.to_parquet(paths["score"], index=False)
            with (
                patch("models._autoencoder.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._autoencoder.MODEL_PATH", paths["model"]),
                patch("models._autoencoder.MODEL_META_PATH", paths["meta"]),
            ):
                autoencoder._save_embedding_dict(paths["acc"], "no_conta_5d", account_vocab, model.account_embedding.weight.detach().numpy())
                autoencoder._save_embedding_dict(paths["unit"], "area_depto", unit_vocab, model.unit_embedding.weight.detach().numpy())
                autoencoder._persist_model(
                    model, list(autoencoder.SCALAR_FEATURES), 0.0,
                    replace(autoencoder.AUTOENCODER_CONFIG, layer_dims=[4], bottleneck_dim=2, dropout_rate=0.0),
                    {"epochs_ran": 1}, {"warm_start_used": False},
                    training_meta={
                        "global_avg": 0.0, "global_median": 0.0,
                        "feature_mean": feature_mean, "feature_std": feature_std,
                    },
                )
            with (
                patch("models._autoencoder.MODEL_PATH", paths["model"]),
                patch("models._autoencoder.MODEL_META_PATH", paths["meta"]),
                patch("models._autoencoder.DICT_IQR_PATH", paths["iqr"]),
                patch("models._autoencoder.SCORE_PATH", paths["score"]),
                patch("models._autoencoder.TRAIN_PATH", tmp / "nao_existe.parquet"),
                patch("models._autoencoder.DICT_ACCOUNT_AUTOENCODER_PATH", paths["acc"]),
                patch("models._autoencoder.DICT_UNIT_AUTOENCODER_PATH", paths["unit"]),
                patch("models._autoencoder.OUTPUT_DIR", tmp),
                patch("models._autoencoder.OUTPUT_CSV_PATH", paths["csv"]),
                patch("models._autoencoder.OUTPUT_PARQUET_PATH", paths["parquet"]),
                patch("models._autoencoder.log_execution_event"),
                patch("models._autoencoder.log_drift_event"),
            ):
                autoencoder.score_pipeline()
            out_df = pd.read_parquet(paths["parquet"]).sort_values("id").reset_index(drop=True)

        # Referencia manual: mesma matriz, padronizada com o scaler persistido.
        prepared = autoencoder._prepare_reference_keys(score_df)
        x, _ = autoencoder._prepare_scalar_matrix(prepared)
        x = (x - feature_mean) / feature_std
        acc = autoencoder._map_category_to_index(prepared["no_conta_5d"], account_vocab, fill_auto=False)
        unit = autoencoder._map_category_to_index(prepared["area_depto"], unit_vocab, fill_auto=True)
        expected = autoencoder._compute_reconstruction_errors(model, x, acc, unit, 2, torch.device("cpu"), "ref")
        assert_array_almost_equal(out_df["atipico_degree"].to_numpy(dtype=np.float32), expected, decimal=5)

    def test_score_pipeline_rejects_artifact_without_scaler(self):
        """Artefato schema 1 (sem feature_mean/feature_std) e recusado com pedido de retreino."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            files = {k: tmp / f"{k}.bin" for k in ["model", "iqr", "score", "acc", "unit"]}
            for path in files.values():
                path.touch()
            meta_path = tmp / "meta.json"
            meta_path.write_text(json.dumps({"score_only_schema_version": 1, "threshold": 0.5, "global_avg": 1.0, "global_median": 1.0}), encoding="utf-8")
            with (
                patch("models._autoencoder.MODEL_PATH", files["model"]),
                patch("models._autoencoder.MODEL_META_PATH", meta_path),
                patch("models._autoencoder.DICT_IQR_PATH", files["iqr"]),
                patch("models._autoencoder.SCORE_PATH", files["score"]),
                patch("models._autoencoder.DICT_ACCOUNT_AUTOENCODER_PATH", files["acc"]),
                patch("models._autoencoder.DICT_UNIT_AUTOENCODER_PATH", files["unit"]),
                patch("models._autoencoder.log_execution_event"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    autoencoder.score_pipeline()
        self.assertIn("Reexecute o treino", str(ctx.exception))


class TestAutoencoderFixes(unittest.TestCase):
    """Correcoes de codigo/matematica/otimizacao (revisao 2026-09-22)."""

    @staticmethod
    def _old_normalize_category(value, fill_auto):
        if pd.isna(value):
            return "AUTO" if fill_auto else "OOV"
        text = str(value).strip()
        if not text:
            return "AUTO" if fill_auto else "OOV"
        return text

    @staticmethod
    def _old_to_float32_feature(series, fill_value):
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
        values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
        return values.astype(np.float32, copy=False)

    def test_normalize_category_series_matches_scalar_version(self):
        """_normalize_category_series equivalente a antiga versao escalar (reproduzida no teste) em dados mistos."""
        raw = [None, np.nan, "", "  ", " AB ", "12345", 12345, 1.5, "OOV", "AUTO", pd.NA]
        for fill_auto in (False, True):
            for series in (pd.Series(raw, dtype=object), pd.Series(["A", None, "", " B "], dtype="category")):
                expected = series.map(lambda x: self._old_normalize_category(x, fill_auto)).astype(str).tolist()
                actual = autoencoder._normalize_category_series(series, fill_auto=fill_auto).tolist()
                self.assertEqual(actual, expected)
                self.assertTrue(all(isinstance(v, str) for v in actual))

    def test_map_category_to_index_matches_old_implementation(self):
        """Mapeamento vetorizado identico ao antigo (.map com lambda), incluindo NaN -> OOV e AUTO."""
        vocab = {"OOV": 0, "AUTO": 1, "A": 2, "12345": 3}
        series = pd.Series(["A", None, "", "X", 12345, " A "], dtype=object)
        for fill_auto in (False, True):
            normalized = series.map(lambda x: self._old_normalize_category(x, fill_auto)).astype(str)
            expected = normalized.map(lambda token: vocab.get(token, vocab["OOV"])).to_numpy(dtype=np.int64)
            actual = autoencoder._map_category_to_index(series, vocab, fill_auto=fill_auto)
            self.assertEqual(actual.dtype, np.int64)
            self.assertEqual(actual.tolist(), expected.tolist())

    def test_prepare_reference_keys_maps_missing_account_to_oov(self):
        """Conta NaN/vazia vira token OOV (nao a string 'nan') e entra no vocab como OOV (indice 0)."""
        df = pd.DataFrame({"no_conta_5d": ["12345", None, "", np.nan], "area_depto": ["ADM", None, "", "FIN"], "mont_mi": [1.0, -2.0, np.nan, 4.0]})
        out = autoencoder._prepare_reference_keys(df)
        self.assertEqual(out["no_conta_5d"].tolist(), ["12345", "OOV", "OOV", "OOV"])
        self.assertEqual(out["area_depto"].tolist(), ["ADM", "AUTO", "AUTO", "FIN"])
        self.assertNotIn("nan", out["no_conta_5d"].tolist())
        account_vocab, unit_vocab = autoencoder._build_vocabs_from_train(out)
        self.assertEqual(account_vocab["OOV"], 0)
        self.assertNotIn("nan", account_vocab)
        self.assertEqual(set(account_vocab), {"OOV", "12345"})
        self.assertIn("AUTO", unit_vocab)
        idx = autoencoder._map_category_to_index(out["no_conta_5d"], account_vocab, fill_auto=False)
        self.assertEqual(idx.tolist(), [1, 0, 0, 0])
        # sign do mont_mi bruto; montante nulo -> sign nulo (antes virava "negative").
        self.assertEqual(out["sign"].iloc[0], "positive")
        self.assertEqual(out["sign"].iloc[1], "negative")
        self.assertTrue(pd.isna(out["sign"].iloc[2]))
        with self.assertRaises(KeyError):
            autoencoder._prepare_reference_keys(df.drop(columns=["mont_mi"]).assign(mont_mi_w=1.0))

    def test_prepare_scalar_matrix_uses_only_mont_mi_z(self):
        """Contrato de features: montante sempre de mont_mi_z (mesmo com mont_mi_wz presente); sem ela, KeyError."""
        base = {"tipo_doc_hot": [1, 0], "sin_data": [0.1, 0.2], "cos_data": [0.3, 0.4], "dias_ultimo": [1, 2], "e_primeiro": [1, 0], "log1p_var_median_3m": [0.5, 0.6]}
        both = pd.DataFrame({**base, "mont_mi_z": [100.0, 200.0], "mont_mi_wz": [1.0, 2.0]})
        # mont_mi_z entra como sign(z)*log1p(|z|) (amount_transform="signed_log1p")
        assert_array_almost_equal(autoencoder._prepare_scalar_matrix(both)[0][:, 0], np.log1p(np.array([100.0, 200.0], dtype=np.float32)), decimal=5)
        with self.assertRaises(KeyError):
            autoencoder._prepare_scalar_matrix(pd.DataFrame({**base, "mont_mi_wz": [1.0, 2.0]}))

    def test_build_global_reference_stats_uses_raw_amount(self):
        """Fallback global de avg/median no mont_mi bruto (mesma base do dict_iqr), ignorando mont_mi_w."""
        avg, med = autoencoder._build_global_reference_stats(pd.DataFrame({"mont_mi": [1.0, 2.0, 9.0], "mont_mi_w": [1.0, 2.0, 3.0]}))
        self.assertAlmostEqual(avg, 4.0)
        self.assertAlmostEqual(med, 2.0)

    def test_save_outputs_writes_brl_csv(self):
        """CSV no formato BRL dos demais modelos: montante/grau/referencias 1.234,56 e data dd/mm/aaaa."""
        df = pd.DataFrame(
            {"id": ["1"], "mont_mi": [1234.5], "data_lancto": [pd.Timestamp("2026-03-05")], "atipico": [1], "atipico_degree": [12.3456], "avg": [np.nan], "median": [-9876543.21], "shap_mont_mi_z": [0.125]}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with (
                patch("models._autoencoder.OUTPUT_DIR", tmp),
                patch("models._autoencoder.OUTPUT_CSV_PATH", tmp / "o.csv"),
                patch("models._autoencoder.OUTPUT_PARQUET_PATH", tmp / "o.parquet"),
            ):
                autoencoder._save_outputs(df)
            text = (tmp / "o.csv").read_text(encoding="utf-8").splitlines()[1]
            parquet = pd.read_parquet(tmp / "o.parquet")
        self.assertEqual(text, "1;1.234,50;05/03/2026;1;12,35;;-9.876.543,21;0,125")
        self.assertAlmostEqual(float(parquet["atipico_degree"].iloc[0]), 12.3456)

    def test_to_float32_feature_matches_old_implementation(self):
        """Conversao em uma passagem identica a antiga (float64 -> nan_to_num -> float32)."""
        cases = [
            pd.Series([1.0, np.nan, np.inf, -np.inf, 1e9, -3.5]),
            pd.Series([1, 2, None], dtype="Int64"),
            pd.Series(["1.5", "x", None, "7"], dtype=object),
            pd.Series(np.array([0.1, 0.2], dtype=np.float32)),
        ]
        for series in cases:
            for fill in (0.0, -1.0):
                old = self._old_to_float32_feature(series, fill)
                new = autoencoder._to_float32_feature(series, fill)
                self.assertEqual(new.dtype, np.float32)
                assert_array_almost_equal(new, old, decimal=6)
        # Nao altera a Series de origem (copia propria).
        src = pd.Series(np.array([np.nan, 2.0], dtype=np.float32))
        autoencoder._to_float32_feature(src, -1.0)
        self.assertTrue(np.isnan(src.iloc[0]))

    def test_feature_scaler_fit_apply(self):
        """Media/desvio ddof=0 por feature; desvio zero -> 1; standardize=False -> identidade; aplicacao in place."""
        x = np.array([[1.0, 5.0, 2.0], [3.0, 5.0, 4.0], [5.0, 5.0, 6.0]], dtype=np.float32)
        mean, std = autoencoder._fit_feature_scaler(x, standardize=True)
        assert_array_almost_equal(mean, np.array([3.0, 5.0, 4.0], dtype=np.float32), decimal=6)
        assert_array_almost_equal(std, np.array([np.sqrt(8.0 / 3.0), 1.0, np.sqrt(8.0 / 3.0)], dtype=np.float32), decimal=5)
        self.assertEqual(mean.dtype, np.float32)
        scaled = autoencoder._apply_feature_scaler(x.copy(), mean, std)
        assert_array_almost_equal(scaled.mean(axis=0), np.zeros(3), decimal=6)
        assert_array_almost_equal(scaled[:, 1], np.zeros(3), decimal=6)
        mean0, std0 = autoencoder._fit_feature_scaler(x, standardize=False)
        assert_array_almost_equal(mean0, np.zeros(3), decimal=6)
        assert_array_almost_equal(std0, np.ones(3), decimal=6)
        y = x.copy()
        out = autoencoder._apply_feature_scaler(y, mean0, std0)
        self.assertIs(out, y)
        assert_array_almost_equal(out, x, decimal=6)

    def test_build_fixed_noise_is_seeded_and_bounded(self):
        """Ruido fixo: mesmo seed -> mesmo tensor; exatamente max(1, int(n*frac)) linhas ruidosas; zero fora delas."""
        a = autoencoder._build_fixed_noise(20, 3, fraction=0.25, noise_std=0.5, seed=7)
        b = autoencoder._build_fixed_noise(20, 3, fraction=0.25, noise_std=0.5, seed=7)
        c = autoencoder._build_fixed_noise(20, 3, fraction=0.25, noise_std=0.5, seed=8)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        noisy_rows = int((a.abs().sum(dim=1) > 0).sum().item())
        self.assertEqual(noisy_rows, 5)
        self.assertTrue(torch.equal(autoencoder._build_fixed_noise(20, 3, 0.0, 0.5, 7), torch.zeros((20, 3))))
        self.assertEqual(int((autoencoder._build_fixed_noise(4, 2, 0.01, 0.5, 7).abs().sum(dim=1) > 0).sum().item()), 1)

    def test_training_loss_uses_clean_target(self):
        """Com ruido fixo, a perda e MSE(recon, entrada limpa): modelo identidade sobre entrada ruidosa tem loss > 0."""

        class _Identity(autoencoder.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = autoencoder.nn.Parameter(torch.zeros(1))

            def forward(self, scalar_x, account_idx, unit_idx):
                _ = account_idx, unit_idx
                return scalar_x + self.bias

        captured: list[float] = []

        def _fake_log(*args, **kwargs):
            result = kwargs.get("result", "")
            if isinstance(result, str) and "train_loss=" in result:
                captured.append(float(result.split("train_loss=")[1].split(";")[0]))

        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG,
            epochs=1, batch_size=8, train_num_workers=0, batch_progress=False, log_epoch_metrics=False,
            early_stopping_patience=1, noise_fraction_train=1.0, noise_std=1.0, noise_resample_each_epoch=False, learning_rate=0.0,
        )
        x = np.zeros((8, 2), dtype=np.float32)
        idx = np.zeros((8,), dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", Path(tmpdir) / "ckpt.pt"),
                patch("models._autoencoder.log_execution_event", side_effect=_fake_log),
            ):
                history = autoencoder._train_autoencoder(_Identity(), x, idx, idx, x, idx, idx, cfg, torch.device("cpu"), logger=object())
        expected = float((autoencoder._build_fixed_noise(8, 2, 1.0, 1.0, cfg.random_state) ** 2).mean().item())
        self.assertEqual(len(captured), 1)
        self.assertGreater(captured[0], 0.0)
        self.assertAlmostEqual(captured[0], expected, places=5)
        self.assertEqual(history["noise_mode"], "fixo_por_amostra")
        self.assertEqual(history["batch_iteration"], "tensores_residentes")
        # Validacao sem ruido sobre entrada zero: loss zero.
        self.assertAlmostEqual(history["best_val_loss"], 0.0, places=6)

    def test_train_counts_nonfinite_batches_and_logs_checkpoint_failure(self):
        """Batches com loss nao finita sao contados (nao silenciados) e checkpoint invalido gera aviso estruturado."""

        class _NaNModel(autoencoder.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = autoencoder.nn.Parameter(torch.zeros(1))

            def forward(self, scalar_x, account_idx, unit_idx):
                _ = account_idx, unit_idx
                return scalar_x * self.w + float("nan")

        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG,
            epochs=1, batch_size=2, train_num_workers=0, batch_progress=False, log_epoch_metrics=False,
            early_stopping_patience=1, noise_fraction_train=0.0, noise_std=0.0,
        )
        x = np.ones((4, 2), dtype=np.float32)
        idx = np.zeros((4,), dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "ckpt.pt"
            ckpt.touch()
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", ckpt),
                patch("models._autoencoder.torch.load", side_effect=RuntimeError("bad checkpoint")),
                patch("models._autoencoder.log_execution_event") as log_mock,
            ):
                history = autoencoder._train_autoencoder(_NaNModel(), x, idx, idx, x, idx, idx, cfg, torch.device("cpu"), logger=object())
        self.assertEqual(history["nonfinite_train_batches"], 2)
        self.assertEqual(history["nonfinite_val_batches"], 2)
        self.assertEqual(history["history"][0]["nonfinite_train_batches"], 2)
        warnings = [c.kwargs["result"] for c in log_mock.call_args_list if str(c.kwargs.get("result", "")).startswith("aviso:")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("bad checkpoint", warnings[0])
        self.assertIn("Traceback", warnings[0])

    def test_train_with_dataloader_workers(self):
        """Caminho DataLoader (num_workers > 0) continua funcional e devolve o mesmo formato de historico."""
        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG,
            epochs=1, batch_size=4, train_num_workers=1, batch_progress=False, log_epoch_metrics=False,
            early_stopping_patience=1, noise_fraction_train=0.0, noise_std=0.0,
        )
        model = autoencoder.Autoencoder(scalar_dim=2, account_vocab_size=3, unit_vocab_size=3, layer_dims=[4], bottleneck_dim=2, dropout_rate=0.0)
        x = np.ones((8, 2), dtype=np.float32)
        idx = np.zeros((8,), dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", Path(tmpdir) / "ckpt.pt"),
                patch("models._autoencoder.log_execution_event"),
            ):
                history = autoencoder._train_autoencoder(model, x, idx, idx, x, idx, idx, cfg, torch.device("cpu"), logger=object())
        self.assertEqual(history["epochs_ran"], 1)
        self.assertEqual(history["batch_iteration"], "dataloader")

    def test_configure_torch_threads_is_idempotent(self):
        """Threads intra-op seguem o config; chamada repetida no mesmo processo nao levanta."""
        cfg = replace(autoencoder.AUTOENCODER_CONFIG, torch_num_threads=1)
        info1 = autoencoder._configure_torch_threads(cfg)
        info2 = autoencoder._configure_torch_threads(cfg)
        self.assertEqual(info1["num_threads"], 1)
        self.assertEqual(info2["num_threads"], 1)
        self.assertGreaterEqual(info1["num_interop_threads"], 1)

    def test_log_warning_writes_structured_event(self):
        """_log_warning usa log_execution_event (JSONL), nunca logger.warning cru."""
        with patch("models._autoencoder.log_execution_event") as log_mock:
            autoencoder._log_warning(object(), "score-only 6/7 - shap", "sem background", "Traceback (most recent call last):\\n  x")
        kwargs = log_mock.call_args.kwargs
        self.assertEqual(kwargs["process_step"], "score-only 6/7 - shap")
        self.assertTrue(kwargs["result"].startswith("aviso: sem background"))
        self.assertIn("Traceback", kwargs["result"])

    def test_validate_required_columns_requires_all_used_features(self):
        """Todas as colunas realmente usadas sao exigidas."""
        df = pd.DataFrame({c: [1] for c in ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto", "log1p_var_median_3m", "mont_mi_z", "mont_mi"]})
        with self.assertRaises(KeyError) as ctx:
            autoencoder._validate_required_columns(df, "x")
        self.assertIn("dias_ultimo", str(ctx.exception))
        full = df.assign(tipo_doc_hot=1, sin_data=0.0, cos_data=1.0, dias_ultimo=1, e_primeiro=0)
        autoencoder._validate_required_columns(full, "x")
        with self.assertRaises(KeyError):
            autoencoder._validate_required_columns(full.drop(columns=["mont_mi"]), "x")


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


class TestAutoencoderAmountTransform(unittest.TestCase):
    """mont_mi_z -> sign(z)*log1p(|z|) na entrada e fora da padronizacao (feature_mean=0, feature_std=1)."""

    @staticmethod
    def _panel(n: int, seed: int, tail_frac: float = 0.05) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        z = rng.normal(size=n)
        tail = rng.random(n) < tail_frac
        z[tail] = rng.choice([-1.0, 1.0], int(tail.sum())) * rng.uniform(1000.0, 5000.0, int(tail.sum()))
        return pd.DataFrame(
            {
                "mont_mi_z": z,
                "tipo_doc_hot": (rng.random(n) < 0.7).astype(float),
                "sin_data": rng.uniform(-1, 1, n),
                "cos_data": rng.uniform(-1, 1, n),
                "dias_ultimo": rng.exponential(30.0, n).round(),
                "e_primeiro": (rng.random(n) < 0.05).astype(float),
                "log1p_var_median_3m": rng.normal(0.0, 0.3, n),
            }
        )

    def test_signed_log1p_and_amount_outside_standardization(self):
        z = np.array([-3000.0, -5.0, 0.0, 5.0, 3000.0])
        df = self._panel(5, seed=1).assign(mont_mi_z=z)
        x, _ = autoencoder._prepare_scalar_matrix(df)
        self.assertEqual(autoencoder.AMOUNT_TRANSFORM, "signed_log1p")
        assert_array_almost_equal(x[:, 0], (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32), decimal=5)
        big = self._panel(400, seed=2)
        mean, std = autoencoder._fit_feature_scaler(autoencoder._prepare_scalar_matrix(big)[0], standardize=True)
        self.assertEqual((float(mean[0]), float(std[0])), (0.0, 1.0))
        self.assertGreater(float(std[autoencoder.SCALAR_FEATURES.index("dias_ultimo")]), 5.0)

    def test_training_with_thousand_z_outliers_is_finite(self):
        """Cauda de |z| em milhares (5% das linhas): treino termina com loss finita e pesos finitos."""
        train = self._panel(256, seed=3)
        val = self._panel(64, seed=4)
        x_train, _ = autoencoder._prepare_scalar_matrix(train)
        x_val, _ = autoencoder._prepare_scalar_matrix(val)
        self.assertLess(float(np.abs(x_train[:, 0]).max()), 10.0)  # log1p(5000) ~ 8.5
        mean, std = autoencoder._fit_feature_scaler(x_train, standardize=True)
        x_train = autoencoder._apply_feature_scaler(x_train, mean, std)
        x_val = autoencoder._apply_feature_scaler(x_val, mean, std)
        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG,
            epochs=3, batch_size=32, train_num_workers=0, batch_progress=False, log_epoch_metrics=False,
            early_stopping_patience=5,
        )
        torch.manual_seed(0)
        model = autoencoder.Autoencoder(scalar_dim=7, account_vocab_size=3, unit_vocab_size=3, layer_dims=[16, 8], bottleneck_dim=4, dropout_rate=0.0)
        idx_train = np.ones(len(x_train), dtype=np.int64)
        idx_val = np.ones(len(x_val), dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("models._autoencoder.CHECKPOINT_PATH", Path(tmpdir) / "ckpt.pt"),
                patch("models._autoencoder.log_execution_event"),
            ):
                history = autoencoder._train_autoencoder(
                    model, x_train, idx_train, idx_train, x_val, idx_val, idx_val, cfg, torch.device("cpu"), logger=object()
                )
        self.assertEqual(history["epochs_ran"], 3)
        self.assertEqual(history["nonfinite_train_batches"], 0)
        self.assertEqual(history["nonfinite_val_batches"], 0)
        self.assertTrue(np.isfinite(history["best_val_loss"]))
        self.assertTrue(all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_loss"]) for h in history["history"]))
        self.assertTrue(all(torch.isfinite(t).all() for t in model.state_dict().values()))

    def _persist(self, tmp: Path, model: Any) -> dict[str, Path]:
        helper = TestAutoencoderScoreOnly()
        n_feat = len(autoencoder.SCALAR_FEATURES)
        feature_mean = np.linspace(-1.0, 1.0, n_feat).astype(np.float32)
        feature_std = np.linspace(0.5, 3.0, n_feat).astype(np.float32)
        feature_mean[0], feature_std[0] = 0.0, 1.0
        account_vocab = {"OOV": 0, "12345": 1, "54321": 2}
        unit_vocab = {"OOV": 0, "AUTO": 1, "ADM": 2}
        paths = {
            "model": tmp / "autoencoder.pt", "meta": tmp / "meta.json", "iqr": tmp / "iqr.json",
            "score": tmp / "score.parquet", "acc": tmp / "acc.json", "unit": tmp / "unit.json",
            "csv": tmp / "out.csv", "parquet": tmp / "out.parquet",
        }
        paths["iqr"].write_text(json.dumps({
            "rows": [{"no_conta_5d": "x", "area_depto": "x", "sign": "positive", "avg": 1.0, "median": 1.0}],
            "rows_no_conta_1d": [{"no_conta_1d": "x", "sign": "positive", "avg": 1.0, "median": 1.0}],
        }), encoding="utf-8")
        score_df = helper._score_df(4).assign(mont_mi_z=[-3000.0, 0.1, 4500.0, 5.0])
        score_df.to_parquet(paths["score"], index=False)
        with (
            patch("models._autoencoder.MODEL_ARTIFACTS_DIR", tmp),
            patch("models._autoencoder.MODEL_PATH", paths["model"]),
            patch("models._autoencoder.MODEL_META_PATH", paths["meta"]),
        ):
            autoencoder._save_embedding_dict(paths["acc"], "no_conta_5d", account_vocab, model.account_embedding.weight.detach().numpy())
            autoencoder._save_embedding_dict(paths["unit"], "area_depto", unit_vocab, model.unit_embedding.weight.detach().numpy())
            autoencoder._persist_model(
                model, list(autoencoder.SCALAR_FEATURES), 0.0,
                replace(autoencoder.AUTOENCODER_CONFIG, layer_dims=[4], bottleneck_dim=2, dropout_rate=0.0),
                {"epochs_ran": 1}, {"warm_start_used": False},
                training_meta={"global_avg": 0.0, "global_median": 0.0, "feature_mean": feature_mean, "feature_std": feature_std},
            )
        paths["_mean"], paths["_std"], paths["_vocab"] = feature_mean, feature_std, (account_vocab, unit_vocab)  # type: ignore[assignment]
        return paths

    def _score_patches(self, paths: dict[str, Any]) -> list[Any]:
        return [
            patch("models._autoencoder.MODEL_PATH", paths["model"]),
            patch("models._autoencoder.MODEL_META_PATH", paths["meta"]),
            patch("models._autoencoder.DICT_IQR_PATH", paths["iqr"]),
            patch("models._autoencoder.SCORE_PATH", paths["score"]),
            patch("models._autoencoder.TRAIN_PATH", paths["score"].with_name("nao_existe.parquet")),
            patch("models._autoencoder.DICT_ACCOUNT_AUTOENCODER_PATH", paths["acc"]),
            patch("models._autoencoder.DICT_UNIT_AUTOENCODER_PATH", paths["unit"]),
            patch("models._autoencoder.OUTPUT_DIR", paths["score"].parent),
            patch("models._autoencoder.OUTPUT_CSV_PATH", paths["csv"]),
            patch("models._autoencoder.OUTPUT_PARQUET_PATH", paths["parquet"]),
            patch("models._autoencoder.log_execution_event"),
            patch("models._autoencoder.log_drift_event"),
        ]

    def test_score_only_applies_amount_transform_like_training(self):
        """Score-only: mont_mi_z entra como sign(z)*log1p(|z|) sem padronizacao; demais com feature_mean/feature_std."""
        from contextlib import ExitStack

        torch.manual_seed(2)
        model = TestAutoencoderScoreOnly()._small_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._persist(Path(tmpdir), model)
            payload = torch.load(paths["model"], map_location="cpu", weights_only=False)
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
            for obj in (payload, meta):
                self.assertEqual(obj["amount_transform"], "signed_log1p")
                self.assertEqual(obj["score_only_schema_version"], autoencoder.SCORE_ONLY_SCHEMA_VERSION)
            self.assertGreaterEqual(autoencoder.SCORE_ONLY_SCHEMA_VERSION, 4)
            with ExitStack() as stack:
                for ctx in self._score_patches(paths):
                    stack.enter_context(ctx)
                autoencoder.score_pipeline()
            out_df = pd.read_parquet(paths["parquet"]).sort_values("id").reset_index(drop=True)
            score_df = pd.read_parquet(paths["score"])
        prepared = autoencoder._prepare_reference_keys(score_df)
        x, _ = autoencoder._prepare_scalar_matrix(prepared)
        z = prepared["mont_mi_z"].to_numpy(dtype=np.float64)
        assert_array_almost_equal(x[:, 0], (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32), decimal=5)
        x = (x - paths["_mean"]) / paths["_std"]
        account_vocab, unit_vocab = paths["_vocab"]
        acc = autoencoder._map_category_to_index(prepared["no_conta_5d"], account_vocab, fill_auto=False)
        unit = autoencoder._map_category_to_index(prepared["area_depto"], unit_vocab, fill_auto=True)
        expected = autoencoder._compute_reconstruction_errors(model, x, acc, unit, 2, torch.device("cpu"), "ref")
        assert_array_almost_equal(out_df["atipico_degree"].to_numpy(dtype=np.float32), expected, decimal=5)

    def test_score_only_rejects_artifact_without_amount_transform(self):
        """Artefato sem amount_transform (anterior ao schema 4) ou com mont_mi_z padronizado exige retreino."""
        from contextlib import ExitStack

        model = TestAutoencoderScoreOnly()._small_model()
        for case in ("meta", "payload", "schema", "std"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmpdir:
                paths = self._persist(Path(tmpdir), model)
                meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
                payload = torch.load(paths["model"], map_location="cpu", weights_only=False)
                if case == "meta":
                    meta.pop("amount_transform")
                elif case == "payload":
                    payload.pop("amount_transform")
                elif case == "schema":
                    meta["score_only_schema_version"] = payload["score_only_schema_version"] = 3
                else:
                    payload["feature_std"] = np.full(len(autoencoder.SCALAR_FEATURES), 2.0, dtype=np.float32)
                paths["meta"].write_text(json.dumps(meta), encoding="utf-8")
                torch.save(payload, paths["model"])
                with ExitStack() as stack:
                    for ctx in self._score_patches(paths):
                        stack.enter_context(ctx)
                    with self.assertRaises((RuntimeError, ValueError)) as err:
                        autoencoder.score_pipeline()
                self.assertIn("Reexecute o treino", str(err.exception))
                if case != "std":
                    self.assertIsInstance(err.exception, RuntimeError)


def _fake_shap_values(model, background_np, target_np, batch_size, device):
    """SHAP deterministico (o modulo shap e um MagicMock neste arquivo): desvio do alvo em relacao a media do background."""
    _ = model, batch_size, device
    return (np.asarray(target_np, dtype=np.float32) - np.asarray(background_np, dtype=np.float32).mean(axis=0)).astype(np.float32)


def _ae_runtime_patches(root: Path) -> list[Any]:
    art = root / "model_artifacts"
    proc = root / "input" / "processed"
    out = root / "output"
    targets = {
        "TRAIN_PATH": proc / "painel_train.parquet",
        "TEST_PATH": proc / "painel_test.parquet",
        "SCORE_PATH": proc / "painel_score.parquet",
        "DICT_IQR_PATH": art / "dict_iqr.json",
        "MODEL_ARTIFACTS_DIR": art,
        "MODEL_PATH": art / "autoencoder.pt",
        "MODEL_META_PATH": art / "autoencoder_meta.json",
        "CHECKPOINT_PATH": art / "autoencoder_checkpoint.pt",
        "DICT_ACCOUNT_AUTOENCODER_PATH": art / "dict_account_autoencoder.json",
        "DICT_UNIT_AUTOENCODER_PATH": art / "dict_unit_autoencoder.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "autoencoder.csv",
        "OUTPUT_PARQUET_PATH": out / "autoencoder.parquet",
    }
    cfg = replace(autoencoder.AUTOENCODER_CONFIG, epochs=2, batch_size=512, shap_sample=50, anomaly_significance_level=0.05, log_epoch_metrics=False)
    patches = [patch(f"models._autoencoder.{name}", value) for name, value in targets.items()]
    patches += [
        patch("models._autoencoder.AUTOENCODER_CONFIG", cfg),
        patch("models._autoencoder.get_general_logger", return_value=MagicMock()),
        patch("models._autoencoder.get_drift_logger", return_value=MagicMock()),
        patch("models._autoencoder._compute_shap_values_dense", side_effect=_fake_shap_values),
    ]
    return patches


class TestAutoencoderTrainOnly(unittest.TestCase):
    """--train-only sem painel_score e igualdade train-only + score-only vs execucao padrao (runtime sintetico)."""

    @classmethod
    def setUpClass(cls):
        import shutil

        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from _score_only_fixture import build_runtime_root

        cls._rmtree = staticmethod(shutil.rmtree)
        cls._tmp = Path(tempfile.mkdtemp(prefix="autoencoder_rt_"))
        cls._build = staticmethod(lambda name: build_runtime_root(cls._tmp / name, n_train=900, n_test=300, n_score=200))

    @classmethod
    def tearDownClass(cls):
        cls._rmtree(cls._tmp, ignore_errors=True)

    def _main(self, root: Path, **kwargs: Any) -> None:
        from contextlib import ExitStack

        with ExitStack() as stack:
            for p in _ae_runtime_patches(root):
                stack.enter_context(p)
            autoencoder.main(**kwargs)

    def test_train_only_without_score_panel(self):
        root = self._build("train_only")
        (root / "input" / "processed" / "painel_score.parquet").unlink()
        self._main(root, train_only=True)
        art = root / "model_artifacts"
        for name in ("autoencoder.pt", "autoencoder_meta.json", "dict_account_autoencoder.json", "dict_unit_autoencoder.json"):
            self.assertTrue((art / name).exists(), name)
        self.assertFalse((root / "output" / "autoencoder.parquet").exists())
        meta_text = (art / "autoencoder_meta.json").read_text(encoding="utf-8")
        self.assertNotIn("painel_score", meta_text)
        self.assertNotIn("score_rows", meta_text)

    def test_train_only_then_score_only_matches_default(self):
        default_root = self._build("default_run")
        split_root = self._build("split_run")
        self._main(default_root)
        self._main(split_root, train_only=True)
        self.assertFalse((split_root / "output" / "autoencoder.parquet").exists())
        self._main(split_root, score_only=True)
        expected = pd.read_parquet(default_root / "output" / "autoencoder.parquet")
        actual = pd.read_parquet(split_root / "output" / "autoencoder.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(
            (split_root / "output" / "autoencoder.csv").read_bytes(),
            (default_root / "output" / "autoencoder.csv").read_bytes(),
        )


class TestAutoencoderRecalibrateNoop(unittest.TestCase):
    """--recalibrate e no-op por paridade (Autoencoder nao usa contamination): mensagem + evento JSON, sem ler entradas."""

    def test_recalibrate_is_noop_without_reading_panels_or_artifacts(self):
        import contextlib
        import io
        from unittest.mock import MagicMock as _MagicMock

        forbidden = AssertionError("--recalibrate nao deve ler paineis nem artefatos")
        stdout = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("models._autoencoder.get_general_logger", return_value=_MagicMock()))
            log_mock = stack.enter_context(patch("models._autoencoder.log_execution_event"))
            for target in ('models._autoencoder.train_pipeline', 'models._autoencoder.score_pipeline', 'models._autoencoder.torch.load'):
                stack.enter_context(patch(target, side_effect=forbidden))
            stack.enter_context(patch("builtins.open", side_effect=forbidden))
            stack.enter_context(patch("pandas.read_parquet", side_effect=forbidden))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            autoencoder.main(recalibrate=True)
        out = stdout.getvalue()
        self.assertIn("Modo: recalibrate. Autoencoder nao usa contamination (limite: quantil 1 - anomaly_significance_level = 0.995", out)
        self.assertIn("nada a fazer.", out)
        self.assertEqual(log_mock.call_count, 1)
        self.assertEqual(log_mock.call_args.kwargs["process_step"], "recalibrate - sem contamination (no-op)")
        self.assertIn("nao usa contamination", log_mock.call_args.kwargs["result"])

    def test_recalibrate_is_mutually_exclusive(self):
        for kwargs in ({"score_only": True}, {"train_only": True}, {"score_only": True, "train_only": True}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                autoencoder.main(recalibrate=True, **kwargs)

    def test_cli_recalibrate_conflicts_with_other_modes(self):
        import subprocess
        import sys

        script = Path(__file__).resolve().parents[1] / "src" / "models" / "_autoencoder.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--recalibrate", "--score-only"], capture_output=True, text=True, timeout=300
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--recalibrate", proc.stderr)


def _import_real_shap():
    """Importa o shap real (este arquivo troca ``shap`` por um MagicMock) e devolve ``(modulo, restaurar)``; ``restaurar()``
    devolve ao sys.modules as entradas originais. ``(None, restaurar)`` se o shap nao estiver instalado."""
    saved = {name: mod for name, mod in sys.modules.items() if name == "shap" or name.startswith("shap.")}
    for name in saved:
        del sys.modules[name]

    def _restore() -> None:
        for name in [n for n in sys.modules if n == "shap" or n.startswith("shap.")]:
            del sys.modules[name]
        sys.modules.update(saved)

    try:
        import shap as real_shap
    except ImportError:
        return None, _restore
    return real_shap, _restore


def _simulate_lr_schedule(val_losses: list[float], lr: float, factor: float, scheduler_patience: int, early_stopping_patience: int) -> tuple[list[float], int | None]:
    """Mesma logica de scheduler + early stopping dos loops de treino: devolve o LR com que cada epoca treinou e a epoca de parada."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=factor, patience=scheduler_patience)
    best, bad, lrs = float("inf"), 0, []
    for epoch, val in enumerate(val_losses, 1):
        lrs.append(float(optimizer.param_groups[0]["lr"]))
        scheduler.step(val)
        if val < best:
            best, bad = val, 0
        else:
            bad += 1
        if bad >= early_stopping_patience:
            return lrs, epoch
    return lrs, None


class TestAutoencoderRound6(unittest.TestCase):
    """Auditoria rodada 6: vocabulario contiguo (14), checkpoint apagado so apos persistir + escrita atomica (22),
    SHAP vetorizado equivalente ao shap.GradientExplainer (31) e paciencia do early stopping (38)."""

    def test_vocab_indices_contiguous_when_oov_token_sorts_before(self):
        """Evidencia vocab_gap.py: conta ausente (token OOV) + conta alfanumerica > 'OOV' abria buraco e indice == len(vocab)."""
        for accounts in (["11101", None, "21101"], ["11101", None, "P2101"], ["11101", "P2101"]):
            with self.subTest(accounts=accounts):
                df = pd.DataFrame({"no_conta_5d": accounts, "area_depto": ["A", "B", "C"][: len(accounts)]})
                av, uv = autoencoder._build_vocabs_from_train(df)
                self.assertEqual(sorted(av.values()), list(range(len(av))))
                self.assertEqual(sorted(uv.values()), list(range(len(uv))))
                self.assertEqual(av["OOV"], 0)
                idx = autoencoder._map_category_to_index(df["no_conta_5d"], av, fill_auto=False)
                self.assertLess(int(idx.max()), len(av))
                torch.nn.Embedding(len(av), 3)(torch.from_numpy(idx))  # sem IndexError

    def test_expected_gradients_matches_shap_gradient_explainer(self):
        """SHAP vetorizado == shap.GradientExplainer (mesmos blocos de alvos e sementes): diferenca relativa <= 1e-6
        (tolerancia documentada; identico bit a bit nas medicoes) e mesmo estado final do RNG global do numpy."""
        real_shap, restore = _import_real_shap()
        try:
            if real_shap is None:
                self.skipTest("shap nao instalado")
            torch.manual_seed(3)
            model = autoencoder.Autoencoder(7, 5, 4, [16, 8], 6, 0.2).eval()
            rng = np.random.default_rng(0)
            background = rng.standard_normal((40, model.input_dim)).astype(np.float32)
            target = (rng.standard_normal((23, model.input_dim)) * 2).astype(np.float32)
            batch_size = 7  # 4 blocos (7, 7, 7, 2): 4 sementes sorteadas do RNG global, como no shap
            np.random.seed(11)
            explainer = real_shap.GradientExplainer(autoencoder.ReconstructionErrorDenseModel(model), torch.from_numpy(background))
            ref = np.concatenate(
                [np.asarray(explainer.shap_values(torch.from_numpy(target[s : s + batch_size])))[..., 0] for s in range(0, len(target), batch_size)]
            ).astype(np.float32)
            state_ref = np.random.get_state()[1].copy()
            np.random.seed(11)
            vec = autoencoder._compute_shap_values_dense(model, background, target, batch_size, torch.device("cpu"))
            state_vec = np.random.get_state()[1].copy()
        finally:
            restore()
        self.assertEqual(vec.shape, ref.shape)
        self.assertEqual(vec.dtype, np.float32)
        rel = float(np.abs(vec.astype(np.float64) - ref).max() / np.abs(ref).max())
        self.assertLessEqual(rel, 1e-6)
        np.testing.assert_array_equal(state_vec, state_ref)

    def test_expected_gradients_is_batch_invariant(self):
        """Lotes de gradiente de tamanhos diferentes (1 alvo ou todos) dao o mesmo resultado (so desempenho)."""
        torch.manual_seed(0)
        model = autoencoder.Autoencoder(7, 5, 4, [16, 8], 6, 0.0).eval()
        wrapped = autoencoder.ReconstructionErrorDenseModel(model)
        rng = np.random.default_rng(1)
        background = torch.from_numpy(rng.standard_normal((30, model.input_dim)).astype(np.float32))
        target = rng.standard_normal((9, model.input_dim)).astype(np.float32)
        np.random.seed(5)
        small = autoencoder._expected_gradients(wrapped, background, target, torch.device("cpu"), nsamples=50, grad_batch_samples=50)
        np.random.seed(5)
        large = autoencoder._expected_gradients(wrapped, background, target, torch.device("cpu"), nsamples=50, grad_batch_samples=10_000)
        self.assertLessEqual(float(np.abs(small - large).max() / np.abs(small).max()), 1e-6)

    def test_atomic_write_json_keeps_previous_file_on_failure(self):
        """Escrita atomica: falha no meio do json.dump nao trunca o arquivo anterior nem deixa o temporario."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meta.json"
            autoencoder._atomic_write_json(path, {"a": 1})
            with self.assertRaises(TypeError):
                autoencoder._atomic_write_json(path, {"a": object()})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"a": 1})
            self.assertEqual([p.name for p in Path(tmpdir).iterdir()], ["meta.json"])
            model_path = Path(tmpdir) / "model.pt"
            autoencoder._atomic_torch_save({"x": 1}, model_path)
            self.assertEqual(torch.load(model_path, weights_only=False), {"x": 1})

    def test_train_autoencoder_does_not_train_after_exhausted_patience_on_resume(self):
        """Checkpoint de treino ja parado por early stopping (falha depois do treino): retomar nao treina novas epocas."""
        cfg = replace(
            autoencoder.AUTOENCODER_CONFIG, epochs=10, batch_size=64, train_num_workers=0, batch_progress=False,
            log_epoch_metrics=False, early_stopping_patience=1, learning_rate=0.0, noise_fraction_train=0.0, noise_std=0.0,
        )
        x, acc, unit = TestAutoencoder._synthetic_accounts(128, 0)
        xv, accv, unitv = TestAutoencoder._synthetic_accounts(64, 1)
        with tempfile.TemporaryDirectory() as tmpdir, patch("models._autoencoder.CHECKPOINT_PATH", Path(tmpdir) / "ckpt.pt"), patch("models._autoencoder.log_execution_event"):
            torch.manual_seed(0)
            first = autoencoder._train_autoencoder(autoencoder.Autoencoder(7, 6, 3, [8], 3, 0.0), x, acc, unit, xv, accv, unitv, cfg, torch.device("cpu"), logger=object())
            self.assertEqual(first["epochs_ran"], 2)  # lr 0: sem melhora na epoca 2 -> para com patience 1
            self.assertTrue((Path(tmpdir) / "ckpt.pt").exists())
            torch.manual_seed(1)
            again = autoencoder._train_autoencoder(autoencoder.Autoencoder(7, 6, 3, [8], 3, 0.0), x, acc, unit, xv, accv, unitv, cfg, torch.device("cpu"), logger=object())
        self.assertEqual(again["epochs_ran"], first["epochs_ran"])
        self.assertEqual(again["history"], first["history"])

    def test_early_stopping_patience_leaves_epochs_with_reduced_lr(self):
        """Item 38: early_stopping_patience >= scheduler_patience + 2 -> ao menos 2 epocas treinam com LR reduzido antes de parar."""
        cfg = autoencoder.AUTOENCODER_CONFIG
        self.assertGreaterEqual(cfg.early_stopping_patience, cfg.scheduler_patience + 2)
        lrs, stop = _simulate_lr_schedule([1.0] + [2.0] * 30, cfg.learning_rate, cfg.scheduler_factor, cfg.scheduler_patience, cfg.early_stopping_patience)
        self.assertEqual(stop, 1 + cfg.early_stopping_patience)
        self.assertGreaterEqual(sum(lr < cfg.learning_rate for lr in lrs), 2)
        # Com a paciencia antiga igual a do scheduler + 1 nenhuma epoca treinaria com LR reduzido.
        lrs_old, _ = _simulate_lr_schedule([1.0] + [2.0] * 30, cfg.learning_rate, cfg.scheduler_factor, cfg.scheduler_patience, cfg.scheduler_patience + 1)
        self.assertEqual(sum(lr < cfg.learning_rate for lr in lrs_old), 0)


class TestAutoencoderCheckpointLifecycle(unittest.TestCase):
    """Item 22: o checkpoint so e apagado depois de _persist_model concluir; falha na persistencia permite retomar."""

    def test_checkpoint_survives_persist_failure_and_is_removed_after_success(self):
        import shutil

        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from _score_only_fixture import build_runtime_root
        from contextlib import ExitStack

        tmp = Path(tempfile.mkdtemp(prefix="autoencoder_ckpt_"))
        try:
            root = build_runtime_root(tmp / "rt", n_train=900, n_test=300, n_score=200)
            art = root / "model_artifacts"
            with ExitStack() as stack:
                for p in _ae_runtime_patches(root):
                    stack.enter_context(p)
                stack.enter_context(patch("models._autoencoder._persist_model", side_effect=OSError("disco cheio")))
                with self.assertRaises(OSError):
                    autoencoder.main(train_only=True)
            self.assertTrue((art / "autoencoder_checkpoint.pt").exists(), "checkpoint apagado antes de persistir o artefato")
            self.assertFalse((art / "autoencoder.pt").exists())
            checkpoint = torch.load(art / "autoencoder_checkpoint.pt", map_location="cpu", weights_only=False)
            with ExitStack() as stack:
                for p in _ae_runtime_patches(root):
                    stack.enter_context(p)
                train_mock = stack.enter_context(patch("models._autoencoder._train_autoencoder", wraps=autoencoder._train_autoencoder))
                autoencoder.main(train_only=True)
            self.assertEqual(train_mock.call_count, 1)
            self.assertFalse((art / "autoencoder_checkpoint.pt").exists())
            meta = json.loads((art / "autoencoder_meta.json").read_text(encoding="utf-8"))
            # Retomado do checkpoint: nenhuma epoca nova, historico identico ao gravado antes da falha.
            self.assertEqual([h["val_loss"] for h in meta["train"]["history"]], [h["val_loss"] for h in checkpoint["history"]])
            self.assertEqual(meta["score_only_schema_version"], autoencoder.SCORE_ONLY_SCHEMA_VERSION)
            self.assertEqual([p.name for p in art.iterdir() if p.name.endswith(".tmp")], [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



