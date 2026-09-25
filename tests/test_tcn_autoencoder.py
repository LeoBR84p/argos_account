import sys
import tempfile
import unittest
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

sys.modules.setdefault("shap", MagicMock())
from models import _tcnautoencoder as tcn


def _write_dataset(tmp: Path, scalar: np.ndarray, account: np.ndarray, unit: np.ndarray, spec: "tcn.SlidingWindowSpec", prefix: str = "ds") -> "tcn.SlidingWindowDataset":
    """SlidingWindowDataset real (arquivos .npy em ``tmp``) para os testes de treino e de erro por linha."""
    scalar_ref = tcn._write_dense_matrix(tmp / f"{prefix}_scalar.npy", np.ascontiguousarray(scalar, dtype=np.float32))
    account_ref = tcn._write_index_vector(tmp / f"{prefix}_acc.npy", np.asarray(account, dtype=np.int64))
    unit_ref = tcn._write_index_vector(tmp / f"{prefix}_unit.npy", np.asarray(unit, dtype=np.int64))
    return tcn.SlidingWindowDataset(scalar_ref, account_ref, unit_ref, spec)


def _release(*datasets: "tcn.SlidingWindowDataset") -> None:
    """Libera os handles mmap antes da limpeza do diretorio temporario (Windows)."""
    for ds in datasets:
        ds._scalar_matrix_cache = None
        ds._account_idx_cache = None
        ds._unit_idx_cache = None


def _single_group_dataset(tmp: Path, n_rows: int = 6, seq: int = 3, scalar_dim: int = 2, seed: int = 0) -> "tcn.SlidingWindowDataset":
    """Um grupo com ``n_rows`` linhas ja ordenadas (linha i = posicao i)."""
    rng = np.random.default_rng(seed)
    scalar = rng.normal(0.0, 1.0, (n_rows, scalar_dim)).astype(np.float32)
    ones = np.ones(n_rows, dtype=np.int64)
    spec = tcn.SlidingWindowSpec(
        sorted_row_idx=np.arange(n_rows, dtype=np.int64),
        endpoint_sorted_pos=np.arange(seq - 1, n_rows, dtype=np.int64),
        endpoint_row_idx=np.arange(seq - 1, n_rows, dtype=np.int64),
        sequence_length=seq,
    )
    return _write_dataset(tmp, scalar, ones, ones, spec)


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


class _ZeroReconModel(tcn.nn.Module):
    """Modelo stub: reconstrucao identicamente zero, logo o erro de um passo e a media de x^2 nesse passo."""

    def forward(self, scalar_seq, account_seq, unit_seq):
        _ = account_seq, unit_seq
        return tcn.torch.zeros_like(scalar_seq), scalar_seq


class TestTcnAutoencoder(unittest.TestCase):
    def test_normalize_series(self):
        """Verifica mapeamento vetorizado de categoria nula e vazia para AUTO/OOV no TCN."""
        s = pd.Series([None, " ", " AB ", np.nan])
        self.assertEqual(tcn._normalize_series(s, True).tolist(), ["AUTO", "AUTO", "AB", "AUTO"])
        self.assertEqual(tcn._normalize_series(s, False).tolist(), ["OOV", "OOV", "AB", "OOV"])

    def test_to_float32_feature(self):
        """Verifica limpeza de NaN e infinitos em vetor float32 no TCN."""
        s = pd.Series([1.0, np.nan, np.inf, -np.inf])
        out = tcn._to_float32_feature(s, fill_value=-3.0)
        self.assertEqual(out.dtype, np.float32)
        assert_array_almost_equal(out, np.array([1.0, -3.0, -3.0, -3.0], dtype=np.float32), decimal=4)

    def test_prepare_scalar_matrix(self):
        """Verifica shape escalar do TCN com clipping e dados finitos."""
        df = pd.DataFrame(
            {
                "mont_mi_z": [1e9, np.nan],
                "tipo_doc_hot": [1, 0],
                "sin_data": [0.1, 0.2],
                "cos_data": [0.3, 0.4],
                "dias_ultimo": [1, np.nan],
                "e_primeiro": [1, 0],
                "log1p_var_median_3m": [0.5, 0.6],
            }
        )
        m, names = tcn._prepare_scalar_matrix(df)
        self.assertEqual(m.shape, (2, 7))
        self.assertEqual(len(names), 7)
        self.assertTrue(np.isfinite(m).all())

    def test_build_vocabs_from_train(self):
        """Verifica vocabulos com OOV no indice zero e AUTO no vocab de unidade."""
        df = pd.DataFrame({"no_conta_5d": ["10000", "20000"], "area_depto": ["A", None]})
        av, uv = tcn._build_vocabs_from_train(df)
        self.assertEqual(av["OOV"], 0)
        self.assertEqual(uv["OOV"], 0)
        self.assertIn("AUTO", uv)

    def test_map_category_to_index(self):
        """Verifica mapeamento de categorias para indices no TCN."""
        vocab = {"OOV": 0, "AUTO": 1, "A": 2}
        s = pd.Series(["A", "X", None])
        out = tcn._map_category_to_index(s, vocab, fill_auto=True)
        assert_array_almost_equal(out, np.array([2, 0, 1], dtype=np.int64), decimal=0)

    def test_calibrate_threshold(self):
        """Verifica calibracao por quantil e retorno infinito para entrada vazia."""
        vals = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        q = tcn._calibrate_threshold(vals, anomaly_significance_level=0.5)
        self.assertAlmostEqual(q, 1.5, places=4)
        self.assertEqual(tcn._calibrate_threshold(np.array([], dtype=np.float32), 0.005), float("inf"))

    def test_compute_degree_stats(self):
        """Verifica estatisticas de grau para vetor conhecido e para vetor vazio."""
        stats = tcn._compute_degree_stats(np.array([1.0, 2.0, 3.0], dtype=np.float64))
        self.assertAlmostEqual(stats["p50"], 2.0, places=4)
        empty = tcn._compute_degree_stats(np.array([], dtype=np.float64))
        self.assertEqual(empty["count"], 0.0)

    def test_build_sliding_windows(self):
        """Verifica geracao de janelas com exclusao de grupos curtos e endpoints consistentes."""
        empty = tcn._build_sliding_windows(pd.DataFrame(), sequence_length=3)
        self.assertEqual(empty.count, 0)

        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4", "5"],
                "emp": ["E1", "E1", "E1", "E2", "E2"],
                "no_conta_5d": ["11111", "11111", "11111", "22222", "22222"],
                "area_depto": ["A", "A", "A", "B", "B"],
                "data_lancto": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-01", "2024-01-02"]),
            }
        )
        spec = tcn._build_sliding_windows(df, sequence_length=3)
        self.assertEqual(spec.count, 1)
        self.assertEqual(len(spec.endpoint_sorted_pos), len(spec.endpoint_row_idx))

    def test_build_global_reference_stats(self):
        """Verifica media e mediana globais com fallback para base sem valores validos."""
        avg, med = tcn._build_global_reference_stats(pd.DataFrame({"mont_mi": [10.0, 20.0]}))
        self.assertAlmostEqual(avg, 15.0, places=4)
        self.assertAlmostEqual(med, 15.0, places=4)
        avg0, med0 = tcn._build_global_reference_stats(pd.DataFrame({"mont_mi": [np.nan]}))
        self.assertEqual(avg0, 0.0)
        self.assertEqual(med0, 0.0)

    def test_compute_shap_values_temporal(self):
        """Verifica que SHAP temporal retorna agregacao por feature e pico por timestep."""

        class DummyModel(tcn.TcnAutoencoder):
            scalar_dim = 2

            def __init__(self):
                tcn.nn.Module.__init__(self)

            def eval(self):
                return self

            def forward_dense(self, x_full_seq):
                return x_full_seq[:, :, : self.scalar_dim]

        arr = np.array(
            [
                [[1.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [3.0, 3.0, 3.0, 3.0]],
            ],
            dtype=np.float32,
        )

        background_np = np.zeros((2, 3, 4), dtype=np.float32)
        target_np = np.zeros((2, 3, 4), dtype=np.float32)

        with patch.object(tcn, "_expected_gradients", side_effect=lambda wrapped, background, target, device: arr):
            shap_values, peak_timestep, peak_contribution = tcn._compute_shap_values_temporal(
                DummyModel(),
                background_np,
                target_np,
                batch_size=16,
                device=tcn.torch.device("cpu"),
            )

        self.assertEqual(shap_values.shape, (2, 4))
        assert_array_almost_equal(peak_timestep, np.array([1, 2], dtype=np.int32), decimal=0)
        assert_array_almost_equal(peak_contribution, np.array([2.0, 3.0], dtype=np.float32), decimal=4)

    # ------------------------------------------------------------------
    # Preproc-cache helpers
    # ------------------------------------------------------------------

    def _make_spec(self, n: int = 5, seq: int = 3) -> tcn.SlidingWindowSpec:
        """Build a minimal SlidingWindowSpec for test purposes."""
        return tcn.SlidingWindowSpec(
            sorted_row_idx=np.arange(n, dtype=np.int64),
            endpoint_sorted_pos=np.arange(seq - 1, n, dtype=np.int64),
            endpoint_row_idx=np.arange(seq - 1, n, dtype=np.int64),
            sequence_length=seq,
        )

    def test_save_and_load_windows_npz(self):
        """Verifica round-trip de SlidingWindowSpec via .npz."""
        spec = self._make_spec()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_windows.npz"
            tcn._save_windows_npz(path, spec)
            loaded = tcn._load_windows_npz(path, spec.sequence_length)
        assert_array_almost_equal(spec.sorted_row_idx, loaded.sorted_row_idx, decimal=0)
        assert_array_almost_equal(spec.endpoint_sorted_pos, loaded.endpoint_sorted_pos, decimal=0)
        assert_array_almost_equal(spec.endpoint_row_idx, loaded.endpoint_row_idx, decimal=0)
        self.assertEqual(loaded.sequence_length, spec.sequence_length)

    def test_reconstruct_dense_ref(self):
        """Verifica reconstrucao de DenseMatrixRef a partir de .npy existente."""
        matrix = np.random.rand(4, 3).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            np.save(tmppath / "mymodel_dense.npy", matrix)
            with patch.object(tcn, "MODEL_ARTIFACTS_DIR", tmppath):
                ref = tcn._reconstruct_dense_ref("mymodel")
        self.assertEqual(ref.shape, (4, 3))
        self.assertEqual(ref.feature_dim, 3)

    def test_reconstruct_index_ref(self):
        """Verifica reconstrucao de IndexVectorRef a partir de .npy existente."""
        vec = np.arange(6, dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            np.save(tmppath / "myidx.npy", vec)
            with patch.object(tcn, "MODEL_ARTIFACTS_DIR", tmppath):
                ref = tcn._reconstruct_index_ref("myidx")
        self.assertEqual(ref.shape, (6,))

    def test_compute_data_fingerprint_determinism_and_sensitivity(self):
        """Verifica que fingerprint e deterministico e muda ao alterar parametros."""
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class FakeCfg:
            sequence_length: int = 12
            standardize_features: bool = True

        with tempfile.TemporaryDirectory() as tmpdir:
            tp = Path(tmpdir)
            f1 = tp / "train.parquet"
            f2 = tp / "test.parquet"
            f3 = tp / "score.parquet"
            for f in (f1, f2, f3):
                f.write_bytes(b"x")
            with (
                patch.object(tcn, "TRAIN_PATH", f1),
                patch.object(tcn, "TEST_PATH", f2),
                patch.object(tcn, "SCORE_PATH", f3),
            ):
                cfg = FakeCfg(sequence_length=12)
                fp1 = tcn._compute_data_fingerprint(cfg)
                fp2 = tcn._compute_data_fingerprint(cfg)
                self.assertEqual(fp1, fp2, "fingerprint deve ser deterministico")

                cfg2 = FakeCfg(sequence_length=24)
                fp3 = tcn._compute_data_fingerprint(cfg2)
                self.assertNotEqual(fp1, fp3, "fingerprint deve mudar com sequence_length diferente")

                cfg3 = FakeCfg(sequence_length=12, standardize_features=False)
                fp4 = tcn._compute_data_fingerprint(cfg3)
                self.assertNotEqual(fp1, fp4, "fingerprint deve mudar com standardize_features diferente")

                with patch.object(tcn, "FEATURE_ABS_CLIP", 12345.0):
                    fp5 = tcn._compute_data_fingerprint(cfg)
                self.assertNotEqual(fp1, fp5, "fingerprint deve mudar com FEATURE_ABS_CLIP diferente")

                # O cache de treino/teste nao depende do painel_score: novo score (ou score ausente) nao o invalida.
                f3.write_bytes(b"novo painel_score com outro tamanho")
                self.assertEqual(tcn._compute_data_fingerprint(cfg), fp1)
                f3.unlink()
                self.assertEqual(tcn._compute_data_fingerprint(cfg), fp1)
                f1.write_bytes(b"novo painel_train")
                self.assertNotEqual(tcn._compute_data_fingerprint(cfg), fp1, "fingerprint deve mudar com painel_train diferente")

    def test_save_and_load_preproc_cache_roundtrip(self):
        """Verifica round-trip completo do cache de preprocessamento."""
        spec = self._make_spec()
        account_vocab = {"OOV": 0, "10001": 1}
        unit_vocab = {"OOV": 0, "AUTO": 1, "A": 2}
        names = ["mont_mi_z", "tipo_doc_hot"]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            cache_path = tmppath / "cache.json"
            train_npz = tmppath / "train.npz"
            test_npz = tmppath / "test.npz"
            score_npz = tmppath / "score.npz"

            # 6 .npy de train/test (o cache nao tem mais arquivos do painel_score) + legados de score da versao 3
            for name in (
                "tcnautoencoder_train_scalar_dense",
                "tcnautoencoder_test_scalar_dense",
                "tcnautoencoder_score_scalar_dense",
            ):
                np.save(tmppath / f"{name}.npy", np.zeros((2, 2), dtype=np.float32))
            for name in (
                "tcnautoencoder_train_account_idx",
                "tcnautoencoder_test_account_idx",
                "tcnautoencoder_score_account_idx",
                "tcnautoencoder_train_unit_idx",
                "tcnautoencoder_test_unit_idx",
                "tcnautoencoder_score_unit_idx",
            ):
                np.save(tmppath / f"{name}.npy", np.zeros((2,), dtype=np.int64))
            score_npz.write_bytes(b"legado")

            with (
                patch.object(tcn, "MODEL_ARTIFACTS_DIR", tmppath),
                patch.object(tcn, "PREPROC_CACHE_PATH", cache_path),
                patch.object(tcn, "TRAIN_WINDOWS_NPZ_PATH", train_npz),
                patch.object(tcn, "TEST_WINDOWS_NPZ_PATH", test_npz),
                patch.object(tcn, "SCORE_WINDOWS_NPZ_PATH", score_npz),
            ):
                short_stats = {"test": {"groups_total": 3, "groups_excluded": 1, "rows_total": 50, "rows_excluded": 2}}
                tcn._save_preproc_cache(
                    "fp_abc", account_vocab, unit_vocab, names,
                    short_stats, 5.0, 3.5,
                    spec, spec,
                )
                result = tcn._load_preproc_cache("fp_abc")
            leftovers = sorted(p.name for p in tmppath.iterdir() if "score" in p.name)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["account_vocab"], account_vocab)
        self.assertEqual(result["unit_vocab"], unit_vocab)
        self.assertEqual(result["scalar_feature_names"], names)
        self.assertNotIn("score_len", result)
        self.assertEqual(set(result["short_group_stats"]), {"test"})
        self.assertEqual(result["short_group_stats"]["test"]["rows_excluded"], 2)
        self.assertEqual(leftovers, [], "arquivos de score do cache legado devem ser removidos")
        self.assertEqual(result["cache_version"], tcn.PREPROC_CACHE_VERSION)
        self.assertAlmostEqual(result["global_avg"], 5.0)
        self.assertAlmostEqual(result["global_median"], 3.5)

    def test_load_preproc_cache_returns_none_on_fingerprint_mismatch(self):
        """Verifica que cache invalido e descartado se fingerprint diferir."""
        spec = self._make_spec()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            cache_path = tmppath / "cache.json"
            train_npz = tmppath / "train.npz"
            test_npz = tmppath / "test.npz"
            score_npz = tmppath / "score.npz"
            for name in (
                "tcnautoencoder_train_scalar_dense",
                "tcnautoencoder_test_scalar_dense",
                "tcnautoencoder_score_scalar_dense",
            ):
                np.save(tmppath / f"{name}.npy", np.zeros((2, 2), dtype=np.float32))
            for name in (
                "tcnautoencoder_train_account_idx",
                "tcnautoencoder_test_account_idx",
                "tcnautoencoder_score_account_idx",
                "tcnautoencoder_train_unit_idx",
                "tcnautoencoder_test_unit_idx",
                "tcnautoencoder_score_unit_idx",
            ):
                np.save(tmppath / f"{name}.npy", np.zeros((2,), dtype=np.int64))
            with (
                patch.object(tcn, "MODEL_ARTIFACTS_DIR", tmppath),
                patch.object(tcn, "PREPROC_CACHE_PATH", cache_path),
                patch.object(tcn, "TRAIN_WINDOWS_NPZ_PATH", train_npz),
                patch.object(tcn, "TEST_WINDOWS_NPZ_PATH", test_npz),
                patch.object(tcn, "SCORE_WINDOWS_NPZ_PATH", score_npz),
            ):
                tcn._save_preproc_cache(
                    "fp_original", {}, {}, [],
                    {}, 0.0, 0.0,
                    spec, spec,
                )
                result = tcn._load_preproc_cache("fp_diferente")
                self.assertIsNone(result)
                # Cache de versao anterior (sem cache_version) e descartado mesmo com o fingerprint certo.
                old = json.loads(cache_path.read_text(encoding="utf-8"))
                old.pop("cache_version")
                cache_path.write_text(json.dumps(old), encoding="utf-8")
                self.assertIsNone(tcn._load_preproc_cache("fp_original"))
        self.assertIsNone(result)

    def test_load_preproc_cache_returns_none_when_missing(self):
        """Verifica que load retorna None quando o arquivo de cache nao existe."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            with (
                patch.object(tcn, "MODEL_ARTIFACTS_DIR", tmppath),
                patch.object(tcn, "PREPROC_CACHE_PATH", tmppath / "cache.json"),
                patch.object(tcn, "TRAIN_WINDOWS_NPZ_PATH", tmppath / "t.npz"),
                patch.object(tcn, "TEST_WINDOWS_NPZ_PATH", tmppath / "v.npz"),
                patch.object(tcn, "SCORE_WINDOWS_NPZ_PATH", tmppath / "s.npz"),
            ):
                result = tcn._load_preproc_cache("any_fp")
        self.assertIsNone(result)

    def _make_checkpoint_path(self, tmpdir: str) -> Path:
        """Create a dummy checkpoint file (empty) so .exists() returns True."""
        p = Path(tmpdir) / "checkpoint.pt"
        p.touch()
        return p

    def _checkpoint_payload(self, epoch: int = 5, lr: float = 1e-4, has_history: bool = True) -> dict:
        return {
            "epoch": epoch,
            "best_val_loss": 0.05,
            "history": [{"train_loss": 0.1, "val_loss": 0.05}] if has_history else [],
            "optimizer_state_dict": {"param_groups": [{"lr": lr}]},
            "created_at": "2026-01-01T00:00:00",
        }

    def test_prompt_checkpoint_resume_no_checkpoint(self):
        """Verifica retorno False quando nenhum checkpoint existe."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "no_checkpoint.pt"
            with patch.object(tcn, "CHECKPOINT_PATH", missing):
                result = tcn._prompt_checkpoint_resume()
        self.assertFalse(result)

    def test_prompt_checkpoint_resume_user_says_no(self):
        """Verifica retorno False quando usuario responde 'n'."""
        payload = self._checkpoint_payload()
        with tempfile.TemporaryDirectory() as tmpdir:
            chkpt_path = self._make_checkpoint_path(tmpdir)
            with (
                patch.object(tcn, "CHECKPOINT_PATH", chkpt_path),
                patch.object(tcn.torch, "load", return_value=payload),
                patch("sys.stdin") as mock_stdin,
                patch("builtins.input", return_value="n"),
            ):
                mock_stdin.isatty.return_value = True
                result = tcn._prompt_checkpoint_resume()
        self.assertFalse(result)

    def test_prompt_checkpoint_resume_user_says_yes(self):
        """Verifica retorno True quando usuario pressiona Enter (padrao Y)."""
        payload = self._checkpoint_payload(epoch=3, lr=7e-4)
        with tempfile.TemporaryDirectory() as tmpdir:
            chkpt_path = self._make_checkpoint_path(tmpdir)
            with (
                patch.object(tcn, "CHECKPOINT_PATH", chkpt_path),
                patch.object(tcn.torch, "load", return_value=payload),
                patch("sys.stdin") as mock_stdin,
                patch("builtins.input", return_value=""),
            ):
                mock_stdin.isatty.return_value = True
                result = tcn._prompt_checkpoint_resume()
        self.assertTrue(result)

    def test_prompt_checkpoint_resume_non_interactive(self):
        """Verifica retorno True automatico em execucao sem TTY."""
        payload = self._checkpoint_payload(epoch=1, lr=1e-3, has_history=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            chkpt_path = self._make_checkpoint_path(tmpdir)
            with (
                patch.object(tcn, "CHECKPOINT_PATH", chkpt_path),
                patch.object(tcn.torch, "load", return_value=payload),
                patch("sys.stdin") as mock_stdin,
            ):
                mock_stdin.isatty.return_value = False
                result = tcn._prompt_checkpoint_resume()
        self.assertTrue(result)

    def test_sliding_window_dataset_collate_and_materialize(self):
        """Cobre caminhos de materializacao e collation do dataset temporal."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            scalar = np.arange(20, dtype=np.float32).reshape(10, 2)
            idx = np.arange(10, dtype=np.int64)
            np.save(tmp / "scalar.npy", scalar)
            np.save(tmp / "acc.npy", idx)
            np.save(tmp / "unit.npy", idx)

            spec = tcn.SlidingWindowSpec(
                sorted_row_idx=np.arange(10, dtype=np.int64),
                endpoint_sorted_pos=np.array([2, 3, 4], dtype=np.int64),
                endpoint_row_idx=np.array([2, 3, 4], dtype=np.int64),
                sequence_length=3,
            )
            ds = tcn.SlidingWindowDataset(
                tcn.DenseMatrixRef(tmp / "scalar.npy", scalar.shape, str(scalar.dtype)),
                tcn.IndexVectorRef(tmp / "acc.npy", idx.shape, str(idx.dtype)),
                tcn.IndexVectorRef(tmp / "unit.npy", idx.shape, str(idx.dtype)),
                spec,
            )

            s_np, a_np, u_np = ds.materialize_by_indices(np.array([0, 1], dtype=np.int64))
            self.assertEqual(s_np.shape, (2, 3, 2))
            self.assertEqual(a_np.shape, (2, 3))
            self.assertEqual(u_np.shape, (2, 3))

            s_t, a_t, u_t = ds.collate_endpoints([2, 3])
            self.assertEqual(tuple(s_t.shape), (2, 3, 2))
            self.assertEqual(tuple(a_t.shape), (2, 3))
            self.assertEqual(tuple(u_t.shape), (2, 3))

            # Release mmap handles before TemporaryDirectory cleanup on Windows.
            ds._scalar_matrix_cache = None
            ds._account_idx_cache = None
            ds._unit_idx_cache = None

    @staticmethod
    def _tiny_cfg(**overrides):
        base = dict(
            epochs=1,
            batch_size=2,
            train_num_workers=0,
            batch_progress=False,
            log_epoch_metrics=False,
            patience=1,
            scheduler_patience=1,
        )
        base.update(overrides)
        return replace(tcn.TCN_AUTOENCODER_CONFIG, **base)

    @staticmethod
    def _tiny_model(dropout: float = 0.0) -> "tcn.TcnAutoencoder":
        return tcn.TcnAutoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            sequence_length=3,
            bottleneck_channels=2,
            bottleneck_time=1,
            kernel_size=3,
            dropout=dropout,
        )

    def test_train_model_and_compute_row_errors_minimal(self):
        """Executa treino minimo do TCN e avalia o erro de reconstrucao por linha (todas as linhas do grupo pontuadas)."""
        cfg = self._tiny_cfg()
        model = self._tiny_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ds = _single_group_dataset(tmp, n_rows=6, seq=3)
            with (
                patch("models._tcnautoencoder.CHECKPOINT_PATH", tmp / "ckpt.pt"),
                patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                patch("models._tcnautoencoder.log_execution_event"),
            ):
                history = tcn._train_model(model, ds, ds, cfg, tcn.torch.device("cpu"), logger=MagicMock(), total_steps=13, resume_from_checkpoint=False)
                errs = tcn._compute_row_errors(model, ds, batch_size=2, num_workers=0, device=tcn.torch.device("cpu"), progress_desc="x")
            _release(ds)

        self.assertEqual(history["epochs_ran"], 1)
        self.assertEqual(history["oov_train_rate"], tcn.OOV_TRAIN_RATE)
        self.assertEqual(len(history["checkpoint_fingerprint"]), 64)
        self.assertEqual(errs.shape, (6,))
        self.assertTrue(np.isfinite(errs).all())

    def test_train_model_resumes_from_checkpoint_with_matching_fingerprint(self):
        """Checkpoint com o mesmo fingerprint (mesmos dados/config/esquema) e retomado: historico vem do checkpoint."""
        cfg = self._tiny_cfg()
        model = self._tiny_model()
        optimizer = tcn.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = tcn.ReduceLROnPlateau(optimizer, mode="min", factor=float(cfg.scheduler_factor), patience=int(cfg.scheduler_patience))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ds = _single_group_dataset(tmp, n_rows=4, seq=3)
            checkpoint_payload = {
                "fingerprint": tcn._checkpoint_fingerprint(model, ds, ds, cfg),
                "epoch": 0,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": 0.1,
                "best_epoch": 1,
                "patience_counter": 0,
                "history": [{"epoch": 1, "train_loss": 0.2, "val_loss": 0.1}],
            }
            ckpt = tmp / "checkpoint.pt"
            tcn.torch.save(checkpoint_payload, ckpt)
            with (
                patch("models._tcnautoencoder.CHECKPOINT_PATH", ckpt),
                patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                patch("models._tcnautoencoder.log_execution_event"),
            ):
                history = tcn._train_model(model, ds, ds, cfg, tcn.torch.device("cpu"), logger=MagicMock(), total_steps=13, resume_from_checkpoint=True)
            _release(ds)

        # epoch 0 concluida no checkpoint e epochs=1: nenhuma epoca nova; historico e best_val vem do checkpoint.
        self.assertEqual(history["epochs_ran"], 1)
        self.assertAlmostEqual(history["history"][0]["train_loss"], 0.2)
        self.assertAlmostEqual(history["best_val_loss"], 0.1)

    def test_train_model_ignores_stale_checkpoint(self):
        """Evidencia t3_tcn: checkpoint de outra execucao (sem fingerprint, best_state zerado, epoca final) e ignorado:
        o treino roda do zero, com aviso no log, e os pesos finais nao sao os zeros do checkpoint."""
        cfg = self._tiny_cfg(epochs=2, patience=5)
        model = self._tiny_model()
        bogus = {k: (tcn.torch.zeros_like(v) if v.dtype.is_floating_point else v) for k, v in model.state_dict().items()}
        optimizer = tcn.AdamW(model.parameters())
        scheduler = tcn.ReduceLROnPlateau(optimizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ds = _single_group_dataset(tmp, n_rows=8, seq=3)
            ckpt = tmp / "checkpoint.pt"
            stale = {
                "epoch": cfg.epochs - 1, "best_val_loss": 1e-9, "best_epoch": 1, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "best_state_dict": bogus, "train_windows": 999999, "val_windows": 1,
            }
            for label, payload in (("sem fingerprint", stale), ("fingerprint diferente", {**stale, "fingerprint": "0" * 64})):
                with self.subTest(label):
                    tcn.torch.save(payload, ckpt)
                    fresh = self._tiny_model()
                    with (
                        patch("models._tcnautoencoder.CHECKPOINT_PATH", ckpt),
                        patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                        patch("models._tcnautoencoder.log_execution_event") as log_mock,
                    ):
                        history = tcn._train_model(fresh, ds, ds, cfg, tcn.torch.device("cpu"), logger=MagicMock(), total_steps=13, resume_from_checkpoint=True)
                    self.assertEqual(history["epochs_ran"], cfg.epochs)
                    self.assertGreater(history["best_val_loss"], 1e-6)
                    weights_zero = all(
                        float(v.abs().sum()) == 0 for k, v in fresh.state_dict().items() if v.dtype.is_floating_point and "running_var" not in k
                    )
                    self.assertFalse(weights_zero)
                    warnings = [c.kwargs["result"] for c in log_mock.call_args_list if "ignorado" in str(c.kwargs.get("result", ""))]
                    self.assertEqual(len(warnings), 1)
                    # O checkpoint so e removido por train_pipeline depois de _persist_model (item 22).
                    self.assertTrue(ckpt.exists(), "checkpoint nao pode ser removido antes de persistir o artefato")
            _release(ds)

    def test_checkpoint_fingerprint_changes_with_data_and_config(self):
        """Fingerprint deterministico; muda com o conteudo das matrizes e com a config de treino, nao com a de execucao."""
        cfg = self._tiny_cfg()
        model = self._tiny_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "a").mkdir()
            (tmp / "b").mkdir()
            ds_a = _single_group_dataset(tmp / "a", n_rows=6, seed=0)
            ds_b = _single_group_dataset(tmp / "b", n_rows=6, seed=1)
            fp = tcn._checkpoint_fingerprint(model, ds_a, ds_a, cfg)
            self.assertEqual(fp, tcn._checkpoint_fingerprint(model, ds_a, ds_a, cfg))
            self.assertNotEqual(fp, tcn._checkpoint_fingerprint(model, ds_b, ds_a, cfg))
            self.assertNotEqual(fp, tcn._checkpoint_fingerprint(model, ds_a, ds_a, replace(cfg, learning_rate=1e-2)))
            self.assertEqual(fp, tcn._checkpoint_fingerprint(model, ds_a, ds_a, replace(cfg, batch_progress=True, score_batch_size=7)))
            _release(ds_a, ds_b)

    def test_apply_oov_dropout_replaces_whole_windows(self):
        """OOV no treino: fracao ~rate das janelas tem todos os passos trocados por OOV; rate 0 e identidade; sorteio reprodutivel."""
        idx = tcn.torch.full((2000, 4), 5, dtype=tcn.torch.long)
        g1 = tcn.torch.Generator().manual_seed(3)
        g2 = tcn.torch.Generator().manual_seed(3)
        out1 = tcn._apply_oov_dropout(idx, 0.1, g1)
        out2 = tcn._apply_oov_dropout(idx, 0.1, g2)
        self.assertTrue(tcn.torch.equal(out1, out2))
        self.assertTrue(tcn.torch.equal(idx, tcn.torch.full((2000, 4), 5, dtype=tcn.torch.long)), "entrada nao pode ser alterada")
        oov_windows = (out1 == tcn.OOV_INDEX).all(dim=1)
        mixed = (out1 == tcn.OOV_INDEX).any(dim=1) & ~oov_windows
        self.assertFalse(bool(mixed.any()))
        self.assertTrue(150 <= int(oov_windows.sum()) <= 250)
        self.assertIs(tcn._apply_oov_dropout(idx, 0.0, g1), idx)

    def test_row_scoring_map_positions(self):
        """Cada linha pontuavel mapeia para a janela em que e o ultimo passo; as primeiras T-1 linhas do grupo para a
        primeira janela do grupo na sua posicao; grupos curtos ficam de fora."""
        df = pd.DataFrame(
            {
                "id": [str(i) for i in range(12)],
                "emp": ["E"] * 12,
                "no_conta_5d": ["A"] * 5 + ["B"] * 2 + ["C"] * 5,
                "area_depto": ["X"] * 12,
                "data_lancto": pd.date_range("2024-01-01", periods=12),
            }
        ).sample(frac=1.0, random_state=1).reset_index(drop=True)
        spec = tcn._build_sliding_windows(df, 3)
        rows, windows, positions = tcn._row_scoring_map(spec)
        self.assertEqual(len(rows), 10)
        self.assertEqual(len(set(rows.tolist())), 10)
        id_of = df["id"].to_numpy()
        # Para cada linha: o id da linha na janela/posicao atribuida e o proprio id.
        window_rows = spec.sorted_row_idx[(spec.endpoint_sorted_pos[windows] - 2) + positions]
        self.assertEqual(id_of[window_rows].tolist(), id_of[rows].tolist())
        by_id = {id_of[r]: (int(w), int(p)) for r, w, p in zip(rows, windows, positions)}
        self.assertEqual(by_id["0"][1], 0)
        self.assertEqual(by_id["1"][1], 1)
        self.assertEqual(by_id["0"][0], by_id["2"][0])
        self.assertEqual(by_id["4"][1], 2)
        self.assertNotIn("5", by_id)
        self.assertNotIn("6", by_id)
        w, p = tcn._row_window_positions(spec, np.array([rows[0]], dtype=np.int64))
        self.assertEqual((int(w[0]), int(p[0])), (int(windows[0]), int(positions[0])))
        short_row = int(np.flatnonzero(id_of == "5")[0])
        with self.assertRaises(ValueError):
            tcn._row_window_positions(spec, np.array([short_row], dtype=np.int64))

    def test_row_errors_flag_the_extreme_row_not_the_following_ones(self):
        """Evidencia da correcao critica: com um lancamento extremo, so a linha extrema passa do threshold
        (erro do seu passo), e nao as T-1 linhas seguintes cujas janelas o contem (regra antiga, erro medio da janela
        no endpoint). Vale tambem para uma linha extrema entre as primeiras T-1 linhas do grupo."""
        seq, n_rows = 24, 80
        rng = np.random.default_rng(0)
        for extreme_pos in (40, 5):
            with self.subTest(extreme_pos=extreme_pos), tempfile.TemporaryDirectory() as tmpdir:
                scalar = rng.normal(0.0, 0.1, (n_rows, 7)).astype(np.float32)
                scalar[extreme_pos, 0] = 30.0
                ones = np.ones(n_rows, dtype=np.int64)
                spec = tcn.SlidingWindowSpec(
                    sorted_row_idx=np.arange(n_rows, dtype=np.int64),
                    endpoint_sorted_pos=np.arange(seq - 1, n_rows, dtype=np.int64),
                    endpoint_row_idx=np.arange(seq - 1, n_rows, dtype=np.int64),
                    sequence_length=seq,
                )
                ds = _write_dataset(Path(tmpdir), scalar, ones, ones, spec)
                with patch("models._tcnautoencoder.tqdm", _tqdm_passthrough):
                    row_err = tcn._compute_row_errors(_ZeroReconModel(), ds, 16, 0, tcn.torch.device("cpu"), "x")
                self.assertTrue(np.isfinite(row_err).all())
                assert_array_almost_equal(row_err, (scalar.astype(np.float64) ** 2).mean(axis=1), decimal=5)
                threshold = 1.0
                self.assertEqual(np.flatnonzero(row_err > threshold).tolist(), [extreme_pos])

                # Regra antiga (erro medio da janela atribuido ao endpoint): sinalizava o extremo e as linhas seguintes.
                windows = scalar[spec.endpoint_sorted_pos[:, None] - (seq - 1) + np.arange(seq)[None, :]]
                old_row_err = np.full(n_rows, np.nan)
                old_row_err[spec.endpoint_row_idx] = (windows.astype(np.float64) ** 2).mean(axis=(1, 2))
                old_flagged = np.flatnonzero(old_row_err > threshold).tolist()
                self.assertEqual(old_flagged, list(range(max(extreme_pos, seq - 1), extreme_pos + seq)))
                _release(ds)

    def test_row_errors_multi_group_leave_short_groups_unscored(self):
        """Erro por linha em varios grupos: linhas de grupos curtos ficam NaN; as demais recebem o erro do seu passo."""
        df = pd.DataFrame(
            {
                "id": [str(i) for i in range(12)],
                "emp": ["E"] * 12,
                "no_conta_5d": ["A"] * 5 + ["B"] * 2 + ["C"] * 5,
                "area_depto": ["X"] * 12,
                "data_lancto": pd.date_range("2024-01-01", periods=12),
            }
        ).sample(frac=1.0, random_state=2).reset_index(drop=True)
        scalar = np.arange(12 * 2, dtype=np.float32).reshape(12, 2) / 10.0
        spec = tcn._build_sliding_windows(df, 3)
        with tempfile.TemporaryDirectory() as tmpdir:
            ones = np.ones(12, dtype=np.int64)
            ds = _write_dataset(Path(tmpdir), scalar, ones, ones, spec)
            with patch("models._tcnautoencoder.tqdm", _tqdm_passthrough):
                row_err = tcn._compute_row_errors(_ZeroReconModel(), ds, 2, 0, tcn.torch.device("cpu"), "x")
            _release(ds)
        short = df["no_conta_5d"].eq("B").to_numpy()
        self.assertTrue(np.isnan(row_err[short]).all())
        assert_array_almost_equal(row_err[~short], (scalar[~short].astype(np.float64) ** 2).mean(axis=1), decimal=5)
        self.assertEqual(tcn._calibrate_threshold(row_err, 0.0), float(np.nanmax(row_err)))

    def test_compute_shap_values_temporal_raises_on_unexpected_ndim(self):
        """Verifica erro quando SHAP retorna formato inesperado."""

        class DummyModel(tcn.TcnAutoencoder):
            scalar_dim = 2

            def __init__(self):
                tcn.nn.Module.__init__(self)

            def eval(self):
                return self

            def forward_dense(self, x_full_seq):
                return x_full_seq[:, :, : self.scalar_dim]

        background_np = np.zeros((1, 3, 4), dtype=np.float32)
        target_np = np.zeros((1, 3, 4), dtype=np.float32)

        with patch.object(tcn, "_expected_gradients", side_effect=lambda wrapped, background, target, device: np.array([1.0, 2.0], dtype=np.float32)):
            with self.assertRaises(RuntimeError):
                tcn._compute_shap_values_temporal(
                    DummyModel(),
                    background_np,
                    target_np,
                    batch_size=16,
                    device=tcn.torch.device("cpu"),
                )

    def test_tcn_embedding_iqr_enrich_and_persist_outputs(self):
        """Cobre serializacao de embedding, IQR/enrich, persistencia e saida CSV/Parquet no TCN."""
        vocab = {"OOV": 0, "AUTO": 1, "A": 2}
        weights = np.array([[0.0, 0.0], [0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        payload = {
            "rows": [{"no_conta_5d": "12345", "area_depto": "ADM", "sign": "positive", "avg": 10.0, "median": 9.0}],
            "rows_no_conta_1d": [{"no_conta_1d": "1", "sign": "positive", "avg": 8.0, "median": 7.0}],
        }
        result_df = pd.DataFrame(
            [{"no_conta_5d": "12345", "area_depto": "ADM", "no_conta_1d": "1", "sign": "positive", "atipico": 1, "atipico_degree": 1.2, "data_lancto": pd.Timestamp("2026-01-01")}]
        )
        model = tcn.TcnAutoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            sequence_length=3,
            bottleneck_channels=2,
            bottleneck_time=1,
            kernel_size=3,
            dropout=0.0,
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
                patch("models._tcnautoencoder.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._tcnautoencoder.MODEL_PATH", model_path),
                patch("models._tcnautoencoder.MODEL_META_PATH", meta_path),
                patch("models._tcnautoencoder.OUTPUT_DIR", tmp),
                patch("models._tcnautoencoder.OUTPUT_CSV_PATH", out_csv),
                patch("models._tcnautoencoder.OUTPUT_PARQUET_PATH", out_parquet),
                patch("models._tcnautoencoder.TRAIN_PATH", tmp / "train.parquet"),
                patch("models._tcnautoencoder.TEST_PATH", tmp / "test.parquet"),
                patch("models._tcnautoencoder.SCORE_PATH", tmp / "score.parquet"),
                patch("models._tcnautoencoder.DICT_IQR_PATH", iqr_path),
                patch("models._tcnautoencoder.DICT_ACCOUNT_TCN_AUTOENCODER_PATH", tmp / "acc.json"),
                patch("models._tcnautoencoder.DICT_UNIT_TCN_AUTOENCODER_PATH", tmp / "unit.json"),
            ):
                tcn._save_embedding_dict(emb_path, "no_conta_5d", vocab, weights)
                self.assertTrue(emb_path.exists())

                pair_df, d1_df = tcn._load_iqr_dictionary(iqr_path)
                enriched = tcn._enrich_with_reference_stats(result_df, pair_df, d1_df, global_avg=1.0, global_median=1.0)
                self.assertIn("avg", enriched.columns)
                self.assertIn("median", enriched.columns)

                tcn._persist_model(
                    model=model,
                    feature_names=["f1", "f2"],
                    threshold=0.5,
                    cfg=tcn.TCN_AUTOENCODER_CONFIG,
                    train_history={"epochs_ran": 1},
                )
                self.assertTrue(model_path.exists())
                self.assertTrue(meta_path.exists())

                tcn._save_outputs(enriched)
                self.assertTrue(out_csv.exists())
                self.assertTrue(out_parquet.exists())


    # ------------------------------------------------------------------
    # Modo score-only
    # ------------------------------------------------------------------

    def _make_small_model(self) -> tcn.TcnAutoencoder:
        return tcn.TcnAutoencoder(
            scalar_dim=2,
            account_vocab_size=3,
            unit_vocab_size=3,
            sequence_length=3,
            bottleneck_channels=2,
            bottleneck_time=1,
            kernel_size=3,
            dropout=0.0,
        )

    def test_persist_model_writes_score_only_keys(self):
        """Verifica que _persist_model grava as chaves do score-only no payload .pt e no meta.json."""
        model = self._make_small_model()
        background = np.zeros((3, 3, model.input_dim), dtype=np.float32)
        training_meta = {
            "global_avg": 12.5,
            "global_median": 9.75,
            "training_period": {"start": "2024-01-01T00:00:00", "end": "2025-12-31T00:00:00"},
            "feature_mean": np.array([1.5, -2.0], dtype=np.float32),
            "feature_std": np.array([2.0, 1.0], dtype=np.float32),
            "standardize_features": True,
            "short_group_stats": {"score": {"groups_total": 4, "groups_excluded": 1, "rows_total": 90, "rows_excluded": 3}},
            "bottleneck_time_warning": "aviso x",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "model.pt"
            meta_path = tmp / "meta.json"
            with (
                patch("models._tcnautoencoder.MODEL_ARTIFACTS_DIR", tmp),
                patch("models._tcnautoencoder.MODEL_PATH", model_path),
                patch("models._tcnautoencoder.MODEL_META_PATH", meta_path),
            ):
                tcn._persist_model(
                    model=model,
                    feature_names=["f1", "f2"],
                    threshold=0.5,
                    cfg=tcn.TCN_AUTOENCODER_CONFIG,
                    train_history={"epochs_ran": 1},
                    training_meta=training_meta,
                    shap_background=background,
                )
                with self.assertRaises(ValueError):
                    tcn._persist_model(model=model, feature_names=["f1", "f2"], threshold=float("inf"), cfg=tcn.TCN_AUTOENCODER_CONFIG, train_history={})
            payload = tcn.torch.load(model_path, map_location="cpu", weights_only=False)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["score_only_schema_version"], tcn.SCORE_ONLY_SCHEMA_VERSION)
        self.assertGreaterEqual(payload["score_only_schema_version"], 3)
        assert_array_almost_equal(payload["feature_mean"], np.array([1.5, -2.0], dtype=np.float32), decimal=6)
        assert_array_almost_equal(payload["feature_std"], np.array([2.0, 1.0], dtype=np.float32), decimal=6)
        self.assertTrue(payload["standardize_features"])
        self.assertEqual(payload["amount_feature_column"], "mont_mi_z")
        self.assertEqual(meta["amount_feature_column"], "mont_mi_z")
        self.assertEqual(meta["feature_mean"], [1.5, -2.0])
        self.assertEqual(meta["feature_std"], [2.0, 1.0])
        self.assertEqual(meta["short_group_stats"]["score"]["rows_excluded"], 3)
        self.assertEqual(meta["bottleneck_time_warning"], "aviso x")
        self.assertEqual(meta["oov_train_rate"], tcn.OOV_TRAIN_RATE)
        self.assertIn("erro por linha", meta["threshold_source"])
        self.assertAlmostEqual(payload["global_avg"], 12.5)
        self.assertAlmostEqual(payload["global_median"], 9.75)
        self.assertEqual(payload["reference_base_column"], "mont_mi")
        self.assertEqual(payload["training_period"], training_meta["training_period"])
        self.assertEqual(payload["threshold"], 0.5)
        self.assertEqual(payload["shap_background"].shape, (3, 3, model.input_dim))
        self.assertEqual(payload["shap_background"].dtype, np.float32)

        self.assertEqual(meta["score_only_schema_version"], tcn.SCORE_ONLY_SCHEMA_VERSION)
        self.assertAlmostEqual(meta["global_avg"], 12.5)
        self.assertAlmostEqual(meta["global_median"], 9.75)
        self.assertEqual(meta["reference_base_column"], "mont_mi")
        self.assertEqual(meta["training_period"], training_meta["training_period"])
        self.assertEqual(meta["shap_background_rows"], 3)
        self.assertAlmostEqual(meta["threshold"], 0.5)

    def test_score_pipeline_raises_without_schema_version(self):
        """Verifica que score_pipeline exige retreino quando o meta nao tem score_only_schema_version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "model.pt"
            meta_path = tmp / "meta.json"
            iqr_path = tmp / "dict_iqr.json"
            score_path = tmp / "score.parquet"
            acc_path = tmp / "dict_account.json"
            unit_path = tmp / "dict_unit.json"
            for p in (model_path, iqr_path, score_path, acc_path, unit_path):
                p.write_bytes(b"x")
            meta_path.write_text(
                json.dumps({"model_type": "TcnAutoencoder", "threshold": 0.5, "global_avg": 1.0, "global_median": 1.0, "feature_mean": [0.0], "feature_std": [1.0]}),
                encoding="utf-8",
            )
            with (
                patch("models._tcnautoencoder._configure_torch_threads", return_value={"num_threads": 1, "num_interop_threads": 1}),
                patch("models._tcnautoencoder._seed_everything"),
                patch("models._tcnautoencoder.MODEL_PATH", model_path),
                patch("models._tcnautoencoder.MODEL_META_PATH", meta_path),
                patch("models._tcnautoencoder.DICT_IQR_PATH", iqr_path),
                patch("models._tcnautoencoder.SCORE_PATH", score_path),
                patch("models._tcnautoencoder.DICT_ACCOUNT_TCN_AUTOENCODER_PATH", acc_path),
                patch("models._tcnautoencoder.DICT_UNIT_TCN_AUTOENCODER_PATH", unit_path),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    tcn.score_pipeline()
        self.assertIn("score_only_schema_version", str(ctx.exception))
        self.assertIn("Reexecute o treino", str(ctx.exception))

    def test_score_pipeline_raises_when_input_missing(self):
        """Verifica FileNotFoundError com o caminho ausente antes de qualquer processamento."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_model = tmp / "missing_model.pt"
            with (
                patch("models._tcnautoencoder._configure_torch_threads", return_value={"num_threads": 1, "num_interop_threads": 1}),
                patch("models._tcnautoencoder._seed_everything"),
                patch("models._tcnautoencoder.MODEL_PATH", missing_model),
                patch("models._tcnautoencoder.MODEL_META_PATH", tmp / "meta.json"),
            ):
                with self.assertRaises(FileNotFoundError) as ctx:
                    tcn.score_pipeline()
        self.assertIn(str(missing_model), str(ctx.exception))

    def test_main_dispatches_to_pipelines(self):
        """Padrao: train_pipeline e depois score_pipeline; score_only so pontua; train_only so treina."""
        calls: list[str] = []
        with (
            patch("models._tcnautoencoder.train_pipeline", side_effect=lambda: calls.append("train")),
            patch("models._tcnautoencoder.score_pipeline", side_effect=lambda: calls.append("score")),
        ):
            tcn.main()
            self.assertEqual(calls, ["train", "score"])
            calls.clear()
            tcn.main(score_only=True)
            self.assertEqual(calls, ["score"])
            calls.clear()
            tcn.main(train_only=True)
            self.assertEqual(calls, ["train"])
            with self.assertRaises(ValueError):
                tcn.main(score_only=True, train_only=True)


    # ------------------------------------------------------------------
    # Fase 2: correcoes de codigo, matematica e otimizacao
    # ------------------------------------------------------------------

    @staticmethod
    def _build_sliding_windows_reference(df: pd.DataFrame, sequence_length: int) -> tcn.SlidingWindowSpec:
        """Implementacao anterior (listas Python via .tolist()) usada como referencia de equivalencia."""
        import polars as pl

        if len(df) == 0:
            return tcn.SlidingWindowSpec(
                sorted_row_idx=np.empty((0,), dtype=np.int64),
                endpoint_sorted_pos=np.empty((0,), dtype=np.int64),
                endpoint_row_idx=np.empty((0,), dtype=np.int64),
                sequence_length=int(sequence_length),
            )
        work = pl.DataFrame(
            {
                "emp": df["emp"].astype(str).tolist(),
                "no_conta_5d": df["no_conta_5d"].astype(str).tolist(),
                "area_depto": df["area_depto"].astype(str).tolist(),
                "data_lancto": pd.to_datetime(df["data_lancto"], errors="coerce").tolist(),
                "id": df["id"].astype(str).tolist(),
                "_row_idx": np.arange(len(df), dtype=np.int64),
            }
        )
        work = work.sort(tcn.GROUP_COLUMNS + ["data_lancto", "id"]).with_row_index("_sorted_pos")
        work = work.with_columns(pl.int_range(0, pl.len()).over(tcn.GROUP_COLUMNS).alias("_pos_in_group"))
        endpoints = work.filter(pl.col("_pos_in_group") >= (sequence_length - 1)).select(["_sorted_pos", "_row_idx"])
        if endpoints.height == 0:
            return tcn.SlidingWindowSpec(
                sorted_row_idx=work["_row_idx"].to_numpy().astype(np.int64, copy=False),
                endpoint_sorted_pos=np.empty((0,), dtype=np.int64),
                endpoint_row_idx=np.empty((0,), dtype=np.int64),
                sequence_length=int(sequence_length),
            )
        return tcn.SlidingWindowSpec(
            sorted_row_idx=work["_row_idx"].to_numpy().astype(np.int64, copy=False),
            endpoint_sorted_pos=endpoints["_sorted_pos"].to_numpy().astype(np.int64, copy=False),
            endpoint_row_idx=endpoints["_row_idx"].to_numpy().astype(np.int64, copy=False),
            sequence_length=int(sequence_length),
        )

    def test_build_sliding_windows_matches_previous_implementation(self):
        """Verifica que a versao sem .tolist() produz exatamente as mesmas janelas da implementacao anterior."""
        rng = np.random.default_rng(11)
        n = 400
        df = pd.DataFrame(
            {
                "id": [str(1000 + i) for i in range(n)],
                "emp": pd.Categorical(rng.choice(["E1", "E2"], size=n)),
                "no_conta_5d": pd.Categorical(rng.choice(["11001", "21002", "31003"], size=n)),
                "area_depto": rng.choice(["ADM", "FIN", "AUTO"], size=n),
                "data_lancto": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 60, size=n), unit="D"),
            }
        )
        # Duplicatas de data e NaN na chave de grupo (vira "nan", como antes) para cobrir a ordenacao.
        df.loc[[3, 7], "area_depto"] = np.nan
        df = df.sample(frac=1.0, random_state=3).reset_index(drop=True)

        for seq in (3, 24):
            expected = self._build_sliding_windows_reference(df, seq)
            actual = tcn._build_sliding_windows(df, seq)
            assert_array_almost_equal(actual.sorted_row_idx, expected.sorted_row_idx, decimal=0)
            assert_array_almost_equal(actual.endpoint_sorted_pos, expected.endpoint_sorted_pos, decimal=0)
            assert_array_almost_equal(actual.endpoint_row_idx, expected.endpoint_row_idx, decimal=0)
            self.assertEqual(actual.sequence_length, expected.sequence_length)

        # A implementacao anterior falhava com NaT (lista Python de Timestamps/NaT); a nova aceita (NaT -> null).
        df_nat = df.copy()
        df_nat.loc[[5, 9], "data_lancto"] = pd.NaT
        spec_nat = tcn._build_sliding_windows(df_nat, 3)
        self.assertEqual(len(spec_nat.sorted_row_idx), len(df_nat))
        self.assertEqual(len(spec_nat.endpoint_sorted_pos), len(spec_nat.endpoint_row_idx))
        self.assertGreater(spec_nat.count, 0)

    def test_feature_standardization_fit_and_apply(self):
        """Verifica media/desvio por feature (ddof=0, desvio 0 -> 1), identidade quando desabilitado e aplicacao in place."""
        m = np.array([[1.0, 5.0, 2.0], [3.0, 5.0, 4.0], [5.0, 5.0, 6.0]], dtype=np.float32)
        mean, std = tcn._fit_feature_standardization(m, True)
        assert_array_almost_equal(mean, np.array([3.0, 5.0, 4.0], dtype=np.float32), decimal=5)
        assert_array_almost_equal(std, np.array([np.sqrt(8.0 / 3.0), 1.0, np.sqrt(8.0 / 3.0)], dtype=np.float32), decimal=5)
        self.assertEqual(mean.dtype, np.float32)

        mean_off, std_off = tcn._fit_feature_standardization(m, False)
        assert_array_almost_equal(mean_off, np.zeros(3, dtype=np.float32), decimal=6)
        assert_array_almost_equal(std_off, np.ones(3, dtype=np.float32), decimal=6)

        out = tcn._standardize_matrix(m.copy(), mean, std)
        assert_array_almost_equal(out.mean(axis=0), np.zeros(3), decimal=5)
        assert_array_almost_equal(out[:, 1], np.zeros(3), decimal=6)
        self.assertEqual(out.dtype, np.float32)
        with self.assertRaises(ValueError):
            tcn._standardize_matrix(m.copy(), mean[:2], std[:2])

    def test_prepare_scalar_matrix_uses_only_mont_mi_z(self):
        """Contrato de features: a feature de montante e sempre mont_mi_z (mesmo com mont_mi_wz presente); sem ela, KeyError."""
        base = {
            "tipo_doc_hot": [1, 0],
            "sin_data": [0.1, 0.2],
            "cos_data": [0.3, 0.4],
            "dias_ultimo": [1, 2],
            "e_primeiro": [1, 0],
            "log1p_var_median_3m": [0.5, 0.6],
        }
        both = pd.DataFrame({**base, "mont_mi_z": [100.0, 200.0], "mont_mi_wz": [1.0, 2.0]})
        # mont_mi_z entra como sign(z)*log1p(|z|) (amount_transform="signed_log1p")
        assert_array_almost_equal(tcn._prepare_scalar_matrix(both)[0][:, 0], np.log1p(np.array([100.0, 200.0], dtype=np.float32)), decimal=5)
        with self.assertRaises(KeyError):
            tcn._prepare_scalar_matrix(pd.DataFrame({**base, "mont_mi_wz": [1.0, 2.0]}))
        self.assertFalse(hasattr(tcn, "_scalar_source_column"))

    def test_prepare_reference_keys_uses_raw_amount_and_null_sign(self):
        """sign vem do mont_mi bruto; montante nulo -> sign nulo (nao 'negative'); conta nula -> OOV (nao 'None')."""
        df = pd.DataFrame({"no_conta_5d": ["12345", None, "54321"], "area_depto": ["A", None, "B"], "mont_mi": [-3.0, np.nan, 5.0]})
        out = tcn._prepare_reference_keys(df)
        self.assertEqual(out["sign"].iloc[0], "negative")
        self.assertTrue(pd.isna(out["sign"].iloc[1]))
        self.assertEqual(out["sign"].iloc[2], "positive")
        self.assertEqual(out["no_conta_5d"].tolist(), ["12345", "OOV", "54321"])
        self.assertEqual(out["area_depto"].tolist(), ["A", "AUTO", "B"])
        with self.assertRaises(KeyError):
            tcn._prepare_reference_keys(pd.DataFrame({"no_conta_5d": ["1"], "area_depto": ["A"], "mont_mi_w": [1.0]}))

    def test_short_group_stats_ignores_unobserved_categories(self):
        """Verifica contagem de grupos observados (sem produto cartesiano de categorias) e de grupos curtos."""
        df = pd.DataFrame(
            {
                "emp": pd.Categorical(["E1", "E1", "E1", "E2"], categories=["E1", "E2", "E3"]),
                "no_conta_5d": pd.Categorical(["11111", "11111", "11111", "22222"], categories=["11111", "22222", "33333"]),
                "area_depto": pd.Categorical(["A", "A", "A", "B"], categories=["A", "B", "C"]),
            }
        )
        stats = tcn._short_group_stats(df, 3)
        self.assertEqual(stats, {"groups_total": 2, "groups_excluded": 1, "rows_total": 4, "rows_excluded": 1})
        self.assertEqual(tcn._short_group_stats(df.iloc[0:0], 3), {"groups_total": 0, "groups_excluded": 0, "rows_total": 0, "rows_excluded": 0})
        text = tcn._format_short_group_stats(stats, "painel_score", 3)
        self.assertIn("1 de 4 linhas", text)
        self.assertIn("1 de 2 grupos", text)

    def test_validate_required_columns_requires_all_scalar_features(self):
        """Verifica que a validacao exige as 7 features escalares e as colunas de montante."""
        cols = ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto",
                "tipo_doc_hot", "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m", "mont_mi_z", "mont_mi"]
        ok = pd.DataFrame({c: [1] for c in cols})
        tcn._validate_required_columns(ok, "ok")
        with self.assertRaises(KeyError):
            tcn._validate_required_columns(ok.drop(columns=["sin_data"]), "x")
        with self.assertRaises(KeyError):
            tcn._validate_required_columns(ok.drop(columns=["mont_mi"]), "x")
        with self.assertRaises(KeyError):
            tcn._validate_required_columns(ok.drop(columns=["mont_mi_z"]), "x")

    def test_tcn_autoencoder_kernel_size_padding_and_shape_check(self):
        """Verifica padding derivado de kernel_size (k=5 preserva formas), kernel par rejeitado e encoder_time_steps."""
        model = tcn.TcnAutoencoder(
            scalar_dim=2, account_vocab_size=3, unit_vocab_size=3, sequence_length=24,
            bottleneck_channels=4, bottleneck_time=5, kernel_size=5, dropout=0.0,
        )
        self.assertEqual(model.encoder_time_steps, 4)
        x = tcn.torch.zeros((2, 24, model.input_dim))
        self.assertEqual(tuple(model.forward_dense(x).shape), (2, 24, 2))
        with self.assertRaises(ValueError):
            tcn.TcnAutoencoder(
                scalar_dim=2, account_vocab_size=3, unit_vocab_size=3, sequence_length=24,
                bottleneck_channels=4, bottleneck_time=5, kernel_size=4, dropout=0.0,
            )

    def test_tcn_autoencoder_init_does_not_consume_rng(self):
        """Verifica que a checagem de forma no __init__ nao altera o estado do RNG do torch (reprodutibilidade do treino)."""
        tcn.torch.manual_seed(5)
        tcn.TcnAutoencoder(scalar_dim=2, account_vocab_size=3, unit_vocab_size=3, sequence_length=6, bottleneck_channels=2, bottleneck_time=1, kernel_size=3, dropout=0.1)
        a = tcn.torch.rand(3)
        tcn.torch.manual_seed(5)
        tcn.TcnAutoencoder(scalar_dim=2, account_vocab_size=3, unit_vocab_size=3, sequence_length=6, bottleneck_channels=2, bottleneck_time=1, kernel_size=3, dropout=0.1)
        b = tcn.torch.rand(3)
        self.assertTrue(tcn.torch.equal(a, b))

    def test_select_validation_subset_is_fixed_and_bounded(self):
        """Verifica subconjunto fixo de validacao (mesma seed -> mesmos indices) e retorno do dataset completo quando nao se aplica."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            scalar = np.arange(40, dtype=np.float32).reshape(20, 2)
            idx = np.arange(20, dtype=np.int64)
            np.save(tmp / "scalar.npy", scalar)
            np.save(tmp / "acc.npy", idx)
            np.save(tmp / "unit.npy", idx)
            spec = tcn.SlidingWindowSpec(
                sorted_row_idx=np.arange(20, dtype=np.int64),
                endpoint_sorted_pos=np.arange(2, 20, dtype=np.int64),
                endpoint_row_idx=np.arange(2, 20, dtype=np.int64),
                sequence_length=3,
            )
            ds = tcn.SlidingWindowDataset(
                tcn.DenseMatrixRef(tmp / "scalar.npy", scalar.shape, "float32"),
                tcn.IndexVectorRef(tmp / "acc.npy", idx.shape, "int64"),
                tcn.IndexVectorRef(tmp / "unit.npy", idx.shape, "int64"),
                spec,
            )
            sub1 = tcn._select_validation_subset(ds, 5, seed=7)
            sub2 = tcn._select_validation_subset(ds, 5, seed=7)
            self.assertEqual(len(sub1), 5)
            assert_array_almost_equal(sub1.endpoint_sorted_pos, sub2.endpoint_sorted_pos, decimal=0)
            self.assertTrue(set(sub1.endpoint_sorted_pos.tolist()) <= set(ds.endpoint_sorted_pos.tolist()))
            self.assertIs(tcn._select_validation_subset(ds, 0, seed=7), ds)
            self.assertIs(tcn._select_validation_subset(ds, 18, seed=7), ds)
            self.assertIs(tcn._select_validation_subset(ds, 500, seed=7), ds)
            s_np, _, _ = sub1.materialize_by_indices(np.array([0], dtype=np.int64))
            self.assertEqual(s_np.shape, (1, 3, 2))
            for d in (ds, sub1, sub2):
                d._scalar_matrix_cache = None
                d._account_idx_cache = None
                d._unit_idx_cache = None

    def test_epoch_train_indices_sample_size_determinism_and_variation(self):
        """Amostra por epoca: tamanho min(per_epoch, total), sem reposicao, deterministica por epoca e diferente entre epocas."""
        total, per_epoch, seed = 1000, 100, 42
        e1 = tcn._epoch_train_indices(total, per_epoch, seed, 1)
        e1_again = tcn._epoch_train_indices(total, per_epoch, seed, 1)
        e2 = tcn._epoch_train_indices(total, per_epoch, seed, 2)
        self.assertEqual(e1.shape, (per_epoch,))
        self.assertEqual(e1.dtype, np.int64)
        self.assertEqual(len(np.unique(e1)), per_epoch)
        self.assertTrue(((e1 >= 0) & (e1 < total)).all())
        np.testing.assert_array_equal(e1, e1_again)
        self.assertFalse(np.array_equal(np.sort(e1), np.sort(e2)))
        # semente = seed + epoca: (seed, epoca) com a mesma soma reproduz a mesma amostra.
        np.testing.assert_array_equal(tcn._epoch_train_indices(total, per_epoch, seed + 1, 1), e2)

    def test_epoch_train_indices_non_positive_or_large_uses_all_windows(self):
        """``<= 0`` (ou valor >= total) usa todas as janelas, em ordem embaralhada e deterministica por epoca."""
        total = 50
        for per_epoch in (0, -1, total, total + 10):
            with self.subTest(per_epoch=per_epoch):
                self.assertEqual(tcn._epoch_train_sample_size(total, per_epoch), total)
                idx = tcn._epoch_train_indices(total, per_epoch, 7, 3)
                np.testing.assert_array_equal(np.sort(idx), np.arange(total))
                np.testing.assert_array_equal(idx, tcn._epoch_train_indices(total, per_epoch, 7, 3))
        self.assertFalse(np.array_equal(tcn._epoch_train_indices(total, 0, 7, 1), tcn._epoch_train_indices(total, 0, 7, 2)))
        self.assertEqual(tcn._epoch_train_sample_size(total, 20), 20)

    def test_epoch_subset_sampler_follows_set_epoch(self):
        """O sampler do DataLoader de treino devolve os indices da epoca corrente, com ``len`` igual ao tamanho da amostra."""
        sampler = tcn._EpochSubsetSampler(total=30, train_windows_per_epoch=8, seed=3)
        self.assertEqual(len(sampler), 8)
        sampler.set_epoch(1)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        self.assertEqual(first, tcn._epoch_train_indices(30, 8, 3, 1).tolist())
        self.assertTrue(all(isinstance(i, int) for i in first))
        sampler.set_epoch(2)
        self.assertEqual(list(sampler), tcn._epoch_train_indices(30, 8, 3, 2).tolist())
        self.assertEqual(len(tcn._EpochSubsetSampler(total=30, train_windows_per_epoch=0, seed=3)), 30)

    def test_train_model_samples_train_windows_per_epoch_and_resumes_same_sequence(self):
        """Cada epoca treina em ``train_windows_per_epoch`` janelas sorteadas por epoca; ao retomar o checkpoint,
        as epocas restantes recebem exatamente os mesmos lotes do treino sem interrupcao."""
        cfg = self._tiny_cfg(epochs=3, patience=10, scheduler_patience=10, batch_size=2, train_windows_per_epoch=4)
        original_indices = tcn._epoch_train_indices

        def _run(tmp: Path, ckpt: Path, resume: bool, crash_at_epoch: int | None = None):
            batches: list[list[int]] = []
            epochs_called: list[int] = []
            train_ds = _single_group_dataset(tmp / "train", n_rows=14, seq=3, seed=0)
            val_ds = _single_group_dataset(tmp / "val", n_rows=6, seq=3, seed=1)
            original_collate = train_ds.collate_endpoints

            def _collate(batch_endpoints):
                batches.append([int(v) for v in batch_endpoints])
                return original_collate(batch_endpoints)

            train_ds.collate_endpoints = _collate

            def _indices(total, per_epoch, seed, epoch):
                if crash_at_epoch is not None and int(epoch) == crash_at_epoch:
                    raise RuntimeError("interrupcao simulada")
                epochs_called.append(int(epoch))
                return original_indices(total, per_epoch, seed, epoch)

            torch_seed_model = self._tiny_model()
            tcn.torch.manual_seed(0)
            history = None
            with (
                patch("models._tcnautoencoder.CHECKPOINT_PATH", ckpt),
                patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                patch("models._tcnautoencoder.log_execution_event"),
                patch("models._tcnautoencoder._epoch_train_indices", side_effect=_indices),
            ):
                try:
                    history = tcn._train_model(
                        torch_seed_model, train_ds, val_ds, cfg, tcn.torch.device("cpu"), logger=MagicMock(), total_steps=13, resume_from_checkpoint=resume
                    )
                except RuntimeError as exc:
                    self.assertIn("interrupcao simulada", str(exc))
            _release(train_ds, val_ds)
            return batches, epochs_called, history

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for sub in ("ref/train", "ref/val", "run/train", "run/val"):
                (tmp / sub).mkdir(parents=True)
            ref_batches, ref_epochs, ref_history = _run(tmp / "ref", tmp / "ref" / "ckpt.pt", resume=False)
            crash_ckpt = tmp / "run" / "ckpt.pt"
            crash_batches, crash_epochs, _ = _run(tmp / "run", crash_ckpt, resume=False, crash_at_epoch=2)
            self.assertTrue(crash_ckpt.exists(), "checkpoint da epoca 1 deve existir apos a interrupcao")
            resume_batches, resume_epochs, resume_history = _run(tmp / "run", crash_ckpt, resume=True)

        # 12 janelas de treino, 4 por epoca, lotes de 2 -> 2 lotes por epoca, todos com janelas distintas na epoca.
        self.assertEqual(ref_epochs, [1, 2, 3])
        self.assertEqual(len(ref_batches), 6)
        for epoch_i in range(3):
            epoch_endpoints = ref_batches[2 * epoch_i] + ref_batches[2 * epoch_i + 1]
            self.assertEqual(len(set(epoch_endpoints)), 4)
        self.assertNotEqual(sorted(ref_batches[0] + ref_batches[1]), sorted(ref_batches[2] + ref_batches[3]))
        self.assertEqual(ref_history["train_windows_per_epoch"], 4)
        self.assertEqual(ref_history["train_windows_total"], 12)
        # Retomada: epoca 1 veio do checkpoint; epocas 2 e 3 repetem os mesmos lotes do treino de referencia.
        self.assertEqual(crash_epochs, [1])
        self.assertEqual(crash_batches, ref_batches[:2])
        self.assertEqual(resume_epochs, [2, 3])
        self.assertEqual(resume_batches, ref_batches[2:])
        self.assertEqual(resume_history["epochs_ran"], 3)

    def test_checkpoint_fingerprint_includes_train_windows_per_epoch(self):
        """Mudar ``train_windows_per_epoch`` muda o fingerprint (checkpoint de outra amostragem nao e retomado)."""
        model = self._tiny_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _single_group_dataset(Path(tmpdir), n_rows=6)
            fp_a = tcn._checkpoint_fingerprint(model, ds, ds, self._tiny_cfg(train_windows_per_epoch=4))
            fp_b = tcn._checkpoint_fingerprint(model, ds, ds, self._tiny_cfg(train_windows_per_epoch=5))
            fp_a2 = tcn._checkpoint_fingerprint(model, ds, ds, self._tiny_cfg(train_windows_per_epoch=4))
            _release(ds)
        self.assertNotEqual(fp_a, fp_b)
        self.assertEqual(fp_a, fp_a2)

    def test_prompt_checkpoint_resume_non_interactive_env(self):
        """Verifica CONTABIL_TCN_RESUME sem TTY e CONTABIL_NONINTERACTIVE=1 com TTY (sem chamar input())."""
        import os

        payload = self._checkpoint_payload(epoch=2, lr=1e-3)

        def _no_input(*args, **kwargs):
            raise AssertionError("input() nao deve ser chamado em modo nao interativo")

        with tempfile.TemporaryDirectory() as tmpdir:
            chkpt_path = self._make_checkpoint_path(tmpdir)
            with (
                patch.object(tcn, "CHECKPOINT_PATH", chkpt_path),
                patch.object(tcn.torch, "load", return_value=payload),
                patch("builtins.input", _no_input),
                patch("sys.stdin") as mock_stdin,
            ):
                mock_stdin.isatty.return_value = False
                with patch.dict(os.environ, {"CONTABIL_TCN_RESUME": "0"}, clear=False):
                    self.assertFalse(tcn._prompt_checkpoint_resume())
                with patch.dict(os.environ, {"CONTABIL_TCN_RESUME": "1"}, clear=False):
                    self.assertTrue(tcn._prompt_checkpoint_resume())

                mock_stdin.isatty.return_value = True
                with patch.dict(os.environ, {"CONTABIL_NONINTERACTIVE": "1", "CONTABIL_TCN_RESUME": "0"}, clear=False):
                    self.assertFalse(tcn._prompt_checkpoint_resume())
                with patch.dict(os.environ, {"CONTABIL_NONINTERACTIVE": "1"}, clear=False):
                    os.environ.pop("CONTABIL_TCN_RESUME", None)
                    self.assertTrue(tcn._prompt_checkpoint_resume())

    def test_train_model_recovers_from_corrupt_checkpoint(self):
        """Verifica que falha ao retomar checkpoint reinicia o modelo (sem pesos parciais) e continua o treino."""
        cfg = self._tiny_cfg()
        model = self._tiny_model()
        initial_state = {k: v.clone() for k, v in model.state_dict().items()}
        other = self._tiny_model()

        restored: dict = {}

        def _fake_build(*args, **kwargs):
            _ = args, kwargs
            restored["state"] = {k: v.clone() for k, v in model.state_dict().items()}
            raise RuntimeError("otimizador invalido")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ds = _single_group_dataset(tmp, n_rows=4, seq=3)
            # optimizer_state_dict invalido: load_state_dict do modelo funciona, o do otimizador falha depois.
            corrupt_payload = {
                "fingerprint": tcn._checkpoint_fingerprint(model, ds, ds, cfg),
                "epoch": 0,
                "model_state_dict": other.state_dict(),
                "optimizer_state_dict": {"state": {}, "param_groups": []},
            }
            ckpt = tmp / "checkpoint.pt"
            ckpt.touch()
            with (
                patch("models._tcnautoencoder.CHECKPOINT_PATH", ckpt),
                patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                patch("models._tcnautoencoder.torch.load", return_value=corrupt_payload),
                patch("models._tcnautoencoder.log_execution_event"),
                patch.object(tcn.AdamW, "load_state_dict", _fake_build),
            ):
                history = tcn._train_model(model, ds, ds, cfg, tcn.torch.device("cpu"), logger=MagicMock(), total_steps=13, resume_from_checkpoint=True)
            _release(ds)

        # No momento da falha os pesos eram os do checkpoint (parciais); apos a recuperacao o treino
        # partiu do estado inicial (1 epoca a partir de initial_state, nao de other).
        self.assertEqual(history["epochs_ran"], 1)
        self.assertFalse(all(tcn.torch.equal(restored["state"][k], initial_state[k]) for k in initial_state))
        self.assertEqual(history["nonfinite_train_batches"], 0)
        self.assertIn("val_subset_windows", history)

    def test_bottleneck_time_warning(self):
        """bottleneck_time maior que os passos codificados gera aviso (default mantido); caso contrario, nenhum."""
        wide = tcn.TcnAutoencoder(scalar_dim=2, account_vocab_size=3, unit_vocab_size=3, sequence_length=24, bottleneck_channels=2, bottleneck_time=5, kernel_size=3, dropout=0.0)
        narrow = tcn.TcnAutoencoder(scalar_dim=2, account_vocab_size=3, unit_vocab_size=3, sequence_length=24, bottleneck_channels=2, bottleneck_time=3, kernel_size=3, dropout=0.0)
        warning = tcn._bottleneck_time_warning(wide)
        self.assertIsNotNone(warning)
        self.assertIn("bottleneck_time=5", warning)
        self.assertIn("4 passos", warning)
        self.assertIsNone(tcn._bottleneck_time_warning(narrow))

    def test_load_score_artifact_requires_current_schema(self):
        """Score-only exige score_only_schema_version >= a atual (artefato do esquema anterior pede retreino)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            files = {k: tmp / f"{k}.bin" for k in ("model", "iqr", "score", "acc", "unit")}
            for path in files.values():
                path.write_bytes(b"x")
            meta_path = tmp / "meta.json"
            meta_path.write_text(
                json.dumps({"score_only_schema_version": tcn.SCORE_ONLY_SCHEMA_VERSION - 1, "threshold": 0.5, "global_avg": 1.0, "global_median": 1.0, "feature_mean": [0.0], "feature_std": [1.0]}),
                encoding="utf-8",
            )
            with (
                patch("models._tcnautoencoder.MODEL_PATH", files["model"]),
                patch("models._tcnautoencoder.MODEL_META_PATH", meta_path),
                patch("models._tcnautoencoder.DICT_IQR_PATH", files["iqr"]),
                patch("models._tcnautoencoder.SCORE_PATH", files["score"]),
                patch("models._tcnautoencoder.DICT_ACCOUNT_TCN_AUTOENCODER_PATH", files["acc"]),
                patch("models._tcnautoencoder.DICT_UNIT_TCN_AUTOENCODER_PATH", files["unit"]),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    tcn._load_score_artifact()
        self.assertIn(f"anterior a {tcn.SCORE_ONLY_SCHEMA_VERSION}", str(ctx.exception))

    def test_compute_shap_values_temporal_explains_each_row_position(self):
        """Com positions, cada janela e explicada pelo erro do seu passo (um explainer por posicao distinta)."""
        seen_positions: list = []

        def fake_expected_gradients(wrapped, background, target_np, device):
            _ = background, device
            seen_positions.append(wrapped.position)
            arr = np.zeros((int(target_np.shape[0]), 3, 4), dtype=np.float32)
            arr[:, wrapped.position, :] = 1.0 + wrapped.position
            return arr

        model = self._tiny_model()
        target = np.zeros((3, 3, model.input_dim), dtype=np.float32)
        with patch.object(tcn, "_expected_gradients", side_effect=fake_expected_gradients):
            values, peak_ts, peak_val = tcn._compute_shap_values_temporal(
                model, np.zeros((2, 3, model.input_dim), dtype=np.float32), target, 16, tcn.torch.device("cpu"), positions=np.array([2, 0, 2])
            )
        self.assertEqual(sorted(seen_positions), [0, 2])
        self.assertEqual(peak_ts.tolist(), [2, 0, 2])
        assert_array_almost_equal(peak_val, np.array([3.0, 1.0, 3.0], dtype=np.float32), decimal=6)
        self.assertEqual(values.shape, (3, 4))
        wrapped = tcn.ReconstructionErrorTemporalModel(model, position=1)
        x = tcn.torch.zeros((2, 3, model.input_dim))
        self.assertEqual(tuple(wrapped(x).shape), (2, 1, 1))

    def test_save_outputs_writes_brl_csv(self):
        """CSV no formato BRL dos demais modelos: montante/grau/referencias 1.234,56 e data dd/mm/aaaa."""
        df = pd.DataFrame(
            {"id": ["1"], "mont_mi": [1234.5], "data_lancto": [pd.Timestamp("2026-03-05")], "atipico": [1], "atipico_degree": [12.3456], "avg": [np.nan], "median": [-9876543.21], "shap_mont_mi_z": [0.125]}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with (
                patch("models._tcnautoencoder.OUTPUT_DIR", tmp),
                patch("models._tcnautoencoder.OUTPUT_CSV_PATH", tmp / "o.csv"),
                patch("models._tcnautoencoder.OUTPUT_PARQUET_PATH", tmp / "o.parquet"),
            ):
                tcn._save_outputs(df)
            text = (tmp / "o.csv").read_text(encoding="utf-8").splitlines()[1]
            parquet = pd.read_parquet(tmp / "o.parquet")
        self.assertEqual(text, "1;1.234,50;05/03/2026;1;12,35;;-9.876.543,21;0,125")
        self.assertAlmostEqual(float(parquet["atipico_degree"].iloc[0]), 12.3456)


class TestTcnAmountTransform(unittest.TestCase):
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
        x, _ = tcn._prepare_scalar_matrix(self._panel(5, seed=1).assign(mont_mi_z=z))
        self.assertEqual(tcn.AMOUNT_TRANSFORM, "signed_log1p")
        assert_array_almost_equal(x[:, 0], (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32), decimal=5)
        mean, std = tcn._fit_feature_standardization(tcn._prepare_scalar_matrix(self._panel(400, seed=2))[0], True)
        self.assertEqual((float(mean[0]), float(std[0])), (0.0, 1.0))
        self.assertGreater(float(std[tcn.SCALAR_FEATURES.index("dias_ultimo")]), 5.0)

    def test_score_matrix_matches_training_matrix(self):
        """O score-only (feature_mean/feature_std do payload) reproduz a matriz de entrada do treino."""
        panel = self._panel(300, seed=6)
        x_train, _ = tcn._prepare_scalar_matrix(panel)
        mean, std = tcn._fit_feature_standardization(x_train, True)
        train_matrix = tcn._standardize_matrix(x_train.copy(), mean, std)
        payload = {"feature_mean": mean, "feature_std": std}
        mean_p, std_p = tcn._payload_feature_standardization(payload, len(tcn.SCALAR_FEATURES))
        score_matrix = tcn._standardize_matrix(tcn._prepare_scalar_matrix(panel)[0], mean_p, std_p)
        np.testing.assert_array_equal(score_matrix, train_matrix)
        z = panel["mont_mi_z"].to_numpy(dtype=np.float64)
        assert_array_almost_equal(score_matrix[:, 0], (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32), decimal=5)
        with self.assertRaises(ValueError):
            tcn._payload_feature_standardization({"feature_mean": mean, "feature_std": np.full_like(std, 2.0)}, len(tcn.SCALAR_FEATURES))

    def test_training_with_thousand_z_outliers_is_finite(self):
        """Cauda de |z| em milhares (5% das linhas): treino termina com loss finita e pesos finitos."""
        x, _ = tcn._prepare_scalar_matrix(self._panel(64, seed=3))
        self.assertLess(float(np.abs(x[:, 0]).max()), 10.0)  # log1p(5000) ~ 8.5
        mean, std = tcn._fit_feature_standardization(x, True)
        x = tcn._standardize_matrix(x, mean, std)
        n_rows, seq = len(x), 4
        ones = np.ones(n_rows, dtype=np.int64)
        spec = tcn.SlidingWindowSpec(
            sorted_row_idx=np.arange(n_rows, dtype=np.int64),
            endpoint_sorted_pos=np.arange(seq - 1, n_rows, dtype=np.int64),
            endpoint_row_idx=np.arange(seq - 1, n_rows, dtype=np.int64),
            sequence_length=seq,
        )
        cfg = TestTcnAutoencoder._tiny_cfg(epochs=3, batch_size=8)
        tcn.torch.manual_seed(0)
        model = tcn.TcnAutoencoder(
            scalar_dim=len(tcn.SCALAR_FEATURES), account_vocab_size=3, unit_vocab_size=3, sequence_length=seq,
            bottleneck_channels=2, bottleneck_time=1, kernel_size=3, dropout=0.0,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ds = _write_dataset(tmp, x, ones, ones, spec)
            with (
                patch("models._tcnautoencoder.CHECKPOINT_PATH", tmp / "ckpt.pt"),
                patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                patch("models._tcnautoencoder.log_execution_event"),
            ):
                history = tcn._train_model(model, ds, ds, cfg, tcn.torch.device("cpu"), logger=MagicMock(), total_steps=13, resume_from_checkpoint=False)
            _release(ds)
        self.assertEqual(history["nonfinite_train_batches"], 0)
        self.assertEqual(history["nonfinite_val_batches"], 0)
        self.assertTrue(np.isfinite(history["best_val_loss"]))
        self.assertTrue(all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_loss"]) for h in history["history"]))
        self.assertTrue(all(tcn.torch.isfinite(t).all() for t in model.state_dict().values()))

    def test_fingerprints_and_cache_version_include_amount_transform(self):
        cfg = TestTcnAutoencoder._tiny_cfg()
        self.assertGreaterEqual(tcn.PREPROC_CACHE_VERSION, 4)
        self.assertGreaterEqual(tcn.SCORE_ONLY_SCHEMA_VERSION, 4)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paths = {name: tmp / f"{name}.parquet" for name in ("train", "test", "score")}
            for path in paths.values():
                path.write_bytes(b"x")
            with (
                patch("models._tcnautoencoder.TRAIN_PATH", paths["train"]),
                patch("models._tcnautoencoder.TEST_PATH", paths["test"]),
                patch("models._tcnautoencoder.SCORE_PATH", paths["score"]),
            ):
                data_fp = tcn._compute_data_fingerprint(cfg)
                with patch("models._tcnautoencoder.AMOUNT_TRANSFORM", "identity"):
                    self.assertNotEqual(tcn._compute_data_fingerprint(cfg), data_fp)
            ds = _single_group_dataset(tmp, n_rows=6, seq=3)
            model = TestTcnAutoencoder._tiny_model()
            ckpt_fp = tcn._checkpoint_fingerprint(model, ds, ds, cfg)
            with patch("models._tcnautoencoder.AMOUNT_TRANSFORM", "identity"):
                self.assertNotEqual(tcn._checkpoint_fingerprint(model, ds, ds, cfg), ckpt_fp)
            _release(ds)

    def test_load_score_artifact_requires_amount_transform(self):
        """Artefato sem amount_transform (meta ou payload) exige retreino."""
        payload_ok = {
            "state_dict": {}, "feature_names": list(tcn.SCALAR_FEATURES), "threshold": 0.5, "scalar_dim": 7,
            "sequence_length": 3, "bottleneck_channels": 2, "bottleneck_time": 1, "feature_mean": [0.0] * 7,
            "feature_std": [1.0] * 7, "score_only_schema_version": tcn.SCORE_ONLY_SCHEMA_VERSION, "amount_transform": "signed_log1p",
            "position_thresholds": [0.5] * 3,
        }
        meta_ok = {
            "score_only_schema_version": tcn.SCORE_ONLY_SCHEMA_VERSION, "threshold": 0.5, "global_avg": 1.0, "global_median": 1.0,
            "feature_mean": [0.0] * 7, "feature_std": [1.0] * 7, "amount_transform": "signed_log1p", "position_thresholds": [0.5] * 3,
        }
        for case in ("ok", "meta", "payload"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                files = {k: tmp / f"{k}.bin" for k in ("iqr", "score", "acc", "unit")}
                for path in files.values():
                    path.write_bytes(b"x")
                meta = dict(meta_ok)
                payload = dict(payload_ok)
                if case == "meta":
                    meta.pop("amount_transform")
                elif case == "payload":
                    payload.pop("amount_transform")
                (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                tcn.torch.save(payload, tmp / "model.pt")
                with (
                    patch("models._tcnautoencoder.MODEL_PATH", tmp / "model.pt"),
                    patch("models._tcnautoencoder.MODEL_META_PATH", tmp / "meta.json"),
                    patch("models._tcnautoencoder.DICT_IQR_PATH", files["iqr"]),
                    patch("models._tcnautoencoder.SCORE_PATH", files["score"]),
                    patch("models._tcnautoencoder.DICT_ACCOUNT_TCN_AUTOENCODER_PATH", files["acc"]),
                    patch("models._tcnautoencoder.DICT_UNIT_TCN_AUTOENCODER_PATH", files["unit"]),
                ):
                    if case == "ok":
                        loaded, _ = tcn._load_score_artifact()
                        self.assertEqual(loaded["amount_transform"], "signed_log1p")
                    else:
                        with self.assertRaises(RuntimeError) as ctx:
                            tcn._load_score_artifact()
                        self.assertIn("amount_transform", str(ctx.exception))
                        self.assertIn("Reexecute o treino", str(ctx.exception))


def _fake_shap_temporal(model, background_np, target_np, batch_size, device, positions=None):
    """SHAP deterministico (o modulo shap e um MagicMock neste arquivo): media no tempo do desvio ao background."""
    _ = model, batch_size, device, positions
    target = np.asarray(target_np, dtype=np.float32)
    values = (target - np.asarray(background_np, dtype=np.float32).mean(axis=0)).mean(axis=1)
    n = target.shape[0]
    return values.astype(np.float32), np.zeros(n, dtype=np.int32), np.abs(values).max(axis=1).astype(np.float32)


def _tcn_runtime_patches(root: Path) -> list[Any]:
    art = root / "model_artifacts"
    proc = root / "input" / "processed"
    out = root / "output"
    targets = {
        "TRAIN_PATH": proc / "painel_train.parquet",
        "TEST_PATH": proc / "painel_test.parquet",
        "SCORE_PATH": proc / "painel_score.parquet",
        "SCORE_CONTEXT_PATH": proc / "painel_score_context.parquet",
        "DICT_IQR_PATH": art / "dict_iqr.json",
        "MODEL_ARTIFACTS_DIR": art,
        "MODEL_PATH": art / "tcnautoencoder.pt",
        "MODEL_META_PATH": art / "tcnautoencoder_meta.json",
        "CHECKPOINT_PATH": art / "tcnautoencoder_checkpoint.pt",
        "PREPROC_CACHE_PATH": art / "tcnautoencoder_preproc_cache.json",
        "TRAIN_WINDOWS_NPZ_PATH": art / "tcnautoencoder_train_windows.npz",
        "TEST_WINDOWS_NPZ_PATH": art / "tcnautoencoder_test_windows.npz",
        "SCORE_WINDOWS_NPZ_PATH": art / "tcnautoencoder_score_windows.npz",
        "DICT_ACCOUNT_TCN_AUTOENCODER_PATH": art / "dict_account_tcnautoencoder.json",
        "DICT_UNIT_TCN_AUTOENCODER_PATH": art / "dict_unit_tcnautoencoder.json",
        "OUTPUT_DIR": out,
        "OUTPUT_CSV_PATH": out / "tcnautoencoder.csv",
        "OUTPUT_PARQUET_PATH": out / "tcnautoencoder.parquet",
    }
    cfg = replace(
        tcn.TCN_AUTOENCODER_CONFIG,
        sequence_length=6,
        bottleneck_time=2,
        epochs=1,
        batch_size=256,
        shap_sample=20,
        val_subset_windows=0,
        batch_progress=False,
        log_epoch_metrics=False,
        anomaly_significance_level=0.05,
        torch_num_threads=1,
    )
    patches = [patch(f"models._tcnautoencoder.{name}", value) for name, value in targets.items()]
    patches += [
        patch("models._tcnautoencoder.TCN_AUTOENCODER_CONFIG", cfg),
        patch("models._tcnautoencoder.get_general_logger", return_value=MagicMock()),
        patch("models._tcnautoencoder.get_drift_logger", return_value=MagicMock()),
        patch("models._tcnautoencoder._compute_shap_values_temporal", side_effect=_fake_shap_temporal),
    ]
    return patches


class TestTcnTrainOnly(unittest.TestCase):
    """--train-only sem painel_score, cache de treino independente do score e igualdade com a execucao padrao."""

    @classmethod
    def setUpClass(cls):
        import shutil

        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from _score_only_fixture import build_runtime_root

        cls._rmtree = staticmethod(shutil.rmtree)
        cls._tmp = Path(tempfile.mkdtemp(prefix="tcn_rt_"))
        cls._build = staticmethod(lambda name: build_runtime_root(cls._tmp / name, n_train=900, n_test=300, n_score=200))

    @classmethod
    def tearDownClass(cls):
        cls._rmtree(cls._tmp, ignore_errors=True)

    def _run(self, root: Path, fn: Any) -> Any:
        from contextlib import ExitStack

        with ExitStack() as stack:
            for p in _tcn_runtime_patches(root):
                stack.enter_context(p)
            return fn()

    def test_train_only_without_score_panel_and_cache_independent_of_score(self):
        root = self._build("train_only")
        score_path = root / "input" / "processed" / "painel_score.parquet"
        score_bytes = score_path.read_bytes()
        score_path.unlink()
        self._run(root, lambda: tcn.main(train_only=True))
        art = root / "model_artifacts"
        for name in ("tcnautoencoder.pt", "tcnautoencoder_meta.json", "dict_account_tcnautoencoder.json", "dict_unit_tcnautoencoder.json", "tcnautoencoder_preproc_cache.json"):
            self.assertTrue((art / name).exists(), name)
        self.assertFalse((root / "output" / "tcnautoencoder.parquet").exists())
        self.assertEqual(sorted(p.name for p in art.iterdir() if "score" in p.name), [])
        meta = json.loads((art / "tcnautoencoder_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(set(meta["short_group_stats"]), {"test"})
        self.assertNotIn("painel_score", json.dumps(meta))
        cache = json.loads((art / "tcnautoencoder_preproc_cache.json").read_text(encoding="utf-8"))
        self.assertEqual(cache["cache_version"], tcn.PREPROC_CACHE_VERSION)
        self.assertNotIn("score_len", cache)

        def _fingerprint_and_cache() -> tuple[str, Any]:
            fp = tcn._compute_data_fingerprint(tcn.TCN_AUTOENCODER_CONFIG)
            return fp, tcn._load_preproc_cache(fp)

        fp_without_score, cached = self._run(root, _fingerprint_and_cache)
        self.assertEqual(cache["fingerprint"], fp_without_score)
        self.assertIsNotNone(cached)
        # Um novo painel_score nao invalida o cache de treino/teste.
        score_path.write_bytes(score_bytes)
        fp_with_score, cached = self._run(root, _fingerprint_and_cache)
        self.assertEqual(fp_with_score, fp_without_score)
        self.assertIsNotNone(cached)

    def test_train_only_then_score_only_matches_default(self):
        default_root = self._build("default_run")
        split_root = self._build("split_run")
        self._run(default_root, tcn.main)
        self._run(split_root, lambda: tcn.main(train_only=True))
        self.assertFalse((split_root / "output" / "tcnautoencoder.parquet").exists())
        self._run(split_root, lambda: tcn.main(score_only=True))
        expected = pd.read_parquet(default_root / "output" / "tcnautoencoder.parquet")
        actual = pd.read_parquet(split_root / "output" / "tcnautoencoder.parquet")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(
            (split_root / "output" / "tcnautoencoder.csv").read_bytes(),
            (default_root / "output" / "tcnautoencoder.csv").read_bytes(),
        )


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


def _simulate_lr_schedule(val_losses: list[float], lr: float, factor: float, scheduler_patience: int, patience: int) -> tuple[list[float], int | None]:
    """Mesma logica de scheduler + early stopping de ``_train_model``: LR com que cada epoca treinou e epoca de parada."""
    param = tcn.torch.nn.Parameter(tcn.torch.zeros(1))
    optimizer = tcn.AdamW([param], lr=lr)
    scheduler = tcn.ReduceLROnPlateau(optimizer, mode="min", factor=factor, patience=scheduler_patience)
    best, bad, lrs = float("inf"), 0, []
    for epoch, val in enumerate(val_losses, 1):
        lrs.append(float(optimizer.param_groups[0]["lr"]))
        scheduler.step(val)
        if val < best:
            best, bad = val, 0
        else:
            bad += 1
        if bad >= patience:
            return lrs, epoch
    return lrs, None


def _group_panel(groups: dict[str, int], start: str = "2024-01-01", seed: int = 0) -> pd.DataFrame:
    """Painel minimo (chaves, data, id) com ``groups[conta]`` linhas por conta, datas diarias crescentes por grupo."""
    rng = np.random.default_rng(seed)
    parts = []
    next_id = 0
    for account, n in groups.items():
        parts.append(
            pd.DataFrame(
                {
                    "id": [str(next_id + i) for i in range(n)],
                    "emp": "E1",
                    "no_conta_5d": account,
                    "area_depto": "A",
                    "data_lancto": pd.date_range(start, periods=n, freq="D"),
                    "mont_mi": 1.0,
                }
            )
        )
        next_id += n
    df = pd.concat(parts, ignore_index=True)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


class TestTcnRound6(unittest.TestCase):
    """Auditoria rodada 6: threshold por posicao (4), paciencia (8), contexto C2 (13), vocabulario (14), checkpoint e
    escrita atomica (22) e SHAP vetorizado (31)."""

    def setUp(self):
        # 1 thread intra-op: resultados iguais e sem oversubscription em maquina carregada.
        self._threads = tcn.torch.get_num_threads()
        tcn.torch.set_num_threads(1)

    def tearDown(self):
        tcn.torch.set_num_threads(self._threads)

    # ---- item 4: threshold por posicao --------------------------------------------------------------------------
    def test_calibrate_position_thresholds_quantile_and_fallbacks(self):
        seq, alpha = 4, 0.1
        min_rows = tcn._position_threshold_min_rows(alpha, 20)
        self.assertEqual(min_rows, 200)
        rng = np.random.default_rng(0)
        counts = [50, 60, 300, 500]  # posicoes 0 e 1 esparsas (juntas 110 < 200); 2 e 3 com dados proprios
        errors = np.concatenate([rng.exponential(1.0 + p, n) for p, n in enumerate(counts)])
        positions = np.repeat(np.arange(seq), counts)
        errors_with_unscored = np.concatenate([errors, [np.nan, 5.0]])
        positions_with_unscored = np.concatenate([positions, [2, -1]])
        thr, rows, sources = tcn._calibrate_position_thresholds(errors_with_unscored, positions_with_unscored, seq, alpha, 20)
        self.assertEqual(rows.tolist(), counts)
        for p in (2, 3):
            self.assertEqual(sources[p], "posicao")
            self.assertAlmostEqual(thr[p], float(np.quantile(errors[positions == p], 0.9)), places=12)
        # 0 e 1 esparsas e juntas abaixo do minimo: quantil global
        self.assertEqual(sources[:2], ["global", "global"])
        self.assertAlmostEqual(thr[0], float(np.quantile(errors, 0.9)), places=12)
        # com as esparsas vizinhas juntas acima do minimo: agrupadas (a posicao rica 2 fica fora do grupo)
        counts2 = [150, 120, 300, 500]
        errors2 = np.concatenate([rng.exponential(1.0 + p, n) for p, n in enumerate(counts2)])
        positions2 = np.repeat(np.arange(seq), counts2)
        thr2, _, sources2 = tcn._calibrate_position_thresholds(errors2, positions2, seq, alpha, 20)
        self.assertEqual(sources2[:2], ["vizinhas_esparsas 0-1", "vizinhas_esparsas 0-2"])
        pooled = float(np.quantile(errors2[positions2 <= 1], 0.9))
        self.assertAlmostEqual(thr2[0], pooled, places=12)
        self.assertAlmostEqual(thr2[1], pooled, places=12)
        # sem linhas pontuadas: inf (o treino recusa)
        thr3, _, sources3 = tcn._calibrate_position_thresholds(np.array([np.nan]), np.array([0]), seq, alpha)
        self.assertTrue(np.isinf(thr3).all())
        self.assertEqual(set(sources3), {"sem_linhas"})

    def test_position_thresholds_give_uniform_alert_rate(self):
        """Evidencia edge_pos.py: erro com escala menor nas bordas (0,42-0,62x do meio); um limite unico (da ultima
        posicao) marca 8-13% das linhas do meio. Com threshold por posicao (calibrado numa metade, aplicado na outra)
        a taxa fica ~anomaly_significance_level em todas as posicoes."""
        seq, alpha, n = 24, 0.005, 8000
        rng = np.random.default_rng(1)
        scale = np.r_[np.linspace(0.42, 1.0, 6), np.ones(12), np.linspace(1.0, 0.46, 6)]
        positions = np.tile(np.arange(seq), n)
        calib = (rng.standard_normal(positions.shape) ** 2) * scale[positions]
        holdout = (rng.standard_normal(positions.shape) ** 2) * scale[positions]
        single = np.quantile(calib[positions == seq - 1], 1 - alpha)
        single_rates = np.array([(holdout[positions == p] > single).mean() for p in range(seq)])
        self.assertGreater(single_rates.max(), 0.05)
        thr, _, sources = tcn._calibrate_position_thresholds(calib, positions, seq, alpha)
        self.assertEqual(set(sources), {"posicao"})
        mask = tcn._position_anomaly_mask(holdout, positions, thr)
        rates = np.array([mask[positions == p].mean() for p in range(seq)])
        self.assertTrue(((rates > 0.002) & (rates < 0.01)).all(), rates)
        # grau normalizado: na ultima posicao e o proprio erro; grau > threshold <=> atipico
        degree = tcn._position_normalized_degree(holdout.astype(np.float32), positions, thr)
        last = positions == seq - 1
        np.testing.assert_array_equal(degree[last], holdout.astype(np.float32)[last])
        np.testing.assert_array_equal(degree.astype(np.float64) > thr[-1] * (1 + 1e-6), mask & (degree.astype(np.float64) > thr[-1] * (1 + 1e-6)))
        self.assertLess(np.mean((degree.astype(np.float64) > thr[-1]) != mask), 1e-3)
        unscored = tcn._position_normalized_degree(np.array([np.nan, 1.0], dtype=np.float32), np.array([-1, -1]), thr)
        self.assertTrue(np.isnan(unscored).all())

    # ---- item 8: scheduler antes do early stopping -----------------------------------------------------------------
    def test_patience_leaves_epochs_with_reduced_lr(self):
        """Evidencia sched_es.py: com patience 3 = scheduler_patience + 1 nenhuma epoca treinava com LR reduzido; com
        patience >= scheduler_patience + 2 (5) a sequencia real de val_loss treina 7 epocas com LR reduzido."""
        cfg = tcn.TCN_AUTOENCODER_CONFIG
        self.assertGreaterEqual(cfg.patience, cfg.scheduler_patience + 2)
        real = [0.205750, 0.181254, 0.147851, 0.167938, 0.194316, 0.131391, 0.182670, 0.179463, 0.153432, 0.160242,
                0.123529, 0.144371, 0.145386, 0.134610, 0.142651, 0.141205, 0.148423]
        lrs, stop = _simulate_lr_schedule(real, cfg.learning_rate, cfg.scheduler_factor, cfg.scheduler_patience, cfg.patience)
        self.assertIsNotNone(stop)
        self.assertGreaterEqual(sum(lr < cfg.learning_rate for lr in lrs), 1)
        lrs_old, stop_old = _simulate_lr_schedule(real, cfg.learning_rate, cfg.scheduler_factor, cfg.scheduler_patience, 3)
        self.assertEqual(stop_old, 9)
        self.assertEqual(sum(lr < cfg.learning_rate for lr in lrs_old), 0)
        flat, _ = _simulate_lr_schedule([1.0] + [2.0] * 30, cfg.learning_rate, cfg.scheduler_factor, cfg.scheduler_patience, cfg.patience)
        self.assertGreaterEqual(sum(lr < cfg.learning_rate for lr in flat), 2)

    # ---- item 13: contexto --------------------------------------------------------------------------------------
    def test_attach_context_keeps_tail_of_period_groups_and_scores_last_position(self):
        seq = 4
        context = _group_panel({"A": 10, "B": 2, "C": 7}, start="2024-01-01", seed=0)
        period = _group_panel({"A": 3, "B": 1, "D": 5}, start="2025-01-01", seed=1)
        period["id"] = "p" + period["id"]
        combined, n_ctx = tcn._attach_context(context, period, seq)
        ctx = combined.iloc[:n_ctx]
        # C nao tem linhas no periodo; A fica com as 3 ultimas (seq - 1); B com as 2 que tem
        self.assertEqual(n_ctx, 5)
        self.assertEqual(sorted(ctx["no_conta_5d"].tolist()), ["A", "A", "A", "B", "B"])
        last_a = context[context["no_conta_5d"] == "A"].sort_values("data_lancto")["id"].tolist()[-3:]
        self.assertEqual(sorted(ctx.loc[ctx["no_conta_5d"] == "A", "id"].tolist()), sorted(last_a))
        pd.testing.assert_frame_equal(combined.iloc[n_ctx:].reset_index(drop=True), period.reset_index(drop=True))
        spec = tcn._build_sliding_windows(combined, seq)
        positions = tcn._row_positions(spec)[n_ctx:]
        accounts = period["no_conta_5d"].to_numpy()
        self.assertTrue((positions[accounts == "A"] == seq - 1).all())  # historico suficiente: ultima posicao
        self.assertTrue((positions[accounts == "B"] == -1).all())  # 2 contexto + 1 periodo < seq: nao pontuada
        self.assertEqual(sorted(positions[accounts == "D"].tolist()), [0, 1, 2, 3, 3])  # sem contexto: regra atual
        stats = tcn._short_group_stats(combined, seq, n_ctx)
        self.assertEqual(stats, {"groups_total": 3, "groups_excluded": 1, "rows_total": 9, "rows_excluded": 1})
        self.assertEqual(tcn._short_group_stats(period, seq), {"groups_total": 3, "groups_excluded": 2, "rows_total": 9, "rows_excluded": 4})
        # sem contexto: identidade
        same, zero = tcn._attach_context(None, period, seq)
        self.assertEqual(zero, 0)
        pd.testing.assert_frame_equal(same, period.reset_index(drop=True))

    # ---- item 14: vocabulario so de janelas de treino --------------------------------------------------------------
    def test_vocab_only_tokens_in_training_windows_and_all_embeddings_trained(self):
        """Evidencia untrained_emb.py: contas so de grupos curtos ficavam no vocabulario com embedding aleatorio nunca
        atualizado; agora caem em OOV e todo token do vocabulario (exceto OOV, treinado pela troca OOV) e atualizado."""
        seq = 6
        rng = np.random.default_rng(0)
        df = _group_panel({**{f"1000{i}": 30 for i in range(4)}, **{f"2000{i}": 3 for i in range(3)}}, seed=2)
        old_av, _ = tcn._build_vocabs_from_train(df)
        av, uv = tcn._build_vocabs_from_train(df, seq)
        self.assertIn("20000", old_av)
        self.assertEqual(sorted(av), ["10000", "10001", "10002", "10003", "OOV"])
        self.assertEqual(sorted(av.values()), list(range(len(av))))
        self.assertEqual(sorted(uv.values()), list(range(len(uv))))
        self.assertNotIn("AUTO", uv)

        def _embedding_deltas(vocab: dict[str, int]) -> dict[str, float]:
            n = len(df)
            acc_idx = tcn._map_category_to_index(df["no_conta_5d"], vocab, fill_auto=False)
            unit_idx = tcn._map_category_to_index(df["area_depto"], uv, fill_auto=True)
            spec = tcn._build_sliding_windows(df, seq)
            with tempfile.TemporaryDirectory() as tmpdir:
                ds = _write_dataset(Path(tmpdir), rng.standard_normal((n, 2)).astype(np.float32), acc_idx, unit_idx, spec)
                cfg = replace(tcn.TCN_AUTOENCODER_CONFIG, epochs=2, batch_size=16, train_windows_per_epoch=0, val_subset_windows=0,
                              batch_progress=False, log_epoch_metrics=False, sequence_length=seq)
                tcn.torch.manual_seed(0)
                model = tcn.TcnAutoencoder(2, len(vocab), len(uv), seq, 2, 1, 3, 0.0)
                before = model.account_embedding.weight.detach().clone()
                with (
                    patch("models._tcnautoencoder.CHECKPOINT_PATH", Path(tmpdir) / "ckpt.pt"),
                    patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                    patch("models._tcnautoencoder.log_execution_event"),
                ):
                    tcn._train_model(model, ds, ds, cfg, tcn.torch.device("cpu"), MagicMock(), 11, resume_from_checkpoint=False)
                after = model.account_embedding.weight.detach()
                _release(ds)
            return {tok: float((after[i] - before[i]).norm()) for tok, i in vocab.items()}

        old_deltas = _embedding_deltas(old_av)
        self.assertEqual([old_deltas[f"2000{i}"] for i in range(3)], [0.0, 0.0, 0.0])  # antes: nunca treinados
        new_deltas = _embedding_deltas(av)
        self.assertTrue(all(new_deltas[tok] > 0.0 for tok in av if tok != "OOV"), new_deltas)
        self.assertEqual(tcn._map_category_to_index(pd.Series(["20001"]), av, fill_auto=False).tolist(), [0])

    def test_vocab_indices_contiguous_when_oov_token_sorts_before(self):
        """Evidencia vocab_gap.py: conta ausente (token OOV) + conta alfanumerica > 'OOV' dava indice == len(vocab)."""
        df = pd.DataFrame({"no_conta_5d": ["11101", None, "P2101"], "area_depto": ["A", "B", "C"]})
        av, _ = tcn._build_vocabs_from_train(df)
        self.assertEqual(sorted(av.values()), list(range(len(av))))
        idx = tcn._map_category_to_index(df["no_conta_5d"], av, fill_auto=False)
        tcn.torch.nn.Embedding(len(av), 3)(tcn.torch.from_numpy(idx))  # sem IndexError

    # ---- item 22: checkpoint e escrita atomica ----------------------------------------------------------------------
    def test_train_model_does_not_train_after_exhausted_patience_on_resume(self):
        cfg = replace(TestTcnAutoencoder._tiny_cfg(epochs=10, patience=1, scheduler_patience=5), learning_rate=0.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ds = _single_group_dataset(tmp, n_rows=10, seq=3)
            with (
                patch("models._tcnautoencoder.CHECKPOINT_PATH", tmp / "ckpt.pt"),
                patch("models._tcnautoencoder.tqdm", _tqdm_passthrough),
                patch("models._tcnautoencoder.log_execution_event"),
            ):
                first = tcn._train_model(TestTcnAutoencoder._tiny_model(), ds, ds, cfg, tcn.torch.device("cpu"), MagicMock(), 11, resume_from_checkpoint=True)
                self.assertEqual(first["epochs_ran"], 2)
                self.assertTrue((tmp / "ckpt.pt").exists())
                again = tcn._train_model(TestTcnAutoencoder._tiny_model(), ds, ds, cfg, tcn.torch.device("cpu"), MagicMock(), 11, resume_from_checkpoint=True)
            _release(ds)
        self.assertEqual(again["history"], first["history"])

    def test_atomic_write_json_keeps_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meta.json"
            tcn._atomic_write_json(path, {"a": 1})
            with self.assertRaises(TypeError):
                tcn._atomic_write_json(path, {"a": object()})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"a": 1})
            self.assertEqual([p.name for p in Path(tmpdir).iterdir()], ["meta.json"])
            tcn._atomic_torch_save({"x": 1}, Path(tmpdir) / "model.pt")
            self.assertEqual(tcn.torch.load(Path(tmpdir) / "model.pt", weights_only=False), {"x": 1})

    # ---- item 31: SHAP vetorizado ------------------------------------------------------------------------------
    def test_expected_gradients_matches_shap_gradient_explainer(self):
        """``_compute_shap_values_temporal`` (vetorizado) == o calculo anterior com shap.GradientExplainer (um explainer
        por posicao, blocos de batch_size alvos): diferenca relativa <= 1e-6 (tolerancia documentada; identico bit a bit
        nas medicoes), mesmos passos de pico e mesmo estado final do RNG global do numpy."""
        real_shap, restore = _import_real_shap()
        try:
            if real_shap is None:
                self.skipTest("shap nao instalado")
            tcn.torch.manual_seed(0)
            model = tcn.TcnAutoencoder(2, 4, 3, 6, 3, 2, 3, 0.1).eval()
            rng = np.random.default_rng(0)
            background = rng.standard_normal((15, 6, model.input_dim)).astype(np.float32)
            target = (rng.standard_normal((7, 6, model.input_dim)) * 2).astype(np.float32)
            positions = np.array([5, 0, 5, 3, 5, 5, 0])
            batch_size = 2
            np.random.seed(21)
            ref_values = np.empty((7, model.input_dim), dtype=np.float32)
            ref_peak = np.empty(7, dtype=np.int32)
            for position in np.unique(positions):
                idx = np.flatnonzero(positions == position)
                explainer = real_shap.GradientExplainer(tcn.ReconstructionErrorTemporalModel(model, int(position)), tcn.torch.from_numpy(background))
                arr = np.concatenate(
                    [np.asarray(explainer.shap_values(tcn.torch.from_numpy(target[idx][s : s + batch_size])), dtype=np.float32)[..., 0] for s in range(0, len(idx), batch_size)]
                )
                ref_values[idx] = np.mean(np.abs(arr), axis=1)
                ref_peak[idx] = np.argmax(np.mean(np.abs(arr), axis=2), axis=1)
            state_ref = np.random.get_state()[1].copy()
            np.random.seed(21)
            values, peak_ts, _ = tcn._compute_shap_values_temporal(model, background, target, batch_size, tcn.torch.device("cpu"), positions=positions)
            state_vec = np.random.get_state()[1].copy()
        finally:
            restore()
        rel = float(np.abs(values.astype(np.float64) - ref_values).max() / np.abs(ref_values).max())
        self.assertLessEqual(rel, 1e-6)
        np.testing.assert_array_equal(peak_ts, ref_peak)
        np.testing.assert_array_equal(state_vec, state_ref)


class TestTcnScoreContextAndCheckpoint(unittest.TestCase):
    """Contrato C2 no score (6 meses de uma vez == 6 scores mensais com o contexto correto) e checkpoint apagado so
    depois de persistir o artefato (item 22), num runtime sintetico treinado uma vez."""

    SEQ = 6  # sequence_length de _tcn_runtime_patches

    @classmethod
    def setUpClass(cls):
        import shutil
        from contextlib import ExitStack

        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from _score_only_fixture import SCORE_COLS, build_runtime_root

        cls._rmtree = staticmethod(shutil.rmtree)
        cls._tmp = Path(tempfile.mkdtemp(prefix="tcn_ctx_"))
        cls.root = build_runtime_root(cls._tmp / "rt", n_train=2400, n_test=600, n_score=200)
        cls.score_cols = list(SCORE_COLS)
        art = cls.root / "model_artifacts"
        with ExitStack() as stack:
            for p in _tcn_runtime_patches(cls.root):
                stack.enter_context(p)
            stack.enter_context(patch.dict("os.environ", {"CONTABIL_NONINTERACTIVE": "1", "CONTABIL_TCN_RESUME": "1"}))
            stack.enter_context(patch("models._tcnautoencoder._persist_model", side_effect=OSError("disco cheio")))
            try:
                tcn.main(train_only=True)
                cls.persist_error = None
            except OSError as exc:
                cls.persist_error = exc
        cls.checkpoint_after_failure = (art / "tcnautoencoder_checkpoint.pt").exists()
        cls.model_after_failure = (art / "tcnautoencoder.pt").exists()
        cls.checkpoint_history = (
            tcn.torch.load(art / "tcnautoencoder_checkpoint.pt", map_location="cpu", weights_only=False)["history"] if cls.checkpoint_after_failure else None
        )
        with ExitStack() as stack:
            for p in _tcn_runtime_patches(cls.root):
                stack.enter_context(p)
            stack.enter_context(patch.dict("os.environ", {"CONTABIL_NONINTERACTIVE": "1", "CONTABIL_TCN_RESUME": "1"}))
            cls.train_mock = stack.enter_context(patch("models._tcnautoencoder._train_model", wraps=tcn._train_model))
            tcn.main(train_only=True)
        base = pd.read_parquet(cls.root / "input" / "processed" / "painel_train.parquet")[cls.score_cols]
        # So grupos com historico suficiente (>= SEQ - 1 linhas antes do 1o mes), para toda linha dos 6 meses ter contexto.
        key = base["emp"].astype(str) + "|" + base["no_conta_5d"].astype(str) + "|" + base["area_depto"].astype(str)
        before = base["data_lancto"] < pd.Timestamp("2025-07-01")
        history = before.groupby(key).sum()
        cls.base = base.loc[key.map(history).to_numpy() >= cls.SEQ - 1].reset_index(drop=True)

    @classmethod
    def tearDownClass(cls):
        cls._rmtree(cls._tmp, ignore_errors=True)

    def _score(self, score_df: pd.DataFrame, context_df: pd.DataFrame | None) -> pd.DataFrame:
        from contextlib import ExitStack

        proc = self.root / "input" / "processed"
        score_df.to_parquet(proc / "painel_score.parquet", index=False)
        ctx_path = proc / "painel_score_context.parquet"
        ctx_path.unlink(missing_ok=True)
        if context_df is not None:
            context_df.to_parquet(ctx_path, index=False)
        with ExitStack() as stack:
            for p in _tcn_runtime_patches(self.root):
                stack.enter_context(p)
            tcn.main(score_only=True)
        return pd.read_parquet(self.root / "output" / "tcnautoencoder.parquet")

    def test_checkpoint_kept_until_persist_and_resumed(self):
        self.assertIsInstance(self.persist_error, OSError)
        self.assertTrue(self.checkpoint_after_failure, "checkpoint apagado antes de persistir o artefato")
        self.assertFalse(self.model_after_failure)
        art = self.root / "model_artifacts"
        self.assertFalse((art / "tcnautoencoder_checkpoint.pt").exists(), "checkpoint deve ser removido apos persistir")
        self.assertEqual([p.name for p in art.iterdir() if p.name.endswith(".tmp")], [])
        meta = json.loads((art / "tcnautoencoder_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(self.train_mock.call_count, 1)
        self.assertEqual([h["val_loss"] for h in meta["train"]["history"]], [h["val_loss"] for h in self.checkpoint_history])
        self.assertEqual(meta["score_only_schema_version"], tcn.SCORE_ONLY_SCHEMA_VERSION)
        self.assertEqual(len(meta["position_thresholds"]), self.SEQ)
        self.assertEqual(meta["threshold"], meta["position_thresholds"][-1])
        self.assertGreater(meta["test_context_rows"], 0)
        payload = tcn.torch.load(art / "tcnautoencoder.pt", map_location="cpu", weights_only=False)
        np.testing.assert_array_equal(np.asarray(payload["position_thresholds"]), np.asarray(meta["position_thresholds"]))

    def test_six_months_at_once_equals_six_monthly_scores_with_context(self):
        months = pd.date_range("2025-07-01", periods=7, freq="MS")
        dates = self.base["data_lancto"]
        period = self.base.loc[(dates >= months[0]) & (dates < months[-1])]
        full = self._score(period, self.base.loc[dates < months[0]])
        monthly = []
        for start, stop in zip(months[:-1], months[1:]):
            month_rows = self.base.loc[(dates >= start) & (dates < stop)]
            monthly.append(self._score(month_rows, self.base.loc[dates < start]))
        monthly_df = pd.concat(monthly, ignore_index=True)
        self.assertGreater(len(full), 0)
        self.assertTrue(set(full["id"]).issubset(set(period["id"])), "linha de contexto gravada no output")
        cols = ["id", "atipico", "atipico_degree"]
        left = full[cols].sort_values("id").reset_index(drop=True)
        right = monthly_df[cols].sort_values("id").reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-5, atol=1e-7)

    def test_score_without_context_file_warns_and_scores_group_heads(self):
        import contextlib
        import io

        months = pd.date_range("2025-07-01", periods=2, freq="MS")
        dates = self.base["data_lancto"]
        period = self.base.loc[(dates >= months[0]) & (dates < months[1])]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            out = self._score(period, None)
        self.assertIn("painel_score_context.parquet ausente", stdout.getvalue())
        self.assertTrue(set(out["id"]).issubset(set(period["id"])))


class TestTcnAutoencoderRecalibrateNoop(unittest.TestCase):
    """--recalibrate e no-op por paridade (TCN Autoencoder nao usa contamination): mensagem + evento JSON, sem ler entradas."""

    def test_recalibrate_is_noop_without_reading_panels_or_artifacts(self):
        import contextlib
        import io
        from unittest.mock import MagicMock as _MagicMock

        forbidden = AssertionError("--recalibrate nao deve ler paineis nem artefatos")
        stdout = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("models._tcnautoencoder.get_general_logger", return_value=_MagicMock()))
            log_mock = stack.enter_context(patch("models._tcnautoencoder.log_execution_event"))
            for target in ('models._tcnautoencoder.train_pipeline', 'models._tcnautoencoder.score_pipeline', 'models._tcnautoencoder.torch.load'):
                stack.enter_context(patch(target, side_effect=forbidden))
            stack.enter_context(patch("builtins.open", side_effect=forbidden))
            stack.enter_context(patch("pandas.read_parquet", side_effect=forbidden))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            tcn.main(recalibrate=True)
        out = stdout.getvalue()
        self.assertIn("Modo: recalibrate. TCN Autoencoder nao usa contamination (limite: quantil 1 - anomaly_significance_level = 0.995", out)
        self.assertIn("nada a fazer.", out)
        self.assertEqual(log_mock.call_count, 1)
        self.assertEqual(log_mock.call_args.kwargs["process_step"], "recalibrate - sem contamination (no-op)")
        self.assertIn("nao usa contamination", log_mock.call_args.kwargs["result"])

    def test_recalibrate_is_mutually_exclusive(self):
        for kwargs in ({"score_only": True}, {"train_only": True}, {"score_only": True, "train_only": True}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                tcn.main(recalibrate=True, **kwargs)

    def test_cli_recalibrate_conflicts_with_other_modes(self):
        import subprocess
        import sys

        script = Path(__file__).resolve().parents[1] / "src" / "models" / "_tcnautoencoder.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--recalibrate", "--score-only"], capture_output=True, text=True, timeout=300
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--recalibrate", proc.stderr)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)

