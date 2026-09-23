"""Ida e volta treino -> score-only por subprocess em runtime root sintetico.

Para cada modelo:
1. `python src/models/_<m>.py` (treino + score) gera output/<m>.parquet e o artefato.
2. `python src/models/_<m>.py --score-only` deve reproduzir o mesmo output sem alterar o artefato.
3. Meta sem `score_only_schema_version` deve fazer o score-only falhar pedindo retreino.
4. `--train-only` SEM painel_score presente, seguido de `--score-only` com ele, deve reproduzir o output da
   execucao padrao (treino apartado do score); o meta do treino nao guarda nada derivado do painel_score.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _score_only_fixture import build_runtime_root, read_output, run_model_script  # noqa: E402

# (nome, script, arquivos do artefato que nao podem mudar no score-only)
MODELS: list[tuple[str, str, list[str]]] = [
    ("iqr", "src/models/_iqr.py", []),
    ("mcd", "src/models/_mcd.py", ["mcd.joblib", "mcd_meta.json"]),
    ("copod", "src/models/_copod.py", ["copod.joblib", "copod_meta.json"]),
    ("gmm", "src/models/_gmm.py", ["gmm.joblib", "gmm_meta.json"]),
    ("ecod", "src/models/_ecod.py", ["ecod.joblib", "ecod_meta.json"]),
    ("isoforest", "src/models/_isoforest.py", ["isoforest.joblib", "isoforest_meta.json"]),
    ("hbos", "src/models/_hbos.py", ["hbos.joblib", "hbos_meta.json"]),
    ("benfordregression", "src/models/_benfordregression.py", ["benfordregression.joblib", "benfordregression_meta.json"]),
    ("kdeadaptive", "src/models/_kdeadaptive.py", ["kdeadaptive.joblib", "kdeadaptive_meta.json"]),
    ("knn", "src/models/_knn.py", ["knn.joblib", "knn_meta.json"]),
    ("eif", "src/models/_eif.py", ["eif.joblib", "eif_meta.json"]),
    ("lof", "src/models/_lof.py", ["lof.joblib", "lof_meta.json"]),
    ("fastabod", "src/models/_fastabod.py", ["fastabod.joblib", "fastabod_meta.json"]),
    ("autoencoder", "src/models/_autoencoder.py", ["autoencoder.pt", "autoencoder_meta.json", "dict_account_autoencoder.json", "dict_unit_autoencoder.json"]),
    ("tcnautoencoder", "src/models/_tcnautoencoder.py", ["tcnautoencoder.pt", "tcnautoencoder_meta.json", "dict_account_tcnautoencoder.json", "dict_unit_tcnautoencoder.json"]),
]


# Output da execucao padrao por modelo (preenchido por test_score_only_reproduces_training_run; evita retreinar).
_DEFAULT_OUTPUTS: dict[str, pd.DataFrame] = {}
# Chaves do meta derivadas do painel_score (contagens/estatisticas do score): nunca no meta do treino.
_SCORE_DERIVED_META_KEYS = ("score_rows", "anomaly_rows", "drift_stats_all", "drift_stats_anomalies", "score_nan_rows", "exceedance_rate_1d")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _default_output(root: Path, model_name: str, script: str) -> pd.DataFrame:
    if model_name not in _DEFAULT_OUTPUTS:
        run_model_script(root, script)
        _DEFAULT_OUTPUTS[model_name] = read_output(root, model_name)
    return _DEFAULT_OUTPUTS[model_name]


@pytest.fixture(scope="module")
def runtime_root() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="score_only_rt_"))
    try:
        yield build_runtime_root(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.parametrize("model_name,script,artifact_files", MODELS, ids=[m[0] for m in MODELS])
def test_score_only_reproduces_training_run(runtime_root: Path, model_name: str, script: str, artifact_files: list[str]) -> None:
    artifacts_dir = runtime_root / "model_artifacts"
    output_parquet = runtime_root / "output" / f"{model_name}.parquet"

    run_model_script(runtime_root, script)
    assert output_parquet.exists(), f"treino nao gerou {output_parquet}"
    expected = read_output(runtime_root, model_name)
    _DEFAULT_OUTPUTS[model_name] = expected
    hashes_before = {name: _sha256(artifacts_dir / name) for name in artifact_files}
    for name in artifact_files:
        if name.endswith("_meta.json"):
            meta = json.loads((artifacts_dir / name).read_text(encoding="utf-8"))
            assert meta.get("score_only_schema_version", 0) >= 1, f"{name} sem score_only_schema_version"
            assert "global_avg" in meta and "global_median" in meta, f"{name} sem global_avg/global_median"

    output_parquet.unlink()
    proc = run_model_script(runtime_root, script, "--score-only")
    assert output_parquet.exists(), "score-only nao gerou o parquet de saida"
    if artifact_files:
        assert "score (artefato:" in proc.stdout.lower(), "score-only nao anunciou o artefato carregado na saida"

    actual = read_output(runtime_root, model_name)
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-5, atol=1e-6, check_dtype=False)

    hashes_after = {name: _sha256(artifacts_dir / name) for name in artifact_files}
    assert hashes_after == hashes_before, "score-only alterou artefatos do modelo"


@pytest.mark.parametrize("model_name,script,artifact_files", MODELS, ids=[m[0] for m in MODELS])
def test_train_only_without_score_panel_then_score_only(runtime_root: Path, model_name: str, script: str, artifact_files: list[str]) -> None:
    """--train-only sem painel_score + --score-only == execucao padrao (mesmo output)."""
    artifacts_dir = runtime_root / "model_artifacts"
    output_parquet = runtime_root / "output" / f"{model_name}.parquet"
    score_panel = runtime_root / "input" / "processed" / "painel_score.parquet"
    hidden_panel = score_panel.with_name("painel_score.parquet.oculto")
    expected = _default_output(runtime_root, model_name, script)

    output_parquet.unlink(missing_ok=True)
    score_panel.rename(hidden_panel)
    try:
        run_model_script(runtime_root, script, "--train-only")
    finally:
        hidden_panel.rename(score_panel)
    assert not output_parquet.exists(), "--train-only gravou output do score"
    for name in artifact_files:
        assert (artifacts_dir / name).exists(), f"--train-only nao gerou {name}"
        if name.endswith("_meta.json"):
            meta = json.loads((artifacts_dir / name).read_text(encoding="utf-8"))
            leaked = [key for key in _SCORE_DERIVED_META_KEYS if key in meta]
            assert not leaked, f"{name} com chaves derivadas do painel_score: {leaked}"
            assert "score" not in (meta.get("input_files") or {}), f"{name} referencia painel_score em input_files"

    run_model_script(runtime_root, script, "--score-only")
    actual = read_output(runtime_root, model_name)
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-5, atol=1e-6, check_dtype=False)


@pytest.mark.parametrize(
    "model_name,script,artifact_files",
    [m for m in MODELS if m[2]],
    ids=[m[0] for m in MODELS if m[2]],
)
def test_score_only_fails_without_schema_version(runtime_root: Path, model_name: str, script: str, artifact_files: list[str]) -> None:
    artifacts_dir = runtime_root / "model_artifacts"
    meta_name = next(n for n in artifact_files if n.endswith("_meta.json"))
    meta_path = artifacts_dir / meta_name
    if not meta_path.exists():
        pytest.skip("depende do teste de ida e volta ter treinado o modelo")
    original = meta_path.read_bytes()
    meta = json.loads(original.decode("utf-8"))
    meta.pop("score_only_schema_version", None)
    meta_path.write_text(json.dumps(meta, ensure_ascii=True, indent=2), encoding="utf-8")
    try:
        with pytest.raises(RuntimeError) as exc_info:
            run_model_script(runtime_root, script, "--score-only")
        message = str(exc_info.value)
        assert "score_only_schema_version" in message or "score-only" in message.lower()
    finally:
        meta_path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
