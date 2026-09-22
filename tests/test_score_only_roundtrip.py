"""Ida e volta treino -> score-only por subprocess em runtime root sintetico.

Para cada modelo:
1. `python src/models/_<m>.py` (treino + score) gera output/<m>.parquet e o artefato.
2. `python src/models/_<m>.py --score-only` deve reproduzir o mesmo output sem alterar o artefato.
3. Meta sem `score_only_schema_version` deve fazer o score-only falhar pedindo retreino.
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        assert "score-only" in proc.stdout.lower(), "score-only nao anunciou o modo na saida"

    actual = read_output(runtime_root, model_name)
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-5, atol=1e-6, check_dtype=False)

    hashes_after = {name: _sha256(artifacts_dir / name) for name in artifact_files}
    assert hashes_after == hashes_before, "score-only alterou artefatos do modelo"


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
