from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any
import hashlib
import json


SRC_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SRC_DIR / "config.py"
OUTPUT_PATH = SRC_DIR / "config.json"


# Prefixos usados para agrupar parâmetros por modelo.
MODEL_PREFIXES: dict[str, str] = {
    "ISOFOR_": "isofor",
    "EIF_": "eif",
    "IK_": "ik",
    "KNN_": "knn",
    "FABOD_": "fastabod",
    "MCD_": "mcd",
    "GMM_": "gmm",
    "LOF_": "lof",
    "ECOD_": "ecod",
    "HBOS_": "hbos",
    "COPOD_": "copod",
    "BENFORDREGRESSION_": "benfordregression",
    "KDEADAPTIVE_": "kdeadaptive",
    "ENSEMBLER_": "ensembler",
    "BENFORD_": "benford",
}

# Instâncias de config (dataclass) que também entram em models.
MODEL_INSTANCES: dict[str, str] = {
    "AUTOENCODER_CONFIG": "autoencoder",
    "TCN_AUTOENCODER_CONFIG": "tcn_autoencoder",
}


def _load_config_module(config_path: Path) -> ModuleType:
    spec = spec_from_file_location("config_module_for_json", str(config_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Falha ao carregar módulo de configuração: {config_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _to_plain_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _to_plain_value(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _to_plain_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain_value(v) for v in value]
    if isinstance(value, tuple):
        return [_to_plain_value(v) for v in value]
    if isinstance(value, set):
        return [_to_plain_value(v) for v in sorted(value, key=lambda x: str(x))]
    if isinstance(value, Path):
        return str(value)
    return value


def _is_supported_constant(name: str, value: Any) -> bool:
    if not name.isupper():
        return False
    if callable(value):
        return False
    if isinstance(value, type):
        return False
    if isinstance(value, ModuleType):
        return False
    return True


def _partition_constants(module: ModuleType) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    globals_block: dict[str, Any] = {}
    models_block: dict[str, dict[str, Any]] = {}

    for model_name in MODEL_PREFIXES.values():
        models_block[model_name] = {}
    for model_name in MODEL_INSTANCES.values():
        models_block.setdefault(model_name, {})

    for name in sorted(module.__dict__.keys()):
        value = module.__dict__[name]
        if not _is_supported_constant(name, value):
            continue

        # Configs completas (dataclass instanciada), ex.: AUTOENCODER_CONFIG.
        if name in MODEL_INSTANCES:
            models_block[MODEL_INSTANCES[name]] = _to_plain_value(value)
            continue

        # Constantes por prefixo de modelo, ex.: ISOFOR_*, KNN_*, etc.
        matched_prefix = None
        matched_model = None
        for prefix, model_name in MODEL_PREFIXES.items():
            if name.startswith(prefix):
                matched_prefix = prefix
                matched_model = model_name
                break

        if matched_prefix is not None and matched_model is not None:
            param_name = name[len(matched_prefix):].lower()
            models_block[matched_model][param_name] = _to_plain_value(value)
        else:
            globals_block[name.lower()] = _to_plain_value(value)

    # Remove grupos vazios para deixar o JSON mais limpo.
    models_block = {k: v for k, v in models_block.items() if v}
    return globals_block, models_block


def config_text_sha256(data: bytes | str) -> str:
    """SHA-256 do conteudo de config.py com fins de linha normalizados (CRLF -> LF).

    O hash amarra config.json ao config.py (probability.py aborta se divergir). Sobre os bytes crus, o
    mesmo config.py com CRLF (checkout no Windows com core.autocrlf, ou editor que grava CRLF) tinha
    outro hash e probability.py abortava com "config.json desatualizado" sem nada ter mudado. Mesma
    funcao usada por probability.py (via config_sha256) e set_contamination.py (hashes da auditoria).
    """
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def config_sha256(config_path: Path) -> str | None:
    """SHA-256 de config.py (fins de linha normalizados, ver config_text_sha256); None se o arquivo nao existe."""
    try:
        return config_text_sha256(Path(config_path).read_bytes())
    except (FileNotFoundError, OSError):
        return None


def build_json_payload(config_path: Path) -> dict[str, Any]:
    module = _load_config_module(config_path)
    globals_block, models_block = _partition_constants(module)

    return {
        "_meta": {
            "generator": "convert_config2json.py",
            "source": config_path.name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "description": "Parametros globais e por modelo extraidos de config.py",
            # Permite a consumidores (probability.py) verificar se o JSON reflete o config.py atual.
            "config_sha256": config_sha256(config_path),
        },
        "globals": globals_block,
        "models": {k: models_block[k] for k in sorted(models_block.keys())},
    }


def write_config_json(config_path: Path = CONFIG_PATH, output_path: Path | None = None) -> Path:
    """Gera o JSON a partir de config_path. Por padrao grava config.json ao lado do config.py."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {config_path}")
    target = Path(output_path) if output_path is not None else config_path.with_name("config.json")
    payload = build_json_payload(config_path)
    with open(target, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    return target


def main() -> None:
    """Regenera src/config.json. Rode sempre que editar src/config.py a mao (set_contamination.py ja o faz)."""
    target = write_config_json(CONFIG_PATH, OUTPUT_PATH)
    print(f"Configuração JSON gerada em: {target}")


if __name__ == "__main__":
    main()
