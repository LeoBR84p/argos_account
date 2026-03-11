import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import END_TRAIN, MIN_OCCURRENCES, RARE_CODE, START_TRAIN, VECTOR_SIZE
from paths import INPUT_DIR, MODELS_DIR


def main() -> None:
	parquet_path = Path(INPUT_DIR) / "lanc_contabeis_sap.parquet"
	if not parquet_path.exists():
		raise FileNotFoundError(f"Arquivo nao encontrado: {parquet_path}")

	df = pd.read_parquet(parquet_path, engine="pyarrow")
	if "data_lancto" not in df.columns:
		raise KeyError("Coluna obrigatoria ausente: data_lancto")
	if "no_conta_5d" not in df.columns:
		raise KeyError("Coluna obrigatoria ausente: no_conta_5d")
	if "area_depto" not in df.columns:
		raise KeyError("Coluna obrigatoria ausente: area_depto")

	df["data_lancto"] = pd.to_datetime(df["data_lancto"], errors="coerce")
	start_dt = pd.to_datetime(START_TRAIN)
	end_dt = pd.to_datetime(END_TRAIN)

	train_df = df.loc[
		(df["data_lancto"] >= start_dt) & (df["data_lancto"] <= end_dt)
	].copy()

	print(f"Linhas no periodo de treino [{START_TRAIN} a {END_TRAIN}]: {len(train_df):,}")

	dict_account = _build_embedding_dict(
		train_df["no_conta_5d"],
		label="no_conta_5d",
	)
	dict_unit = _build_embedding_dict(
		train_df["area_depto"],
		label="area_depto",
		required_tokens=["AUTO"],
	)

	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	account_path = Path(MODELS_DIR) / "dict_account.json"
	unit_path = Path(MODELS_DIR) / "dict_unit.json"

	with account_path.open("w", encoding="utf-8") as f:
		json.dump(dict_account, f, ensure_ascii=False, indent=2)

	with unit_path.open("w", encoding="utf-8") as f:
		json.dump(dict_unit, f, ensure_ascii=False, indent=2)

	print(f"Dicionario salvo: {account_path}")
	print(f"Dicionario salvo: {unit_path}")


def _normalize_value(value: Any, null_token: str) -> str:
	if bool(pd.isna(value)):
		return null_token
	text = str(value).strip()
	return text if text else null_token


def _vector_from_code(code: str, vector_size: int) -> list[float]:
	# Vetor deterministico para garantir reprodutibilidade entre execucoes.
	digest = hashlib.sha256(code.encode("utf-8")).digest()
	seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
	rng = np.random.default_rng(seed)
	vec = rng.normal(loc=0.0, scale=1.0, size=vector_size)
	return np.round(vec, 6).tolist()


def _build_embedding_dict(
	series: pd.Series,
	label: str,
	min_occurrences: int = MIN_OCCURRENCES,
	vector_size: int = VECTOR_SIZE,
	rare_code: str = RARE_CODE,
	required_tokens: list[str] | None = None,
) -> dict[str, object]:
	if required_tokens is None:
		required_tokens = []
	
	values = series.map(lambda v: _normalize_value(v, null_token="__NULL__"))
	counts = values.value_counts(dropna=False)

	valid_values: list[str] = []
	token_to_code: dict[str, str] = {}

	for token, count in tqdm(
		counts.items(),
		total=len(counts),
		desc=f"Mapeando {label}",
	):
		token_str = str(token)
		if int(count) > min_occurrences:
			valid_values.append(token_str)
		else:
			token_to_code[token_str] = rare_code
	
	# Força inclusão de tokens obrigatórios (ex: AUTO para area_depto)
	for req_token in required_tokens:
		if req_token not in valid_values and req_token not in token_to_code:
			valid_values.append(req_token)

	valid_values = sorted(valid_values)
	for idx, token in enumerate(
		tqdm(valid_values, total=len(valid_values), desc=f"Codificando {label}")
	):
		token_to_code[token] = f"V{idx + 1:03d}"

	code_to_token: dict[str, str] = {code: token for token, code in token_to_code.items()}
	code_to_token[rare_code] = "__RARE_OR_LOW_FREQUENCY__"

	unique_codes = sorted(set(token_to_code.values()))
	if rare_code not in unique_codes:
		unique_codes.append(rare_code)

	code_to_vector: dict[str, list[float]] = {}
	for code in tqdm(unique_codes, total=len(unique_codes), desc=f"Vetorizando {label}"):
		code_to_vector[code] = _vector_from_code(code, vector_size)

	return {
		"meta": {
			"field": label,
			"start_train": START_TRAIN,
			"end_train": END_TRAIN,
			"min_occurrences": min_occurrences,
			"rare_code": rare_code,
			"vector_size": vector_size,
			"total_rows": int(len(values)),
			"total_unique_values": int(len(counts)),
			"total_valid_values": int(len(valid_values)),
		},
		"token_to_code": token_to_code,
		"code_to_token": code_to_token,
		"code_to_vector": code_to_vector,
	}


if __name__ == "__main__":
	main()