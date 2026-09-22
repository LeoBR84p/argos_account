from pathlib import Path
from typing import Any
from datetime import datetime
import json
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event
from paths import DICT_IQR_PATH, IQR_OUTPUT_CSV_PATH, IQR_OUTPUT_PARQUET_PATH, OUTPUT_DIR, PANEL_SCORE_PATH


def main(score_only: bool = False) -> None:
	"""Gera arquivo de atipicos por IQR com base no dicionario do treino.

	O IQR nao possui etapa de treino neste modulo: os limites vem de dict_iqr.json
	(gerado por features.py). Logo, `score_only` e aceito apenas por paridade de CLI
	com os demais modelos e nao altera o comportamento.
	"""
	logger = get_general_logger(__file__)
	total_steps = 6
	source_path = PANEL_SCORE_PATH
	dict_path = DICT_IQR_PATH
	if not source_path.exists():
		raise FileNotFoundError(f"Arquivo nao encontrado: {source_path}")
	if not dict_path.exists():
		raise FileNotFoundError(f"Dicionario IQR nao encontrado: {dict_path}")

	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	out_csv = IQR_OUTPUT_CSV_PATH
	out_parquet = IQR_OUTPUT_PARQUET_PATH

	with tqdm(total=total_steps, desc="Pipeline IQR", unit="etapa") as pbar:
		step_start = datetime.now()
		df = pd.read_parquet(source_path, engine="pyarrow")
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"1/{total_steps} - carregar painel_score",
			start_time=step_start,
			end_time=step_end,
			result=f"registros_lidos={len(df)}",
		)
		pbar.set_postfix_str(f"lidos={len(df):,}")
		pbar.update(1)

		step_start = datetime.now()
		_validate_required_columns(df)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"2/{total_steps} - validar colunas obrigatorias",
			start_time=step_start,
			end_time=step_end,
			result="colunas_ok",
		)
		pbar.update(1)

		step_start = datetime.now()
		df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")
		df = _prepare_account_keys(df)
		df["area_depto"] = df["area_depto"].astype(str)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"3/{total_steps} - preparar chaves",
			start_time=step_start,
			end_time=step_end,
			result=f"registros_preparados={len(df)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_df, dict_1d_df = _load_iqr_dictionary(dict_path)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"4/{total_steps} - carregar dicionario iqr",
			start_time=step_start,
			end_time=step_end,
			result=f"pares={len(dict_df)}; fallback_1d={len(dict_1d_df)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		out_df = _build_output(df, dict_df, dict_1d_df)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"5/{total_steps} - detectar atipicos",
			start_time=step_start,
			end_time=step_end,
			result=f"atipicos={len(out_df)}",
		)
		pbar.set_postfix_str(f"atipicos={len(out_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		_save_parquet(out_df, out_parquet)
		_save_csv_brl(out_df, out_csv)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"6/{total_steps} - gravar parquet e csv",
			start_time=step_start,
			end_time=step_end,
			result=f"parquet_registros={len(out_df)}",
		)
		pbar.update(1)

	print(f"CSV salvo: {out_csv}")
	print(f"Parquet salvo: {out_parquet}")
	print(f"Total de registros atipicos: {len(out_df):,}")
	if score_only:
		print(f"Modo: score-only (artefato: {dict_path}; o IQR nao possui treino neste modulo)")


def _validate_required_columns(df: pd.DataFrame) -> None:
	required_cols = [
		"id",
		"emp",
		"no_doc",
		"tipo_doc",
		"no_conta_5d",
		"area_depto",
		"data_lancto",
		"mont_mi",
	]
	missing = [c for c in required_cols if c not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes: {missing}")


def _prepare_account_keys(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	if "no_conta" in df.columns:
		df["no_conta_1d"] = df["no_conta"].astype(str).str[0]
	else:
		df["no_conta_1d"] = df["no_conta_5d"].str[0]

	df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")
	df["sign"] = df["mont_mi"].apply(lambda x: "positive" if pd.notna(x) and x >= 0 else "negative")

	return df


def _load_iqr_dictionary(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)

	rows = payload.get("rows", [])
	rows_1d = payload.get("rows_no_conta_1d", [])
	if not isinstance(rows, list):
		raise ValueError("Formato invalido de dict_iqr.json: campo 'rows' deve ser lista")
	if not isinstance(rows_1d, list):
		raise ValueError("Formato invalido de dict_iqr.json: campo 'rows_no_conta_1d' deve ser lista")

	dict_df = pd.DataFrame(rows)
	dict_1d_df = pd.DataFrame(rows_1d)
	required_cols = ["no_conta_5d", "area_depto", "sign", "iqr", "lower_bound", "upper_bound", "avg", "median"]
	missing = [c for c in required_cols if c not in dict_df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes no dicionario IQR: {missing}")
	required_cols_1d = ["no_conta_1d", "sign", "iqr", "lower_bound", "upper_bound", "avg", "median"]
	missing_1d = [c for c in required_cols_1d if c not in dict_1d_df.columns]
	if missing_1d:
		raise KeyError(f"Colunas obrigatorias ausentes no dicionario IQR global: {missing_1d}")

	dict_df["no_conta_5d"] = dict_df["no_conta_5d"].astype(str)
	dict_df["area_depto"] = dict_df["area_depto"].astype(str)
	dict_df["sign"] = dict_df["sign"].astype(str)
	dict_1d_df["no_conta_1d"] = dict_1d_df["no_conta_1d"].astype(str)
	dict_1d_df["sign"] = dict_1d_df["sign"].astype(str)
	for col in ["iqr", "lower_bound", "upper_bound", "avg", "median"]:
		dict_df[col] = pd.to_numeric(dict_df[col], errors="coerce")
		dict_1d_df[col] = pd.to_numeric(dict_1d_df[col], errors="coerce")

	return dict_df, dict_1d_df


def _build_output(df: pd.DataFrame, dict_df: pd.DataFrame, dict_1d_df: pd.DataFrame) -> pd.DataFrame:
	dict_pair = dict_df.rename(columns={
		"iqr": "iqr_pair",
		"lower_bound": "lower_bound_pair",
		"upper_bound": "upper_bound_pair",
		"avg": "avg_pair",
		"median": "median_pair",
	})
	dict_global = dict_1d_df.rename(columns={
		"iqr": "iqr_1d",
		"lower_bound": "lower_bound_1d",
		"upper_bound": "upper_bound_1d",
		"avg": "avg_1d",
		"median": "median_1d",
	})

	enriched = df.merge(
		dict_pair,
		on=["no_conta_5d", "area_depto", "sign"],
		how="left",
		validate="many_to_one",
	)
	enriched = enriched.merge(
		dict_global,
		on=["no_conta_1d", "sign"],
		how="left",
		validate="many_to_one",
	)

	enriched["iqr"] = enriched["iqr_pair"].combine_first(enriched["iqr_1d"])
	enriched["lower_bound"] = enriched["lower_bound_pair"].combine_first(enriched["lower_bound_1d"])
	enriched["upper_bound"] = enriched["upper_bound_pair"].combine_first(enriched["upper_bound_1d"])
	enriched["avg"] = enriched["avg_pair"].combine_first(enriched["avg_1d"])
	enriched["median"] = enriched["median_pair"].combine_first(enriched["median_1d"])
	enriched["iqr_nivel"] = "no_match"
	enriched.loc[enriched["iqr_pair"].notna(), "iqr_nivel"] = "par_no_conta_5d_area_depto"
	enriched.loc[enriched["iqr_pair"].isna() & enriched["iqr_1d"].notna(), "iqr_nivel"] = "fallback_no_conta_1d"

	enriched["atipico"] = (
		(enriched["mont_mi"] > enriched["upper_bound"])
		| (enriched["mont_mi"] < enriched["lower_bound"])
	).astype("int8")
	enriched["atipico"] = enriched["atipico"].fillna(0).astype("int8")

	selected_cols = [
		"id",
		"emp",
		"no_doc",
		"tipo_doc",
		"no_conta_5d",
		"area_depto",
		"data_lancto",
		"mont_mi",
		"iqr",
		"upper_bound",
		"lower_bound",
		"atipico",
		"iqr_nivel",
		"avg",
		"median",
	]

	out_df = enriched.loc[enriched["atipico"] == 1, selected_cols].copy()
	out_df["data_lancto"] = pd.to_datetime(out_df["data_lancto"], errors="coerce")
	return out_df


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, path, compression="snappy")


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")

	money_cols = [
		"mont_mi",
		"iqr",
		"upper_bound",
		"lower_bound",
		"avg",
		"median",
	]

	for col in money_cols:
		csv_df[col] = csv_df[col].apply(_format_brl_number)

	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_number(value: Any) -> str:
	if pd.isna(value):
		return ""
	num = float(value)
	us = f"{num:,.2f}"
	return us.replace(",", "_").replace(".", ",").replace("_", ".")


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Aplica o dicionario IQR (dict_iqr.json) ao painel_score.")
	parser.add_argument(
		"--score-only",
		action="store_true",
		help="Aceito por paridade com os demais modelos; o IQR ja e somente score (limites vem de dict_iqr.json).",
	)
	args = parser.parse_args()
	main(score_only=args.score_only)
