from pathlib import Path
from typing import Any
from datetime import datetime
import json
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from config import IQR_MIN_GROUP_N, IQR_MULTIPLIER
from helpers import get_general_logger, log_execution_event
from paths import DICT_IQR_PATH, IQR_OUTPUT_CSV_PATH, IQR_OUTPUT_PARQUET_PATH, OUTPUT_DIR, PANEL_SCORE_PATH

LEVEL_PAIR = "par_no_conta_5d_area_depto"
LEVEL_FALLBACK_1D = "fallback_no_conta_1d"
LEVEL_NO_MATCH = "no_match"


def main(score_only: bool = False, train_only: bool = False, recalibrate: bool = False) -> None:
	"""Gera arquivo de atipicos por IQR com base no dicionario do treino.

	O IQR nao possui etapa de treino neste modulo: os limites vem de dict_iqr.json
	(gerado por features.py sobre mont_mi BRUTO do treino, com n/q1/q3 por grupo). Logo,
	`score_only` e aceito apenas por paridade de CLI com os demais modelos e nao altera o
	comportamento, e `train_only` e um no-op (so registra a mensagem; nao le painel_score nem
	grava saida): o "treino" do IQR e o dict_iqr.json de features.py. `train_only` seguido de
	`score_only` equivale a execucao padrao. `recalibrate` tambem e no-op por paridade: o IQR nao usa
	contamination (o limite e Q1/Q3 -/+ IQR_MULTIPLIER * IQR do dict_iqr.json).

	Nivel usado por linha (coluna iqr_nivel): par (no_conta_5d, area_depto, sign) com
	n >= IQR_MIN_GROUP_N; senao fallback (no_conta_1d, sign) com n >= IQR_MIN_GROUP_N; senao
	no_match (sem limites; nunca atipico). Com n muito pequeno o IQR e ~0 e qualquer valor
	diferente viraria atipico. As contagens por nivel sao impressas e registradas no log.
	"""
	if sum(bool(flag) for flag in (score_only, train_only, recalibrate)) > 1:
		raise ValueError("score_only, train_only e recalibrate sao mutuamente exclusivos")
	if recalibrate:
		_recalibrate_noop()
		return
	logger = get_general_logger(__file__)
	if train_only:
		now = datetime.now()
		message = (
			f"IQR sem treino neste modulo: os limites vem de {DICT_IQR_PATH} (gerado por src/features.py); "
			"--train-only nao faz nada (nao le painel_score nem grava saida)"
		)
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step="train-only - sem treino (no-op)",
			start_time=now,
			end_time=now,
			result=message,
		)
		print(f"Modo: train-only. {message}")
		return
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
		df = _prepare_account_keys(df)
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
			result=f"pares={len(dict_df)}; fallback_1d={len(dict_1d_df)}; min_group_n={int(IQR_MIN_GROUP_N)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		out_df, level_counts = _build_output(df, dict_df, dict_1d_df, return_level_counts=True)
		step_end = datetime.now()
		counts_text = "; ".join(f"{key}={value}" for key, value in level_counts.items())
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"5/{total_steps} - detectar atipicos",
			start_time=step_start,
			end_time=step_end,
			result=f"atipicos={len(out_df)}; {counts_text}",
		)
		print(f"Niveis de referencia IQR: {counts_text}")
		if level_counts[LEVEL_NO_MATCH] > 0:
			print(
				f"AVISO [{Path(__file__).name}]: {level_counts[LEVEL_NO_MATCH]:,} linhas sem referencia no dict_iqr "
				f"(nem par nem no_conta_1d com n >= {int(IQR_MIN_GROUP_N)}); nao sao avaliadas pelo IQR"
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
		print(f"Score (artefato: {dict_path}; o IQR nao possui treino neste modulo)")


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


def _normalize_area(series: pd.Series) -> pd.Series:
	"""Mesma normalizacao de area_depto dos modelos: strip; nulo/vazio -> "AUTO"."""
	return series.fillna("AUTO").astype(str).str.strip().replace("", "AUTO")


def _prepare_account_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Chaves do dict_iqr no painel: no_conta_5d/no_conta_1d, area_depto normalizada e sinal do mont_mi BRUTO."""
	df = df.copy()
	df["no_conta_5d"] = df["no_conta_5d"].astype(str)
	df["no_conta_1d"] = df["no_conta_5d"].str[0]
	df["area_depto"] = _normalize_area(df["area_depto"])
	df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")
	# mont_mi NaN nao tem sinal: fica sem referencia (no_match) e nunca e atipico
	df["sign"] = np.where(df["mont_mi"].isna(), None, np.where(df["mont_mi"].ge(0), "positive", "negative"))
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
	feature = payload.get("feature")
	if feature is not None and str(feature) != "mont_mi":
		raise ValueError(
			f"dict_iqr.json calculado sobre {feature!r}; o contrato exige mont_mi BRUTO (sinal e quartis do valor real). "
			"Reexecute src/features.py"
		)
	required_cols = ["no_conta_5d", "area_depto", "sign", "n", "iqr", "lower_bound", "upper_bound", "avg", "median"]
	missing = [c for c in required_cols if c not in dict_df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes no dicionario IQR: {missing}. Reexecute src/features.py")
	required_cols_1d = ["no_conta_1d", "sign", "n", "iqr", "lower_bound", "upper_bound", "avg", "median"]
	missing_1d = [c for c in required_cols_1d if c not in dict_1d_df.columns]
	if missing_1d:
		raise KeyError(f"Colunas obrigatorias ausentes no dicionario IQR global: {missing_1d}. Reexecute src/features.py")

	dict_df["no_conta_5d"] = dict_df["no_conta_5d"].astype(str)
	dict_df["area_depto"] = _normalize_area(dict_df["area_depto"])
	dict_df["sign"] = dict_df["sign"].astype(str)
	dict_1d_df["no_conta_1d"] = dict_1d_df["no_conta_1d"].astype(str)
	dict_1d_df["sign"] = dict_1d_df["sign"].astype(str)
	for col in ["n", "iqr", "lower_bound", "upper_bound", "avg", "median"]:
		dict_df[col] = pd.to_numeric(dict_df[col], errors="coerce")
		dict_1d_df[col] = pd.to_numeric(dict_1d_df[col], errors="coerce")

	return dict_df, dict_1d_df


def _build_output(
	df: pd.DataFrame,
	dict_df: pd.DataFrame,
	dict_1d_df: pd.DataFrame,
	*,
	return_level_counts: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, int]]:
	"""Aplica os limites do dict_iqr ao painel e devolve so as linhas atipicas.

	Nivel por linha: par (no_conta_5d, area_depto, sign) se n_par >= IQR_MIN_GROUP_N; senao
	(no_conta_1d, sign) se n_1d >= IQR_MIN_GROUP_N; senao no_match (sem limites, nunca atipico).
	Com return_level_counts=True devolve tambem a contagem de linhas por nivel (inclui
	`fallback_1d_por_n_pequeno`: linhas cujo par existe mas tem n < IQR_MIN_GROUP_N).
	"""
	value_cols = ["iqr", "lower_bound", "upper_bound", "avg", "median"]
	dict_pair = dict_df.rename(columns={col: f"{col}_pair" for col in ["n", *value_cols]})
	dict_global = dict_1d_df.rename(columns={col: f"{col}_1d" for col in ["n", *value_cols]})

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

	min_n = int(IQR_MIN_GROUP_N)
	pair_found = enriched["iqr_pair"].notna()
	use_pair = pair_found & (enriched["n_pair"] >= min_n)
	use_1d = ~use_pair & enriched["iqr_1d"].notna() & (enriched["n_1d"] >= min_n)
	for col in value_cols:
		enriched[col] = np.where(use_pair, enriched[f"{col}_pair"], np.where(use_1d, enriched[f"{col}_1d"], np.nan))
	enriched["iqr_nivel"] = np.where(use_pair, LEVEL_PAIR, np.where(use_1d, LEVEL_FALLBACK_1D, LEVEL_NO_MATCH))

	# NaN (no_match ou mont_mi ausente) nunca e atipico: comparacoes com NaN sao False
	enriched["atipico"] = (
		(enriched["mont_mi"] > enriched["upper_bound"])
		| (enriched["mont_mi"] < enriched["lower_bound"])
	).astype("int8")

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
	if not return_level_counts:
		return out_df
	level_counts = {
		LEVEL_PAIR: int(use_pair.sum()),
		LEVEL_FALLBACK_1D: int(use_1d.sum()),
		"fallback_1d_por_n_pequeno": int((use_1d & pair_found).sum()),
		LEVEL_NO_MATCH: int((~use_pair & ~use_1d).sum()),
	}
	return out_df, level_counts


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


def _recalibrate_noop() -> None:
	"""--recalibrate por paridade com os modelos com contamination: IQR nao usa contamination, entao so
	imprime a mensagem e registra o evento JSON; nao le paineis nem artefatos e nao grava nada."""
	now = datetime.now()
	message = (
		f"IQR nao usa contamination (limite: Q1 - k*IQR e Q3 + k*IQR por grupo, gravados em dict_iqr.json por src/features.py, "
		f"k = IQR_MULTIPLIER = {IQR_MULTIPLIER:g}); nada a fazer."
	)
	log_execution_event(
		get_general_logger(__file__),
		executed_file=__file__,
		process_step="recalibrate - sem contamination (no-op)",
		start_time=now,
		end_time=now,
		result=message,
	)
	print(f"Modo: recalibrate. {message}")


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Aplica o dicionario IQR (dict_iqr.json) ao painel_score.")
	mode = parser.add_mutually_exclusive_group()
	mode.add_argument(
		"--score-only",
		action="store_true",
		help="Aceito por paridade com os demais modelos; o IQR ja e somente score (limites vem de dict_iqr.json).",
	)
	mode.add_argument(
		"--train-only",
		action="store_true",
		help="No-op por paridade com os demais modelos: o IQR nao treina (dict_iqr.json vem de features.py); nao le painel_score.",
	)
	mode.add_argument(
		"--recalibrate",
		action="store_true",
		help="No-op por paridade com os modelos com contamination: o IQR nao usa contamination (limite = IQR_MULTIPLIER); nao le paineis nem artefatos.",
	)
	args = parser.parse_args()
	main(score_only=args.score_only, train_only=args.train_only, recalibrate=args.recalibrate)
