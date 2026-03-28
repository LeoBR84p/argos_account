from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from config import END_SCORE, ENSEMBLER_ENABLE_DEGREE_PERCENTILES, ENSEMBLER_MIN_MODELS, START_SCORE, TOTALLY_ATYPICAL
from helpers import get_general_logger, log_execution_event
from paths import (
	AUTOENCODER_OUTPUT_PARQUET_PATH,
	BENFORDREGRESSION_OUTPUT_PARQUET_PATH,
	COPOD_OUTPUT_PARQUET_PATH,
	EIF_OUTPUT_PARQUET_PATH,
	ECOD_OUTPUT_PARQUET_PATH,
	FABOD_OUTPUT_PARQUET_PATH,
	GMM_OUTPUT_PARQUET_PATH,
	HBOS_OUTPUT_PARQUET_PATH,
	IQR_OUTPUT_PARQUET_PATH,
	ISOFOREST_OUTPUT_PARQUET_PATH,
	KDEADAPTIVE_OUTPUT_PARQUET_PATH,
	KNN_OUTPUT_PARQUET_PATH,
	LOF_OUTPUT_PARQUET_PATH,
	MCD_OUTPUT_PARQUET_PATH,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	TCN_AUTOENCODER_OUTPUT_PARQUET_PATH,
)


KEY_COLUMNS = ["emp", "no_doc", "data_lancto_key"]
BASE_COLUMNS = [
	"id",
	"emp",
	"no_doc",
	"tipo_doc",
	"no_conta_5d",
	"area_depto",
	"data_lancto",
	"mont_mi",
]
SCORE_EXTRA_COLUMNS = ["dias_ultimo", "e_primeiro", "tipo_doc_hot"]
FLAG_COLUMNS = [
	"atipico_iqr",
	"atipico_isoforest",
	"atipico_lof",
	"atipico_autoencoder",
	"atipico_tcnautoencoder",
	"atipico_ecod",
	"atipico_hbos",
	"atipico_copod",
	"atipico_benfordregression",
	"atipico_kdeadaptive",
	"atipico_eif",
	"atipico_knn",
	"atipico_fastabod",
	"atipico_mcd",
	"atipico_gmm",
	"signal",
]
DEGREE_COLUMNS = [
	"atipico_degree_iqr",
	"atipico_degree_isoforest",
	"atipico_degree_lof",
	"atipico_degree_autoencoder",
	"atipico_degree_tcnautoencoder",
	"atipico_degree_ecod",
	"atipico_degree_hbos",
	"atipico_degree_copod",
	"atipico_degree_benfordregression",
	"atipico_degree_kdeadaptive",
	"atipico_degree_eif",
	"atipico_degree_knn",
	"atipico_degree_fastabod",
	"atipico_degree_mcd",
	"atipico_degree_gmm",
]
DEGREE_FLAG_PAIRS = [
	("atipico_iqr", "atipico_degree_iqr"),
	("atipico_isoforest", "atipico_degree_isoforest"),
	("atipico_lof", "atipico_degree_lof"),
	("atipico_autoencoder", "atipico_degree_autoencoder"),
	("atipico_tcnautoencoder", "atipico_degree_tcnautoencoder"),
	("atipico_ecod", "atipico_degree_ecod"),
	("atipico_hbos", "atipico_degree_hbos"),
	("atipico_copod", "atipico_degree_copod"),
	("atipico_benfordregression", "atipico_degree_benfordregression"),
	("atipico_kdeadaptive", "atipico_degree_kdeadaptive"),
	("atipico_eif", "atipico_degree_eif"),
	("atipico_knn", "atipico_degree_knn"),
	("atipico_fastabod", "atipico_degree_fastabod"),
	("atipico_mcd", "atipico_degree_mcd"),
	("atipico_gmm", "atipico_degree_gmm"),
]
DEGREE_NORM_COLUMNS = [f"{degree}_pct" for _, degree in DEGREE_FLAG_PAIRS]
IQR_BOUND_COLUMNS = ["upper_bound", "lower_bound"]


def main() -> None:
	logger = get_general_logger(__file__)
	total_steps = 8
	start_marker = _parse_yyyymm(START_SCORE)
	end_marker = _parse_yyyymm(END_SCORE)
	output_base_name = f"analise_{start_marker}-{end_marker}"
	output_parquet_path = OUTPUT_DIR / f"{output_base_name}.parquet"
	output_csv_path = OUTPUT_DIR / f"{output_base_name}.csv"

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"{step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	step_start = datetime.now()
	_validate_inputs()
	iqr_df = pd.read_parquet(IQR_OUTPUT_PARQUET_PATH, engine="pyarrow")
	isoforest_df = pd.read_parquet(ISOFOREST_OUTPUT_PARQUET_PATH, engine="pyarrow")
	lof_df = pd.read_parquet(LOF_OUTPUT_PARQUET_PATH, engine="pyarrow")
	autoencoder_df = pd.read_parquet(AUTOENCODER_OUTPUT_PARQUET_PATH, engine="pyarrow")
	tcn_autoencoder_df = pd.read_parquet(TCN_AUTOENCODER_OUTPUT_PARQUET_PATH, engine="pyarrow")
	ecod_df = pd.read_parquet(ECOD_OUTPUT_PARQUET_PATH, engine="pyarrow")
	hbos_df = pd.read_parquet(HBOS_OUTPUT_PARQUET_PATH, engine="pyarrow")
	copod_df = pd.read_parquet(COPOD_OUTPUT_PARQUET_PATH, engine="pyarrow")
	benfordregression_df = pd.read_parquet(BENFORDREGRESSION_OUTPUT_PARQUET_PATH, engine="pyarrow")
	kdeadaptive_df = pd.read_parquet(KDEADAPTIVE_OUTPUT_PARQUET_PATH, engine="pyarrow")
	eif_df = pd.read_parquet(EIF_OUTPUT_PARQUET_PATH, engine="pyarrow")
	knn_df = pd.read_parquet(KNN_OUTPUT_PARQUET_PATH, engine="pyarrow")
	fastabod_df = pd.read_parquet(FABOD_OUTPUT_PARQUET_PATH, engine="pyarrow")
	mcd_df = pd.read_parquet(MCD_OUTPUT_PARQUET_PATH, engine="pyarrow")
	gmm_df = pd.read_parquet(GMM_OUTPUT_PARQUET_PATH, engine="pyarrow")
	_log_step(
		1,
		"carregar outputs dos modelos",
		step_start,
		(
			f"iqr={len(iqr_df)}; "
			f"isoforest={len(isoforest_df)}; "
			f"lof={len(lof_df)}; "
			f"autoencoder={len(autoencoder_df)}; "
			f"tcnautoencoder={len(tcn_autoencoder_df)}; "
			f"ecod={len(ecod_df)}; "
			f"hbos={len(hbos_df)}; "
			f"copod={len(copod_df)}; "
			f"benfordregression={len(benfordregression_df)}; "
			f"kdeadaptive={len(kdeadaptive_df)}; "
			f"eif={len(eif_df)}; "
			f"knn={len(knn_df)}; "
			f"fastabod={len(fastabod_df)}; "
			f"mcd={len(mcd_df)}; "
			f"gmm={len(gmm_df)}"
		),
	)

	step_start = datetime.now()
	score_columns = _resolve_score_columns(PANEL_SCORE_PATH)
	score_df = pd.read_parquet(PANEL_SCORE_PATH, engine="pyarrow", columns=score_columns)
	_log_step(2, "carregar painel_score", step_start, f"score={len(score_df)}")

	step_start = datetime.now()
	iqr_df = _prepare_model_frame(iqr_df)
	isoforest_df = _prepare_model_frame(isoforest_df)
	lof_df = _prepare_model_frame(lof_df)
	autoencoder_df = _prepare_model_frame(autoencoder_df)
	tcn_autoencoder_df = _prepare_model_frame(tcn_autoencoder_df)
	ecod_df = _prepare_model_frame(ecod_df)
	hbos_df = _prepare_model_frame(hbos_df)
	copod_df = _prepare_model_frame(copod_df)
	benfordregression_df = _prepare_model_frame(benfordregression_df)
	kdeadaptive_df = _prepare_model_frame(kdeadaptive_df)
	eif_df = _prepare_model_frame(eif_df)
	knn_df = _prepare_model_frame(knn_df)
	fastabod_df = _prepare_model_frame(fastabod_df)
	mcd_df = _prepare_model_frame(mcd_df)
	gmm_df = _prepare_model_frame(gmm_df)
	score_df = _prepare_score_frame(score_df)
	total_score_unique_cases = int(score_df.loc[:, ["emp", "no_doc", "data_lancto"]].drop_duplicates().shape[0])
	_log_step(3, "normalizar chaves e datas", step_start, "normalizacao_ok")

	step_start = datetime.now()
	qualified_keys = _select_qualified_keys(
		iqr_df,
		isoforest_df,
		lof_df,
		autoencoder_df,
		tcn_autoencoder_df,
		ecod_df,
		hbos_df,
		copod_df,
		benfordregression_df,
		kdeadaptive_df,
		eif_df,
		knn_df,
		fastabod_df,
		mcd_df,
		gmm_df,
		ENSEMBLER_MIN_MODELS,
	)
	_log_step(
		4,
		"selecionar chaves consenso",
		step_start,
		f"chaves_consenso={len(qualified_keys)}; min_modelos={ENSEMBLER_MIN_MODELS}",
	)

	step_start = datetime.now()
	scoped_score_df = _filter_by_keys(score_df, qualified_keys)
	_log_step(5, "filtrar painel_score por chaves consenso", step_start, f"registros_base={len(scoped_score_df)}")

	step_start = datetime.now()
	iqr_scoped = _filter_by_keys(iqr_df, qualified_keys)
	isoforest_scoped = _filter_by_keys(isoforest_df, qualified_keys)
	lof_scoped = _filter_by_keys(lof_df, qualified_keys)
	autoencoder_scoped = _filter_by_keys(autoencoder_df, qualified_keys)
	tcn_autoencoder_scoped = _filter_by_keys(tcn_autoencoder_df, qualified_keys)
	ecod_scoped = _filter_by_keys(ecod_df, qualified_keys)
	hbos_scoped = _filter_by_keys(hbos_df, qualified_keys)
	copod_scoped = _filter_by_keys(copod_df, qualified_keys)
	benfordregression_scoped = _filter_by_keys(benfordregression_df, qualified_keys)
	kdeadaptive_scoped = _filter_by_keys(kdeadaptive_df, qualified_keys)
	eif_scoped = _filter_by_keys(eif_df, qualified_keys)
	knn_scoped = _filter_by_keys(knn_df, qualified_keys)
	fastabod_scoped = _filter_by_keys(fastabod_df, qualified_keys)
	mcd_scoped = _filter_by_keys(mcd_df, qualified_keys)
	gmm_scoped = _filter_by_keys(gmm_df, qualified_keys)

	shap_columns = sorted([col for col in autoencoder_scoped.columns if col.startswith("shap_")])
	tcn_shap_mapping = _build_tcn_shap_mapping(tcn_autoencoder_scoped)
	consolidated = _assemble_output(
		scoped_score_df=scoped_score_df,
		iqr_df=iqr_scoped,
		isoforest_df=isoforest_scoped,
		lof_df=lof_scoped,
		autoencoder_df=autoencoder_scoped,
		tcn_autoencoder_df=tcn_autoencoder_scoped,
		ecod_df=ecod_scoped,
		hbos_df=hbos_scoped,
		copod_df=copod_scoped,
		benfordregression_df=benfordregression_scoped,
		kdeadaptive_df=kdeadaptive_scoped,
		eif_df=eif_scoped,
		knn_df=knn_scoped,
		fastabod_df=fastabod_scoped,
		mcd_df=mcd_scoped,
		gmm_df=gmm_scoped,
		shap_columns=shap_columns,
		tcn_shap_mapping=tcn_shap_mapping,
	)
	rows_before_rule = len(consolidated)
	groups_before_rule = int(consolidated.groupby(["emp", "no_doc", "data_lancto"], dropna=False).ngroups)
	consolidated, dropped_groups = _apply_totally_atypical_rule(consolidated, enabled=TOTALLY_ATYPICAL)
	rows_after_rule = len(consolidated)
	groups_after_rule = int(consolidated.groupby(["emp", "no_doc", "data_lancto"], dropna=False).ngroups)
	mode_label = "all_signal_1" if TOTALLY_ATYPICAL else "default_any_signal"
	_log_step(
		6,
		"consolidar sinais e atributos",
		step_start,
		(
			f"totally_atypical={TOTALLY_ATYPICAL}; "
			f"modo={mode_label}; "
			f"linhas_antes_regra={rows_before_rule}; "
			f"linhas_depois_regra={rows_after_rule}; "
			f"grupos_antes_regra={groups_before_rule}; "
			f"grupos_depois_regra={groups_after_rule}; "
			f"grupos_descartados={dropped_groups}; "
			f"registros_final={len(consolidated)}; "
			f"signal_1={int((consolidated['signal'] == 1).sum())}; "
			f"signal_0={int((consolidated['signal'] == 0).sum())}; "
			f"shap_auto_cols={len(shap_columns)}; "
			f"shap_tcn_cols={len(tcn_shap_mapping)}"
		),
	)

	step_start = datetime.now()
	consolidated = _sort_consolidated_output(consolidated)
	unique_cases = int(consolidated.loc[:, ["emp", "no_doc", "data_lancto"]].drop_duplicates().shape[0])
	comparison_pct = (float(unique_cases) / float(total_score_unique_cases) * 100.0) if total_score_unique_cases > 0 else 0.0
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	consolidated.to_parquet(output_parquet_path, engine="pyarrow", index=False, compression="snappy")
	_log_step(
		7,
		"persistir parquet consolidado",
		step_start,
		(
			f"parquet_registros={len(consolidated)}; "
			f"casos_unicos={unique_cases}; "
			f"casos_unicos_painel_score={total_score_unique_cases}; "
			f"percentual_comparacao={comparison_pct:.2f}%"
		),
	)

	step_start = datetime.now()
	_save_csv_brl(consolidated, output_csv_path)
	_log_step(
		8,
		"persistir csv consolidado",
		step_start,
		(
			f"csv_registros={len(consolidated)}; "
			f"casos_unicos={unique_cases}; "
			f"casos_unicos_painel_score={total_score_unique_cases}; "
			f"percentual_comparacao={comparison_pct:.2f}%"
		),
	)

	print(f"Parquet salvo: {output_parquet_path}")
	print(f"CSV salvo: {output_csv_path}")
	print(f"Total de registros na analise: {len(consolidated):,}")
	print(f"Total de casos unicos (emp+no_doc+data_lancto): {unique_cases:,}")
	print(f"Total de casos unicos no painel_score (emp+no_doc+data_lancto): {total_score_unique_cases:,}")
	print(f"Percentual de comparacao (casos_unicos_analise / casos_unicos_painel_score): {comparison_pct:.2f}%")


def _validate_inputs() -> None:
	required_paths = [
		PANEL_SCORE_PATH,
		IQR_OUTPUT_PARQUET_PATH,
		ISOFOREST_OUTPUT_PARQUET_PATH,
		LOF_OUTPUT_PARQUET_PATH,
		AUTOENCODER_OUTPUT_PARQUET_PATH,
		TCN_AUTOENCODER_OUTPUT_PARQUET_PATH,
		ECOD_OUTPUT_PARQUET_PATH,
		HBOS_OUTPUT_PARQUET_PATH,
		COPOD_OUTPUT_PARQUET_PATH,
		BENFORDREGRESSION_OUTPUT_PARQUET_PATH,
		KDEADAPTIVE_OUTPUT_PARQUET_PATH,
		EIF_OUTPUT_PARQUET_PATH,
		KNN_OUTPUT_PARQUET_PATH,
		FABOD_OUTPUT_PARQUET_PATH,
		MCD_OUTPUT_PARQUET_PATH,
		GMM_OUTPUT_PARQUET_PATH,
	]
	missing = [str(path) for path in required_paths if not path.exists()]
	if missing:
		raise FileNotFoundError(f"Arquivos obrigatorios ausentes: {missing}")


def _parse_yyyymm(value: str) -> str:
	ts = pd.to_datetime(value, errors="coerce")
	if pd.isna(ts):
		raise ValueError(f"Data invalida para nome de arquivo: {value}")
	return ts.strftime("%Y%m")


def _resolve_score_columns(path: Path) -> list[str]:
	all_columns = pq.ParquetFile(path).schema_arrow.names
	desired = BASE_COLUMNS + SCORE_EXTRA_COLUMNS
	return [col for col in desired if col in all_columns]


def _prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
	prepared = df.copy()
	prepared["id"] = prepared["id"].astype(str)
	prepared["emp"] = prepared["emp"].astype(str)
	prepared["no_doc"] = prepared["no_doc"].astype(str)
	prepared["data_lancto"] = pd.to_datetime(prepared["data_lancto"], errors="coerce").dt.normalize()
	prepared["data_lancto_key"] = prepared["data_lancto"]
	return prepared.dropna(subset=["data_lancto"]).copy()


def _prepare_score_frame(df: pd.DataFrame) -> pd.DataFrame:
	prepared = df.copy()
	prepared["id"] = prepared["id"].astype(str)
	prepared["emp"] = prepared["emp"].astype(str)
	prepared["no_doc"] = prepared["no_doc"].astype(str)
	prepared["no_conta_5d"] = prepared["no_conta_5d"].astype(str)
	prepared["area_depto"] = prepared["area_depto"].astype(str)
	prepared["data_lancto"] = pd.to_datetime(prepared["data_lancto"], errors="coerce").dt.normalize()
	prepared["data_lancto_key"] = prepared["data_lancto"]
	return prepared.dropna(subset=["data_lancto"]).copy()


def _select_qualified_keys(
	iqr_df: pd.DataFrame,
	isoforest_df: pd.DataFrame,
	lof_df: pd.DataFrame,
	autoencoder_df: pd.DataFrame,
	tcn_autoencoder_df: pd.DataFrame | None,
	ecod_df: pd.DataFrame | None,
	hbos_df: pd.DataFrame | None,
	copod_df: pd.DataFrame | None,
	benfordregression_df: pd.DataFrame | None,
	kdeadaptive_df: pd.DataFrame | None,
	eif_df: pd.DataFrame | None,
	knn_df: pd.DataFrame | None,
	fastabod_df: pd.DataFrame | None,
	mcd_df: pd.DataFrame | None,
	gmm_df: pd.DataFrame | None,
	min_models: int,
) -> pd.DataFrame:
	key_sources = []
	for model_name, model_df in [
		("iqr", iqr_df),
		("isoforest", isoforest_df),
		("lof", lof_df),
		("autoencoder", autoencoder_df),
		("tcnautoencoder", tcn_autoencoder_df if tcn_autoencoder_df is not None else pd.DataFrame()),
		("ecod", ecod_df if ecod_df is not None else pd.DataFrame()),
		("hbos", hbos_df if hbos_df is not None else pd.DataFrame()),
		("copod", copod_df if copod_df is not None else pd.DataFrame()),
		("benfordregression", benfordregression_df if benfordregression_df is not None else pd.DataFrame()),
		("kdeadaptive", kdeadaptive_df if kdeadaptive_df is not None else pd.DataFrame()),
		("eif", eif_df if eif_df is not None else pd.DataFrame()),
		("knn", knn_df if knn_df is not None else pd.DataFrame()),
		("fastabod", fastabod_df if fastabod_df is not None else pd.DataFrame()),
		("mcd", mcd_df if mcd_df is not None else pd.DataFrame()),
		("gmm", gmm_df if gmm_df is not None else pd.DataFrame()),
	]:
		model_keys = model_df.loc[:, KEY_COLUMNS].drop_duplicates().copy()
		model_keys["model"] = model_name
		key_sources.append(model_keys)

	if not key_sources:
		return pd.DataFrame(columns=KEY_COLUMNS)

	key_union = pd.concat(key_sources, axis=0, ignore_index=True)
	key_counts = (
		key_union.groupby(KEY_COLUMNS, as_index=False)["model"]
		.nunique()
		.rename(columns={"model": "model_count"})
	)
	return key_counts.loc[key_counts["model_count"] >= int(min_models), KEY_COLUMNS].copy()


def _filter_by_keys(df: pd.DataFrame, keys_df: pd.DataFrame) -> pd.DataFrame:
	if len(keys_df) == 0 or len(df) == 0:
		return df.iloc[0:0].copy()
	return df.merge(keys_df, on=KEY_COLUMNS, how="inner")


def _assemble_output(
	*,
	scoped_score_df: pd.DataFrame,
	iqr_df: pd.DataFrame,
	isoforest_df: pd.DataFrame,
	lof_df: pd.DataFrame,
	autoencoder_df: pd.DataFrame,
	shap_columns: list[str],
	tcn_autoencoder_df: pd.DataFrame,
	ecod_df: pd.DataFrame,
	hbos_df: pd.DataFrame,
	copod_df: pd.DataFrame,
	benfordregression_df: pd.DataFrame,
	kdeadaptive_df: pd.DataFrame,
	eif_df: pd.DataFrame,
	knn_df: pd.DataFrame,
	fastabod_df: pd.DataFrame,
	mcd_df: pd.DataFrame,
	gmm_df: pd.DataFrame,
	tcn_shap_mapping: dict[str, str],
) -> pd.DataFrame:
	output_df = scoped_score_df.loc[:, [col for col in BASE_COLUMNS + SCORE_EXTRA_COLUMNS if col in scoped_score_df.columns]].copy()

	output_df["signal"] = output_df["id"].isin(
		_collect_signal_ids(iqr_df, isoforest_df, lof_df, autoencoder_df, tcn_autoencoder_df, ecod_df, hbos_df, copod_df, benfordregression_df, kdeadaptive_df, eif_df, knn_df, fastabod_df, mcd_df, gmm_df)
	).astype("int8")

	iqr_features = _build_iqr_features(iqr_df)
	isoforest_features = _build_isoforest_features(isoforest_df)
	lof_features = _build_lof_features(lof_df)
	auto_features = _build_autoencoder_features(autoencoder_df, shap_columns)
	tcn_features = _build_tcn_features(tcn_autoencoder_df, tcn_shap_mapping)
	ecod_features = _build_ecod_features(ecod_df)
	hbos_features = _build_hbos_features(hbos_df)
	copod_features = _build_copod_features(copod_df)
	benfordregression_features = _build_benfordregression_features(benfordregression_df)
	kdeadaptive_features = _build_kdeadaptive_features(kdeadaptive_df)
	eif_features = _build_eif_features(eif_df)
	knn_features = _build_knn_features(knn_df)
	fastabod_features = _build_fastabod_features(fastabod_df)
	mcd_features = _build_mcd_features(mcd_df)
	gmm_features = _build_gmm_features(gmm_df)
	avg_median = _build_avg_median_reference(
		iqr_df,
		isoforest_df,
		lof_df,
		autoencoder_df,
		tcn_autoencoder_df,
		ecod_df,
		hbos_df,
		copod_df,
		benfordregression_df,
		kdeadaptive_df,
		eif_df,
		knn_df,
		fastabod_df,
		mcd_df,
		gmm_df,
	)

	output_df = output_df.merge(iqr_features, on="id", how="left")
	output_df = output_df.merge(isoforest_features, on="id", how="left")
	output_df = output_df.merge(lof_features, on="id", how="left")
	output_df = output_df.merge(auto_features, on="id", how="left")
	output_df = output_df.merge(tcn_features, on="id", how="left")
	output_df = output_df.merge(ecod_features, on="id", how="left")
	output_df = output_df.merge(hbos_features, on="id", how="left")
	output_df = output_df.merge(copod_features, on="id", how="left")
	output_df = output_df.merge(benfordregression_features, on="id", how="left")
	output_df = output_df.merge(kdeadaptive_features, on="id", how="left")
	output_df = output_df.merge(eif_features, on="id", how="left")
	output_df = output_df.merge(knn_features, on="id", how="left")
	output_df = output_df.merge(fastabod_features, on="id", how="left")
	output_df = output_df.merge(mcd_features, on="id", how="left")
	output_df = output_df.merge(gmm_features, on="id", how="left")
	output_df = output_df.merge(avg_median, on="id", how="left")

	tcn_output_columns = list(tcn_shap_mapping.values())
	fill_zero_columns = FLAG_COLUMNS + DEGREE_COLUMNS + IQR_BOUND_COLUMNS + shap_columns + tcn_output_columns + ["avg", "median"]
	for col in fill_zero_columns:
		if col in output_df.columns:
			output_df[col] = pd.to_numeric(output_df[col], errors="coerce").fillna(0)

	if ENSEMBLER_ENABLE_DEGREE_PERCENTILES:
		output_df = _add_degree_percentiles(output_df)

	for col in [
		"atipico_iqr",
		"atipico_isoforest",
		"atipico_lof",
		"atipico_autoencoder",
		"atipico_tcnautoencoder",
		"atipico_ecod",
		"atipico_hbos",
		"atipico_copod",
		"atipico_benfordregression",
		"atipico_kdeadaptive",
		"atipico_eif",
		"atipico_knn",
		"atipico_fastabod",
		"atipico_mcd",
		"atipico_gmm",
		"signal",
	]:
		if col in output_df.columns:
			output_df[col] = output_df[col].astype("int8")
	if "shap_tcn_peak_timestep" in output_df.columns:
		output_df["shap_tcn_peak_timestep"] = pd.to_numeric(output_df["shap_tcn_peak_timestep"], errors="coerce").fillna(0).astype("int32")

	required_columns = [
		"id",
		"emp",
		"no_doc",
		"tipo_doc",
		"no_conta_5d",
		"area_depto",
		"data_lancto",
		"mont_mi",
		"dias_ultimo",
		"e_primeiro",
		"tipo_doc_hot",
		"atipico_iqr",
		"atipico_isoforest",
		"atipico_lof",
		"atipico_autoencoder",
		"atipico_tcnautoencoder",
		"atipico_ecod",
		"atipico_hbos",
		"atipico_copod",
		"atipico_benfordregression",
		"atipico_kdeadaptive",
		"atipico_eif",
		"atipico_knn",
		"atipico_fastabod",
		"atipico_mcd",
		"atipico_gmm",
		"atipico_degree_iqr",
		"atipico_degree_isoforest",
		"atipico_degree_lof",
		"atipico_degree_autoencoder",
		"atipico_degree_tcnautoencoder",
		"atipico_degree_ecod",
		"atipico_degree_hbos",
		"atipico_degree_copod",
		"atipico_degree_benfordregression",
		"atipico_degree_kdeadaptive",
		"atipico_degree_eif",
		"atipico_degree_knn",
		"atipico_degree_fastabod",
		"atipico_degree_mcd",
		"atipico_degree_gmm",
		"upper_bound",
		"lower_bound",
		"avg",
		"median",
		"signal",
	] + DEGREE_NORM_COLUMNS + shap_columns + tcn_output_columns

	for col in required_columns:
		if col not in output_df.columns:
			output_df[col] = "" if col == "id" else 0

	output_df["data_lancto"] = pd.to_datetime(output_df["data_lancto"], errors="coerce").dt.normalize()
	output_df["id"] = output_df["id"].astype(str)
	return output_df.loc[:, required_columns].copy()


def _apply_totally_atypical_rule(df: pd.DataFrame, *, enabled: bool) -> tuple[pd.DataFrame, int]:
	if len(df) == 0 or not enabled:
		return df, 0

	group_cols = ["emp", "no_doc", "data_lancto"]
	signal_by_group = df.groupby(group_cols, as_index=False, dropna=False).agg(group_all_signal_1=("signal", "min"))
	valid_groups = signal_by_group.loc[signal_by_group["group_all_signal_1"] == 1, group_cols]
	groups_before = int(signal_by_group.shape[0])
	groups_after = int(valid_groups.shape[0])
	filtered = df.merge(valid_groups, on=group_cols, how="inner")
	return filtered, max(groups_before - groups_after, 0)


def _sort_consolidated_output(df: pd.DataFrame) -> pd.DataFrame:
	if len(df) == 0:
		return df.copy()

	out = df.copy()
	group_cols = ["emp", "no_doc", "data_lancto"]
	model_flag_cols = [flag_col for flag_col, _ in DEGREE_FLAG_PAIRS if flag_col in out.columns]

	if model_flag_cols:
		for col in model_flag_cols:
			out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int8")
		case_votes = (
			out.groupby(group_cols, dropna=False)[model_flag_cols]
			.max()
			.sum(axis=1)
			.rename("__case_model_votes")
			.reset_index()
		)
		out = out.merge(case_votes, on=group_cols, how="left", validate="many_to_one")
	else:
		out["__case_model_votes"] = 0

	if "id" in out.columns:
		out["__id_sort"] = out["id"].astype(str)
	else:
		out["__id_sort"] = out.index.astype(str)
	out = out.sort_values(
		by=["__case_model_votes", "data_lancto", "__id_sort"],
		ascending=[False, True, True],
		kind="stable",
	).drop(columns=["__case_model_votes", "__id_sort"], errors="ignore")
	return out.reset_index(drop=True)


def _collect_signal_ids(*frames: pd.DataFrame) -> set[str]:
	ids = set()
	for frame in frames:
		if "id" in frame.columns and len(frame) > 0:
			ids.update(frame["id"].astype(str).tolist())
	return ids


def _add_degree_percentiles(df: pd.DataFrame) -> pd.DataFrame:
	out = df.copy()
	for flag_col, degree_col in DEGREE_FLAG_PAIRS:
		norm_col = f"{degree_col}_pct"
		out[norm_col] = 0.0
		if flag_col not in out.columns or degree_col not in out.columns:
			continue
		active_mask = pd.to_numeric(out[flag_col], errors="coerce").fillna(0).astype("int8") == 1
		if int(active_mask.sum()) == 0:
			continue
		active_values = pd.to_numeric(out.loc[active_mask, degree_col], errors="coerce")
		valid_values = active_values.dropna()
		if len(valid_values) == 0:
			continue
		percentiles = valid_values.rank(method="average", pct=True).astype("float64")
		out.loc[percentiles.index, norm_col] = percentiles.to_numpy(dtype="float64", copy=False)
	return out


def _build_iqr_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_iqr", "atipico_degree_iqr", "upper_bound", "lower_bound"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_iqr"] = 1
	if "atipico_degree" in df.columns:
		out["atipico_degree_iqr"] = pd.to_numeric(df["atipico_degree"], errors="coerce")
	elif "iqr" in df.columns:
		out["atipico_degree_iqr"] = pd.to_numeric(df["iqr"], errors="coerce")
	else:
		out["atipico_degree_iqr"] = 0.0
	out["upper_bound"] = pd.to_numeric(df.get("upper_bound", 0), errors="coerce")
	out["lower_bound"] = pd.to_numeric(df.get("lower_bound", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_isoforest_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_isoforest", "atipico_degree_isoforest"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_isoforest"] = 1
	out["atipico_degree_isoforest"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_lof_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_lof", "atipico_degree_lof"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_lof"] = 1
	out["atipico_degree_lof"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_autoencoder_features(df: pd.DataFrame, shap_columns: list[str]) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		columns = ["id", "atipico_autoencoder", "atipico_degree_autoencoder"] + shap_columns
		return pd.DataFrame(columns=columns)

	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_autoencoder"] = 1
	out["atipico_degree_autoencoder"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	for col in shap_columns:
		out[col] = pd.to_numeric(df.get(col, 0), errors="coerce")
	return _collapse_by_id(out)


def _build_tcn_shap_mapping(df: pd.DataFrame) -> dict[str, str]:
	shap_columns = sorted([col for col in df.columns if col.startswith("shap_")])
	mapping: dict[str, str] = {}
	for col in shap_columns:
		if col == "shap_peak_timestep":
			mapping[col] = "shap_tcn_peak_timestep"
		elif col == "shap_peak_contribution":
			mapping[col] = "shap_tcn_peak_contribution"
		else:
			mapping[col] = f"shap_tcn_{col.removeprefix('shap_')}"
	return mapping


def _build_tcn_features(df: pd.DataFrame, shap_mapping: dict[str, str]) -> pd.DataFrame:
	columns = ["id", "atipico_tcnautoencoder", "atipico_degree_tcnautoencoder"] + list(shap_mapping.values())
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=columns)

	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_tcnautoencoder"] = 1
	out["atipico_degree_tcnautoencoder"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	for source_col, target_col in shap_mapping.items():
		out[target_col] = pd.to_numeric(df.get(source_col, 0), errors="coerce")
	return _collapse_by_id(out)


def _build_ecod_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_ecod", "atipico_degree_ecod"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_ecod"] = 1
	out["atipico_degree_ecod"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_hbos_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_hbos", "atipico_degree_hbos"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_hbos"] = 1
	out["atipico_degree_hbos"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_copod_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_copod", "atipico_degree_copod"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_copod"] = 1
	out["atipico_degree_copod"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_benfordregression_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_benfordregression", "atipico_degree_benfordregression"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_benfordregression"] = 1
	out["atipico_degree_benfordregression"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_kdeadaptive_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_kdeadaptive", "atipico_degree_kdeadaptive"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_kdeadaptive"] = 1
	out["atipico_degree_kdeadaptive"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_eif_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_eif", "atipico_degree_eif"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_eif"] = 1
	out["atipico_degree_eif"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_knn_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_knn", "atipico_degree_knn"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_knn"] = 1
	out["atipico_degree_knn"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_fastabod_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_fastabod", "atipico_degree_fastabod"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_fastabod"] = 1
	out["atipico_degree_fastabod"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_mcd_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_mcd", "atipico_degree_mcd"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_mcd"] = 1
	out["atipico_degree_mcd"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_gmm_features(df: pd.DataFrame) -> pd.DataFrame:
	if "atipico" in df.columns:
		df = df.loc[pd.to_numeric(df["atipico"], errors="coerce") == 1].copy()
	if len(df) == 0:
		return pd.DataFrame(columns=["id", "atipico_gmm", "atipico_degree_gmm"])
	out = pd.DataFrame({"id": df["id"].astype(str)})
	out["atipico_gmm"] = 1
	out["atipico_degree_gmm"] = pd.to_numeric(df.get("atipico_degree", 0), errors="coerce")
	return _collapse_by_id(out)


def _build_avg_median_reference(
	iqr_df: pd.DataFrame,
	isoforest_df: pd.DataFrame,
	lof_df: pd.DataFrame,
	autoencoder_df: pd.DataFrame,
	tcn_autoencoder_df: pd.DataFrame | None = None,
	ecod_df: pd.DataFrame | None = None,
	hbos_df: pd.DataFrame | None = None,
	copod_df: pd.DataFrame | None = None,
	benfordregression_df: pd.DataFrame | None = None,
	kdeadaptive_df: pd.DataFrame | None = None,
	eif_df: pd.DataFrame | None = None,
	knn_df: pd.DataFrame | None = None,
	fastabod_df: pd.DataFrame | None = None,
	mcd_df: pd.DataFrame | None = None,
	gmm_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
	def _extract_refs(frame: pd.DataFrame, source: str) -> pd.DataFrame:
		existing = [col for col in ["id", "avg", "median"] if col in frame.columns]
		if len(existing) != 3:
			return pd.DataFrame(columns=["id", "avg", "median", "source"])
		out = frame.loc[:, existing].copy()
		out["source"] = source
		return out

	refs = [
		_extract_refs(iqr_df, "iqr"),
		_extract_refs(isoforest_df, "isoforest"),
		_extract_refs(lof_df, "lof"),
		_extract_refs(autoencoder_df, "autoencoder"),
		_extract_refs(tcn_autoencoder_df if tcn_autoencoder_df is not None else pd.DataFrame(), "tcnautoencoder"),
		_extract_refs(ecod_df if ecod_df is not None else pd.DataFrame(), "ecod"),
		_extract_refs(hbos_df if hbos_df is not None else pd.DataFrame(), "hbos"),
		_extract_refs(copod_df if copod_df is not None else pd.DataFrame(), "copod"),
		_extract_refs(benfordregression_df if benfordregression_df is not None else pd.DataFrame(), "benfordregression"),
		_extract_refs(kdeadaptive_df if kdeadaptive_df is not None else pd.DataFrame(), "kdeadaptive"),
		_extract_refs(eif_df if eif_df is not None else pd.DataFrame(), "eif"),
		_extract_refs(knn_df if knn_df is not None else pd.DataFrame(), "knn"),
		_extract_refs(fastabod_df if fastabod_df is not None else pd.DataFrame(), "fastabod"),
		_extract_refs(mcd_df if mcd_df is not None else pd.DataFrame(), "mcd"),
		_extract_refs(gmm_df if gmm_df is not None else pd.DataFrame(), "gmm"),
	]
	refs = [ref for ref in refs if len(ref) > 0]
	if not refs:
		return pd.DataFrame(columns=["id", "avg", "median"])

	all_refs = pd.concat(refs, axis=0, ignore_index=True)

	all_refs["id"] = all_refs["id"].astype(str)
	all_refs["avg"] = pd.to_numeric(all_refs["avg"], errors="coerce")
	all_refs["median"] = pd.to_numeric(all_refs["median"], errors="coerce")

	# Prefer IQR-derived benchmarks; fallback to mean across remaining models.
	iqr_refs = all_refs.loc[all_refs["source"] == "iqr", ["id", "avg", "median"]]
	iqr_grouped = iqr_refs.groupby("id", as_index=False).agg({"avg": "mean", "median": "mean"}) if len(iqr_refs) > 0 else pd.DataFrame(columns=["id", "avg", "median"])

	other_refs = all_refs.loc[all_refs["source"] != "iqr", ["id", "avg", "median"]]
	other_grouped = (
		other_refs.groupby("id", as_index=False).agg({"avg": "mean", "median": "mean"})
		if len(other_refs) > 0
		else pd.DataFrame(columns=["id", "avg", "median"])
	)

	if len(iqr_grouped) == 0:
		return other_grouped
	if len(other_grouped) == 0:
		return iqr_grouped

	out = other_grouped.merge(iqr_grouped, on="id", how="outer", suffixes=("_other", "_iqr"))
	out["avg"] = out["avg_iqr"].combine_first(out["avg_other"])
	out["median"] = out["median_iqr"].combine_first(out["median_other"])
	return out.loc[:, ["id", "avg", "median"]].copy()


def _collapse_by_id(df: pd.DataFrame) -> pd.DataFrame:
	numeric_cols = [col for col in df.columns if col != "id"]
	for col in numeric_cols:
		df[col] = pd.to_numeric(df[col], errors="coerce")
	return df.groupby("id", as_index=False).max()


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")

	integer_cols = [
		"atipico_iqr",
		"atipico_isoforest",
		"atipico_lof",
		"atipico_autoencoder",
		"atipico_tcnautoencoder",
		"atipico_ecod",
		"atipico_hbos",
		"atipico_copod",
		"atipico_benfordregression",
		"atipico_kdeadaptive",
		"atipico_eif",
		"atipico_knn",
		"atipico_fastabod",
		"atipico_mcd",
		"atipico_gmm",
		"signal",
		"shap_tcn_peak_timestep",
	]
	for col in integer_cols:
		if col in csv_df.columns:
			csv_df[col] = pd.to_numeric(csv_df[col], errors="coerce").fillna(0).astype("int64")

	float_cols = [
		col
		for col in csv_df.columns
		if col not in integer_cols + ["id", "emp", "no_doc", "tipo_doc", "no_conta_5d", "area_depto", "data_lancto"]
	]
	high_precision_cols = {
		col
		for col in csv_df.columns
		if col.startswith("atipico_degree_") or col.startswith("shap_")
	}
	for col in float_cols:
		decimals = 6 if col in high_precision_cols else 2
		csv_df[col] = pd.to_numeric(csv_df[col], errors="coerce").apply(lambda v: _format_brl_number(v, decimals=decimals))

	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_number(value: Any, decimals: int = 2) -> str:
	if pd.isna(value):
		return ""
	num = float(value)
	dec = max(int(decimals), 0)
	us = f"{num:,.{dec}f}"
	return us.replace(",", "_").replace(".", ",").replace("_", ".")


if __name__ == "__main__":
	main()
