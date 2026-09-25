# %%
import os
from pathlib import Path

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[0]           # .../contabil/src
_DEFAULT_PROJ_DIR = _THIS.parents[1]  # .../contabil
_RUNTIME_ROOT = os.getenv("CONTABIL_RUNTIME_ROOT", "").strip()
PROJ_DIR = Path(_RUNTIME_ROOT).resolve() if _RUNTIME_ROOT else _DEFAULT_PROJ_DIR

MODELS_DIR = SRC_DIR / "models"
MODEL_ARTIFACTS_DIR = PROJ_DIR / "model_artifacts"
INPUT_DIR = PROJ_DIR / "input"
PROCESSED_DIR = INPUT_DIR / "processed"
PREPROCESSED_DIR = INPUT_DIR / "preprocessed"
OUTPUT_DIR = PROJ_DIR / "output"
ANALYZE_DIR = OUTPUT_DIR / "analyze"
LOG_DIR = PROJ_DIR / "log"

# Shared input files
RAW_LEDGER_PATH = INPUT_DIR / "lanc_contabeis_sap.parquet"
# Registro das revisoes humanas (uma linha por no_doc revisado); base da estimativa de phi
REVIEWS_DIR = INPUT_DIR / "revisoes"
REVIEWS_PATH = REVIEWS_DIR / "revisoes_piloto.csv"
GENERAL_LEDGER_PATH = PREPROCESSED_DIR / "general_ledger.parquet"
PANEL_TRAIN_PATH = PROCESSED_DIR / "painel_train.parquet"
PANEL_TEST_PATH = PROCESSED_DIR / "painel_test.parquet"
PANEL_SCORE_PATH = PROCESSED_DIR / "painel_score.parquet"
# Contexto do TCN no score: ultimas linhas anteriores a START_SCORE de cada grupo (gravado por features.py)
PANEL_SCORE_CONTEXT_PATH = PROCESSED_DIR / "painel_score_context.parquet"

# Shared dictionaries/config artifacts
DICT_IQR_PATH = MODEL_ARTIFACTS_DIR / "dict_iqr.json"
RULER_PATH = MODEL_ARTIFACTS_DIR / "ruler.json"
DICT_ACCOUNT_AUTOENCODER_PATH = MODEL_ARTIFACTS_DIR / "dict_account_autoencoder.json"
DICT_UNIT_AUTOENCODER_PATH = MODEL_ARTIFACTS_DIR / "dict_unit_autoencoder.json"
DICT_ACCOUNT_TCN_AUTOENCODER_PATH = MODEL_ARTIFACTS_DIR / "dict_account_tcnautoencoder.json"
DICT_UNIT_TCN_AUTOENCODER_PATH = MODEL_ARTIFACTS_DIR / "dict_unit_tcnautoencoder.json"

# Autoencoder artifacts
AUTOENCODER_MODEL_PATH = MODEL_ARTIFACTS_DIR / "autoencoder.pt"
AUTOENCODER_META_PATH = MODEL_ARTIFACTS_DIR / "autoencoder_meta.json"
AUTOENCODER_OUTPUT_CSV_PATH = OUTPUT_DIR / "autoencoder.csv"
AUTOENCODER_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "autoencoder.parquet"

# TCN Autoencoder artifacts
TCN_AUTOENCODER_MODEL_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder.pt"
TCN_AUTOENCODER_META_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_meta.json"
TCN_AUTOENCODER_OUTPUT_CSV_PATH = OUTPUT_DIR / "tcnautoencoder.csv"
TCN_AUTOENCODER_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "tcnautoencoder.parquet"

# Isolation Forest artifacts
ISOFOREST_MODEL_PATH = MODEL_ARTIFACTS_DIR / "isoforest.joblib"
ISOFOREST_META_PATH = MODEL_ARTIFACTS_DIR / "isoforest_meta.json"
ISOFOREST_OUTPUT_CSV_PATH = OUTPUT_DIR / "isoforest.csv"
ISOFOREST_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "isoforest.parquet"

# Local Outlier Factor artifacts
LOF_MODEL_PATH = MODEL_ARTIFACTS_DIR / "lof.joblib"
LOF_META_PATH = MODEL_ARTIFACTS_DIR / "lof_meta.json"
LOF_OUTPUT_CSV_PATH = OUTPUT_DIR / "lof.csv"
LOF_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "lof.parquet"

# ECOD artifacts
ECOD_MODEL_PATH = MODEL_ARTIFACTS_DIR / "ecod.joblib"
ECOD_META_PATH = MODEL_ARTIFACTS_DIR / "ecod_meta.json"
ECOD_OUTPUT_CSV_PATH = OUTPUT_DIR / "ecod.csv"
ECOD_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "ecod.parquet"

# HBOS artifacts
HBOS_MODEL_PATH = MODEL_ARTIFACTS_DIR / "hbos.joblib"
HBOS_META_PATH = MODEL_ARTIFACTS_DIR / "hbos_meta.json"
HBOS_OUTPUT_CSV_PATH = OUTPUT_DIR / "hbos.csv"
HBOS_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "hbos.parquet"

# COPOD artifacts
COPOD_MODEL_PATH = MODEL_ARTIFACTS_DIR / "copod.joblib"
COPOD_META_PATH = MODEL_ARTIFACTS_DIR / "copod_meta.json"
COPOD_OUTPUT_CSV_PATH = OUTPUT_DIR / "copod.csv"
COPOD_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "copod.parquet"

# BenfordRegression artifacts
BENFORDREGRESSION_MODEL_PATH = MODEL_ARTIFACTS_DIR / "benfordregression.joblib"
BENFORDREGRESSION_META_PATH = MODEL_ARTIFACTS_DIR / "benfordregression_meta.json"
BENFORDREGRESSION_OUTPUT_CSV_PATH = OUTPUT_DIR / "benfordregression.csv"
BENFORDREGRESSION_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "benfordregression.parquet"

# Isolation Kernel Embeddings (IK) artifacts
DICT_ACCOUNT_IK_PATH = MODEL_ARTIFACTS_DIR / "dict_account_ik.json"
DICT_UNIT_IK_PATH = MODEL_ARTIFACTS_DIR / "dict_unit_ik.json"
# Dicts IK ajustados SO no painel_train (auxiliares do diagnostico fora da amostra dos modelos IK)
DICT_ACCOUNT_IK_TRAIN_PATH = MODEL_ARTIFACTS_DIR / "dict_account_ik_train.json"
DICT_UNIT_IK_TRAIN_PATH = MODEL_ARTIFACTS_DIR / "dict_unit_ik_train.json"
IK_META_PATH = MODEL_ARTIFACTS_DIR / "ik_meta.json"

# KDEAdaptive artifacts
KDEADAPTIVE_MODEL_PATH = MODEL_ARTIFACTS_DIR / "kdeadaptive.joblib"
KDEADAPTIVE_META_PATH = MODEL_ARTIFACTS_DIR / "kdeadaptive_meta.json"
KDEADAPTIVE_OUTPUT_CSV_PATH = OUTPUT_DIR / "kdeadaptive.csv"
KDEADAPTIVE_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "kdeadaptive.parquet"

# EIF artifacts
EIF_MODEL_PATH = MODEL_ARTIFACTS_DIR / "eif.joblib"
EIF_META_PATH = MODEL_ARTIFACTS_DIR / "eif_meta.json"
EIF_OUTPUT_CSV_PATH = OUTPUT_DIR / "eif.csv"
EIF_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "eif.parquet"

# kNN artifacts
KNN_MODEL_PATH = MODEL_ARTIFACTS_DIR / "knn.joblib"
KNN_META_PATH = MODEL_ARTIFACTS_DIR / "knn_meta.json"
KNN_OUTPUT_CSV_PATH = OUTPUT_DIR / "knn.csv"
KNN_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "knn.parquet"

# FastABOD artifacts
FABOD_MODEL_PATH = MODEL_ARTIFACTS_DIR / "fastabod.joblib"
FABOD_META_PATH = MODEL_ARTIFACTS_DIR / "fastabod_meta.json"
FABOD_OUTPUT_CSV_PATH = OUTPUT_DIR / "fastabod.csv"
FABOD_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "fastabod.parquet"

# MCD artifacts
MCD_MODEL_PATH = MODEL_ARTIFACTS_DIR / "mcd.joblib"
MCD_META_PATH = MODEL_ARTIFACTS_DIR / "mcd_meta.json"
MCD_OUTPUT_CSV_PATH = OUTPUT_DIR / "mcd.csv"
MCD_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "mcd.parquet"

# GMM artifacts
GMM_MODEL_PATH = MODEL_ARTIFACTS_DIR / "gmm.joblib"
GMM_META_PATH = MODEL_ARTIFACTS_DIR / "gmm_meta.json"
GMM_OUTPUT_CSV_PATH = OUTPUT_DIR / "gmm.csv"
GMM_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "gmm.parquet"

# Benford artifacts
BENFORD_OUTPUT_CSV_PATH = OUTPUT_DIR / "benford.csv"
BENFORD_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "benford.parquet"
BENFORD_RESULT_JSON_PATH = MODEL_ARTIFACTS_DIR / "result_benford.json"
BENFORD_SCORE_JSON_PATH = OUTPUT_DIR / "benford_score.json"

# IQR artifacts
IQR_OUTPUT_CSV_PATH = OUTPUT_DIR / "iqr.csv"
IQR_OUTPUT_PARQUET_PATH = OUTPUT_DIR / "iqr.parquet"

# Shared logs
GENERAL_LOG_PATH = LOG_DIR / "pipeline_log.jsonl"
DRIFT_MONITOR_LOG_PATH = LOG_DIR / "drift_monitor.jsonl"
TESTS_LOG_PATH = LOG_DIR / "tests_log.jsonl"

