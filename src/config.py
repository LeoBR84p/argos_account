import os
from dataclasses import dataclass, field
from typing import List


def _env_bool(var_name: str, default: bool) -> bool:
    raw = os.getenv(var_name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _env_int(var_name: str, default: int) -> int:
    raw = os.getenv(var_name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _cap_train_batch(value: int) -> int:
    return max(1, min(value, 8192))


def _resolve_default_device() -> str:
    use_cuda = _env_bool("USE_CUDA", AWS)
    if not use_cuda:
        return "cpu"

    try:
        import torch  # import local para evitar dependencia forte no carregamento do modulo

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ambiente de execucao
AWS = _env_bool("AWS", False)

# entradas e saidas S3 (usadas quando AWS=True)
S3_INPUT_PARQUET_URI = os.getenv("S3_INPUT_PARQUET_URI", "")
S3_BASE_PREFIX_URI = os.getenv("S3_BASE_PREFIX_URI", "")

# runtime default para redes neurais
DEFAULT_DEVICE = _resolve_default_device()
DEFAULT_TRAIN_NUM_WORKERS = _env_int(
    "NUM_WORKERS",
    min(8, (os.cpu_count() or 4)) if AWS else 4,
)
DEFAULT_AE_TRAIN_BATCH_SIZE = _cap_train_batch(_env_int("AE_BATCH_SIZE", 8192 if AWS else 4096))
DEFAULT_TCN_TRAIN_BATCH_SIZE = _cap_train_batch(_env_int("TCN_BATCH_SIZE", 4096 if AWS else 3072))
DEFAULT_AE_SCORE_BATCH_SIZE = _env_int("AE_SCORE_BATCH_SIZE", 65536 if AWS else 32768)
DEFAULT_TCN_SCORE_BATCH_SIZE = _env_int("TCN_SCORE_BATCH_SIZE", 65536 if AWS else 32768)

# início e fim do período de interesse
START_TRAIN = "2024-01-01"
END_TRAIN = "2025-12-31"
START_SCORE = "2026-01-01"
END_SCORE = "2026-01-31"

# tipo_doc automatico

DOC_AUTO = [ "00" , "12" , "15" , "16" , "17" , "19" , "1A" , "1C" , "1E" , "1F" , "1G" ,
         "1M" , "1O" , "1Q" , "1R" , "1S" , "1T" , "1V" , "34" , "35" , "41" , "43" , 
         "44" , "55" , "64" , "76" , "78" , "79" , "80" , "84" , "89" , "90" , "91" , 
         "92" , "93" , "94" , "95" , "96" , "97" , "98" , "99" , "9A" , "9C" , "9E" , 
         "9F" , "9G" , "9H" , "9I" , "9J" , "9K" , "9L" , "9M" , "9O" , "9Q" , "9R" , 
         "9S" , "9T" , "9V" , "9X" , "9Y" , "9Z" , "AA" , "AB" , "AD" , "AE" , "AF" , 
         "AG" , "AH" , "AI" , "AJ" , "AN" , "AS" , "AZ" , "BC" , "BT" , "C0" , "C1" , 
         "C2" , "C3" , "C4" , "C5" , "C6" , "C7" , "C8" , "C9" , "CA" , "CD" , "CG" , 
         "CH" , "CN" , "CP" , "CT" , "D0" , "D1" , "D2" , "DA" , "DG" , "DR" , "DZ" , 
         "E1" , "E2" , "EB" , "EC" , "ER" , "ES" , "EU" , "EW" , "EX" , "FM" , "FP" , 
         "JA" , "JB" , "JC" , "JP" , "JR" , "KA" , "KG" , "KN" , "KP" , "KR" , "KZ" , 
         "L0" , "L1" , "L2" , "L3" , "L4" , "L5" , "L6" , "L7" , "L8" , "L9" , "LC" , 
         "LD" , "LE" , "LG" , "LH" , "LI" , "LN" , "LP" , "LQ" , "LS" , "LT" , "LZ" , 
         "MF" , "ML" , "N2" , "N4" , "N5" , "N6" , "N7" , "N8" , "NE" , "NF" , "NG" , 
         "NH" , "NL" , "NO" , "NT" , "NX" , "PR" , "R1" , "RA" , "RB" , "RE" , "RJ" , 
         "RN" , "RP" , "RV" , "S0" , "S2" , "SA" , "SB" , "SK" , "SU" , "T1" , "T2" , 
         "T3" , "T4" , "T5" , "T6" , "T7" , "TA" , "TB" , "TC" , "TD" , "TE" , "TF" , 
         "TG" , "TH" , "TI" , "TJ" , "TK" , "TL" , "TM" , "TN" , "TO" , "TP" , "TQ" , 
         "TR" , "TS" , "TU" , "TV" , "TW" , "TX" , "TY" , "TZ" , "UA" , "UB" , "UE" , 
         "VC" , "WA" , "WE" , "WI" , "WL" , "WN" , "ZA" , "ZP" , "ZR" , "ZS" , "ZV"]

# proporção do conjunto de teste em relação ao treino (para validação local)
TEST_TO_TRAIN_RATIO = 0.2

# distancia interquartil
IQR_MULTIPLIER = 3.0 # regra de negócio definida para identificar outliers extremos - Teste de Tukey padrão é 1,5

# isolation forest
ISOFOR_N_ESTIMATORS = 200
ISOFOR_CONTAMINATION = 0.0025
# Fixed subsample chosen to balance tree diversity and representation of rare accounts
# under the 1M training cap; avoids the very small sample used by sklearn "auto".
ISOFOR_MAX_SAMPLES = 100000
ISOFOR_BOOTSTRAP = False
ISOFOR_RANDOM_STATE = 42
ISOFOR_N_JOBS = -1
ISOFOR_TRAINING_ROWS_CAP = 1000000
ISOFOR_SCORE_BATCH_SIZE = 250000

ISOFOR_FEATURE_COLUMNS = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
    "no_conta_5d",
    "area_depto",
]

# EIF (Extended Isolation Forest)
EIF_N_ESTIMATORS = 200
EIF_MAX_SAMPLES = 256

# Isolation Kernel Embeddings (IK) - Configuração
IK_EMBEDDING_DIM = 10  # valor default, será atualizado pelo pipeline
IK_N_ESTIMATORS = 200
IK_PSI = 0.0025
IK_RANDOM_STATE = 42
IK_MIN_LANCAMENTOS = 30
OOV_TOKEN = "<OOV>"
AUTO_TOKEN = "<AUTO>"
EIF_MAX_DEPTH = 8
EIF_CONTAMINATION = 0.0025
EIF_SCORE_BATCH_SIZE = 250_000
EIF_TRAINING_ROWS_CAP = 1_000_000
EIF_RANDOM_STATE = 97
EIF_THRESHOLD_STABILITY_ALERT = 0.10

# kNN (k-Nearest Neighbors)
KNN_N_NEIGHBORS = 20
KNN_CONTAMINATION = 0.0025
KNN_METHOD = "largest"
KNN_ALGORITHM = "ball_tree"
KNN_N_JOBS = -1
KNN_LEAF_SIZE = 30
KNN_SCORE_BATCH_SIZE = 250_000
KNN_TRAINING_ROWS_CAP = 200_000
KNN_RANDOM_STATE = 103
KNN_THRESHOLD_STABILITY_ALERT = 0.10

# FastABOD (Fast Angle-Based Outlier Detection)
FABOD_CONTAMINATION = 0.0025
FABOD_N_NEIGHBORS = 10
FABOD_METHOD = "fast"
FABOD_ALGORITHM = "ball_tree"
FABOD_N_JOBS = -1
FABOD_LEAF_SIZE = 30
FABOD_SCORE_BATCH_SIZE = 250_000
FABOD_TRAINING_ROWS_CAP = 20_000
FABOD_RANDOM_STATE = 107
FABOD_THRESHOLD_STABILITY_ALERT = 0.10
# FABOD usa apenas 7 features escalares: o sinal angular degrada no espaco com embeddings.

# MCD (Minimum Covariance Determinant)
MCD_CONTAMINATION = 0.0025
MCD_SUPPORT_FRACTION = None  # alternativa para maior contaminacao: 0.75 (requer retreino)
MCD_STORE_PRECISION = True
MCD_SCORE_BATCH_SIZE = 250_000
MCD_TRAINING_ROWS_CAP = 100_000
MCD_RANDOM_STATE = 113
MCD_THRESHOLD_STABILITY_ALERT = 0.10
# MCD usa apenas 7 features escalares (sem embeddings): queda de SNR em alta dimensao
# e violacao da premissa gaussiana multivariada para embeddings densos.

# GMM (Gaussian Mixture Model)
GMM_N_COMPONENTS = 1
GMM_COVARIANCE_TYPE = "full"
GMM_TOL = 1e-3
GMM_REG_COVAR = 1e-6
GMM_MAX_ITER = 100
GMM_N_INIT = 1
GMM_CONTAMINATION = 0.0025
GMM_SCORE_BATCH_SIZE = 250_000
GMM_TRAINING_ROWS_CAP = 100_000
GMM_RANDOM_STATE = 117
GMM_THRESHOLD_STABILITY_ALERT = 0.10
# GMM usa apenas 7 features escalares (sem embeddings): mesma justificativa do MCD.
# BIC/AIC sao persistidos no meta para calibrao futura de k apos backtest.

# local outlier factor
LOF_N_NEIGHBORS = 20
LOF_CONTAMINATION = 0.0025
LOF_NOVELTY = True
LOF_METRIC = "minkowski"
LOF_P = 2
LOF_ALGORITHM = 2  # 1=auto, 2=ball_tree, 3=brute
LOF_N_JOBS = -1
LOF_LEAF_SIZE = 50
LOF_TRAINING_ROWS_CAP = 1_000_000
LOF_SCORE_BATCH_SIZE = 250_000
LOF_RANDOM_STATE = 67

# ECOD (Empirical Cumulative Distribution Outlier Detection)
ECOD_CONTAMINATION = 0.0025
ECOD_N_JOBS = -1
ECOD_TRAINING_ROWS_CAP = 1_000_000
ECOD_SCORE_BATCH_SIZE = 250_000
ECOD_RANDOM_STATE = 71
ECOD_ZERO_VARIANCE_EPSILON = 1e-12

ECOD_FEATURE_COLUMNS = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]

# HBOS (Histogram-Based Outlier Score)
HBOS_CONTAMINATION = 0.0025
HBOS_TRAINING_ROWS_CAP = 1_000_000
HBOS_SCORE_BATCH_SIZE = 250_000
HBOS_ZERO_VARIANCE_EPSILON = ECOD_ZERO_VARIANCE_EPSILON
HBOS_MIN_BINS = 5
HBOS_MAX_BINS = 100
HBOS_FALLBACK_BINS = 10
HBOS_RANDOM_STATE = 42

# COPOD (Copula-Based Outlier Detection)
COPOD_CONTAMINATION = 0.0025
COPOD_N_JOBS = -1
COPOD_TRAINING_ROWS_CAP = 1_000_000
COPOD_ZERO_VARIANCE_EPSILON = ECOD_ZERO_VARIANCE_EPSILON
COPOD_RANDOM_STATE = 79
# COPOD_SCORE_BATCH_SIZE: nao aplicavel. O COPOD requer score completo em uma chamada,
# pois decision_function recalcula ECDF sobre os dados passados e batches geram
# scores inconsistentes entre lotes.

# Benford Adaptativo por Regressao
BENFORDREGRESSION_CONTAMINATION = 0.0025
BENFORDREGRESSION_MIN_LANCAMENTOS = 30
BENFORDREGRESSION_RIDGE_ALPHA = 1.0
BENFORDREGRESSION_RF_N_ESTIMATORS = 200
BENFORDREGRESSION_RF_MAX_DEPTH = 8
BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF = 5
BENFORDREGRESSION_RANDOM_STATE = 83
BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT = 0.10
# BENFORDREGRESSION_SCORE_BATCH_SIZE: nao aplicavel. Scoring por grupos agregados.

# KDE Adaptativo
KDEADAPTIVE_CONTAMINATION = 0.0025 # analise por elbow não foi benéfica para definir esse parâmetro; valor escolhido para manter a consistência com o benchmark inicial.
KDEADAPTIVE_MIN_LANCAMENTOS = 30
KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT = 200
KDEADAPTIVE_GLOBAL_TRAIN_CAP = 10_000
KDEADAPTIVE_ALPHA = 0.5
KDEADAPTIVE_H_CLIP_MIN = 0.1
KDEADAPTIVE_H_CLIP_MAX = 10.0
KDEADAPTIVE_H_GLOBAL_MIN = 1e-3
KDEADAPTIVE_SCALE_EPSILON = 1e-12
KDEADAPTIVE_SCORE_CHUNK_SIZE = 2048
KDEADAPTIVE_RANDOM_STATE = 89
KDEADAPTIVE_THRESHOLD_STABILITY_ALERT = 0.10
KDEADAPTIVE_SIZE_BUCKETS_ENABLED = True
KDEADAPTIVE_SIZE_BUCKET_Q1 = 1.0 / 3.0
KDEADAPTIVE_SIZE_BUCKET_Q2 = 2.0 / 3.0
KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS = 20
# KDEADAPTIVE_SCORE_BATCH_SIZE: nao aplicavel. Scoring por grupos agregados.

# ensemble de modelos
# 4 de 15 votantes (inclui GMM como 15o detector); elevar somente apos backtest
ENSEMBLER_MIN_MODELS = 4
TOTALLY_ATYPICAL = True
ENSEMBLER_ENABLE_DEGREE_PERCENTILES = True  # camada analitica; nao altera voto binario

# shared tokens and numeric guards
OOV_TOKEN = "OOV"
AUTO_TOKEN = "AUTO"
EMBEDDING_DIM = 10
FEATURE_ABS_CLIP = 1_000_000.0

# Benford - Critérios de Nigrini
# https://en.wikipedia.org/wiki/Benford%27s_law#Forensic_accounting_application
# Baseado em: Nigrini, M. J. (2012). Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection

BENFORD_CRITERIA = {
    "tipo_teste_1": [  # 1º dígito
        {"max": 0.006, "resultado": "OK"},  # 0.000 <= MAD <= 0.006
        {"min": 0.006, "max": 0.012, "resultado": "Aceitável"},  # 0.006 < MAD <= 0.012
        {"min": 0.012, "max": 0.015, "resultado": "Atenção"},  # 0.012 < MAD <= 0.015
    ],
    "tipo_teste_2": [  # 2º dígito
        {"max": 0.008, "resultado": "OK"},  # 0.000 <= MAD <= 0.008
        {"min": 0.008, "max": 0.010, "resultado": "Aceitável"},  # 0.008 < MAD <= 0.010
        {"min": 0.010, "max": 0.012, "resultado": "Atenção"},  # 0.010 < MAD <= 0.012
    ],
    "tipo_teste_12": [  # 1º e 2º dígito
        {"max": 0.012, "resultado": "OK"},  # 0.000 <= MAD <= 0.012
        {"min": 0.012, "max": 0.018, "resultado": "Aceitável"},  # 0.012 < MAD <= 0.018
        {"min": 0.018, "max": 0.022, "resultado": "Atenção"},  # 0.018 < MAD <= 0.022
    ],
}


@dataclass(frozen=True)
class AutoencoderConfig:
    # Runtime
    device: str = DEFAULT_DEVICE
    random_state: int = 67
    score_batch_size: int = DEFAULT_AE_SCORE_BATCH_SIZE
    shap_sample: int = 200
    train_num_workers: int = DEFAULT_TRAIN_NUM_WORKERS
    batch_progress: bool = False
    # CUDA optimizations
    use_amp: bool = field(default_factory=lambda: DEFAULT_DEVICE == "cuda")
    pin_memory: bool = field(default_factory=lambda: DEFAULT_DEVICE == "cuda")
    persistent_workers: bool = True
    log_epoch_metrics: bool = True

    # Warm start
    warm_start: bool = False
    strict_warm_start: bool = False

    # Training
    batch_size: int = DEFAULT_AE_TRAIN_BATCH_SIZE
    noise_std: float = 0.05
    noise_fraction_train: float = 0.1
    noise_resample_each_epoch: bool = True
    dropout_rate: float = 0.20
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    scheduler_factor: float = 0.3
    scheduler_patience: int = 7
    early_stopping_patience: int = 10
    epochs: int = 100

    # Architecture: derived input -> 16 -> 8 -> 6 <- 8 <- 16 <- derived input
    # Derived input is computed at runtime as scalar_dim + 2 * EMBEDDING_DIM.
    layer_dims: List[int] = field(default_factory=lambda: [16, 8])
    bottleneck_dim: int = 6

    # Output
    anomaly_significance_level: float = 0.005


AUTOENCODER_CONFIG = AutoencoderConfig()


@dataclass(frozen=True)
class TcnAutoencoderConfig:
    # Runtime
    device: str = AUTOENCODER_CONFIG.device
    random_state: int = AUTOENCODER_CONFIG.random_state
    score_batch_size: int = DEFAULT_TCN_SCORE_BATCH_SIZE
    shap_sample: int = AUTOENCODER_CONFIG.shap_sample
    train_num_workers: int = DEFAULT_TRAIN_NUM_WORKERS
    batch_progress: bool = AUTOENCODER_CONFIG.batch_progress
    use_amp: bool = AUTOENCODER_CONFIG.use_amp
    pin_memory: bool = AUTOENCODER_CONFIG.pin_memory
    persistent_workers: bool = AUTOENCODER_CONFIG.persistent_workers
    log_epoch_metrics: bool = AUTOENCODER_CONFIG.log_epoch_metrics

    # TCN Parameters
    sequence_length: int = 24
    bottleneck_channels: int = 12
    bottleneck_time: int = 5
    dropout: float = 0.10
    kernel_size: int = 3

    # Training
    batch_size: int = DEFAULT_TCN_TRAIN_BATCH_SIZE
    epochs: int = 80
    learning_rate: float = 7e-4
    scheduler_factor: float = AUTOENCODER_CONFIG.scheduler_factor
    scheduler_patience: int = 4
    patience: int = 6
    weight_decay: float = 0.0
    gradient_clip: float = 1.0

    # Output
    anomaly_significance_level: float = AUTOENCODER_CONFIG.anomaly_significance_level


TCN_AUTOENCODER_CONFIG = TcnAutoencoderConfig()