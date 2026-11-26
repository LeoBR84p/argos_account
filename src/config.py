from dataclasses import dataclass, field
from typing import List
import os


# Paralelismo por processo. O orquestrador (src/run_pipeline.py) define CONTABIL_N_JOBS para cada
# processo filho (ex.: 2 processos x 2 threads na maquina alvo: Ryzen 3 5400U, 4 nucleos/8 threads,
# 16 GB, sem CUDA). Sem a variavel, usa 4 = nucleos fisicos: n_jobs=-1 (8 threads logicas) causava
# oversubscription em BLAS/joblib e SMT rende pouco em GEMM, argsort e convolucoes.
def _resolve_n_jobs() -> int:
    raw = os.getenv("CONTABIL_N_JOBS", "").strip()
    if raw.lower() in {"", "auto"}:
        return 4
    try:
        return max(1, int(raw))
    except ValueError:
        raise ValueError(
            f"CONTABIL_N_JOBS invalido: {raw!r}. Use um inteiro >= 1 (ex.: 2) ou 'auto' (padrao: 4)."
        ) from None


N_JOBS = _resolve_n_jobs()
TORCH_NUM_THREADS = N_JOBS

# início e fim do período de interesse
START_TRAIN = "2024-01-01"
END_TRAIN = "2026-06-30"
START_SCORE = "2026-07-01"
END_SCORE = "2026-09-30"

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

# Validacao temporal: painel_test = ultimos TEST_HOLDOUT_MONTHS meses do periodo de treino
# (END_TRAIN - N meses, END_TRAIN]; painel_train = restante. O painel_test mede deriva temporal.
TEST_HOLDOUT_MONTHS = 3

# Historico extra (dias antes de START_TRAIN) extraido pela ingestao apenas para calcular features que
# olham para o passado (dias_ultimo, e_primeiro, log1p_var_median_3m). Sem ele, o 1o lancamento de cada
# conta em jan/2024 seria marcado como "primeiro" (censura a esquerda). As linhas desse periodo nao entram
# em nenhum painel.
FEATURE_HISTORY_LOOKBACK_DAYS = 365

# Diagnosticos fora da amostra: os modelos que concatenam painel_train + painel_test no ajuste final
# ajustam tambem um modelo auxiliar SO no painel_train para medir, no painel_test, a taxa de alertas e
# a estabilidade do threshold. Custo: um ajuste extra por modelo. False = diagnosticos nao calculados.
HOLDOUT_DIAGNOSTICS = True

# shared tokens and numeric guards
OOV_TOKEN = "OOV"
AUTO_TOKEN = "AUTO"
EMBEDDING_DIM = 10
FEATURE_ABS_CLIP = 1_000_000.0

# Benford - Critérios de Nigrini https://en.wikipedia.org/wiki/Benford%27s_law#Forensic_accounting_application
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
        {"max": 0.0012, "resultado": "OK"},  # 0.0000 <= MAD <= 0.0012
        {"min": 0.0012, "max": 0.0018, "resultado": "Aceitável"},  # 0.0012 < MAD <= 0.0018
        {"min": 0.0018, "max": 0.0022, "resultado": "Atenção"},  # 0.0018 < MAD <= 0.0022
    ],
}

# Benford: tamanho minimo de amostra por grupo para o teste ter significado (Nigrini 2012 recomenda
# amostras grandes; abaixo disso o grupo e marcado como 'insuficiente' em vez de classificado)
BENFORD_MIN_N = {"tipo_teste_1": 300, "tipo_teste_2": 300, "tipo_teste_12": 1000}

# phi = fracao dos documentos (no_doc) enviados a revisao que se confirmam como erro real.
# Estimado do registro de revisoes (paths.REVIEWS_PATH) com prior Beta(PHI_PRIOR_ERRORS, PHI_PRIOR_NON_ERRORS):
#   phi = (erros + PHI_PRIOR_ERRORS) / (revisados + PHI_PRIOR_ERRORS + PHI_PRIOR_NON_ERRORS)
# O prior Beta(1, 3) tem media 0.25 (resultado inicial do piloto) e peso de 4 revisoes: domina com poucas
# revisoes e perde influencia a medida que o registro cresce.
PHI_PRIOR_ERRORS = 1.0
PHI_PRIOR_NON_ERRORS = 3.0
PHI_CREDIBLE_LEVEL = 0.90

# distancia interquartil
IQR_MULTIPLIER = 3.0 # regra de negócio definida para identificar outliers extremos - Teste de Tukey padrão é 1,5
# grupos (conta, area, sinal) com menos lancamentos que isto usam o nivel de fallback (no_conta_1d, sinal):
# com n muito pequeno o IQR e zero e qualquer valor diferente seria atipico
IQR_MIN_GROUP_N = 5

# seed canônica do projeto
RANDOM_SEED = 67

# analyze_contamination: o cotovelo e procurado na distribuicao de referencia persistida no treino de cada
# modelo (payload['recalibration']['reference']), a mesma de onde sai o limite; nunca no painel_score.

# ensemble de modelos
# numero minimo de modelos votantes (de 15 detectores, GMM incluido) exigido pelo outcome_reader;
# revisar apos backtest
ENSEMBLER_MIN_MODELS = 5

# isolation forest
ISOFOR_N_ESTIMATORS = 200
ISOFOR_CONTAMINATION = 0.0469
# Fixed subsample chosen to balance tree diversity and representation of rare accounts under the 1M training cap; avoids the very small sample used by sklearn "auto".
ISOFOR_MAX_SAMPLES = 100000
ISOFOR_BOOTSTRAP = False
ISOFOR_RANDOM_STATE = RANDOM_SEED
ISOFOR_N_JOBS = N_JOBS
ISOFOR_TRAINING_ROWS_CAP = 1000000
ISOFOR_SCORE_BATCH_SIZE = 250000
# limite de linhas por lote no score (memoria transitoria do sklearn); lotes pontuados em paralelo por threads
ISOFOR_SCORE_MAX_BATCH_ROWS = 125_000
ISOFOR_THRESHOLD_STABILITY_ALERT = 0.10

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
EIF_MAX_DEPTH = 8
EIF_CONTAMINATION = 0.0439
EIF_SCORE_BATCH_SIZE = 250_000
EIF_TRAINING_ROWS_CAP = 1_000_000
EIF_RANDOM_STATE = RANDOM_SEED
EIF_THRESHOLD_STABILITY_ALERT = 0.10
EIF_N_JOBS = N_JOBS  # threads para a soma de caminhos por arvore no decision_function

# Isolation Kernel Embeddings (IK) - Configuração
IK_EMBEDDING_DIM = 7  # definido pela decisao humana aplicada por src/set_embedding.py
# 200 estimadores deixavam a vizinhanca dos embeddings dominada por ruido de Monte Carlo (sobreposicao kNN@10
# entre sementes 0,24 em dados sinteticos; 0,59 com 4000). Custo baixo: matriz ~entidades x estimadores.
IK_N_ESTIMATORS = 2000
# psi = tamanho da amostra de referencia de cada particao: fracao das entidades (0 < psi < 1) ou valor
# absoluto (>= 1). Com fracao, o valor efetivo fica em [IK_PSI_MIN, n_entidades]: com psi = 1 todas as
# particoes degeneram e os embeddings ficam constantes (ex.: 0.0025 x 30 areas = 1).
IK_PSI = 0.0025
IK_PSI_MIN = 16
IK_RANDOM_STATE = RANDOM_SEED
IK_MIN_LANCAMENTOS = 30

# kNN (k-Nearest Neighbors)
KNN_N_NEIGHBORS = 20
KNN_CONTAMINATION = 0.0348
KNN_METHOD = "largest"
# brute (ArgKmin chunked, exato) e o que o sklearn escolhe para n_features > 15; d = 7 + 2 x IK_EMBEDDING_DIM (21 com dim 7)
KNN_ALGORITHM = "brute"
KNN_N_JOBS = N_JOBS
KNN_LEAF_SIZE = 30
KNN_SCORE_BATCH_SIZE = 250_000
KNN_TRAINING_ROWS_CAP = 200_000
KNN_RANDOM_STATE = RANDOM_SEED
KNN_THRESHOLD_STABILITY_ALERT = 0.10
# Busca exata de vizinhos por blocos de embedding no score (distancias identicas ao brute); False = pyod.
KNN_BLOCK_SEARCH = True
# Diagnostico fora da amostra: amostra do painel_test pontuada pelo auxiliar (so diagnostico).
KNN_HOLDOUT_TEST_SAMPLE = 250_000

# FastABOD (Fast Angle-Based Outlier Detection)
FABOD_CONTAMINATION = 0.0085
FABOD_N_NEIGHBORS = 10
FABOD_METHOD = "fast"
FABOD_ALGORITHM = "brute"
FABOD_N_JOBS = N_JOBS
FABOD_LEAF_SIZE = 30
FABOD_SCORE_BATCH_SIZE = 250_000
FABOD_ABOD_BATCH_SIZE = 50_000  # linhas por lote no calculo vetorizado do ABOD (memoria ~ lote x k x k x 8 B)
FABOD_TRAINING_ROWS_CAP = 20_000
FABOD_RANDOM_STATE = RANDOM_SEED
FABOD_THRESHOLD_STABILITY_ALERT = 0.10
# FABOD usa apenas 7 features escalares: o sinal angular degrada no espaco com embeddings.

# MCD (Minimum Covariance Determinant)
MCD_CONTAMINATION = 0.0264
MCD_SUPPORT_FRACTION = None  # None = ~(n+p+1)/2 (ponto de ruptura maximo); valores maiores REDUZEM a tolerancia a contaminacao (requer retreino)
MCD_STORE_PRECISION = True
MCD_SCORE_BATCH_SIZE = 250_000
MCD_TRAINING_ROWS_CAP = 100_000
MCD_RANDOM_STATE = RANDOM_SEED
MCD_THRESHOLD_STABILITY_ALERT = 0.10
# MCD usa apenas 7 features escalares (sem embeddings): queda de SNR em alta dimensao
# e violacao da premissa gaussiana multivariada para embeddings densos.

# GMM (Gaussian Mixture Model)
# n_components escolhido por BIC entre os candidatos. Se o escolhido for 1, o GMM equivale a uma
# distancia de Mahalanobis classica (redundante com o MCD robusto) e sai da votacao do ensemble
# (meta `ensemble_eligible = false`), continuando a gerar seus outputs.
GMM_N_COMPONENTS_CANDIDATES = (1, 2, 3, 4, 5, 6)
GMM_COVARIANCE_TYPE = "full"
GMM_TOL = 1e-3
GMM_REG_COVAR = 1e-6
GMM_MAX_ITER = 100
GMM_N_INIT = 1
GMM_CONTAMINATION = 0.0406
GMM_SCORE_BATCH_SIZE = 250_000
GMM_TRAINING_ROWS_CAP = 100_000
GMM_RANDOM_STATE = RANDOM_SEED
GMM_THRESHOLD_STABILITY_ALERT = 0.10
# GMM usa apenas 7 features escalares (sem embeddings): mesma justificativa do MCD.
# BIC/AIC sao persistidos no meta para calibrao futura de k apos backtest.

# local outlier factor
LOF_N_NEIGHBORS = 20
LOF_CONTAMINATION = 0.0352
LOF_NOVELTY = True
LOF_METRIC = "minkowski"
LOF_P = 2
LOF_ALGORITHM = 3  # 1=auto, 2=ball_tree, 3=brute (exato; recomendado para d > 15, ver KNN_ALGORITHM)
LOF_N_JOBS = N_JOBS
LOF_LEAF_SIZE = 50
LOF_TRAINING_ROWS_CAP = 1_000_000
LOF_SCORE_BATCH_SIZE = 250_000
LOF_RANDOM_STATE = RANDOM_SEED
LOF_THRESHOLD_STABILITY_ALERT = 0.10
# Busca exata de vizinhos por blocos de embedding no score (models/_neighbors_core.py); False = brute do sklearn.
# Diferenca maxima de 4 ulp float32 no grau, sem mudar sinalizacoes.
LOF_BLOCK_SEARCH = True
# Diagnostico fora da amostra (so diagnostico; nao afeta modelo final nem score): amostras do auxiliar.
LOF_HOLDOUT_TRAIN_CAP = 200_000
LOF_HOLDOUT_TEST_SAMPLE = 250_000

# ECOD (Empirical Cumulative Distribution Outlier Detection)
ECOD_CONTAMINATION = 0.0431
ECOD_TRAINING_ROWS_CAP = 1_000_000
ECOD_SCORE_BATCH_SIZE = 250_000
ECOD_RANDOM_STATE = RANDOM_SEED
ECOD_ZERO_VARIANCE_EPSILON = 1e-12
ECOD_THRESHOLD_STABILITY_ALERT = 0.10

# sin_data/cos_data fora: a cauda da ECDF de uma codificacao ciclica cai nos dias de virada de trimestre
# (falso positivo sazonal; mesmo motivo da exclusao no HBOS).
ECOD_FEATURE_COLUMNS = [
    "mont_mi_z",
    "tipo_doc_hot",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]

# HBOS (Histogram-Based Outlier Score)
HBOS_CONTAMINATION = 0.0032
HBOS_TRAINING_ROWS_CAP = 1_000_000
HBOS_SCORE_BATCH_SIZE = 250_000
HBOS_ZERO_VARIANCE_EPSILON = ECOD_ZERO_VARIANCE_EPSILON
HBOS_MIN_BINS = 5
HBOS_MAX_BINS = 100
HBOS_RANDOM_STATE = RANDOM_SEED
HBOS_THRESHOLD_STABILITY_ALERT = 0.10

# COPOD (Copula-Based Outlier Detection)
COPOD_CONTAMINATION = 0.0319
COPOD_TRAINING_ROWS_CAP = 1_000_000
COPOD_ZERO_VARIANCE_EPSILON = ECOD_ZERO_VARIANCE_EPSILON
COPOD_RANDOM_STATE = RANDOM_SEED
# Com a ECDF fixada no treino (EcdfOutlierScorer) o score nao depende do lote.
COPOD_SCORE_BATCH_SIZE = 250_000
COPOD_THRESHOLD_STABILITY_ALERT = 0.10

# Benford Adaptativo por Regressao
BENFORDREGRESSION_CONTAMINATION = 0.0078
BENFORDREGRESSION_MIN_LANCAMENTOS = 30
BENFORDREGRESSION_RIDGE_ALPHA = 1.0
BENFORDREGRESSION_RF_N_ESTIMATORS = 200
BENFORDREGRESSION_RF_MAX_DEPTH = 8
BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF = 5
BENFORDREGRESSION_RANDOM_STATE = RANDOM_SEED
BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT = 0.10
# Linhas por lote na extracao de digitos (strings intermediarias ~170 bytes/linha); <= 0 desativa os lotes.
BENFORDREGRESSION_DIGIT_BATCH_ROWS = 500_000
# BENFORDREGRESSION_SCORE_BATCH_SIZE: nao aplicavel. Scoring por grupos agregados.

# KDE Adaptativo
KDEADAPTIVE_CONTAMINATION = 0.044 # analise por elbow não foi benéfica para definir esse parâmetro; valor escolhido para manter a consistência com o benchmark inicial.
KDEADAPTIVE_MIN_LANCAMENTOS = 30
KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT = 200
KDEADAPTIVE_GLOBAL_TRAIN_CAP = 10_000
KDEADAPTIVE_ALPHA = 0.5
KDEADAPTIVE_H_CLIP_MIN = 0.1
KDEADAPTIVE_H_CLIP_MAX = 10.0
KDEADAPTIVE_H_GLOBAL_MIN = 1e-3
KDEADAPTIVE_SCALE_EPSILON = 1e-12
# Piso da escala por feature dentro do grupo: max(desvio_grupo, fracao x desvio_global_da_feature). Evita que
# coluna quase constante no grupo exploda o grau e que coluna constante dependa da unidade de medida.
KDEADAPTIVE_SCALE_FLOOR_FRAC = 0.05
KDEADAPTIVE_SCORE_CHUNK_SIZE = 2048
KDEADAPTIVE_PARALLEL_BATCH_GROUPS = 64  # grupos por lote enviado a cada worker do joblib
KDEADAPTIVE_RANDOM_STATE = RANDOM_SEED
KDEADAPTIVE_THRESHOLD_STABILITY_ALERT = 0.10
KDEADAPTIVE_SIZE_BUCKETS_ENABLED = True
# Faixas de tamanho da UNIDADE (grupo, mes): limites superiores inclusivos de n_rows_valid. O score da unidade e
# a media das linhas e sua dispersao cai com o numero de linhas; um quantil unico marcava demais unidades pequenas.
KDEADAPTIVE_UNIT_ROWS_BAND_EDGES = (1, 2, 3, 5, 10, 20, 50, 100, 300)
# Minimo de unidades de referencia por faixa (faixas menores sao fundidas com a seguinte).
KDEADAPTIVE_UNIT_ROWS_BAND_MIN_UNITS = 200
KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS = 20
# KDEADAPTIVE_SCORE_BATCH_SIZE: nao aplicavel. Scoring por grupos agregados.

@dataclass(frozen=True)
class AutoencoderConfig:
    # Runtime
    device: str = "cpu"
    random_state: int = RANDOM_SEED
    score_batch_size: int = 32768
    shap_sample: int = 200
    # DataLoader workers: 0 = fatiamento de tensores residentes no proprio processo (sem spawn/IPC);
    # workers so compensam quando __getitem__ e caro (I/O), o que nao e o caso aqui.
    train_num_workers: int = 0
    torch_num_threads: int = TORCH_NUM_THREADS
    batch_progress: bool = False
    log_epoch_metrics: bool = True

    # Warm start
    warm_start: bool = False
    strict_warm_start: bool = False

    # Training
    batch_size: int = 4096
    noise_std: float = 0.05
    noise_fraction_train: float = 0.1
    noise_resample_each_epoch: bool = True
    dropout_rate: float = 0.20
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    scheduler_factor: float = 0.3
    scheduler_patience: int = 3
    # >= scheduler_patience + 2: permite treinar ao menos 2 epocas com LR reduzido antes de parar.
    early_stopping_patience: int = 6
    epochs: int = 100

    # Architecture: derived input -> 16 -> 8 -> 6 <- 8 <- 16 <- derived input
    # Derived input is computed at runtime as scalar_dim + 2 * EMBEDDING_DIM.
    layer_dims: List[int] = field(default_factory=lambda: [16, 8])
    bottleneck_dim: int = 6

    # Padronizacao por feature (media/desvio do treino, persistidos no .pt) antes do encoder, para o
    # erro de reconstrucao nao ser dominado por features de maior escala (ex.: dias_ultimo).
    standardize_features: bool = True

    # Output
    anomaly_significance_level: float = 0.005


AUTOENCODER_CONFIG = AutoencoderConfig()
# Fracao das linhas de cada lote de treino do AE com conta/area trocadas por OOV (treina o embedding OOV).
AUTOENCODER_OOV_TRAIN_RATE = 0.01


@dataclass(frozen=True)
class TcnAutoencoderConfig:
    # Runtime
    device: str = AUTOENCODER_CONFIG.device
    random_state: int = AUTOENCODER_CONFIG.random_state
    score_batch_size: int = AUTOENCODER_CONFIG.score_batch_size
    shap_sample: int = AUTOENCODER_CONFIG.shap_sample
    train_num_workers: int = 0
    torch_num_threads: int = TORCH_NUM_THREADS
    batch_progress: bool = AUTOENCODER_CONFIG.batch_progress
    log_epoch_metrics: bool = AUTOENCODER_CONFIG.log_epoch_metrics

    # TCN Parameters
    sequence_length: int = 24
    bottleneck_channels: int = 12
    bottleneck_time: int = 5
    dropout: float = 0.10
    kernel_size: int = 3

    # Training
    batch_size: int = 3072
    epochs: int = 20
    # Janelas de treino sorteadas por epoca (semente random_state + epoca); <= 0 usa todas.
    train_windows_per_epoch: int = 2_000_000
    learning_rate: float = 7e-4
    scheduler_factor: float = AUTOENCODER_CONFIG.scheduler_factor
    scheduler_patience: int = 2
    # >= scheduler_patience + 2: com patience 3 o early stopping parava na mesma epoca em que o LR seria reduzido.
    patience: int = 5
    # Validacao por epoca (early stopping/scheduler) em subconjunto fixo de janelas; o quantil do
    # threshold continua sendo calculado na validacao completa ao final. 0 = validacao completa.
    val_subset_windows: int = 500_000
    weight_decay: float = 0.0
    gradient_clip: float = 1.0

    standardize_features: bool = AUTOENCODER_CONFIG.standardize_features

    # Output
    anomaly_significance_level: float = AUTOENCODER_CONFIG.anomaly_significance_level


TCN_AUTOENCODER_CONFIG = TcnAutoencoderConfig()
# Fracao das janelas de cada lote de treino do TCN com conta/area trocadas por OOV (treina o embedding OOV).
TCN_OOV_TRAIN_RATE = 0.01
