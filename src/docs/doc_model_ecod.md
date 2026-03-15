# doc_model_ecod.md

## 1. Identificacao
- **Arquivo:** _ecod.py
- **Tipo:** Detector de anomalia por distribuicao empirica (ECOD)
- **Posicao no ensemble:** votante 6 de 16
- **Execucao tipica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Detectar observacoes com baixa probabilidade empirica nas caudas das features escalares do painel.

## 3. Fundamentacao teorica
ECOD usa funcoes de distribuicao acumulada empirica por feature para estimar raridade de cada ponto, sem assumir forma parametrica gaussiana.

No pipeline:
- atipico_degree = decision_function(x)
- threshold_degree = model.threshold_
- atipico = 1 quando atipico_degree > threshold_degree

**Referencias (ABNT):**
- PYOD DEVELOPERS. pyod.models.ecod.ECOD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.ecod.ECOD>. Acesso em: 15 mar. 2026.
- NIST/SEMATECH. e-Handbook of Statistical Methods - Empirical Distribution Function. Disponivel em: <https://www.itl.nist.gov/div898/handbook/>. Acesso em: 15 mar. 2026.

## 4. Adaptacoes para o contexto BNDES
1. Uso exclusivo de 7 features escalares (sem embeddings).
2. Exclusao automatica de features com variancia zero.
3. Score em lotes para controle de memoria.
4. Enriquecimento de saida com avg/median via dict_iqr.

## 5. Premissas adotadas
1. Caudas empiricas das features capturam anomalia operacional.
2. O valor inicial de contamination e 0,25% (0.0025).
3. Treino sob cap preserva representatividade minima.

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| contamination | 0.0025 | ECOD_CONTAMINATION | taxa alvo inicial |
| n_jobs | -1 | ECOD_N_JOBS | paralelismo |
| training_rows_cap | 1000000 | ECOD_TRAINING_ROWS_CAP | custo controlado |
| score_batch_size | 250000 | ECOD_SCORE_BATCH_SIZE | memoria/throughput |
| random_state | 71 | ECOD_RANDOM_STATE | reproducibilidade |
| zero_variance_epsilon | 1e-12 | ECOD_ZERO_VARIANCE_EPSILON | estabilidade numerica |

### 6.1 Fluxo de calibracao de contamination na rodada
1. Executar com 0,25% (0.0025).
2. Rodar src/analyze_contamination.py.
3. Aplicar com src/set_contamination.py.
4. Reexecutar src/models/_ecod.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| painel_train.parquet + painel_test.parquet | mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m | Treino |
| painel_score.parquet | mesmas features + campos base | Inferencia |
| dict_iqr.json | avg/median por grupo/fallback | Enriquecimento |

## 8. Saidas produzidas

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteudo |
|---|---|---|
| output/ecod.parquet | Parquet zstd | Registros atipicos com degree |
| output/ecod.csv | CSV BRL | Saida operacional |
| src/models/artifacts/ecod.joblib | joblib lz4 | Modelo + metadados de features ativas |
| src/models/artifacts/ecod_meta.json | JSON | Parametros, threshold e drift |

**Padroes de serializacao aplicados:** parquet zstd, joblib lz4, CSV BRL (utf-8, ;, data e numero BR).

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
|---|---|---|---|
| id | str | Identificador | Chave tecnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Score ECOD | Maior = mais anomalo |
| avg | float | Media de referencia | Contextualizacao |
| median | float | Mediana de referencia | Contextualizacao robusta |

### 8.3 Contribuicao ao ensemble
- **Campo de voto:** atipico_ecod
- **Campo de grau:** atipico_degree_ecod
- **Direcao:** maior atipico_degree = maior anomalia.

## 9. Especificacao tecnica

### 9.1 Pipeline
1. Carrega paineis e valida colunas.
2. Concatena train+test, prepara chaves e cap de treino.
3. Monta matriz escalar e remove colunas de variancia zero.
4. Treina ECOD e obtém threshold_degree.
5. Pontua painel_score em lotes.
6. Loga drift stats (all/anomalies).
7. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Features utilizadas
- mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Fill values: 0.0 (geral) e -1.0 para dias_ultimo.
- Sem uso de embeddings neste modelo.

## 10. Logging e drift
- execution log em 9 etapas.
- drift log com threshold_degree, contamination, score_rows, anomaly_rows e contagem de features ativas/excluidas.

## 11. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_ecod.py | 7 | matriz escalar, clipping, exclusao de variancia zero, score em lote, downsample e persistencia de metadados |
