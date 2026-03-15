# doc_model_kdeadaptive.md

## 1. Identificacao
- **Arquivo:** _kdeadaptive.py
- **Tipo:** Detector de anomalia por densidade kernel adaptativa por grupo
- **Posicao no ensemble:** votante 12 de 16
- **Execucao tipica:** 16 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Modelar densidade por grupos de conta/area com fallback global para contas novas, preservando detecao em comportamento heterogeneo.

## 3. Fundamentacao teorica
O modelo ajusta KDE por grupo quando ha dados suficientes e usa KDE global para fallback. O score final por grupo e normalizado pelo threshold correspondente.

No pipeline:
- score_raw = raridade por KDE
- threshold_used = threshold (grupo conhecido) ou threshold_global (fallback)
- atipico_degree = score_raw / threshold_used
- atipico = 1 quando atipico_degree > 1.0

**Referencias (ABNT):**
- SCIKIT-LEARN DEVELOPERS. sklearn.neighbors.KernelDensity. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html>. Acesso em: 15 mar. 2026.
- SILVERMAN, B. W. Density Estimation for Statistics and Data Analysis. London: Chapman and Hall, 1986.

## 4. Adaptacoes para o contexto BNDES
1. Treino de KDE por chave (no_conta_5d, area_depto) com minimo de lancamentos.
2. Fallback para KDE global em contas novas/insuficientes.
3. Threshold duplo: threshold local e threshold_global.
4. Propagacao de score por grupo para linhas do painel_score.
5. Campo adicional is_new_account no output final.

## 5. Premissas adotadas
1. Densidade por grupo explica melhor heterogeneidade contabil.
2. contamination inicial de 0,25%.
3. fallback global preserva cobertura para contas novas.

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| contamination | 0.0025 | KDEADAPTIVE_CONTAMINATION | quantil alvo de thresholds |
| min_lancamentos | 30 | KDEADAPTIVE_MIN_LANCAMENTOS | criterio minimo por conta |
| train_cap_per_account | 200 | KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT | custo por grupo |
| global_train_cap | 10000 | KDEADAPTIVE_GLOBAL_TRAIN_CAP | custo do fallback |
| alpha | 0.5 | KDEADAPTIVE_ALPHA | ajuste da banda |
| h_clip_min / h_clip_max | 0.1 / 10.0 | KDEADAPTIVE_H_CLIP_MIN / MAX | estabilidade de bandwidth |
| h_global_min | 1e-3 | KDEADAPTIVE_H_GLOBAL_MIN | piso de banda global |
| scale_epsilon | 1e-12 | KDEADAPTIVE_SCALE_EPSILON | robustez numerica |
| score_chunk_size | 2048 | KDEADAPTIVE_SCORE_CHUNK_SIZE | controle de memoria |
| random_state | 89 | KDEADAPTIVE_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | KDEADAPTIVE_THRESHOLD_STABILITY_ALERT | monitoramento |

### 6.1 Fluxo de calibracao de contamination na rodada
1. Executar com 0,25%.
2. Avaliar em src/analyze_contamination.py.
3. Persistir ajuste em src/set_contamination.py.
4. Reexecutar src/models/_kdeadaptive.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| painel_train.parquet + painel_test.parquet | mont_mi_z/mont_mi_wz, log1p_var_median_3m, dias_ultimo, sin_data, cos_data, no_conta_5d, area_depto | Treino por grupo |
| painel_score.parquet | mesmas + campos base | Inferencia |
| dict_iqr.json | avg/median por grupo/fallback | Enriquecimento |

## 8. Saidas produzidas

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteudo |
|---|---|---|
| output/kdeadaptive.parquet | Parquet zstd | Registros atipicos com degree e flag de conta nova |
| output/kdeadaptive.csv | CSV BRL | Saida operacional |
| src/models/artifacts/kdeadaptive.joblib | joblib lz4 | Modelos KDE por grupo + global |
| src/models/artifacts/kdeadaptive_meta.json | JSON | thresholds, contagens de grupos, fallback e drift |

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
| atipico_degree | float32 | Score normalizado | >1 indica acima do threshold usado |
| is_new_account | bool/int8 | Flag de fallback | 1/True = conta nova (uso de KDE global) |
| avg | float | Media referencia | Contextualizacao |
| median | float | Mediana referencia | Contextualizacao robusta |

### 8.3 Contribuicao ao ensemble
- **Campo de voto:** atipico_kdeadaptive
- **Campo de grau:** atipico_degree_kdeadaptive
- **Direcao:** maior atipico_degree = maior anomalia.

## 9. Especificacao tecnica

### 9.1 Pipeline
1. Carrega paineis e valida colunas.
2. Prepara chaves e base de treino combinada.
3. Treina KDE por grupo e KDE global.
4. Calcula threshold e threshold_global por quantil de contamination.
5. Calibra threshold_test_calibrated no painel_test.
6. Pontua grupos do painel_score (score_raw, atipico_degree, atipico).
7. Propaga score de grupo para linhas, enriquece com dict_iqr e filtra atipicos.
8. Persiste modelo/meta/saidas.

### 9.2 Sinal e threshold
- atipico_degree = score_raw / threshold_used
- threshold_used = threshold_global quando is_fallback=True, senao threshold
- atipico = 1 quando atipico_degree > 1.0

### 9.3 Features utilizadas
- KDE_FEATURE_COLUMNS: mont_mi_z/mont_mi_wz, log1p_var_median_3m, dias_ultimo, sin_data, cos_data.
- Sem embeddings IK.

## 10. Logging e drift
- execution log em 9 etapas, incluindo contagens de grupos e fallback.
- drift log com threshold, threshold_global, threshold_test_calibrated, score_rows, anomaly_rows, score_groups e score_groups_fallback.

## 11. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_kdeadaptive.py | 7 | estabilidade numerica, fallback de conta nova, regra atipico_degree>1, integridade do merge e metadados obrigatorios |
