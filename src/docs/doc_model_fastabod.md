# doc_model_fastabod.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_fastabod.py
- **Tipo:** Detector de anomalia angular (FastABOD - PyOD)
- **Posicao no ensemble:** votante 9 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 48 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/7 ate fim da etapa 7/7) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar pontos com padrão angular inconsistente em vizinhanca local, complementando detectores de distância e densidade.

## 3. Fundamentação teórica

ABOD mede variação angular entre vetores de diferenca para vizinhos de cada ponto. A variante FastABOD aproxima o cálculo usando k vizinhos.

No pipeline:

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model
- observacao: o threshold tende a ser negativo na escala PyOD do ABOD

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.abod.ABOD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.abod.ABOD>. Acesso em: 15 mar. 2026.
- KRIEGEL, Hans-Peter et al. Angle-Based Outlier Detection in High-dimensional Data. KDD 2008.

### 3.1 Intuição e Modelo Matemático (Didático)

ABOD nao olha apenas distância; olha geometria angular da vizinhanca. Pontos centrais tendem a ter grande variabilidade de angulos entre vetores para vizinhos. Pontos outliers tendem a ter variabilidade angular menor (direcoes mais "alinhadas").

No conceito original, calcula-se a variância ponderada de angulos:
$$
ABOF(p)=Var\left(\frac{\langle x_i-p,\ x_j-p\rangle}{\|x_i-p\|^2\|x_j-p\|^2}\right)
$$
Valores menores de $ABOF$ indicam maior anomalia. FastABOD aproxima esse cálculo usando apenas $k$ vizinhos, reduzindo custo.

Intuição: dois pontos podem ter distância parecida ao centro, mas geometria angular diferente. ABOD explora essa diferenca.

## 4. Adaptações para o contexto BNDES

1. Usa apenas 7 features escalares (sem embeddings) para reduzir custo angular.
2. Cap de treino agressivo (20k) para viabilidade computacional.
3. Calibração no painel_test com threshold_delta_rel e warning.
4. Enriquecimento por dict_iqr e filtro final de atipicos.

## 5. Premissas adotadas

1. Estrutura angular local traz sinal complementar ao ensemble.
2. contamination inicial de 0,25%.
3. Cap de treino nao elimina os padroes mais relevantes.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0025 | FABOD_CONTAMINATION | taxa alvo inicial |
| n_neighbors | 10 | FABOD_N_NEIGHBORS | granularidade angular |
| method | fast | FABOD_METHOD | desempenho |
| algorithm | ball_tree | FABOD_ALGORITHM | busca eficiente |
| n_jobs | -1 | FABOD_N_JOBS | paralelismo |
| leaf_size | 30 | FABOD_LEAF_SIZE | ajuste da arvore |
| score_batch_size | 250000 | FABOD_SCORE_BATCH_SIZE | controle de memoria |
| training_rows_cap | 20000 | FABOD_TRAINING_ROWS_CAP | viabilidade de treino |
| random_state | 107 | FABOD_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | FABOD_THRESHOLD_STABILITY_ALERT | monitoramento |

### 6.1 Fluxo de calibração de contamination na rodada

1. Rodada inicial com 0,25%.
2. Análise em src/analyze_contamination.py.
3. Aplicacao com src/set_contamination.py.
4. Reexecucao de src/models/_fastabod.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares | Treino e calibração |
| painel_score.parquet | mesmas + campos base | Inferencia |
| dict_iqr.json | avg/median por grupo/fallback | Enriquecimento |

## 8. Saídas produzidas

### 8.0 Referência de contrato de artefatos

Este documento segue o contrato base de artefatos definido em:

- src/docs/template_spec_doc_artifacts.md (governança geral)
- src/docs/template_doc_artifacts_schemas_operacionais.md (schema base de output/joblib-meta)
- src/docs/template_doc_artifacts_transversais.md (dict_iqr, ruler, embeddings, benford, ik_meta)
- src/docs/template_doc_artifacts_checklist.md (critérios de revisao)

As secoes 8.1+ deste arquivo registram os deltas as-is do modelo sobre esse contrato base.

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/fastabod.parquet | Parquet snappy | Registros atipicos com degree |
| output/fastabod.csv | CSV BRL | Saída operacional |
| model_artifacts/fastabod.joblib | joblib lz4 | Modelo + features |
| model_artifacts/fastabod_meta.json | JSON | thresholds, deltas, rates e drift |

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Score FastABOD | Maior = mais anomalo (menos negativo) |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_fastabod
- **Campo de grau:** atipico_degree_fastabod
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas.
2. Prepara treino, aplica cap.
3. Treina FastABOD.
4. Calibra threshold no painel_test.
5. Pontua score em lotes no painel_score.
6. Loga drift stats.
7. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model
- threshold_train_model e tipicamente negativo no FastABOD.

### 9.3 Features utilizadas

- mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Sem embeddings.

## 10. Logging e drift

- execution log em 7 etapas.
- drift log com threshold_train_model, threshold_test_calibrated, anomaly_rate_train/test, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_fastabod.py | 9 | sinal de score, threshold negativo, calibração, batch scoring, contrato sem score_samples e metadados |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
