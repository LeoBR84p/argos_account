# doc_model_mcd.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_mcd.py
- **Tipo:** Detector robusto por distância de Mahalanobis (MCD)
- **Posicao no ensemble:** votante 10 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/7 ate fim da etapa 7/7) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar lancamentos distantes do centro robusto multivariado usando estimativa robusta de covariancia.

## 3. Fundamentação teórica

MCD estima media/covariancia robustas e usa distância de Mahalanobis robusta como score.

No pipeline:

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.mcd.MCD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.mcd.MCD>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. Robust covariance estimation and Mahalanobis distances. Disponivel em: <https://scikit-learn.org/stable/modules/covariance.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

MCD busca um subconjunto "limpo" dos dados para estimar centro e covariancia robustos, minimizando influencia de outliers no proprio ajuste.

Com media robusta $\mu_r$ e covariancia robusta $\Sigma_r$, a distância de Mahalanobis robusta e:
$$
d_r(x)=\sqrt{(x-\mu_r)^\top \Sigma_r^{-1}(x-\mu_r)}
$$
Quanto maior $d_r(x)$, mais distante da nuvem robusta o ponto esta.

Intuição: diferente de covariancia classica, o ajuste robusto nao "puxa" o centro para valores extremos. Isso melhora detecao em presenca de contaminação real na base.

## 4. Adaptações para o contexto BNDES

1. Uso apenas de 7 features escalares (sem embeddings) para reduzir degradacao de SNR em alta dimensao.
2. Cap de treino em 100k linhas.
3. Calibração no painel_test com alerta de estabilidade.
4. Persistência de métricas numericas (covariance_det, condition number, logdet).

## 5. Premissas adotadas

1. Distância robusta multivariada diferencia eventos raros no painel.
2. contamination inicial de 0,25%.
3. Estrutura de covariancia e estimavel sob cap de treino adotado.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0025 | MCD_CONTAMINATION | taxa alvo inicial |
| support_fraction | None | MCD_SUPPORT_FRACTION | suporte robusto padrão |
| store_precision | True | MCD_STORE_PRECISION | rastreabilidade numerica |
| score_batch_size | 250000 | MCD_SCORE_BATCH_SIZE | controle de memoria |
| training_rows_cap | 100000 | MCD_TRAINING_ROWS_CAP | custo controlado |
| random_state | 113 | MCD_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | MCD_THRESHOLD_STABILITY_ALERT | monitoramento |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com 0,25%.
2. Avaliar em src/analyze_contamination.py.
3. Aplicar em src/set_contamination.py.
4. Reexecutar src/models/_mcd.py.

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
| output/mcd.parquet | Parquet snappy | Registros atipicos com degree |
| output/mcd.csv | CSV BRL | Saída operacional |
| model_artifacts/mcd.joblib | joblib lz4 | Modelo + metadados robustos |
| model_artifacts/mcd_meta.json | JSON | thresholds, deltas, covariancia e drift |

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
| atipico_degree | float32 | Score MCD | Maior = mais anomalo |
| avg | float | Media referência | Contexto |
| median | float | Mediana referência | Contexto robusto |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_mcd
- **Campo de grau:** atipico_degree_mcd
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas.
2. Prepara base e aplica cap.
3. Treina MCD e calcula threshold_train_model.
4. Calibra threshold no painel_test.
5. Pontua score em lotes no painel_score.
6. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

### 9.3 Features utilizadas

- mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Sem embeddings.

## 10. Logging e drift

- execution log em 7 etapas.
- drift log com threshold_train_model, threshold_test_calibrated, contamination, rates e score_rows/anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_mcd.py | 10 | sinal de score, threshold positivo, calibração, batch scoring, h_subset_size e metadados robustos |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
