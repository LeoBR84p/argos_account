# doc_model_gmm.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_gmm.py
- **Tipo:** Detector de anomalia por mistura gaussiana (GMM)
- **Posicao no ensemble:** votante 11 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/7 ate fim da etapa 7/7) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Modelar a densidade normal esperada e detectar pontos de baixa probabilidade com score de outlier baseado em GMM.

## 3. Fundamentação teórica

O GMM ajusta uma mistura de gaussianas por EM e converte baixa densidade em score de anomalia.

No pipeline:

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.gmm.GMM. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.gmm.GMM>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. sklearn.mixture.GaussianMixture. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

GMM modela os dados como mistura de distribuições gaussianas. Cada componente representa um "regime" estatístico; a soma ponderada explica a densidade observada.

Forma da mistura:
$$
p(x)=\sum_{m=1}^{M}\pi_m\,\mathcal{N}(x\mid \mu_m,\Sigma_m),\quad \sum_m\pi_m=1
$$
O ajuste e feito por EM (Expectation-Maximization), alternando:

1. E-step: responsabilidades de cada componente por ponto.
2. M-step: atualização de $\pi_m,\mu_m,\Sigma_m$.

Pontos com baixa verossimilhanca $p(x)$ tendem a receber maior score de anomalia. Intuição: se um ponto nao se encaixa bem em nenhum componente da mistura, ele e raro.

## 4. Adaptações para o contexto BNDES

1. Uso de 7 features escalares (sem embeddings).
2. n_components=1 como baseline com BIC/AIC monitorados para calibração futura.
3. Registro explicito de convergencia EM, n_iter e lower_bound.
4. Calibração de threshold no painel_test com alerta de estabilidade.

## 5. Premissas adotadas

1. Aproximacao gaussiana unica e util como baseline robusto no ensemble.
2. contamination inicial de 0,25%.
3. Cap de treino de 100k preserva custo sob controle.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_components | 1 | GMM_N_COMPONENTS | baseline unimodal |
| covariance_type | full | GMM_COVARIANCE_TYPE | correlação completa |
| tol | 1e-3 | GMM_TOL | convergencia EM |
| reg_covar | 1e-6 | GMM_REG_COVAR | estabilidade numerica |
| max_iter | 100 | GMM_MAX_ITER | limite operacional |
| n_init | 1 | GMM_N_INIT | baseline de custo |
| contamination | 0.0025 | GMM_CONTAMINATION | taxa alvo inicial |
| score_batch_size | 250000 | GMM_SCORE_BATCH_SIZE | memoria/throughput |
| training_rows_cap | 100000 | GMM_TRAINING_ROWS_CAP | custo controlado |
| random_state | 117 | GMM_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | GMM_THRESHOLD_STABILITY_ALERT | monitoramento |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com 0,25%.
2. Avaliar em src/analyze_contamination.py.
3. Aplicar em src/set_contamination.py.
4. Reexecutar src/models/_gmm.py.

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
| output/gmm.parquet | Parquet snappy | Registros atipicos com degree |
| output/gmm.csv | CSV BRL | Saída operacional |
| model_artifacts/gmm.joblib | joblib lz4 | Modelo + pesos/componentes |
| model_artifacts/gmm_meta.json | JSON | thresholds, convergencia EM, BIC/AIC e drift |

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
| atipico_degree | float32 | Score GMM | Maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_gmm
- **Campo de grau:** atipico_degree_gmm
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas.
2. Prepara treino e aplica cap.
3. Treina GMM e coleta convergencia/BIC/AIC.
4. Calibra threshold no painel_test.
5. Pontua painel_score em lotes.
6. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

### 9.3 Features utilizadas

- mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Sem embeddings.

## 10. Logging e drift

- execution log em 7 etapas.
- drift log com threshold_train_model, threshold_test_calibrated, rates, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_gmm.py | 12 | sinal, threshold positivo, batch scoring, convergencia, BIC/AIC e metadados completos |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
