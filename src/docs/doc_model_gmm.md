# doc_model_gmm.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_gmm.py
- **Tipo:** Detector de anomalia por mistura gaussiana (GMM)
- **Posicao no ensemble:** votante 11 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/7 ate fim da etapa 7/7) - AMD Ryzen 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Modelar a densidade normal esperada e detectar pontos de baixa probabilidade com score de outlier baseado em GMM.

## 3. Fundamentação teórica

O GMM ajusta uma mistura de gaussianas por EM e converte baixa densidade em score de anomalia.

No pipeline:

- atipico_degree = decision_function(x) = $-\log p(x)$ (maior = mais anomalo)
- atipico = 1 quando atipico_degree > threshold_train_model (comparacao em float64; NaN nunca vira atipico)
- $-\log p(x)$ pode ser negativo quando $p(x) > 1$ (plausivel em 7 dimensoes com colunas binarias): o sinal do threshold NAO e garantido e `threshold_delta_rel` usa `|threshold_train_model|` no denominador
- com `GMM_N_COMPONENTS = 1` o modelo e uma unica gaussiana: $-\log p(x) = \tfrac{1}{2}\,d^2(x) + \text{const}$, com $d^2$ a distancia de Mahalanobis classica (media/covariancia nao robustas) — versao nao robusta do MCD; a nota de multimodalidade so vale para $k > 1$
- matrizes de features em float64 (fit, BIC/AIC, calibracao e score)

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
2. contamination atual de 2,42% (`GMM_CONTAMINATION = 0.0242`).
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
| contamination | 0.0242 | GMM_CONTAMINATION | taxa alvo vigente |
| score_batch_size | 250000 | GMM_SCORE_BATCH_SIZE | memoria/throughput |
| training_rows_cap | 100000 | GMM_TRAINING_ROWS_CAP | custo controlado |
| random_state | 67 (RANDOM_SEED) | GMM_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | GMM_THRESHOLD_STABILITY_ALERT | monitoramento |
| n_jobs (BLAS) | N_JOBS (4; `CONTABIL_N_JOBS`) | N_JOBS | `threadpool_limits` em fit, BIC/AIC e score |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor vigente de GMM_CONTAMINATION.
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
| model_artifacts/gmm_meta.json | JSON | thresholds (`threshold_degree`), convergencia EM, BIC/AIC (`null` se nao finitos), `global_avg`/`global_median`, `training_period`, `score_only_schema_version` e drift |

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

1. Carrega paineis e valida colunas (exige tambem `mont_mi`/`mont_mi_w`).
2. Prepara treino (train + test) e aplica cap estratificado (sem copiar o painel; mesmas linhas amostradas).
3. Treina GMM em float64 e coleta convergencia/BIC/AIC.
4. Calibra threshold no painel_test (diagnostico; painel_test tambem entra no fit).
5. Pontua painel_score em lotes (matriz montada uma vez).
6. Loga drift stats.
7. Filtra atipicos, enriquece com dict_iqr e persiste artefatos/saidas.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x) = -log p(x)
- atipico = 1 quando atipico_degree > threshold_train_model (float64); NaN -> atipico = 0
- threshold pode ser negativo; threshold_delta_rel = |delta| / |threshold_train_model|

### 9.3 Features utilizadas

- mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Sem embeddings.

## 10. Logging e drift

- execution log em 7 etapas (treino) ou 5 etapas prefixadas `score-only` (modo score-only).
- drift log (`stage = "score"` no treino, `"score_only"` no score-only) com threshold_train_model, threshold_test_calibrated, rates, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_gmm.py | 19 | regra de score (threshold negativo, NaN), escala, calibração, batch scoring, matriz float64, delta relativo com abs, convergencia, BIC/AIC, metadados (nota condicional ao k, `null` para diagnosticos nao finitos, `allow_nan=False`), score-only (chaves persistidas, erro sem schema, dispatch de main) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only

Executar `python src/models/_gmm.py --score-only` pontua apenas o painel_score com o artefato ja treinado, sem treinar:

1. Exige `model_artifacts/gmm.joblib`, `model_artifacts/gmm_meta.json`, `model_artifacts/dict_iqr.json` e `input/processed/painel_score.parquet` (ausente -> `FileNotFoundError` com o caminho).
2. O meta precisa ter `score_only_schema_version >= 1`, `global_avg`, `global_median` e `threshold_degree`; artefato antigo -> `RuntimeError` pedindo retreino (`python src/models/_gmm.py`). Nao ha fallback lendo painel_train.
3. O payload e validado contra o painel de score (`feature_names` e `scalar_features` iguais aos do modulo); divergencia -> `ValueError`.
4. Le SOMENTE painel_score; pontua com `threshold_degree` do artefato (nunca recalcula threshold); enriquece com dict_iqr e `global_avg`/`global_median` do meta; filtra `atipico == 1`; grava `output/gmm.csv|.parquet`.
5. Nao altera nada em `model_artifacts/`; escreve `pipeline_log.jsonl` (etapas `score-only k/5 - ...`) e `drift_monitor.jsonl` (`stage = "score_only"`).
6. Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.

Teste de ida e volta: `tests/test_score_only_roundtrip.py -k gmm` (treino -> score-only reproduz a mesma saida sem alterar os artefatos).
