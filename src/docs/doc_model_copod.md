# doc_model_copod.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_copod.py
- **Tipo:** Detector de anomalia por copula empirica (COPOD)
- **Posicao no ensemble:** votante 8 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Detectar combinacoes raras no espaco escalar usando dependencia entre marginais via abordagem de copula do COPOD.

## 3. Fundamentação teórica

COPOD usa estimativas empiricas de cauda com agregação por dependencia entre variaveis. No projeto:

- atipico_degree = decision_function(x)
- threshold_train_model = model.threshold_
- atipico = 1 quando atipico_degree > threshold_train_model

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.copod.COPOD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.copod.COPOD>. Acesso em: 15 mar. 2026.
- LI, Zheng; ZHAO, Yue et al. COPOD: Copula-Based Outlier Detection.

### 3.1 Intuição e Modelo Matemático (Didático)

COPOD parte da ideia de copula: separar comportamento marginal de cada feature e a dependencia entre elas. Em vez de assumir forma gaussiana conjunta, usa caudas empiricas e agrega evidencias de extremidade multivariada.

Para cada feature, calcula-se probabilidade de cauda com CDF empirica. Um ponto e suspeito quando varias marginais indicam simultaneamente evento raro. De forma intuitiva:
$$
score(x)\uparrow \ \text{quando}\ \text{caudas marginais conjuntas ficam mais extremas}
$$

Como o score depende da ECDF do conjunto processado, a avaliacao em batches pode alterar a referência estatística. Por isso, no projeto, o scoring e feito em full-batch para manter consistencia.

## 4. Adaptações para o contexto BNDES

1. Uso de 7 features escalares (sem embeddings).
2. Inclusao explicita de sin_data/cos_data/e_primeiro por racional de dependencia no código.
3. Scoring full-batch para manter consistencia do decision_function.
4. Diagnosticos fora da amostra: COPOD auxiliar ajustado so no painel_train e avaliado no painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses), com threshold_delta e anomaly_rate_test (secao 9.4).

## 5. Premissas adotadas

1. Dependencia entre features melhora detecao de combinacoes raras.
2. contamination inicial de 0,25%.
3. Full-batch e obrigatório para coerencia de score.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0025 | COPOD_CONTAMINATION | taxa alvo inicial |
| n_jobs | -1 | COPOD_N_JOBS | paralelismo |
| training_rows_cap | 1000000 | COPOD_TRAINING_ROWS_CAP | custo controlado |
| zero_variance_epsilon | 1e-12 | COPOD_ZERO_VARIANCE_EPSILON | estabilidade |
| random_state | 79 | COPOD_RANDOM_STATE | reproducibilidade |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com 0,25%.
2. Avaliar em src/analyze_contamination.py.
3. Persistir em src/set_contamination.py.
4. Reexecutar src/models/_copod.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m | Treino |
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
| output/copod.parquet | Parquet snappy | Registros atipicos com degree |
| output/copod.csv | CSV BRL | Saída operacional |
| model_artifacts/copod.joblib | joblib lz4 | Modelo + features ativas |
| model_artifacts/copod_meta.json | JSON | Thresholds, bloco `holdout_diagnostics` (deltas e anomaly_rate_test fora da amostra), n_jobs efetivo e drift |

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
| atipico_degree | float32 | Score COPOD | Maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_copod
- **Campo de grau:** atipico_degree_copod
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas.
2. Prepara treino e aplica cap.
3. Monta matriz escalar e remove variância zero.
4. Treina COPOD e calcula threshold_train_model.
5. Diagnosticos fora da amostra (se `HOLDOUT_DIAGNOSTICS`): ajusta COPOD auxiliar so no painel_train e calcula threshold_train_only, threshold_test_calibrated e anomaly_rate_test no painel_test (secao 9.4).
6. Pontua score full-batch (sem batch slicing).
7. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model
- threshold_delta_rel monitora a estabilidade entre o threshold do auxiliar (so painel_train) e o quantil dos graus do painel_test (fora da amostra); nao altera o threshold de decisao.

### 9.3 Features utilizadas

- 7 escalares: mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Sem embeddings.

### 9.4 Diagnosticos fora da amostra (HOLDOUT_DIAGNOSTICS)

- O modelo final continua ajustado em painel_train + painel_test e o threshold de decisao (`threshold_degree` = `threshold_train_model`) e o do modelo final: o score (`atipico`, `atipico_degree`) e identico com a flag ligada ou desligada.
- Com `HOLDOUT_DIAGNOSTICS = True` (config.py), um COPOD auxiliar e ajustado SO no painel_train, com os mesmos parametros, cap e preparo do modelo final (`_prepare_reference_keys`, `_downsample_training_frame`, `_prepare_scalar_matrix`, `_select_active_features`, `_fit_copod`). O painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses do periodo de treino) e pontuado pelo auxiliar, que depois e descartado (nao e persistido).
- Bloco `holdout_diagnostics` do meta (as chaves top-level antigas `threshold_test_calibrated`, `threshold_delta_abs`, `threshold_delta_rel`, `threshold_stability_warning` continuam presentes com os mesmos valores):
  - `threshold_train_only`: threshold do auxiliar (ajustado so no painel_train);
  - `threshold_test_calibrated`: quantil (1 - contamination) dos graus do painel_test pelo auxiliar;
  - `anomaly_rate_test`: fracao do painel_test com grau > `threshold_train_only` (NaN nunca conta). E fora da amostra: comparar com `contamination`; valor bem acima indica deriva temporal ou threshold otimista;
  - `threshold_delta_abs` = |threshold_train_only - threshold_test_calibrated|, `threshold_delta_rel` = delta_abs / |threshold_train_only| (0 quando o denominador e 0) e `threshold_stability_warning` = delta_rel > 0,10 (`COPOD_THRESHOLD_STABILITY_ALERT`, constante do modulo);
  - `enabled`, `method`, `holdout_months`, `contamination`, `n_test`.
- Com `HOLDOUT_DIAGNOSTICS = False`: nenhum ajuste extra; os campos de diagnostico ficam `null` no meta e no drift log (`enabled = false`) e o log de execucao registra "diagnosticos desativados".
- Custo: um ajuste extra do modelo por treino (no maximo `training_rows_cap` linhas do painel_train).

## 10. Logging e drift

- execution log em 9 etapas.
- drift log com threshold_train_model, holdout_diagnostics_enabled, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_abs/rel, threshold_stability_warning (null quando `HOLDOUT_DIAGNOSTICS = False`), contamination, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_copod.py | 20 | features, exclusao de variancia zero, score em lotes, diagnosticos fora da amostra (quantil/taxa do painel_test, deltas com abs no denominador, auxiliar ajustado so no painel_train, flag desligada sem ajuste extra, score identico com a flag ligada ou desligada), metadados de threshold e score-only |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_copod.py --score-only` carrega `model_artifacts/copod.joblib` + `copod_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/copod.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 1` no meta, com `global_avg`, `global_median` e o threshold persistidos). Artefato antigo gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k copod` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models copod,... [--score-only]` (ver README, passo 16).
