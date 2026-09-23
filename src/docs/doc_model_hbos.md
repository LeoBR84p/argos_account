# doc_model_hbos.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_hbos.py
- **Tipo:** Detector de anomalia por histograma univariado (HBOS)
- **Posicao no ensemble:** votante 7 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/10 ate fim da etapa 10/10) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Detectar outliers por baixa densidade marginal em features escalares selecionadas, com alta eficiencia computacional.

## 3. Fundamentação teórica

HBOS constroi histogramas por feature e combina scores de raridade marginal. No pipeline, a saída usa decision_function e threshold do modelo.

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_degree (threshold do modelo final)

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.hbos.HBOS. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.hbos.HBOS>. Acesso em: 15 mar. 2026.
- GOLDSTEIN, Markus; DENGEL, Andreas. Histogram-based Outlier Score (HBOS): A fast unsupervised anomaly detection algorithm. 2012.

### 3.1 Intuição e Modelo Matemático (Didático)

HBOS aproxima densidade total assumindo independencia entre features. Ele transforma cada variavel em um histograma e interpreta bins pouco povoados como raros.

Para cada feature $j$, estima-se uma densidade por bin $\hat{f}_j(x_j)$. O score de anomalia combina os termos marginais, tipicamente em escala logaritmica:
$$
score(x)\propto -\sum_j \log\big(\hat{f}_j(x_j)+\epsilon\big)
$$
Logo, quanto menor a densidade marginal observada, maior o score final.

Intuição: e um modelo simples e muito rápido. Funciona bem quando a raridade de cada variavel, isoladamente, ja explica parte relevante da anomalia.

## 4. Adaptações para o contexto BNDES

1. Usa 4 features escalares dedicadas ao HBOS (sem embeddings).
2. Exclui sin_data/cos_data/e_primeiro por racional documentado no código.
3. Controle de bins efetivos e warning de faixa fora de [HBOS_MIN_BINS, HBOS_MAX_BINS].
4. Enriquecimento final com avg/median via dict_iqr.
5. Contrato de montante: a feature e `mont_mi_z = (mont_mi bruto - media) / desvio` da regua (winsorizado do painel_train), a MESMA coluna no treino e no score (sem fallback para `mont_mi_wz`); o modelo ve as caudas naturais no treino e `contamination` fica calibrada na escala do score. `mont_mi` bruto define `sign` (NaN sem sinal) e as referencias avg/median.
6. Diagnosticos fora da amostra: HBOS auxiliar ajustado so no painel_train e avaliado no painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses), com threshold_delta e anomaly_rate_test (secao 9.4).

## 5. Premissas adotadas

1. Distribuições marginais das 4 features retidas carregam sinal de anomalia.
2. contamination vigente = `HBOS_CONTAMINATION` (config.py; atualizado por set_contamination.py).
3. score por histograma e robusto para alto volume.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0032 | HBOS_CONTAMINATION | taxa alvo (calibrada por analyze/set_contamination) |
| training_rows_cap | 1000000 | HBOS_TRAINING_ROWS_CAP | custo controlado |
| score_batch_size | 250000 | HBOS_SCORE_BATCH_SIZE | memoria/throughput |
| zero_variance_epsilon | 1e-12 | HBOS_ZERO_VARIANCE_EPSILON | estabilidade |
| min_bins/max_bins | 5 / 100 | HBOS_MIN_BINS, HBOS_MAX_BINS | controle de granularidade |
| random_state | 67 | HBOS_RANDOM_STATE (= RANDOM_SEED) | reproducibilidade da amostragem |
| threshold_stability_alert | 0.10 | HBOS_THRESHOLD_STABILITY_ALERT | alerta de estabilidade do threshold fora da amostra |

### 6.1 Fluxo de calibração de contamination na rodada

1. Execução com o valor vigente de `HBOS_CONTAMINATION`.
2. Análise via src/analyze_contamination.py.
3. Ajuste via src/set_contamination.py.
4. Reexecucao de src/models/_hbos.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi (bruto), mont_mi_z, log1p_var_median_3m, dias_ultimo, tipo_doc_hot | Treino |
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
| output/hbos.parquet | Parquet snappy | Registros atipicos com degree |
| output/hbos.csv | CSV BRL | Saída operacional |
| model_artifacts/hbos.joblib | joblib lz4 | Modelo + bins + features ativas |
| model_artifacts/hbos_meta.json | JSON | Parametros, `threshold_degree`, bloco `holdout_diagnostics` (deltas e anomaly_rate_test fora da amostra), bins, `amount_contract`, `feature_fill_values` e `score_only_schema_version = 2` (sem contagens do score: secao 13) |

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
| atipico_degree | float32 | Score HBOS | Maior = mais anomalo |
| avg | float | Media referência | Contexto |
| median | float | Mediana referência | Contexto robusto |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_hbos
- **Campo de grau:** atipico_degree_hbos
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas (inclui `mont_mi` e `mont_mi_z`).
2. Prepara base e cap de treino.
3. Monta matriz de 4 features e remove variância zero.
4. Treina HBOS (`n_bins="auto"`).
5. Diagnosticos fora da amostra (se `HOLDOUT_DIAGNOSTICS`): ajusta HBOS auxiliar so no painel_train e calcula threshold_train_only, threshold_test_calibrated e anomaly_rate_test no painel_test (secao 9.4).
6. Pontua painel_score em lotes.
7. Loga drift + estatísticas de bins.
8. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_degree
- threshold_degree pode ser negativo (escala do HBOS no PyOD).

### 9.3 Features utilizadas

- mont_mi_z, log1p_var_median_3m, dias_ultimo, tipo_doc_hot (NaN/inf -> `feature_fill_values` do meta: 0.0, ou -1.0 em dias_ultimo).
- Sem embeddings.
- Exclusoes intencionais: sin_data, cos_data, e_primeiro.

### 9.4 Diagnosticos fora da amostra (HOLDOUT_DIAGNOSTICS)

- O modelo final continua ajustado em painel_train + painel_test e o threshold de decisao (`threshold_degree`) e o do modelo final: o score (`atipico`, `atipico_degree`) e identico com a flag ligada ou desligada.
- Com `HOLDOUT_DIAGNOSTICS = True` (config.py), um HBOS auxiliar e ajustado SO no painel_train, com os mesmos parametros, cap e preparo do modelo final (`_prepare_reference_keys`, `_downsample_training_frame`, `_prepare_scalar_matrix`, `_select_active_features`, `_fit_hbos`). O painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses do periodo de treino) e pontuado pelo auxiliar, que depois e descartado (nao e persistido).
- Bloco `holdout_diagnostics` do meta (unico lugar desses valores; as antigas copias top-level e em `parameters` foram removidas):
  - `threshold_train_only`: threshold do auxiliar (ajustado so no painel_train);
  - `threshold_test_calibrated`: quantil (1 - contamination) dos graus do painel_test pelo auxiliar;
  - `anomaly_rate_test`: fracao do painel_test com grau > `threshold_train_only` (NaN nunca conta). E fora da amostra: comparar com `contamination`; valor bem acima indica deriva temporal ou threshold otimista;
  - `threshold_delta_abs` = |threshold_train_only - threshold_test_calibrated|, `threshold_delta_rel` = delta_abs / |threshold_train_only| (0 quando o denominador e 0) e `threshold_stability_warning` = delta_rel > 0,10 (`HBOS_THRESHOLD_STABILITY_ALERT`, config.py; gravado em `stability_alert`);
  - `enabled`, `method`, `holdout_months`, `contamination`, `n_test`.
- Com `HOLDOUT_DIAGNOSTICS = False`: nenhum ajuste extra; os campos de diagnostico ficam `null` no meta e no drift log (`enabled = false`) e o log de execucao registra "diagnosticos desativados".
- Custo: um ajuste extra do modelo por treino (no maximo `training_rows_cap` linhas do painel_train).

## 10. Logging e drift

- execution log em 7 etapas (treino) e 5 etapas prefixadas `score-only` (score, na execucao padrao e no modo score-only).
- drift log so no score (`stage = "score_only"`) com threshold_degree, contamination, score_rows, anomaly_rows e contagem de features ativas/excluidas. Os diagnosticos fora da amostra (threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_abs/rel, threshold_stability_warning) ficam no bloco `holdout_diagnostics` do meta e no execution log do treino.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_hbos.py | 26 | matriz 4 features (mont_mi_z obrigatorio, sem fallback), constante de estabilidade do config, clipping, bins, fallback, score em lote, diagnosticos fora da amostra (quantil/taxa do painel_test, deltas, auxiliar ajustado so no painel_train, flag desligada sem ajuste extra, score identico com a flag ligada ou desligada), metadados obrigatorios e score-only; treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_hbos.py --score-only` carrega `model_artifacts/hbos.joblib` + `hbos_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/hbos.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 2` no meta, com `global_avg`, `global_median` e o threshold persistidos). Artefato antigo gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k hbos` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models hbos,... [--score-only]` (ver README, passo 16).

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_hbos.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/hbos.joblib` + `hbos_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/hbos.*`. E mutuamente exclusivo com `--score-only`.
- A execucao padrao e `train_pipeline()` (so treino, 7 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: `score_rows`, `anomaly_rows`, `drift_stats_all`/`drift_stats_anomalies` e `input_files.score` sairam do meta e ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models hbos --train-only` (nao exige painel_score).
- Teste: `tests/test_score_only_roundtrip.py -k hbos` (`test_train_only_without_score_panel_then_score_only`: `--train-only` com o painel_score removido e depois `--score-only` reproduz o output da execucao padrao).
