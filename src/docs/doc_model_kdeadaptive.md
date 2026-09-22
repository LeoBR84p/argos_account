# doc_model_kdeadaptive.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_kdeadaptive.py
- **Tipo:** Detector de anomalia por densidade kernel adaptativa por grupo
- **Posicao no ensemble:** votante 12 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 16 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Modelar densidade por grupos de conta/area com fallback global para contas novas, preservando detecao em comportamento heterogeneo.

## 3. Fundamentação teórica

O modelo ajusta KDE por grupo quando ha dados suficientes e usa KDE global para fallback. O score final por grupo e normalizado pelo threshold correspondente.

No pipeline:

- score_raw = raridade por KDE
- threshold_used = threshold (grupo conhecido) ou threshold_global (fallback)
- atipico_degree = score_raw / threshold_used
- atipico = 1 quando atipico_degree > 1.0

**Referências (ABNT):**

- SCIKIT-LEARN DEVELOPERS. sklearn.neighbors.KernelDensity. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html>. Acesso em: 15 mar. 2026.
- SILVERMAN, B. W. Density Estimation for Statistics and Data Analysis. London: Chapman and Hall, 1986.

### 3.1 Intuição e Modelo Matemático (Didático)

KDE estima densidade de forma nao parametrica: cada ponto de treino contribui com um "kernel" suave em torno de si. Regioes com poucos vizinhos acumulam baixa densidade e tendem a anomalia.

Estimador classico:
$$
\hat{f}(x)=\frac{1}{nh^d}\sum_{i=1}^{n}K\left(\frac{x-x_i}{h}\right)
$$
onde $h$ e a largura de banda (bandwidth), $d$ a dimensao e $K$ o kernel.

No modelo adaptativo do projeto:

1. ajusta KDE por grupo (conta, area) quando ha suporte;
2. usa KDE global em fallback para contas novas/raras;
3. normaliza por threshold do proprio contexto:
$$
degree(x)=\frac{score\_raw(x)}{threshold\_used}
$$
Assim, degree > 1 significa exceder o limite de raridade daquele contexto.

## 4. Adaptações para o contexto BNDES

1. Treino de KDE por chave (no_conta_5d, area_depto) com mínimo de lancamentos.
2. Fallback para KDE global em contas novas/insuficientes.
3. Threshold duplo: threshold local e threshold_global.
4. Propagacao de score por grupo para linhas do painel_score.
5. Campo adicional is_new_account no output final.
6. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): KDEs auxiliares (`_train_kde_models`, mesmos parametros e caps) sao ajustados SO no painel_train (painel_test = ultimos TEST_HOLDOUT_MONTHS meses do treino), com seus proprios thresholds (mesma regra do modelo final). Os grupos (no_conta_5d, area_depto) do painel_test sao pontuados por `_build_score_groups` (a mesma funcao do score) com os KDEs e thresholds auxiliares: threshold_train_only (threshold dos grupos com modelo proprio do auxiliar), threshold_test_calibrated (quantil 1-contamination de score_raw dos grupos do painel_test com modelo proprio; todos, se nao houver), anomaly_rate_test (fracao de grupos do painel_test com atipico_degree > 1 pelos thresholds do auxiliar, comparavel com contamination) e delta/alerta de estabilidade. O auxiliar e descartado; o modelo final continua ajustado em train+test e os thresholds de decisao sao os do modelo final (o score nao muda com a flag).

## 5. Premissas adotadas

1. Densidade por grupo explica melhor heterogeneidade contabil.
2. contamination inicial de 0,25%.
3. fallback global preserva cobertura para contas novas.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0025 | KDEADAPTIVE_CONTAMINATION | quantil alvo de thresholds |
| min_lancamentos | 30 | KDEADAPTIVE_MIN_LANCAMENTOS | critério mínimo por conta |
| train_cap_per_account | 200 | KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT | custo por grupo |
| global_train_cap | 10000 | KDEADAPTIVE_GLOBAL_TRAIN_CAP | custo do fallback |
| alpha | 0.5 | KDEADAPTIVE_ALPHA | ajuste da banda |
| h_clip_min / h_clip_max | 0.1 / 10.0 | KDEADAPTIVE_H_CLIP_MIN / MAX | estabilidade de bandwidth |
| h_global_min | 1e-3 | KDEADAPTIVE_H_GLOBAL_MIN | piso de banda global |
| scale_epsilon | 1e-12 | KDEADAPTIVE_SCALE_EPSILON | robustez numerica |
| score_chunk_size | 2048 | KDEADAPTIVE_SCORE_CHUNK_SIZE | controle de memoria |
| random_state | 89 | KDEADAPTIVE_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | KDEADAPTIVE_THRESHOLD_STABILITY_ALERT | alerta: abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | ajusta os KDEs auxiliares so no painel_train (um treino extra); False = diagnosticos None |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | tamanho do painel_test (ultimos meses do treino) usado no diagnostico |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com 0,25%.
2. Avaliar em src/analyze_contamination.py.
3. Persistir ajuste em src/set_contamination.py.
4. Reexecutar src/models/_kdeadaptive.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z/mont_mi_wz, log1p_var_median_3m, dias_ultimo, sin_data, cos_data, no_conta_5d, area_depto | Treino por grupo do modelo final (train+test); diagnostico fora da amostra (auxiliar so no painel_train, avaliado no painel_test) |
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
| output/kdeadaptive.parquet | Parquet snappy | Registros atipicos com degree e flag de conta nova |
| output/kdeadaptive.csv | CSV BRL | Saída operacional |
| model_artifacts/kdeadaptive.joblib | joblib lz4 | Modelos KDE por grupo + global |
| model_artifacts/kdeadaptive_meta.json | JSON | thresholds, contagens de grupos, fallback e drift |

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
| atipico_degree | float32 | Score normalizado | >1 indica acima do threshold usado |
| is_new_account | bool/int8 | Flag de fallback | 1/True = conta nova (uso de KDE global) |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_kdeadaptive
- **Campo de grau:** atipico_degree_kdeadaptive
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas.
2. Prepara chaves e base de treino combinada.
3. Diagnostico fora da amostra: com HOLDOUT_DIAGNOSTICS, treina os KDEs auxiliares so no painel_train, calcula seus thresholds (`_compute_decision_thresholds`) e pontua os grupos do painel_test; os auxiliares sao descartados antes do treino final. Com False, loga "diagnosticos desativados" e nao treina nada extra.
4. Treina KDE por grupo e KDE global em train+test.
5. Calcula threshold, threshold_global e thresholds por faixa de n_train por quantil de contamination (`_compute_decision_thresholds`).
6. Pontua grupos do painel_score (score_raw, atipico_degree, atipico).
7. Propaga score de grupo para linhas, enriquece com dict_iqr e filtra atipicos.
8. Persiste modelo/meta/saídas.

### 9.2 Sinal e threshold

- atipico_degree = score_raw / threshold_used
- threshold_used = threshold_global quando is_fallback=True, senao threshold
- atipico = 1 quando atipico_degree > 1.0

### 9.3 Features utilizadas

- KDE_FEATURE_COLUMNS: mont_mi_z/mont_mi_wz, log1p_var_median_3m, dias_ultimo, sin_data, cos_data.
- Sem embeddings IK.

## 10. Logging e drift

- execution log em 9 etapas, incluindo contagens de grupos e fallback.
- drift log com threshold, threshold_global, holdout_diagnostics_enabled, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_rel, threshold_stability_warning, n_test, score_rows, anomaly_rows, score_groups e score_groups_fallback (campos de diagnostico None quando desativados).
- meta: bloco `holdout_diagnostics = {enabled, method, holdout_months, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, granularity}` (n_test em grupos); as chaves top-level antigas (`threshold_test_calibrated`, `threshold_delta_abs`, `threshold_delta_rel`, `threshold_stability_warning`) repetem os valores do bloco (None quando desativado).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_kdeadaptive.py | 36 | estabilidade numerica, fallback de conta nova, regra atipico_degree>1, integridade do merge, metadados obrigatorios, equivalencia com a implementacao anterior e diagnostico fora da amostra (KDEs auxiliares treinados so com as linhas do painel_train e finais com train+test; flag False sem treino extra e `holdout_diagnostics.enabled = false`; score identico com a flag True/False) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_kdeadaptive.py --score-only` carrega `model_artifacts/kdeadaptive.joblib` + `kdeadaptive_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/kdeadaptive.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 1` no meta, com `global_avg`, `global_median` e o threshold persistidos). Artefato antigo gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k kdeadaptive` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models kdeadaptive,... [--score-only]` (ver README, passo 16).
