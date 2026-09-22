# doc_model_benfordregression.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_benfordregression.py
- **Tipo:** Detector de anomalia por Benford adaptativo via regressao supervisionada por grupos
- **Posicao no ensemble:** votante 10 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/10 ate fim da etapa 10/10) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Estimular um baseline Benford contextualizado por conta/area e sazonalidade, reduzindo falsos positivos de uma Benford universal unica.

## 3. Fundamentação teórica

O modelo aprende frequencias esperadas de digitos por grupo usando regressao multivariada. O desvio observado vs previsto e medido por MAD (1o e 2o digitos), normalizado por thresholds calibrados no treino.

No pipeline:

- mad_1d = mean(abs(freq_real_1d - freq_pred_1d))
- mad_2d = mean(abs(freq_real_2d - freq_pred_2d))
- mad_1d_norm = mad_1d / threshold_1d
- mad_2d_norm = mad_2d / threshold_2d
- atipico_degree = max(mad_1d_norm, mad_2d_norm)
- atipico = 1 quando atipico_degree > 1.0

**Referências (ABNT):**

- BENFORD, F. The Law of Anomalous Numbers. Proceedings of the American Philosophical Society, v. 78, n. 4, p. 551-572, 1938.
- NIGRINI, M. J. Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection. Hoboken: Wiley, 2012.
- SCIKIT-LEARN DEVELOPERS. sklearn.linear_model.Ridge; sklearn.ensemble.RandomForestRegressor. Disponivel em: <https://scikit-learn.org/>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

A Lei de Benford diz que digitos iniciais nao sao uniformes em muitos processos naturais/economicos. O modelo adaptativo aprende a distribuição esperada por contexto, em vez de usar uma curva unica para tudo.

Para cada grupo, temos frequencias reais $f^{real}_{1d}$ e $f^{real}_{2d}$ e frequencias previstas $f^{pred}_{1d},f^{pred}_{2d}$. O desvio e medido por MAD:
$$
MAD_{1d}=\frac{1}{9}\sum_{i=1}^{9}|f^{real}_{1d,i}-f^{pred}_{1d,i}|,
\qquad
MAD_{2d}=\frac{1}{10}\sum_{j=0}^{9}|f^{real}_{2d,j}-f^{pred}_{2d,j}|
$$
Depois normaliza por thresholds calibrados:
$$
degree=\max\left(\frac{MAD_{1d}}{T_{1d}},\frac{MAD_{2d}}{T_{2d}}\right)
$$
Se $degree>1$, o grupo excede o comportamento esperado.

Intuição: o modelo separa "desvio estrutural" (mudanca real de padrão) de "desvio explicavel pelo contexto" (sazonalidade, perfil de conta/area).

## 4. Adaptações para o contexto BNDES

1. Treino por grupos conta/area com agregação mensal e mínimo de lancamentos.
2. Duplo alvo (1d e 2d) para capturar padroes distintos de desvio.
3. Selecao Ridge vs Random Forest fora da amostra: ambos sao ajustados SO no dataset do painel_train (encoders de area_depto e historico de periodos tambem so do painel_train) e comparados por R2 no dataset do painel_test (ultimos TEST_HOLDOUT_MONTHS meses do treino); o tipo escolhido (R2 >= 0; empate favorece RF; R2 < 0 nos dois -> fallback_mean) e REAJUSTADO no dataset de train+test (modelo final, com encoders/historico de train+test). Sem grupos no painel_train ou no painel_test nao ha evidencia fora da amostra: fallback_mean com R2 = -1. A selecao independe de HOLDOUT_DIAGNOSTICS.
4. Fallback hierarquico (conta+area -> conta_1d -> global) para cobertura total.
5. Flag explicita is_new_account no output final.
6. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): usa os proprios modelos da selecao (tipo escolhido, ajustado so no painel_train; nenhum ajuste extra) para medir, por teste (1d, 2d), threshold_train_only (quantil 1-contamination do MAD de residuos no painel_train) e threshold_test_calibrated (idem no painel_test), anomaly_rate_test (fracao de grupos do painel_test com mean(mad_1d / threshold_train_only_1d, mad_2d / threshold_train_only_2d) > 1, a mesma regra de decisao do score) e delta/alerta de estabilidade. Com fallback_mean, as frequencias de fallback do diagnostico vem so do painel_train. Os thresholds de decisao continuam os residuos do modelo final em train+test (o score nao muda com a flag).

## 5. Premissas adotadas

1. Desvios Benford sao mais informativos quando condicionados ao contexto do grupo.
2. contamination inicial de 0,25% na calibração de thresholds.
3. score por grupo e propagado para todos os lancamentos do grupo.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0025 | BENFORDREGRESSION_CONTAMINATION | taxa alvo inicial |
| min_lancamentos | 30 | BENFORDREGRESSION_MIN_LANCAMENTOS | estabilidade de frequência |
| ridge_alpha | 1.0 | BENFORDREGRESSION_RIDGE_ALPHA | baseline linear regularizado |
| rf_n_estimators | 200 | BENFORDREGRESSION_RF_N_ESTIMATORS | robustez RF |
| rf_max_depth | 8 | BENFORDREGRESSION_RF_MAX_DEPTH | controle de complexidade |
| rf_min_samples_leaf | 5 | BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF | robustez em grupos pequenos |
| random_state | 83 | BENFORDREGRESSION_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT | alerta se abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) passar do limite em 1d ou 2d |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | calcula os residuos dos modelos da selecao no painel_train/painel_test; False = diagnosticos None (a selecao fora da amostra continua) |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | tamanho do painel_test (ultimos meses do treino) usado na selecao e no diagnostico |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com 0,25%.
2. Avaliar em src/analyze_contamination.py.
3. Aplicar em src/set_contamination.py.
4. Reexecutar src/models/_benfordregression.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | id, emp, no_doc, tipo_doc, no_conta_5d, area_depto, data_lancto, mont_mi/mont_mi_w, mont_mi_z/mont_mi_wz, tipo_doc_hot | modelo final (train+test); selecao Ridge vs RF e diagnostico fora da amostra (ajuste so no painel_train, avaliacao no painel_test) |
| painel_score.parquet | mesmas + chaves para merge por grupo | inferencia |
| dict_iqr.json | avg/median por grupo/fallback | enriquecimento de saída |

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
| output/benfordregression.parquet | Parquet snappy | lancamentos atipicos com score final |
| output/benfordregression.csv | CSV BRL | saída operacional |
| model_artifacts/benfordregression.joblib | joblib lz4 | modelos 1d/2d, encoders, fallback_dict e thresholds |
| model_artifacts/benfordregression_meta.json | JSON | métricas de treino/teste/score, estabilidade e drift |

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
| atipico | int8 | Flag final | 1 = anomalo |
| atipico_degree | float32 | Grau final | max(mad_1d_norm, mad_2d_norm) |
| is_new_account | bool | Conta nova no score | True = nao observada no treino para previsão do grupo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_benfordregression
- **Campo de grau:** atipico_degree_benfordregression
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida schema.
2. Prepara chaves e padroniza colunas monetarias.
3. Constroi o dataset de regressao do modelo final (train+test, encoders e historico de train+test) e os datasets da selecao (painel_train e painel_test, encoders e historico so do painel_train).
4. Seleciona Ridge vs RF fora da amostra para 1d e 2d (`_train_and_select`: ajuste no painel_train, R2 no painel_test) e reajusta o tipo escolhido em train+test (`_fit_regressor`); thresholds de decisao = quantil 1-contamination do MAD de residuos do modelo final em train+test.
5. Diagnostico fora da amostra com os modelos da selecao (HOLDOUT_DIAGNOSTICS); com False, loga "diagnosticos desativados".
6. Calcula score por grupo no painel_score e propaga para linhas.
7. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = mean(mad_1d / threshold_1d, mad_2d / threshold_2d) (media, como em `_score_groups` e `score_combination` no meta)
- atipico = 1 quando atipico_degree > 1.0

### 9.3 Features utilizadas

- log_n_lancamentos
- pct_tipo_doc_auto
- media_mont_mi_z
- sin_mes
- cos_mes
- no_conta_1d_enc
- area_depto_enc
- n_periodos_historico

## 10. Logging e drift

- execution log em 10 etapas com grupos de treino/teste/score e estabilidade de threshold.
- drift log com threshold_1d/2d, holdout_diagnostics_enabled, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_rel, threshold_stability_warning, n_test, score_rows, anomaly_rows, score_groups e score_groups_fallback (campos de diagnostico None quando desativados).
- meta: `r2_1d_ridge_holdout`, `r2_1d_rf_holdout`, `r2_2d_ridge_holdout`, `r2_2d_rf_holdout` (as chaves antigas `r2_*` repetem os mesmos valores), `model_selection`, `selection_train_groups`, `test_groups` (grupos do painel_test da selecao) e o bloco `holdout_diagnostics = {enabled, method, holdout_months, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, granularity}` com thresholds e deltas por teste (`{"1d": ..., "2d": ...}`); as chaves top-level antigas (`threshold_test_calibrated_1d/2d`, `threshold_delta_abs_1d/2d`, `threshold_delta_rel_1d/2d`, `threshold_stability_warning`) repetem os valores do bloco (None quando desativado).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_benfordregression.py | 28 | vetores universais, fallback, regra de atipico, integridade de merge, metadados obrigatorios, selecao fora da amostra (Ridge e RF ajustados so com o dataset do painel_train, tipo escolhido reajustado em train+test), diagnostico (flag False sem ajuste extra e `holdout_diagnostics.enabled = false`; score identico com a flag True/False) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_benfordregression.py --score-only` carrega `model_artifacts/benfordregression.joblib` + `benfordregression_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/benfordregression.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 1` no meta, com `global_avg`, `global_median` e o threshold persistidos). Artefato antigo gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k benfordregression` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models benfordregression,... [--score-only]` (ver README, passo 16).
