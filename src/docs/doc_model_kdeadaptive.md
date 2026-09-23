# doc_model_kdeadaptive.md

Última versão em: 23/09/2026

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

- score_raw = raridade por KDE (media de -log densidade das linhas do grupo)
- threshold_used = threshold da faixa de tamanho do grupo (grupo com modelo proprio) ou threshold_global (fallback)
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

1. ajusta KDE por grupo (conta, area) quando ha suporte (banda piloto de Scott sobre as dimensoes nao constantes do grupo e bandas locais de Abramson, alpha = KDEADAPTIVE_ALPHA);
2. usa KDE global em fallback para contas novas/raras;
3. normaliza por threshold do proprio contexto:
$$
degree(x)=\frac{score\_raw(x)}{threshold\_used}
$$
Assim, degree > 1 significa exceder o limite de raridade daquele contexto.

Calibracao sem auto-inclusao: no painel de ajuste, cada linha que e kernel da amostra do seu KDE teria densidade inflada pelo proprio kernel (e pelas bandas locais que ela encolhe). Os thresholds usam a densidade leave-one-out dessas linhas: o proprio kernel sai da soma, a normalizacao passa de $n$ para $n-1$ e as densidades piloto (logo as bandas locais $h_j$) dos demais kernels sao refeitas sem a linha (`_loo_log_density`). Linhas do grupo fora da amostra (grupos acima do cap) ja sao pontuadas normalmente. O leave-one-out remove o vies de localizacao, mas nao reproduz a dispersao de um painel novo (o score de um grupo novo carrega o erro de ajuste do KDE do grupo, que nenhuma estatistica do proprio treino observa). Por isso ele e so o fallback da calibracao.

Calibracao de decisao fora da amostra (`threshold_source = "holdout_painel_test"`): KDEs auxiliares ajustados SO no painel_train pontuam o painel_test em unidades (grupo, janela), com janelas consecutivas do tamanho do periodo de score (START_SCORE..END_SCORE; 1 mes hoje), porque o score_raw e uma media sobre as linhas do grupo e sua dispersao depende de quantas linhas entram. threshold = quantil $1-contamination$ do score_raw das unidades com modelo proprio no auxiliar; thresholds_by_size idem por faixa, com cortes pelo n_obs do MODELO FINAL de cada grupo; threshold_global idem com as unidades em fallback (menos de KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS unidades: leave-one-out). Com menos de KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS unidades com modelo, vale o leave-one-out do modelo final (`threshold_source = "loo_in_sample"`), com aviso impresso e registrado no log. O modelo final continua ajustado em train+test.

## 4. Adaptações para o contexto BNDES

1. Treino de KDE por chave (no_conta_5d, area_depto) com mínimo de lancamentos validos (KDEADAPTIVE_MIN_LANCAMENTOS); ate KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT kernels por grupo (amostra estratificada por mes/sinal, deterministica).
2. Fallback para KDE global em contas novas/insuficientes.
3. Threshold duplo: threshold local (por faixa de tamanho) e threshold_global, calibrados fora da amostra no painel_test sob o auxiliar (fallback: leave-one-out do modelo final; ver 3.1).
4. Propagacao de score por grupo para linhas do painel_score.
5. Campos is_new_account (conta no_conta_5d ausente do treino) e is_small_group (grupo presente no treino com menos de KDEADAPTIVE_MIN_LANCAMENTOS linhas validas, pontuado pelo KDE global) no output final. Um par (conta conhecida, area nova) tem ambos False e is_fallback True.
6. Faixas de tamanho (small/medium/large) pelos quantis KDEADAPTIVE_SIZE_BUCKET_Q1/Q2 de n_obs = linhas validas reais do grupo no treino (antes: n_train, limitado pelo cap de 200, o que colapsava os cortes). Se os cortes ainda degenerarem (small_max >= medium_max ou faixa vazia), as faixas sao desativadas (`thresholds_by_size.reason = "degenerate_cuts"`) com aviso impresso e registrado no log, e vale o threshold unico.
7. KDEs auxiliares (`_compute_holdout_calibration`: `_train_kde_models`, mesmos parametros e caps, SO no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses do treino) sao SEMPRE ajustados, porque calibram a decisao (ver 3.1), independentemente de HOLDOUT_DIAGNOSTICS. Com HOLDOUT_DIAGNOSTICS = True, mede tambem, nas unidades (grupo, janela) do painel_test: threshold_train_only (threshold leave-one-out do auxiliar no painel_train), threshold_test_calibrated (quantil 1-contamination das unidades com modelo proprio), anomaly_rate_test (fracao de unidades acima dos thresholds leave-one-out do auxiliar: mostra quanto a calibracao so no treino erraria) e delta/alerta de estabilidade. O auxiliar e descartado antes do ajuste final; o score nao muda com a flag.

## 5. Premissas adotadas

1. Densidade por grupo explica melhor heterogeneidade contabil.
2. contamination = KDEADAPTIVE_CONTAMINATION (4,4% hoje).
3. fallback global preserva cobertura para contas novas.
4. Calibracao (experimento da auditoria, mesmo processo gerador em treino, teste e painel novo; contamination 0,044): com auto-inclusao a taxa num painel novo era 100%; so com leave-one-out, 17-40%; com o threshold do painel_test em unidades (grupo, mes), na proporcao real (21 meses de treino, 3 de teste, score de 1 mes) a taxa fica em 0,043. O vies que resta e conservador e cresce com a fracao de dados que o painel_test acrescenta ao modelo final (auxiliar ajustado em n linhas, final em n + m, com densidades um pouco maiores): 0,023 quando o teste acrescenta ~40% de linhas e 0,012 quando o painel_test tem o mesmo volume do treino. A calibracao supoe que o score cubra o periodo START_SCORE..END_SCORE configurado no treino.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.044 | KDEADAPTIVE_CONTAMINATION | quantil alvo de thresholds |
| min_lancamentos | 30 | KDEADAPTIVE_MIN_LANCAMENTOS | critério mínimo por conta |
| train_cap_per_account | 200 | KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT | custo por grupo |
| global_train_cap | 10000 | KDEADAPTIVE_GLOBAL_TRAIN_CAP | custo do fallback |
| alpha | 0.5 | KDEADAPTIVE_ALPHA | ajuste da banda |
| h_clip_min / h_clip_max | 0.1 / 10.0 | KDEADAPTIVE_H_CLIP_MIN / MAX | estabilidade de bandwidth |
| h_global_min | 1e-3 | KDEADAPTIVE_H_GLOBAL_MIN | piso de banda global |
| scale_epsilon | 1e-12 | KDEADAPTIVE_SCALE_EPSILON | robustez numerica |
| score_chunk_size | 2048 | KDEADAPTIVE_SCORE_CHUNK_SIZE | controle de memoria |
| random_state | RANDOM_SEED | KDEADAPTIVE_RANDOM_STATE | reproducibilidade |
| size_bucket_q1 / q2 / min_groups | 1/3 / 2/3 / 20 | KDEADAPTIVE_SIZE_BUCKET_Q1 / Q2 / MIN_GROUPS | cortes de n_obs das faixas; faixa com menos grupos usa o threshold unico |
| parallel_batch_groups | 64 | KDEADAPTIVE_PARALLEL_BATCH_GROUPS | grupos por lote enviado a cada worker do joblib |
| threshold_stability_alert | 0.10 | KDEADAPTIVE_THRESHOLD_STABILITY_ALERT | alerta: abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | mede o leave-one-out do auxiliar no painel_test (um calculo extra); False = diagnosticos None. O auxiliar e ajustado sempre (calibracao) |
| janela de calibracao | 1 mes | START_SCORE / END_SCORE | tamanho das janelas do painel_test = meses do periodo de score |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | tamanho do painel_test (ultimos meses do treino) usado no diagnostico |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor atual de KDEADAPTIVE_CONTAMINATION.
2. Avaliar em src/analyze_contamination.py.
3. Persistir ajuste em src/set_contamination.py.
4. Reexecutar src/models/_kdeadaptive.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z, log1p_var_median_3m, dias_ultimo, sin_data, cos_data, no_conta_5d, area_depto, mont_mi | Treino por grupo do modelo final (train+test); diagnostico fora da amostra (auxiliar so no painel_train, avaliado no painel_test) |
| painel_score.parquet | mesmas + campos base | Inferencia |

`mont_mi_z = (mont_mi - media_w) / desvio_w` e o valor BRUTO na regua do winsorizado do painel_train, a mesma coluna nos tres paineis (sem fallback para `mont_mi_wz`): o modelo ve as caudas naturais no treino e contamination fica calibrada na escala do score. `mont_mi` (bruto) define o sinal do enriquecimento e o fallback global de avg/median (mesma base do dict_iqr). Coluna ausente gera `KeyError` claro, impresso em stderr e registrado como evento JSON no log de execucao.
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
| output/kdeadaptive.parquet | Parquet snappy | Registros atipicos com degree e flags de conta nova / grupo pequeno |
| output/kdeadaptive.csv | CSV BRL | Saída operacional (`;`, data dd/mm/aaaa, numeros em BRL, no mesmo formato dos demais modelos) |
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
| atipico_degree | float | Score normalizado | >1 indica acima do threshold usado |
| is_new_account | bool | Conta nova | True = no_conta_5d ausente do treino (KDE global) |
| is_small_group | bool | Historico curto | True = grupo do treino com menos de KDEADAPTIVE_MIN_LANCAMENTOS linhas validas (KDE global) |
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
3. Calibracao fora da amostra: treina os KDEs auxiliares so no painel_train e pontua as unidades (grupo, janela) do painel_test (`_compute_holdout_calibration`); com HOLDOUT_DIAGNOSTICS, calcula tambem os thresholds leave-one-out do auxiliar e o diagnostico. Os auxiliares sao descartados antes do treino final.
4. Treina KDE por grupo e KDE global em train+test (`_train_kde_models`; cada kde_entry guarda n_train = kernels e n_obs = linhas validas reais; global_kde guarda `train_groups_n_obs` de todos os grupos do treino).
5. Calcula os thresholds leave-one-out do modelo final (`_compute_decision_thresholds`: densidade leave-one-out nas linhas que sao kernels; a amostragem deterministica e reconstruida e conferida contra os kernels persistidos; painel diferente do ajuste -> ValueError) e os thresholds de decisao do painel_test (`_holdout_decision_thresholds`), com o leave-one-out como fallback (aviso).
6. Pontua grupos do painel_score (score_raw, atipico_degree, atipico).
7. Propaga score de grupo para linhas, enriquece com dict_iqr e filtra atipicos.
8. Persiste modelo/meta/saídas.

### 9.2 Sinal e threshold

- atipico_degree = score_raw / threshold_used
- threshold_used = threshold_global quando is_fallback=True, senao o threshold da faixa de n_obs do grupo (threshold quando as faixas estao desativadas)
- atipico = 1 quando atipico_degree > 1.0

### 9.3 Features utilizadas

- KDE_FEATURE_COLUMNS: mont_mi_z, log1p_var_median_3m, dias_ultimo, sin_data, cos_data.
- Sem embeddings IK.

## 10. Logging e drift

- execution log em 9 etapas, incluindo contagens de grupos (score_groups, score_groups_with_model, score_groups_fallback, score_groups_new_account, score_groups_small_history, score_groups_small, score_groups_no_valid_rows, atipico_groups) e o motivo das faixas (`size_thresholds_reason`).
- drift log com threshold, threshold_global, threshold_source, threshold_global_source, threshold_loo, thresholds_by_size, size_bucket_cuts, holdout_diagnostics_enabled, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_rel, threshold_stability_warning, n_test, score_rows, anomaly_rows e as contagens de grupos acima (campos de diagnostico None quando desativados).
- meta: bloco `holdout_diagnostics = {enabled, method, holdout_months, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, granularity}` (n_test em unidades (grupo, janela)); `threshold_source` e `threshold_global_source` ("holdout_painel_test" ou "loo_in_sample"); `threshold_calibration = {calibration_unit, window_months, n_windows, holdout_groups_with_model, holdout_groups_fallback, min_groups, threshold_loo, threshold_global_loo, rule}`, `size_buckets_basis`, `group_flags` e `amount_feature` documentam as regras; as chaves top-level antigas (`threshold_test_calibrated`, `threshold_delta_abs`, `threshold_delta_rel`, `threshold_stability_warning`) repetem os valores do bloco (None quando desativado).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_kdeadaptive.py | 52 | estabilidade numerica, fallback de conta nova, regra atipico_degree>1, integridade do merge, metadados obrigatorios, equivalencia com a implementacao anterior, leave-one-out (igual ao reajuste sem o ponto; experimento da auditoria: mediana do treino = do painel novo e taxa << 100%), painel diferente do ajuste rejeitado, faixas por n_obs e cortes degenerados com aviso, Scott sem dimensoes constantes, is_new_account/is_small_group, contrato mont_mi_z sem fallback, CSV BRL, score-only (schema >= 2) calibracao no painel_test (experimento da auditoria na proporcao real: taxa no painel novo ~ contamination, contra > 20% so com leave-one-out; poucas unidades -> leave-one-out com aviso; faixas pelo n_obs do modelo final; janelas do tamanho do score) e diagnostico (auxiliar so com o painel_train e ajustado mesmo com a flag False; score identico com a flag True/False) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_kdeadaptive.py --score-only` carrega `model_artifacts/kdeadaptive.joblib` + `kdeadaptive_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/kdeadaptive.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 2` no meta, com `global_avg`, `global_median` e o threshold persistidos; kde_entry com n_obs e global_kde com train_groups_n_obs). Artefato antigo (v1: thresholds com auto-inclusao, faixas por n_train) gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k kdeadaptive` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models kdeadaptive,... [--score-only]` (ver README, passo 16).
