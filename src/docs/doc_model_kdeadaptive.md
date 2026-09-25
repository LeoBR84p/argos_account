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

O modelo ajusta KDE por grupo quando ha dados suficientes e usa KDE global para fallback. A unidade de decisao e (grupo, mes-calendario de data_lancto): o score de cada unidade e normalizado pelo threshold correspondente e cada linha recebe o grau da sua unidade.

No pipeline:

- score_raw = raridade por KDE (media de -log densidade das linhas da unidade (no_conta_5d, area_depto, mes), sob o KDE do grupo)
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

Unidade de decisao fixa (`calibration_unit = "grupo_mes"`): (no_conta_5d, area_depto, mes-calendario de data_lancto), a mesma na calibracao e no score. O score_raw e uma media sobre as linhas da unidade e sua dispersao depende de quantas linhas entram; por isso calibracao e score precisam da mesma unidade. Antes, a unidade de calibracao era uma janela do tamanho do periodo de score (START_SCORE..END_SCORE lido no TREINO) e o score era o painel inteiro por grupo: mudar o periodo de score exigia retreino. Agora o ajuste e os thresholds nao leem START_SCORE/END_SCORE nem usam o painel_score (o modo treino+score so o pontua depois, com a mesma funcao do score-only): pontuar 6 meses de uma vez e o mesmo que concatenar 6 scores mensais (mesmas linhas, mesmos graus; `TestKdeadaptiveMonthUnit`), porque a densidade de cada linha so depende do KDE do treino e o grau de uma unidade so das suas linhas.

Linhas sem data (NaT em data_lancto; o features.py hoje rejeita NaT, entao e defensivo): formam a unidade (grupo, `sem_data`). No score sao pontuadas e decididas com os mesmos thresholds, nunca descartadas; o log (execution e drift do score) conta `score_units_no_date`/`score_rows_no_date` e um aviso e impresso e registrado. Na calibracao (painel_test e leave-one-out) essas unidades sao pontuadas mas ficam fora dos quantis, porque nao sao um mes-calendario (`units_no_date_excluded`). No ajuste dos KDEs continuam como kernels (estrato de mes "unknown").

Calibracao de decisao fora da amostra (`threshold_source = "holdout_painel_test"`): KDEs auxiliares ajustados SO no painel_train pontuam as unidades (grupo, mes) do painel_test. threshold = quantil $1-contamination$ do score_raw das unidades com modelo proprio no auxiliar; thresholds_by_size idem por faixa, com cortes pelo n_obs do MODELO FINAL de cada grupo; threshold_global idem com as unidades em fallback (menos de KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS unidades: leave-one-out). Com menos de KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS unidades com modelo, vale o leave-one-out do modelo final (`threshold_source = "loo_in_sample"`), com aviso impresso e registrado no log; o leave-one-out tambem usa as unidades (grupo, mes) de train+test. O modelo final continua ajustado em train+test.

## 4. Adaptações para o contexto BNDES

1. Treino de KDE por chave (no_conta_5d, area_depto) com mínimo de lancamentos validos (KDEADAPTIVE_MIN_LANCAMENTOS); ate KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT kernels por grupo (amostra estratificada por mes/sinal, deterministica).
2. Fallback para KDE global em contas novas/insuficientes.
3. Threshold duplo: threshold local (por faixa de tamanho) e threshold_global, calibrados fora da amostra no painel_test sob o auxiliar (fallback: leave-one-out do modelo final; ver 3.1).
4. Propagacao do score por unidade (grupo, mes-calendario) para as linhas do painel_score: cada linha recebe o atipico_degree da unidade do seu mes (`_merge_group_scores`, chave `mes_lancto` = "AAAA-MM" de data_lancto ou `sem_data`). `score_rows_atipico_degree(score_df, payload)` expoe a mesma propagacao por linha para consumidores externos.
5. Campos is_new_account (conta no_conta_5d ausente do treino) e is_small_group (grupo presente no treino com menos de KDEADAPTIVE_MIN_LANCAMENTOS linhas validas, pontuado pelo KDE global) no output final. Um par (conta conhecida, area nova) tem ambos False e is_fallback True.
6. Faixas de tamanho (small/medium/large) pelos quantis KDEADAPTIVE_SIZE_BUCKET_Q1/Q2 de n_obs = linhas validas reais do grupo no treino (antes: n_train, limitado pelo cap de 200, o que colapsava os cortes). Se os cortes ainda degenerarem (small_max >= medium_max ou faixa vazia), as faixas sao desativadas (`thresholds_by_size.reason = "degenerate_cuts"`) com aviso impresso e registrado no log, e vale o threshold unico.
7. KDEs auxiliares (`_compute_holdout_calibration`: `_train_kde_models`, mesmos parametros e caps, SO no painel_train; painel_test = ultimos TEST_HOLDOUT_MONTHS meses do treino) sao SEMPRE ajustados, porque calibram a decisao (ver 3.1), independentemente de HOLDOUT_DIAGNOSTICS. Com HOLDOUT_DIAGNOSTICS = True, mede tambem, nas unidades (grupo, mes) do painel_test: threshold_train_only (threshold leave-one-out do auxiliar no painel_train), threshold_test_calibrated (quantil 1-contamination das unidades com modelo proprio), anomaly_rate_test (fracao de unidades acima dos thresholds leave-one-out do auxiliar: mostra quanto a calibracao so no treino erraria) e delta/alerta de estabilidade. O auxiliar e descartado antes do ajuste final; o score nao muda com a flag.

## 5. Premissas adotadas

1. Densidade por grupo explica melhor heterogeneidade contabil.
2. contamination = KDEADAPTIVE_CONTAMINATION (4,4% hoje).
3. fallback global preserva cobertura para contas novas.
4. Calibracao (experimento da auditoria, mesmo processo gerador em treino, teste e painel novo; contamination 0,044): com auto-inclusao a taxa num painel novo era 100%; so com leave-one-out em grupos inteiros, 17-40%; com o threshold do painel_test em unidades (grupo, mes), na proporcao real (21 meses de treino, 3 de teste) a taxa fica perto de contamination (teste `test_decision_threshold_from_painel_test_tracks_contamination_out_of_sample`, |taxa - 0,044| < 0,025). O leave-one-out na unidade (grupo, mes) fica um pouco acima (~0,06 no mesmo experimento). O vies que resta e conservador e cresce com a fracao de dados que o painel_test acrescenta ao modelo final (auxiliar ajustado em n linhas, final em n + m, com densidades um pouco maiores).
5. Prova da unidade fixa (2026-09-23; 300 grupos, 1,5-15 linhas/mes, 5 sementes; mesmo processo em treino, teste e painel novo): taxa de unidades sinalizadas em painel novo de 1 mes / de 6 meses = 0,043 / 0,051 com sin/cos sem sazonalidade; 0,057 / 0,058 com sin/cos sazonais e cobertura sazonal balanceada no auxiliar. A taxa nao depende de quantos meses sao pontuados juntos. No cenario sazonal com o split real (painel_train de 21 meses: out-dez aparece 1x no auxiliar e 2x no modelo final), a taxa cai para ~0,022 (1 e 6 meses): o painel_test (out-dez) fica mais raro sob o auxiliar do que os meses do score sob o modelo final, e o threshold sobe. Esse vies e da cobertura sazonal do holdout, nao da unidade.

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
| unidade de decisao/calibracao | (grupo, mes-calendario) | fixa no codigo (`CALIBRATION_UNIT = "grupo_mes"`) | independe de START_SCORE/END_SCORE: o treino nao le o periodo de score |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | tamanho do painel_test (ultimos meses do treino) usado no diagnostico |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor atual de KDEADAPTIVE_CONTAMINATION.
2. Avaliar em src/analyze_contamination.py.
3. Persistir ajuste em src/set_contamination.py.
4. `python src/models/_kdeadaptive.py --recalibrate`: recalcula todos os thresholds do artefato com o novo valor, sem retreino (secao 14); depois `--score-only`.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z, log1p_var_median_3m, dias_ultimo, sin_data, cos_data, no_conta_5d, area_depto, mont_mi | Treino por grupo do modelo final (train+test); diagnostico fora da amostra (auxiliar so no painel_train, avaliado no painel_test) |
| painel_score.parquet | mesmas + campos base | Inferencia (so no score; o ajuste e os thresholds nao dependem dele) |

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
| model_artifacts/kdeadaptive_meta.json | JSON | thresholds, calibracao e fallback do treino (sem contagens do score: secao 13) |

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
| atipico_degree | float | Score normalizado da unidade (grupo, mes) da linha | >1 indica acima do threshold usado; linhas do mesmo grupo e mes tem o mesmo grau |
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
3. Calibracao fora da amostra: treina os KDEs auxiliares so no painel_train e pontua as unidades (grupo, mes) do painel_test (`_compute_holdout_calibration`); com HOLDOUT_DIAGNOSTICS, calcula tambem os thresholds leave-one-out do auxiliar e o diagnostico. Os auxiliares sao descartados antes do treino final.
4. Treina KDE por grupo e KDE global em train+test (`_train_kde_models`; cada kde_entry guarda n_train = kernels e n_obs = linhas validas reais; global_kde guarda `train_groups_n_obs` de todos os grupos do treino).
5. Calcula os thresholds leave-one-out do modelo final (`_compute_decision_thresholds`: densidade leave-one-out nas linhas que sao kernels; a amostragem deterministica e reconstruida e conferida contra os kernels persistidos; painel diferente do ajuste -> ValueError) e os thresholds de decisao do painel_test (`_holdout_decision_thresholds`), com o leave-one-out como fallback (aviso).
6. Pontua as unidades (grupo, mes) do painel_score (score_raw, atipico_degree, atipico): densidade de cada linha uma vez por grupo, media por unidade.
7. Propaga o score da unidade para as suas linhas, enriquece com dict_iqr e filtra atipicos.
8. Persiste modelo/meta/saídas.

### 9.2 Sinal e threshold

- atipico_degree = score_raw / threshold_used
- threshold_used = threshold_global quando is_fallback=True, senao o threshold da faixa de n_obs do grupo (threshold quando as faixas estao desativadas); a decisao e por unidade (grupo, mes)
- atipico = 1 quando atipico_degree > 1.0

### 9.3 Features utilizadas

- KDE_FEATURE_COLUMNS: mont_mi_z, log1p_var_median_3m, dias_ultimo, sin_data, cos_data.
- Sem embeddings IK.

## 10. Logging e drift

- execution log em 7 etapas (treino) e 5 etapas prefixadas `score-only` (score, na execucao padrao e no modo score-only); o score registra as contagens (score_groups, score_groups_with_model, score_groups_fallback, score_groups_new_account, score_groups_small_history, score_groups_small, score_groups_no_valid_rows, atipico_groups, que contam UNIDADES (grupo, mes); score_accounts_areas = pares (conta, area) distintos; score_units_no_date e score_rows_no_date) e o motivo das faixas (`size_thresholds_reason`).
- drift log so no score (`stage = "score_only"`) com threshold, threshold_global, thresholds_by_size, size_bucket_cuts, score_rows, score_rows_after_merge, anomaly_rows, anomaly_groups e as contagens de grupos acima. threshold_source/threshold_global_source/threshold_loo e os diagnosticos fora da amostra ficam no meta (bloco abaixo) e no execution log do treino.
- meta: bloco `holdout_diagnostics = {enabled, method, holdout_months, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, granularity}` (n_test em unidades (grupo, mes)); `threshold_source` e `threshold_global_source` ("holdout_painel_test" ou "loo_in_sample"); `calibration_unit = "grupo_mes"` (top-level e em `threshold_calibration = {calibration_unit, calibration_unit_keys, n_months, units_no_date_excluded, holdout_groups_with_model, holdout_groups_fallback, min_groups, threshold_loo, threshold_global_loo, rule}`; `holdout_groups_*` contam unidades), `scoring_granularity = "por_conta_depto_mes"`, `score_unit`, `no_date_policy`, `size_buckets_basis`, `group_flags` e `amount_feature` documentam as regras; as chaves top-level antigas (`threshold_test_calibrated`, `threshold_delta_abs`, `threshold_delta_rel`, `threshold_stability_warning`) repetem os valores do bloco (None quando desativado).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_kdeadaptive.py | 63 | estabilidade numerica, fallback de conta nova, regra atipico_degree>1, integridade do merge, metadados obrigatorios, equivalencia com a implementacao anterior, leave-one-out (igual ao reajuste sem o ponto; experimento da auditoria: mediana do treino = do painel novo e taxa << 100%), painel diferente do ajuste rejeitado, faixas por n_obs e cortes degenerados com aviso, Scott sem dimensoes constantes, is_new_account/is_small_group, contrato mont_mi_z sem fallback, CSV BRL, score-only (schema >= 3; versoes 1 e 2 rejeitadas), calibracao no painel_test (experimento da auditoria na proporcao real: taxa no painel novo ~ contamination, acima dela so com leave-one-out; poucas unidades -> leave-one-out com aviso; faixas pelo n_obs do modelo final; treino sem START_SCORE/END_SCORE; unidades sem data fora dos quantis), unidade (grupo, mes) (6 meses de uma vez = concatenacao de 6 scores mensais, linha a linha e por unidade; paralelo = sequencial; cada linha com o grau da unidade do seu mes; linhas sem data em unidade propria, nao descartadas, com aviso) e diagnostico (auxiliar so com o painel_train e ajustado mesmo com a flag False; score identico com a flag True/False); treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main); recalibracao sem retreino (`--recalibrate`: limites exatos, igual ao treino do zero, sem paineis, sem `recalibration` -> erro, no-op) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_kdeadaptive.py --score-only` carrega `model_artifacts/kdeadaptive.joblib` + `kdeadaptive_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/kdeadaptive.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 3` no meta, com `global_avg`, `global_median` e o threshold persistidos; kde_entry com n_obs e global_kde com train_groups_n_obs; thresholds calibrados na unidade (grupo, mes)). Artefato antigo gera `RuntimeError` pedindo retreino (v1: thresholds com auto-inclusao, faixas por n_train; v2: thresholds calibrados em janelas do periodo de score e score por grupo no painel inteiro).
- O score-only pontua por (grupo, mes) como o treino+score: o `painel_score` pode cobrir qualquer numero de meses sem retreino (pontuar N meses de uma vez = concatenar N scores mensais).
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k kdeadaptive` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models kdeadaptive,... [--score-only]` (ver README, passo 16).

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_kdeadaptive.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/kdeadaptive.joblib` + `kdeadaptive_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/kdeadaptive.*`. E mutuamente exclusivo com `--score-only`.
- A execucao padrao e `train_pipeline()` (so treino, 7 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: contagens `score_groups*`/`score_units_no_date`/`score_rows_no_date`, `score_rows`, `score_rows_after_merge`, `anomaly_rows`, `anomaly_groups`, `drift_stats_all`/`drift_stats_anomalies` e `input_files.score` sairam do meta e ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models kdeadaptive --train-only` (nao exige painel_score).
- Teste: `tests/test_score_only_roundtrip.py -k kdeadaptive` (`test_train_only_without_score_panel_then_score_only`: `--train-only` com o painel_score removido e depois `--score-only` reproduz o output da execucao padrao).

## 14. Recalibracao de contamination sem retreino (`--recalibrate`)

A contamination nao entra no ajuste dos KDEs: so define os quantis dos thresholds sobre os score_raw por unidade (grupo, mes). `python src/models/_kdeadaptive.py --recalibrate` (mutuamente exclusivo com `--train-only`/`--score-only`; `main(recalibrate=True)`) recalcula TODOS os limites (threshold, thresholds_by_size, threshold_global, fallback leave-one-out e a escolha de threshold_source/threshold_global_source) sem ler paineis nem pontuar:

- **Payload (`kdeadaptive.joblib`)**: `contamination`, `recalibration_schema_version = 1` e `recalibration` com:
  - `reference.holdout_score_raw` (float64): unidades datadas do painel_test sob o auxiliar; `holdout_is_fallback` (bool) e `holdout_final_n_obs` (int64, n_obs do MODELO FINAL do grupo, base das faixas);
  - `reference.loo_score_raw` (float64): unidades datadas de train+test no modelo final com densidade leave-one-out; `loo_is_fallback`, `loo_n_obs` (fallback `loo_in_sample`);
  - `n_months`, `units_no_date_excluded` (campos de `threshold_calibration`);
  - `holdout` (diagnostico, None com HOLDOUT_DIAGNOSTICS=False): `aux_loo_score_raw`/`aux_loo_is_fallback`/`aux_loo_n_obs` (leave-one-out do auxiliar no painel_train) e `test_aux_n_obs` (n_obs do auxiliar nas unidades do painel_test);
  - `degree_orientation = "maior = mais atipico"` (score_raw) e `rule`.
  Tamanho: ~(8 + 1 + 8) bytes por unidade (grupo x mes) em cada conjunto, isto e, dezenas/centenas de KB para dezenas de milhares de unidades. O meta registra `recalibration_schema_version`, `recalibration_rule` e `contamination`.
- **Regra**: `_thresholds_from_recalibration` (a mesma funcao usada no treino; reproduz os thresholds exatamente) calcula os thresholds leave-one-out (`_decision_thresholds_from_arrays`) e aplica `_holdout_decision_thresholds` (>= KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS unidades com modelo no painel_test: holdout_painel_test, senao loo_in_sample; threshold_global idem com as unidades em fallback). O bloco `holdout_diagnostics` e recalculado por `_holdout_block_from_arrays` (a mesma do treino).
- **Gravacao**: le KDEADAPTIVE_CONTAMINATION do config; igual a do artefato -> no-op com mensagem (exit 0). Senao atualiza no payload `threshold`, `threshold_global`, `thresholds_by_size`, `threshold_degree`, `contamination`; no meta as mesmas chaves + `threshold_source`, `threshold_global_source`, `threshold_calibration`, `holdout_diagnostics` (e chaves de compatibilidade), `parameters.contamination`, `recalibrated_at` e `recalibration_history` (`{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo, threshold_global_novo, threshold_source}`); gravacao atomica (temporario + `os.replace`), avisos de loo_in_sample/faixas degeneradas, evento JSON no pipeline_log e print curto.
- **Artefato sem `recalibration`** (ou outro schema): `RuntimeError` pedindo retreino.
- Testes: `tests/test_kdeadaptive.py::TestKdeadaptiveRecalibrate` (mesma contamination reproduz threshold/threshold_global/faixas/threshold_source/holdout; fallback loo_in_sample; outra contamination == treino do zero, inclusive output do score-only e decisao por unidade; sem paineis; sem `recalibration` -> RuntimeError; no-op).
