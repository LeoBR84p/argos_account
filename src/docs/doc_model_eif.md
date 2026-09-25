# doc_model_eif.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_eif.py (pipeline) + src/models/_eif_core.py (classes EIFTree/ExtendedIsolationForest, picklaveis fora de __main__)
- **Tipo:** Detector de anomalia por isolamento com hiperplanos aleatorios (EIF)
- **Posicao no ensemble:** votante 3 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 35 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/8 ate fim da etapa 8/8, antes da separacao treino/score; hoje o treino tem 7 etapas e o score 6) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM, sem CUDA, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar registros raros no espaco de features com uma variante do Isolation Forest que utiliza hiperplanos de orientacao aleatoria, aumentando sensibilidade a estruturas nao alinhadas aos eixos.

## 3. Fundamentação teórica

O EIF calcula profundidades de isolamento em arvores formadas por cortes em hiperplanos aleatorios. A implementacao usa media de path length por amostra, converte para anomaly score e depois para decision function.

O que esta implementado (variante do EIF de Hariri, Kind e Brunner, 2019, nao uma reproducao fiel do artigo): em cada no sorteia-se um vetor normal gaussiano normalizado e um intercepto uniforme em $[\min, \max]$ da projecao dos pontos do no; folhas em $n \le 1$ ou na profundidade maxima. O comprimento de caminho usa a correcao $c(n)$ de Liu, Ting e Zhou (2008): $c(n)=0$ para $n \le 1$, $c(2)=1$ e $c(n)=2H(n-1)-2(n-1)/n$ para $n>2$ (a versao anterior usava a formula geral tambem em $n=2$, o que inflava o grau de pontos isolados em folhas de 2 pontos).

No código:

1. decision_function retorna valor negativo do anomaly score.
2. atipico_degree = -decision_function.
3. classificação usa comparação com threshold_degree.

### 3.1 Intuição e Modelo Matemático (Didático)

O EIF generaliza o iForest: em vez de cortes alinhados aos eixos (ex.: "x_j < t"), usa hiperplanos aleatorios. Isso melhora a deteccao quando os dados estao inclinados/rotacionados no espaco.

Um corte pode ser descrito por vetor normal $w$ e limiar $b$:
$$
w^\top x \le b
$$
Cada arvore repete cortes aleatorios ate isolar pontos ou atingir profundidade maxima. A anomalia vem do caminho medio curto, similar ao iForest:
$$
    ext{mais anomalo} \Longleftrightarrow \bar{h}(x)\ \text{menor}
$$
No pipeline, padroniza-se o sinal para o ensemble por negacao da decision function:
$$
degree(x)=-decision\_function(x)
$$

Intuição: se um ponto esta "fora da nuvem" em direcoes obliquas, hiperplanos aleatorios tendem a separa-lo rapidamente, mesmo quando cortes por eixo demorariam mais.

## 4. Adaptações para o contexto BNDES

1. Implementacao propria em Python/NumPy (classes ExtendedIsolationForest + EIFTree em src/models/_eif_core.py, importadas e re-exportadas por _eif.py para que o joblib serialize `models._eif_core.*`, nao `__main__.*`), sem dependencia de pacote externo EIF. Artefatos antigos (classes em `__main__`) continuam carregaveis via registro dos simbolos em `__main__`.
2. Uso de embeddings IK para conta e area combinados com 7 features escalares; o sha256 de dict_account_ik.json e dict_unit_ik.json e gravado no artefato e conferido no score-only. A classe ExtendedIsolationForest nao recebe contamination (o threshold e calculado em _eif.py).
3. Montante: mont_mi_z = (mont_mi bruto - media) / desvio da regua do painel_train, mesma coluna no treino e no score (sem fallback para mont_mi_wz). O modelo ve as caudas naturais do montante no treino e a contamination fica calibrada na mesma escala do score.
4. Padronizacao: StandardScaler nas 7 escalares, ajustado nas linhas de ajuste do modelo (train+test apos o cap; coluna constante fica com escala 1) e persistido no artefato (`feature_scaler`, `scaled_feature_names`). O EIF corta por hiperplanos obliquos (normal gaussiana sobre todas as dimensoes): sem padronizacao a projecao e dominada pela feature de maior amplitude (dias_ultimo, em dias). Embeddings IK nao sao padronizados. Excecao: `mont_mi_z` fica FORA da reescala (passthrough): ja chega padronizado pela regua robusta do painel_train (media/desvio do winsorizado, src/features.py), e o desvio bruto dele, inflado pela cauda contabil (|z| em milhares), comprimiria os desvios moderados do montante. Apos o `fit`, a coluna de `mont_mi_z` do scaler e forcada a identidade (`mean_ = 0`, `scale_ = 1`, `var_ = 1`), inclusive no scaler proprio do auxiliar do holdout; o contrato do payload (scaler com as 7 colunas em `scaled_feature_names`) nao muda, entao analyze_contamination aplica o mesmo transform e reproduz os graus do modulo. O meta registra `feature_scaling.passthrough_features = ["mont_mi_z"]` e `passthrough_note`.
5. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): um EIF auxiliar, com os mesmos parametros, cap e preparo (`_fit_eif`), e ajustado SO no painel_train (painel_test = ultimos TEST_HOLDOUT_MONTHS meses do treino). Com ele: threshold_train_only (threshold do auxiliar), threshold_test_calibrated (quantil dos graus do painel_test pelo auxiliar), anomaly_rate_test (fracao do painel_test com grau > threshold_train_only, comparavel com contamination) e delta/alerta de estabilidade. Thresholds na escala de atipico_degree (= -decision_function). O auxiliar (com scaler proprio, ajustado so no painel_train) e descartado; o modelo final continua ajustado em train+test e a decisao usa threshold_degree do modelo final (o score nao muda com a flag). painel_train vazio: diagnostico pulado com aviso (`skipped_reason`), sem abortar o treino.
6. Enriquecimento de saída com medias/medianas de referência via dict_iqr (chaves em mont_mi bruto: mont_mi nulo -> sign nulo, conta nula -> sem match).

## 5. Premissas adotadas

1. Train/test refletem comportamento normal suficiente para ajuste e calibração.
2. O contamination vigente e EIF_CONTAMINATION = 0.015 (1,5%), recalibrado por elbow.
3. Tokenizacao OOV/AUTO para embeddings representa categorias novas/ausentes sem quebrar inferencia.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_estimators | 200 | EIF_N_ESTIMATORS | Estabilidade estatística do ensemble |
| max_samples | 256 | EIF_MAX_SAMPLES | Custo/robustez por arvore |
| max_depth | 8 | EIF_MAX_DEPTH | Controle de granularidade de isolamento |
| contamination | 0.015 | EIF_CONTAMINATION | Taxa alvo de anomalias (recalibrada por analyze_contamination/set_contamination) |
| score_batch_size | 250000 | EIF_SCORE_BATCH_SIZE | Tamanho do lote no score, no threshold de treino e na calibração |
| training_rows_cap | 1000000 | EIF_TRAINING_ROWS_CAP | Cap de treino |
| random_state | 67 | EIF_RANDOM_STATE (= RANDOM_SEED) | Reproducibilidade |
| n_jobs | 4 | EIF_N_JOBS (= N_JOBS, de CONTABIL_N_JOBS) | Threads na soma de caminhos por arvore no decision_function; fit sob threadpool_limits(1) |
| threshold_stability_alert | 0.10 | EIF_THRESHOLD_STABILITY_ALERT | Alerta de estabilidade: abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | Ajusta o EIF auxiliar so no painel_train (um ajuste extra); False = diagnosticos None |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | Tamanho do painel_test (ultimos meses do treino) usado no diagnostico |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z (+ mont_mi bruto para sign/estatisticas), tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m, no_conta_5d, area_depto | Treino do modelo final (train+test); diagnostico fora da amostra (auxiliar so no painel_train, avaliado no painel_test) |
| painel_score.parquet | mesmas features + campos base | Inferencia |
| dict_account_ik.json / dict_unit_ik.json | category_to_vector | Embeddings IK |
| dict_iqr.json | avg/median por grupo/fallback | Contexto de referência |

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
| output/eif.parquet | Parquet snappy | Registros atipicos com degree e referências |
| output/eif.csv | CSV BRL | Versão operacional para análise humana |
| model_artifacts/eif.joblib | joblib lz4 | Modelo + feature_scaler (StandardScaler das 7 escalares; identidade em mont_mi_z) + scaled_feature_names + contamination + sha256 dos dicionarios IK + metadados de features/embeddings + threshold_degree, global_avg/global_median, score_only_schema_version |
| model_artifacts/eif_meta.json | JSON | Parametros, feature_scaling, thresholds, holdout_diagnostics e notas técnicas (nada derivado do painel_score: sem score_rows/anomaly_rows/drift_stats_*) |

**Padroes de serializacao aplicados:**

- Parquet: compressão snappy.
- joblib: compressão lz4.
- CSV: codificacao utf-8, separador ;, data dd/mm/aaaa e números no padrão brasileiro.

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador do lancamento | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data do lancamento | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag binaria | 1 = anomalo pelo threshold |
| atipico_degree | float32 | Grau de anomalia | Maior = mais anomalo |
| avg | float | Media de referência | Contextualizacao |
| median | float | Mediana de referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_eif
- **Campo de grau:** atipico_degree_eif
- **Direção:** maior valor de atipico_degree indica maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline de execução

Treino (`train_pipeline`, 7 etapas; nao le o painel_score nem grava saidas):

1. Carrega paineis train/test (painel_score e dict_iqr nao sao exigidos).
2. Valida colunas obrigatorias (mont_mi_z e mont_mi; erro em stderr + evento JSON no log).
3. Carrega dicionarios IK (sha256 do arquivo lido).
4. Prepara treino com downsample estratificado (período|no_conta_1d) quando necessario, sem copiar o painel (mesma amostra da versão anterior).
5. Diagnostico fora da amostra: com HOLDOUT_DIAGNOSTICS, ajusta o EIF auxiliar so no painel_train, calcula seu threshold (mesmo quantil), pontua o painel_test em lotes e mede threshold_test_calibrated, anomaly_rate_test e delta relativo; o auxiliar e descartado antes do ajuste final. Com False, loga "diagnosticos desativados" e nao ajusta nada extra. painel_train vazio: pulado com aviso.
6. Ajusta o StandardScaler das 7 escalares nas linhas de ajuste (mont_mi_z forcado a identidade), monta a matriz padronizada e treina o EIF final em train+test (fit sob threadpool_limits(1)) e calcula threshold por quantil de contamination nos scores de treino, obtidos em lotes de EIF_SCORE_BATCH_SIZE.
7. Persistência de artefatos.

Score (`score_pipeline`, 6 etapas, secao 12): monta a matriz do score uma vez, pontua em lotes (soma de caminhos paralela por arvore, n_jobs threads) e gera atipico_degree; a comparação com o threshold_degree do artefato e feita em float64 antes do cast para float32; filtro de atipicos, enriquecimento (dict_iqr + global_avg/global_median) e gravacao das saidas.

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Executar inicialmente com o contamination vigente em config.py (hoje 0.015).
2. Rodar src/analyze_contamination.py para avaliar elbow.
3. Rodar src/set_contamination.py para persistir novo valor.
4. `python src/models/_eif.py --recalibrate`: recalcula o threshold do artefato com a contamination recalibrada, sem retreino (secao 13); depois `--score-only`.

### 9.2 Matemática e threshold

- decision_function do modelo retorna sinal inverso do anomaly score.
- atipico_degree = -decision_function(x).
- threshold_decision no treino: quantil de q = EIF_CONTAMINATION.
- threshold_degree = -threshold_decision.
- regra final: atipico = 1 quando atipico_degree > threshold_degree.
- anomaly score por amostra: $s(x)=2^{-\bar{h}(x)/c(\psi)}$ com $\psi$ = max_samples resolvido e $c(\cdot)$ definido na seção 3; decision_function = $-s(x)$.

### 9.3 Features utilizadas (detalhamento)

| Feature | Tipo | Origem no painel | Transformacao no modelo | Fill value |
| --- | --- | --- | --- | --- |
| mont_mi_z | float | features.py (montante bruto padronizado pela regua do painel_train; train, test e score) | float32, clip FEATURE_ABS_CLIP; passthrough (identidade no StandardScaler) | 0.0 |
| tipo_doc_hot | int/float | features.py | float32, StandardScaler | 0.0 |
| sin_data | float | features.py | float32, StandardScaler | 0.0 |
| cos_data | float | features.py | float32, StandardScaler | 0.0 |
| dias_ultimo | float | features.py | float32, StandardScaler | -1.0 |
| e_primeiro | int/float | features.py | float32, StandardScaler | 0.0 |
| log1p_var_median_3m | float | features.py (NaN sem historico na janela) | float32, StandardScaler | 0.0 |
| no_conta_5d_emb_* | float[] | dict_account_ik.json | lookup vetorial por categoria (sem padronizacao) | vetor OOV |
| area_depto_emb_* | float[] | dict_unit_ik.json | lookup vetorial por categoria (sem padronizacao) | vetor AUTO/OOV |

Notas operacionais:

1. A matriz final concatena 7 features escalares padronizadas + embedding de no_conta_5d + embedding de area_depto.
2. O preenchimento e aplicado antes da padronizacao; a saída de _prepare_model_matrix aplica np.nan_to_num e clip absoluto por FEATURE_ABS_CLIP antes do score. `scalar_fill_values` e `feature_scaling` (media/escala por feature) ficam no meta.

### 9.4 Uso do dicionario de embeddings IK

1. O modelo carrega dois dicionarios:
    1. DICT_ACCOUNT_IK_PATH (campo no_conta_5d)
    2. DICT_UNIT_IK_PATH (campo area_depto)
2. Estrutura esperada: category_to_vector com dimensao constante para todos os tokens.
3. Tokens obrigatorios:
    1. OOV_TOKEN deve existir.
    2. AUTO_TOKEN e criado a partir de OOV_TOKEN quando ausente.
4. Regras de fallback:
    1. categoria desconhecida -> vetor de OOV_TOKEN.
    2. area_depto nulo/vazio -> normalização para AUTO_TOKEN.
5. Validacoes implementadas:
    1. erro se dimensao de vetor for inconsistente.
    2. erro se category_to_vector nao existir.

### 9.5 Sinal do score

- **Direção:** MAIOR = mais anomalo.
- **Escala:** positiva na saída do pipeline (por negacao da decision_function).

### 9.6 Threshold

- **Treino:** quantil dos scores de treino com contamination.
- **Diagnostico fora da amostra:** threshold_train_only (auxiliar so no painel_train) vs threshold_test_calibrated (graus do painel_test pelo auxiliar); anomaly_rate_test = fracao do painel_test com grau > threshold_train_only.
- **Alerta:** threshold_delta_rel = abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) > EIF_THRESHOLD_STABILITY_ALERT.
- **Decisao:** sempre threshold_degree do modelo final (train+test); o diagnostico nao altera o score.

### 9.9 Rodada 6: dicionarios IK do diagnostico, score deduplicado, persistencia atomica

1. Diagnostico fora da amostra (contrato C1): o EIF auxiliar (ajustado so no painel_train) usa `dict_account_ik_train.json`/`dict_unit_ik_train.json` (`paths.DICT_ACCOUNT_IK_TRAIN_PATH`/`DICT_UNIT_IK_TRAIN_PATH`, gerados por train_embedding_ik.py so com o painel_train, mesma dimensao/parametros/semente): categorias que so aparecem no painel_test caem em OOV, como no score real. Meta: `holdout_diagnostics.holdout_ik_dicts = "train (ajustados so no painel_train)"` e `holdout_ik_dicts_sha256`. Ausente qualquer um dos dois arquivos: o auxiliar usa os dicionarios completos (train+test), com aviso no console/pipeline_log e `holdout_ik_dicts = "train+test (otimista)"` (os embeddings ja viram o periodo de teste). O modelo final, o threshold e o score continuam com os dicionarios completos; o `--recalibrate` preserva esses campos.
2. Score deduplicado: so as linhas distintas da matriz sao pontuadas (comparacao byte a byte; `models._neighbors_core.unique_rows`, equivalente a `np.unique(X, axis=0, return_inverse=True)` e ~6x mais rapido) e o resultado e expandido pelo inverso. O score de cada linha independe das demais, entao e bit a bit identico ao integral (testes de equivalencia). Ganho = 1 / fracao de linhas distintas (sintetico do auditor: 93% distintas, ~1,07x; medir na base real com scratchpad audit5/ik/diag_real.py).
3. Persistencia: `_persist_model` grava payload e meta em temporario + `os.replace`, meta por ultimo (`_atomic_write_artifacts`, a mesma funcao do `--recalibrate`): uma interrupcao nunca deixa artefato parcial nem meta novo com payload antigo.

## 10. Logging e drift

1. execution log em 7 etapas no treino (6 etapas prefixadas por "score-only" no score), incluindo thresholds e taxas de anomalia.
2. drift log emitido so pelo score (`stage = "score_only"`, inclusive na execucao padrao) com stats_all/stats_anomalies e campos extra threshold_degree, threshold_decision, `contamination` do artefato, `config_contamination`, score_rows, anomaly_rows, model_created_at, anomaly_rate_train e o bloco holdout_diagnostics do meta (None quando desativado ou pulado). Avisos (`AVISO: ...`) e erros de validacao (`ERRO: ...`) tambem como eventos JSON no pipeline_log.
3. Meta: bloco `holdout_diagnostics = {enabled, method, holdout_months, skipped_reason, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, holdout_ik_dicts, holdout_ik_dicts_sha256}`; as chaves top-level antigas (`threshold_test_calibrated_degree/_decision`, `threshold_delta_abs/_rel`, `threshold_stability_warning`, `anomaly_rate_test`, `n_test_calibrated`) repetem os valores do bloco (None quando desativado).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_eif.py | 55 | modos de execucao (padrao = treino e depois score; `train_only` treina sem painel_score e sem gravar saida nem contagens do score no meta; `train_only` + `score_only` identico ao padrao em runtime sintetico), mont_mi_z passthrough (identidade no scaler, roundtrip joblib, analyze_contamination aplica o mesmo transform), c_factor (incl. c(2)=1), arvores EIF, regra de score/threshold, meta obrigatória (feature_scaling; sem contamination no ExtendedIsolationForest), StandardScaler das escalares (constante -> escala 1, embeddings intactos, painel vazio), sign nulo para mont_mi NaN e conta nula, contrato mont_mi_z sem fallback, painel_train vazio pulado com aviso, treino real + score-only em runtime sintetico (aviso e drift log de contamination, troca de dict IK -> RuntimeError, score vazio), diagnostico fora da amostra (auxiliar ajustado so com as linhas do painel_train e final com train+test; flag False sem ajuste extra e `holdout_diagnostics.enabled = false`; score identico com a flag True/False; anomaly_rate_test contra o threshold do auxiliar), persistência/score-only (schema, dispatch, artefatos legados em __main__, rejeição de NaN) e equivalência bit-idêntica das otimizações com a implementação anterior (floresta paralela vs sequencial, lotes, downsample, embeddings, CSV BRL); recalibracao sem retreino (`--recalibrate`: limites exatos, igual ao treino do zero, sem paineis, sem `recalibration` -> erro, no-op); rodada 6: dicts IK so do painel_train no auxiliar (presentes -> usados; ausente -> completos com aviso), score deduplicado bit a bit identico (decision_function_batched e _predict_eif), escrita atomica |
| tests/test_neighbors_core.py | 8 | deduplicacao (`unique_rows`) e busca exata por blocos: distancias do kNN bit a bit iguais ao brute (1 e 2 threads; caminhos provisorio, recorte e brute global), `decision_function` do pyod identico (largest/mean/median), LOF seguro com flags identicas e <= 4 ulp (empates exatos no aglomerado de duplicatas -> brute global), nao aplicavel a arvores/outras metricas |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modos de execucao (treino apartado do score)

- `python src/models/_eif.py` (padrao): `train_pipeline()` e depois `score_pipeline()`; so o score exige o painel_score.
- `python src/models/_eif.py --train-only`: so treina e persiste o artefato; nao le o painel_score (pode nao existir) nem grava `output/eif.*`.
- `python src/models/_eif.py --score-only`: so pontua com o artefato existente (abaixo). `--train-only` e `--score-only` sao mutuamente exclusivos; `--train-only` seguido de `--score-only` gera a mesma saida da execucao padrao.

O treino nunca le o painel_score nem grava no payload/meta nada derivado dele; informacoes do score vao para o pipeline_log/drift log do score.

### 12.1 Score (`--score-only`)

`python src/models/_eif.py --score-only` pontua apenas `painel_score.parquet` com o artefato ja treinado, sem treinar e sem ler `painel_train`/`painel_test`:

1. Verifica `eif.joblib`, `eif_meta.json`, `dict_iqr.json`, `painel_score.parquet` e os dicionarios IK (ausente -> `FileNotFoundError`).
2. Exige `score_only_schema_version >= 2` e `global_avg`, `global_median`, `threshold_degree` no meta e `feature_scaler`, `scaled_feature_names`, `embedding_dict_sha256`, `threshold_degree`, `contamination` no payload; artefato anterior -> `RuntimeError` pedindo retreino (`python src/models/_eif.py`).
3. Confere o sha256 atual de dict_account_ik.json e dict_unit_ik.json com o gravado no treino (diferente -> `RuntimeError` pedindo retreino) e valida scaler, `feature_names`, `embedding_sizes` e `scalar_features` do payload contra os dicionarios atuais (divergencia -> `ValueError`). Erros de validacao vao para stderr e para o pipeline_log como evento JSON.
4. EIF_CONTAMINATION do config diferente da contamination do artefato: aviso explicito (console + evento JSON) sugerindo `--recalibrate`; o threshold do artefato continua valendo. O drift log registra `contamination` do artefato e `config_contamination`.
5. Pontua com `threshold_degree` e `feature_scaler` do artefato (nunca recalculados), enriquece com `dict_iqr` + `global_avg/global_median` do meta, filtra `atipico == 1` e grava apenas `output/eif.csv|.parquet` e os logs (`pipeline_log.jsonl` com `process_step = "score-only k/6 - ..."`, `drift_monitor.jsonl` com `stage = "score_only"`). painel_score vazio grava saida vazia (o scaler nao e chamado). Nenhum arquivo de `model_artifacts/` e alterado.
6. Prints finais (CSV/Parquet salvos, total de atipicos) mais a linha `Modo: score-only (artefato: ...; treinado em <created_at>)`, tambem na execucao padrao.

O treino (`train_pipeline`, na execucao padrao ou com `--train-only`) persiste tudo que o score-only precisa: `score_only_schema_version`, `threshold_degree` (quantil de treino, tambem no payload), `global_avg`, `global_median` (coluna `mont_mi` bruta de train+test, a mesma usada para `sign`), `reference_base_column = "mont_mi"`, `feature_scaler`, `contamination`, `embedding_dict_sha256`, `training_period` e `training_rows_fit` (tamanho medido apos o downsample). Valores nao finitos abortam a persistencia (`ValueError`; o JSON e gravado com `allow_nan=False`).

## 13. Recalibracao de contamination sem retreino (`--recalibrate`)

A contamination nao entra no ajuste das arvores: so define o quantil do limite. `python src/models/_eif.py --recalibrate` (mutuamente exclusivo com `--train-only`/`--score-only`; `main(recalibrate=True)`) recalcula o limite a partir da distribuicao persistida no treino, sem ler paineis nem pontuar:

- **Payload (`eif.joblib`)**: `recalibration_schema_version = 1` e `recalibration = {schema_version, degree_orientation = "maior = mais atipico", reference: {train_degree}, rule, holdout}`. `train_degree` = -decision_function do conjunto de ajuste (float32, exato: decision_function ja e float32; `training_rows_fit` linhas, ate EIF_TRAINING_ROWS_CAP = 1M -> ~4 MB); `holdout = {aux_train_degree, test_degree}` (float32: ajuste do auxiliar e painel_test pelo auxiliar) ou None. O meta registra `recalibration_schema_version`, `recalibration_rule` e `contamination`.
- **Regra** (a mesma do treino, orientacao de decision): `threshold_decision = np.quantile(-train_degree, q=contamination)`, `threshold_degree = -threshold_decision`, `anomaly_rate_train = fracao de decision < threshold_decision` (`_threshold_decision_from_degrees`, usada no treino e na recalibracao; reproduz o limite exatamente). O bloco `holdout_diagnostics` (e as chaves top-level de compatibilidade) e recalculado por `_holdout_from_degrees`, a mesma funcao do treino.
- **Gravacao**: le EIF_CONTAMINATION do config; igual a do artefato -> no-op com mensagem (exit 0). Senao atualiza `threshold_degree`/`contamination` do payload e, no meta, `threshold_degree`, `threshold_decision`, `anomaly_rate_train`, `contamination`, `parameters.contamination`, `holdout_diagnostics` + chaves de compatibilidade, `recalibrated_at` e `recalibration_history` (`{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`); gravacao atomica (temporario + `os.replace`), evento JSON no pipeline_log e print curto. Depois disso o `--score-only` nao avisa divergencia.
- **Artefato sem `recalibration`** ou com outro schema: `RuntimeError` pedindo retreino.
- `analyze_contamination.py` le `recalibration.reference.train_degree` do payload (nao repontua paineis).
- Testes: `tests/test_eif.py::TestEifRecalibrate` (mesma contamination reproduz threshold/anomaly_rate_train/holdout; outra contamination == treino do zero, inclusive output do score-only; sem paineis; sem `recalibration` -> RuntimeError; no-op; analyze_contamination le a reference).
