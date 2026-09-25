# doc_model_isoforest.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_isoforest.py
- **Tipo:** Detector de anomalia baseado em isolamento (tree ensemble)
- **Posicao no ensemble:** votante 2 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9, antes do diagnostico fora da amostra, que acrescenta um ajuste, e antes da separacao treino/score; hoje o treino tem 8 etapas e o score 6) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM, sem CUDA, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar registros raros no espaco de features do painel score, combinando variaveis escalares e embeddings IK para conta e area.

## 3. Fundamentação teórica

Isolation Forest isola observacoes por particionamentos aleatorios. Pontos anomalos tendem a ser isolados com menor profundidade media.

No scikit-learn, decision_function e derivada de score_samples e offset. No projeto, o degree e definido explicitamente como:
$$
atipico\_degree = -score\_samples(X)
$$
e a classificação usa:
$$
atipico = \mathbb{1}[atipico\_degree > -offset]
$$

**Referências (ABNT):**

- LIU, Fei Tony; TING, Kai Ming; ZHOU, Zhi-Hua. Isolation Forest. 2008 Eighth IEEE International Conference on Data Mining. Disponivel em: <https://ieeexplore.ieee.org/document/4781136>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

Imagine que cada arvore faz cortes aleatorios no espaco de features. Pontos comuns tendem a precisar de muitos cortes para ficarem isolados; pontos raros costumam ser isolados cedo.

Para cada amostra $x$, mede-se o caminho medio ate isolamento, $\bar{h}(x)$. O score classico do iForest pode ser escrito como:
$$
s(x)=2^{-\bar{h}(x)/c(n)}
$$
em que $c(n)$ normaliza o tamanho da amostra por arvore. Quanto menor o caminho medio, maior $s(x)$ e maior anomalia.

No pipeline do projeto, a convencao operacional e:
$$
degree(x)=-score\_samples(x),\qquad atipico(x)=\mathbb{1}[degree(x)>-offset]
$$
Assim, o sinal fica padronizado para ensemble: maior degree implica maior anomalia.

## 4. Adaptações para o contexto BNDES

1. Montante: mont_mi_z = (mont_mi bruto - media) / desvio da regua do painel_train, mesma coluna no treino e no score (sem fallback para mont_mi_wz). O modelo ve as caudas naturais do montante no treino e a contamination fica calibrada na mesma escala do score.
2. Uso de embeddings IK persistidos (dict_account_ik.json, dict_unit_ik.json); o sha256 dos dois arquivos e gravado no artefato e conferido no score-only.
3. Sem padronizacao das escalares: os cortes do Isolation Forest sao por eixo e invariantes a escala de cada feature (diferente de kNN, LOF e EIF).
4. Tratamento de categorias ausentes com AUTO_TOKEN e desconhecidas com OOV_TOKEN.
5. Treino com concatenacao train+test e cap de linhas com downsample estratificado por período/no_conta_1d (data invalida -> "unknown", conta nula -> "?").
6. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): floresta auxiliar com os mesmos parametros, cap e preparo, ajustada SO no painel_train (painel_test = ultimos TEST_HOLDOUT_MONTHS meses). threshold_train_only = -offset_ da auxiliar; threshold_test_calibrated = quantil 1-contamination dos graus do painel_test pela auxiliar; anomaly_rate_test = fracao do painel_test com grau > threshold_train_only (comparavel com contamination); delta relativo e alerta de estabilidade (limite ISOFOR_THRESHOLD_STABILITY_ALERT = 0.10, config.py). painel_train vazio: diagnostico pulado com aviso (`skipped_reason`). A auxiliar e descartada antes do ajuste final (nunca ha duas florestas em memoria); o score nao depende da flag.
7. Enriquecimento do output com avg/median vindos de dict_iqr (chaves em mont_mi bruto: mont_mi nulo -> sign nulo, conta nula -> sem match) e fallback global.
8. Persistência em joblib + meta JSON com rastreabilidade de parametros, dimensoes de embedding, hashes e diagnostico.

## 5. Premissas adotadas

1. paines train/test representam normalidade histórica para ajuste do detector.
2. Dicts IK estao consistentes em dimensao e contem token OOV.
3. Contaminação configurada (ISOFOR_CONTAMINATION = 0.0054, 0,54%, recalibrada por elbow) aproxima taxa esperada de anomalia.
4. Batch scoring preserva resultado equivalente ao processamento integral.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_estimators | 200 | ISOFOR_N_ESTIMATORS | Estabilidade do ensemble |
| contamination | 0.0054 | ISOFOR_CONTAMINATION | Calibração de offset (valor recalibrado por analyze_contamination/set_contamination) |
| max_samples | 100000 | ISOFOR_MAX_SAMPLES | Balanceia diversidade/custo |
| bootstrap | False | ISOFOR_BOOTSTRAP | Amostragem sem reposicao |
| random_state | 67 | ISOFOR_RANDOM_STATE (= RANDOM_SEED) | Reproducibilidade |
| n_jobs | 4 | ISOFOR_N_JOBS (= N_JOBS, de CONTABIL_N_JOBS) | Threads no fit (arvores em paralelo) e numero de lotes do score pontuados em paralelo; o score_samples do sklearn 1.7.2 ignora model.n_jobs |
| training_rows_cap | 1000000 | ISOFOR_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | ISOFOR_SCORE_BATCH_SIZE | Tamanho do lote no score (limitado por ISOFOR_SCORE_MAX_BATCH_ROWS) |
| score_max_batch_rows | 125000 | ISOFOR_SCORE_MAX_BATCH_ROWS | Limite de linhas por lote; a memoria transitoria do score_samples e ~16 bytes por linha do lote (profundidades + folhas da arvore corrente), independente de n_estimators |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | Ajusta a floresta auxiliar so no painel_train (um ajuste extra); False = diagnosticos None |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | Tamanho do painel_test usado no diagnostico |
| threshold_stability_alert | 0.10 | ISOFOR_THRESHOLD_STABILITY_ALERT (config.py) | threshold_delta_rel = abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m, no_conta_5d, area_depto (+ mont_mi bruto para sign/estatisticas) | Ajuste do modelo final (train+test); diagnostico fora da amostra (auxiliar so no painel_train, avaliado no painel_test) |
| painel_score.parquet | mesmas features + campos base de output | Inferencia |
| dict_account_ik.json | category_to_vector de no_conta_5d | Embedding de conta |
| dict_unit_ik.json | category_to_vector de area_depto | Embedding de area |
| dict_iqr.json | avg/median por grupo/fallback | Contexto de referência no output |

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
| output/isoforest.parquet | Parquet snappy | Registros atipicos com score e referências |
| output/isoforest.csv | CSV BRL | Mesmo conteúdo para análise operacional |
| model_artifacts/isoforest.joblib | joblib lz4 | Modelo + metadados de features e embeddings, contamination e sha256 dos dicionarios IK |
| model_artifacts/isoforest_meta.json | JSON | Parametros, períodos, dimensoes, artefatos, threshold_degree, global_avg/global_median, holdout_diagnostics, embedding_dict_sha256 e score_only_schema_version |

**Padroes de serializacao aplicados:**

- Parquet: compressão snappy.
- joblib: compressão lz4.
- CSV: codificacao utf-8, separador ;, data em padrão brasileiro (dd/mm/aaaa) e números no padrão brasileiro (milhar com ponto e decimal com virgula).

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag binaria | 1 = anomalo pelo threshold |
| atipico_degree | float32 | Degree de anomalia | Maior = mais anomalo |
| avg | float | Media de referência | Contextualizacao |
| median | float | Mediana de referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_isoforest
- **Campo de grau:** atipico_degree_isoforest
- **Direção:** maior valor de atipico_degree indica maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline de execução

Treino (`train_pipeline`, 8 etapas; nao le o painel_score nem grava saidas):

1. Carrega train/test com colunas necessarias (painel_score e dict_iqr nao sao exigidos).
2. Valida colunas obrigatorias (mont_mi_z e mont_mi; erro em stderr + evento JSON no log).
3. Carrega dicionarios IK (sha256 do arquivo lido) e valida dimensoes/tokens.
4. Concatena train+test, prepara chaves (normalização vetorizada de area_depto, sign por mont_mi bruto; nulo continua nulo) e aplica cap de treino (downsample estratificado por período|no_conta_1d, sem copiar o painel).
5. Diagnostico fora da amostra: floresta auxiliar so no painel_train, pontuando o painel_test por `_predict_isolation_forest` (pulado com aviso se o painel_train estiver vazio).
6. Monta matriz numerica: 7 escalares + embeddings de conta + embeddings de area (lookup vetorizado por índice de tokens; desconhecido -> vetor OOV).
7. Treina IsolationForest.
8. Persiste modelo/meta (nada derivado do painel_score).

Score (`score_pipeline`, 6 etapas, secao 13): monta a matriz do score uma vez e chama score_samples em lotes (<= ISOFOR_SCORE_MAX_BATCH_ROWS linhas) pontuados em paralelo por threads (ISOFOR_N_JOBS lotes simultaneos; dentro de cada lote o sklearn percorre as arvores em sequencia); aplica o threshold_degree (= -model.offset_) do artefato comparando em float64 antes do cast para float32; loga estatísticas de drift (all/anomalies); filtra atipicos e so entao enriquece com avg/median (dict_iqr; fallback global_avg/global_median de train+test, em mont_mi bruto); grava as saídas parquet/csv (CSV BRL formatado de forma vetorizada).

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Execução inicial do modelo com o contamination vigente em config.py (hoje 0.0054).
2. Execução de src/analyze_contamination.py para inspecao da curva e ponto de elbow.
3. Aplicacao do novo valor com src/set_contamination.py.
4. `python src/models/_isoforest.py --recalibrate`: recalcula `offset_`/`threshold_degree` do artefato com o contamination atualizado, sem retreino (secao 14); depois `--score-only`.

### 9.2 Matemática e estatística

**Função de score usada no pipeline:**
$$
degree(x) = -score\_samples(x)
$$

**Regra de classificação:**
$$
atipico(x) = \mathbb{1}[degree(x) > -offset]
$$

**Complexidade (aprox.):**

- Fit: $O(t \cdot m \cdot \log m)$ com $t=n\_estimators$ e $m=max\_samples$ por arvore.
- Score: linear no número de linhas avaliadas por lote.

### 9.3 Sinal do score

- **Direção:** MAIOR = mais anomalo.
- **Escala:** positiva na saída usada pelo pipeline (por negacao de score_samples).
- **Formula:** atipico_degree = -score_samples.

### 9.4 Threshold

- **Fonte:** model.offset_ (scikit-learn), convertido para degree como threshold_degree = -offset_. O ajuste usa `contamination="auto"` (o sklearn nao pontua o treino) e `_fit_isolation_forest` define `offset_ = np.percentile(score_samples(X_ajuste), 100 * contamination)` (`_offset_from_reference`), a mesma formula do `IsolationForest.fit` do sklearn 1.7.2, com o mesmo custo (uma passada de score no conjunto de ajuste); o offset_ e identico ao do fit com contamination numerica (teste).
- **Contaminação de referência:** ISOFOR_CONTAMINATION (hoje 0.0054; sujeito a recalibracao via analyze_contamination.py e set_contamination.py com base em elbow).
- **Persistência:** threshold_degree gravado no joblib e no meta; o modo score-only usa esse valor sem recalcular.

### 9.5 Features utilizadas

| Feature | Tipo | Fill value | Observacao |
| --- | --- | --- | --- |
| mont_mi_z | float | 0.0 | Montante bruto padronizado pela regua do painel_train (mesma coluna no treino e no score) |
| tipo_doc_hot | int/float | 0.0 | Flag de tipo documental |
| sin_data | float | 0.0 | Sazonalidade ciclica |
| cos_data | float | 0.0 | Sazonalidade ciclica |
| dias_ultimo | float | -1.0 | Recorrencia temporal |
| e_primeiro | float | 0.0 | Indicador de primeiro evento |
| log1p_var_median_3m | float | 0.0 | Variação relativa ao historico (NaN sem historico na janela -> 0.0) |
| no_conta_5d_emb_* | float | vetor OOV | Embedding IK de conta |
| area_depto_emb_* | float | vetor OOV/AUTO | Embedding IK de area |

### 9.9 Rodada 6: dicionarios IK do diagnostico, score deduplicado, persistencia atomica

1. Diagnostico fora da amostra (contrato C1): o Isolation Forest auxiliar (ajustado so no painel_train) usa `dict_account_ik_train.json`/`dict_unit_ik_train.json` (`paths.DICT_ACCOUNT_IK_TRAIN_PATH`/`DICT_UNIT_IK_TRAIN_PATH`, gerados por train_embedding_ik.py so com o painel_train, mesma dimensao/parametros/semente): categorias que so aparecem no painel_test caem em OOV, como no score real. Meta: `holdout_diagnostics.holdout_ik_dicts = "train (ajustados so no painel_train)"` e `holdout_ik_dicts_sha256`. Ausente qualquer um dos dois arquivos: o auxiliar usa os dicionarios completos (train+test), com aviso no console/pipeline_log e `holdout_ik_dicts = "train+test (otimista)"` (os embeddings ja viram o periodo de teste). O modelo final, o threshold e o score continuam com os dicionarios completos; o `--recalibrate` preserva esses campos.
2. Score deduplicado: so as linhas distintas da matriz sao pontuadas (comparacao byte a byte; `models._neighbors_core.unique_rows`, equivalente a `np.unique(X, axis=0, return_inverse=True)` e ~6x mais rapido) e o resultado e expandido pelo inverso. O score de cada linha independe das demais, entao e bit a bit identico ao integral (testes de equivalencia). Ganho = 1 / fracao de linhas distintas (sintetico do auditor: 93% distintas, ~1,07x; medir na base real com scratchpad audit5/ik/diag_real.py).
3. Persistencia: `_persist_model` grava payload e meta em temporario + `os.replace`, meta por ultimo (`_atomic_write_artifacts`, a mesma funcao do `--recalibrate`): uma interrupcao nunca deixa artefato parcial nem meta novo com payload antigo.

## 10. Stack tecnologico

| Componente | Biblioteca |
| --- | --- |
| Algoritmo | sklearn IsolationForest |
| Persistência de modelo | joblib |
| Dados tabulares | pandas + numpy |
| IO parquet | pyarrow |
| Logging operacional | helpers.py (jsonl) |

## 11. Logging e monitoramento de drift

### 11.1 Campos logados (execution)

- threshold_degree
- atipicos (contagem)
- percentis p50/p90/p95/p99 e max de atipico_degree
- volume de linhas por etapa

### 11.2 Campos no drift log

- drift_stats_all: count, mean, std, p50, p90, p95, p99, max
- drift_stats_anomalies: mesmas estatísticas para subconjunto atipico
- o drift log e emitido so pelo score (`stage = "score_only"`, inclusive na execucao padrao); o treino nao gera evento de drift.
- extra: contamination (do artefato), config_contamination (do config), threshold_degree, score_rows, anomaly_rows, model_created_at e holdout_diagnostics (bloco do meta: enabled, skipped_reason, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_rel, threshold_stability_warning, n_test)

## 12. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobrem |
| --- | --- | --- |
| tests/test_isoforest.py | 48 | modos de execucao (padrao = treino e depois score; `train_only` treina sem painel_score e sem gravar saida nem referencia ao score no meta; `train_only` + `score_only` identico ao padrao em runtime sintetico), normalização, embeddings, downsample (estratos com data invalida/conta nula), estatísticas, referências (sign nulo para mont_mi NaN, conta nula), contrato mont_mi_z sem fallback, formatacao, diagnostico fora da amostra (auxiliar so no painel_train, flag False, painel_train vazio pulado com aviso, score identico com a flag), persistência/score-only (schema 2, hashes, threshold do artefato, rejeição de NaN), treino real + score-only em runtime sintetico (aviso e drift log de contamination, troca de dict IK -> RuntimeError, score vazio) e equivalência numérica das otimizações com a implementação anterior (downsample, embeddings, matriz, score em lotes, CSV BRL); recalibracao sem retreino (`--recalibrate`: limites exatos, igual ao treino do zero, sem paineis, sem `recalibration` -> erro, no-op); rodada 6: dicts IK so do painel_train na floresta auxiliar (presentes -> usados; ausente -> completos com aviso), score deduplicado bit a bit identico (_score_samples_batched, treino e score), escrita atomica |
| tests/test_neighbors_core.py | 8 | deduplicacao (`unique_rows`) e busca exata por blocos: distancias do kNN bit a bit iguais ao brute (1 e 2 threads; caminhos provisorio, recorte e brute global), `decision_function` do pyod identico (largest/mean/median), LOF seguro com flags identicas e <= 4 ulp (empates exatos no aglomerado de duplicatas -> brute global), nao aplicavel a arvores/outras metricas |

### 12.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 13. Modos de execucao (treino apartado do score)

- `python src/models/_isoforest.py` (padrao): `train_pipeline()` e depois `score_pipeline()`; so o score exige o painel_score.
- `python src/models/_isoforest.py --train-only`: so treina e persiste o artefato; nao le o painel_score (pode nao existir) nem grava `output/isoforest.*`.
- `python src/models/_isoforest.py --score-only`: so pontua com o artefato existente (abaixo). `--train-only` e `--score-only` sao mutuamente exclusivos; `--train-only` seguido de `--score-only` gera a mesma saida da execucao padrao.

O treino nunca le o painel_score nem grava no payload/meta nada derivado dele (o meta nao lista mais o painel_score em `input_files`); informacoes do score vao para o pipeline_log/drift log do score.

### 13.1 Score (`--score-only`)

`python src/models/_isoforest.py --score-only` pontua apenas `painel_score.parquet` com o artefato ja treinado, sem treinar e sem ler `painel_train`/`painel_test`:

1. Verifica `isoforest.joblib`, `isoforest_meta.json`, `dict_iqr.json`, `painel_score.parquet` e os dicionarios IK (ausente -> `FileNotFoundError`).
2. Exige `score_only_schema_version >= 2` e `global_avg`, `global_median`, `threshold_degree` no meta e `embedding_dict_sha256`, `contamination` no payload; artefato anterior -> `RuntimeError` pedindo retreino (`python src/models/_isoforest.py`).
3. Confere o sha256 atual de dict_account_ik.json e dict_unit_ik.json com o gravado no treino (diferente -> `RuntimeError` pedindo retreino) e valida `feature_names`, `embedding_sizes` e `scalar_features` do payload contra os dicionarios atuais (divergencia -> `ValueError`). Erros de validacao vao para stderr e para o pipeline_log como evento JSON.
4. ISOFOR_CONTAMINATION do config diferente da contamination do artefato: aviso explicito (console + evento JSON) sugerindo `--recalibrate`; o threshold do artefato continua valendo. O drift log registra `contamination` do artefato e `config_contamination`.
5. Pontua com `threshold_degree` do artefato (nunca recalculado), enriquece com `dict_iqr` + `global_avg/global_median` do meta, filtra `atipico == 1` e grava apenas `output/isoforest.csv|.parquet` e os logs (`pipeline_log.jsonl` com `process_step = "score-only k/6 - ..."`, `drift_monitor.jsonl` com `stage = "score_only"`). painel_score vazio grava saida vazia. Nenhum arquivo de `model_artifacts/` e alterado.
6. Prints finais (CSV/Parquet salvos, total de atipicos) mais a linha `Modo: score-only (artefato: ...; treinado em <created_at>)`, tambem na execucao padrao.

O treino (`train_pipeline`, na execucao padrao ou com `--train-only`) persiste tudo que o score-only precisa: `score_only_schema_version`, `threshold_degree = -offset_`, `global_avg`, `global_median` (coluna `mont_mi` bruta de train+test, a mesma usada para `sign`), `reference_base_column = "mont_mi"`, `contamination`, `embedding_dict_sha256`, `training_period` e `training_rows_fit` (tamanho medido apos o downsample). Valores nao finitos abortam a persistencia (`ValueError`; o JSON e gravado com `allow_nan=False`).

## 14. Recalibracao de contamination sem retreino (`--recalibrate`)

A contamination nao entra no ajuste das arvores: so define `offset_` (quantil dos score_samples do conjunto de ajuste). `python src/models/_isoforest.py --recalibrate` (mutuamente exclusivo com `--train-only`/`--score-only`; `main(recalibrate=True)`) recalcula o limite a partir da distribuicao persistida no treino, sem ler paineis nem pontuar:

- **Payload (`isoforest.joblib`)**: `recalibration_schema_version = 1` e `recalibration = {schema_version, degree_orientation = "maior = mais atipico", reference: {train_degree}, rule, holdout}`. `train_degree` = -score_samples do conjunto de ajuste (float64, `training_rows_fit` linhas, ate ISOFOR_TRAINING_ROWS_CAP = 1M -> ~8 MB); `holdout = {aux_train_degree (float64, conjunto de ajuste do auxiliar), test_degree (float32, painel_test pelo auxiliar, como atipico_degree)}` ou None (diagnostico desativado/pulado). O meta registra `recalibration_schema_version`, `recalibration_rule` e `contamination`.
- **Regra**: `offset_ = np.percentile(-train_degree, 100 * contamination)`, `threshold_degree = -offset_` (a mesma funcao `_offset_from_reference` do treino; reproduz o limite gravado bit a bit). O bloco `holdout_diagnostics` e recalculado por `_holdout_from_degrees` (a mesma do treino): threshold_train_only = -offset_ do auxiliar, threshold_test_calibrated = quantil 1-contamination de test_degree, anomaly_rate_test = fracao de test_degree > threshold_train_only.
- **Gravacao**: le ISOFOR_CONTAMINATION do config; igual a do artefato -> no-op com mensagem (exit 0). Senao atualiza `model.offset_`/`model.contamination`, `threshold_degree` e `contamination` do payload; no meta `threshold_degree`, `contamination`, `parameters.contamination`, `holdout_diagnostics`, `recalibrated_at` e `recalibration_history` (`{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`); payload e meta sao regravados atomicamente (arquivo temporario + `os.replace`). Evento JSON no pipeline_log e print curto. Depois disso o `--score-only` nao avisa divergencia de contamination.
- **Artefato sem `recalibration`** (treinado antes desta versao) ou com outro schema: `RuntimeError` pedindo retreino.
- **Desvio documentado**: `anomaly_rate_test` passou a comparar os graus do painel_test em float32 (a mesma precisao de `atipico_degree`) com threshold_train_only; antes a comparacao era em float64 (difere so em empates na ultima casa do float32).
- Testes: `tests/test_isoforest.py::TestIsoforestRecalibrate` (mesma contamination reproduz threshold/offset_/holdout exatamente; outra contamination == treino do zero, inclusive output do score-only; roda sem painel_train/test/score; artefato sem `recalibration` -> RuntimeError; no-op) e `test_fit_offset_matches_sklearn_fit_with_contamination`.
