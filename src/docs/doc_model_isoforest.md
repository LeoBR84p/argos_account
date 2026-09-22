# doc_model_isoforest.md

Última versão em: 22/09/2026

## 1. Identificação

- **Arquivo:** src/models/_isoforest.py
- **Tipo:** Detector de anomalia baseado em isolamento (tree ensemble)
- **Posicao no ensemble:** votante 2 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM, sem CUDA, rodando sistema operacional de 64 bits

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

1. Uso de embeddings IK persistidos (dict_account_ik.json, dict_unit_ik.json).
2. Tratamento de categorias ausentes com AUTO_TOKEN e desconhecidas com OOV_TOKEN.
3. Treino com concatenacao train+test e cap de linhas com downsample estratificado por período/no_conta_1d.
4. Enriquecimento do output com avg/median vindos de dict_iqr e fallback global.
5. Persistência em joblib + meta JSON com rastreabilidade de parametros e dimensoes de embedding.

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
| n_jobs | 4 | ISOFOR_N_JOBS (= N_JOBS, de CONTABIL_N_JOBS) | Threads no fit e nos lotes do score (nucleos fisicos; evita oversubscription) |
| training_rows_cap | 1000000 | ISOFOR_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | ISOFOR_SCORE_BATCH_SIZE | Tamanho do lote no score (limitado a 125k linhas por ISOFOR_SCORE_MAX_BATCH_ROWS no modulo) |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_wz/mont_mi_z, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m, no_conta_5d, area_depto | Ajuste do modelo |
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
| model_artifacts/isoforest.joblib | joblib lz4 | Modelo + metadados de features e embeddings |
| model_artifacts/isoforest_meta.json | JSON | Parametros, períodos, dimensoes, artefatos, threshold_degree, global_avg/global_median e score_only_schema_version |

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

1. Carrega train/test/score com colunas necessarias.
2. Valida colunas obrigatorias.
3. Carrega dicionarios IK e valida dimensoes/tokens.
4. Concatena train+test, prepara chaves (normalização vetorizada de area_depto, sign por mont_mi) e aplica cap de treino (downsample estratificado por período|no_conta_1d, sem copiar o painel; mesma amostra da versão anterior).
5. Monta matriz numerica: 7 escalares + embeddings de conta + embeddings de area (lookup vetorizado por índice de tokens; desconhecido -> vetor OOV).
6. Treina IsolationForest.
7. Monta a matriz do score uma vez e chama score_samples em lotes (<= 125k linhas) em threads (n_jobs); aplica threshold_degree = -model.offset_ comparando em float64 antes do cast para float32.
8. Loga estatísticas de drift (all/anomalies).
9. Filtra atipicos e so entao enriquece com avg/median (dict_iqr; fallback global_avg/global_median de train+test).
10. Persiste modelo/meta e saídas parquet/csv (CSV BRL formatado de forma vetorizada).

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Execução inicial do modelo com o contamination vigente em config.py (hoje 0.0054).
2. Execução de src/analyze_contamination.py para inspecao da curva e ponto de elbow.
3. Aplicacao do novo valor com src/set_contamination.py.
4. Reexecucao de src/models/_isoforest.py com contamination atualizado.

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

- **Fonte:** model.offset_ (scikit-learn), convertido para degree como threshold_degree = -offset_.
- **Contaminação de referência:** ISOFOR_CONTAMINATION (hoje 0.0054; sujeito a recalibracao via analyze_contamination.py e set_contamination.py com base em elbow).
- **Persistência:** threshold_degree gravado no joblib e no meta; o modo score-only usa esse valor sem recalcular.

### 9.5 Features utilizadas

| Feature | Tipo | Fill value | Observacao |
| --- | --- | --- | --- |
| mont_mi_z ou mont_mi_wz | float | 0.0 | Escolhe mont_mi_z se existir, senao mont_mi_wz |
| tipo_doc_hot | int/float | 0.0 | Flag de tipo documental |
| sin_data | float | 0.0 | Sazonalidade ciclica |
| cos_data | float | 0.0 | Sazonalidade ciclica |
| dias_ultimo | float | -1.0 | Recorrencia temporal |
| e_primeiro | float | 0.0 | Indicador de primeiro evento |
| log1p_var_median_3m | float | 0.0 | Variação relativa |
| no_conta_5d_emb_* | float | vetor OOV | Embedding IK de conta |
| area_depto_emb_* | float | vetor OOV/AUTO | Embedding IK de area |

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
- extra: contamination, threshold_degree, score_rows, anomaly_rows

## 12. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobrem |
| --- | --- | --- |
| tests/test_isoforest.py | 26 | normalização, embeddings, downsample, estatísticas, referências, formatacao, persistência/score-only (schema, dispatch, threshold do artefato, rejeição de NaN) e equivalência numérica das otimizações com a implementação anterior (downsample, embeddings, matriz, score em lotes, CSV BRL) |

### 12.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 13. Modo score-only

`python src/models/_isoforest.py --score-only` pontua apenas `painel_score.parquet` com o artefato ja treinado, sem treinar e sem ler `painel_train`/`painel_test`:

1. Verifica `isoforest.joblib`, `isoforest_meta.json`, `dict_iqr.json`, `painel_score.parquet` e os dicionarios IK (ausente -> `FileNotFoundError`).
2. Exige `score_only_schema_version >= 1` e `global_avg`, `global_median`, `threshold_degree` no meta; artefato antigo -> `RuntimeError` pedindo retreino (`python src/models/_isoforest.py`).
3. Valida `feature_names`, `embedding_sizes` e `scalar_features` do payload contra o painel de score e os dicionarios atuais (divergencia -> `ValueError`).
4. Pontua com `threshold_degree` do artefato (nunca recalculado), enriquece com `dict_iqr` + `global_avg/global_median` do meta, filtra `atipico == 1` e grava apenas `output/isoforest.csv|.parquet` e os logs (`pipeline_log.jsonl` com `process_step = "score-only k/6 - ..."`, `drift_monitor.jsonl` com `stage = "score_only"`). Nenhum arquivo de `model_artifacts/` e alterado.
5. Prints finais iguais ao treino mais a linha `Modo: score-only (artefato: ...; treinado em <created_at>)`.

O treino (`main()` sem flag) persiste tudo que o score-only precisa: `score_only_schema_version`, `threshold_degree = -offset_`, `global_avg`, `global_median` (coluna `mont_mi` de train+test, a mesma usada para `sign`), `reference_base_column`, `training_period` e `training_rows_fit` (tamanho medido apos o downsample). Valores nao finitos abortam a persistencia (`ValueError`; o JSON e gravado com `allow_nan=False`).

