# doc_model_isoforest.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_isoforest.py
- **Tipo:** Detector de anomalia baseado em isolamento (tree ensemble)
- **Posicao no ensemble:** votante 2 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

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
3. Contaminação configurada (0.25%) aproxima taxa esperada de anomalia.
4. Batch scoring preserva resultado equivalente ao processamento integral.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_estimators | 200 | ISOFOR_N_ESTIMATORS | Estabilidade do ensemble |
| contamination | 0.0025 | ISOFOR_CONTAMINATION | Calibração de offset |
| max_samples | 100000 | ISOFOR_MAX_SAMPLES | Balanceia diversidade/custo |
| bootstrap | False | ISOFOR_BOOTSTRAP | Amostragem sem reposicao |
| random_state | 42 | ISOFOR_RANDOM_STATE | Reproducibilidade |
| n_jobs | -1 | ISOFOR_N_JOBS | Paralelismo maximo no fit |
| training_rows_cap | 1000000 | ISOFOR_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | ISOFOR_SCORE_BATCH_SIZE | Controle de memoria no score |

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
| model_artifacts/isoforest_meta.json | JSON | Parametros, períodos, dimensoes, artefatos |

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
4. Concatena train+test, prepara chaves e aplica cap de treino (downsample estratificado se necessario).
5. Monta matriz numerica: 7 escalares + embeddings de conta + embeddings de area.
6. Treina IsolationForest.
7. Faz score em lotes e aplica threshold_degree = -model.offset_.
8. Loga estatísticas de drift (all/anomalies).
9. Enriquece com avg/median e filtra atipicos.
10. Persiste modelo/meta e saídas parquet/csv.

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Execução inicial do modelo com contamination padrão de 0,25% (0.0025).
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
- **Contaminação de referência:** ISOFOR_CONTAMINATION (valor padrão inicial 0,25%; sujeito a recalibracao posterior via analyze_contamination.py e set_contamination.py com base em elbow).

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
| tests/test_isoforest.py | 9 | normalização, embeddings, downsample, estatísticas, referências e formatacao |

### 12.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
