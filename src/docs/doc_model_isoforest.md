# doc_model_isoforest.md

## 1. Identificacao
- **Arquivo:** _isoforest.py
- **Tipo:** Detector de anomalia baseado em isolamento (tree ensemble)
- **Posicao no ensemble:** votante 2 de 15 elegiveis (catalogo com 16 modelos; Benford padrao e check estrutural)
- **Execucao tipica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Detectar registros raros no espaco de features do painel score, combinando variaveis escalares e embeddings IK para conta e area.

## 3. Fundamentacao teorica
Isolation Forest isola observacoes por particionamentos aleatorios. Pontos anomalos tendem a ser isolados com menor profundidade media.

No scikit-learn, decision_function e derivada de score_samples e offset. No projeto, o degree e definido explicitamente como:
$$
atipico\_degree = -score\_samples(X)
$$
e a classificacao usa:
$$
atipico = \mathbb{1}[atipico\_degree > -offset]
$$

**Referencias (ABNT):**
- LIU, Fei Tony; TING, Kai Ming; ZHOU, Zhi-Hua. Isolation Forest. 2008 Eighth IEEE International Conference on Data Mining. Disponivel em: <https://ieeexplore.ieee.org/document/4781136>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuicao e Modelo Matematico (Didatico)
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

## 4. Adaptacoes para o contexto BNDES
1. Uso de embeddings IK persistidos (dict_account_ik.json, dict_unit_ik.json).
2. Tratamento de categorias ausentes com AUTO_TOKEN e desconhecidas com OOV_TOKEN.
3. Treino com concatenacao train+test e cap de linhas com downsample estratificado por periodo/no_conta_1d.
4. Enriquecimento do output com avg/median vindos de dict_iqr e fallback global.
5. Persistencia em joblib + meta JSON com rastreabilidade de parametros e dimensoes de embedding.

## 5. Premissas adotadas
1. paines train/test representam normalidade historica para ajuste do detector.
2. Dicts IK estao consistentes em dimensao e contem token OOV.
3. Contaminacao configurada (0.25%) aproxima taxa esperada de anomalia.
4. Batch scoring preserva resultado equivalente ao processamento integral.

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| n_estimators | 200 | ISOFOR_N_ESTIMATORS | Estabilidade do ensemble |
| contamination | 0.0025 | ISOFOR_CONTAMINATION | Calibracao de offset |
| max_samples | 100000 | ISOFOR_MAX_SAMPLES | Balanceia diversidade/custo |
| bootstrap | False | ISOFOR_BOOTSTRAP | Amostragem sem reposicao |
| random_state | 42 | ISOFOR_RANDOM_STATE | Reproducibilidade |
| n_jobs | -1 | ISOFOR_N_JOBS | Paralelismo maximo no fit |
| training_rows_cap | 1000000 | ISOFOR_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | ISOFOR_SCORE_BATCH_SIZE | Controle de memoria no score |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| painel_train.parquet + painel_test.parquet | mont_mi_wz/mont_mi_z, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m, no_conta_5d, area_depto | Ajuste do modelo |
| painel_score.parquet | mesmas features + campos base de output | Inferencia |
| dict_account_ik.json | category_to_vector de no_conta_5d | Embedding de conta |
| dict_unit_ik.json | category_to_vector de area_depto | Embedding de area |
| dict_iqr.json | avg/median por grupo/fallback | Contexto de referencia no output |

## 8. Saidas produzidas

### 8.0 Referencia de contrato de artefatos
Este documento segue o contrato base de artefatos definido em:
- src/docs/template_spec_doc_artifacts.md (governanca geral)
- src/docs/template_doc_artifacts_schemas_operacionais.md (schema base de output/joblib-meta)
- src/docs/template_doc_artifacts_transversais.md (dict_iqr, ruler, embeddings, benford, ik_meta)
- src/docs/template_doc_artifacts_checklist.md (criterios de revisao)

As secoes 8.1+ deste arquivo registram os deltas as-is do modelo sobre esse contrato base.

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteudo |
|---|---|---|
| output/isoforest.parquet | Parquet snappy | Registros atipicos com score e referencias |
| output/isoforest.csv | CSV BRL | Mesmo conteudo para analise operacional |
| src/models/artifacts/isoforest.joblib | joblib lz4 | Modelo + metadados de features e embeddings |
| src/models/artifacts/isoforest_meta.json | JSON | Parametros, periodos, dimensoes, artefatos |

**Padroes de serializacao aplicados:**
- Parquet: compressao snappy.
- joblib: compressao lz4.
- CSV: codificacao utf-8, separador ;, data em padrao brasileiro (dd/mm/aaaa) e numeros no padrao brasileiro (milhar com ponto e decimal com virgula).

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
|---|---|---|---|
| id | str | Identificador | Chave tecnica |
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
| avg | float | Media de referencia | Contextualizacao |
| median | float | Mediana de referencia | Contextualizacao robusta |

### 8.3 Contribuicao ao ensemble
- **Campo de voto:** atipico_isoforest
- **Campo de grau:** atipico_degree_isoforest
- **Direcao:** maior valor de atipico_degree indica maior anomalia.

## 9. Especificacao tecnica

### 9.1 Pipeline de execucao
1. Carrega train/test/score com colunas necessarias.
2. Valida colunas obrigatorias.
3. Carrega dicionarios IK e valida dimensoes/tokens.
4. Concatena train+test, prepara chaves e aplica cap de treino (downsample estratificado se necessario).
5. Monta matriz numerica: 7 escalares + embeddings de conta + embeddings de area.
6. Treina IsolationForest.
7. Faz score em lotes e aplica threshold_degree = -model.offset_.
8. Loga estatisticas de drift (all/anomalies).
9. Enriquece com avg/median e filtra atipicos.
10. Persiste modelo/meta e saidas parquet/csv.

### 9.1.1 Fluxo de calibracao de contamination na rodada
1. Execucao inicial do modelo com contamination padrao de 0,25% (0.0025).
2. Execucao de src/analyze_contamination.py para inspecao da curva e ponto de elbow.
3. Aplicacao do novo valor com src/set_contamination.py.
4. Reexecucao de src/models/_isoforest.py com contamination atualizado.

### 9.2 Matematica e estatistica
**Funcao de score usada no pipeline:**
$$
degree(x) = -score\_samples(x)
$$

**Regra de classificacao:**
$$
atipico(x) = \mathbb{1}[degree(x) > -offset]
$$

**Complexidade (aprox.):**
- Fit: $O(t \cdot m \cdot \log m)$ com $t=n\_estimators$ e $m=max\_samples$ por arvore.
- Score: linear no numero de linhas avaliadas por lote.

### 9.3 Sinal do score
- **Direcao:** MAIOR = mais anomalo.
- **Escala:** positiva na saida usada pelo pipeline (por negacao de score_samples).
- **Formula:** atipico_degree = -score_samples.

### 9.4 Threshold
- **Fonte:** model.offset_ (scikit-learn), convertido para degree como threshold_degree = -offset_.
- **Contaminacao de referencia:** ISOFOR_CONTAMINATION (valor padrao inicial 0,25%; sujeito a recalibracao posterior via analyze_contamination.py e set_contamination.py com base em elbow).

### 9.5 Features utilizadas

| Feature | Tipo | Fill value | Observacao |
|---|---|---|---|
| mont_mi_z ou mont_mi_wz | float | 0.0 | Escolhe mont_mi_z se existir, senao mont_mi_wz |
| tipo_doc_hot | int/float | 0.0 | Flag de tipo documental |
| sin_data | float | 0.0 | Sazonalidade ciclica |
| cos_data | float | 0.0 | Sazonalidade ciclica |
| dias_ultimo | float | -1.0 | Recorrencia temporal |
| e_primeiro | float | 0.0 | Indicador de primeiro evento |
| log1p_var_median_3m | float | 0.0 | Variacao relativa |
| no_conta_5d_emb_* | float | vetor OOV | Embedding IK de conta |
| area_depto_emb_* | float | vetor OOV/AUTO | Embedding IK de area |

## 10. Stack tecnologico

| Componente | Biblioteca |
|---|---|
| Algoritmo | sklearn IsolationForest |
| Persistencia de modelo | joblib |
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
- drift_stats_anomalies: mesmas estatisticas para subconjunto atipico
- extra: contamination, threshold_degree, score_rows, anomaly_rows

## 12. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobrem |
|---|---|---|
| unit_tests/test_isoforest.py | 9 | normalizacao, embeddings, downsample, estatisticas, referencias e formatacao |

### 12.1 Como monitorar o desempenho do modelo
1. Executar os testes unitarios do modulo antes de promover nova versao de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variacao de volume de atipicos e drift_stats (quando disponivel) por periodo.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).



