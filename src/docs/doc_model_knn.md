# doc_model_knn.md

## 1. Identificacao
- **Arquivo:** _knn.py
- **Tipo:** Detector de anomalia por distancia local (kNN - PyOD)
- **Posicao no ensemble:** votante 5 de 15 elegiveis (catalogo com 16 modelos; Benford padrao e check estrutural)
- **Execucao tipica:** 30 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/8 ate fim da etapa 8/8) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Detectar lancamentos com distancia local elevada no espaco de features, combinando 7 variaveis escalares com embeddings IK de conta e area.

## 3. Fundamentacao teorica
O kNN do PyOD pontua cada amostra pela distancia local aos vizinhos mais proximos. No projeto, a saida usa diretamente decision_function, mantendo a convencao de sinal positiva para anomalias maiores.

Regra de classificacao no pipeline:
- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

**Referencias (ABNT):**
- PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. Nearest Neighbors. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/neighbors.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuicao e Modelo Matematico (Didatico)
O kNN para anomalia mede "isolamento por distancia". Se um ponto esta longe dos vizinhos mais proximos, ele tende a ser raro.

Para cada ponto $x$:
1. calcular distancias a todos os pontos de referencia;
2. selecionar os $k$ menores valores;
3. transformar essas distancias em score.

Forma generica do score:
$$
score(x)=g\big(d_{(1)}(x),\dots,d_{(k)}(x)\big)
$$
onde $g$ depende do metodo (por exemplo, maior distancia entre os $k$ vizinhos, media, etc.).

No projeto, usa-se a saida do modelo como degree monotono de anomalia e limiar por contamination. Intuicao: clusters densos geram distancias pequenas; pontos de fronteira/isolados geram distancias grandes.

## 4. Adaptacoes para o contexto BNDES
1. Uso de embeddings IK (dict_account_ik.json e dict_unit_ik.json) junto com 7 features escalares.
2. Calibracao de threshold no painel_test com alerta de estabilidade relativa.
3. Downsample estratificado por periodo/no_conta_1d sob cap de treino.
4. Enriquecimento final com avg/median via dict_iqr.

## 5. Premissas adotadas
1. Distancia local captura outliers operacionais relevantes no dominio contabil.
2. Os dicionarios IK estao consistentes em dimensao e contem tokens de fallback.
3. O valor inicial de contamination e 0,25% (0.0025).

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| n_neighbors | 20 | KNN_N_NEIGHBORS | Escala local da vizinhanca |
| contamination | 0.0025 | KNN_CONTAMINATION | Taxa alvo inicial |
| method | largest | KNN_METHOD | Score de severidade por distancia |
| algorithm | ball_tree | KNN_ALGORITHM | Busca eficiente de vizinhos |
| n_jobs | -1 | KNN_N_JOBS | Paralelismo |
| leaf_size | 30 | KNN_LEAF_SIZE | Ajuste de arvore de busca |
| training_rows_cap | 200000 | KNN_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | KNN_SCORE_BATCH_SIZE | Controle de memoria |
| random_state | 103 | KNN_RANDOM_STATE | Reprodutibilidade |
| threshold_stability_alert | 0.10 | KNN_THRESHOLD_STABILITY_ALERT | Monitoramento de drift de threshold |

### 6.1 Fluxo de calibracao de contamination na rodada
1. Executar inicialmente com contamination padrao de 0,25% (0.0025).
2. Rodar src/analyze_contamination.py para avaliar elbow.
3. Rodar src/set_contamination.py para persistir novo valor.
4. Reexecutar src/models/_knn.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| painel_train.parquet + painel_test.parquet | 7 escalares + no_conta_5d + area_depto | Treino e calibracao |
| painel_score.parquet | mesmas features + campos base de output | Inferencia |
| dict_account_ik.json | category_to_vector | Embedding de conta |
| dict_unit_ik.json | category_to_vector | Embedding de area |
| dict_iqr.json | avg/median por grupo/fallback | Enriquecimento |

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
| output/knn.parquet | Parquet snappy | Registros atipicos com degree e referencias |
| output/knn.csv | CSV BRL | Saida operacional |
| src/models/artifacts/knn.joblib | joblib lz4 | Modelo + metadados de features/embeddings |
| src/models/artifacts/knn_meta.json | JSON | Parametros, thresholds, drift e rastreabilidade |

**Padroes de serializacao aplicados:**
- Parquet: compressao snappy.
- joblib: compressao lz4.
- CSV: codificacao utf-8, separador ;, data dd/mm/aaaa e numeros no padrao brasileiro.

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
|---|---|---|---|
| id | str | Identificador do lancamento | Chave tecnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data do lancamento | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag binaria | 1 = anomalo |
| atipico_degree | float32 | Score do modelo | Maior = mais anomalo |
| avg | float | Media de referencia | Contextualizacao |
| median | float | Mediana de referencia | Contextualizacao robusta |

### 8.3 Contribuicao ao ensemble
- **Campo de voto:** atipico_knn
- **Campo de grau:** atipico_degree_knn
- **Direcao:** maior atipico_degree = maior anomalia.

## 9. Especificacao tecnica

### 9.1 Pipeline de execucao
1. Carrega train/test/score e valida colunas.
2. Carrega dicionarios IK e valida tokens/dimensoes.
3. Prepara base de treino, aplica cap e downsample.
4. Monta matriz: 7 escalares + embedding conta + embedding area.
5. Treina KNN e calcula threshold_train_model.
6. Calibra threshold_test_calibrated no painel_test.
7. Pontua painel_score em lotes (decision_function).
8. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold
- atipico_degree = decision_function(x)
- threshold_train_model = model.threshold_
- atipico = 1 quando atipico_degree > threshold_train_model

### 9.3 Features utilizadas (detalhamento)

| Feature | Tipo | Origem | Transformacao | Fill value |
|---|---|---|---|---|
| mont_mi_z ou mont_mi_wz | float | painel | float32 + clip FEATURE_ABS_CLIP | 0.0 |
| tipo_doc_hot | int/float | features.py | float32 | 0.0 |
| sin_data | float | features.py | float32 | 0.0 |
| cos_data | float | features.py | float32 | 0.0 |
| dias_ultimo | float | features.py | float32 | -1.0 |
| e_primeiro | int/float | features.py | float32 | 0.0 |
| log1p_var_median_3m | float | features.py | float32 | 0.0 |
| no_conta_5d_emb_* | float[] | dict_account_ik.json | lookup vetorial | vetor OOV |
| area_depto_emb_* | float[] | dict_unit_ik.json | lookup vetorial | vetor AUTO/OOV |

### 9.4 Uso do dicionario de embeddings IK
1. DICT_ACCOUNT_IK_PATH para no_conta_5d e DICT_UNIT_IK_PATH para area_depto.
2. OOV_TOKEN obrigatorio; AUTO_TOKEN herdado de OOV quando ausente.
3. Categoria nao mapeada usa vetor OOV.
4. area_depto vazia/nula normalizada para AUTO.
5. Erro em dimensoes inconsistentes ou category_to_vector ausente.

## 10. Logging e drift
1. execution log em 8 etapas com thresholds, rates e p95/max.
2. drift log com threshold_train_model, threshold_test_calibrated, contamination, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_knn.py | 8 | regra de score/sinal, calibracao, batch scoring, metadados e contratos de threshold |
| unit_tests/test_embedding_ik_regression.py | [VERIFICAR COM AUTOR] | regressao de embeddings IK no pipeline |

### 11.1 Como monitorar o desempenho do modelo
1. Executar os testes unitarios do modulo antes de promover nova versao de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variacao de volume de atipicos e drift_stats (quando disponivel) por periodo.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).



