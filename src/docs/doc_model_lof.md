# doc_model_lof.md

## 1. Identificacao
- **Arquivo:** _lof.py
- **Tipo:** Detector de anomalia por densidade local relativa (LOF)
- **Posicao no ensemble:** votante 4 de 15 elegiveis (catalogo com 16 modelos; Benford padrao e check estrutural)
- **Execucao tipica:** 35 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Detectar pontos com densidade local significativamente menor que a de seus vizinhos proximos no espaco de features com embeddings IK.

## 3. Fundamentacao teorica
LOF compara densidade local de cada ponto com a densidade media da vizinhanca. Pontos menos densos que os vizinhos tendem a ser outliers.

No pipeline:
1. modelo usa LocalOutlierFactor com novelty=True.
2. atipico_degree = -score_samples.
3. threshold_degree = -offset_.
4. atipico = 1 quando atipico_degree > threshold_degree.

### 3.1 Intuicao e Modelo Matematico (Didatico)
LOF compara densidade local de um ponto com a densidade local dos seus vizinhos. A pergunta do algoritmo e: "este ponto esta em uma regiao muito mais rarefeita que o entorno imediato?"

Definicoes essenciais para um ponto $p$:
1. $k$-distance: distancia ao $k$-esimo vizinho.
2. Reachability distance para vizinho $o$:
$$
reach\_k(p,o)=\max\{k\text{-distance}(o),\ d(p,o)\}
$$
3. Densidade local (LRD):
$$
LRD\_k(p)=\left(\frac{1}{|N_k(p)|}\sum_{o\in N_k(p)} reach\_k(p,o)\right)^{-1}
$$
4. Fator LOF:
$$
LOF\_k(p)=\frac{1}{|N_k(p)|}\sum_{o\in N_k(p)}\frac{LRD\_k(o)}{LRD\_k(p)}
$$
Se $LOF\_k(p)\gg 1$, o ponto e localmente anomalo. No projeto, esse conceito e convertido para um degree monotonicamente crescente em anomalia.

## 4. Adaptacoes para o contexto BNDES
1. RobustScaler aplicado apenas em log1p_var_median_3m.
2. Embeddings IK de conta/area combinados a features escalares.
3. Cap de treino com amostragem estratificada por periodo e no_conta_1d.
4. Enriquecimento de output com avg/median via dict_iqr.

## 5. Premissas adotadas
1. Estrutura de vizinhanca local e informativa para anomalia no painel.
2. Valor inicial de contamination e 0,25%.
3. Robusteza em log1p_var_median_3m melhora estabilidade local de distancia.

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| n_neighbors | 20 | LOF_N_NEIGHBORS | Escala local de densidade |
| contamination | 0.0025 | LOF_CONTAMINATION | Calibracao inicial de offset |
| novelty | True | LOF_NOVELTY | Inferencia em painel_score |
| metric/p | minkowski / 2 | LOF_METRIC, LOF_P | Distancia euclidiana |
| algorithm | 2 (ball_tree) | LOF_ALGORITHM | Busca eficiente de vizinhos |
| n_jobs | -1 | LOF_N_JOBS | Paralelismo |
| leaf_size | 50 | LOF_LEAF_SIZE | Ajuste do ball_tree |
| training_rows_cap | 1000000 | LOF_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | LOF_SCORE_BATCH_SIZE | Controle de memoria |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| painel_train.parquet + painel_test.parquet | 7 escalares + no_conta_5d + area_depto | Treino do LOF |
| painel_score.parquet | mesmas features + chaves de output | Inferencia |
| dict_account_ik.json / dict_unit_ik.json | category_to_vector | Embeddings IK |
| dict_iqr.json | avg/median por grupo/fallback | Contexto de referencia |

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
| output/lof.parquet | Parquet snappy | Registros atipicos e degree |
| output/lof.csv | CSV BRL | Saida operacional |
| src/models/artifacts/lof.joblib | joblib lz4 | Modelo + scaler + metadados |
| src/models/artifacts/lof_meta.json | JSON | Parametros, scaling e rastreabilidade |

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
| atipico | int8 | Flag binaria | 1 = anomalo pelo threshold |
| atipico_degree | float32 | Grau de anomalia | Maior = mais anomalo |
| avg | float | Media de referencia | Contextualizacao |
| median | float | Mediana de referencia | Contextualizacao robusta |

### 8.3 Contribuicao ao ensemble
- **Campo de voto:** atipico_lof
- **Campo de grau:** atipico_degree_lof
- **Direcao:** maior valor de atipico_degree indica maior anomalia.

## 9. Especificacao tecnica

### 9.1 Pipeline de execucao
1. Carrega e valida paineis.
2. Carrega dicionarios IK.
3. Prepara treino e aplica cap estratificado.
4. Ajusta RobustScaler em log1p_var_median_3m.
5. Treina LOF.
6. Aplica score em lotes no painel_score.
7. Registra drift stats e threshold_degree.
8. Enriquece com referencias e filtra atipicos.
9. Persiste modelo/meta/saidas.

### 9.1.1 Fluxo de calibracao de contamination na rodada
1. Execucao inicial com contamination padrao de 0,25% (0.0025).
2. Analise posterior por src/analyze_contamination.py.
3. Ajuste persistido por src/set_contamination.py com base no elbow.
4. Reexecucao de src/models/_lof.py com contamination atualizado.

### 9.2 Sinal e threshold
- atipico_degree = -score_samples(x).
- threshold_degree = -offset_.
- atipico = 1 quando atipico_degree > threshold_degree.

### 9.3 Features utilizadas (detalhamento)

| Feature | Tipo | Origem no painel | Transformacao no modelo | Fill value |
|---|---|---|---|---|
| mont_mi_z ou mont_mi_wz | float | painel_score / fallback treino | convertido para float32 e clipped por FEATURE_ABS_CLIP | 0.0 |
| tipo_doc_hot | int/float | features.py | convertido para float32 | 0.0 |
| sin_data | float | features.py | convertido para float32 | 0.0 |
| cos_data | float | features.py | convertido para float32 | 0.0 |
| dias_ultimo | float | features.py | convertido para float32 | -1.0 |
| e_primeiro | int/float | features.py | convertido para float32 | 0.0 |
| log1p_var_median_3m | float | features.py | RobustScaler (center/scale) antes do fit/score | 0.0 |
| no_conta_5d_emb_* | float[] | dict_account_ik.json | lookup vetorial por categoria | vetor OOV |
| area_depto_emb_* | float[] | dict_unit_ik.json | lookup vetorial por categoria | vetor AUTO/OOV |

Notas operacionais:
1. O LOF usa 7 escalares + embeddings de conta e area na matriz final.
2. Apenas log1p_var_median_3m recebe RobustScaler explicitamente no pipeline do modelo.

### 9.4 Uso do dicionario de embeddings IK
1. Dicionarios carregados:
	1. DICT_ACCOUNT_IK_PATH para no_conta_5d.
	2. DICT_UNIT_IK_PATH para area_depto.
2. Estrutura esperada: category_to_vector com vetores de dimensao fixa.
3. Tokens e fallback:
	1. OOV_TOKEN obrigatorio.
	2. AUTO_TOKEN herdado de OOV_TOKEN quando ausente.
	3. categoria nao mapeada usa OOV_TOKEN.
	4. area_depto vazia/nula e normalizada para AUTO_TOKEN.
4. Validacoes:
	1. erro em dimensoes inconsistentes entre tokens.
	2. erro se category_to_vector estiver ausente.

## 10. Logging e drift
1. execution log em 9 etapas.
2. drift log com contamination, threshold_degree, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_lof.py | 8 | normalizacao, embeddings, scaler robusto, algoritmo, downsample e estatisticas |

### 11.1 Como monitorar o desempenho do modelo
1. Executar os testes unitarios do modulo antes de promover nova versao de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variacao de volume de atipicos e drift_stats (quando disponivel) por periodo.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).



