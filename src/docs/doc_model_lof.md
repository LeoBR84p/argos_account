# doc_model_lof.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_lof.py
- **Tipo:** Detector de anomalia por densidade local relativa (LOF)
- **Posicao no ensemble:** votante 4 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 35 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9), medido ainda com algorithm=ball_tree (antes da migracao para brute e do lookup vetorizado de embeddings; nao remedido) - AMD Ryzen 5 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar pontos com densidade local significativamente menor que a de seus vizinhos proximos no espaco de features com embeddings IK.

## 3. Fundamentação teórica

LOF compara densidade local de cada ponto com a densidade media da vizinhanca. Pontos menos densos que os vizinhos tendem a ser outliers.

No pipeline:

1. modelo usa LocalOutlierFactor com novelty=True.
2. atipico_degree = -score_samples.
3. threshold_degree = -offset_.
4. atipico = 1 quando atipico_degree > threshold_degree.

### 3.1 Intuição e Modelo Matemático (Didático)

LOF compara densidade local de um ponto com a densidade local dos seus vizinhos. A pergunta do algoritmo e: "este ponto esta em uma regiao muito mais rarefeita que o entorno imediato?"

Definições essenciais para um ponto $p$:

1. $k$-distance: distância ao $k$-esimo vizinho.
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

## 4. Adaptações para o contexto BNDES

1. RobustScaler aplicado apenas em log1p_var_median_3m.
2. Embeddings IK de conta/area combinados a features escalares.
3. Cap de treino com amostragem estratificada por período e no_conta_1d.
4. Enriquecimento de output com avg/median via dict_iqr.

## 5. Premissas adotadas

1. Estrutura de vizinhanca local e informativa para anomalia no painel.
2. Valor inicial de contamination e 0,25% (0.0025); o valor vigente em config.py (0.0352) resulta da calibração por elbow (secao 9.1.1).
3. Robusteza em log1p_var_median_3m melhora estabilidade local de distância.
4. painel_train e painel_test entram juntos no fit (painel_test nao e hold-out).

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_neighbors | 20 | LOF_N_NEIGHBORS | Escala local de densidade |
| contamination | 0.0352 | LOF_CONTAMINATION | Calibrado por elbow (valor inicial 0.0025) |
| novelty | True | LOF_NOVELTY | Inferencia em painel_score; False faz o fit falhar com ValueError |
| metric/p | minkowski / 2 | LOF_METRIC, LOF_P | Distância euclidiana |
| algorithm | 3 (brute) | LOF_ALGORITHM | Exato; ArgKmin do sklearn em lotes (d=27 > 15); codigo fora de {1,2,3} gera ValueError |
| n_jobs | N_JOBS (CONTABIL_N_JOBS, padrao 4) | LOF_N_JOBS | Limite de threads OpenMP/BLAS via threadpoolctl no fit e no score |
| leaf_size | 50 | LOF_LEAF_SIZE | So passado ao sklearn com algorithm auto/ball_tree; ignorado com brute |
| training_rows_cap | 1000000 | LOF_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | LOF_SCORE_BATCH_SIZE | Controle de memoria (matriz do score montada uma vez e fatiada) |
| random_state | 67 | LOF_RANDOM_STATE (= RANDOM_SEED) | Reprodutibilidade do downsample |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares + no_conta_5d + area_depto | Treino do LOF |
| painel_score.parquet | mesmas features + chaves de output | Inferencia |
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
| output/lof.parquet | Parquet snappy | Registros atipicos e degree |
| output/lof.csv | CSV BRL | Saída operacional |
| model_artifacts/lof.joblib | joblib lz4 | Modelo + scaler + metadados |
| model_artifacts/lof_meta.json | JSON | Parametros, scaling e rastreabilidade |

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

- **Campo de voto:** atipico_lof
- **Campo de grau:** atipico_degree_lof
- **Direção:** maior valor de atipico_degree indica maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline de execução

1. Carrega e valida paineis.
2. Carrega dicionarios IK.
3. Prepara treino e aplica cap estratificado.
4. Ajusta RobustScaler em log1p_var_median_3m.
5. Treina LOF.
6. Aplica score em lotes no painel_score.
7. Registra drift stats e threshold_degree.
8. Filtra atipicos e enriquece com referências (dict_iqr; fallback final = media/mediana globais do treino, na mesma coluna usada para mont_mi/sign).
9. Persiste modelo/meta/saídas.

### 9.1.2 Modo score-only

- Execução: `python src/models/_lof.py --score-only` (sem a flag, `main()` executa treino + score como antes).
- Le SOMENTE painel_score, model_artifacts/lof.joblib, lof_meta.json, dict_iqr.json e os dicionarios IK; nao le painel_train/painel_test e nao recalcula threshold nem scaler.
- Exige artefato treinado com `score_only_schema_version >= 1` (payload e meta com `threshold_degree = -offset_`, `global_avg`, `global_median`, `reference_base_column`, `training_rows_fit`); artefato antigo gera `RuntimeError` pedindo retreino. Divergencia de `feature_names`, `embedding_sizes` ou `scalar_features` entre artefato e painel/dicionarios gera `ValueError`.
- Nao altera nada em model_artifacts/; grava apenas output/lof.csv, output/lof.parquet, pipeline_log.jsonl (etapas `score-only k/6 - ...`) e drift_monitor.jsonl (`stage = "score_only"`).
- Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.
- Valores nao finitos em threshold/estatisticas globais/scaling fazem o treino falhar antes de persistir (meta gravado com `allow_nan=False`).

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Execução inicial com contamination padrão de 0,25% (0.0025).
2. Análise posterior por src/analyze_contamination.py.
3. Ajuste persistido por src/set_contamination.py com base no elbow.
4. Reexecucao de src/models/_lof.py com contamination atualizado.

### 9.2 Sinal e threshold

- atipico_degree = -score_samples(x).
- threshold_degree = -offset_.
- atipico = 1 quando atipico_degree > threshold_degree.

### 9.3 Features utilizadas (detalhamento)

| Feature | Tipo | Origem no painel | Transformacao no modelo | Fill value |
| --- | --- | --- | --- | --- |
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
    1. OOV_TOKEN obrigatório.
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

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_lof.py | 31 | normalização (escalar e vetorizada), embeddings (lookup vetorizado vs implementacao anterior), scaler robusto, algoritmo, downsample (identico a implementacao anterior), score em lotes, CSV BRL, persistencia (chaves score-only, rejeicao de valores nao finitos), score_pipeline e despacho de main |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
