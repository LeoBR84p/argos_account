# doc_model_eif.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_eif.py
- **Tipo:** Detector de anomalia por isolamento com hiperplanos aleatorios (EIF)
- **Posicao no ensemble:** votante 3 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 35 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/8 ate fim da etapa 8/8) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar registros raros no espaco de features com uma variante do Isolation Forest que utiliza hiperplanos de orientacao aleatoria, aumentando sensibilidade a estruturas nao alinhadas aos eixos.

## 3. Fundamentação teórica

O EIF calcula profundidades de isolamento em arvores formadas por cortes em hiperplanos aleatorios. A implementacao usa media de path length por amostra, converte para anomaly score e depois para decision function.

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

1. Implementacao propria em Python/NumPy (classe ExtendedIsolationForest + EIFTree), sem dependencia de pacote externo EIF.
2. Uso de embeddings IK para conta e area combinados com 7 features escalares.
3. Calibração adicional de threshold no painel_test e alerta de estabilidade relativa.
4. Enriquecimento de saída com medias/medianas de referência via dict_iqr.

## 5. Premissas adotadas

1. Train/test refletem comportamento normal suficiente para ajuste e calibração.
2. O valor inicial de contamination e 0,25% (0.0025).
3. Tokenizacao OOV/AUTO para embeddings representa categorias novas/ausentes sem quebrar inferencia.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_estimators | 200 | EIF_N_ESTIMATORS | Estabilidade estatística do ensemble |
| max_samples | 256 | EIF_MAX_SAMPLES | Custo/robustez por arvore |
| max_depth | 8 | EIF_MAX_DEPTH | Controle de granularidade de isolamento |
| contamination | 0.0025 | EIF_CONTAMINATION | Taxa alvo inicial de anomalias |
| score_batch_size | 250000 | EIF_SCORE_BATCH_SIZE | Controle de memoria no score |
| training_rows_cap | 1000000 | EIF_TRAINING_ROWS_CAP | Cap de treino |
| random_state | 97 | EIF_RANDOM_STATE | Reproducibilidade |
| threshold_stability_alert | 0.10 | EIF_THRESHOLD_STABILITY_ALERT | Alerta de estabilidade |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m, no_conta_5d, area_depto | Treino e calibração de threshold |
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
| model_artifacts/eif.joblib | joblib lz4 | Modelo + metadados de features/embeddings |
| model_artifacts/eif_meta.json | JSON | Parametros, thresholds, drift e notas técnicas |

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

1. Carrega paineis train/test/score.
2. Valida colunas obrigatorias.
3. Carrega dicionarios IK.
4. Prepara treino com downsample quando necessario.
5. Treina EIF e calcula threshold por quantil de contamination no treino.
6. Calibra threshold no painel_test e mede delta relativo.
7. Faz score em lotes no painel_score e gera atipico_degree.
8. Enriquecimento, filtro de atipicos e persistência de artefatos.

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Executar inicialmente com contamination padrão de 0,25% (0.0025).
2. Rodar src/analyze_contamination.py para avaliar elbow.
3. Rodar src/set_contamination.py para persistir novo valor.
4. Reexecutar src/models/_eif.py com contamination recalibrada.

### 9.2 Matemática e threshold

- decision_function do modelo retorna sinal inverso do anomaly score.
- atipico_degree = -decision_function(x).
- threshold_decision no treino: quantil de q = EIF_CONTAMINATION.
- threshold_degree = -threshold_decision.
- regra final: atipico = 1 quando atipico_degree > threshold_degree.

### 9.3 Features utilizadas (detalhamento)

| Feature | Tipo | Origem no painel | Transformacao no modelo | Fill value |
| --- | --- | --- | --- | --- |
| mont_mi_z ou mont_mi_wz | float | painel_score / fallback treino | convertido para float32 e clipped por FEATURE_ABS_CLIP | 0.0 |
| tipo_doc_hot | int/float | features.py | convertido para float32 | 0.0 |
| sin_data | float | features.py | convertido para float32 | 0.0 |
| cos_data | float | features.py | convertido para float32 | 0.0 |
| dias_ultimo | float | features.py | convertido para float32 | -1.0 |
| e_primeiro | int/float | features.py | convertido para float32 | 0.0 |
| log1p_var_median_3m | float | features.py | convertido para float32 | 0.0 |
| no_conta_5d_emb_* | float[] | dict_account_ik.json | lookup vetorial por categoria | vetor OOV |
| area_depto_emb_* | float[] | dict_unit_ik.json | lookup vetorial por categoria | vetor AUTO/OOV |

Notas operacionais:

1. A matriz final concatena 7 features escalares + embedding de no_conta_5d + embedding de area_depto.
2. A saída de _prepare_model_matrix aplica np.nan_to_num e clip absoluto por FEATURE_ABS_CLIP antes do score.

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
- **Calibração:** threshold_test_calibrated no painel_test.
- **Alerta:** threshold_delta_rel > EIF_THRESHOLD_STABILITY_ALERT.

## 10. Logging e drift

1. execution log em 8 etapas, incluindo thresholds e taxas de anomalia.
2. drift log com stats_all/stats_anomalies e campos extra de threshold e contamination.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_eif.py | 8 | c_factor, arvores EIF, regra de score/threshold, meta obrigatória e consistencia de saída |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
