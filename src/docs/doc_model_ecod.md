# doc_model_ecod.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_ecod.py
- **Tipo:** Detector de anomalia por distribuição empirica (ECOD)
- **Posicao no ensemble:** votante 6 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Detectar observacoes com baixa probabilidade empirica nas caudas das features escalares do painel.

## 3. Fundamentação teórica

ECOD usa funções de distribuição acumulada empirica por feature para estimar raridade de cada ponto, sem assumir forma parametrica gaussiana.

No pipeline:

- atipico_degree = decision_function(x)
- threshold_degree = model.threshold_
- atipico = 1 quando atipico_degree > threshold_degree

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.ecod.ECOD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.ecod.ECOD>. Acesso em: 15 mar. 2026.
- NIST/SEMATECH. e-Handbook of Statistical Methods - Empirical Distribution Function. Disponivel em: <https://www.itl.nist.gov/div898/handbook/>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

ECOD e um metodo nao parametrico: ele nao assume distribuição normal, t de Student etc. Em vez disso, usa a distribuição empirica observada em cada feature.

Para uma feature $X_j$, calcula-se a CDF empirica $\hat{F}_j(x_j)$. A raridade de cauda pode ser representada por:
$$
r_j(x)=\min\{\hat{F}_j(x_j),\ 1-\hat{F}_j(x_j)\}
$$
Valores pequenos de $r_j$ indicam que $x_j$ esta perto de uma cauda. O score multivariado agrega essas raridades ao longo das features para produzir um degree final.

Intuição: um ponto pode nao ser extremo em media/desvio global, mas pode ser extremo em uma ou mais caudas marginais; ECOD captura isso de forma robusta e rápida.

## 4. Adaptações para o contexto BNDES

1. Uso exclusivo de 7 features escalares (sem embeddings).
2. Exclusao automática de features com variância zero.
3. Score em lotes para controle de memoria.
4. Enriquecimento de saída com avg/median via dict_iqr.

## 5. Premissas adotadas

1. Caudas empiricas das features capturam anomalia operacional.
2. O valor inicial de contamination e 0,25% (0.0025).
3. Treino sob cap preserva representatividade mínima.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0025 | ECOD_CONTAMINATION | taxa alvo inicial |
| n_jobs | -1 | ECOD_N_JOBS | paralelismo |
| training_rows_cap | 1000000 | ECOD_TRAINING_ROWS_CAP | custo controlado |
| score_batch_size | 250000 | ECOD_SCORE_BATCH_SIZE | memoria/throughput |
| random_state | 71 | ECOD_RANDOM_STATE | reproducibilidade |
| zero_variance_epsilon | 1e-12 | ECOD_ZERO_VARIANCE_EPSILON | estabilidade numerica |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com 0,25% (0.0025).
2. Rodar src/analyze_contamination.py.
3. Aplicar com src/set_contamination.py.
4. Reexecutar src/models/_ecod.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m | Treino |
| painel_score.parquet | mesmas features + campos base | Inferencia |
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
| output/ecod.parquet | Parquet snappy | Registros atipicos com degree |
| output/ecod.csv | CSV BRL | Saída operacional |
| model_artifacts/ecod.joblib | joblib lz4 | Modelo + metadados de features ativas |
| model_artifacts/ecod_meta.json | JSON | Parametros, threshold e drift |

**Padroes de serializacao aplicados:** parquet snappy, joblib lz4, CSV BRL (utf-8, ;, data e número BR).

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
| atipico_degree | float32 | Score ECOD | Maior = mais anomalo |
| avg | float | Media de referência | Contextualizacao |
| median | float | Mediana de referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_ecod
- **Campo de grau:** atipico_degree_ecod
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas.
2. Concatena train+test, prepara chaves e cap de treino.
3. Monta matriz escalar e remove colunas de variância zero.
4. Treina ECOD e obtém threshold_degree.
5. Pontua painel_score em lotes.
6. Loga drift stats (all/anomalies).
7. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Features utilizadas

- mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Fill values: 0.0 (geral) e -1.0 para dias_ultimo.
- Sem uso de embeddings neste modelo.

## 10. Logging e drift

- execution log em 9 etapas.
- drift log com threshold_degree, contamination, score_rows, anomaly_rows e contagem de features ativas/excluidas.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_ecod.py | 7 | matriz escalar, clipping, exclusao de variância zero, score em lote, downsample e persistência de metadados |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_ecod.py --score-only` carrega `model_artifacts/ecod.joblib` + `ecod_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/ecod.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 1` no meta, com `global_avg`, `global_median` e o threshold persistidos). Artefato antigo gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k ecod` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models ecod,... [--score-only]` (ver README, passo 16).
