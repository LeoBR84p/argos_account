# doc_analyze_embedding.md

## 1. Identificacao
- **Arquivo:** analyze_embedding.py
- **Tipo:** Analise de dimensionalidade IK_EMBEDDING_DIM
- **Execucao tipica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo
Sugerir valor de IK_EMBEDDING_DIM com base em dois criterios: variancia explicada (SVD) e preservacao de vizinhanca (kNN overlap).

## 3. Metodologia
1. Construi perfis por entidade (contas e areas) com medias, desvios e frequencia.
2. Construi feature map binario do Isolation Kernel.
3. Avalia candidatos de k por:
   - criterio 1: cumvar (SVD)
   - criterio 2: overlap@10 no espaco comprimido
4. Determina elbow por criterio e consenso por entidade.
5. Recomenda IK_EMBEDDING_DIM global via max(elbow_contas, elbow_areas).

## 4. Entradas

| Fonte | Conteudo |
|---|---|
| painel_train.parquet | features escalares e chaves de conta/area |

## 5. Saidas

| Arquivo | Formato | Conteudo |
|---|---|---|
| src/analyze/embedding_size_analysis_<timestamp>.json | JSON | metricas por entidade e recomendacao |
| src/analyze/embedding_size_report_<timestamp>.html | HTML | graficos de variancia e overlap |
| src/analyze/embedding_decisions_template_<timestamp>.json | JSON | template para set_embedding.py |

## 6. Parametros principais
- IK_N_ESTIMATORS, IK_PSI, IK_RANDOM_STATE, IK_MIN_LANCAMENTOS.
- K_CANDIDATES para busca do cotovelo.
- KNN_SAMPLE_SIZE e KNN_NEIGHBORS para overlap.
- Criterios de aceitacao: cumvar >= 0.55 e overlap@10 >= 0.40.

## 7. Governanca
- Nao altera config.py.
- Recomenda valor; aplicacao ocorre em set_embedding.py.

## 8. Logging
- process_step: analyze_embedding - pipeline completo.

## 9. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_analyze_embedding.py | 8 | perfis, feature map IK, k efetivo, criterios de elbow e template de decisao |
