# doc_analyze_embedding.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/analyze_embedding.py
- **Tipo:** Análise de dimensionalidade IK_EMBEDDING_DIM
- **Execução típica:** não identificado no pipeline_log.jsonl atual

## 2. Objetivo

Sugerir valor de IK_EMBEDDING_DIM com base em dois critérios: variância explicada (SVD) e preservação de vizinhança (kNN overlap).

## 3. Metodologia

1. Constrói perfis por entidade (contas e áreas) com médias, desvios e frequência, sobre painel_train + painel_test (mesmas funções de train_embedding_ik.py): lê do parquet só as colunas usadas (schema validado) e usa a ordem canônica das entidades (sort, colunas ordenadas dentro da entidade), logo o feature map analisado não depende da ordem das linhas do painel e é o mesmo que o treino comprime.
2. Constrói feature map binário do Isolation Kernel com o mesmo psi efetivo do treino (`min(n, max(IK_PSI_MIN, round(IK_PSI·n)))` para fração). Mapa constante (todas as partições degeneradas) → `ValueError`.
3. Avalia candidatos de k por:
   - critério 1: cumvar (SVD)
   - critério 2: overlap@10 no espaço comprimido
4. Determina elbow por critério e consenso por entidade.
5. Recomenda IK_EMBEDDING_DIM global via max(elbow_contas, elbow_areas).

### 3.1 Racional do elbow (embedding)

O objetivo do elbow aqui não é apenas "compactar" o embedding, mas preservar qualidade estatística e geométrica ao mesmo tempo.

**Critério 1 - Variância explicada (SVD):**

- para cada `k` candidato, calcula `cumvar(k)`;
- também observa `delta(k)` (ganho marginal da componente k);
- usa `singular_normalized` e segunda diferença discreta para detectar o ponto de curvatura (cotovelo) na queda dos singulares;
- `elbow_k_variance` é o `k` candidato mais próximo desse ponto de curvatura.

Intuição:

- antes do cotovelo, cada nova componente ainda explica estrutura relevante;
- depois do cotovelo, o ganho marginal cai e tende a carregar mais ruído que sinal.

**Critério 2 - Preservação de vizinhança (kNN overlap):**

- compara vizinhos no espaço original IK vs espaço reduzido para cada `k`, com empates tratados como no treino (pertinência fracionária; ver doc_train_embedding_ik 6.2): distâncias iguais não geram overlap artificial e um mapa sem distâncias distintas produz overlap NaN;
- mede `overlap@10` (e também @5/@1 para diagnóstico);
- calcula `deltas_raw = diff(overlap@10)` entre ks consecutivos;
- suaviza `deltas_raw` com média móvel de 3 pontos;
- `elbow_k_knn` é o `k` onde esse ganho suavizado é máximo.

Intuição:

- o melhor ponto é onde a compressão ainda melhora significativamente a fidelidade local;
- após esse ponto, aumentar `k` traz pouco ganho de estrutura de vizinhança.

**Consenso por entidade (contas e áreas):**

- `elbow_consensus_entidade = max(elbow_k_variance, elbow_k_knn)`.

Racional do `max`:

- regra conservadora para evitar subdimensionamento;
- garante que nenhum dos dois critérios (global ou local) fique "apertado".

**Recomendação global final:**

- `IK_EMBEDDING_DIM = max(elbow_consensus_contas, elbow_consensus_areas)`.

Isso protege o pior caso entre as duas granularidades de negócio (conta e área), reduzindo risco de perda estrutural em produção.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| painel_train.parquet + painel_test.parquet | features escalares e chaves de conta/área |

## 5. Saídas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/analyze/embedding_size_analysis_{timestamp}.json | JSON | métricas por entidade e recomendação |
| output/analyze/embedding_size_report_{timestamp}.html | HTML | gráficos de variância e overlap |
| output/analyze/embedding_decisions_template_{timestamp}.json | JSON | template para set_embedding.py |

## 6. Parâmetros principais

- IK_N_ESTIMATORS, IK_PSI, IK_PSI_MIN, IK_RANDOM_STATE, IK_MIN_LANCAMENTOS.
- K_CANDIDATES para busca do cotovelo.
- KNN_SAMPLE_SIZE e KNN_NEIGHBORS para overlap.
- Critérios de aceitação: cumvar >= 0.55 e overlap@10 >= 0.40.

## 7. Governança

- Não altera config.py.
- Recomenda valor; aplicação ocorre em set_embedding.py.

## 8. Logging

- process_step: analyze_embedding - pipeline completo.
- Métricas abaixo do limiar no k recomendado: console + evento JSON `analyze_embedding - aviso`.

## 9. Testes disponíveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_analyze_embedding.py | 34 | perfis, feature map IK, k efetivo, critérios de elbow, overlap com empates, mapa degenerado → erro, template de decisão e feature map independente da ordem das linhas |
