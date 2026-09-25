# doc_config_lof.md

Última versão em: 29/03/2026

## Configuração - Local Outlier Factor (LOF)

### Contexto

Este grupo controla o detector LOF com inferencia novelty, incluindo vizinhanca, métrica de distância, algoritmo de busca, cap de treino e lote de score.

### Parâmetros

#### LOF_N_NEIGHBORS = 20

**Intuição:** número de vizinhos usados para densidade local.
**Efeito de aumentar:** suaviza score local e reduz sensibilidade a ruido pontual.
**Efeito de diminuir:** aumenta sensibilidade local, com mais variância.
**Premissa subjacente:** 20 vizinhos e compromisso operacional para o painel atual.
**Referência (ABNT):**
> BREUNIG, Markus M. et al. LOF: Identifying density-based local outliers. SIGMOD, 2000. Disponivel em: <https://dl.acm.org/doi/10.1145/342009.335388>. Acesso em: 15 mar. 2026.

#### LOF_CONTAMINATION = 0.0025

**Intuição:** taxa alvo de anomalias para calibração de offset interno.
**Efeito de aumentar:** maior volume de anomalias.
**Efeito de diminuir:** classificação mais conservadora.
**Premissa subjacente:** 0,25% e valor padrão inicial; depois pode ser recalibrado por analyze_contamination.py e set_contamination.py com base em elbow.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. LocalOutlierFactor. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html>. Acesso em: 15 mar. 2026.

#### LOF_NOVELTY = True

**Intuição:** habilita modo de inferencia em dados nao vistos via score_samples.
**Efeito de aumentar:** nao aplicavel (booleano).
**Efeito de diminuir:** desabilita fluxo de inferencia de novidade.
**Premissa subjacente:** pipeline precisa treinar em train/test e pontuar score separadamente.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. LocalOutlierFactor. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html>. Acesso em: 15 mar. 2026.

#### LOF_METRIC = "minkowski"

**Intuição:** métrica base de distância do LOF.
**Efeito de aumentar/diminuir:** nao aplicavel (categorico); trocas mudam geometria de vizinhanca.
**Premissa subjacente:** minkowski com p=2 (euclidiana) e consistente com stack atual.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Distance metrics. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.distance_metrics.html>. Acesso em: 15 mar. 2026.

#### LOF_P = 2

**Intuição:** expoente da métrica Minkowski (p=2 equivale a euclidiana).
**Efeito de aumentar:** aproxima métrica de Chebyshev para p alto.
**Efeito de diminuir:** para p=1, aproxima Manhattan.
**Premissa subjacente:** p=2 atende comportamento esperado de distância no espaco atual.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. LocalOutlierFactor. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html>. Acesso em: 15 mar. 2026.

#### LOF_ALGORITHM = 2

**Intuição:** seletor interno para algoritmo de busca (1=auto, 2=ball_tree, 3=brute).
**Efeito de aumentar/diminuir:** altera estrategia de busca e custo computacional.
**Premissa subjacente:** ball_tree foi escolhido para o perfil atual de dados.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Nearest Neighbors algorithms. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/neighbors.html>. Acesso em: 15 mar. 2026.

#### LOF_N_JOBS = -1

**Intuição:** paralelismo no processamento de vizinhos.
**Efeito de aumentar:** nao aplicavel acima de -1.
**Efeito de diminuir:** reduz uso de CPU, aumenta tempo.
**Premissa subjacente:** ambiente suporta paralelismo maximo.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Parallelism and resource management. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026.

#### LOF_LEAF_SIZE = 50

**Intuição:** tamanho de folha do ball_tree.
**Uso efetivo:** so afeta arvores; o meta registra `leaf_size` apenas quando o sklearn usou arvore no ajuste (`parameters.algorithm_effective` = kd_tree/ball_tree). Com LOF_ALGORITHM = 1 (auto) e d = 21 > 15 o sklearn usa brute e o leaf_size nao aparece no meta.
**Efeito de aumentar:** pode reduzir custo de construção e alterar custo de consulta.
**Efeito de diminuir:** pode aumentar custo de construção e reduzir custo de consulta em alguns cenarios.
**Premissa subjacente:** 50 oferece desempenho adequado no ambiente atual.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. LocalOutlierFactor. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html>. Acesso em: 15 mar. 2026.

#### LOF_TRAINING_ROWS_CAP = 1000000

**Intuição:** limite de linhas para treino do LOF.
**Efeito de aumentar:** mais cobertura, maior custo.
**Efeito de diminuir:** menor custo, potencial perda de representatividade.
**Premissa subjacente:** cap + amostragem estratificada preservam viabilidade operacional.
**Referência (ABNT):**
> Decisão de dominio - cap computacional com estratificacao por período/no_conta_1d.

#### LOF_SCORE_BATCH_SIZE = 250000

**Intuição:** tamanho de lote para score em painel_score.
**Deduplicacao:** o lote e contado em linhas distintas da matriz (o score so pontua as linhas distintas e expande pelo inverso; resultado bit a bit identico).
**Efeito de aumentar:** menos iteracoes, maior memoria.
**Efeito de diminuir:** menor memoria, maior overhead.
**Premissa subjacente:** 250k e ajuste operacional para throughput.
**Referência (ABNT):**
> Decisão de dominio - ajuste empirico para ambiente local.

#### LOF_RANDOM_STATE = 67

**Intuição:** semente para reproducibilidade de amostragem no cap de treino.
**Efeito de aumentar/diminuir:** muda sequência pseudoaleatoria de downsample.
**Premissa subjacente:** reproducibilidade de treino e auditoria.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Controlling randomness. scikit-learn, 2025. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026.

#### LOF_HOLDOUT_TRAIN_CAP = 200000 e LOF_HOLDOUT_TEST_SAMPLE = 250000

**Intuição:** tamanho das amostras do diagnostico fora da amostra: linhas do painel_train no ajuste do LOF auxiliar e linhas do painel_test pontuadas por ele (amostra estratificada por periodo/no_conta_1d com LOF_RANDOM_STATE; <= 0 = sem amostragem).
**Efeito de aumentar:** diagnostico mais preciso (threshold_test_calibrated/anomaly_rate_test), custo quadratico maior (o brute compara cada linha pontuada com todas as de ajuste).
**Efeito de diminuir:** treino mais rapido, diagnostico mais ruidoso.
**Premissa subjacente:** e so diagnostico; modelo final, threshold de decisao e score nao dependem destes valores. Na base real o diagnostico com o painel inteiro (1M x 2,5M) levava ~2h50 do treino.
**Referência (ABNT):**
> Decisão de dominio - custo computacional do diagnostico fora da amostra.

#### LOF_BLOCK_SEARCH = True (constante local em src/models/_lof.py; centralizar em config.py)

**Intuição:** busca exata dos vizinhos do score por blocos de embedding (so avalia pares (consulta, treino) que podem ser vizinhos).
**Efeito:** mesmos vizinhos do brute; diferenca <= 4 ulp float32 no grau, sem mudar flags; score 3-8x mais rapido no sintetico (200k x 100k: 7,9x). False volta ao `score_samples` do sklearn.
**Premissa subjacente:** LOF_ALGORITHM = 3 (brute euclidiano) e colunas de embedding no fim da matriz; fora disso o score_samples original e usado.

### Como modificar com segurança

- LOF_N_NEIGHBORS, LOF_NOVELTY, LOF_METRIC, LOF_P, LOF_ALGORITHM, LOF_N_JOBS, LOF_LEAF_SIZE: requer retreino de src/models/_lof.py.
- LOF_TRAINING_ROWS_CAP: altera população de ajuste e pode mudar threshold/score.
- LOF_SCORE_BATCH_SIZE: altera estrategia de inferencia, requer reexecucao para novas saídas.
- LOF_RANDOM_STATE: altera amostragem sob cap e pode alterar threshold.
- LOF_CONTAMINATION: nao entra no ajuste; aplicar com `python src/models/_lof.py --recalibrate` (sem retreino) antes do `--score-only`.
- LOF_HOLDOUT_TRAIN_CAP / LOF_HOLDOUT_TEST_SAMPLE: so mudam o bloco holdout_diagnostics do meta (e o tempo de treino); modelo final, threshold e score nao mudam.
- Fluxo de contamination recomendado: executar inicialmente com 0,25% (0.0025), rodar src/analyze_contamination.py, aplicar em src/set_contamination.py (elbow) e reexecutar src/models/_lof.py.
