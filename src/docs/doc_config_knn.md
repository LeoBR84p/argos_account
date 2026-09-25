# doc_config_knn.md

Última versão em: 29/03/2026

## Configuração - k-Nearest Neighbors (kNN)

### Contexto

Este grupo controla o detector kNN do PyOD, incluindo tamanho da vizinhanca, estrategia de score, algoritmo de busca, cap de treino, lote de inferencia e monitoramento de estabilidade de threshold.

### Parâmetros

#### KNN_N_NEIGHBORS = 20

**Intuição:** define o k da distância ao vizinho usada no score.
**Efeito de aumentar:** suaviza score local, reduz sensibilidade a ruido.
**Efeito de diminuir:** aumenta sensibilidade local, com maior variância.
**Premissa subjacente:** 20 e compromisso adequado entre robustez e detalhe local.
**Referência (ABNT):**
> PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.

#### KNN_CONTAMINATION = 0.0025

**Intuição:** taxa alvo de anomalias usada pelo modelo e pela calibração de threshold no test.
**Efeito de aumentar:** eleva volume de anomalias preditas.
**Efeito de diminuir:** torna classificação mais conservadora.
**Premissa subjacente:** 0,25% e valor padrão inicial; recalibracao posterior via analyze_contamination.py e set_contamination.py com critério de elbow.
**Referência (ABNT):**
> PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.

#### KNN_METHOD = "largest"

**Intuição:** define forma de agregação da distância para score de outlier.
**Efeito de aumentar/diminuir:** nao aplicavel (categorico); trocar metodo altera semantica do score.
**Premissa subjacente:** metodo largest atende critério de severidade por distância extrema.
**Referência (ABNT):**
> PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.

#### KNN_ALGORITHM = "ball_tree"

**Intuição:** algoritmo de busca de vizinhos para acelerar consultas.
**Efeito de aumentar/diminuir:** nao aplicavel (categorico); alternativas mudam custo de busca.
**Premissa subjacente:** ball_tree e adequado ao perfil de dimensionalidade e volume atual.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Nearest Neighbors. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/neighbors.html>. Acesso em: 15 mar. 2026.

#### KNN_N_JOBS = -1

**Intuição:** paralelismo para computo de vizinhos.
**Efeito de aumentar:** nao aplicavel acima de -1.
**Efeito de diminuir:** reduz uso de CPU, aumenta tempo.
**Premissa subjacente:** ambiente permite uso de todos os nucleos.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Parallelism and resource management, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026.

#### KNN_LEAF_SIZE = 30

**Intuição:** ajuste da estrutura tree para busca de vizinhos.
**Efeito de aumentar:** pode reduzir custo de construção e alterar custo de consulta.
**Efeito de diminuir:** pode aumentar custo de construção e melhorar consulta em alguns cenarios.
**Premissa subjacente:** 30 entrega bom equilibrio para o volume atual.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. KNeighbors interfaces, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html>. Acesso em: 15 mar. 2026.

#### KNN_SCORE_BATCH_SIZE = 250000

**Intuição:** tamanho de lote para inferencia no painel_score.
**Deduplicacao:** o lote e contado em linhas distintas da matriz (o score so pontua as linhas distintas e expande pelo inverso; resultado bit a bit identico).
**Efeito de aumentar:** menor overhead de loop e maior pico de memoria.
**Efeito de diminuir:** menor memoria por lote e maior overhead.
**Premissa subjacente:** 250k e ajuste operacional para throughput.
**Referência (ABNT):**
> Decisão de dominio - tuning empirico no ambiente local.

#### KNN_TRAINING_ROWS_CAP = 200000

**Intuição:** limite de linhas para treino do kNN.
**Efeito de aumentar:** melhor cobertura e maior custo de distância.
**Efeito de diminuir:** menor custo e possivel perda de representatividade.
**Premissa subjacente:** 200k foi adotado para manter custo de distância sob controle.
**Referência (ABNT):**
> Decisão de dominio - cap computacional para treino em escala.

#### KNN_RANDOM_STATE = 67 (= RANDOM_SEED)

**Intuição:** semente de reproducibilidade para downsample sob cap.
**Efeito de aumentar/diminuir:** altera amostragem, mantendo reproducibilidade quando fixo.
**Premissa subjacente:** rastreabilidade exige repetibilidade.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Controlling randomness, 2025. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026.

#### KNN_THRESHOLD_STABILITY_ALERT = 0.10

**Intuição:** limiar relativo para alerta de diferenca entre threshold de treino e threshold calibrado no test.
**Efeito de aumentar:** reduz alertas de instabilidade.
**Efeito de diminuir:** aumenta sensibilidade a variacoes de threshold.
**Premissa subjacente:** variacoes acima de 10% merecem atencao operacional.
**Referência (ABNT):**
> Decisão de dominio - regra de monitoramento interno no meta/log.

#### KNN_HOLDOUT_TEST_SAMPLE = 250000

**Intuição:** maximo de linhas do painel_test pontuadas pelo kNN auxiliar no diagnostico fora da amostra (amostra estratificada por periodo/no_conta_1d com KNN_RANDOM_STATE; <= 0 = painel inteiro). O auxiliar continua ajustado em ate KNN_TRAINING_ROWS_CAP linhas do painel_train.
**Efeito de aumentar:** diagnostico mais preciso, custo de distancias maior.
**Efeito de diminuir:** treino mais rapido, diagnostico mais ruidoso.
**Premissa subjacente:** e so diagnostico; modelo final, threshold de decisao e score nao dependem deste valor.
**Referência (ABNT):**
> Decisão de dominio - custo computacional do diagnostico fora da amostra.

#### KNN_BLOCK_SEARCH = True (constante local em src/models/_knn.py; centralizar em config.py)

**Intuição:** busca exata dos vizinhos do score por blocos de embedding (so avalia pares (consulta, treino) que podem ser vizinhos).
**Efeito:** graus bit a bit identicos ao decision_function do pyod; score ~9x (200k x 100k) a ~19x (1M x 100k) mais rapido no sintetico. False volta ao pyod.
**Premissa subjacente:** KNN_ALGORITHM = "brute" (euclidiano) e colunas de embedding no fim da matriz; fora disso o decision_function original e usado.

### Como modificar com segurança

- KNN_N_NEIGHBORS, KNN_METHOD, KNN_ALGORITHM, KNN_N_JOBS, KNN_LEAF_SIZE: exigem retreino do src/models/_knn.py.
- KNN_TRAINING_ROWS_CAP e KNN_RANDOM_STATE: alteram base de ajuste e podem mudar threshold/score.
- KNN_SCORE_BATCH_SIZE: altera estrategia de inferencia, requer reexecucao para novas saídas.
- KNN_THRESHOLD_STABILITY_ALERT: altera critério de alerta no meta/log sem mudar previsão direta.
- KNN_CONTAMINATION: nao entra no ajuste; aplicar com `python src/models/_knn.py --recalibrate` (sem retreino) antes do `--score-only`.
- KNN_HOLDOUT_TEST_SAMPLE: so muda o bloco holdout_diagnostics do meta (e o tempo de treino); modelo final, threshold e score nao mudam.
- Fluxo de contamination recomendado: iniciar com 0,25% (0.0025), analisar por src/analyze_contamination.py, aplicar novo valor com src/set_contamination.py (elbow) e reexecutar src/models/_knn.py.
