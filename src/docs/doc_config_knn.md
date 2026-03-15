# doc_config_knn.md
## Configuracao - k-Nearest Neighbors (kNN)

### Contexto
Este grupo controla o detector kNN do PyOD, incluindo tamanho da vizinhanca, estrategia de score, algoritmo de busca, cap de treino, lote de inferencia e monitoramento de estabilidade de threshold.

### Parametros

#### KNN_N_NEIGHBORS = 20
**Intuicao:** define o k da distancia ao vizinho usada no score.
**Efeito de aumentar:** suaviza score local, reduz sensibilidade a ruido.
**Efeito de diminuir:** aumenta sensibilidade local, com maior variancia.
**Premissa subjacente:** 20 e compromisso adequado entre robustez e detalhe local.
**Referencia (ABNT):**
> PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.

#### KNN_CONTAMINATION = 0.0025
**Intuicao:** taxa alvo de anomalias usada pelo modelo e pela calibracao de threshold no test.
**Efeito de aumentar:** eleva volume de anomalias preditas.
**Efeito de diminuir:** torna classificacao mais conservadora.
**Premissa subjacente:** 0,25% e valor padrao inicial; recalibracao posterior via analyze_contamination.py e set_contamination.py com criterio de elbow.
**Referencia (ABNT):**
> PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.

#### KNN_METHOD = "largest"
**Intuicao:** define forma de agregacao da distancia para score de outlier.
**Efeito de aumentar/diminuir:** nao aplicavel (categorico); trocar metodo altera semantica do score.
**Premissa subjacente:** metodo largest atende criterio de severidade por distancia extrema.
**Referencia (ABNT):**
> PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.

#### KNN_ALGORITHM = "ball_tree"
**Intuicao:** algoritmo de busca de vizinhos para acelerar consultas.
**Efeito de aumentar/diminuir:** nao aplicavel (categorico); alternativas mudam custo de busca.
**Premissa subjacente:** ball_tree e adequado ao perfil de dimensionalidade e volume atual.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Nearest Neighbors. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/neighbors.html>. Acesso em: 15 mar. 2026.

#### KNN_N_JOBS = -1
**Intuicao:** paralelismo para computo de vizinhos.
**Efeito de aumentar:** nao aplicavel acima de -1.
**Efeito de diminuir:** reduz uso de CPU, aumenta tempo.
**Premissa subjacente:** ambiente permite uso de todos os nucleos.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Parallelism and resource management, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026.

#### KNN_LEAF_SIZE = 30
**Intuicao:** ajuste da estrutura tree para busca de vizinhos.
**Efeito de aumentar:** pode reduzir custo de construcao e alterar custo de consulta.
**Efeito de diminuir:** pode aumentar custo de construcao e melhorar consulta em alguns cenarios.
**Premissa subjacente:** 30 entrega bom equilibrio para o volume atual.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. KNeighbors interfaces, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html>. Acesso em: 15 mar. 2026.

#### KNN_SCORE_BATCH_SIZE = 250000
**Intuicao:** tamanho de lote para inferencia no painel_score.
**Efeito de aumentar:** menor overhead de loop e maior pico de memoria.
**Efeito de diminuir:** menor memoria por lote e maior overhead.
**Premissa subjacente:** 250k e ajuste operacional para throughput.
**Referencia (ABNT):**
> Decisao de dominio - tuning empirico no ambiente local.

#### KNN_TRAINING_ROWS_CAP = 200000
**Intuicao:** limite de linhas para treino do kNN.
**Efeito de aumentar:** melhor cobertura e maior custo de distancia.
**Efeito de diminuir:** menor custo e possivel perda de representatividade.
**Premissa subjacente:** 200k foi adotado para manter custo de distancia sob controle.
**Referencia (ABNT):**
> Decisao de dominio - cap computacional para treino em escala.

#### KNN_RANDOM_STATE = 103
**Intuicao:** semente de reproducibilidade para downsample sob cap.
**Efeito de aumentar/diminuir:** altera amostragem, mantendo reproducibilidade quando fixo.
**Premissa subjacente:** rastreabilidade exige repetibilidade.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Controlling randomness, 2025. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026.

#### KNN_THRESHOLD_STABILITY_ALERT = 0.10
**Intuicao:** limiar relativo para alerta de diferenca entre threshold de treino e threshold calibrado no test.
**Efeito de aumentar:** reduz alertas de instabilidade.
**Efeito de diminuir:** aumenta sensibilidade a variacoes de threshold.
**Premissa subjacente:** variacoes acima de 10% merecem atencao operacional.
**Referencia (ABNT):**
> Decisao de dominio - regra de monitoramento interno no meta/log.

### Como modificar com seguranca
- KNN_N_NEIGHBORS, KNN_CONTAMINATION, KNN_METHOD, KNN_ALGORITHM, KNN_N_JOBS, KNN_LEAF_SIZE: exigem retreino do src/models/_knn.py.
- KNN_TRAINING_ROWS_CAP e KNN_RANDOM_STATE: alteram base de ajuste e podem mudar threshold/score.
- KNN_SCORE_BATCH_SIZE: altera estrategia de inferencia, requer reexecucao para novas saidas.
- KNN_THRESHOLD_STABILITY_ALERT: altera criterio de alerta no meta/log sem mudar previsao direta.
- Fluxo de contamination recomendado: iniciar com 0,25% (0.0025), analisar por src/analyze_contamination.py, aplicar novo valor com src/set_contamination.py (elbow) e reexecutar src/models/_knn.py.
