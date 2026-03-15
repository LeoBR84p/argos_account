# doc_config_isoforest.md
## Configuracao — Isolation Forest

### Contexto
Este grupo controla treinamento, amostragem, paralelismo e inferencia batch do detector Isolation Forest baseado em embeddings IK + features escalares.

### Parametros

#### ISOFOR_N_ESTIMATORS = 200
**Intuicao:** numero de arvores do ensemble.
**Efeito de aumentar:** maior estabilidade estatistica, com custo maior de treino/score.
**Efeito de diminuir:** menor custo, com maior variancia dos scores.
**Premissa subjacente:** 200 arvores equilibram robustez e custo para o volume atual.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_CONTAMINATION = 0.0025
**Intuicao:** proporcao esperada de anomalias usada para calibrar offset/threshold interno.
**Efeito de aumentar:** classificador tende a marcar mais anomalias.
**Efeito de diminuir:** classificador tende a ser mais conservador.
**Premissa subjacente:** 0,25% e o valor padrao de partida da rodada; apos execucao inicial, o parametro pode ser recalibrado via analyze_contamination.py e set_contamination.py com base em analise de elbow.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_MAX_SAMPLES = 100000
**Intuicao:** tamanho de subamostra por arvore no fit.
**Efeito de aumentar:** cada arvore enxerga mais diversidade, com maior custo.
**Efeito de diminuir:** reduz custo por arvore, podendo perder representatividade.
**Premissa subjacente:** 100k evita amostra muito pequena do modo auto sob cap de treino.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_BOOTSTRAP = False
**Intuicao:** controla reposicao na amostragem de cada arvore.
**Efeito de aumentar (True):** permite repeticao de exemplos por arvore.
**Efeito de diminuir (False):** amostragem sem reposicao por arvore.
**Premissa subjacente:** sem bootstrap preserva diversidade suficiente no contexto atual.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_RANDOM_STATE = 42
**Intuicao:** semente para reproducibilidade de amostragens e arvores.
**Efeito de aumentar/diminuir:** altera sequencia aleatoria sem mudar capacidade intrinseca do algoritmo.
**Premissa subjacente:** reproducibilidade e requisito de auditoria.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Controlling randomness. scikit-learn Common pitfalls, 2025. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026.

#### ISOFOR_N_JOBS = -1
**Intuicao:** paralelismo interno no fit usando todos os nucleos disponiveis.
**Efeito de aumentar:** nao aplicavel acima de -1 no scikit-learn.
**Efeito de diminuir:** limita threads e reduz uso de CPU.
**Premissa subjacente:** ambiente de execucao comporta paralelismo maximo no treino.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Parallelism, resource management, and configuration. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_TRAINING_ROWS_CAP = 1000000
**Intuicao:** limite superior de linhas para ajuste do modelo.
**Efeito de aumentar:** melhora cobertura do treino com maior custo de memoria/tempo.
**Efeito de diminuir:** acelera ajuste com risco de perda de representatividade.
**Premissa subjacente:** acima de 1M usa downsample estratificado para manter operacao viavel.
**Referencia (ABNT):**
> Decisao de dominio. Cap definido para controlar custo computacional com preservacao de estratos temporais e de conta. Referencia mais proxima: SCIKIT-LEARN DEVELOPERS. Scaling strategies: computational performance. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/computational_performance.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_SCORE_BATCH_SIZE = 250000
**Intuicao:** tamanho de lote de inferencia para score_samples no painel_score.
**Efeito de aumentar:** menos iteracoes e maior pico de memoria.
**Efeito de diminuir:** menor memoria por lote e maior overhead de loop.
**Premissa subjacente:** 250k equilibra throughput e memoria para o ambiente alvo.
**Referencia (ABNT):**
> Decisao de dominio. Valor definido empiricamente para throughput/memoria no pipeline local. Referencia mais proxima: NUMPY DEVELOPERS. numpy.ndarray. NumPy Reference, 2025. Disponivel em: <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_FEATURE_COLUMNS = [9 features]
**Intuicao:** conjunto declarativo das features base do modelo (escalares + categorias fonte de embedding).
**Efeito de aumentar:** pode melhorar separacao, mas aumenta dimensionalidade e ruido.
**Efeito de diminuir:** simplifica modelo com possivel perda de sinal.
**Premissa subjacente:** colunas escolhidas cobrem magnitude, tempo, recorrencia e contexto categorial.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Feature engineering and selection. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/feature_selection.html>. Acesso em: 15 mar. 2026.

### Como modificar com seguranca
- ISOFOR_N_ESTIMATORS, ISOFOR_CONTAMINATION, ISOFOR_MAX_SAMPLES, ISOFOR_BOOTSTRAP, ISOFOR_RANDOM_STATE, ISOFOR_N_JOBS: requer retreino de src/models/_isoforest.py e regeneracao de saidas/modelo/meta.
- ISOFOR_TRAINING_ROWS_CAP: altera populacao de ajuste e pode mudar threshold e distribuicao de degree; requer retreino completo do isoforest.
- ISOFOR_SCORE_BATCH_SIZE: altera apenas estrategia de inferencia; requer reexecucao de src/models/_isoforest.py para novas saidas.
- ISOFOR_FEATURE_COLUMNS: qualquer mudanca exige revisar _prepare_model_matrix em src/models/_isoforest.py para manter consistencia entre declaracao e matriz real.
- Fluxo recomendado para contamination: executar primeiro com valor padrao 0,25% (0.0025), depois rodar src/analyze_contamination.py, aplicar ajuste com src/set_contamination.py (elbow) e reexecutar src/models/_isoforest.py.
