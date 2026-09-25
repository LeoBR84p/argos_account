# doc_config_eif.md

Última versão em: 29/03/2026

## Configuração - Extended Isolation Forest (EIF)

### Contexto

Este grupo controla o detector EIF implementado localmente em Python/NumPy, incluindo contaminação, profundidade, amostragem, capacidade de treino, lote de score e alerta de estabilidade de threshold.

### Parâmetros

#### EIF_N_ESTIMATORS = 200

**Intuição:** número de arvores EIF no ensemble.
**Efeito de aumentar:** maior estabilidade de score, com maior custo.
**Efeito de diminuir:** menor custo, com maior variância.
**Premissa subjacente:** 200 oferece compromisso entre robustez e tempo de execução.
**Referência (ABNT):**
> HARIRI, Sahand; CARRASCO KIND, Matias; BRUNTON, Steven L. Extended Isolation Forest. IEEE Transactions on Knowledge and Data Engineering, 2021. Disponivel em: <https://ieeexplore.ieee.org/document/8888179>. Acesso em: 15 mar. 2026.

#### EIF_MAX_SAMPLES = 256

**Intuição:** tamanho da subamostra usada por arvore para isolamento.
**Efeito de aumentar:** mais representatividade por arvore e maior custo.
**Efeito de diminuir:** menor custo e mais ruido em arvores individuais.
**Premissa subjacente:** 256 segue pratica comum de iForest/EIF para custo controlado.
**Referência (ABNT):**
> LIU, Fei Tony; TING, Kai Ming; ZHOU, Zhi-Hua. Isolation Forest. 2008. Disponivel em: <https://ieeexplore.ieee.org/document/4781136>. Acesso em: 15 mar. 2026.

#### EIF_MAX_DEPTH = 8

**Intuição:** profundidade maxima de cada arvore EIF.
**Efeito de aumentar:** particoes mais finas e risco maior de sobreajuste local.
**Efeito de diminuir:** particoes mais rasas, com potencial perda de sensibilidade.
**Premissa subjacente:** profundidade 8 e suficiente para separar anomalias relevantes no espaco atual.
**Referência (ABNT):**
> HARIRI, Sahand; CARRASCO KIND, Matias; BRUNTON, Steven L. Extended Isolation Forest. IEEE Transactions on Knowledge and Data Engineering, 2021. Disponivel em: <https://ieeexplore.ieee.org/document/8888179>. Acesso em: 15 mar. 2026.

#### EIF_CONTAMINATION = 0.0025

**Intuição:** taxa alvo de anomalias usada para quantil de threshold.
**Efeito de aumentar:** aumenta volume de registros marcados como anomalia.
**Efeito de diminuir:** torna regra mais conservadora.
**Premissa subjacente:** 0,25% e valor padrão inicial; apos execução, o valor pode ser recalibrado por analyze_contamination.py e set_contamination.py com base em elbow.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Outlier detection. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/outlier_detection.html>. Acesso em: 15 mar. 2026.

#### EIF_SCORE_BATCH_SIZE = 250000

**Intuição:** tamanho de lote para inferencia no painel_score.
**Deduplicacao:** o lote e contado em linhas distintas da matriz (o score so pontua as linhas distintas e expande pelo inverso; resultado bit a bit identico).
**Efeito de aumentar:** menos iteracoes, maior pico de memoria.
**Efeito de diminuir:** menor memoria por lote, maior overhead.
**Premissa subjacente:** 250k equilibra throughput/memoria no ambiente de referência.
**Referência (ABNT):**
> Decisão de dominio - ajuste operacional de throughput e memoria. Referência proxima: NUMPY DEVELOPERS. NumPy Reference, 2025. Disponivel em: <https://numpy.org/doc/stable/>. Acesso em: 15 mar. 2026.

#### EIF_TRAINING_ROWS_CAP = 1000000

**Intuição:** limite superior de linhas para ajuste do EIF.
**Efeito de aumentar:** maior cobertura de treino com maior custo.
**Efeito de diminuir:** menor custo e potencial perda de representatividade.
**Premissa subjacente:** acima do cap, o downsample estratificado preserva sinal principal.
**Referência (ABNT):**
> Decisão de dominio - cap computacional para treino em escala. Referência proxima: SCIKIT-LEARN DEVELOPERS. Computational performance, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/computational_performance.html>. Acesso em: 15 mar. 2026.

#### EIF_RANDOM_STATE = 97

**Intuição:** semente de reproducibilidade do treino.
**Efeito de aumentar/diminuir:** muda sequência pseudoaleatoria, mantendo reproducibilidade para semente fixa.
**Premissa subjacente:** auditoria exige repetibilidade.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Controlling randomness. scikit-learn, 2025. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026.

#### EIF_THRESHOLD_STABILITY_ALERT = 0.10

**Intuição:** limiar relativo para alertar deslocamento de threshold entre treino e calibração em test.
**Efeito de aumentar:** reduz alertas de instabilidade.
**Efeito de diminuir:** aumenta sensibilidade a variação de threshold.
**Premissa subjacente:** variacoes acima de 10% merecem atencao operacional.
**Referência (ABNT):**
> Decisão de dominio - regra de monitoramento de estabilidade no pipeline.

### Como modificar com segurança

- EIF_N_ESTIMATORS, EIF_MAX_SAMPLES, EIF_MAX_DEPTH, EIF_RANDOM_STATE: requer retreino completo de src/models/_eif.py.
- EIF_SCORE_BATCH_SIZE: altera apenas estrategia de inferencia, requer reexecucao para novas saídas.
- EIF_TRAINING_ROWS_CAP: pode alterar threshold e distribuição de degree, requer retreino completo.
- EIF_THRESHOLD_STABILITY_ALERT: altera apenas critério de alerta no log/meta.
- Fluxo de contamination recomendado: executar primeiro com 0,25% (0.0025), depois rodar src/analyze_contamination.py, aplicar ajuste com src/set_contamination.py (elbow) e reexecutar src/models/_eif.py.
