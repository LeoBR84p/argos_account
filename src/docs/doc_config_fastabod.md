# doc_config_fastabod.md

Última versão em: 29/03/2026

## Configuração - FastABOD

### Contexto

Parametros do detector FastABOD (ABOD aproximado), com foco em vizinhanca local e controle de threshold de estabilidade.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| FABOD_CONTAMINATION | 0.0025 | taxa alvo inicial | maior -> mais atipicos | baseline operacional | PYOD DEVELOPERS. pyod.models.abod.ABOD. <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.abod.ABOD>. Acesso em: 15 mar. 2026. |
| FABOD_N_NEIGHBORS | 10 | tamanho da vizinhanca angular | maior -> score mais suave | equilibrio custo/sensibilidade | PYOD doc ABOD |
| FABOD_METHOD | fast | modo aproximado | reduz custo vs ABOD completo | viavel para volume alto | PYOD doc ABOD |
| FABOD_ALGORITHM | ball_tree | busca de vizinhos | melhora performance | adequado ao conjunto atual | scikit-learn Nearest Neighbors |
| FABOD_N_JOBS | -1 | paralelismo | menor -> menos CPU | all cores no ambiente | scikit-learn Parallelism |
| FABOD_LEAF_SIZE | 30 | ajuste da estrutura de busca | altera custo de consulta | tuning padrão do projeto | scikit-learn neighbors |
| FABOD_SCORE_BATCH_SIZE | 250000 | lote de score | maior -> maior memoria | throughput/memoria | Decisão de dominio |
| FABOD_TRAINING_ROWS_CAP | 20000 | cap de treino | maior -> custo muito elevado | ABOD e custoso em n grande | Decisão de dominio no config.py |
| FABOD_RANDOM_STATE | 107 | reproducibilidade | muda amostragem sob cap | rastreabilidade | scikit-learn randomness |
| FABOD_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de delta de threshold | maior -> menos alertas | governança operacional | Decisão de dominio |

### Como modificar com segurança

1. Qualquer alteracao em n_neighbors/method/algorithm/cap exige retreino em src/models/_fastabod.py.
2. Alteracao de contamination exige recalibracao pelo fluxo analyze/set_contamination.
3. Reexecutar score apos ajuste de batch size.
