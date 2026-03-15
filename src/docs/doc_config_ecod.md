# doc_config_ecod.md
## Configuracao - ECOD

### Contexto
Parametros do detector ECOD (Empirical Cumulative Distribution Outlier Detection), incluindo features escalares, cap de treino e controle numerico.

### Parametros

| Parametro | Valor | Intuicao | Efeito | Premissa | Referencia |
|---|---|---|---|---|---|
| ECOD_CONTAMINATION | 0.0025 | taxa alvo de anomalias | maior -> mais atipicos | valor inicial da rodada | PYOD DEVELOPERS. pyod.models.ecod.ECOD. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.ecod.ECOD>. Acesso em: 15 mar. 2026. |
| ECOD_N_JOBS | -1 | paralelismo | menor -> menor uso de CPU | ambiente suporta all cores | SCIKIT-LEARN DEVELOPERS. Parallelism. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026. |
| ECOD_TRAINING_ROWS_CAP | 1000000 | limite de treino | maior -> maior custo | cap para operacao estavel | Decisao de dominio no config.py |
| ECOD_SCORE_BATCH_SIZE | 250000 | lote de inferencia | maior -> maior pico de memoria | balanceio throughput/memoria | Decisao de dominio no config.py |
| ECOD_RANDOM_STATE | 71 | reproducibilidade | muda amostra sob cap | auditoria exige repetibilidade | SCIKIT-LEARN DEVELOPERS. Controlling randomness. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026. |
| ECOD_ZERO_VARIANCE_EPSILON | 1e-12 | filtro de variancia zero | maior -> exclui mais colunas | evita instabilidade em colunas constantes | Decisao de dominio no config.py |
| ECOD_FEATURE_COLUMNS | 7 features | lista de entrada do modelo | altera espaco de score | features escalares sao suficientes para ECOD | src/config.py |

### Como modificar com seguranca
1. Alteracoes em contamination, features, n_jobs, epsilon ou cap exigem reexecucao completa de src/models/_ecod.py.
2. Alteracao de score batch exige nova execucao de inferencia para atualizar saidas.
3. Fluxo recomendado para contamination: 0,25% inicial -> src/analyze_contamination.py -> src/set_contamination.py (elbow) -> reexecucao.
