# doc_config_mcd.md
## Configuracao - MCD

### Contexto
Parametros do detector MCD (Minimum Covariance Determinant), com controle de contaminacao, tamanho de treino e estabilidade de threshold.

### Parametros

| Parametro | Valor | Intuicao | Efeito | Premissa | Referencia |
|---|---|---|---|---|---|
| MCD_CONTAMINATION | 0.0025 | taxa alvo inicial | maior -> mais atipicos | baseline operacional | PYOD DEVELOPERS. pyod.models.mcd.MCD. <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.mcd.MCD>. Acesso em: 15 mar. 2026. |
| MCD_SUPPORT_FRACTION | None | fracao robusta de suporte | menor -> mais robustez | default do metodo no pacote | PYOD doc MCD |
| MCD_STORE_PRECISION | True | persistir precisao/covariancia | True aumenta rastreabilidade | diagnostico numerico requerido | PYOD doc MCD |
| MCD_SCORE_BATCH_SIZE | 250000 | lote de score | maior -> maior memoria | equilibrio operacional | Decisao de dominio |
| MCD_TRAINING_ROWS_CAP | 100000 | limite de treino | maior -> custo alto em covariancia | cap para viabilidade | Decisao de dominio no config.py |
| MCD_RANDOM_STATE | 113 | reproducibilidade | muda downsample | auditoria | scikit-learn randomness |
| MCD_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de estabilidade | maior -> menos alertas | monitoramento de drift | Decisao de dominio |

### Como modificar com seguranca
1. Alteracoes em contamination/support_fraction/store_precision/cap exigem retreino em src/models/_mcd.py.
2. Alteracao de score_batch_size exige nova inferencia.
3. Fluxo contamination: 0,25% -> src/analyze_contamination.py -> src/set_contamination.py -> reexecucao.
