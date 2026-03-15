# doc_config_benfordregression.md
## Configuracao - BenfordRegression

### Contexto
Parametros do detector Benford adaptativo por regressao, que estima distribuicoes esperadas de digitos (1o e 2o) por grupo contabil e marca desvio via MAD normalizado.

### Parametros

| Parametro | Valor | Intuicao | Efeito | Premissa | Referencia |
|---|---|---|---|---|---|
| BENFORDREGRESSION_CONTAMINATION | 0.0025 | taxa alvo inicial | maior -> thresholds mais permissivos para anomalia | baseline da rodada | Decisao de dominio |
| BENFORDREGRESSION_MIN_LANCAMENTOS | 30 | minimo por grupo para treino mensal | maior -> menos grupos treinados | estabilidade estatistica das frequencias | Decisao de dominio |
| BENFORDREGRESSION_RIDGE_ALPHA | 1.0 | regularizacao do Ridge | maior -> maior viés e menor variancia | baseline comparativo ao RF | sklearn Ridge |
| BENFORDREGRESSION_RF_N_ESTIMATORS | 200 | numero de arvores | maior -> mais estabilidade, maior custo | robustez de previsao | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RF_MAX_DEPTH | 8 | profundidade maxima RF | maior -> mais flexibilidade | controle de overfit/custo | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF | 5 | minimo por folha | maior -> suavizacao | evitar folhas instaveis em grupos pequenos | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RANDOM_STATE | 83 | reproducibilidade | altera amostragem/particoes | auditoria | sklearn randomness |
| BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de drift de threshold treino vs teste | maior -> menos alertas | governanca operacional | Decisao de dominio |

### Como modificar com seguranca
1. Mudancas em Ridge/RF exigem reexecucao completa de src/models/_benfordregression.py.
2. Mudanca de contamination deve seguir o fluxo src/analyze_contamination.py -> src/set_contamination.py -> retreino.
3. Validar sempre delta_rel de thresholds (1d e 2d) no meta e no log antes de promover para producao.
