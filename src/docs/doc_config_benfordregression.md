# doc_config_benfordregression.md

Última versão em: 29/03/2026

## Configuração - BenfordRegression

### Contexto

Parametros do detector Benford adaptativo por regressao, que estima distribuições esperadas de digitos (1o e 2o) por grupo contabil e marca desvio via MAD normalizado.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| BENFORDREGRESSION_CONTAMINATION | 0.0025 | taxa alvo inicial | maior -> thresholds mais permissivos para anomalia | baseline da rodada | Decisão de dominio |
| BENFORDREGRESSION_MIN_LANCAMENTOS | 30 | mínimo por grupo para treino mensal | maior -> menos grupos treinados | estabilidade estatística das frequencias | Decisão de dominio |
| BENFORDREGRESSION_RIDGE_ALPHA | 1.0 | regularizacao do Ridge | maior -> maior viés e menor variância | baseline comparativo ao RF | sklearn Ridge |
| BENFORDREGRESSION_RF_N_ESTIMATORS | 200 | número de arvores | maior -> mais estabilidade, maior custo | robustez de previsão | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RF_MAX_DEPTH | 8 | profundidade maxima RF | maior -> mais flexibilidade | controle de overfit/custo | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF | 5 | mínimo por folha | maior -> suavizacao | evitar folhas instaveis em grupos pequenos | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RANDOM_STATE | 83 | reproducibilidade | altera amostragem/particoes | auditoria | sklearn randomness |
| BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de drift de threshold treino vs teste | maior -> menos alertas | governança operacional | Decisão de dominio |

### Como modificar com segurança

1. Mudancas em Ridge/RF exigem reexecucao completa de src/models/_benfordregression.py.
2. Mudanca de contamination deve seguir o fluxo src/analyze_contamination.py -> src/set_contamination.py -> retreino.
3. Validar sempre delta_rel de thresholds (1d e 2d) no meta e no log antes de promover para producao.
4. Os thresholds 1d/2d estao na escala da razao MAD / E0[MAD | n] (E0 = MAD_NULL_CONST / sqrt(total_validos), constante do modulo derivada dos vetores Benford; nao e parametro do config): ~1 sob a nula para qualquer tamanho de grupo. Artefatos anteriores (MAD bruto, score_only_schema_version 2) exigem retreino, inclusive para o `--recalibrate`.
