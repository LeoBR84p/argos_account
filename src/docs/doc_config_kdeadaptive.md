# doc_config_kdeadaptive.md
## Configuracao - KDEAdaptive

### Contexto
Parametros do detector KDE adaptativo por grupo (no_conta_5d, area_depto), incluindo thresholds local/global e controles de bandwidth.

### Parametros

| Parametro | Valor | Intuicao | Efeito | Premissa | Referencia |
|---|---|---|---|---|---|
| KDEADAPTIVE_CONTAMINATION | 0.0025 | quantil alvo para thresholds | maior -> mais atipicos | baseline da rodada | SCIKIT-LEARN DEVELOPERS. sklearn.neighbors.KernelDensity. <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html>. Acesso em: 15 mar. 2026. |
| KDEADAPTIVE_MIN_LANCAMENTOS | 30 | minimo para KDE por conta | maior -> mais fallback global | grupos pequenos tem alta variancia | Decisao de dominio no config.py |
| KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT | 200 | cap por conta | maior -> custo maior por grupo | equilibrio custo/representacao | Decisao de dominio |
| KDEADAPTIVE_GLOBAL_TRAIN_CAP | 10000 | cap do KDE global | maior -> custo global maior | fallback precisa ser leve | Decisao de dominio |
| KDEADAPTIVE_ALPHA | 0.5 | fator da banda local | maior -> suavizacao maior | ajuste empirico | Decisao de dominio |
| KDEADAPTIVE_H_CLIP_MIN | 0.1 | piso de bandwidth local | evita banda muito pequena | estabilidade numerica | Decisao de dominio |
| KDEADAPTIVE_H_CLIP_MAX | 10.0 | teto de bandwidth local | evita oversmoothing extremo | estabilidade numerica | Decisao de dominio |
| KDEADAPTIVE_H_GLOBAL_MIN | 1e-3 | piso da banda global | evita degeneracao | estabilidade numerica | Decisao de dominio |
| KDEADAPTIVE_SCALE_EPSILON | 1e-12 | epsilon de escala | previne divisao por zero | robustez em variancia baixa | Decisao de dominio |
| KDEADAPTIVE_SCORE_CHUNK_SIZE | 2048 | chunk interno por grupo | controla memoria no score | equilibrio custo/memoria | Decisao de dominio |
| KDEADAPTIVE_RANDOM_STATE | 89 | reproducibilidade de amostras | muda amostragem sob cap | rastreabilidade | scikit-learn randomness |
| KDEADAPTIVE_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de estabilidade | maior -> menos alertas | governanca operacional | Decisao de dominio |

### Como modificar com seguranca
1. Alteracoes em contamination, caps e parametros de bandwidth exigem retreino completo em src/models/_kdeadaptive.py.
2. Alteracoes em chunk/eps alteram comportamento numerico e devem ser validadas por backtest.
3. Fluxo contamination: 0,25% -> src/analyze_contamination.py -> src/set_contamination.py -> reexecucao.
