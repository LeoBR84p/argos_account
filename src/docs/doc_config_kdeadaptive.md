# doc_config_kdeadaptive.md

Última versão em: 29/03/2026

## Configuração - KDEAdaptive

### Contexto

Parametros do detector KDE adaptativo por grupo (no_conta_5d, area_depto), incluindo thresholds local/global e controles de bandwidth.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| KDEADAPTIVE_CONTAMINATION | 0.0025 | quantil alvo para thresholds | maior -> mais atipicos | baseline da rodada | SCIKIT-LEARN DEVELOPERS. sklearn.neighbors.KernelDensity. <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html>. Acesso em: 15 mar. 2026. |
| KDEADAPTIVE_MIN_LANCAMENTOS | 30 | mínimo para KDE por conta | maior -> mais fallback global | grupos pequenos tem alta variância | Decisão de dominio no config.py |
| KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT | 200 | cap por conta | maior -> custo maior por grupo | equilibrio custo/representacao | Decisão de dominio |
| KDEADAPTIVE_GLOBAL_TRAIN_CAP | 10000 | cap do KDE global | maior -> custo global maior | fallback precisa ser leve | Decisão de dominio |
| KDEADAPTIVE_ALPHA | 0.5 | fator da banda local | maior -> suavizacao maior | ajuste empirico | Decisão de dominio |
| KDEADAPTIVE_H_CLIP_MIN | 0.1 | piso de bandwidth local | evita banda muito pequena | estabilidade numerica | Decisão de dominio |
| KDEADAPTIVE_H_CLIP_MAX | 10.0 | teto de bandwidth local | evita oversmoothing extremo | estabilidade numerica | Decisão de dominio |
| KDEADAPTIVE_H_GLOBAL_MIN | 1e-3 | piso da banda global | evita degeneracao | estabilidade numerica | Decisão de dominio |
| KDEADAPTIVE_SCALE_EPSILON | 1e-12 | epsilon de escala | previne divisao por zero | robustez em variância baixa | Decisão de dominio |
| KDEADAPTIVE_SCORE_CHUNK_SIZE | 2048 | chunk interno por grupo | controla memoria no score | equilibrio custo/memoria | Decisão de dominio |
| KDEADAPTIVE_RANDOM_STATE | 89 | reproducibilidade de amostras | muda amostragem sob cap | rastreabilidade | scikit-learn randomness |
| KDEADAPTIVE_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de estabilidade | maior -> menos alertas | governança operacional | Decisão de dominio |
| KDEADAPTIVE_SIZE_BUCKETS_ENABLED | True | habilita thresholds por faixa de n_train | True -> atipico_degree normalizado por faixa | grupos muito pequenos/medios/grandes tem escalas de score distintas | Decisão de dominio |
| KDEADAPTIVE_SIZE_BUCKET_Q1 | 0.3333333333 | quantil de corte small/medium para n_train | menor -> mais grupos em medium/large | cortes devem manter massa estatística por faixa | Decisão de dominio |
| KDEADAPTIVE_SIZE_BUCKET_Q2 | 0.6666666667 | quantil de corte medium/large para n_train | maior -> mais grupos em small/medium | deve ser estritamente maior que Q1 | Decisão de dominio |
| KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS | 20 | mínimo de grupos para threshold proprio por faixa | maior -> mais fallback para threshold global | evita threshold instavel em faixa rarefeita | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes em contamination, caps e parametros de bandwidth exigem retreino completo em src/models/_kdeadaptive.py.
2. Alteracoes em chunk/eps alteram comportamento numerico e devem ser validadas por backtest.
3. Se thresholds por faixa estiverem habilitados, o score final vira score_raw / threshold_da_faixa(n_train) e atipico = 1 quando atipico_degree > 1.
4. Quando uma faixa nao atinge KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS, o threshold da faixa herda o threshold global para manter estabilidade.
5. Fluxo contamination: 0,25% -> src/analyze_contamination.py -> src/set_contamination.py -> reexecucao.
