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
| KDEADAPTIVE_SCALE_EPSILON | 1e-12 | epsilon de escala | previne divisao por zero (escala abaixo -> 1) | robustez em variância baixa | Decisão de dominio |
| KDEADAPTIVE_SCALE_FLOOR_FRAC | 0.05 | piso da escala por feature no grupo | escala = max(desvio do grupo, 0.05 x desvio global da feature); maior -> colunas quase constantes pesam menos | coluna constante/quase constante no grupo nao deve explodir o grau nem depender da unidade de medida | Decisão de dominio (auditoria rodada 5) |
| KDEADAPTIVE_SCORE_CHUNK_SIZE | 2048 | chunk interno por grupo | controla memoria no score | equilibrio custo/memoria | Decisão de dominio |
| KDEADAPTIVE_RANDOM_STATE | 89 | reproducibilidade de amostras | muda amostragem sob cap | rastreabilidade | scikit-learn randomness |
| KDEADAPTIVE_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de estabilidade | maior -> menos alertas | governança operacional | Decisão de dominio |
| KDEADAPTIVE_SIZE_BUCKETS_ENABLED | True | habilita thresholds por faixa de n_rows_valid da unidade (grupo, mes) | True -> quantil 1-contamination por faixa de linhas da unidade | a dispersao da media de -log densidade cai com o numero de linhas | Decisão de dominio |
| KDEADAPTIVE_UNIT_ROWS_BAND_EDGES | (1, 2, 3, 5, 10, 20, 50, 100, 300) | limites superiores das faixas de n_rows_valid da unidade | mais faixas -> calibracao mais fina, exige mais unidades | dispersao do score da unidade cai com o numero de linhas | auditoria 25/09/2026 |
| KDEADAPTIVE_UNIT_ROWS_BAND_MIN_UNITS | 200 | minimo de unidades de referencia por faixa (faixas menores sao fundidas) | maior -> faixas mais largas e estaveis | ~9 unidades acima do quantil por faixa com contamination 0,044 | auditoria 25/09/2026 |
| KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS | 20 | mínimo de unidades com modelo (ou em fallback) no painel_test para calibrar fora da amostra | maior -> mais calibracao por leave-one-out | evita threshold instavel com poucas unidades | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes em contamination, caps e parametros de bandwidth exigem retreino completo em src/models/_kdeadaptive.py.
2. Alteracoes em chunk/eps alteram comportamento numerico e devem ser validadas por backtest.
3. Se thresholds por faixa estiverem habilitados, o score final vira score_raw / threshold_da_faixa(n_rows_valid da unidade) e atipico = 1 quando atipico_degree > 1 (tabela propria para as unidades em fallback).
4. As faixas candidatas (UNIT_ROWS_BAND_EDGES = 1, 2, 3, 5, 10, 20, 50, 100, 300 linhas) e o minimo de unidades por faixa (UNIT_ROWS_BAND_MIN_UNITS = 200) sao constantes do modulo: faixas com menos unidades de referencia sao fundidas com a seguinte; uma faixa so -> threshold unico, com aviso.
5. Mudar KDEADAPTIVE_SCALE_FLOOR_FRAC exige retreino (muda a padronizacao dos KDEs).
6. Fluxo contamination: 0,25% -> src/analyze_contamination.py -> src/set_contamination.py -> reexecucao.
