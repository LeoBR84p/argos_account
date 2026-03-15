# doc_config_hbos.md
## Configuracao - HBOS

### Contexto
Parametros do detector HBOS, incluindo bins de histograma, filtragem de variancia zero e limites operacionais de treino/score.

### Parametros

| Parametro | Valor | Intuicao | Efeito | Premissa | Referencia |
|---|---|---|---|---|---|
| HBOS_CONTAMINATION | 0.0025 | taxa alvo inicial | maior -> mais atipicos | 0,25% como ponto de partida | PYOD DEVELOPERS. pyod.models.hbos.HBOS. <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.hbos.HBOS>. Acesso em: 15 mar. 2026. |
| HBOS_TRAINING_ROWS_CAP | 1000000 | limite de treino | maior -> maior custo | cap para estabilidade | Decisao de dominio no config.py |
| HBOS_SCORE_BATCH_SIZE | 250000 | lote de inferencia | maior -> maior memoria | equilibrio operacional | Decisao de dominio no config.py |
| HBOS_ZERO_VARIANCE_EPSILON | 1e-12 | remover colunas constantes | maior -> mais exclusoes | evita ruido numerico | Decisao de dominio no config.py |
| HBOS_MIN_BINS | 5 | minimo de bins esperado | menor -> mais suavizacao | evita granularidade pobre | PYOD doc HBOS |
| HBOS_MAX_BINS | 100 | maximo de bins esperado | maior -> maior granularidade | evita sobrefragmentacao | PYOD doc HBOS |
| HBOS_FALLBACK_BINS | 10 | fallback quando auto falha | estabiliza fit | compatibilidade de versao | unit_tests/test_hbos.py |
| HBOS_RANDOM_STATE | 42 | reproducibilidade de amostragem | muda downsample | rastreabilidade | SCIKIT-LEARN random_state docs |

### Como modificar com seguranca
1. Alteracoes de contamination, bins, epsilon e cap exigem retreino em src/models/_hbos.py.
2. Alteracao de score batch exige reexecucao da inferencia.
3. Fluxo contamination: 0,25% -> src/analyze_contamination.py -> src/set_contamination.py -> reexecucao.
