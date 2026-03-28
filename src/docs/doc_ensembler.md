# doc_ensembler.md

## 1. Identificacao
- **Arquivo:** ensembler.py
- **Tipo:** Consolidador de sinais e graus dos detectores para output unico de analise
- **Posicao no pipeline:** etapa final de consolidacao
- **Execucao tipica:** 11 s - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/8 ate fim da etapa 8/8)

## 2. Objetivo
Unificar outputs dos detectores em um unico dataset comparavel por registro, aplicando consenso minimo e regra TOTALLY_ATYPICAL quando habilitada.

## 3. Regra de consolidacao
1. Seleciona chaves (emp, no_doc, data_lancto) com no minimo ENSEMBLER_MIN_MODELS detectando.
2. Faz merge por id dos votos e graus de cada modelo.
3. Calcula coluna signal agregada.
4. Opcionalmente aplica percentis de grau por modelo (ENSEMBLER_ENABLE_DEGREE_PERCENTILES).
5. Se TOTALLY_ATYPICAL=True, mantem apenas grupos com signal=1 em todas as linhas do grupo.

## 4. Entradas

| Fonte | Conteudo |
|---|---|
| painel_score.parquet | base de registros para consolidacao |
| output/*.parquet dos 15 detectores elegiveis (entre 16 modelos catalogados; Benford padrao nao pontua) | flags atipico e atipico_degree por modelo |

## 5. Saidas

| Arquivo | Formato | Conteudo |
|---|---|---|
| output/analise_YYYYMM-YYYYMM.parquet | Parquet snappy | consolidado final de sinais/graus |
| output/analise_YYYYMM-YYYYMM.csv | CSV BRL | saida operacional consolidada |

Campos principais gerados:
- Flags: atipico_<modelo> para 15 detectores elegiveis (catalogo total de 16 modelos).
- Graus: atipico_degree_<modelo> para 15 detectores elegiveis (catalogo total de 16 modelos).
- Normalizados opcionais: atipico_degree_<modelo>_pct.
- SHAP denso: shap_<feature> (autoencoder).
- SHAP temporal: shap_tcn_<feature>, shap_tcn_peak_timestep, shap_tcn_peak_contribution.
- Referencias: avg, median, upper_bound, lower_bound.
- Sinal agregado: signal.

## 6. Parametros relevantes

| Parametro | Valor atual | Origem |
|---|---|---|
| ENSEMBLER_MIN_MODELS | 4 | config.py |
| TOTALLY_ATYPICAL | True | config.py |
| ENSEMBLER_ENABLE_DEGREE_PERCENTILES | True | config.py |

## 7. Pipeline tecnico
1. Validar existencia de todos os inputs.
2. Carregar outputs de todos os modelos.
3. Normalizar chaves e datas.
4. Selecionar chaves consenso.
5. Filtrar painel_score e outputs para escopo consenso.
6. Consolidar colunas de sinal, grau e explicabilidade.
7. Aplicar regra TOTALLY_ATYPICAL (quando ativa).
8. Persistir parquet e CSV finais.

## 8. Logging
- execution log em 8 etapas com contagens de consenso, filtros e comparacao com painel_score.

## 9. Testes disponiveis

| Arquivo de teste | Numero de testes (minimo observado) | O que cobre |
|---|---|---|
| unit_tests/test_ensembler.py | 20+ | selecao de chaves, merges por modelo, regra totally_atypical, percentis e integridade do output |

