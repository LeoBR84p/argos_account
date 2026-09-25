# doc_ingestion.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/ingestion.py
- **Tipo:** Pipeline de ingestao
- **Tempo de execução (benchmark):** 4-6 min - medido no log/pipeline_log.jsonl das execucoes desde 26/03/2026, antes da remocao do COUNT(*) e do ORDER BY (22/09/2026) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM, sem CUDA

## 2. Objetivo

Ler a base transacional em SQLite, aplicar filtros de dominio diretamente no SQL e persistir a base consolidada em parquet para uso nas etapas de features e modelos.

## 3. Posicao no pipeline completo

ingestion.py -> features.py -> models/_*.py -> outcome_reader.py/probability.py/analyze_ia.py

Dependencias anteriores: nenhuma no pipeline de dados; requer apenas arquivo SQLite em input/.

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| input/lanc_contabeis_sap.sqlite | Fonte transacional bruta para extracao de lancamentos contabeis no período operacional |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| input/lanc_contabeis_sap.parquet | Base filtrada de START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS ate END_SCORE (sem ordenacao: features.py reordena por grupo/data/no_doc/id onde a ordem importa) com colunas selecionadas e colunas derivadas (no_conta_5d, conta_contr_5d, area_depto), em schema Arrow explicito |

## 6. Funcionamento

1. Garante criação de diretorios base do projeto com ensure_project_dirs().
2. Define a janela da consulta SQL: de `extraction_start()` = START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS ate END_SCORE (convertidos para DD/MM/YYYY). O historico anterior a START_TRAIN serve apenas para os lookups de features.py (dias_ultimo, e_primeiro, log1p_var_median_3m), evitando a censura a esquerda (sem ele, o 1o lancamento de cada conta em START_TRAIN seria "primeiro"); essas linhas nao entram em nenhum painel.
3. Descobre colunas disponiveis na view lanctos_with_area_and_nature sem carregar dados (LIMIT 0).
4. Remove colunas nao usadas (EXCLUDE_COLS), mantendo apenas colunas de interesse para o pipeline.
5. Aplica filtros de dominio no SQL:
   - emp = 'BNDE'
   - data_lancto entre date_from e date_to, OU date(data_lancto) NULL (formato que o SQLite nao entende, como dd/mm/aaaa ou epoch, ou data nula): essas linhas passam pelo filtro de proposito para falharem na validacao de datas do passo 7 em vez de sumirem sem aviso pelo BETWEEN (rodada 6, item 15)
   - primeiro digito da conta em ('1','2','3','4')
   - cl em ('40','50')
   - estorno nulo ou vazio
6. Gera colunas derivadas no proprio SQL para evitar pos-processamento pesado em Python.
7. Le em chunks (default 1.000.000) com uma unica consulta, sem COUNT(*) previo (evita um segundo full-scan; o tqdm nao exibe total) e sem ORDER BY; converte tipos e grava parquet incremental com compressão snappy.
   - Datas: o filtro SQL usa `date(data_lancto)`, que aceita data com ou sem horario; o Python aceita "YYYY-MM-DD" e "YYYY-MM-DD HH:MM[:SS[.fff]]" (separador espaco ou T), descarta o horario e grava so a data. Qualquer outro formato, inclusive os que o SQLite nao entende (date() NULL: dd/mm/aaaa, epoch) e data nula, gera `ValueError` com ate 5 exemplos (id e valor original), impresso no stderr e registrado como evento JSON (antes: dd/mm/aaaa, epoch e nulos eram descartados em silencio pelo `BETWEEN`; evidencia scratchpad/audit5/features/t07_ingestion_silent_drop.py).
   - Schema explicito (`_arrow_schema`), definido pelo nome da coluna e nao pelo conteudo do chunk: data_lancto timestamp; id, no_doc, no_conta, conta_contr int64 nullable; mont_mi float64; emp, tipo_doc, no_conta_5d, conta_contr_5d, area_depto dicionario int32 de string; qualquer outra coluna string. Uma coluna que chega toda nula no 1o chunk nao fixa mais o tipo `null` (antes o chunk seguinte falhava com "Unsupported cast from string to null").
   - Periodo sem registros grava um parquet vazio no mesmo schema (o arquivo anterior nao sobrevive); falha no meio da extracao remove o parquet parcial.
8. Registra eventos de execução em pipeline_log.jsonl (etapas 1/2 e 2/2; a etapa 2 registra a janela extraida).

## 7. Parâmetros relevantes

- START_TRAIN, END_SCORE (config.py): definem janela temporal de extracao.
- FEATURE_HISTORY_LOOKBACK_DAYS (config.py, default 365): dias extraidos antes de START_TRAIN para os lookups de features.
- chunk_size (argumento de read_sqlite): controla memoria e throughput de leitura/escrita.

## 8. Padrão de serializacao e compressão

- Parquet: compressão snappy.
- CSV: nao aplicavel neste script.
- joblib: nao aplicavel neste script.

## 9. Testes relacionados

| Arquivo de teste | Cobertura principal |
| --- | --- |
| tests/test_ingestion.py (22 testes) | Criação de diretorios, leitura em chunks com mocks, ausencia de COUNT/ORDER BY na consulta, funcoes puras (_to_iso, _build_derived_clause, _prepare_chunk com schema explicito) e SQLite real em arquivo temporario: coluna nula no 1o chunk, data com horario, data invalida (erro com exemplos e sem parquet parcial), data que o SQLite nao entende ou nula (dd/mm/aaaa, epoch, NULL: erro com exemplos em vez de descarte silencioso), datas validas fora do periodo continuam filtradas, periodo vazio e janela desde START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS |
