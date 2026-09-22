# doc_ingestion.md

Última versão em: 22/09/2026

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
| input/lanc_contabeis_sap.parquet | Base filtrada (sem ordenacao: features.py reordena por grupo/data onde a ordem importa) com colunas selecionadas e colunas derivadas (no_conta_5d, conta_contr_5d, area_depto) |

## 6. Funcionamento

1. Garante criação de diretorios base do projeto com ensure_project_dirs().
2. Converte START_TRAIN e END_SCORE para DD/MM/YYYY e usa esses limites para consulta SQL.
3. Descobre colunas disponiveis na view lanctos_with_area_and_nature sem carregar dados (LIMIT 0).
4. Remove colunas nao usadas (EXCLUDE_COLS), mantendo apenas colunas de interesse para o pipeline.
5. Aplica filtros de dominio no SQL:
   - emp = 'BNDE'
   - data_lancto entre date_from e date_to
   - primeiro digito da conta em ('1','2','3','4')
   - cl em ('40','50')
   - estorno nulo ou vazio
6. Gera colunas derivadas no proprio SQL para evitar pos-processamento pesado em Python.
7. Le em chunks (default 1.000.000) com uma unica consulta, sem COUNT(*) previo (evita um segundo full-scan; o tqdm nao exibe total) e sem ORDER BY; converte tipos, aplica schema fixo Arrow e grava parquet incremental com compressão snappy.
8. Registra eventos de execução em pipeline_log.jsonl (etapas 1/2 e 2/2).

## 7. Parâmetros relevantes

- START_TRAIN, END_SCORE (config.py): definem janela temporal de extracao.
- chunk_size (argumento de read_sqlite): controla memoria e throughput de leitura/escrita.

## 8. Padrão de serializacao e compressão

- Parquet: compressão snappy.
- CSV: nao aplicavel neste script.
- joblib: nao aplicavel neste script.

## 9. Testes relacionados

| Arquivo de teste | Cobertura principal |
| --- | --- |
| tests/test_ingestion.py (11 testes) | Criação de diretorios, leitura em chunks com mocks (sem IO real), ausencia de COUNT/ORDER BY na consulta e funcoes puras (_to_iso, _build_derived_clause, _upgrade_dict_indices, _prepare_chunk) |
