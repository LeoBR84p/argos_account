# doc_maestro.md

## 1. Identificacao
- **Arquivo:** maestro.py
- **Tipo:** Orquestrador do pipeline de treino e score
- **Execucao tipica:** python src/maestro.py

## 2. Objetivo
Executar o pipeline principal em ordem controlada, com paralelismo de ate 3 modelos probabilisticos por vez, e finalizar com os modelos neurais.

## 3. Ordem de execucao
1. features.py
2. train_embedding_ik.py
3. modelos probabilisticos (fila ordenada, ate 3 simultaneos):
   - benford
   - copod
   - ecod
   - eif
   - fastabod
   - isoforest
   - kdeadaptive
   - gmm
   - hbos
   - iqr
   - lof
   - knn
   - mcd
   - benfordregression
4. _autoencoder.py
5. _tcnautoencoder.py

## 4. Entradas

| Fonte | Conteudo |
|---|---|
| input/lanc_contabeis_sap.parquet | Base consolidada para geracao de features |
| input/processed/painel_train.parquet | Painel de treino usado nos modelos |
| input/processed/painel_score.parquet | Painel de score usado nos modelos |
| config.py | Parametros globais e de modelos |

## 5. Saidas

| Diretorio/arquivo | Conteudo |
|---|---|
| output/*.csv | Saidas de score por modelo |
| src/models/artifacts/* | Artefatos de treino e metadados |
| log/pipeline_log.jsonl | Registro de execucao por etapa |

## 6. Comportamento de paralelismo
- O orquestrador utiliza fila ordenada.
- Submete novos modelos apenas quando ha slot livre.
- Limite de concorrencia: 3 modelos probabilisticos simultaneos.
- Qualquer falha em um modelo interrompe a etapa com erro contextual.

## 7. Logging
Cada etapa principal e registrada em pipeline_log.jsonl com:
- arquivo executado
- etapa
- inicio/fim
- resultado

## 8. Tratamento de erro
- Falha de subprocesso levanta RuntimeError com codigo de saida e cauda do log.
- Falha em modelo probabilistico e embrulhada com o nome do modelo para facilitar diagnostico.

## 9. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_maestro.py | 4 | ordem de execucao, fila paralela, propagacao de erro e mensagem de falha |
