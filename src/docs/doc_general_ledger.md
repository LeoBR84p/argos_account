# doc_general_ledger.md

## 1. Identificacao
- **Arquivo:** general_ledger.py
- **Tipo:** Pipeline de pre-processamento

## 2. Objetivo
Gerar um catalogo de razao geral a partir do SQLite, com registros unicos por `emp`, `ano` e `conta_do_razao`, para suporte a analises e auditorias cadastrais.

## 3. Dados de entrada
| Arquivo | Motivo |
|---|---|
| input/lanc_contabeis_sap.sqlite | Fonte transacional de lancamentos contabeis |

## 4. Saida produzida
| Arquivo | Conteudo |
|---|---|
| input/preprocessed/general_ledger.parquet | Catalogo com colunas `emp`, `ano`, `conta_do_razao`, `no_conta_5d`, `descricao` |

## 5. Regras aplicadas
1. Janela temporal entre `START_TRAIN` e `END_SCORE`.
2. Considera todos os valores de `emp` presentes na fonte.
3. Sem filtro pelo primeiro digito da conta (usa todas as contas).
4. Unicidade por (`emp`, `ano`, `conta_do_razao`).
5. `no_conta_5d` derivado de `conta_do_razao`.
6. `descricao` preservada como texto (escolha de `MIN(descricao)` quando houver multiplas descricoes para a mesma chave unica).

## 6. Funcionamento
1. Cria diretorios base (`input`, `input/processed`, `input/preprocessed`, `output`, `models`).
2. Valida existencia da view/tabela `lanctos_with_area_and_nature` no SQLite.
3. Registra funcao `REGEXP` na conexao para compatibilidade com a fonte SQL.
4. Executa agregacao SQL com `GROUP BY emp, ano, conta_do_razao`.
5. Processa em chunks com `tqdm` e grava parquet incremental com compressao `snappy`.
6. Registra eventos no `pipeline_log.jsonl` (2 etapas).

## 7. Tipagem de saida
- `emp`: category
- `ano`: category (YYYY)
- `conta_do_razao`: category
- `no_conta_5d`: category
- `descricao`: object

## 8. Testes relacionados
| Arquivo de teste | Cobertura principal |
|---|---|
| unit_tests/test_general_ledger.py | Diretorios, normalizacao/tipos e extracao chunked com mocks |
