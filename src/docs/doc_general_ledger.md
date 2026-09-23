# doc_general_ledger.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/general_ledger.py
- **Tipo:** Pipeline de pre-processamento

## 2. Objetivo

Gerar um catálogo de razao geral a partir do SQLite, com registros unicos por `emp`, `ano` e `conta_do_razao`, para suporte a análises e auditorias cadastrais.

## 3. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| input/lanc_contabeis_sap.sqlite | Fonte transacional de lancamentos contabeis |

## 4. Saída produzida

| Arquivo | Conteúdo |
| --- | --- |
| input/preprocessed/general_ledger.parquet | Catálogo com colunas `emp`, `ano`, `conta_do_razao`, `no_conta_5d`, `descricao` |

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
3. Executa agregação SQL com `GROUP BY emp, ano, conta_do_razao` (sem `COUNT(*)` previo; o `tqdm` nao exibe total).
4. Le em chunks (default 1.000.000), canonicaliza `conta_do_razao` (strip e remocao de sufixo `.0`) e descarta contas vazias.
5. Deduplica por (`emp`, `ano`, `conta_do_razao`) sobre o resultado completo, apos a canonicalizacao (chaves distintas no SQL como `123` e `123.0` colapsam, inclusive entre chunks), tipa as colunas e grava o parquet de uma vez com compressão `snappy`.
6. Registra eventos no `pipeline_log.jsonl` (2 etapas).

## 7. Tipagem de saída

- `emp`: category
- `ano`: category (YYYY)
- `conta_do_razao`: category
- `no_conta_5d`: category
- `descricao`: string (explicita: descricao toda nula ou resultado vazio nao vira o tipo Arrow `null`)

## 8. Testes relacionados

| Arquivo de teste | Cobertura principal |
| --- | --- |
| tests/test_general_ledger.py (12 testes) | Diretorios, normalização/tipos, extracao chunked com mocks e funcoes puras (_canonical_account, _prepare_chunk, _finalize_ledger com dedupe entre chunks e descricao string) |
