# doc_outcome_reader.md

## 1. Identificacao
- **Arquivo:** outcome_reader.py
- **Tipo:** Utilitario de consolidacao de resultados (fora de src)
- **Execucao tipica:** leitura de outputs dos modelos e exibicao de painel textual no terminal

## 2. Objetivo
Apresentar, em uma unica visao, o total de registros atipicos por modelo (15 votantes do ensemble), o percentual sobre o painel_score e a cobertura cumulativa de `no_doc` com 100% de registros atipicos em >= k modelos.

## 3. Entradas
| Fonte | Conteudo |
|---|---|
| input/processed/painel_score.parquet | baseline total de registros e distribuicao por no_doc |
| output/<modelo>.parquet ou output/<modelo>.csv | saida final de cada modelo com registros marcados como atipicos |

Modelos considerados (15): iqr, isoforest, lof, autoencoder, tcnautoencoder, ecod, hbos, copod, benfordregression, kdeadaptive, eif, knn, fastabod, mcd, gmm.

## 4. Regras de contagem
1. Seleciona para cada modelo o arquivo mais recente entre `.parquet` e `.csv`.
2. Se a coluna `atipico` existir no output, considera apenas linhas com `atipico == 1`.
3. Total de atipicos por modelo = numero de linhas apos filtro.
4. Percentual por modelo = `atipicos_modelo / total_linhas_painel_score * 100`.
5. Para cada `no_doc`, considera cobertura completa no modelo quando:
   - `count_output_atipico(no_doc) == count_painel_score(no_doc)`.
6. Ao final, imprime cobertura cumulativa de `no_doc` para `>= 1` ate `>= 15` modelos.

## 5. Ordenacao e exibicao
- A ordem da tabela segue ordem alfabetica do nome do arquivo fonte original do modelo (`_autoencoder.py`, `_benfordregression.py`, ...).
- Colunas exibidas:
  - `modelo`
  - `arquivo_py`
  - `output_usado`
  - `atipicos`
  - `% vs score`

## 6. Uso no terminal
```bash
python outcome_reader.py
```

## 7. Relacao com ensembler
- Usa o mesmo conjunto de 15 modelos votantes do ensemble.
- O critério adicional de cobertura por `no_doc` e especifico deste utilitario para diagnostico operacional e nao substitui a logica de voto do `ensembler.py`.

## 8. Testes
- Teste unitario: `unit_tests/test_outcome_reader.py`.
- Integrado aos catálogos de unit e smoke em `unit_tests/_config_tests.py`.
