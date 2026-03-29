# doc_outcome_reader.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/outcome_reader.py
- **Tipo:** Utilitario de consolidacao de resultados
- **Execução típica:** leitura de outputs dos modelos e exibição de painel textual no terminal

## 2. Objetivo

Apresentar, em uma unica visao, o total de registros atipicos por modelo (15 votantes), o percentual sobre o painel_score e a cobertura cumulativa de `no_doc` com 100% de registros atipicos em >= k modelos.
Ao exportar `analyze_ia_[periodo].csv`, adicionar `score_r_pct` por `no_doc`.

## 3. Entradas

| Fonte | Conteúdo |
| --- | --- |
| input/processed/painel_score.parquet | baseline total de registros e distribuição por no_doc |
| output/{modelo}.parquet ou output/{modelo}.csv | saída final de cada modelo com registros marcados como atipicos |

Modelos considerados (15): iqr, isoforest, lof, autoencoder, tcnautoencoder, ecod, hbos, copod, benfordregression, kdeadaptive, eif, knn, fastabod, mcd, gmm.

## 4. Regras de contagem

1. Seleciona para cada modelo o arquivo mais recente entre `.parquet` e `.csv`.
2. Se a coluna `atipico` existir no output, considera apenas linhas com `atipico == 1`.
3. Total de atipicos por modelo = número de linhas apos filtro.
4. Percentual por modelo = `atipicos_modelo / total_linhas_painel_score * 100`.
5. Para cada `no_doc`, considera cobertura completa no modelo quando:
   - `count_output_atipico(no_doc) == count_painel_score(no_doc)`.
6. Ao final, imprime cobertura cumulativa de `no_doc` para `>= 1` ate `>= 15` modelos.
7. No CSV exportado, `score_r_pct` por `no_doc` e calculado por:

- $R = (1 - \prod P_{err,i}) \times \phi$
- $P_{err,i} = 1 - w_i$
- $w_i = \min(1, pct_{k\ge2} / taxa_{modelo})$
- `phi` via `--phi` (padrão 0.25)

## 5. Ordenação e exibição

- A ordem da tabela segue ordem alfabetica do nome do arquivo fonte original do modelo (`_autoencoder.py`, `_benfordregression.py`, ...).
- Colunas exibidas:
  - `modelo`
  - `arquivo_py`
  - `output_usado`
  - `atipicos`
  - `% vs score`

## 6. Uso no terminal

```bash
python src/outcome_reader.py
python src/outcome_reader.py --k 13 --phi 0.25
```

## 7. Testes

- Teste unitario: `tests/test_outcome_reader.py`.
- Integrado aos catálogos de unit e smoke em `tests/_config_tests.py`.
