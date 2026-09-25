# doc_outcome_reader.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/outcome_reader.py
- **Tipo:** Utilitario de consolidacao de resultados
- **Execução típica:** leitura de outputs dos modelos e exibição de painel textual no terminal

## 2. Objetivo

Apresentar, em uma unica visao, o total de registros atipicos por modelo (15 votantes), o percentual sobre o painel_score e a cobertura cumulativa de documentos com 100% de registros atipicos em >= k modelos.
Documento = par `(emp, no_doc)` em todos os lugares (contagens, cobertura, `w_i`, ScoreR, selecao do CSV): o mesmo `no_doc` em empresas diferentes sao documentos diferentes (analyze_ia.py tambem casa por `emp`).
Ao exportar `analyze_ia_[periodo].csv`, adicionar `score_r_pct` por documento.

## 3. Entradas

| Fonte | Conteúdo |
| --- | --- |
| input/processed/painel_score.parquet | baseline total de registros e distribuição por documento (emp, no_doc) |
| output/{modelo}.parquet ou output/{modelo}.csv | saída final de cada modelo (colunas `emp`, `no_doc`, `atipico`); o parquet tem precedência, o CSV só é lido sem parquet; output ausente -> modelo com zero alertas e aviso |
| model_artifacts/{modelo}_meta.json | opcional; `ensemble_eligible: false` exclui o modelo da votacao (ver 3.1) |

Modelos considerados (15): iqr, isoforest, lof, autoencoder, tcnautoencoder, ecod, hbos, copod, benfordregression, kdeadaptive, eif, knn, fastabod, mcd, gmm.

### 3.1 Elegibilidade para a votacao

Antes de ler os outputs, `_filter_ensemble_eligible` abre `model_artifacts/<modelo>_meta.json` de cada modelo:

- `ensemble_eligible: false` -> o modelo sai da votacao e de todas as estatisticas (tabela, cobertura cumulativa, `w_i`, `score_r_pct`, selecao do CSV), com aviso impresso `AVISO: modelo '<m>' excluido da votacao/estatisticas do ensemble (...)` seguido da `ensemble_note` do meta. Seus outputs continuam existindo em `output/` (consumidos por analyze_ia.py).
- meta ausente, ilegivel (aviso impresso) ou sem a chave -> o modelo continua elegivel (comportamento anterior).
- Hoje so o GMM grava a chave: `ensemble_eligible = (k* > 1)`, com k* escolhido por BIC em `_gmm.py`; com k* = 1 o GMM equivale a Mahalanobis classica (redundante com o MCD).

k efetivo: `_resolve_min_models(--k, n_elegiveis)`. Se houver menos modelos elegiveis que `--k` (padrao `ENSEMBLER_MIN_MODELS`), usa `min(k, n_elegiveis)` (minimo 1) e imprime `AVISO: apenas N modelo(s) elegivel(is) para a votacao, menos que --k=K; usando k efetivo = max(1, min(K, N)) = E.` O script nao falha. A funcao e compartilhada com probability.py.

## 4. Regras de contagem

0. Considera apenas os modelos elegiveis (3.1); `k` e o k efetivo.
1. Seleciona para cada modelo o `.parquet` (tipos preservados); o `.csv` (formato BRL, que perde o tipo de `no_doc`: Int64 com nulo vira `100.0`) só é usado sem parquet. Sem nenhum dos dois, o modelo conta como zero alertas e o script imprime `AVISO: output ausente para ...` (mesmo criterio do probability.py).
2. Se a coluna `atipico` existir no output, considera apenas linhas com `atipico == 1`. `no_doc` e `id` sao canonicalizados nos dois lados (painel e outputs): strip e `"123.0" -> "123"`; `emp` com strip. `no_doc` vazio/nulo fica fora das contagens. Output sem `emp`/`no_doc` -> erro claro.
3. Total de atipicos por modelo = número de linhas apos filtro.
4. Percentual por modelo = `atipicos_modelo / total_linhas_painel_score * 100`.
5. Para cada documento `(emp, no_doc)`, considera cobertura completa no modelo quando:
   - `count_output_atipico(emp, no_doc) == count_painel_score(emp, no_doc)`.
6. Ao final, imprime cobertura cumulativa de documentos para `>= 1` ate `>= n_elegiveis` modelos.
7. No CSV exportado, `score_r_pct` por documento e calculado por:

- $R = (1 - \prod P_{err,i}) \times \phi$ (produto sobre os modelos que marcaram o documento inteiro)
- $P_{err,i} = 1 - w_i$
- $w_i = |FA_i \cap \{cobertura \ge 2\}| / |FA_i|$ (fracao dos documentos totalmente atipicos do modelo confirmados por >= 1 outro modelo; 0 sem nenhum)
- `phi`: padrão = estimado de `input/revisoes/revisoes_piloto.csv` por `phi_estimator.resolve_phi` (0.25 sem revisoes; chave do documento revisado = `(emp, no_doc)`, como aqui; registro sem a coluna `emp` e aceito com aviso e chave so `no_doc`); `--phi` sobrescreve.

8. Formato do CSV (`emp;no_doc;data_lancto;score_r_pct`): `data_lancto` em dd/mm/aaaa e `score_r_pct` como NUMERO com ponto decimal, em pontos percentuais (ex.: `18.75`, `0.25`). `analyze_ia._load_input_csv` le exatamente esse formato (antes o parse BRL lia `0.25` como 25%).

Limitacao conhecida (nao redesenhada; pendente do piloto): com k = 14 (`ENSEMBLER_MIN_MODELS`), quase todos os modelos votam em cada documento exportado e o ScoreR fica praticamente constante (~phi); `w_i` mede concordancia com o consenso, nao precisao confirmada por revisao. O script imprime essa nota (`NOTA (limitacao conhecida ...)`) em toda execucao.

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

- Teste unitario: `tests/test_outcome_reader.py` (inclui `TestEnsembleEligibility`: exclusao por `ensemble_eligible: false`, meta ausente/ilegivel mantem o modelo, k reduzido para `min(k, n_elegiveis)` com aviso; output ausente tolerado; parquet preferido ao CSV; `no_doc` Int64 com nulo relido do CSV; chave `(emp, no_doc)`; CSV com `score_r_pct` em ponto decimal).
- Ida e volta outcome_reader -> analyze_ia: `tests/test_analyze_ia.py::test_score_r_pct_roundtrip_outcome_reader_to_analyze_ia`.
- Integrado aos catálogos de unit e smoke em `tests/_config_tests.py`.
