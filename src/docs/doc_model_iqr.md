# doc_model_iqr.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_iqr.py
- **Tipo:** Detector de anomalia estatístico (fences por IQR)
- **Posicao no ensemble:** votante 1 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 1 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/6 ate fim da etapa 6/6) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar lancamentos com mont_mi fora dos limites estatisticos esperados por conta/area/sinal, usando limites aprendidos no treino e aplicados no score.

## 3. Fundamentação teórica

O metodo usa intervalo interquartil (IQR), definido por $IQR = Q3 - Q1$, para construir cercas inferiores e superiores.

No pipeline, as cercas sao:
$$
L = Q1 - k \cdot IQR, \quad U = Q3 + k \cdot IQR
$$
com $k = IQR\_MULTIPLIER$.

Um registro e anomalo se $mont\_mi < L$ ou $mont\_mi > U$.

Quando nao existe par especifico (no_conta_5d, area_depto, sign) com ao menos `IQR_MIN_GROUP_N` lancamentos no treino, o modelo usa fallback por (no_conta_1d, sign), tambem exigindo n >= `IQR_MIN_GROUP_N`; sem nenhum dos dois, a linha fica `no_match` (sem limites, nunca atipica). Com n muito pequeno o IQR e ~0 e qualquer valor diferente viraria atipico (evidencia: par com um unico lancamento de 500,00 marcava 500,01 e 499,00).

**Referências (ABNT):**

- HYNDMAN, Rob J. et al. Boxplots. In: WEIRD Data. Disponivel em: <https://otexts.com/weird/05-boxplots.html>. Acesso em: 15 mar. 2026.
- TUKEY, John W. Exploratory Data Analysis. Reading, MA: Addison-Wesley, 1977.

### 3.1 Intuição e Modelo Matemático (Didático)

A ideia central do IQR e separar o que e variação normal do que e valor extremo usando quartis, que sao robustos a outliers. Em vez de media e desvio-padrão (sensitivos a caudas), usamos a regiao central da amostra.

Passo a passo por grupo:

1. Ordenar os valores e obter $Q1$ (25%) e $Q3$ (75%).
2. Calcular $IQR = Q3 - Q1$.
3. Definir limites por escala $k$:

$$
L = Q1 - k\cdot IQR,\qquad U = Q3 + k\cdot IQR
$$

1. Classificar:

$$
atipico(x)=\mathbb{1}[x<L\ \text{ou}\ x>U]
$$

Intuição pratica: se o grupo tem dispersao pequena, o IQR fica pequeno e o metodo fica mais sensivel; se o grupo e naturalmente volatil, o IQR cresce e os limites abrem, reduzindo falsos positivos.

## 4. Adaptações para o contexto BNDES

1. Segmentacao por sinal (positive/negative) do `mont_mi` BRUTO, igual ao dict_iqr (calculado por features.py sobre mont_mi bruto, com `n`, `q1`, `q3`): um valor positivo raro em conta devedora usa as estatisticas do grupo positivo real. `mont_mi` NaN fica sem sinal (`no_match`).
2. Fallback por no_conta_1d quando o par nao existe no dict ou tem n < `IQR_MIN_GROUP_N`; `no_match` quando nem o fallback tem n suficiente. As contagens por nivel (`par_no_conta_5d_area_depto`, `fallback_no_conta_1d`, `fallback_1d_por_n_pequeno`, `no_match`) sao impressas e registradas no log da etapa 5, com aviso quando ha `no_match`.
3. Enriquecimento de saída com avg/median do mesmo nivel de referência usado no limite.
4. Output final contem apenas atipicos (atipico == 1).
5. `area_depto` normalizada como nos modelos (strip; nulo/vazio -> "AUTO") no painel e no dict antes do merge.
6. O dict precisa declarar `feature = "mont_mi"` (quando presente) e ter a coluna `n`; senao erro pedindo reexecucao de features.py.

## 5. Premissas adotadas

1. Distribuições por conta/area/sinal possuem quartis informativos.
2. Dict de treino (dict_iqr.json) representa comportamento normal do período.
3. Fallback por no_conta_1d preserva sinal util quando granularidade fina e escassa.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| IQR_MULTIPLIER | 3.0 | IQR_MULTIPLIER | Regra mais conservadora que 1.5 para reduzir falso positivo em caudas naturais. Segundo Tukey 3.0 é sinalizador de anomalia extrema. |
| IQR_MIN_GROUP_N | 5 | IQR_MIN_GROUP_N | grupos (par ou no_conta_1d) com menos lancamentos no treino nao definem limites |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_score.parquet | id, emp, no_doc, tipo_doc, no_conta_5d, area_depto, data_lancto, mont_mi | Chaves de identificacao + valor para teste de limite |
| dict_iqr.json | rows/rows_no_conta_1d com n, iqr, lower_bound, upper_bound, avg, median (sobre mont_mi bruto) | Limites de referência por par e fallback |

## 8. Saídas produzidas

### 8.0 Referência de contrato de artefatos

Este documento segue o contrato base de artefatos definido em:

- src/docs/template_spec_doc_artifacts.md (governança geral)
- src/docs/template_doc_artifacts_schemas_operacionais.md (schema base de output/joblib-meta)
- src/docs/template_doc_artifacts_transversais.md (dict_iqr, ruler, embeddings, benford, ik_meta)
- src/docs/template_doc_artifacts_checklist.md (critérios de revisao)

As secoes 8.1+ deste arquivo registram os deltas as-is do modelo sobre esse contrato base.

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/iqr.parquet | Parquet snappy | Registros anomalos e limites usados |
| output/iqr.csv | CSV BRL | Mesmo conteúdo para leitura operacional |

**Padroes de serializacao aplicados:**

- Parquet: compressão snappy.
- CSV: codificacao utf-8, separador ;, data em padrão brasileiro (dd/mm/aaaa) e números no padrão brasileiro (milhar com ponto e decimal com virgula).
- joblib: nao aplicavel neste modelo.

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador do lancamento | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data do lancamento | Contexto temporal |
| mont_mi | float | Valor monetario | Variavel avaliada |
| iqr | float | IQR aplicado | Dispersao do grupo |
| upper_bound | float | Limite superior | Acima disto vira atipico |
| lower_bound | float | Limite inferior | Abaixo disto vira atipico |
| atipico | int8 | Flag binaria | 1 = fora dos limites |
| iqr_nivel | str | Nivel de match | par_no_conta_5d_area_depto / fallback_no_conta_1d (no_match nunca aparece: nao e atipico) |
| avg | float | Media de referência | Contextualizacao |
| median | float | Mediana de referência | Contextualizacao robusta |

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega painel_score.
2. Valida colunas obrigatorias.
3. Prepara chaves no_conta_1d (de no_conta_5d), area_depto normalizada e sign (mont_mi bruto; NaN sem sinal).
4. Carrega dict_iqr (nivel par e fallback 1d, com n).
5. Faz merge com referências, escolhe o nivel (par/fallback/no_match por `IQR_MIN_GROUP_N`), aplica a regra de limite e registra as contagens por nivel.
6. Filtra atipicos e salva parquet/csv.

### 9.2 Formula de score/regra

Regra de classificação binaria:
$$
atipico = \mathbb{1}[mont\_mi < lower\_bound \; \lor \; mont\_mi > upper\_bound]
$$

Complexidade aproximada:

- Score: $O(n)$ apos joins (desconsiderando custo de merge hash).

### 9.3 Sinal do score

- **Direção:** binario (nao ha score continuo nativo no arquivo do modelo)
- **Regra:** atipico = 1 quando fora dos limites.

## 10. Stack tecnologico

| Componente | Biblioteca | Observacao |
| --- | --- | --- |
| IO parquet | pyarrow | escrita snappy |
| Dados tabulares | pandas | merges e filtros |
| Progresso | tqdm | barra de etapas |

## 11. Logging e drift

- log_execution_event em 6 etapas no pipeline_log.jsonl (com `--train-only`: um unico evento `train-only - sem treino (no-op)`).
- Nao ha log_drift_event dedicado neste modelo.

## 12. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_iqr.py | 23 | validação de colunas, preparo de chaves (strip de area, NaN sem sinal), carga de dicionario (feature bruta, coluna n), fallback por n < IQR_MIN_GROUP_N, no_match contado e nunca atipico, sinal do mont_mi bruto, deteccao, formatacao BRL e main (contagens no log); treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main; `--recalibrate` no-op e exclusivo) |

### 12.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 13. Treino apartado do score (`--train-only`)

- O IQR nao tem treino neste modulo: os limites (n/q1/q3 por grupo) vem de `model_artifacts/dict_iqr.json`, gerado por `src/features.py` sobre o painel de treino. O "treino" do IQR e, portanto, o features.py.
- `python src/models/_iqr.py --train-only` e um no-op coerente com os demais modelos: imprime `Modo: train-only. IQR sem treino neste modulo ...`, registra um evento no pipeline_log e termina sem ler `painel_score` (pode nem existir) e sem gravar `output/iqr.*`. E mutuamente exclusivo com `--score-only` (que, como a execucao padrao, aplica o dict_iqr ao painel_score).
- `--recalibrate` tambem e no-op por paridade (o IQR nao usa contamination; o limite e Q1/Q3 -/+ `IQR_MULTIPLIER` x IQR do dict_iqr.json): imprime `Modo: recalibrate. IQR nao usa contamination ...; nada a fazer.`, registra um evento JSON (`recalibrate - sem contamination (no-op)`) e sai com 0, sem ler painel_score nem dict_iqr; exclusivo com `--train-only`/`--score-only`.
- `--train-only` seguido de `--score-only` gera o mesmo output da execucao padrao; o orquestrador (`python src/run_pipeline.py models --train-only`) nao exige painel_score nem dict_iqr so para o IQR.
- Teste: `tests/test_iqr.py` (no-op sem painel_score) e `tests/test_score_only_roundtrip.py -k iqr` (`test_train_only_without_score_panel_then_score_only`).
