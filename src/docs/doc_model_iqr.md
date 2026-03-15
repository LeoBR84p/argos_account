# doc_model_iqr.md

## 1. Identificacao
- **Arquivo:** _iqr.py
- **Tipo:** Detector de anomalia estatistico (fences por IQR)
- **Posicao no ensemble:** votante 1 de 16
- **Execucao tipica:** 1 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/6 ate fim da etapa 6/6) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Detectar lancamentos com mont_mi fora dos limites estatisticos esperados por conta/area/sinal, usando limites aprendidos no treino e aplicados no score.

## 3. Fundamentacao teorica
O metodo usa intervalo interquartil (IQR), definido por $IQR = Q3 - Q1$, para construir cercas inferiores e superiores.

No pipeline, as cercas sao:
$$
L = Q1 - k \cdot IQR, \quad U = Q3 + k \cdot IQR
$$
com $k = IQR\_MULTIPLIER$.

Um registro e anomalo se $mont\_mi < L$ ou $mont\_mi > U$.

Quando nao existe par especifico (no_conta_5d, area_depto, sign), o modelo usa fallback por (no_conta_1d, sign), reduzindo falhas por escassez de historico fino.

**Referencias (ABNT):**
- HYNDMAN, Rob J. et al. Boxplots. In: WEIRD Data. Disponivel em: <https://otexts.com/weird/05-boxplots.html>. Acesso em: 15 mar. 2026.
- TUKEY, John W. Exploratory Data Analysis. Reading, MA: Addison-Wesley, 1977.

## 4. Adaptacoes para o contexto BNDES
1. Segmentacao por sinal (positive/negative) para respeitar assimetria de debito/credito.
2. Fallback por no_conta_1d quando nao ha par fino no dict.
3. Enriquecimento de saida com avg/median do mesmo nivel de referencia usado no limite.
4. Output final contem apenas atipicos (atipico == 1).

## 5. Premissas adotadas
1. Distribuicoes por conta/area/sinal possuem quartis informativos.
2. Dict de treino (dict_iqr.json) representa comportamento normal do periodo.
3. Fallback por no_conta_1d preserva sinal util quando granularidade fina e escassa.

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| IQR_MULTIPLIER | 3.0 | IQR_MULTIPLIER | Regra mais conservadora que 1.5 para reduzir falso positivo em caudas naturais. Segundo Tukey 3.0 é sinalizador de anomalia extrema. |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| painel_score.parquet | id, emp, no_doc, tipo_doc, no_conta_5d, area_depto, data_lancto, mont_mi | Chaves de identificacao + valor para teste de limite |
| dict_iqr.json | rows/rows_no_conta_1d com iqr, lower_bound, upper_bound, avg, median | Limites de referencia por par e fallback |

## 8. Saidas produzidas

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteudo |
|---|---|---|
| output/iqr.parquet | Parquet zstd | Registros anomalos e limites usados |
| output/iqr.csv | CSV BRL | Mesmo conteudo para leitura operacional |

**Padroes de serializacao aplicados:**
- Parquet: compressao zstd.
- CSV: codificacao utf-8, separador ;, data em padrao brasileiro (dd/mm/aaaa) e numeros no padrao brasileiro (milhar com ponto e decimal com virgula).
- joblib: nao aplicavel neste modelo.

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
|---|---|---|---|
| id | str | Identificador do lancamento | Chave tecnica |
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
| iqr_nivel | str | Nivel de match | par_no_conta_5d_area_depto / fallback_no_conta_1d |
| avg | float | Media de referencia | Contextualizacao |
| median | float | Mediana de referencia | Contextualizacao robusta |

### 8.3 Contribuicao ao ensemble
- **Campo de voto:** atipico_iqr
- **Campo de grau:** atipico_degree_iqr [VERIFICAR COM AUTOR] (ensembler espera campo de grau por modelo; confirmar convencao final para IQR)
- **Perfil tipico de voto:** outliers de magnitude clara por grupo estatistico.

## 9. Especificacao tecnica

### 9.1 Pipeline
1. Carrega painel_score.
2. Valida colunas obrigatorias.
3. Prepara chaves no_conta_1d e sign.
4. Carrega dict_iqr (nivel par e fallback 1d).
5. Faz merge com referencias e aplica regra de limite.
6. Filtra atipicos e salva parquet/csv.

### 9.2 Formula de score/regra
Regra de classificacao binaria:
$$
atipico = \mathbb{1}[mont\_mi < lower\_bound \; \lor \; mont\_mi > upper\_bound]
$$

Complexidade aproximada:
- Score: $O(n)$ apos joins (desconsiderando custo de merge hash).

### 9.3 Sinal do score
- **Direcao:** binario (nao ha score continuo nativo no arquivo do modelo)
- **Regra:** atipico = 1 quando fora dos limites.

## 10. Stack tecnologico

| Componente | Biblioteca | Observacao |
|---|---|---|
| IO parquet | pyarrow | escrita zstd |
| Dados tabulares | pandas | merges e filtros |
| Progresso | tqdm | barra de etapas |

## 11. Logging e drift
- log_execution_event em 6 etapas no pipeline_log.jsonl.
- Nao ha log_drift_event dedicado neste modelo.

## 12. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_iqr.py | 5 | validacao de colunas, preparo de chaves, carga de dicionario, deteccao e formatacao BRL |
