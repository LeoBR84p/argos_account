# doc_features.md

Última versão em: 22/09/2026

## 1. Identificação

- **Arquivo:** src/features.py
- **Tipo:** Pipeline de engenharia de features
- **Tempo de execução (benchmark):** 4-6 min - medido no log/pipeline_log.jsonl das execucoes completas desde 26/03/2026 (inicio da etapa 1/5 ate fim da etapa 5/5), antes das otimizacoes de 22/09/2026 (leitura so das colunas usadas, lookups por alinhamento de indice e groupby.rolling) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM, sem CUDA

## 2. Objetivo

Gerar os paineis de treino/teste/score com transformacoes numericas e categoricas padronizadas para os detectores do ensemble.

## 3. Posicao no pipeline completo

ingestion.py -> features.py -> models/_*.py -> outcome_reader.py/probability.py/analyze_ia.py

Dependencias anteriores: input/lanc_contabeis_sap.parquet disponivel.

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| input/lanc_contabeis_sap.parquet | Base consolidada para construir paineis e dicionarios de referência |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| input/processed/painel_train.parquet | Painel de treino (data_lancto <= END_TRAIN - TEST_HOLDOUT_MONTHS meses) com mont_mi_w/mont_mi_wz e features finais |
| input/processed/painel_test.parquet | Particao temporal de teste: ultimos TEST_HOLDOUT_MONTHS meses do periodo de treino (data_lancto > cutoff). Entra no ajuste final dos modelos junto com o treino; os diagnosticos fora da amostra usam modelos auxiliares ajustados so no painel_train |
| input/processed/painel_score.parquet | Painel de score com mont_mi_z e mesmas features de inferencia |
| model_artifacts/dict_iqr.json | Limites IQR por (no_conta_5d, area_depto, sign) + fallback por no_conta_1d; cada linha traz n, q1, q3, iqr, lower_bound, upper_bound, avg, median |
| model_artifacts/ruler.json | Regua de padronizacao (mean/std de mont_mi_w so no painel_train) |

## 6. Funcionamento

1. Carrega base parquet de entrada lendo apenas as colunas usadas (LOAD_COLUMNS) e normaliza area_depto uma unica vez (nulo/vazio -> AUTO, mantendo o dtype category em memoria; nos paineis gravados area_depto continua string).
2. Construi lookup de dias_ultimo/e_primeiro por (area_depto, no_conta_5d).
3. Construi lookup log1p_var_median_3m por janela movel de 92 dias no mesmo agrupamento (groupby.rolling("92D") na ordem data_lancto, no_doc; datas duplicadas incluem apenas as linhas anteriores na ordem).
4. Build train/test:
   - filtra START_TRAIN..END_TRAIN e anexa os lookups por alinhamento de indice (equivalente ao merge por id, que e unico)
   - aplica winsorizacao por primeiro digito de conta
   - salva dict_iqr.json sobre o periodo de treino inteiro (painel_train + painel_test, coerente com o ajuste final dos modelos em train+test; no_conta_1d derivado de no_conta_5d, a mesma regra do score em _iqr.py; chave ausente vira null)
   - faz split temporal (ver 6.2): cutoff = END_TRAIN - TEST_HOLDOUT_MONTHS meses; painel_train = data_lancto <= cutoff; painel_test = data_lancto > cutoff; loga o cutoff e as contagens treino/teste por no_conta_1d; painel vazio gera ValueError
   - gera mont_mi_wz e salva ruler.json (mean/std so do painel_train)
5. Build score:
   - filtra START_SCORE..END_SCORE e anexa os lookups
   - usa mont_mi bruto e padroniza com ruler do treino para gerar mont_mi_z
6. Aplica features finais (sin_data, cos_data, tipo_doc_hot) e grava paineis parquet.
7. Loga cada etapa no pipeline_log.jsonl (contagens via metadata do parquet).

## 6.1 Modo score-only

`python src/features.py --score-only` (ou `main(score_only=True)`) executa apenas as etapas 1, 2, 3 e 5: gera `painel_score.parquet` com o `ruler.json` existente em `model_artifacts/`, sem recalcular `ruler.json` nem `dict_iqr.json` e sem reescrever `painel_train`/`painel_test`. Se `ruler.json` nao existir, falha com `FileNotFoundError` antes de ler a base. Os lookups continuam calculados na base completa porque `dias_ultimo` e `log1p_var_median_3m` dependem do historico anterior ao periodo de score. E o modo a usar para pontuar um periodo novo com modelos ja treinados (`src/models/_<m>.py --score-only`).

## 6.2 Split temporal train/test

```text
cutoff      = END_TRAIN - TEST_HOLDOUT_MONTHS meses   (pd.DateOffset)
painel_train = linhas com START_TRAIN <= data_lancto <= cutoff
painel_test  = linhas com cutoff < data_lancto <= END_TRAIN
```

Exemplo: END_TRAIN = 2025-12-31 e TEST_HOLDOUT_MONTHS = 3 -> cutoff = 2025-09-30; um lancamento de 30/09/2025 vai para o painel_train e um de 01/10/2025 vai para o painel_test.

Motivos da troca do split aleatorio estratificado (TEST_TO_TRAIN_RATIO, removido) pelo split temporal:

- medir deriva: o painel_test reproduz a situacao real de uso (modelo ajustado no passado, pontuando meses seguintes), permitindo comparar a taxa de alertas e o threshold fora da amostra com os do treino;
- janelas temporais: o split aleatorio espalhava linhas vizinhas de uma mesma serie entre treino e teste, quebrando as janelas deslizantes do TCN autoencoder; com o corte por data cada painel contem series continuas.

Regras: painel_train ou painel_test vazio gera `ValueError` explicativo (revisar START_TRAIN/END_TRAIN/TEST_HOLDOUT_MONTHS); data_lancto nula tambem gera `ValueError`. A regua (`ruler.json`) e calculada so no painel_train (meses mais antigos); `dict_iqr.json` continua no periodo de treino inteiro. A estratificacao por no_conta_1d deixou de existir; as contagens por no_conta_1d sao apenas logadas.

## 7. Parâmetros relevantes

- START_TRAIN, END_TRAIN, START_SCORE, END_SCORE.
- IQR_MULTIPLIER.
- DOC_AUTO.
- TEST_HOLDOUT_MONTHS (default 3): tamanho, em meses, do painel_test ao final do periodo de treino.

## 7.1 Padrão de serializacao e compressão

- Parquet: compressão snappy para painel_train, painel_test e painel_score.
- CSV: nao aplicavel neste script.
- joblib: nao aplicavel neste script.

## 8. Cálculo das features — formulas e exemplos numericos

### mont_mi_w

**O que representa:** versão winsorizada de mont_mi para reduzir impacto de extremos no treino.

**Formula:**

```text
mont_mi_w = clip(mont_mi, q01_grupo, q99_grupo)
grupo = primeiro digito de no_conta_5d
```

**Exemplo simbolico:**

```text
se mont_mi = V, q01_grupo = L e q99_grupo = U,
mont_mi_w = min(max(V, L), U)
```

**Casos extremos:** NaN permanece NaN e e removido antes do split de treino.
**Consumida por:** varios modelos no treino (direta ou indiretamente via mont_mi_wz e referências).

### mont_mi_wz

**O que representa:** padronizacao z-score de mont_mi_w com regua do treino.

**Formula:**

```text
mont_mi_wz = (mont_mi_w - mean_train) / std_train
```

**Exemplo simbolico:**

```text
se mont_mi_w = W, mean_train = mu e std_train = sigma,
mont_mi_wz = (W - mu) / sigma
```

**Casos extremos:** se std_train invalido ou zero, código fixa std_train = 1.0.
**Consumida por:** treino de modelos quando mont_mi_z nao existe no painel de treino.

### mont_mi_z

**O que representa:** padronizacao de mont_mi bruto no score usando regua aprendida no treino.

**Formula:**

```text
mont_mi_z = (mont_mi - mean_train) / std_train
```

**Exemplo simbolico:**

```text
se mont_mi = V, mean_train = mu e std_train = sigma,
mont_mi_z = (V - mu) / sigma
```

**Casos extremos:** std_train invalido gera ValueError.
**Consumida por:** modelos de score (ex.: isoforest, iqr usa mont_mi bruto + limites).

### sin_data e cos_data

**O que representam:** codificacao ciclica do dia do ano para sazonalidade.

**Formula:**

```text
angle = 2*pi*day_of_year/365
sin_data = sin(angle)
cos_data = cos(angle)
```

**Exemplo simbolico:**

```text
para day_of_year = d:
sin_data = sin(2*pi*d/365)
cos_data = cos(2*pi*d/365)
```

**Justificativa técnica (período 365 vs período 3):**
sin_data e cos_data calculados sobre o dia do ano (período 365) sao superiores a codificacao por mes no trimestre (período 3) por tres razoes objetivas:

1. Preservam granularidade diaria: cada dia tem coordenadas unicas, enquanto a codificacao trimestral atribui coordenadas identicas a todos os dias de janeiro, fevereiro e marco, independentemente do dia.
2. Mantem a sazonalidade anual completa: janeiro e abril tem coordenadas distintas no dia do ano, mas coordenadas identicas na codificacao trimestral, o que faz o modelo perder a capacidade de distinguir 1T de 2T de 3T de 4T, informação relevante para dados contabeis do BNDES com padroes orcamentarios e de repasse anuais.
3. A codificacao trimestral tem um defeito estrutural com período 3: sin(2*pi*1/3) = sin(2*pi*2/3) ~ 0.866, fazendo com que mes 1 e mes 2 do trimestre tenham seno identico e difiram apenas no cosseno, reduzindo a efetividade da codificacao circular para um período tao curto.

**Casos extremos:** datas invalidas viram NaT antes de cálculo; valores ficam em [-1, 1].
**Consumidas por:** modelos baseados em padrão temporal.

### tipo_doc_hot

**O que representa:** flag binaria de tipo_doc pertencente a DOC_AUTO.

**Formula:**

```text
tipo_doc_hot = 1 se upper(strip(tipo_doc)) em DOC_AUTO, senao 0
```

**Exemplo simbolico:**

```text
tipo_doc = t
tipo_doc_hot = I(t em DOC_AUTO)
```

**Casos extremos:** strings vazias/nao mapeadas viram 0.
**Consumida por:** varios modelos (incluindo isoforest).

### dias_ultimo

**O que representa:** diferenca em dias para o lancamento anterior do mesmo (area_depto, no_conta_5d).

**Formula:**

```text
dias_ultimo = data_lancto_atual - data_lancto_anterior_do_grupo
```

**Exemplo simbolico:**

```text
se data_atual = D_t e anterior = D_{t-1},
dias_ultimo = (D_t - D_{t-1}).days
```

**Casos extremos:** primeiro registro do grupo fica NaN.
**Consumida por:** modelos com sensibilidade a ritmo/frequência.

### e_primeiro

**O que representa:** indicador de primeiro evento no grupo (area_depto, no_conta_5d).

**Formula:**

```text
e_primeiro = 1 se nao existe data anterior no grupo; senao 0
```

**Exemplo simbolico:**

```text
e_primeiro = I(prev_date is NaN)
```

**Casos extremos:** sempre inteiro nullable no lookup, convertido conforme consumo.
**Consumida por:** modelos com feature de inicio de histórico.

### log1p_var_median_3m

**O que representa:** variação assinada entre valor atual e mediana movel de 92 dias no grupo.

**Formula:**

```text
ratio = mont_mi / rolling_median_92d
log1p_var_median_3m = sign(ratio) * log1p(abs(ratio))
```

**Exemplo simbolico:**

```text
se mont_mi = V e mediana_92d = M,
ratio = V/M
feature = sign(ratio)*log1p(abs(ratio))
```

**Casos extremos:** mediana 0 gera NaN no denominador para evitar divisao invalida.
**Consumida por:** detectores com foco em variação relativa (ex.: isoforest).

### 8.1 Exemplos numericos reais (snapshot operacional)

Fonte dos exemplos:

- `output/analise_202510-202512.csv` (amostra de registros reais do período de score).
- `model_artifacts/ruler.json` (regua de padronizacao aprendida no treino).

Regua usada no score (`ruler.json`):

- `mean_train = 37604.429274954455`
- `std_train = 31850339.3112527`

Conjunto selecionado de registros:

| Registro | no_doc | tipo_doc | no_conta_5d | data_lancto | mont_mi | dias_ultimo | e_primeiro | tipo_doc_hot |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| R1 | 102637847 | RP | 22900 | 01/10/2025 | -236937353.07 | 0 | 0 | 1 |
| R2 | 102637847 | RP | 22900 | 01/10/2025 | 236937353.07 | 1 | 0 | 1 |
| R3 | 102659660 | FB | 23701 | 01/10/2025 | -236937353.07 | 1 | 0 | 0 |
| R4 | 102647100 | D0 | 11802 | 13/10/2025 | 1935147.40 | (vazio) | 1 | 1 |

Observacao: R4 aparece como primeiro evento do grupo (`e_primeiro=1`), por isso `dias_ultimo` fica vazio/NaN.

#### 8.1.1 Cálculo real de mont_mi_z (score)

Formula aplicada no score:
`mont_mi_z = (mont_mi - mean_train) / std_train`

Resultados numericos para a amostra:

- R1: `(-236937353.07 - 37604.4293) / 31850339.3113 = -7.4402647703`
- R2: `( 236937353.07 - 37604.4293) / 31850339.3113 =  7.4379034498`
- R3: `(-236937353.07 - 37604.4293) / 31850339.3113 = -7.4402647703`

#### 8.1.2 Cálculo real de tipo_doc_hot

Regra: `tipo_doc_hot = 1` se `tipo_doc` pertence a `DOC_AUTO`; caso contrario `0`.

Aplicacao na amostra:

- R1 (`RP`) -> `1` (token presente em `DOC_AUTO`)
- R3 (`FB`) -> `0` (token fora de `DOC_AUTO`)
- R4 (`D0`) -> `1` (token presente em `DOC_AUTO`)

#### 8.1.3 Cálculo real de sin_data e cos_data

Para `01/10/2025`, temos `day_of_year = 274`.

`angle = 2*pi*274/365 = 4.71669253196495`

Valores:

- `sin_data = sin(angle) = -0.99999073973619`
- `cos_data = cos(angle) =  0.00430353829624`

Esses valores valem para R1, R2 e R3 (mesma `data_lancto`).

#### 8.1.4 Cálculo real de dias_ultimo e e_primeiro

Regra por grupo `(area_depto, no_conta_5d)` ordenado por `(data_lancto, no_doc)`:

- `dias_ultimo = data_atual - data_anterior_do_grupo`
- `e_primeiro = 1` quando nao existe anterior no grupo.

Aplicacao na amostra:

- R1: `dias_ultimo=0`, `e_primeiro=0`.
- R2: `dias_ultimo=1`, `e_primeiro=0`.
- R4: sem anterior no grupo -> `e_primeiro=1` e `dias_ultimo=NaN`.

Conclusão pratica:

- a amostra mostra, com dados reais, os tres comportamentos esperados: repeticao no mesmo dia (`dias_ultimo=0`), intervalo positivo (`dias_ultimo>0`) e primeiro evento (`e_primeiro=1`).

## 9. Testes relacionados

| Arquivo de teste | Cobertura principal |
| --- | --- |
| tests/test_features.py (33 testes) | Normalização, codificacao ciclica, winsorizacao, lookups, serializacao de artefatos, modo score-only, split temporal (cutoff, fronteira inclusiva no treino/exclusiva no teste, painel vazio -> ValueError, regua so no painel_train e dict_iqr no periodo inteiro) e testes de equivalencia contra as implementacoes anteriores (rolling por grupo, alinhamento vs merge e dict_iqr com valores identicos) |
