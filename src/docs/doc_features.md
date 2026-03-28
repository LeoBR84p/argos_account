# doc_features.md

## 1. Identificacao
- **Arquivo:** features.py
- **Tipo:** Pipeline de engenharia de features
- **Tempo de execucao (benchmark):** 34 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/5 ate fim da etapa 5/5) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Gerar os paineis de treino/teste/score com transformacoes numericas e categoricas padronizadas para os detectores do ensemble.

## 3. Posicao no pipeline completo

ingestion.py -> features.py -> models/_*.py -> ensembler.py

Dependencias anteriores: input/lanc_contabeis_sap.parquet disponivel.

## 4. Dados de entrada

| Arquivo | Motivo |
|---|---|
| input/lanc_contabeis_sap.parquet | Base consolidada para construir paineis e dicionarios de referencia |

## 5. Saidas produzidas

| Arquivo | Conteudo |
|---|---|
| input/processed/painel_train.parquet | Painel de treino com mont_mi_w/mont_mi_wz e features finais |
| input/processed/painel_test.parquet | Holdout local estratificado por no_conta_1d |
| input/processed/painel_score.parquet | Painel de score com mont_mi_z e mesmas features de inferencia |
| src/models/artifacts/dict_iqr.json | Limites IQR por (no_conta_5d, area_depto, sign) + fallback por no_conta_1d |
| src/models/artifacts/ruler.json | Regua de padronizacao (mean/std do treino winsorizado) |

## 6. Funcionamento
1. Carrega base parquet de entrada.
2. Construi lookup de dias_ultimo/e_primeiro por (area_depto, no_conta_5d).
3. Construi lookup log1p_var_median_3m por janela movel de 92 dias no mesmo agrupamento.
4. Build train/test:
   - filtra START_TRAIN..END_TRAIN
   - aplica winsorizacao por primeiro digito de conta
   - salva dict_iqr.json
   - faz split estratificado por no_conta_1d com TEST_TO_TRAIN_RATIO
   - gera mont_mi_wz e salva ruler.json
5. Build score:
   - filtra START_SCORE..END_SCORE
   - usa mont_mi bruto e padroniza com ruler do treino para gerar mont_mi_z
6. Aplica features finais (sin_data, cos_data, tipo_doc_hot, area_depto normalizado) e grava paineis parquet.
7. Loga cada etapa no pipeline_log.jsonl.

## 7. Parametros relevantes
- START_TRAIN, END_TRAIN, START_SCORE, END_SCORE.
- IQR_MULTIPLIER.
- DOC_AUTO.
- TEST_TO_TRAIN_RATIO.

## 7.1 Padrao de serializacao e compressao
- Parquet: compressao snappy para painel_train, painel_test e painel_score.
- CSV: nao aplicavel neste script.
- joblib: nao aplicavel neste script.

## 8. Calculo das features — formulas e exemplos numericos

### mont_mi_w
**O que representa:** versao winsorizada de mont_mi para reduzir impacto de extremos no treino.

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
**Consumida por:** varios modelos no treino (direta ou indiretamente via mont_mi_wz e referencias).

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

**Casos extremos:** se std_train invalido ou zero, codigo fixa std_train = 1.0.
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

**Justificativa tecnica (periodo 365 vs periodo 3):**
sin_data e cos_data calculados sobre o dia do ano (periodo 365) sao superiores a codificacao por mes no trimestre (periodo 3) por tres razoes objetivas:
1. Preservam granularidade diaria: cada dia tem coordenadas unicas, enquanto a codificacao trimestral atribui coordenadas identicas a todos os dias de janeiro, fevereiro e marco, independentemente do dia.
2. Mantem a sazonalidade anual completa: janeiro e abril tem coordenadas distintas no dia do ano, mas coordenadas identicas na codificacao trimestral, o que faz o modelo perder a capacidade de distinguir 1T de 2T de 3T de 4T, informacao relevante para dados contabeis do BNDES com padroes orcamentarios e de repasse anuais.
3. A codificacao trimestral tem um defeito estrutural com periodo 3: sin(2*pi*1/3) = sin(2*pi*2/3) ~ 0.866, fazendo com que mes 1 e mes 2 do trimestre tenham seno identico e difiram apenas no cosseno, reduzindo a efetividade da codificacao circular para um periodo tao curto.

**Casos extremos:** datas invalidas viram NaT antes de calculo; valores ficam em [-1, 1].
**Consumidas por:** modelos baseados em padrao temporal.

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
**Consumida por:** modelos com sensibilidade a ritmo/frequencia.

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
**Consumida por:** modelos com feature de inicio de historico.

### log1p_var_median_3m
**O que representa:** variacao assinada entre valor atual e mediana movel de 92 dias no grupo.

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
**Consumida por:** detectores com foco em variacao relativa (ex.: isoforest).

### 8.1 Exemplos numericos reais (snapshot operacional)
Fonte dos exemplos:
- `output/analise_202510-202512.csv` (amostra de registros reais do periodo de score).
- `src/models/artifacts/ruler.json` (regua de padronizacao aprendida no treino).

Regua usada no score (`ruler.json`):
- `mean_train = 37604.429274954455`
- `std_train = 31850339.3112527`

Conjunto selecionado de registros:

| Registro | no_doc | tipo_doc | no_conta_5d | data_lancto | mont_mi | dias_ultimo | e_primeiro | tipo_doc_hot |
|---|---:|---|---|---|---:|---:|---:|---:|
| R1 | 102637847 | RP | 22900 | 01/10/2025 | -236937353.07 | 0 | 0 | 1 |
| R2 | 102637847 | RP | 22900 | 01/10/2025 | 236937353.07 | 1 | 0 | 1 |
| R3 | 102659660 | FB | 23701 | 01/10/2025 | -236937353.07 | 1 | 0 | 0 |
| R4 | 102647100 | D0 | 11802 | 13/10/2025 | 1935147.40 | (vazio) | 1 | 1 |

Observacao: R4 aparece como primeiro evento do grupo (`e_primeiro=1`), por isso `dias_ultimo` fica vazio/NaN.

#### 8.1.1 Calculo real de mont_mi_z (score)
Formula aplicada no score:
`mont_mi_z = (mont_mi - mean_train) / std_train`

Resultados numericos para a amostra:
- R1: `(-236937353.07 - 37604.4293) / 31850339.3113 = -7.4402647703`
- R2: `( 236937353.07 - 37604.4293) / 31850339.3113 =  7.4379034498`
- R3: `(-236937353.07 - 37604.4293) / 31850339.3113 = -7.4402647703`

#### 8.1.2 Calculo real de tipo_doc_hot
Regra: `tipo_doc_hot = 1` se `tipo_doc` pertence a `DOC_AUTO`; caso contrario `0`.

Aplicacao na amostra:
- R1 (`RP`) -> `1` (token presente em `DOC_AUTO`)
- R3 (`FB`) -> `0` (token fora de `DOC_AUTO`)
- R4 (`D0`) -> `1` (token presente em `DOC_AUTO`)

#### 8.1.3 Calculo real de sin_data e cos_data
Para `01/10/2025`, temos `day_of_year = 274`.

`angle = 2*pi*274/365 = 4.71669253196495`

Valores:
- `sin_data = sin(angle) = -0.99999073973619`
- `cos_data = cos(angle) =  0.00430353829624`

Esses valores valem para R1, R2 e R3 (mesma `data_lancto`).

#### 8.1.4 Calculo real de dias_ultimo e e_primeiro
Regra por grupo `(area_depto, no_conta_5d)` ordenado por `(data_lancto, no_doc)`:
- `dias_ultimo = data_atual - data_anterior_do_grupo`
- `e_primeiro = 1` quando nao existe anterior no grupo.

Aplicacao na amostra:
- R1: `dias_ultimo=0`, `e_primeiro=0`.
- R2: `dias_ultimo=1`, `e_primeiro=0`.
- R4: sem anterior no grupo -> `e_primeiro=1` e `dias_ultimo=NaN`.

Conclusao pratica:
- a amostra mostra, com dados reais, os tres comportamentos esperados: repeticao no mesmo dia (`dias_ultimo=0`), intervalo positivo (`dias_ultimo>0`) e primeiro evento (`e_primeiro=1`).

## 9. Testes relacionados
| Arquivo de teste | Cobertura principal |
|---|---|
| unit_tests/test_features.py | Normalizacao, codificacao ciclica, split, winsorizacao, lookups e serializacao de artefatos |
