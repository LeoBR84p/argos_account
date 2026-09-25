# doc_features.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/features.py
- **Tipo:** Pipeline de engenharia de features
- **Tempo de execução (benchmark):** 4-6 min - medido no log/pipeline_log.jsonl das execucoes completas desde 26/03/2026 (inicio da etapa 1/5 ate fim da etapa 5/5), antes das otimizacoes de 22/09/2026 (leitura so das colunas usadas, lookups por alinhamento de indice e groupby.rolling) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM, sem CUDA

## 2. Objetivo

Gerar os paineis de treino/teste/score com transformacoes numericas e categoricas padronizadas para os detectores do ensemble.

## 3. Posicao no pipeline completo

ingestion.py -> features.py -> models/_*.py -> outcome_reader.py/probability.py/analyze_ia.py

Dependencias anteriores: input/lanc_contabeis_sap.parquet disponivel, extraido pela ingestao desde START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS (historico dos lookups).

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| input/lanc_contabeis_sap.parquet | Base consolidada para construir paineis e dicionarios de referência; as linhas anteriores a START_TRAIN (historico de FEATURE_HISTORY_LOOKBACK_DAYS dias) so alimentam os lookups e nao entram em nenhum painel |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| input/processed/painel_train.parquet | Painel de treino (START_TRAIN <= data_lancto <= END_TRAIN - TEST_HOLDOUT_MONTHS meses) com as colunas TRAIN_COLS: mont_mi e mont_mi_z (usados pelos modelos) e mont_mi_w/mont_mi_wz (so referencia) |
| input/processed/painel_test.parquet | Particao temporal de teste: ultimos TEST_HOLDOUT_MONTHS meses do periodo de treino (data_lancto > cutoff), mesmas colunas do painel_train. Entra no ajuste final dos modelos junto com o treino; os diagnosticos fora da amostra usam modelos auxiliares ajustados so no painel_train |
| input/processed/painel_score.parquet | Painel de score (SCORE_COLS): mont_mi e mont_mi_z com a mesma regua do treino e as mesmas features de inferencia |
| input/processed/painel_score_context.parquet | Contexto do TCN no score (contrato C2; `paths.PANEL_SCORE_CONTEXT_PATH`): para cada grupo (emp, no_conta_5d, area_depto) presente no painel_score, as ultimas TCN_CONTEXT_ROWS = 23 linhas com data_lancto < START_SCORE e mont_mi nao nulo disponiveis na base ingerida, com as MESMAS colunas (SCORE_COLS) e calculos do painel_score, ordenadas como o TCN ordena (chaves como str, data_lancto, id como str). Gravado nos modos normal e --score-only; linhas de contexto nunca sao pontuadas |
| model_artifacts/dict_iqr.json | `feature = "mont_mi"`: limites IQR do montante BRUTO por (no_conta_5d, area_depto, sign) + fallback por (no_conta_1d, sign); cada linha traz n, q1, q3, iqr, lower_bound, upper_bound, avg, median |
| model_artifacts/ruler.json | Regua de padronizacao: mean/std de mont_mi_w so no painel_train (`feature`, `mean`, `std`, `applied_to`, `fit_panel`) e, informativo, os cortes de winsorizacao por no_conta_1d (`winsorization`) |

## 6. Funcionamento

1. Carrega base parquet de entrada lendo apenas as colunas usadas (LOAD_COLUMNS) e valida data_lancto: aceita "YYYY-MM-DD" e "YYYY-MM-DD HH:MM:SS" (horario descartado); qualquer data invalida (NaT) interrompe a execucao aqui, antes dos lookups, com `ValueError` listando ate 5 exemplos (id e valor original). Normaliza area_depto uma unica vez (strip; nulo/vazio -> AUTO, mantendo o dtype category em memoria; nos paineis gravados area_depto continua string). Conta as linhas anteriores a START_TRAIN (historico) e avisa se nao houver nenhuma (base extraida sem o historico: lookups censurados a esquerda).
2. Ordena a base UMA vez por (area_depto, no_conta_5d, data_lancto, no_doc, id) (`_sorted_lookup_frame`, compartilhada pelos dois lookups) e constroi o lookup de dias_ultimo/e_primeiro por (area_depto, no_conta_5d) nessa ordem - o desempate final por id torna o resultado independente da ordem de leitura do parquet.
3. Constroi lookup log1p_var_median_3m: variacao relativa de |mont_mi| a mediana de |mont_mi| dos 92 dias ANTERIORES do mesmo grupo e do MESMO SINAL (so o passado; ver secao 8). Janela vetorizada: start/end por `searchsorted` numa chave (subgrupo, dia) e o mesmo kernel `rolling.median` (BaseIndexer), bit a bit igual ao `groupby(...).rolling("92D", closed="neither").median()` por (grupo, sinal); na base de 5M linhas os dois lookups caem de 34,3 s para 13,6 s.
4. Build train/test:
   - filtra START_TRAIN..END_TRAIN (historico fora) e anexa os lookups por alinhamento de indice (equivalente ao merge por id, que e unico)
   - descarta linhas com mont_mi nulo e loga a contagem (mesma politica do score; ver 6.3)
   - salva dict_iqr.json sobre mont_mi BRUTO do periodo de treino inteiro (painel_train + painel_test, coerente com o ajuste final dos modelos em train+test; no_conta_1d derivado de no_conta_5d, a mesma regra do score em _iqr.py; chave ausente vira null)
   - faz split temporal (ver 6.2): cutoff = END_TRAIN - TEST_HOLDOUT_MONTHS meses; painel_train = data_lancto <= cutoff; painel_test = data_lancto > cutoff; loga o cutoff e as contagens treino/teste por no_conta_1d; painel vazio gera ValueError
   - calcula os cortes de winsorizacao (p1/p99 por primeiro digito de no_conta_5d) SO no painel_train e os aplica ao painel_train e ao painel_test (mont_mi_w); digito ausente do painel_train usa o corte global do painel_train (contagem logada)
   - salva ruler.json (mean/std de mont_mi_w so do painel_train) e gera, nos dois paineis, mont_mi_z (bruto) e mont_mi_wz (referencia) com essa regua
5. Build score:
   - filtra START_SCORE..END_SCORE, anexa os lookups e descarta mont_mi nulo (contagem logada)
   - padroniza mont_mi bruto com o ruler.json do treino para gerar mont_mi_z (mesma coluna dos paineis de treino/teste)
   - grava tambem painel_score_context.parquet (`build_score_context`, contrato C2): por grupo TCN (emp, no_conta_5d, area_depto) do painel_score, as ultimas TCN_CONTEXT_ROWS linhas anteriores a START_SCORE (mont_mi nao nulo), com os mesmos lookups, regua, datas ciclicas e tipo_doc_hot, na ordem do TCN. Preselecao por codigos inteiros (so linhas com menos de 23 linhas estritamente posteriores no grupo) e desempate por id como str so nesse subconjunto (~3 s em 5M linhas). O TCN le esse arquivo no score para completar as primeiras janelas de cada grupo; sem historico o arquivo sai vazio (mesmas colunas)
6. Aplica features finais (sin_data, cos_data, tipo_doc_hot) e grava paineis parquet.
7. Loga cada etapa, aviso e erro de validacao como evento JSON no pipeline_log.jsonl (nunca texto puro); avisos tambem vao para o stdout e erros para o stderr.

## 6.1 Modo score-only

`python src/features.py --score-only` (ou `main(score_only=True)`) executa apenas as etapas 1, 2, 3 e 5: gera `painel_score.parquet` e `painel_score_context.parquet` com o `ruler.json` existente em `model_artifacts/`, sem recalcular `ruler.json` nem `dict_iqr.json` e sem reescrever `painel_train`/`painel_test`. Se `ruler.json` nao existir, falha com `FileNotFoundError` antes de ler a base. Paineis e artefatos gerados antes de 23/09/2026 (sem mont_mi/mont_mi_z no painel de treino, dict_iqr sobre mont_mi_w) exigem o pipeline completo e o retreino dos modelos. Os lookups continuam calculados na base completa porque `dias_ultimo` e `log1p_var_median_3m` dependem do historico anterior ao periodo de score. E o modo a usar para pontuar um periodo novo com modelos ja treinados (`src/models/_<m>.py --score-only`).

## 6.2 Split temporal train/test

```text
cutoff      = END_TRAIN - TEST_HOLDOUT_MONTHS meses   (pd.DateOffset; fim de mes se END_TRAIN for fim de mes)
painel_train = linhas com START_TRAIN <= data_lancto <= cutoff
painel_test  = linhas com cutoff < data_lancto <= END_TRAIN
```

Exemplo: END_TRAIN = 2025-12-31 e TEST_HOLDOUT_MONTHS = 3 -> cutoff = 2025-09-30; um lancamento de 30/09/2025 vai para o painel_train e um de 01/10/2025 vai para o painel_test. Com END_TRAIN = 2025-06-30 e 1 mes, o cutoff e 2025-05-31 (e nao 2025-05-30): o painel_test contem meses inteiros.

Motivos da troca do split aleatorio estratificado (TEST_TO_TRAIN_RATIO, removido) pelo split temporal:

- medir deriva: o painel_test reproduz a situacao real de uso (modelo ajustado no passado, pontuando meses seguintes), permitindo comparar a taxa de alertas e o threshold fora da amostra com os do treino;
- janelas temporais: o split aleatorio espalhava linhas vizinhas de uma mesma serie entre treino e teste, quebrando as janelas deslizantes do TCN autoencoder; com o corte por data cada painel contem series continuas.

Regras: painel_train ou painel_test vazio gera `ValueError` explicativo (revisar START_TRAIN/END_TRAIN/TEST_HOLDOUT_MONTHS); data_lancto nula tambem gera `ValueError`. Os cortes de winsorizacao e a regua (`ruler.json`) sao calculados so no painel_train (meses mais antigos) e aplicados ao painel_test: nada do painel_test influencia o painel_train. `dict_iqr.json` continua no periodo de treino inteiro. A estratificacao por no_conta_1d deixou de existir; as contagens por no_conta_1d sao apenas logadas.

## 6.3 Politicas de dados ausentes

- mont_mi nulo: a linha e descartada no treino (antes do dict_iqr e do split) e no score, com a contagem logada nos dois (evento JSON; aviso no stdout quando > 0). Sem montante nao ha mont_mi_z nem sinal, e a mesma regra nos dois lados evita pontuar linhas de um tipo que o treino nunca viu.
- tipo_doc nulo continua nulo nos paineis (nao vira "NAN"/"NONE") e recebe tipo_doc_hot = 0.
- no_conta_5d nulo forma grupo proprio na winsorizacao (chave null), nunca o digito "n" de "nan".
- data_lancto invalida: erro na etapa 1 (ver secao 6).

## 7. Parâmetros relevantes

- START_TRAIN, END_TRAIN, START_SCORE, END_SCORE.
- IQR_MULTIPLIER.
- DOC_AUTO.
- TEST_HOLDOUT_MONTHS (default 3): tamanho, em meses, do painel_test ao final do periodo de treino.
- FEATURE_HISTORY_LOOKBACK_DAYS (default 365): historico anterior a START_TRAIN extraido pela ingestao para os lookups (features.py apenas avisa se a base nao o tiver).
- Constantes do modulo: VAR_MEDIAN_WINDOW_DAYS = 92, WINSOR_LOWER_QUANTILE = 0.01, WINSOR_UPPER_QUANTILE = 0.99, TCN_CONTEXT_ROWS = 23 (sequence_length - 1 do TCN; local, a centralizar no config), TCN_GROUP_KEYS = (emp, no_conta_5d, area_depto).

## 7.1 Padrão de serializacao e compressão

- Parquet: compressão snappy para painel_train, painel_test e painel_score.
- CSV: nao aplicavel neste script.
- joblib: nao aplicavel neste script.

## 8. Cálculo das features — formulas e exemplos numericos

### mont_mi_w

**O que representa:** versão winsorizada de mont_mi, mantida nos paineis de treino/teste como referencia e como base da regua. Os modelos NAO a usam como feature (usam mont_mi_z).

**Formula:**

```text
mont_mi_w = clip(mont_mi, q01_grupo, q99_grupo)
grupo = primeiro digito de no_conta_5d (conta nula = grupo proprio)
q01_grupo, q99_grupo calculados SO no painel_train; aplicados ao painel_train e ao painel_test
digito ausente do painel_train -> q01/q99 globais do painel_train
```

**Exemplo simbolico:**

```text
se mont_mi = V, q01_grupo = L e q99_grupo = U,
mont_mi_w = min(max(V, L), U)
```

**Casos extremos:** mont_mi nulo e descartado antes (ver 6.3).
**Consumida por:** regua (ruler.json) e mont_mi_wz; nenhum modelo.

### mont_mi_wz

**O que representa:** padronizacao z-score de mont_mi_w com regua do treino (referencia; so nos paineis de treino/teste).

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
**Consumida por:** nenhum modelo (referencia).

### mont_mi_z

**O que representa:** padronizacao de mont_mi BRUTO com a regua aprendida no painel_train (media e desvio de mont_mi_w). E a MESMA coluna nos tres paineis (treino, teste e score) e a coluna de montante de todos os modelos: o modelo ve as caudas naturais do montante ja no treino, e a `contamination` fica calibrada na mesma escala em que o score e calculado (antes o treino via o valor winsorizado e o score o bruto, e as caudas do score caiam fora do suporte visto no treino).

**Formula:**

```text
mont_mi_z = (mont_mi - mean_train) / std_train
```

**Exemplo simbolico:**

```text
se mont_mi = V, mean_train = mu e std_train = sigma,
mont_mi_z = (V - mu) / sigma
```

**Casos extremos:** no score, std_train invalido na regua gera ValueError; no treino a regua ja sai com std_train = 1.0 nesse caso.
**Consumida por:** todos os modelos que usam o montante como feature, no treino e no score (o IQR usa mont_mi bruto + limites do dict_iqr).

### sin_data e cos_data

**O que representam:** codificacao ciclica do dia do ano para sazonalidade.

**Formula:**

```text
dias_no_ano = 366 se ano bissexto, senao 365
angle = 2*pi*(day_of_year - 1)/dias_no_ano
sin_data = sin(angle)
cos_data = cos(angle)
```

**Exemplo simbolico:**

```text
para day_of_year = d num ano de N dias:
sin_data = sin(2*pi*(d-1)/N)
cos_data = cos(2*pi*(d-1)/N)
01/jan -> angle = 0; 31/dez -> angle = 2*pi*(N-1)/N (um passo diario antes de 01/jan)
```

A versao anterior (2*pi*day_of_year/365) dava a 31/12 de ano bissexto (dia 366) o mesmo ponto de 01/01.

**Justificativa técnica (período 365 vs período 3):**
sin_data e cos_data calculados sobre o dia do ano (período 365) sao superiores a codificacao por mes no trimestre (período 3) por tres razoes objetivas:

1. Preservam granularidade diaria: cada dia tem coordenadas unicas, enquanto a codificacao trimestral atribui coordenadas identicas a todos os dias de janeiro, fevereiro e marco, independentemente do dia.
2. Mantem a sazonalidade anual completa: janeiro e abril tem coordenadas distintas no dia do ano, mas coordenadas identicas na codificacao trimestral, o que faz o modelo perder a capacidade de distinguir 1T de 2T de 3T de 4T, informação relevante para dados contabeis do BNDES com padroes orcamentarios e de repasse anuais.
3. A codificacao trimestral tem um defeito estrutural com período 3: sin(2*pi*1/3) = sin(2*pi*2/3) ~ 0.866, fazendo com que mes 1 e mes 2 do trimestre tenham seno identico e difiram apenas no cosseno, reduzindo a efetividade da codificacao circular para um período tao curto.

**Casos extremos:** datas invalidas interrompem a execucao na etapa 1; valores ficam em [-1, 1].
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

**Casos extremos:** strings vazias/nao mapeadas viram 0; tipo_doc nulo continua nulo e recebe 0.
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

**Casos extremos:** primeiro registro do grupo fica NaN. Linhas da mesma data seguem a ordem (no_doc, id): a primeira recebe o intervalo ate a data anterior e as seguintes 0. O historico de FEATURE_HISTORY_LOOKBACK_DAYS dias antes de START_TRAIN evita que o 1o lancamento de cada conta no inicio do treino seja tratado como primeiro.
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

**O que representa:** variação relativa assinada do modulo do valor atual em relacao a mediana do HISTORICO de 92 dias do grupo (area_depto, no_conta_5d), comparando debito com debito e credito com credito.

**Formula:**

```text
sinal = debito (mont_mi >= 0) ou credito (mont_mi < 0)   (mesma regra do dict_iqr)
M = mediana(|mont_mi| das linhas do grupo e do MESMO sinal com data em (data_lancto - 92 dias, data_lancto))
r = (|mont_mi| - M) / M
log1p_var_median_3m = sign(r) * log1p(|r|)
```

A janela exclui a propria linha e as demais da mesma data (equivale a groupby((grupo, sinal)).rolling("92D", closed="neither")): so o passado entra, e o resultado nao depende da ordem de leitura. Implementacao vetorizada (uma ordenacao compartilhada com dias_ultimo; limites da janela por searchsorted; mesmo kernel rolling.median), bit a bit igual a essa referencia.

**Exemplo simbolico:**

```text
se |mont_mi| = V e mediana historica do mesmo sinal = M,
r = (V - M)/M
V = M -> 0; V = 2M -> log1p(1) = 0.693; V = 0 -> -log1p(1)
```

**Casos extremos:** sem historico do mesmo sinal na janela (primeira linha do grupo/sinal, ou nenhuma linha nos 92 dias anteriores) ou M = 0 -> NaN. Os modelos preenchem NaN com 0.0, que nesta formula significa "sem variacao" (valor igual a mediana), um valor neutro. mont_mi NaN nao entra na mediana e fica NaN.

**Por que por sinal (rodada 6, item 11):** a versao anterior usava M = mediana de mont_mi COM sinal e r = (x - M)/|M|. Em contas com debitos e creditos, M ficava perto de zero e a feature explodia (historico [-1000, 1000,02], x = 1000 -> 11,5; [-1000, 1002] -> 6,9) ou virava NaN (M = 0 -> 0 nos modelos); com maioria de debitos, um credito do mesmo tamanho dava 1,10. Agora esses casos dao ~0 (evidencia: scratchpad/audit5/features/t05_log1p_disc.py). Forca bruta (t02, 4000 linhas com 28% de creditos e zeros): 0 divergencias, 0 diferencas bit a bit. Paineis e modelos gerados antes desta mudanca exigem o pipeline completo e o retreino.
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

Para `01/10/2025`, temos `day_of_year = 274` (2025 nao e bissexto: 365 dias).

`angle = 2*pi*(274 - 1)/365 = 4.69947832564391`

Valores:

- `sin_data = sin(angle) = -0.99991665865474`
- `cos_data = cos(angle) = -0.01291029607501`

Esses valores valem para R1, R2 e R3 (mesma `data_lancto`).

#### 8.1.4 Cálculo real de dias_ultimo e e_primeiro

Regra por grupo `(area_depto, no_conta_5d)` ordenado por `(data_lancto, no_doc, id)`:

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
| tests/test_features.py (55 testes) | Normalização (strip de area_depto, tipo_doc nulo), codificacao ciclica (31/12/2024 != 01/01/2025, ano bissexto), winsorizacao so no painel_train (valores do teste x50 nao mudam o painel_train nem a regua; conta nula como grupo proprio), contrato de montante (mont_mi/mont_mi_z com a mesma regua nos tres paineis), lookups (so o passado, mesma data fora da mediana, mediana por sinal/|mont_mi| sem explosao em contas mistas, independencia da ordem de leitura, referencia por forca bruta, janela vetorizada bit a bit igual ao groupby.rolling, ordenacao unica compartilhada), contexto do TCN no score (ultimas 23 linhas por grupo, ordem do TCN com desempate por id como str, mesmos calculos do painel_score, vazio sem historico, gravado nos modos normal e score-only), historico antes de START_TRAIN fora dos paineis, mont_mi nulo descartado e logado no treino e no score, validacao de datas (formatos aceitos, erro com exemplos antes dos lookups), eventos so em JSON, dict_iqr sobre mont_mi bruto, serializacao de artefatos, modo score-only e split temporal (cutoff alinhado a fim de mes, fronteira, painel vazio -> ValueError) |
