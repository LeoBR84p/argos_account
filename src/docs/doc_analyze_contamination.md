# doc_analyze_contamination.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/analyze_contamination.py
- **Tipo:** Análise de candidatos de contamination por heurística de cotovelos
- **Execução típica:** 91 min conforme último benchmark.

## 2. Objetivo

Gerar recomendacoes assistidas (conservador/central/agressivo) de contamination para os detectores, sem alteracao automática de config.

**Fonte dos graus: dados de ajuste, nunca o painel_score.** Contamination e um hiperparametro de treino: no pyod e a fracao de outliers nos dados de treino, e o threshold e o quantil `1 - contamination` dos graus de treino. O cotovelo e procurado nessa mesma distribuicao: os graus de cada modelo sobre `painel_train + painel_test` (os dados de ajuste do modelo final, na ordem do concat dos modelos). O painel_score nao e lido (nem precisa existir); antes, a escolha dependia do periodo de score, que depois era retreinado com o valor escolhido (models_rescore).

## 3. Metodologia

1. Carrega painel_train + painel_test (coluna `source_panel` com a origem de cada linha), amostra por unidade quando excede `CONTAMINATION_ANALYSIS_MAX_ROWS` (secao 3.0) e carrega os dicionarios IK (`dict_account_ik.json`/`dict_unit_ik.json`, os mesmos do treino de isoforest/eif/knn/lof) e os artefatos de todos os modelos. Os dicionarios do autoencoder nao sao usados nem exigidos.
2. Monta as matrizes com o contrato de features atual: montante em `mont_mi_z` (sem fallback para `mont_mi_wz`; ausente -> erro pedindo regenerar os paineis).
3. Aplica, por modelo, a mesma transformacao do treino: `feature_scaler` (StandardScaler nas colunas de `scaled_feature_names`) quando o payload o tiver (kNN/LOF/EIF/FastABOD); LOF legado sem `feature_scaler` usa o RobustScaler antigo (chave `scaler`) em `log1p_var_median_3m`; ECOD/HBOS usam `active_features`/`active_mask`; MCD/GMM usam as colunas de `scalar_features` (ou `feature_names`) do payload (so as continuas). Embeddings nunca sao escalados. Dimensao dos dicionarios IK diferente de `embedding_sizes` do treino, ou sha256 do arquivo diferente de `embedding_dict_sha256` do payload, -> erro pedindo retreino (o modelo aparece com `error` na analise).
4. Executa prefilter opcional em dois blocos:
    - bloco full (modelos rápidos) no painel completo;
    - bloco candidato (modelos lentos) apenas na mascara candidata.
5. Gera scores normalizados no sentido "maior = mais anomalo".
6. Detecta o cotovelo pelo primeiro pico proeminente do log(delta) entre percentis da cauda (secao 3.2).
7. Produz candidatos de contamination por modelo.

### 3.0 Fonte e amostragem

- Fonte: `painel_train.parquet` + `painel_test.parquet` (`paths.PANEL_TRAIN_PATH`/`PANEL_TEST_PATH`), concatenados nessa ordem. Sem coluna `id`, o id e a posicao no concat (estavel sob a amostragem).
- Limite: `CONTAMINATION_ANALYSIS_MAX_ROWS = 1_000_000` (config.py; `<= 0` desativa). Mesmo valor do cap de treino de isoforest/eif/lof/ecod/hbos/copod (`*_TRAINING_ROWS_CAP`): a curva tem a resolucao da amostra em que esses modelos calcularam o threshold (100 linhas por passo de 0.01 p.p.; ver secao 3.2) e a matriz (1M x 27 float32, ~108 MB) cabe na memoria usada no treino.
- Amostragem deterministica por **unidades inteiras** `(no_conta_5d, area_depto, mes de data_lancto)` (linhas sem data: unidade `sem_data`): unidades em ordem de `np.random.RandomState(RANDOM_SEED).permutation`, incluidas enquanto couberem no limite. kdeadaptive e benfordregression atribuem a cada linha o grau da sua unidade, calculado com todas as linhas dela; com unidades inteiras, o grau de cada linha amostrada e igual ao do painel completo (amostrar linhas soltas mudaria os graus e deixaria grupos Benford abaixo do minimo). Para os modelos por linha a amostra por unidades nao e viesada. Os codigos das unidades saem das chaves ordenadas: o resultado depende do conteudo, nao da ordem das linhas.
- A amostra e tomada antes do preparo das chaves (`_prepare_reference_keys`), para nao duplicar o painel completo em memoria.
- Funcoes de score validadas nos dados de ajuste: as mesmas colunas do painel_score (os modelos ja validam o mesmo contrato nos tres paineis); kdeadaptive recebe `data_lancto` datetime e pontua por (conta, area, mes); benfordregression usa `mont_mi`, `mont_mi_z`, `data_lancto` e `tipo_doc_hot`.
- **Aproximacao do kdeadaptive:** `score_rows_atipico_degree` nao aplica leave-one-out; nos dados de ajuste, as linhas que sao kernels do proprio grupo (ate `KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT` por conta) entram na propria densidade, o que reduz o grau das unidades pequenas. O threshold do modulo e calibrado no painel_test sob o KDE auxiliar (leave-one-out do modelo final so como fallback). O JSON/HTML marcam o modelo com `kde_self_inclusion_note`.
- COPOD continua usando `decision_scores_` da propria amostra de ajuste (a distribuicao exata do seu threshold).

### 3.1 Grupos de modelos (A, B, C)

O processamento de score e organizado em tres grupos para controlar concorrencia e custo computacional durante a coleta de sinais:

- **Grupo A** (cap de paralelismo 3): `ecod`, `hbos`, `fastabod`, `mcd`, `gmm`.
- **Grupo B** (cap de paralelismo 1): `isoforest`, `eif`, `lof`, `knn`.
- **Grupo C** (cap de paralelismo 2): `copod`, `kdeadaptive`, `benfordregression`.

### 3.1.1 Prefilter de candidatos (implementado)

Objetivo: reduzir custo dos modelos mais lentos mantendo compatibilidade com o restante do pipeline.

Constantes operacionais:

- `PREFILTER_FULL_MODELS = [ecod, gmm, hbos, mcd, isoforest, eif]`
- `PREFILTER_CANDIDATE_MODELS = [fastabod, lof, knn]` (kdeadaptive e benfordregression pontuam por grupo e recebem sempre o painel completo)
- `PREFILTER_TOP_FRACTION = 0.10`
- guardrails de cobertura: mínimo `5%` e maximo `35%` (fora disso, fallback para full)

Detalhes:

- A mascara candidata usa uniao dos top-k scores dos modelos full (`k = top_fraction * n_total` por modelo).
- `copod` fica fora do bloco candidato por usar proxy de treino (`decision_scores_`) e nao score alinhado por registro.
- Modelos candidatos sao expandidos de volta para `n_total` com piso seguro por modelo (nao usa `0.0` fixo).

Flags de execução:

- `ANALYZE_CONTAMINATION_PREFILTER_ENABLED` (default `1`)
- `ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION` (default `0.10`)

Racional da divisao:

- balancear tempo total de execução por grupo;
- evitar sobrecarga de memoria/CPU em modelos mais pesados;
- manter previsibilidade operacional quando `ANALYZE_CONTAMINATION_PARALLEL_WORKERS` esta em `auto`;
- com mais de um worker, `threadpool_limits` limita cada worker a `N_JOBS // workers` threads BLAS/OpenMP (minimo 1), mantendo o total em `N_JOBS`.

### 3.2 Racional do elbow (contamination)

O elbow e detectado so na cauda alta do score (95% a 99.99%, passo de 0.01 p.p.). `delta_i = score(p_{i+1}) - score(p_i)` e o inverso da densidade dos scores naquele percentil: um grupo de anomalias separado do corpo cria um vale de densidade, isto e, um PICO interno do log(delta) seguido de queda (nucleo do grupo). Uma cauda sem grupo separado (normal, exponencial, t) tem log(delta) monotono crescente, sem pico.

Passos:

1. `score(p)` para `p` em `[95.00, 95.01, ..., 99.99]`; `delta_i = max(score(p_{i+1}) - score(p_i), 0)`.
2. Deltas nulos (empates) sao levados a `1e-3 x mediana dos deltas positivos` antes do log. Mais da metade dos deltas nulos (score discreto, ex.: um score por grupo) -> sem candidato robusto (`degenerate_ties=true`).
3. `log(delta)` suavizado por gaussiana com `sigma = max(2, 20 / linhas por passo)` pontos (o nucleo cobre >= ~20 linhas; 2 pontos a partir de 200 mil linhas).
4. Ruido: `1.4826 x MAD(diff(log delta)) / sqrt(2)`, levado a escala da curva suavizada (dividido por `sqrt(2 sqrt(pi) sigma)`).
5. Picos do log(delta) suavizado (`scipy.signal.find_peaks`) com proeminencia `>= max(k x ruido, log(1.5))`; o candidato e o PRIMEIRO pico qualificado (menor percentil).
6. Localizacao: maximo do log(delta) levemente suavizado (sigma 2) a +-2 sigma do pico, sem o avanco que a suavizacao larga causaria; `contamination = (100 - percentil do cotovelo) / 100`.

Sao produzidos tres candidatos:

- **conservador:** `k=7`;
- **central:** `k=5`;
- **agressivo:** `k=3`.

Calibragem em sinteticos (testes em `tests/test_analyze_contamination.py`): normal pura -> sem candidato robusto (fallback); 1% plantado -> ~1% (0.99% a 1.07%); 0.3% plantado -> ~0.3% (0.29% a 0.34%), com 50 mil linhas ou mais. O metodo anterior (primeiro cruzamento do delta linear suavizado acima de mediana + k*MAD) marcava a propria cauda crescente da normal (0.5% a 1.2% sem nenhuma anomalia) e antecipava o salto pela suavizacao (1% plantado -> 1.3% a 1.4%).

Guardrails operacionais:

- contamination final e truncada para o intervalo `[0.0001, 0.10]`;
- sem pico robusto: fallback = maior delta da janela, marcado com `fallback_used=true`; o template deixa `contamination_new` vazio para o analista decidir.
- `delta_stats` do JSON traz o ruido, o sigma usado, a fracao de deltas nulos e os 5 picos mais proeminentes.

Observacoes importantes:

- COPOD usa decision_scores_ da sua amostra de ajuste (nao alinhado por registro no score parquet).
- kdeadaptive/benfordregression usam o atipico_degree real do modulo (limiar 1.0), via `score_rows_atipico_degree` de cada modulo: pontuam por (conta, area, MES) e cada lancamento herda o grau da unidade do seu mes. Ambos exigem `mont_mi` e `mont_mi_z` nos paineis de ajuste.
- O resultado e suporte a decisão humana, nao auto-calibração.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| painel_train.parquet + painel_test.parquet | dados de ajuste do modelo final (fonte dos graus; amostrados por unidade acima de `CONTAMINATION_ANALYSIS_MAX_ROWS`). O painel_score nao e lido |
| dict_account_ik.json + dict_unit_ik.json | embeddings IK dos modelos isoforest/eif/knn/lof (obrigatorios) |
| artefatos de modelos (joblib/pt/meta) | scoring por detector |

## 5. Saídas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/analyze/scores_raw_{timestamp}.parquet | Parquet snappy | id, no_conta_5d, area_depto, source_panel e colunas score_{modelo} alinhadas as linhas analisadas (exceto COPOD) |
| output/analyze/contamination_elbow_analysis_{timestamp}.json | JSON | candidatos por modelo, estatísticas e metadados; fonte em `source`, `source_panels` (nome, caminho, linhas, linhas analisadas), `source_rows_total`, `source_rows_analyzed` e `sampling` (applied, max_rows, seed, metodo, linhas e unidades totais/amostradas) |
| output/analyze/contamination_decisions_template_{timestamp}.json | JSON | template para set_contamination.py |
| output/analyze/contamination_elbow_report_{timestamp}.html | HTML | relatorio visual dos cotovelos/histogramas + fonte (paineis, linhas, amostragem) + resumo operacional do prefilter |

## 6. Pipeline técnico

1. Validar inputs.
2. Carregar painel_train + painel_test, amostrar por unidade e preparar; carregar os dicionarios IK.
3. Carregar/construir matrizes precomputadas SEM escala (cache `.npz`). A chave do cache inclui painel_train e painel_test (caminho, tamanho, mtime), `CONTAMINATION_ANALYSIS_MAX_ROWS`, `RANDOM_SEED`, o sha256 do conteudo dos dicionarios IK, `FEATURE_ABS_CLIP` e o schema (`v3`: fonte = dados de ajuste; `v2` era painel_score). Com `ANALYZE_CONTAMINATION_DISABLE_CACHE=1` a chave nem e calculada. Os scalers de cada modelo sao aplicados depois, sobre uma copia.
4. Coletar scores por grupos de modelos (A, B, C), com prefilter em dois blocos quando habilitado.
5. Montar parquet de scores alinhados.
6. Calcular análise de cotovelo por modelo.
7. Salvar JSON de análise e template de decisão.
8. Gerar HTML de apoio.

Observacao operacional:

- O progresso detalhado e registrado em 21 etapas numeradas no pipeline log.

## 7. Governança

- Nao altera config.py.
- Mudancas so devem ser aplicadas por src/set_contamination.py com JSON aprovado.

## 8. Logging

- Log estruturado por etapa (1/21 ate 21/21), incluindo cada modelo coletado.
- Evento adicional de resumo: `prefilter - resumo` com cobertura de candidatos.
- Evento final agregado permanece: `analyze_contamination - pipeline completo`.
- Em falha, resultado inclui tipo de erro e traceback.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_analyze_contamination.py | 85 | normalização, contrato mont_mi_z, dicionarios IK, scalers persistidos, score por grupo, cache (chave pelos paineis de ajuste, amostragem e schema v3), fonte = painel_train + painel_test sem painel_score (main ponta a ponta com paineis sinteticos), amostragem deterministica por unidades inteiras, kdeadaptive na amostra = painel completo, cotovelos calibrados (normal pura, 1%, 0.3%), templates e paralelismo |
