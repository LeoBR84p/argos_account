# doc_model_fastabod.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_fastabod.py
- **Tipo:** Detector de anomalia angular (FastABOD; implementacao vetorizada propria `models._abod_core.AbodVectorized`, com a semantica do PyOD `ABOD(method="fast")`)
- **Posicao no ensemble:** votante 9 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** a medir na proxima execução completa (log/pipeline_log.jsonl). Os 48 min da ultima execução completa referem-se a implementacao anterior (loop Python por ponto do PyOD); a implementacao vetorizada pontua ~200k linhas em segundos - AMD Ryzen 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar pontos com padrão angular inconsistente em vizinhanca local, complementando detectores de distância e densidade.

## 3. Fundamentação teórica

ABOD mede variação angular entre vetores de diferenca para vizinhos de cada ponto. A variante FastABOD aproxima o cálculo usando k vizinhos.

No pipeline (`AbodVectorized`, mesma semantica do PyOD, verificada por teste de igualdade numerica):

- k vizinhos por `NearestNeighbors` (brute) ajustado no treino; para cada ponto p e cada par (i < j) de vizinhos: $wcos = \langle x_i-p, x_j-p\rangle / (\|x_i-p\|^2 \|x_j-p\|^2)$
- pares em que um vizinho coincide com p (norma zero) sao descartados (como no PyOD)
- atipico_degree = decision_function(x) = $-\mathrm{Var}(wcos)$ com ddof=0 (score $\le 0$; maior = mais anomalo)
- atipico = 1 quando atipico_degree > threshold_degree (threshold do modelo final; comparacao em float64)
- score NaN quando restam menos de 2 pares validos (o PyOD devolvia -0.0 com 1 par, o maximo possivel, e NaN com 0, com warnings suprimidos): a linha recebe atipico = 0 e e contada em `score_nan_rows` (drift log do score)
- linhas duplicadas do treino sao removidas antes do fit (`n_duplicates_removed`), evitando NaN em `decision_scores_`/`threshold_`; `threshold_` nao finito aborta o treino (`ValueError`)
- calculo por lotes com `einsum` em float64 (`FABOD_ABOD_BATCH_SIZE`, config.py)
- minimos reais (`models._abod_core`): `n_neighbors >= 4` e ao menos 5 linhas distintas no treino. No treino o proprio ponto ocupa uma vaga de vizinho e e descartado; com 4 linhas distintas (k efetivo 3) sobram 2 vizinhos e 1 par, e todo score de treino (e o threshold) seria NaN. Abaixo disso o fit falha com mensagem clara

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.abod.ABOD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.abod.ABOD>. Acesso em: 15 mar. 2026.
- KRIEGEL, Hans-Peter et al. Angle-Based Outlier Detection in High-dimensional Data. KDD 2008.

### 3.1 Intuição e Modelo Matemático (Didático)

ABOD nao olha apenas distância; olha geometria angular da vizinhanca. Pontos centrais tendem a ter grande variabilidade de angulos entre vetores para vizinhos. Pontos outliers tendem a ter variabilidade angular menor (direcoes mais "alinhadas").

No conceito original, calcula-se a variância ponderada de angulos:
$$
ABOF(p)=Var\left(\frac{\langle x_i-p,\ x_j-p\rangle}{\|x_i-p\|^2\|x_j-p\|^2}\right)
$$
Valores menores de $ABOF$ indicam maior anomalia. FastABOD aproxima esse cálculo usando apenas $k$ vizinhos, reduzindo custo.

Intuição: dois pontos podem ter distância parecida ao centro, mas geometria angular diferente. ABOD explora essa diferenca.

## 4. Adaptações para o contexto BNDES

1. Usa apenas 7 features escalares (sem embeddings) para reduzir custo angular, PADRONIZADAS por `StandardScaler` ajustado na matriz de ajuste do treino (desvio 0 -> escala 1) e aplicado no score, no score-only e no auxiliar do holdout (que tem scaler proprio, ajustado so no painel_train). Sem escala, `dias_ultimo` (em dias) explicava quase toda a distancia aos vizinhos e os angulos (evidencia sintetica com dias_ultimo exponencial de media 60 dias: ~78% da distancia quadrada aos 10 vizinhos vinha de dias_ultimo e so 24 dos 43 alertas do top-0,85% coincidem entre a matriz crua e a padronizada). O scaler e persistido no payload como `feature_scaler` com `scaled_feature_names` (lido tambem por analyze_contamination) e resumido no meta em `feature_scaling` (media/escala por feature). Excecao: `mont_mi_z` fica FORA da reescala (passthrough): ja chega padronizado pela regua robusta do painel_train (media/desvio do winsorizado, src/features.py), e o desvio bruto dele, inflado pela cauda contabil (|z| em milhares), comprimiria os desvios moderados do montante. Apos o `fit`, a coluna de `mont_mi_z` do scaler e forcada a identidade (`mean_ = 0`, `scale_ = 1`, `var_ = 1`), inclusive no scaler proprio do auxiliar do holdout (`_fit_feature_scaler` com as 7 colunas de FEATURE_NAMES); o contrato do payload (scaler com as 7 colunas em `scaled_feature_names`) nao muda, entao analyze_contamination aplica o mesmo transform e reproduz os graus do modulo. O meta registra `feature_scaling.passthrough_features = ["mont_mi_z"]` e `passthrough_note`.
2. Cap de treino agressivo (20k) para viabilidade computacional; o custo do score e proporcional ao painel pontuado.
3. Diagnosticos fora da amostra: FastABOD auxiliar ajustado so no painel_train e avaliado no painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses), com threshold_delta_rel (denominador `|threshold_train_only|`), warning e anomaly_rate_test (secao 9.4); o modelo final usa train + test.
4. Filtro de atipicos e depois enriquecimento por dict_iqr.
5. Deduplicacao do treino e politica explicita para score NaN (colunas discretas tornam duplicatas exatas plausiveis).
6. Contrato de montante: a feature e `mont_mi_z = (mont_mi bruto - media) / desvio` da regua (winsorizado do painel_train), a MESMA coluna no treino e no score (sem fallback para `mont_mi_wz`); `mont_mi` bruto define `sign` (NaN sem sinal) e as referencias avg/median.

## 5. Premissas adotadas

1. Estrutura angular local traz sinal complementar ao ensemble.
2. contamination atual de 0,85% (`FABOD_CONTAMINATION = 0.0085`).
3. Cap de treino nao elimina os padroes mais relevantes.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0085 | FABOD_CONTAMINATION | taxa alvo vigente |
| n_neighbors | 10 | FABOD_N_NEIGHBORS | granularidade angular |
| method | fast | FABOD_METHOD | unico suportado por AbodVectorized |
| algorithm | brute | FABOD_ALGORITHM | ArgKmin (OpenMP) do sklearn, sem arvore |
| n_jobs | N_JOBS (4; `CONTABIL_N_JOBS`) | FABOD_N_JOBS | `threadpool_limits` na busca de vizinhos |
| leaf_size | 30 | FABOD_LEAF_SIZE | so relevante com arvores (ignorado em brute) |
| score_batch_size | 250000 | FABOD_SCORE_BATCH_SIZE | controle de memoria |
| training_rows_cap | 20000 | FABOD_TRAINING_ROWS_CAP | viabilidade de treino |
| random_state | 67 (RANDOM_SEED) | FABOD_RANDOM_STATE | reproducibilidade do downsample |
| threshold_stability_alert | 0.10 | FABOD_THRESHOLD_STABILITY_ALERT | monitoramento |
| abod_batch_size | 50000 | FABOD_ABOD_BATCH_SIZE | lote interno do einsum (m, k, k) |

### 6.1 Fluxo de calibração de contamination na rodada

1. Rodada com o valor vigente de FABOD_CONTAMINATION.
2. Análise em src/analyze_contamination.py.
3. Aplicacao com src/set_contamination.py.
4. Reexecucao de src/models/_fastabod.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares | Treino e calibração |
| painel_score.parquet | mesmas + campos base | Inferencia |
| dict_iqr.json | avg/median por grupo/fallback | Enriquecimento |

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
| output/fastabod.parquet | Parquet snappy | Registros atipicos com degree |
| output/fastabod.csv | CSV BRL | Saída operacional |
| model_artifacts/fastabod.joblib | joblib lz4 | `AbodVectorized` (X_train_ padronizado e deduplicado + NearestNeighbors) + `feature_scaler` (StandardScaler; identidade em mont_mi_z) + `scaled_feature_names` + features + `threshold_degree` |
| model_artifacts/fastabod_meta.json | JSON | `threshold_degree`, bloco `holdout_diagnostics` (deltas e anomaly_rate_test fora da amostra), `feature_scaling`, `amount_contract`, `feature_fill_values`, `n_duplicates_removed`, `global_avg`/`global_median` e `score_only_schema_version` (sem contagens do score, como `score_nan_rows`: secao 13) |

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Score FastABOD (-Var(wcos)) | Maior = mais anomalo (menos negativo); NaN = sem pares validos |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_fastabod
- **Campo de grau:** atipico_degree_fastabod
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas (exige `mont_mi` bruto e as 7 features, com `mont_mi_z`).
2. Prepara treino (train + test), aplica cap estratificado (sem copiar o painel).
3. Ajusta o `StandardScaler` na matriz de ajuste (mont_mi_z forcado a identidade) e treina `AbodVectorized` na matriz padronizada (float64; dedup, k vizinhos, threshold por percentil).
4. Diagnosticos fora da amostra (se `HOLDOUT_DIAGNOSTICS`): ajusta FastABOD auxiliar so no painel_train e calcula threshold_train_only, threshold_test_calibrated e anomaly_rate_test no painel_test (secao 9.4).
5. Padroniza o painel_score com o scaler do treino e pontua em lotes; conta `score_nan_rows` (aviso impresso e evento JSON quando > 0).
6. Loga drift stats.
7. Filtra atipicos, enriquece com dict_iqr e persiste artefatos/saidas.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x) = -Var(wcos) sobre pares de k vizinhos
- atipico = 1 quando atipico_degree > threshold_degree (float64); NaN -> atipico = 0
- threshold_degree e <= 0 por construcao (variancia negada); threshold_delta_rel = |threshold_train_only - threshold_test_calibrated| / |threshold_train_only| (diagnostico fora da amostra; nao altera o threshold de decisao)

### 9.3 Features utilizadas

- mont_mi_z, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m (NaN/inf -> 0.0, ou -1.0 em dias_ultimo; `feature_fill_values` do meta), padronizadas pelo `feature_scaler` do treino (mont_mi_z em passthrough: identidade no scaler).
- Sem embeddings.

### 9.4 Diagnosticos fora da amostra (HOLDOUT_DIAGNOSTICS)

- O modelo final continua ajustado em painel_train + painel_test e o threshold de decisao (`threshold_degree`) e o do modelo final: o score (`atipico`, `atipico_degree`) e identico com a flag ligada ou desligada.
- Com `HOLDOUT_DIAGNOSTICS = True` (config.py), um FastABOD auxiliar e ajustado SO no painel_train, com os mesmos parametros, cap e preparo do modelo final (`_downsample_training_frame`, `_prepare_scalar_matrix`, `_fit_fabod`). O painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses do periodo de treino) e pontuado pelo auxiliar, que depois e descartado (nao e persistido).
- Bloco `holdout_diagnostics` do meta (unico lugar desses valores; as antigas copias top-level foram removidas):
  - `threshold_train_only`: threshold do auxiliar (ajustado so no painel_train);
  - `threshold_test_calibrated`: quantil (1 - contamination) dos graus do painel_test pelo auxiliar;
  - `anomaly_rate_test`: fracao do painel_test com grau > `threshold_train_only` (NaN nunca conta). E fora da amostra: comparar com `contamination`; valor bem acima indica deriva temporal ou threshold otimista;
  - `threshold_delta_abs` = |threshold_train_only - threshold_test_calibrated|, `threshold_delta_rel` = delta_abs / |threshold_train_only| (0 quando o denominador e 0) e `threshold_stability_warning` = delta_rel > `FABOD_THRESHOLD_STABILITY_ALERT` (0,10);
  - `enabled`, `method`, `holdout_months`, `contamination`, `stability_alert`, `n_test` (linhas do painel_test) e `n_test_scored` (linhas com grau finito).
- O auxiliar usa scaler proprio, ajustado so no painel_train.
- Com `HOLDOUT_DIAGNOSTICS = False`: nenhum ajuste extra; os campos de diagnostico ficam `null` no meta e no drift log (`enabled = false`) e o log de execucao registra "diagnosticos desativados".
- Custo: um ajuste extra do modelo por treino (no maximo `training_rows_cap` linhas do painel_train).

## 10. Logging e drift

- execution log em 6 etapas (treino) e 5 etapas prefixadas `score-only` (score, na execucao padrao e no modo score-only); warning estruturado `fastabod_score_nan_rows` quando ha score NaN.
- drift log so no score (`stage = "score_only"`) com threshold_degree, score_rows, anomaly_rows e score_nan_rows. Os diagnosticos fora da amostra (threshold_train_only, threshold_test_calibrated, threshold_delta_abs/rel, threshold_stability_warning, anomaly_rate_test, n_test, n_test_scored) e n_duplicates_removed ficam no meta e no execution log do treino.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_fastabod.py | 35 | mont_mi_z passthrough (identidade no scaler, roundtrip joblib), padronizacao (scaler do treino aplicado antes do ABOD, coluna constante com escala 1, dias_ultimo deixa de dominar a vizinhanca, artefato sem scaler exige retreino), regra de score, NaN -> atipico 0 e contagem, `_fit_fabod` (AbodVectorized, dedup, pickle, threshold nao finito), diagnosticos fora da amostra (quantil/taxa do painel_test, bloco nulo com a flag desligada, auxiliar ajustado so no painel_train, flag desligada sem ajuste extra, score identico com a flag ligada ou desligada), batch scoring, matriz float64, delta relativo, contrato sem pyod/warnings, metadados, score-only (chaves persistidas, erro sem schema, dispatch de main); treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main); recalibracao sem retreino (`--recalibrate`: reference reproduz o threshold do treino, treino(c0) + recalibrate(c1) == treino(c1) com mesmo limite/holdout/output do score-only, nao le paineis, sem `recalibration` -> `RuntimeError`, no-op com a mesma contamination, modos exclusivos) |
| tests/test_abod_core.py | 8 | igualdade numerica de `AbodVectorized` com `pyod.models.abod.ABOD(method="fast")` (`decision_scores_`, `threshold_`, `labels_`, `decision_function`, clamp de k), invariancia ao lote, dedup, regra NaN, variancia = np.var dos pares validos, pickle e validacao de entrada |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only

Executar `python src/models/_fastabod.py --score-only` pontua apenas o painel_score com o artefato ja treinado, sem treinar:

1. Exige `model_artifacts/fastabod.joblib`, `model_artifacts/fastabod_meta.json`, `model_artifacts/dict_iqr.json` e `input/processed/painel_score.parquet` (ausente -> `FileNotFoundError` com o caminho).
2. O meta precisa ter `score_only_schema_version >= 2`, `global_avg`, `global_median` e `threshold_degree`; artefato antigo -> `RuntimeError` pedindo retreino (`python src/models/_fastabod.py`). Nao ha fallback lendo painel_train.
3. O payload precisa ter `feature_scaler` (StandardScaler) e `scaled_feature_names` iguais as features do modulo (senao `RuntimeError` pedindo retreino). `_validate_score_artifact` confere `feature_names` do payload contra o modulo e o painel REAL (features presentes e com ao menos um valor numerico finito; senao `ValueError`); feature constante no painel (mais de 1 linha) gera aviso impresso e evento JSON no log.
4. Le SOMENTE painel_score; pontua com `threshold_degree` do artefato (nunca recalcula threshold; mudar contamination sem retreino: `--recalibrate`, secao 14); enriquece com dict_iqr e `global_avg`/`global_median` do meta; filtra `atipico == 1`; grava `output/fastabod.csv|.parquet`.
5. Nao altera nada em `model_artifacts/`; escreve `pipeline_log.jsonl` (etapas `score-only k/5 - ...`) e `drift_monitor.jsonl` (`stage = "score_only"`, com `score_nan_rows`).
6. Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.

Teste de ida e volta: `tests/test_score_only_roundtrip.py -k fastabod` (treino -> score-only reproduz a mesma saida sem alterar os artefatos).

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_fastabod.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/fastabod.joblib` + `fastabod_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/fastabod.*`. E mutuamente exclusivo com `--score-only`.
- A execucao padrao e `train_pipeline()` (so treino, 6 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: `score_rows`, `score_nan_rows`, `anomaly_rows`, `drift_stats_all`/`drift_stats_anomalies` e `input_files.score` sairam do meta e ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models fastabod --train-only` (nao exige painel_score).
- Teste: `tests/test_score_only_roundtrip.py -k fastabod` (`test_train_only_without_score_panel_then_score_only`: `--train-only` com o painel_score removido e depois `--score-only` reproduz o output da execucao padrao).

## 14. Recalibracao sem retreino (`--recalibrate`)

A contamination nao entra no ajuste: so define o limite `threshold_degree` = quantil 1 - contamination dos graus do treino. Por isso o limite pode ser recalculado sem retreinar.

- Treino: o payload (`fastabod.joblib`) ganha `recalibration` e `recalibration_schema_version = 1` (tambem no meta), alem de `contamination` (payload e meta). `recalibration = {"schema_version": 1, "degree_orientation": "maior = mais atipico", "reference": {"train": decision_scores_ do modelo final}, "rule": <texto>, "holdout": {"train": graus de treino do auxiliar, "test": graus do painel_test pelo auxiliar} ou None}` (sem auxiliar: `HOLDOUT_DIAGNOSTICS=False` ou painel_train vazio). Nenhum custo extra de treino: sao vetores que o treino ja calcula. Os graus do auxiliar ja saem com o scaler PROPRIO dele (ajustado so no painel_train): o `--recalibrate` nao usa nenhum scaler nem o `feature_scaler` do payload.
- Regra (funcao unica `_threshold_from_reference`, usada no treino para o modelo final e para o auxiliar, e no `--recalibrate`): `threshold_degree = np.percentile(reference["train"], 100 * (1 - contamination))`, a mesma regra do `AbodVectorized.fit`. Holdout: `threshold_train_only` pela mesma funcao em `holdout["train"]`; `threshold_test_calibrated` (quantil 1 - contamination dos graus finitos) e `anomaly_rate_test` (fracao do painel_test com grau > `threshold_train_only`) por `_calibrate_threshold_test`, compartilhada pelo treino e pelo recalibrate.
- Vetores em float64 (nao float32): o limite e o percentil de graus float64; so assim `recalibrar(contamination do treino) == threshold_degree` gravado (igualdade exata, testada). Tamanho tipico (8 bytes por linha): ~160 KB (modelo final, cap 20 mil linhas) + ~160 KB (auxiliar) + ~8 MB por milhao de linhas do painel_test.
- `python src/models/_fastabod.py --recalibrate` (mutuamente exclusivo com `--train-only` e `--score-only`; `main(recalibrate=True)`): le SO `fastabod.joblib` + `fastabod_meta.json` (nenhum painel, nem `dict_iqr.json`), usa a `FABOD_CONTAMINATION` ATUAL do config, recalcula `threshold_degree` e o bloco `holdout_diagnostics` e regrava atomicamente (arquivo temporario + `os.replace`) o payload (`threshold_degree`, `contamination`, `model.threshold_`/`model.contamination`) e o meta (`threshold_degree`, `contamination`, `parameters.contamination`, `holdout_diagnostics`, `recalibrated_at` e `recalibration_history` com `{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`). Nao retreina, nao pontua e nao grava output.
- Contamination do config igual a do artefato: no-op com mensagem (nada regravado). Artefato sem `recalibration` (treinado por versao anterior) ou com outro schema: `RuntimeError` pedindo retreino (`--train-only`).
- Log: evento JSON no execution log (`recalibrate - recalcular limite sem retreino`, `evento` = `recalibrate` ou `recalibrate_noop`) e print curto.
- O `--score-only` avisa (print + evento JSON `contamination_divergente`) quando a `FABOD_CONTAMINATION` do config difere da contamination do artefato; depois do `--recalibrate` o aviso some.
- Equivalencia (testes `TestFastABODRecalibrate`): treino(c0) + `--recalibrate`(c1) gera o mesmo `threshold_degree`, o mesmo `holdout_diagnostics` e o mesmo output do `--score-only` que treino(c1).
- Fluxo: `--train-only` -> analyze_contamination (le `recalibration.reference`) -> set_contamination -> `--recalibrate` -> `--score-only`.

## 15. Robustez do treino e do score (rodada 6)

- **Escrita atomica do artefato (treino):** `_persist_model` grava payload (`fastabod.joblib`) e meta (`fastabod_meta.json`) em arquivos temporarios no mesmo diretorio e so depois troca cada um com `os.replace` (meta por ultimo; `_write_atomic_many`, a mesma rotina do `--recalibrate`). Falha no meio (erro, disco cheio, interrupcao) deixa o par anterior intacto e sem temporarios: nunca payload novo com meta antigo/truncado (antes o score-only e o `--recalibrate` quebravam com `JSONDecodeError`).
- **Treino sem `_prepare_reference_keys`:** as chaves de referencia (`sign`, `no_conta_1d`, `area_depto` normalizada) so sao montadas no score (enriquecimento com `dict_iqr`). O treino e o auxiliar do diagnostico usam o painel lido: os metadados leem `mont_mi` com `pd.to_numeric` e a amostragem deriva `no_conta_1d` de `no_conta_5d` (mesma matriz de ajuste e mesmo meta; sem a copia do painel inteiro, ~3x mais rapido no preparo em 5M linhas).
- Resultado identico (mesma matriz e mesmo meta): `SCORE_ONLY_SCHEMA_VERSION` nao muda.
- Testes: `TestFastabodRound6` em `tests/test_fastabod.py` (falha simulada na escrita do meta e do payload preserva o par anterior; treino/auxiliar sem `_prepare_reference_keys`, chamado so no score).
