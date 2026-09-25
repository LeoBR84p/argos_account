# doc_model_gmm.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_gmm.py
- **Tipo:** Detector de anomalia por mistura gaussiana (GMM)
- **Posicao no ensemble:** votante condicional: participa da votacao so quando o BIC escolhe k* > 1 (`ensemble_eligible` no meta; ver 8.3). Com k* = 1 continua gerando outputs, mas outcome_reader.py/probability.py o excluem
- **Execução típica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/7 ate fim da etapa 7/7) - AMD Ryzen 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits. Medido antes da selecao por BIC e do diagnostico fora da amostra: o treino agora ajusta ate 6 candidatos (GaussianMixture) no painel de ajuste (o GMM final reaproveita o ajuste do k escolhido) + ate 6 candidatos no painel_train para o auxiliar, portanto espera-se tempo maior (nao remedido)

## 2. Objetivo

Modelar a densidade normal esperada e detectar pontos de baixa probabilidade com score de outlier baseado em GMM.

## 3. Fundamentação teórica

O GMM ajusta uma mistura de gaussianas por EM e converte baixa densidade em score de anomalia.

No pipeline:

- atipico_degree = decision_function(x) = $-\log p(x)$ (maior = mais anomalo)
- atipico = 1 quando atipico_degree > threshold_degree (threshold do modelo final; comparacao em float64; NaN nunca vira atipico)
- $-\log p(x)$ pode ser negativo quando $p(x) > 1$ (plausivel em 7 dimensoes com colunas binarias): o sinal do threshold NAO e garantido e `threshold_delta_rel` usa `|threshold_train_only|` no denominador
- n_components (k) escolhido por BIC entre `GMM_N_COMPONENTS_CANDIDATES = (1, 2, 3, 4, 5, 6)` (ver 4.1)
- com k* = 1 o modelo e uma unica gaussiana: $-\log p(x) = \tfrac{1}{2}\,d^2(x) + \text{const}$, com $d^2$ a distancia de Mahalanobis classica (media/covariancia nao robustas) — versao nao robusta do MCD, portanto redundante com ele; por isso o GMM sai da votacao (`ensemble_eligible = false`). A leitura de multimodalidade so vale para $k^* > 1$
- matrizes de features em float64 (fit, BIC/AIC, calibracao e score)

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.gmm.GMM. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.gmm.GMM>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. sklearn.mixture.GaussianMixture. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

GMM modela os dados como mistura de distribuições gaussianas. Cada componente representa um "regime" estatístico; a soma ponderada explica a densidade observada.

Forma da mistura:
$$
p(x)=\sum_{m=1}^{M}\pi_m\,\mathcal{N}(x\mid \mu_m,\Sigma_m),\quad \sum_m\pi_m=1
$$
O ajuste e feito por EM (Expectation-Maximization), alternando:

1. E-step: responsabilidades de cada componente por ponto.
2. M-step: atualização de $\pi_m,\mu_m,\Sigma_m$.

Pontos com baixa verossimilhanca $p(x)$ tendem a receber maior score de anomalia. Intuição: se um ponto nao se encaixa bem em nenhum componente da mistura, ele e raro.

## 4. Adaptações para o contexto BNDES

1. Uso apenas das 5 features escalares CONTINUAS: mont_mi_z, sin_data, cos_data, dias_ultimo, log1p_var_median_3m (sem embeddings e sem as binarias `tipo_doc_hot`/`e_primeiro`). Com binarias na matriz, cada combinacao de valores binarios vira um cluster de variancia ~0 e o BIC passa a escolher k so para separar essas classes (evidencia: 5 gaussianas correlacionadas + 2 binarias independentes -> k*=6; so as gaussianas -> k*=1). Sem elas, o BIC reflete a multimodalidade das continuas. O meta registra `excluded_binary_features` e `feature_selection_note`.
2. n_components escolhido por BIC a cada treino (4.1); k* = 1 tira o GMM da votacao do ensemble.
3. Registro explicito de convergencia EM, n_iter e lower_bound.
4. Diagnosticos fora da amostra (4.2): modelo auxiliar ajustado so no painel_train (k escolhido por BIC so no painel_train), avaliado no painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses), com alerta de estabilidade do threshold.
5. Contrato de montante: a feature e `mont_mi_z = (mont_mi bruto - media) / desvio` da regua (winsorizado do painel_train), a MESMA coluna no treino e no score (sem fallback para `mont_mi_wz`); o modelo ve as caudas naturais no treino e `contamination` fica calibrada na escala do score. `mont_mi` bruto define `sign` (NaN sem sinal) e as referencias avg/median.

### 4.1 Selecao de n_components por BIC

Para cada k em `GMM_N_COMPONENTS_CANDIDATES` ajusta-se um `sklearn.mixture.GaussianMixture` com os mesmos `covariance_type`, `tol`, `reg_covar`, `max_iter`, `n_init` e `random_state` do GMM final, na mesma matriz de ajuste (train + test, apos o cap). Escolhe-se o menor BIC; empate -> menor k. Candidatos com k > numero de amostras sao ignorados (`null` em `bic_by_k`/`aic_by_k`). O pyod GMM final NAO e reajustado: reaproveita a `GaussianMixture` do k* ja ajustada na selecao (mesmos hiperparametros e `random_state`, logo identico a `GMM(n_components=k*).fit`); `decision_scores_` = `decision_function` na matriz de ajuste e `threshold_` pelo quantil (1 - contamination). BIC/AIC do meta sao os da selecao para k*.

$$\text{BIC}(k) = -2 \log L_k + p_k \log n, \qquad k^* = \arg\min_k \text{BIC}(k)$$

Meta: `n_components_selected`, `bic_by_k`, `aic_by_k`, `converged_by_k`, `ensemble_eligible = (k* > 1)` e `ensemble_note` (explica a decisao). Com k* = 1 o treino loga o evento `gmm_fora_da_votacao`.

### 4.2 Diagnosticos fora da amostra (HOLDOUT_DIAGNOSTICS)

O modelo final continua ajustado em painel_train + painel_test e o threshold de decisao (`threshold_degree`) continua o dele; nada muda no score. Com `HOLDOUT_DIAGNOSTICS = True`:

1. ajusta-se um GMM AUXILIAR com os mesmos parametros, cap (`_downsample_training_frame`) e matriz (`_prepare_scalar_matrix`), usando SO o painel_train, inclusive para escolher k por BIC (`n_components_selected_train_only` no bloco): o painel_test nao influencia nem o ajuste nem o k do auxiliar;
2. `threshold_train_only` = threshold do auxiliar;
3. o auxiliar pontua o painel_test; `threshold_test_calibrated` = quantil (1 - contamination) desses graus;
4. `anomaly_rate_test` = fracao de TODAS as linhas do painel_test com grau > `threshold_train_only` (NaN nunca conta; comparar com `contamination`: acima indica deriva para mais alertas); `n_test` = linhas do painel_test e `n_test_scored` = linhas com grau finito;
5. `threshold_delta_abs = |threshold_train_only - threshold_test_calibrated|`, `threshold_delta_rel = threshold_delta_abs / |threshold_train_only|` e `threshold_stability_warning = threshold_delta_rel > GMM_THRESHOLD_STABILITY_ALERT`;
6. o auxiliar e descartado (nao persistido).

Com `False`, nenhum ajuste extra e feito; os campos de diagnostico ficam `null` no meta e no drift e o log registra "diagnosticos desativados". Custo com `True`: uma selecao por BIC extra (ate 6 ajustes EM) no painel_train.

## 5. Premissas adotadas

1. Mistura gaussiana com k escolhido por BIC; com k* = 1 o modelo e redundante com o MCD e nao vota.
2. contamination atual de 2,42% (`GMM_CONTAMINATION = 0.0242`).
3. Cap de treino de 100k preserva custo sob controle.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_components_candidates | (1, 2, 3, 4, 5, 6) | GMM_N_COMPONENTS_CANDIDATES | k escolhido por menor BIC (desempate: menor k) |
| covariance_type | full | GMM_COVARIANCE_TYPE | correlação completa |
| tol | 1e-3 | GMM_TOL | convergencia EM |
| reg_covar | 1e-6 | GMM_REG_COVAR | estabilidade numerica |
| max_iter | 100 | GMM_MAX_ITER | limite operacional |
| n_init | 1 | GMM_N_INIT | baseline de custo |
| contamination | 0.0242 | GMM_CONTAMINATION | taxa alvo vigente |
| score_batch_size | 250000 | GMM_SCORE_BATCH_SIZE | memoria/throughput |
| training_rows_cap | 100000 | GMM_TRAINING_ROWS_CAP | custo controlado |
| random_state | 67 (RANDOM_SEED) | GMM_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | GMM_THRESHOLD_STABILITY_ALERT | monitoramento (delta relativo train_only vs painel_test) |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | liga o modelo auxiliar so no painel_train |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | tamanho do painel_test (features.py) |
| n_jobs (BLAS) | N_JOBS (4; `CONTABIL_N_JOBS`) | N_JOBS | `threadpool_limits` em fit, BIC/AIC e score |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor vigente de GMM_CONTAMINATION.
2. Avaliar em src/analyze_contamination.py.
3. Aplicar em src/set_contamination.py.
4. Reexecutar src/models/_gmm.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi (bruto) e as 5 continuas | Ajuste final (train + test) e selecao de k; auxiliar so com painel_train e diagnostico no painel_test |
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
| output/gmm.parquet | Parquet snappy | Registros atipicos com degree |
| output/gmm.csv | CSV BRL | Saída operacional |
| model_artifacts/gmm.joblib | joblib lz4 | Modelo + pesos/componentes |
| model_artifacts/gmm_meta.json | JSON | thresholds (`threshold_degree`), `n_components_selected`, `bic_by_k`/`aic_by_k`, `ensemble_eligible`/`ensemble_note`, bloco `holdout_diagnostics` (`enabled`, `method`, `holdout_months`, `n_components_selected_train_only`, `threshold_train_only`, `threshold_test_calibrated`, `anomaly_rate_test`, `contamination`, `threshold_delta_abs`, `threshold_delta_rel`, `threshold_stability_warning`, `stability_alert`, `n_test`, `n_test_scored`; unico lugar desses valores), `excluded_binary_features`, `amount_contract`, `feature_fill_values`, convergencia EM, BIC/AIC do modelo final (`null` se nao finitos), `global_avg`/`global_median`, `training_period`, `score_only_schema_version` e drift. `allow_nan=False` |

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
| atipico_degree | float32 | Score GMM | Maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_gmm
- **Campo de grau:** atipico_degree_gmm
- **Direção:** maior atipico_degree = maior anomalia.
- **Elegibilidade:** `ensemble_eligible` no meta. `false` (k* = 1) -> outcome_reader.py e probability.py excluem o GMM da votacao e das estatisticas com aviso e, se sobrarem menos modelos que `--k`/`ENSEMBLER_MIN_MODELS`, usam `min(k, n_elegiveis)`. Os outputs `output/gmm.*` continuam gerados.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas (exige `mont_mi` bruto e as 5 features continuas, com `mont_mi_z`).
2. Prepara treino (train + test) e aplica cap estratificado (sem copiar o painel; mesmas linhas amostradas); com `HOLDOUT_DIAGNOSTICS`, prepara tambem a matriz do auxiliar so com o painel_train (mesmo preparo/cap).
3. Seleciona k por BIC (4.1); o GMM final (float64) reaproveita o ajuste do k* da selecao; coleta convergencia/BIC/AIC.
4. Diagnosticos fora da amostra (4.2): auxiliar so no painel_train, avaliado no painel_test; ou "diagnosticos desativados".
5. Pontua painel_score em lotes (matriz montada uma vez) com o threshold do modelo final.
6. Loga drift stats.
7. Filtra atipicos, enriquece com dict_iqr e persiste artefatos/saidas.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x) = -log p(x)
- atipico = 1 quando atipico_degree > threshold_degree (float64); NaN -> atipico = 0
- threshold pode ser negativo; threshold_delta_rel = |threshold_train_only - threshold_test_calibrated| / |threshold_train_only| (diagnostico; nao afeta a decisao)

### 9.3 Features utilizadas

- mont_mi_z, sin_data, cos_data, dias_ultimo, log1p_var_median_3m (NaN/inf -> 0.0, ou -1.0 em dias_ultimo; `feature_fill_values` do meta). Sem `tipo_doc_hot`/`e_primeiro` (secao 4, item 1).
- Sem embeddings.

## 10. Logging e drift

- execution log em 6 etapas (treino) e 5 etapas prefixadas `score-only` (score, na execucao padrao e no modo score-only).
- drift log so no score (`stage = "score_only"`) com threshold_degree, score_rows e anomaly_rows. n_components_selected, ensemble_eligible e os diagnosticos fora da amostra (threshold_train_only, threshold_test_calibrated, anomaly_rate_test, n_test, n_test_scored, threshold_delta_rel, threshold_stability_warning) ficam no meta (bloco `holdout_diagnostics`) e no execution log do treino.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_gmm.py | 39 | exclusao das binarias (BIC k=1 so com continuas vs k>1 com binarias), reuso do ajuste da selecao (um EM por candidato, identico ao pyod `GMM.fit`), validacao do painel real no score-only, n_test vs n_test_scored, regra de score (threshold negativo, NaN), escala, calibração (taxa contra o threshold do auxiliar), batch scoring, matriz float64, delta relativo com abs, convergencia, BIC/AIC, selecao de k por BIC (unimodal -> 1, bimodal -> >= 2, mesmos hiperparametros, desempate pelo menor k, k > n ignorado), diagnosticos fora da amostra via `train_pipeline` real (auxiliar so com painel_train e final com train+test; flag False sem ajuste extra e diagnosticos `null`; score identico com a flag True/False), metadados (`ensemble_eligible`, `bic_by_k`, bloco `holdout_diagnostics`, `null` para diagnosticos nao finitos, `allow_nan=False`), score-only (chaves persistidas, erro sem schema, dispatch de main); treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main); recalibracao sem retreino (`--recalibrate`: reference reproduz o threshold do treino, treino(c0) + recalibrate(c1) == treino(c1) com mesmo limite/holdout/output do score-only, nao le paineis, sem `recalibration` -> `RuntimeError`, no-op com a mesma contamination, modos exclusivos) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only

Executar `python src/models/_gmm.py --score-only` pontua apenas o painel_score com o artefato ja treinado, sem treinar:

1. Exige `model_artifacts/gmm.joblib`, `model_artifacts/gmm_meta.json`, `model_artifacts/dict_iqr.json` e `input/processed/painel_score.parquet` (ausente -> `FileNotFoundError` com o caminho).
2. O meta precisa ter `score_only_schema_version >= 2`, `global_avg`, `global_median` e `threshold_degree`; artefato antigo -> `RuntimeError` pedindo retreino (`python src/models/_gmm.py`). Nao ha fallback lendo painel_train.
3. `_validate_score_artifact` confere o artefato contra o codigo e o painel REAL: `feature_names` do payload iguais a `FEATURE_NAMES` do modulo; cada feature presente no painel_score e com ao menos um valor numerico finito (senao `ValueError`); feature constante no painel (mais de 1 linha) gera aviso impresso e evento JSON no log.
4. Le SOMENTE painel_score; pontua com `threshold_degree` do artefato (nunca recalcula threshold; mudar contamination sem retreino: `--recalibrate`, secao 14); enriquece com dict_iqr e `global_avg`/`global_median` do meta; filtra `atipico == 1`; grava `output/gmm.csv|.parquet`.
5. Nao altera nada em `model_artifacts/`; escreve `pipeline_log.jsonl` (etapas `score-only k/5 - ...`) e `drift_monitor.jsonl` (`stage = "score_only"`).
6. Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.

Teste de ida e volta: `tests/test_score_only_roundtrip.py -k gmm` (treino -> score-only reproduz a mesma saida sem alterar os artefatos).

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_gmm.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/gmm.joblib` + `gmm_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/gmm.*`. E mutuamente exclusivo com `--score-only`.
- A execucao padrao e `train_pipeline()` (so treino, 6 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: `score_rows`, `anomaly_rows`, `drift_stats_all`/`drift_stats_anomalies` e `input_files.score` sairam do meta e ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models gmm --train-only` (nao exige painel_score).
- Teste: `tests/test_score_only_roundtrip.py -k gmm` (`test_train_only_without_score_panel_then_score_only`: `--train-only` com o painel_score removido e depois `--score-only` reproduz o output da execucao padrao).

## 14. Recalibracao sem retreino (`--recalibrate`)

A contamination nao entra no ajuste: so define o limite `threshold_degree` = quantil 1 - contamination dos graus do treino. Por isso o limite pode ser recalculado sem retreinar.

- Treino: o payload (`gmm.joblib`) ganha `recalibration` e `recalibration_schema_version = 1` (tambem no meta), alem de `contamination` (payload e meta). `recalibration = {"schema_version": 1, "degree_orientation": "maior = mais atipico", "reference": {"train": decision_scores_ do modelo final}, "rule": <texto>, "holdout": {"train": graus de treino do auxiliar, "test": graus do painel_test pelo auxiliar} ou None}` (sem auxiliar: `HOLDOUT_DIAGNOSTICS=False` ou painel_train vazio). Nenhum custo extra de treino: sao vetores que o treino ja calcula. O `k` do auxiliar (`n_components_selected_train_only`) nao depende de contamination e e mantido.
- Regra (funcao unica `_threshold_from_reference`, usada no treino para o modelo final e para o auxiliar, e no `--recalibrate`): `threshold_degree = np.percentile(reference["train"], 100 * (1 - contamination))`, a mesma regra do `_process_decision_scores` do pyod (chamado em `_wrap_fitted_mixture`). Holdout: `threshold_train_only` pela mesma funcao em `holdout["train"]`; `threshold_test_calibrated` (quantil 1 - contamination dos graus finitos) e `anomaly_rate_test` (fracao do painel_test com grau > `threshold_train_only`) por `_calibrate_threshold_test`, compartilhada pelo treino e pelo recalibrate.
- Vetores em float64 (nao float32): o limite e o percentil de graus float64; so assim `recalibrar(contamination do treino) == threshold_degree` gravado (igualdade exata, testada). Tamanho tipico (8 bytes por linha): ate ~0,8 MB (modelo final, cap 100 mil linhas) + ~0,8 MB (auxiliar) + ~8 MB por milhao de linhas do painel_test.
- `python src/models/_gmm.py --recalibrate` (mutuamente exclusivo com `--train-only` e `--score-only`; `main(recalibrate=True)`): le SO `gmm.joblib` + `gmm_meta.json` (nenhum painel, nem `dict_iqr.json`), usa a `GMM_CONTAMINATION` ATUAL do config, recalcula `threshold_degree` e o bloco `holdout_diagnostics` e regrava atomicamente (arquivo temporario + `os.replace`) o payload (`threshold_degree`, `contamination`, `model.threshold_`/`model.contamination`) e o meta (`threshold_degree`, `contamination`, `parameters.contamination`, `holdout_diagnostics`, `recalibrated_at` e `recalibration_history` com `{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`). Nao retreina, nao pontua e nao grava output.
- Contamination do config igual a do artefato: no-op com mensagem (nada regravado). Artefato sem `recalibration` (treinado por versao anterior) ou com outro schema: `RuntimeError` pedindo retreino (`--train-only`).
- Log: evento JSON no execution log (`recalibrate - recalcular limite sem retreino`, `evento` = `recalibrate` ou `recalibrate_noop`) e print curto.
- O `--score-only` avisa (print + evento JSON `contamination_divergente`) quando a `GMM_CONTAMINATION` do config difere da contamination do artefato; depois do `--recalibrate` o aviso some.
- Equivalencia (testes `TestGMMRecalibrate`): treino(c0) + `--recalibrate`(c1) gera o mesmo `threshold_degree`, o mesmo `holdout_diagnostics` e o mesmo output do `--score-only` que treino(c1).
- Fluxo: `--train-only` -> analyze_contamination (le `recalibration.reference`) -> set_contamination -> `--recalibrate` -> `--score-only`.

## 15. Robustez do treino e do score (rodada 6)

- **Escrita atomica do artefato (treino):** `_persist_model` grava payload (`gmm.joblib`) e meta (`gmm_meta.json`) em arquivos temporarios no mesmo diretorio e so depois troca cada um com `os.replace` (meta por ultimo; `_write_atomic_many`, a mesma rotina do `--recalibrate`). Falha no meio (erro, disco cheio, interrupcao) deixa o par anterior intacto e sem temporarios: nunca payload novo com meta antigo/truncado (antes o score-only e o `--recalibrate` quebravam com `JSONDecodeError`).
- **Treino sem `_prepare_reference_keys`:** as chaves de referencia (`sign`, `no_conta_1d`, `area_depto` normalizada) so sao montadas no score (enriquecimento com `dict_iqr`). O treino e o auxiliar do diagnostico usam o painel lido: os metadados leem `mont_mi` com `pd.to_numeric` e a amostragem deriva `no_conta_1d` de `no_conta_5d` (mesma matriz de ajuste e mesmo meta; sem a copia do painel inteiro, ~3x mais rapido no preparo em 5M linhas).
- Resultado identico (mesma matriz e mesmo meta): `SCORE_ONLY_SCHEMA_VERSION` nao muda.
- Testes: `TestGmmRound6` em `tests/test_gmm.py` (falha simulada na escrita do meta e do payload preserva o par anterior; treino/auxiliar sem `_prepare_reference_keys`, chamado so no score).
