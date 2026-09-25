# doc_model_mcd.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_mcd.py
- **Tipo:** Detector robusto por distância de Mahalanobis ao quadrado (MCD, PyOD/sklearn MinCovDet)
- **Posicao no ensemble:** votante 10 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/7 ate fim da etapa 7/7) - AMD Ryzen 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar lancamentos distantes do centro robusto multivariado usando estimativa robusta de covariancia.

## 3. Fundamentação teórica

MCD estima media/covariancia robustas e usa a distância de Mahalanobis robusta AO QUADRADO como score (sklearn `MinCovDet.mahalanobis` devolve $d_r^2$).

No pipeline:

- atipico_degree = decision_function(x) = $d_r^2(x)$ (positivo; maior = mais anomalo)
- atipico = 1 quando atipico_degree > threshold_degree (threshold do modelo final; comparacao em float64; score NaN nunca vira atipico)
- matrizes de features em float64 (fit, calibracao e score)

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.mcd.MCD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.mcd.MCD>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. Robust covariance estimation and Mahalanobis distances. Disponivel em: <https://scikit-learn.org/stable/modules/covariance.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

MCD busca um subconjunto "limpo" dos dados para estimar centro e covariancia robustos, minimizando influencia de outliers no proprio ajuste.

Com media robusta $\mu_r$ e covariancia robusta $\Sigma_r$, o score e a distância de Mahalanobis robusta ao quadrado:
$$
d_r^2(x)=(x-\mu_r)^\top \Sigma_r^{-1}(x-\mu_r)
$$
Quanto maior $d_r^2(x)$, mais distante da nuvem robusta o ponto esta (o quadrado nao altera o ranking nem o threshold por quantil).

Intuição: diferente de covariancia classica, o ajuste robusto nao "puxa" o centro para valores extremos. Isso melhora detecao em presenca de contaminação real na base.

## 4. Adaptações para o contexto BNDES

1. Uso apenas das 5 features escalares CONTINUAS (sem embeddings, para reduzir degradacao de SNR em alta dimensao, e sem as binarias `tipo_doc_hot`/`e_primeiro`). Com uma binaria na matriz, o subconjunto h de menor determinante do FAST-MCD concentra a classe majoritaria: a variancia robusta da coluna fica ~0 e toda linha da classe minoritaria recebe distancia enorme, virando atipica por construcao (evidencia: `e_primeiro` com 20% de uns -> 0 linhas raras no subconjunto h e mediana do score ~2x a 480x maior). O meta registra `excluded_binary_features` e `feature_selection_note`.
2. Cap de treino em 100k linhas.
3. Diagnosticos fora da amostra: MCD auxiliar ajustado so no painel_train e avaliado no painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses), com alerta de estabilidade e anomaly_rate_test (secao 9.4).
4. Persistência de métricas numericas (covariance_det, condition number, logdet; `null` quando singular/nao finito, nunca um valor inventado) e dos suportes observados do FAST-MCD (`h_subset_size` = `raw_support_.sum()`, `reweighted_support_size` = `support_.sum()`).
5. Thresholds e estatisticas globais nao finitos abortam a persistencia (`ValueError`); o meta.json nunca contem `NaN`/`Infinity`. Diagnosticos fora da amostra nao calculados (flag desligada) sao gravados como `null`.
6. Contrato de montante: a feature e `mont_mi_z = (mont_mi bruto - media) / desvio` da regua (winsorizado do painel_train), a MESMA coluna no treino e no score (sem fallback para `mont_mi_wz`); o modelo ve as caudas naturais no treino e `contamination` fica calibrada na escala do score. `mont_mi` bruto define `sign` (NaN sem sinal) e as referencias avg/median.

## 5. Premissas adotadas

1. Distância robusta multivariada diferencia eventos raros no painel.
2. contamination atual de 0,45% (`MCD_CONTAMINATION = 0.0045`).
3. Estrutura de covariancia e estimavel sob cap de treino adotado.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0045 | MCD_CONTAMINATION | taxa alvo vigente |
| support_fraction | None | MCD_SUPPORT_FRACTION | suporte robusto padrão |
| store_precision | True | MCD_STORE_PRECISION | rastreabilidade numerica |
| score_batch_size | 250000 | MCD_SCORE_BATCH_SIZE | controle de memoria |
| training_rows_cap | 100000 | MCD_TRAINING_ROWS_CAP | custo controlado |
| random_state | 67 (RANDOM_SEED) | MCD_RANDOM_STATE | reproducibilidade |
| threshold_stability_alert | 0.10 | MCD_THRESHOLD_STABILITY_ALERT | monitoramento |
| n_jobs (BLAS) | N_JOBS (4; `CONTABIL_N_JOBS`) | N_JOBS | `threadpool_limits` em fit e score |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor vigente de MCD_CONTAMINATION.
2. Avaliar em src/analyze_contamination.py.
3. Aplicar em src/set_contamination.py.
4. Reexecutar src/models/_mcd.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi (bruto) e as 5 continuas (mont_mi_z, sin_data, cos_data, dias_ultimo, log1p_var_median_3m) | Treino e calibração |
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
| output/mcd.parquet | Parquet snappy | Registros atipicos com degree |
| output/mcd.csv | CSV BRL | Saída operacional |
| model_artifacts/mcd.joblib | joblib lz4 | Modelo + metadados robustos |
| model_artifacts/mcd_meta.json | JSON | `threshold_degree`, `feature_names`, `excluded_binary_features`, `amount_contract`, `feature_fill_values`, bloco `holdout_diagnostics` (deltas e anomaly_rate_test fora da amostra), covariancia, suportes, `global_avg`/`global_median`, `training_period` e `score_only_schema_version` (sem contagens do score: secao 13) |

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
| atipico_degree | float32 | Score MCD | Maior = mais anomalo |
| avg | float | Media referência | Contexto |
| median | float | Mediana referência | Contexto robusto |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_mcd
- **Campo de grau:** atipico_degree_mcd
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas (exige `mont_mi` bruto e as 5 features continuas, com `mont_mi_z`).
2. Prepara base (train + test) e aplica cap estratificado (sem copiar o painel; mesmas linhas amostradas; data NaT forma o estrato "unknown").
3. Treina MCD em float64 e calcula threshold_degree.
4. Diagnosticos fora da amostra (se `HOLDOUT_DIAGNOSTICS`): ajusta MCD auxiliar so no painel_train e calcula threshold_train_only, threshold_test_calibrated e anomaly_rate_test no painel_test (secao 9.4); o modelo final usa train + test.
5. Pontua score em lotes no painel_score (matriz montada uma vez).
6. Loga drift stats.
7. Filtra atipicos, enriquece com dict_iqr e persiste artefatos/saidas.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x) (distancia robusta ao quadrado)
- atipico = 1 quando atipico_degree > threshold_degree (float64); NaN -> atipico = 0
- threshold_delta_rel = |threshold_train_only - threshold_test_calibrated| / |threshold_train_only| (diagnostico fora da amostra; nao altera o threshold de decisao)

### 9.3 Features utilizadas

- mont_mi_z, sin_data, cos_data, dias_ultimo, log1p_var_median_3m (NaN/inf -> 0.0, ou -1.0 em dias_ultimo; `feature_fill_values` do meta).
- Sem embeddings e sem as binarias `tipo_doc_hot`/`e_primeiro` (secao 4, item 1).

### 9.4 Diagnosticos fora da amostra (HOLDOUT_DIAGNOSTICS)

- O modelo final continua ajustado em painel_train + painel_test e o threshold de decisao (`threshold_degree`) e o do modelo final: o score (`atipico`, `atipico_degree`) e identico com a flag ligada ou desligada.
- Com `HOLDOUT_DIAGNOSTICS = True` (config.py), um MCD auxiliar e ajustado SO no painel_train, com os mesmos parametros, cap e preparo do modelo final (`_downsample_training_frame`, `_prepare_scalar_matrix`, `_fit_mcd`). O painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses do periodo de treino) e pontuado pelo auxiliar, que depois e descartado (nao e persistido).
- Bloco `holdout_diagnostics` do meta (unico lugar desses valores; as antigas copias top-level foram removidas):
  - `threshold_train_only`: threshold do auxiliar (ajustado so no painel_train);
  - `threshold_test_calibrated`: quantil (1 - contamination) dos graus do painel_test pelo auxiliar;
  - `anomaly_rate_test`: fracao do painel_test com grau > `threshold_train_only` (NaN nunca conta). E fora da amostra: comparar com `contamination`; valor bem acima indica deriva temporal ou threshold otimista;
  - `threshold_delta_abs` = |threshold_train_only - threshold_test_calibrated|, `threshold_delta_rel` = delta_abs / |threshold_train_only| (0 quando o denominador e 0) e `threshold_stability_warning` = delta_rel > `MCD_THRESHOLD_STABILITY_ALERT` (0,10);
  - `enabled`, `method`, `holdout_months`, `contamination`, `stability_alert`, `n_test` (linhas do painel_test) e `n_test_scored` (linhas com grau finito).
- Com `HOLDOUT_DIAGNOSTICS = False`: nenhum ajuste extra; os campos de diagnostico ficam `null` no meta e no drift log (`enabled = false`) e o log de execucao registra "diagnosticos desativados".
- Custo: um ajuste extra do modelo por treino (no maximo `training_rows_cap` linhas do painel_train).

## 10. Logging e drift

- execution log em 6 etapas (treino) e 5 etapas prefixadas `score-only` (score, na execucao padrao e no modo score-only).
- drift log so no score (`stage = "score_only"`) com threshold_degree, contamination, artifact_created_at e score_rows/anomaly_rows. Os diagnosticos fora da amostra (threshold_train_only, threshold_test_calibrated, threshold_delta_abs/rel, threshold_stability_warning, anomaly_rate_test, n_test, n_test_scored) ficam no bloco `holdout_diagnostics` do meta e no execution log do treino. `anomaly_rate_train` foi removida: a fracao do treino acima do proprio quantil (1 - contamination) e a contamination por construcao (tautologica). No score-only, `contamination` e a do artefato.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_mcd.py | 35 | regra de score (float64, NaN), exclusao das binarias (subconjunto h com a classe rara; mediana do score por classe), validacao do painel real no score-only, diagnosticos fora da amostra (quantil/taxa do painel_test, bloco nulo com a flag desligada, auxiliar ajustado so no painel_train, flag desligada sem ajuste extra, score identico com a flag ligada ou desligada), batch scoring, matriz float64, delta relativo, colunas obrigatorias do contrato de montante, sinal e estatisticas globais do mont_mi bruto, downsample identico ao anterior, CSV BRL vetorizado, det singular -> null, metadados (suportes, `allow_nan=False`), score-only (chaves persistidas, erro sem schema, dispatch de main); treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main); recalibracao sem retreino (`--recalibrate`: reference reproduz o threshold do treino, treino(c0) + recalibrate(c1) == treino(c1) com mesmo limite/holdout/output do score-only, nao le paineis, sem `recalibration` -> `RuntimeError`, no-op com a mesma contamination, modos exclusivos) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only

Executar `python src/models/_mcd.py --score-only` pontua apenas o painel_score com o artefato ja treinado, sem treinar:

1. Exige `model_artifacts/mcd.joblib`, `model_artifacts/mcd_meta.json`, `model_artifacts/dict_iqr.json` e `input/processed/painel_score.parquet` (ausente -> `FileNotFoundError` com o caminho).
2. O meta precisa ter `score_only_schema_version >= 2`, `global_avg`, `global_median` e `threshold_degree`; artefato antigo -> `RuntimeError` pedindo retreino (`python src/models/_mcd.py`). Nao ha fallback lendo painel_train.
3. `_validate_score_artifact` confere o artefato contra o codigo e o painel REAL: `feature_names` do payload iguais a `FEATURE_NAMES` do modulo; cada feature presente no painel_score e com ao menos um valor numerico finito (senao `ValueError`); feature constante no painel (mais de 1 linha) gera aviso impresso e evento JSON no log (pode ser legitimo, ex.: painel de um unico dia).
4. Le SOMENTE painel_score; pontua com `threshold_degree` do artefato (nunca recalcula threshold; mudar contamination sem retreino: `--recalibrate`, secao 14); enriquece com dict_iqr e `global_avg`/`global_median` do meta; filtra `atipico == 1`; grava `output/mcd.csv|.parquet`.
5. Nao altera nada em `model_artifacts/`; escreve `pipeline_log.jsonl` (etapas `score-only k/5 - ...`) e `drift_monitor.jsonl` (`stage = "score_only"`).
6. Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.

Teste de ida e volta: `tests/test_score_only_roundtrip.py -k mcd` (treino -> score-only reproduz a mesma saida sem alterar os artefatos).

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_mcd.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/mcd.joblib` + `mcd_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/mcd.*`. E mutuamente exclusivo com `--score-only`.
- A execucao padrao e `train_pipeline()` (so treino, 6 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: `score_rows`, `anomaly_rows`, `drift_stats_all`/`drift_stats_anomalies` e `input_files.score` sairam do meta e ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models mcd --train-only` (nao exige painel_score).
- Teste: `tests/test_score_only_roundtrip.py -k mcd` (`test_train_only_without_score_panel_then_score_only`: `--train-only` com o painel_score removido e depois `--score-only` reproduz o output da execucao padrao).

## 14. Recalibracao sem retreino (`--recalibrate`)

A contamination nao entra no ajuste: so define o limite `threshold_degree` = quantil 1 - contamination dos graus do treino. Por isso o limite pode ser recalculado sem retreinar.

- Treino: o payload (`mcd.joblib`) ganha `recalibration` e `recalibration_schema_version = 1` (tambem no meta), alem de `contamination` (payload e meta). `recalibration = {"schema_version": 1, "degree_orientation": "maior = mais atipico", "reference": {"train": decision_scores_ do modelo final}, "rule": <texto>, "holdout": {"train": graus de treino do auxiliar, "test": graus do painel_test pelo auxiliar} ou None}` (sem auxiliar: `HOLDOUT_DIAGNOSTICS=False` ou painel_train vazio). Nenhum custo extra de treino: sao vetores que o treino ja calcula.
- Regra (funcao unica `_threshold_from_reference`, usada no treino para o modelo final e para o auxiliar, e no `--recalibrate`): `threshold_degree = np.percentile(reference["train"], 100 * (1 - contamination))`, a mesma regra do `_process_decision_scores` do pyod no fit. Holdout: `threshold_train_only` pela mesma funcao em `holdout["train"]`; `threshold_test_calibrated` (quantil 1 - contamination dos graus finitos) e `anomaly_rate_test` (fracao do painel_test com grau > `threshold_train_only`) por `_calibrate_threshold_test`, compartilhada pelo treino e pelo recalibrate.
- Vetores em float64 (nao float32): o limite e o percentil de graus float64; so assim `recalibrar(contamination do treino) == threshold_degree` gravado (igualdade exata, testada). Tamanho tipico (8 bytes por linha): ate ~0,8 MB (modelo final, cap 100 mil linhas) + ~0,8 MB (auxiliar) + ~8 MB por milhao de linhas do painel_test.
- `python src/models/_mcd.py --recalibrate` (mutuamente exclusivo com `--train-only` e `--score-only`; `main(recalibrate=True)`): le SO `mcd.joblib` + `mcd_meta.json` (nenhum painel, nem `dict_iqr.json`), usa a `MCD_CONTAMINATION` ATUAL do config, recalcula `threshold_degree` e o bloco `holdout_diagnostics` e regrava atomicamente (arquivo temporario + `os.replace`) o payload (`threshold_degree`, `contamination`, `model.threshold_`/`model.contamination`) e o meta (`threshold_degree`, `contamination`, `parameters.contamination`, `holdout_diagnostics`, `recalibrated_at` e `recalibration_history` com `{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`). Nao retreina, nao pontua e nao grava output.
- Contamination do config igual a do artefato: no-op com mensagem (nada regravado). Artefato sem `recalibration` (treinado por versao anterior) ou com outro schema: `RuntimeError` pedindo retreino (`--train-only`).
- Log: evento JSON no execution log (`recalibrate - recalcular limite sem retreino`, `evento` = `recalibrate` ou `recalibrate_noop`) e print curto.
- O `--score-only` avisa (print + evento JSON `contamination_divergente`) quando a `MCD_CONTAMINATION` do config difere da contamination do artefato; depois do `--recalibrate` o aviso some.
- Equivalencia (testes `TestMCDRecalibrate`): treino(c0) + `--recalibrate`(c1) gera o mesmo `threshold_degree`, o mesmo `holdout_diagnostics` e o mesmo output do `--score-only` que treino(c1).
- Fluxo: `--train-only` -> analyze_contamination (le `recalibration.reference`) -> set_contamination -> `--recalibrate` -> `--score-only`.

## 15. Robustez do treino e do score (rodada 6)

- **Escrita atomica do artefato (treino):** `_persist_model` grava payload (`mcd.joblib`) e meta (`mcd_meta.json`) em arquivos temporarios no mesmo diretorio e so depois troca cada um com `os.replace` (meta por ultimo; `_write_atomic_many`, a mesma rotina do `--recalibrate`). Falha no meio (erro, disco cheio, interrupcao) deixa o par anterior intacto e sem temporarios: nunca payload novo com meta antigo/truncado (antes o score-only e o `--recalibrate` quebravam com `JSONDecodeError`).
- **Treino sem `_prepare_reference_keys`:** as chaves de referencia (`sign`, `no_conta_1d`, `area_depto` normalizada) so sao montadas no score (enriquecimento com `dict_iqr`). O treino e o auxiliar do diagnostico usam o painel lido: os metadados leem `mont_mi` com `pd.to_numeric` e a amostragem deriva `no_conta_1d` de `no_conta_5d` (mesma matriz de ajuste e mesmo meta; sem a copia do painel inteiro, ~3x mais rapido no preparo em 5M linhas).
- Resultado identico (mesma matriz e mesmo meta): `SCORE_ONLY_SCHEMA_VERSION` nao muda.
- Testes: `TestMcdRound6` em `tests/test_mcd.py` (falha simulada na escrita do meta e do payload preserva o par anterior; treino/auxiliar sem `_prepare_reference_keys`, chamado so no score).
