# doc_model_copod.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_copod.py
- **Tipo:** Detector de anomalia por copula empirica (COPOD)
- **Posicao no ensemble:** votante 8 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Detectar combinacoes raras no espaco escalar usando dependencia entre marginais via abordagem de copula do COPOD.

## 3. Fundamentação teórica

COPOD usa estimativas empiricas de cauda com agregação por dependencia entre variaveis. No projeto:

- atipico_degree = decision_function(x)
- threshold_degree = model.threshold_ (threshold do modelo final, treinado em painel_train + painel_test)
- atipico = 1 quando atipico_degree > threshold_degree

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.copod.COPOD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.copod.COPOD>. Acesso em: 15 mar. 2026.
- LI, Zheng; ZHAO, Yue et al. COPOD: Copula-Based Outlier Detection.

### 3.1 Intuição e Modelo Matemático (Didático)

COPOD parte da ideia de copula: separar comportamento marginal de cada feature e a dependencia entre elas. Em vez de assumir forma gaussiana conjunta, usa caudas empiricas e agrega evidencias de extremidade multivariada.

Para cada feature, calcula-se probabilidade de cauda com CDF empirica. Um ponto e suspeito quando varias marginais indicam simultaneamente evento raro. De forma intuitiva:
$$
score(x)\uparrow \ \text{quando}\ \text{caudas marginais conjuntas ficam mais extremas}
$$

No pyod, o score de dados novos recalcula a ECDF sobre treino + lote, e o grau de uma linha dependeria do lote. No projeto a ECDF e fixada no treino (`EcdfOutlierScorer`, `models/_scoring_core.py`; $U_{skew} = U_l$ se assimetria < 0, $U_r$ se > 0, $U_l + U_r$ se = 0), com piso de probabilidade $1/n$: o grau nao depende do lote e o score e feito em lotes (`COPOD_SCORE_BATCH_SIZE`).

## 4. Adaptações para o contexto BNDES

1. Uso de 7 features escalares (sem embeddings).
2. Inclusao explicita de e_primeiro; sin_data/cos_data excluidas (falso positivo sazonal na virada de trimestre, secao 9.3).
3. Score em lotes (`COPOD_SCORE_BATCH_SIZE`, config.py): a ECDF fixada no treino torna o grau independente do lote.
4. Contrato de montante: a feature e `mont_mi_z = (mont_mi bruto - media) / desvio` da regua (winsorizado do painel_train), a MESMA coluna no treino e no score (sem fallback para `mont_mi_wz`); o modelo ve as caudas naturais no treino e `contamination` fica calibrada na escala do score. `mont_mi` bruto define `sign` (NaN sem sinal) e as referencias avg/median.
5. Diagnosticos fora da amostra: COPOD auxiliar ajustado so no painel_train e avaliado no painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses), com threshold_delta e anomaly_rate_test (secao 9.4).

## 5. Premissas adotadas

1. Dependencia entre features melhora detecao de combinacoes raras.
2. contamination vigente = `COPOD_CONTAMINATION` (config.py; atualizado por set_contamination.py).
3. A ECDF de referencia e a do treino (score independente do lote).

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0071 | COPOD_CONTAMINATION | taxa alvo (calibrada por analyze/set_contamination) |
| training_rows_cap | 1000000 | COPOD_TRAINING_ROWS_CAP | custo controlado |
| score_batch_size | 250000 | COPOD_SCORE_BATCH_SIZE | memoria/throughput |
| zero_variance_epsilon | 1e-12 | COPOD_ZERO_VARIANCE_EPSILON | estabilidade |
| random_state | 67 | COPOD_RANDOM_STATE (= RANDOM_SEED) | reproducibilidade da amostragem |
| threshold_stability_alert | 0.10 | COPOD_THRESHOLD_STABILITY_ALERT | alerta de estabilidade do threshold fora da amostra |

O `EcdfOutlierScorer` pontua com `searchsorted` single-thread (nos valores distintos do treino, secao 15): nao ha `n_jobs`.

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor vigente de `COPOD_CONTAMINATION`.
2. Avaliar em src/analyze_contamination.py.
3. Persistir em src/set_contamination.py.
4. Reexecutar src/models/_copod.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi (bruto), mont_mi_z, tipo_doc_hot, dias_ultimo, e_primeiro, log1p_var_median_3m | Treino |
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
| output/copod.parquet | Parquet snappy | Registros atipicos com degree |
| output/copod.csv | CSV BRL | Saída operacional |
| model_artifacts/copod.joblib | joblib lz4 | Modelo + features ativas |
| model_artifacts/copod_meta.json | JSON | `threshold_degree`, bloco `holdout_diagnostics` (deltas e anomaly_rate_test fora da amostra), `amount_contract`, `feature_fill_values` e `score_only_schema_version = 4` (sem contagens do score: secao 13) |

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
| atipico_degree | float32 | Score COPOD | Maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_copod
- **Campo de grau:** atipico_degree_copod
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas (inclui `mont_mi` e `mont_mi_z`).
2. Prepara treino e aplica cap.
3. Monta matriz escalar e remove variância zero.
4. Treina COPOD e calcula threshold_degree.
5. Diagnosticos fora da amostra (se `HOLDOUT_DIAGNOSTICS`): ajusta COPOD auxiliar so no painel_train e calcula threshold_train_only, threshold_test_calibrated e anomaly_rate_test no painel_test (secao 9.4).
6. Pontua o painel_score em lotes (`COPOD_SCORE_BATCH_SIZE`).
7. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_degree
- threshold_delta_rel monitora a estabilidade entre o threshold do auxiliar (so painel_train) e o quantil dos graus do painel_test (fora da amostra); nao altera o threshold de decisao.

### 9.3 Features utilizadas

- 5 escalares (`COPOD_FEATURE_COLUMNS`, _copod.py): mont_mi_z, tipo_doc_hot, dias_ultimo, e_primeiro, log1p_var_median_3m.
- sin_data/cos_data ficam fora: a cauda da ECDF de uma codificacao ciclica cai nos dias de virada de trimestre (falso positivo sazonal). Evidencia (datas uniformes, 1M de treino 2024-2025, 600k de score em abril/2026): com sin/cos a taxa de 01-03/abr foi 4,8%/13,9%/6,1% (ECOD, contamination 1,11%) e 5,2%/15,3%/6,5% (COPOD, 0,71%), taxa do mes 1,86%/1,95%; sem sin/cos 0,95%/1,12%/1,26% e 0,57%/0,69%/0,75%, taxa do mes 1,10%/0,70% (= contamination). Em datas uniformes (1M linhas), a razao entre a maior e a menor taxa diaria de alertas cai de 45x (ECOD) e 143x (COPOD), concentrada nos dias 0/91/92/183/273/274, para 3,7x/3,9x (ruido amostral) sem sin/cos.
- NaN/inf -> `feature_fill_values` do meta: 0.0, ou -1.0 em dias_ultimo).
- Sem embeddings.

### 9.4 Diagnosticos fora da amostra (HOLDOUT_DIAGNOSTICS)

- O modelo final continua ajustado em painel_train + painel_test e o threshold de decisao (`threshold_degree`) e o do modelo final: o score (`atipico`, `atipico_degree`) e identico com a flag ligada ou desligada.
- Com `HOLDOUT_DIAGNOSTICS = True` (config.py), um COPOD auxiliar e ajustado SO no painel_train, com os mesmos parametros, cap e preparo do modelo final (`_downsample_training_frame`, `_prepare_scalar_matrix`, `_select_active_features`, `_fit_copod`). O painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses do periodo de treino) e pontuado pelo auxiliar, que depois e descartado (nao e persistido).
- Bloco `holdout_diagnostics` do meta (unico lugar desses valores; as antigas copias top-level e em `parameters` foram removidas):
  - `threshold_train_only`: threshold do auxiliar (ajustado so no painel_train);
  - `threshold_test_calibrated`: quantil (1 - contamination) dos graus do painel_test pelo auxiliar;
  - `anomaly_rate_test`: fracao do painel_test com grau > `threshold_train_only` (NaN nunca conta). E fora da amostra: comparar com `contamination`; valor bem acima indica deriva temporal ou threshold otimista;
  - `threshold_delta_abs` = |threshold_train_only - threshold_test_calibrated|, `threshold_delta_rel` = delta_abs / |threshold_train_only| (0 quando o denominador e 0) e `threshold_stability_warning` = delta_rel > 0,10 (`COPOD_THRESHOLD_STABILITY_ALERT`, config.py; gravado em `stability_alert`);
  - `enabled`, `method`, `holdout_months`, `contamination`, `n_test`.
- Com `HOLDOUT_DIAGNOSTICS = False`: nenhum ajuste extra; os campos de diagnostico ficam `null` no meta e no drift log (`enabled = false`) e o log de execucao registra "diagnosticos desativados".
- Custo: um ajuste extra do modelo por treino (no maximo `training_rows_cap` linhas do painel_train).

## 10. Logging e drift

- execution log em 7 etapas (treino) e 5 etapas prefixadas `score-only` (score, na execucao padrao e no modo score-only).
- drift log so no score (`stage = "score_only"`) com threshold_degree, contamination, score_rows, anomaly_rows e contagem de features ativas/excluidas. Os diagnosticos fora da amostra (threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_abs/rel, threshold_stability_warning) ficam no bloco `holdout_diagnostics` do meta e no execution log do treino.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_copod.py | 33 | features (mont_mi_z obrigatorio, sem fallback), constantes do config, exclusao de variancia zero, score em lotes, diagnosticos fora da amostra (quantil/taxa do painel_test, deltas com abs no denominador, auxiliar ajustado so no painel_train, flag desligada sem ajuste extra, score identico com a flag ligada ou desligada), metadados de threshold e score-only; treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main); recalibracao sem retreino (`--recalibrate`: reference reproduz o threshold do treino, treino(c0) + recalibrate(c1) == treino(c1) com mesmo limite/holdout/output do score-only, nao le paineis, sem `recalibration` -> `RuntimeError`, no-op com a mesma contamination, modos exclusivos) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_copod.py --score-only` carrega `model_artifacts/copod.joblib` + `copod_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/copod.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 4` no meta, com `global_avg`, `global_median` e o threshold persistidos). Artefato antigo gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only (mudar contamination sem retreino: `--recalibrate`, secao 14); o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k copod` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models copod,... [--score-only]` (ver README, passo 16).

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_copod.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/copod.joblib` + `copod_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/copod.*`. E mutuamente exclusivo com `--score-only`.
- A execucao padrao e `train_pipeline()` (so treino, 7 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: `score_rows`, `anomaly_rows`, `drift_stats_all`/`drift_stats_anomalies` e `input_files.score` sairam do meta e ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models copod --train-only` (nao exige painel_score).
- Teste: `tests/test_score_only_roundtrip.py -k copod` (`test_train_only_without_score_panel_then_score_only`: `--train-only` com o painel_score removido e depois `--score-only` reproduz o output da execucao padrao).

## 14. Recalibracao sem retreino (`--recalibrate`)

A contamination nao entra no ajuste: so define o limite `threshold_degree` = quantil 1 - contamination dos graus do treino. Por isso o limite pode ser recalculado sem retreinar.

- Treino: o payload (`copod.joblib`) ganha `recalibration` e `recalibration_schema_version = 1` (tambem no meta), alem de `contamination` (payload e meta). `recalibration = {"schema_version": 1, "degree_orientation": "maior = mais atipico", "reference": {"train": decision_scores_ do modelo final}, "rule": <texto>, "holdout": {"train": graus de treino do auxiliar, "test": graus do painel_test pelo auxiliar} ou None}` (sem auxiliar: `HOLDOUT_DIAGNOSTICS=False` ou painel_train vazio). Nenhum custo extra de treino: sao vetores que o treino ja calcula.
- Regra (funcao unica `_threshold_from_reference`, usada no treino para o modelo final e para o auxiliar, e no `--recalibrate`): `threshold_degree = np.percentile(reference["train"], 100 * (1 - contamination))`, a mesma regra do `EcdfOutlierScorer.fit`. Holdout: `threshold_train_only` pela mesma funcao em `holdout["train"]`; `threshold_test_calibrated` (quantil 1 - contamination dos graus finitos) e `anomaly_rate_test` (fracao do painel_test com grau > `threshold_train_only`) por `_summarize_holdout_test`, compartilhada pelo treino e pelo recalibrate.
- Vetores em float64 (nao float32): o limite e o percentil de graus float64; so assim `recalibrar(contamination do treino) == threshold_degree` gravado (igualdade exata, testada). Tamanho tipico (8 bytes por linha): ate ~8 MB (modelo final, cap 1 M linhas) + ~8 MB por milhao de linhas do ajuste do auxiliar + ~8 MB por milhao de linhas do painel_test.
- `python src/models/_copod.py --recalibrate` (mutuamente exclusivo com `--train-only` e `--score-only`; `main(recalibrate=True)`): le SO `copod.joblib` + `copod_meta.json` (nenhum painel, nem `dict_iqr.json`), usa a `COPOD_CONTAMINATION` ATUAL do config, recalcula `threshold_degree` e o bloco `holdout_diagnostics` e regrava atomicamente (arquivo temporario + `os.replace`) o payload (`threshold_degree`, `contamination`, `model.threshold_`/`model.contamination`) e o meta (`threshold_degree`, `contamination`, `parameters.contamination`, `holdout_diagnostics`, `recalibrated_at` e `recalibration_history` com `{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`). Nao retreina, nao pontua e nao grava output.
- Contamination do config igual a do artefato: no-op com mensagem (nada regravado). Artefato sem `recalibration` (treinado por versao anterior) ou com outro schema: `RuntimeError` pedindo retreino (`--train-only`).
- Log: evento JSON no execution log (`recalibrate - recalcular limite sem retreino`, `evento` = `recalibrate` ou `recalibrate_noop`) e print curto.
- O `--score-only` avisa (print + evento JSON `contamination_divergente`) quando a `COPOD_CONTAMINATION` do config difere da contamination do artefato; depois do `--recalibrate` o aviso some.
- Equivalencia (testes `TestCopodRecalibrate`): treino(c0) + `--recalibrate`(c1) gera o mesmo `threshold_degree`, o mesmo `holdout_diagnostics` e o mesmo output do `--score-only` que treino(c1).
- Mudanca no diagnostico: `threshold_test_calibrated` passa a ser o quantil dos graus float64 do painel_test (antes: graus ja convertidos para float32 na coluna `atipico_degree`; diferenca relativa ~1e-7). `anomaly_rate_test` nao muda (a comparacao ja era em float64).
- Fluxo: `--train-only` -> analyze_contamination (le `recalibration.reference`) -> set_contamination -> `--recalibrate` -> `--score-only`.

## 15. Robustez do treino e do score (rodada 6)

- **Escrita atomica do artefato (treino):** `_persist_model` grava payload (`copod.joblib`) e meta (`copod_meta.json`) em arquivos temporarios no mesmo diretorio e so depois troca cada um com `os.replace` (meta por ultimo; `_write_atomic_many`, a mesma rotina do `--recalibrate`). Falha no meio (erro, disco cheio, interrupcao) deixa o par anterior intacto e sem temporarios: nunca payload novo com meta antigo/truncado (antes o score-only e o `--recalibrate` quebravam com `JSONDecodeError`).
- **Treino sem `_prepare_reference_keys`:** as chaves de referencia (`sign`, `no_conta_1d`, `area_depto` normalizada) so sao montadas no score (enriquecimento com `dict_iqr`). O treino e o auxiliar do diagnostico usam o painel lido: os metadados leem `mont_mi` com `pd.to_numeric` e a amostragem deriva `no_conta_1d` de `no_conta_5d` (mesma matriz de ajuste e mesmo meta; sem a copia do painel inteiro, ~3x mais rapido no preparo em 5M linhas).
- **Amostragem por posicoes:** `_downsample_training_frame` sorteia posicoes por estrato com `RandomState(seed).choice(len, n, replace=False)` (o mesmo sorteio de `DataFrame.sample(n, random_state=seed)`, variante ja usada em GMM/MCD/FastABOD) e fatia o painel uma unica vez: frame identico ao anterior (`DataFrame.equals`), sem `iloc`/`concat` por estrato.
- **Validacao do painel_score antes da matriz (`_validate_score_features`, mesma regra do `_validate_score_artifact` do MCD):** feature ativa ausente ou sem nenhum valor numerico finito (coluna toda NaN/texto) -> `ValueError` antes de pontuar (antes virava o valor de preenchimento em todas as linhas e o score saia sem erro); feature ativa constante (mais de 1 linha) -> aviso + evento JSON `score_feature_constante` e o score segue.
- **Scoring ~3,3x mais rapido, bit a bit identico (`EcdfOutlierScorer`):** `decision_function` consulta, por coluna, os valores distintos do treino (`u`) e tabelas `-log` pre-calculadas (`u_l_tab`, `u_r_tab`, a partir de `-log(linspace(1/n, 1, n))` e das contagens `#{treino <= x}`/`#{treino >= x}` de cada valor distinto) em vez de `searchsorted` na coluna ordenada inteira: mesmos inteiros de contagem e mesmos valores de log. 4,9M linhas x 7 colunas: ECOD 24,2 s -> 7,4 s, COPOD 28,2 s -> 8,6 s, `np.array_equal` com a versao anterior no treino e no score. As tabelas sao cache: calculadas no fit (via `decision_scores_`) ou, em artefato carregado, na primeira chamada; ficam fora do pickle (`__getstate__`), entao o artefato nao cresce e artefatos antigos funcionam (calculo lazy).
- Artefato: `SCORE_ONLY_SCHEMA_VERSION = 4` (sin_data/cos_data fora das features, secao 9); artefato anterior -> `RuntimeError` pedindo retreino. O `--recalibrate` continua exato (recalibrar(c atual) == limite do treino; recalibrar(c1) == treinar com c1).
- Testes: `TestCopodRound6` em `tests/test_copod.py` (falha simulada no meta e no payload, treino sem `_prepare_reference_keys`, painel_score com feature NaN/texto e constante, datas nao alteram o grau) e `TestScoringCoreRound6` em `tests/test_scoring_core.py` (tabelas vs `searchsorted`, pickle sem cache, artefato antigo lazy).
