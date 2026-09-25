# doc_model_ecod.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_ecod.py
- **Tipo:** Detector de anomalia por distribuição empirica (ECOD)
- **Posicao no ensemble:** votante 6 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/10 ate fim da etapa 10/10) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Detectar observacoes com baixa probabilidade empirica nas caudas das features escalares do painel.

## 3. Fundamentação teórica

ECOD usa funções de distribuição acumulada empirica por feature para estimar raridade de cada ponto, sem assumir forma parametrica gaussiana.

No pipeline:

- atipico_degree = decision_function(x)
- threshold_degree = model.threshold_
- atipico = 1 quando atipico_degree > threshold_degree

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.ecod.ECOD. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.ecod.ECOD>. Acesso em: 15 mar. 2026.
- NIST/SEMATECH. e-Handbook of Statistical Methods - Empirical Distribution Function. Disponivel em: <https://www.itl.nist.gov/div898/handbook/>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

ECOD e um metodo nao parametrico: ele nao assume distribuição normal, t de Student etc. Em vez disso, usa a distribuição empirica observada em cada feature.

Para uma feature $X_j$, calcula-se a CDF empirica do treino $\hat{F}_j(x_j)$ (implementacao `EcdfOutlierScorer`, em `models/_scoring_core.py`: esquerda $F_l = \#\{x \le x_{ij}\}/n$, direita $F_r = \#\{x \ge x_{ij}\}/n$, $U_l = -\log F_l$, $U_r = -\log F_r$; $U_{skew} = U_l$ se a assimetria da coluna e negativa, $U_r$ se positiva e $U_l + U_r$ se e zero, inclusive coluna constante; score = soma por feature de $\max(U_l, U_r, U_{skew})$). A raridade de cauda pode ser representada por:
$$
r_j(x)=\min\{\hat{F}_j(x_j),\ 1-\hat{F}_j(x_j)\}
$$
Valores pequenos de $r_j$ indicam que $x_j$ esta perto de uma cauda. O score multivariado agrega essas raridades ao longo das features para produzir um degree final.

Intuição: um ponto pode nao ser extremo em media/desvio global, mas pode ser extremo em uma ou mais caudas marginais; ECOD captura isso de forma robusta e rápida.

## 4. Adaptações para o contexto BNDES

1. Uso exclusivo de 7 features escalares (sem embeddings).
2. Exclusao automática de features com variância zero.
3. Score em lotes para controle de memoria.
4. Enriquecimento de saída com avg/median via dict_iqr.
5. Contrato de montante: a feature e `mont_mi_z = (mont_mi bruto - media) / desvio` da regua (winsorizado do painel_train), a MESMA coluna no treino e no score (sem fallback para `mont_mi_wz`; ausente -> `KeyError`). O modelo ve as caudas naturais no treino e `contamination` fica calibrada na escala do score. `mont_mi` bruto define `sign` (NaN fica sem sinal e recebe as referencias globais) e as referencias avg/median.
6. Diagnosticos fora da amostra (secao 9.3): ECOD auxiliar ajustado so no painel_train e avaliado no painel_test (ultimos `TEST_HOLDOUT_MONTHS` meses), mesmo padrao de COPOD/HBOS.

## 5. Premissas adotadas

1. Caudas empiricas das features capturam anomalia operacional.
2. O valor de contamination vigente e o de `ECOD_CONTAMINATION` (config.py; atualizado por set_contamination.py).
3. Treino sob cap preserva representatividade mínima.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0111 | ECOD_CONTAMINATION | taxa alvo (calibrada por analyze/set_contamination) |
| training_rows_cap | 1000000 | ECOD_TRAINING_ROWS_CAP | custo controlado |
| score_batch_size | 250000 | ECOD_SCORE_BATCH_SIZE | memoria/throughput |
| random_state | 67 | ECOD_RANDOM_STATE (= RANDOM_SEED) | reproducibilidade da amostragem |
| zero_variance_epsilon | 1e-12 | ECOD_ZERO_VARIANCE_EPSILON | estabilidade numerica |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | liga o modelo auxiliar so no painel_train |
| threshold_stability_alert | 0.10 | ECOD_THRESHOLD_STABILITY_ALERT (config.py) | alerta de estabilidade do threshold fora da amostra |

O `EcdfOutlierScorer` pontua com `searchsorted` single-thread (nos valores distintos do treino, secao 15): nao ha `n_jobs`.

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor vigente de `ECOD_CONTAMINATION`.
2. Rodar src/analyze_contamination.py.
3. Aplicar com src/set_contamination.py.
4. Reexecutar src/models/_ecod.py.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | mont_mi (bruto), mont_mi_z, tipo_doc_hot, dias_ultimo, e_primeiro, log1p_var_median_3m | Treino |
| painel_score.parquet | mesmas features + campos base | Inferencia |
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
| output/ecod.parquet | Parquet snappy | Registros atipicos com degree |
| output/ecod.csv | CSV BRL | Saída operacional |
| model_artifacts/ecod.joblib | joblib lz4 | Modelo + metadados de features ativas |
| model_artifacts/ecod_meta.json | JSON | Parametros, `threshold_degree`, bloco `holdout_diagnostics`, `amount_contract`, `feature_fill_values` e `score_only_schema_version = 4` (sem contagens do score: secao 13) |

**Padroes de serializacao aplicados:** parquet snappy, joblib lz4, CSV BRL (utf-8, ;, data e número BR).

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
| atipico_degree | float32 | Score ECOD | Maior = mais anomalo |
| avg | float | Media de referência | Contextualizacao |
| median | float | Mediana de referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_ecod
- **Campo de grau:** atipico_degree_ecod
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas (inclui `mont_mi` e `mont_mi_z`).
2. Concatena train+test e aplica o cap de treino (chaves de referencia so no score, secao 15).
3. Monta matriz escalar e remove colunas de variância zero.
4. Treina ECOD e obtém threshold_degree.
5. Diagnosticos fora da amostra (se `HOLDOUT_DIAGNOSTICS`), secao 9.3.
6. Pontua painel_score em lotes.
7. Loga drift stats (all/anomalies).
8. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Features utilizadas

- mont_mi_z, tipo_doc_hot, dias_ultimo, e_primeiro, log1p_var_median_3m (`ECOD_FEATURE_COLUMNS`, config.py).
- sin_data/cos_data ficam fora: a cauda da ECDF de uma codificacao ciclica cai nos dias de virada de trimestre (falso positivo sazonal). Evidencia (datas uniformes, 1M de treino 2024-2025, 600k de score em abril/2026): com sin/cos a taxa de 01-03/abr foi 4,8%/13,9%/6,1% (ECOD, contamination 1,11%) e 5,2%/15,3%/6,5% (COPOD, 0,71%), taxa do mes 1,86%/1,95%; sem sin/cos 0,95%/1,12%/1,26% e 0,57%/0,69%/0,75%, taxa do mes 1,10%/0,70% (= contamination). Em datas uniformes (1M linhas), a razao entre a maior e a menor taxa diaria de alertas cai de 45x (ECOD) e 143x (COPOD), concentrada nos dias 0/91/92/183/273/274, para 3,7x/3,9x (ruido amostral) sem sin/cos.
- Fill values (NaN/inf): 0.0 (geral) e -1.0 para dias_ultimo; gravados no meta em `feature_fill_values`.
- Sem uso de embeddings neste modelo.

### 9.3 Diagnosticos fora da amostra (HOLDOUT_DIAGNOSTICS)

- O modelo final continua ajustado em painel_train + painel_test e o threshold de decisao (`threshold_degree`) e o do modelo final: o score e identico com a flag ligada ou desligada.
- Com `HOLDOUT_DIAGNOSTICS = True`, um ECOD auxiliar e ajustado SO no painel_train com o mesmo preparo, cap e selecao de features (`_downsample_training_frame`, `_prepare_scalar_matrix`, `_select_active_features`, `_fit_ecod`), pontua o painel_test e e descartado.
- Bloco `holdout_diagnostics` do meta: `threshold_train_only`, `threshold_test_calibrated` (quantil 1 - contamination dos graus do painel_test), `anomaly_rate_test` (fracao do painel_test com grau > `threshold_train_only`; comparar com `contamination`), `threshold_delta_abs`, `threshold_delta_rel` (denominador `|threshold_train_only|`), `threshold_stability_warning` (`delta_rel > stability_alert`), `enabled`, `method`, `holdout_months`, `contamination`, `n_test`.
- Com `HOLDOUT_DIAGNOSTICS = False`: nenhum ajuste extra; campos `null` e log "diagnosticos desativados".

## 10. Logging e drift

- execution log em 7 etapas (treino) e 5 etapas prefixadas `score-only` (score, na execucao padrao e no modo score-only).
- drift log so no score (`stage = "score_only"`) com threshold_degree, contamination (a do artefato), score_rows, anomaly_rows e contagem de features ativas/excluidas. Os diagnosticos fora da amostra (threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_abs/rel, threshold_stability_warning) ficam no bloco `holdout_diagnostics` do meta e no execution log do treino.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_ecod.py | 46 | matriz escalar (sem fallback para mont_mi_wz), clipping, exclusao de variância zero, score em lote, downsample (estrato de NaT), sinal do mont_mi bruto, colunas obrigatorias do contrato, diagnosticos fora da amostra (auxiliar so no painel_train, flag desligada, score identico), persistência de metadados e score-only; treino apartado do score (`--train-only` sem painel_score, meta sem contagens do score, dispatch de main); recalibracao sem retreino (`--recalibrate`: reference reproduz o threshold do treino, treino(c0) + recalibrate(c1) == treino(c1) com mesmo limite/holdout/output do score-only, nao le paineis, sem `recalibration` -> `RuntimeError`, no-op com a mesma contamination, modos exclusivos) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_ecod.py --score-only` carrega `model_artifacts/ecod.joblib` + `ecod_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/ecod.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 4` no meta, com `global_avg`, `global_median` e o threshold persistidos). Artefato antigo gera erro pedindo retreino.
- O threshold nunca e recalculado no score-only (mudar contamination sem retreino: `--recalibrate`, secao 14); o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k ecod` (treino+score vs score-only com saida identica e artefato inalterado).
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models ecod,... [--score-only]` (ver README, passo 16).

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_ecod.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/ecod.joblib` + `ecod_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/ecod.*`. E mutuamente exclusivo com `--score-only`.
- A execucao padrao e `train_pipeline()` (so treino, 7 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: `score_rows`, `anomaly_rows`, `drift_stats_all`/`drift_stats_anomalies` e `input_files.score` sairam do meta e ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models ecod --train-only` (nao exige painel_score).
- Teste: `tests/test_score_only_roundtrip.py -k ecod` (`test_train_only_without_score_panel_then_score_only`: `--train-only` com o painel_score removido e depois `--score-only` reproduz o output da execucao padrao).

## 14. Recalibracao sem retreino (`--recalibrate`)

A contamination nao entra no ajuste: so define o limite `threshold_degree` = quantil 1 - contamination dos graus do treino. Por isso o limite pode ser recalculado sem retreinar.

- Treino: o payload (`ecod.joblib`) ganha `recalibration` e `recalibration_schema_version = 1` (tambem no meta), alem de `contamination` (payload e meta). `recalibration = {"schema_version": 1, "degree_orientation": "maior = mais atipico", "reference": {"train": decision_scores_ do modelo final}, "rule": <texto>, "holdout": {"train": graus de treino do auxiliar, "test": graus do painel_test pelo auxiliar} ou None}` (sem auxiliar: `HOLDOUT_DIAGNOSTICS=False` ou painel_train vazio). Nenhum custo extra de treino: sao vetores que o treino ja calcula.
- Regra (funcao unica `_threshold_from_reference`, usada no treino para o modelo final e para o auxiliar, e no `--recalibrate`): `threshold_degree = np.percentile(reference["train"], 100 * (1 - contamination))`, a mesma regra do `EcdfOutlierScorer.fit`. Holdout: `threshold_train_only` pela mesma funcao em `holdout["train"]`; `threshold_test_calibrated` (quantil 1 - contamination dos graus finitos) e `anomaly_rate_test` (fracao do painel_test com grau > `threshold_train_only`) por `_summarize_holdout_test`, compartilhada pelo treino e pelo recalibrate.
- Vetores em float64 (nao float32): o limite e o percentil de graus float64; so assim `recalibrar(contamination do treino) == threshold_degree` gravado (igualdade exata, testada). Tamanho tipico (8 bytes por linha): ate ~8 MB (modelo final, cap 1 M linhas) + ~8 MB por milhao de linhas do ajuste do auxiliar + ~8 MB por milhao de linhas do painel_test.
- `python src/models/_ecod.py --recalibrate` (mutuamente exclusivo com `--train-only` e `--score-only`; `main(recalibrate=True)`): le SO `ecod.joblib` + `ecod_meta.json` (nenhum painel, nem `dict_iqr.json`), usa a `ECOD_CONTAMINATION` ATUAL do config, recalcula `threshold_degree` e o bloco `holdout_diagnostics` e regrava atomicamente (arquivo temporario + `os.replace`) o payload (`threshold_degree`, `contamination`, `model.threshold_`/`model.contamination`) e o meta (`threshold_degree`, `contamination`, `parameters.contamination`, `holdout_diagnostics`, `recalibrated_at` e `recalibration_history` com `{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`). Nao retreina, nao pontua e nao grava output.
- Contamination do config igual a do artefato: no-op com mensagem (nada regravado). Artefato sem `recalibration` (treinado por versao anterior) ou com outro schema: `RuntimeError` pedindo retreino (`--train-only`).
- Log: evento JSON no execution log (`recalibrate - recalcular limite sem retreino`, `evento` = `recalibrate` ou `recalibrate_noop`) e print curto.
- O `--score-only` avisa (print + evento JSON `contamination_divergente`) quando a `ECOD_CONTAMINATION` do config difere da contamination do artefato; depois do `--recalibrate` o aviso some.
- Equivalencia (testes `TestEcodRecalibrate`): treino(c0) + `--recalibrate`(c1) gera o mesmo `threshold_degree`, o mesmo `holdout_diagnostics` e o mesmo output do `--score-only` que treino(c1).
- Mudanca no diagnostico: `threshold_test_calibrated` passa a ser o quantil dos graus float64 do painel_test (antes: graus ja convertidos para float32 na coluna `atipico_degree`; diferenca relativa ~1e-7). `anomaly_rate_test` nao muda (a comparacao ja era em float64).
- Fluxo: `--train-only` -> analyze_contamination (le `recalibration.reference`) -> set_contamination -> `--recalibrate` -> `--score-only`.

## 15. Robustez do treino e do score (rodada 6)

- **Escrita atomica do artefato (treino):** `_persist_model` grava payload (`ecod.joblib`) e meta (`ecod_meta.json`) em arquivos temporarios no mesmo diretorio e so depois troca cada um com `os.replace` (meta por ultimo; `_write_atomic_many`, a mesma rotina do `--recalibrate`). Falha no meio (erro, disco cheio, interrupcao) deixa o par anterior intacto e sem temporarios: nunca payload novo com meta antigo/truncado (antes o score-only e o `--recalibrate` quebravam com `JSONDecodeError`).
- **Treino sem `_prepare_reference_keys`:** as chaves de referencia (`sign`, `no_conta_1d`, `area_depto` normalizada) so sao montadas no score (enriquecimento com `dict_iqr`). O treino e o auxiliar do diagnostico usam o painel lido: os metadados leem `mont_mi` com `pd.to_numeric` e a amostragem deriva `no_conta_1d` de `no_conta_5d` (mesma matriz de ajuste e mesmo meta; sem a copia do painel inteiro, ~3x mais rapido no preparo em 5M linhas).
- **Amostragem por posicoes:** `_downsample_training_frame` sorteia posicoes por estrato com `RandomState(seed).choice(len, n, replace=False)` (o mesmo sorteio de `DataFrame.sample(n, random_state=seed)`, variante ja usada em GMM/MCD/FastABOD) e fatia o painel uma unica vez: frame identico ao anterior (`DataFrame.equals`), sem `iloc`/`concat` por estrato.
- **Validacao do painel_score antes da matriz (`_validate_score_features`, mesma regra do `_validate_score_artifact` do MCD):** feature ativa ausente ou sem nenhum valor numerico finito (coluna toda NaN/texto) -> `ValueError` antes de pontuar (antes virava o valor de preenchimento em todas as linhas e o score saia sem erro); feature ativa constante (mais de 1 linha) -> aviso + evento JSON `score_feature_constante` e o score segue.
- **Scoring ~3,3x mais rapido, bit a bit identico (`EcdfOutlierScorer`):** `decision_function` consulta, por coluna, os valores distintos do treino (`u`) e tabelas `-log` pre-calculadas (`u_l_tab`, `u_r_tab`, a partir de `-log(linspace(1/n, 1, n))` e das contagens `#{treino <= x}`/`#{treino >= x}` de cada valor distinto) em vez de `searchsorted` na coluna ordenada inteira: mesmos inteiros de contagem e mesmos valores de log. 4,9M linhas x 7 colunas: ECOD 24,2 s -> 7,4 s, COPOD 28,2 s -> 8,6 s, `np.array_equal` com a versao anterior no treino e no score. As tabelas sao cache: calculadas no fit (via `decision_scores_`) ou, em artefato carregado, na primeira chamada; ficam fora do pickle (`__getstate__`), entao o artefato nao cresce e artefatos antigos funcionam (calculo lazy).
- Artefato: `SCORE_ONLY_SCHEMA_VERSION = 4` (sin_data/cos_data fora das features, secao 9); artefato anterior -> `RuntimeError` pedindo retreino. O `--recalibrate` continua exato (recalibrar(c atual) == limite do treino; recalibrar(c1) == treinar com c1).
- Testes: `TestEcodRound6` em `tests/test_ecod.py` (falha simulada no meta e no payload, treino sem `_prepare_reference_keys`, painel_score com feature NaN/texto e constante, datas nao alteram o grau) e `TestScoringCoreRound6` em `tests/test_scoring_core.py` (tabelas vs `searchsorted`, pickle sem cache, artefato antigo lazy).
