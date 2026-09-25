# doc_model_knn.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_knn.py
- **Tipo:** Detector de anomalia por distância local (kNN - PyOD)
- **Posicao no ensemble:** votante 5 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 30 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/8 ate fim da etapa 8/8, antes da separacao treino/score; hoje o treino tem 7 etapas e o score 6), medido ainda com algorithm=ball_tree (antes da migracao para brute e do lookup vetorizado de embeddings; nao remedido) - AMD Ryzen 5 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar lancamentos com distância local elevada no espaco de features, combinando 7 variaveis escalares com embeddings IK de conta e area.

## 3. Fundamentação teórica

O kNN do PyOD pontua cada amostra pela distância local aos vizinhos mais proximos. No projeto, a saída usa diretamente decision_function, mantendo a convencao de sinal positiva para anomalias maiores.

Regra de classificação no pipeline:

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.knn.KNN. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.knn.KNN>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. Nearest Neighbors. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/neighbors.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

O kNN para anomalia mede "isolamento por distância". Se um ponto esta longe dos vizinhos mais proximos, ele tende a ser raro.

Para cada ponto $x$:

1. calcular distâncias a todos os pontos de referência;
2. selecionar os $k$ menores valores;
3. transformar essas distâncias em score.

Forma generica do score:
$$
score(x)=g\big(d_{(1)}(x),\dots,d_{(k)}(x)\big)
$$
onde $g$ depende do metodo (por exemplo, maior distância entre os $k$ vizinhos, media, etc.).

No projeto, usa-se a saída do modelo como degree monotono de anomalia e limiar por contamination. Intuição: clusters densos geram distâncias pequenas; pontos de fronteira/isolados geram distâncias grandes.

## 4. Adaptações para o contexto BNDES

1. Uso de embeddings IK (dict_account_ik.json e dict_unit_ik.json) junto com 7 features escalares; o sha256 dos dois dicionarios e gravado no artefato e conferido no score-only.
2. Montante: mont_mi_z = (mont_mi bruto - media) / desvio da regua do painel_train, mesma coluna no treino e no score (sem fallback para mont_mi_wz). O modelo ve as caudas naturais do montante no treino e a contamination fica calibrada na mesma escala do score.
3. Padronizacao: StandardScaler nas 7 escalares, ajustado nas linhas de ajuste do modelo (train+test apos o cap; coluna constante fica com escala 1) e persistido no artefato (`feature_scaler`, `scaled_feature_names`); o score-only aplica o mesmo scaler. Sem ela a distancia euclidiana era dominada por dias_ultimo (em dias): num painel com dias_ultimo exponencial (escala 365) e 20 montantes plantados em |mont_mi_z| = 6, nenhum dos 20 maiores graus era montante extremo; com o scaler, 19 de 20 (tests/test_knn.py). Embeddings IK nao sao padronizados. Excecao: `mont_mi_z` fica FORA da reescala (passthrough): ja chega padronizado pela regua robusta do painel_train (media/desvio do winsorizado, src/features.py), e o desvio bruto dele, inflado pela cauda contabil (|z| em milhares), comprimiria os desvios moderados do montante. Apos o `fit`, a coluna de `mont_mi_z` do scaler e forcada a identidade (`mean_ = 0`, `scale_ = 1`, `var_ = 1`), inclusive no scaler proprio do auxiliar do holdout; o contrato do payload (scaler com as 7 colunas em `scaled_feature_names`) nao muda; analyze_contamination nao reaplica o scaler (le os graus de `recalibration.reference` do artefato). O meta registra `feature_scaling.passthrough_features = ["mont_mi_z"]` e `passthrough_note`. Evidencia (painel sintetico, 5 seeds: 20.000 linhas de treino e 10.000 de score com mont_mi_z ~ N(0,1), 0,5% de cauda com |z| log-uniforme em [200, 5000] e 50 desvios moderados plantados no score com |z| ~ U(4, 6)): o desvio bruto de mont_mi_z ficava em ~143, e so 1,0 dos 50 plantados entravam no top-K (K = contamination x n_score = 261; 1,2 acima do threshold); com passthrough, 49,6 no top-K e 50 acima do threshold, sem perder a cauda (46,6 -> 48,8 dos ~49 extremos no top-K).
4. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): um kNN auxiliar, com os mesmos parametros, cap (KNN_TRAINING_ROWS_CAP) e preparo, e ajustado SO no painel_train (painel_test = ultimos TEST_HOLDOUT_MONTHS meses do periodo de treino). E so diagnostico: o auxiliar pontua uma amostra estratificada deterministica de ate KNN_HOLDOUT_TEST_SAMPLE = 250.000 linhas do painel_test (mesma estratificacao proporcional por periodo YYYY-MM e no_conta_1d do cap de ajuste, seed KNN_RANDOM_STATE; <= 0 = painel inteiro), no lugar do painel_test inteiro (2,5M linhas na base real; mesmo desenho do LOF, cujo diagnostico custava ~2h50). Com ele: threshold_train_only (threshold do auxiliar), threshold_test_calibrated (quantil 1-contamination dos graus da amostra do painel_test pelo auxiliar), anomaly_rate_test (fracao da amostra com grau > threshold_train_only, comparavel com contamination) e delta/alerta de estabilidade entre os dois thresholds. O auxiliar (com seu proprio scaler, ajustado so no painel_train) e descartado; o modelo final continua ajustado em train+test e a decisao usa threshold_train_model do modelo final (o score nao muda com a flag nem com a amostragem: tests/test_knn.py compara o artefato final com o diagnostico desligado, com cap nao atingido e com cap atingido; com cap nao atingido o diagnostico e identico ao calculo no painel_test inteiro). O meta registra os tamanhos usados (`train_rows_total`, `train_rows_used`, `test_rows_total`, `test_rows_scored`), os caps e a `sampling_seed`. painel_train com menos de n_neighbors + 1 linhas: diagnostico pulado com aviso (`skipped_reason`), sem abortar o treino.
5. Downsample estratificado por período/no_conta_1d sob cap de treino (data invalida -> "unknown", conta nula -> "?").
6. Enriquecimento final com avg/median via dict_iqr (chaves em mont_mi bruto: mont_mi nulo -> sign nulo, conta nula -> sem match; fallback final = media/mediana globais do treino, em mont_mi bruto).
7. pyod 2.0.7: o FutureWarning sobre `algorithm` e suprimido pontualmente (o valor e repassado ao NearestNeighbors interno e vale no fit e no decision_function). Com brute o pyod ainda constroi um BallTree proprio em `tree_`, nao usado pelo decision_function; o atributo e removido logo apos o fit (nao ocupa memoria nem o artefato).

## 5. Premissas adotadas

1. Distância local captura outliers operacionais relevantes no dominio contabil.
2. Os dicionarios IK estao consistentes em dimensao e contem tokens de fallback.
3. O valor inicial de contamination e 0,25% (0.0025); o valor vigente em config.py (0.0261) resulta da calibração por elbow (secao 6.1).

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_neighbors | 20 | KNN_N_NEIGHBORS | Escala local da vizinhanca |
| contamination | 0.0261 | KNN_CONTAMINATION | Calibrado por elbow (valor inicial 0.0025) |
| method | largest | KNN_METHOD | Score de severidade por distância |
| algorithm | brute | KNN_ALGORITHM | Exato; ArgKmin do sklearn em lotes (d=27 > 15) |
| n_jobs | N_JOBS (CONTABIL_N_JOBS, padrao 4) | KNN_N_JOBS | Limite de threads OpenMP/BLAS via threadpoolctl no fit e no score |
| leaf_size | 30 | KNN_LEAF_SIZE | Ignorado com brute (so afeta arvores); registrado no meta so quando o NearestNeighbors usou arvore de fato (`parameters.algorithm_effective`) |
| block_search | True | KNN_BLOCK_SEARCH (constante local em _knn.py) | Busca exata por blocos de embedding no score (secao 9.9); False = decision_function do pyod |
| training_rows_cap | 200000 | KNN_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | KNN_SCORE_BATCH_SIZE | Controle de memoria (score e calibração em lotes; matriz montada uma vez) |
| random_state | 67 | KNN_RANDOM_STATE (= RANDOM_SEED) | Reprodutibilidade do downsample |
| threshold_stability_alert | 0.10 | KNN_THRESHOLD_STABILITY_ALERT | Alerta de estabilidade: threshold_delta_rel = abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | Ajusta o kNN auxiliar so no painel_train (um ajuste extra); False = diagnosticos None |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | Tamanho do painel_test (ultimos meses do treino) usado no diagnostico |
| holdout_test_sample | 250000 | KNN_HOLDOUT_TEST_SAMPLE | Maximo de linhas do painel_test pontuadas pelo auxiliar (so diagnostico; amostra estratificada, seed KNN_RANDOM_STATE; <= 0 = painel inteiro) |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar inicialmente com contamination padrão de 0,25% (0.0025).
2. Rodar src/analyze_contamination.py para avaliar elbow.
3. Rodar src/set_contamination.py para persistir novo valor.
4. `python src/models/_knn.py --recalibrate` (sem retreino; secao 9.1.2) e depois `--score-only`.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares (mont_mi_z incluso) + mont_mi + no_conta_5d + area_depto | Treino do modelo final (train+test); diagnostico fora da amostra (auxiliar so no painel_train, avaliado no painel_test) |
| painel_score.parquet | mesmas features + campos base de output | Inferencia |
| dict_account_ik.json | category_to_vector | Embedding de conta |
| dict_unit_ik.json | category_to_vector | Embedding de area |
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
| output/knn.parquet | Parquet snappy | Registros atipicos com degree e referências |
| output/knn.csv | CSV BRL | Saída operacional |
| model_artifacts/knn.joblib | joblib lz4 | Modelo (sem o BallTree extra do pyod) + feature_scaler (StandardScaler das 7 escalares; identidade em mont_mi_z) + scaled_feature_names + contamination + sha256 dos dicionarios IK + `recalibration` (graus de referencia para --recalibrate, secao 9.1.2) + metadados de features/embeddings |
| model_artifacts/knn_meta.json | JSON | Parametros, contamination, feature_scaling, thresholds, holdout_diagnostics, recalibration_schema_version/recalibration_rule, recalibrated_at/recalibration_history (apos --recalibrate), drift e rastreabilidade |

**Padroes de serializacao aplicados:**

- Parquet: compressão snappy.
- joblib: compressão lz4.
- CSV: codificacao utf-8, separador ;, data dd/mm/aaaa e números no padrão brasileiro.

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador do lancamento | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data do lancamento | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag binaria | 1 = anomalo |
| atipico_degree | float32 | Score do modelo | Maior = mais anomalo |
| avg | float | Media de referência | Contextualizacao |
| median | float | Mediana de referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_knn
- **Campo de grau:** atipico_degree_knn
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline de execução

Treino (`train_pipeline`, 7 etapas; nao le o painel_score nem grava saidas):

1. Carrega train/test e valida colunas (mont_mi_z e mont_mi obrigatorios; erro em stderr + evento JSON no log); painel_score e dict_iqr nao sao exigidos.
2. Carrega dicionarios IK (sha256 do arquivo lido) e valida tokens/dimensoes.
3. Prepara base de treino, aplica cap e downsample.
4. Diagnostico fora da amostra: com HOLDOUT_DIAGNOSTICS, ajusta scaler e kNN auxiliares so no painel_train (mesmo downsample/matriz/`_fit_knn`), pontua por `_predict_knn` uma amostra de ate KNN_HOLDOUT_TEST_SAMPLE linhas do painel_test (log da etapa com `train_rows_used=usadas/total` e `test_rows_scored=pontuadas/total`) e calcula threshold_train_only, threshold_test_calibrated, anomaly_rate_test e o alerta de estabilidade; o auxiliar e descartado antes do ajuste final (nunca ha dois modelos em memoria). Com False, loga "diagnosticos desativados" e nao ajusta nada extra. painel_train com menos de n_neighbors + 1 linhas: pulado com aviso.
5. Ajusta o StandardScaler nas linhas de ajuste (mont_mi_z forcado a identidade) e monta a matriz: 7 escalares (6 padronizadas + mont_mi_z passthrough) + embedding conta + embedding area.
6. Treina o KNN final em train+test e calcula threshold_train_model.
7. Persiste artefatos (nada derivado do painel_score: sem `score_rows`, `anomaly_rows` nem `drift_stats_*` no meta e sem o painel_score em `input_files`).

Score (`score_pipeline`, 6 etapas, 9.1.1): pontua painel_score em lotes (decision_function) com o artefato, filtra atipicos, enriquece com dict_iqr e grava as saidas.

### 9.1.1 Modos de execucao e score-only

- `python src/models/_knn.py` (padrao): `train_pipeline()` e depois `score_pipeline()`; so o score exige o painel_score.
- `python src/models/_knn.py --train-only`: so treina e persiste o artefato; nao le o painel_score (pode nao existir) nem grava output/knn.*. Mutuamente exclusivo com `--score-only`; `--train-only` seguido de `--score-only` gera a mesma saida da execucao padrao.
- Execução do score: `python src/models/_knn.py --score-only`.
- Le SOMENTE painel_score, model_artifacts/knn.joblib, knn_meta.json, dict_iqr.json e os dicionarios IK; nao le painel_train/painel_test, nao recalcula threshold nem scaler (usa `threshold_degree = model.threshold_` e `feature_scaler` do artefato) e nao recalibra no painel_test.
- Exige artefato treinado com `score_only_schema_version >= 2` (payload com `feature_scaler`, `scaled_feature_names`, `embedding_dict_sha256`, `contamination`, `threshold_degree`; meta com `global_avg`, `global_median`); artefato anterior gera `RuntimeError` pedindo retreino. sha256 atual de dict_account_ik.json ou dict_unit_ik.json diferente do gravado no treino gera `RuntimeError` pedindo retreino. Divergencia de `feature_names`, `embedding_sizes`, `scalar_features` ou do scaler gera `ValueError`. Erros de validacao vao para stderr e para o pipeline_log como evento JSON.
- KNN_CONTAMINATION do config diferente da contamination do artefato: aviso explicito (console + evento JSON) sugerindo `--recalibrate`; o threshold do artefato continua valendo ate a recalibracao. O drift log registra `contamination` do artefato e `config_contamination`.
- painel_score vazio: saida vazia gravada (sobrescreve output/knn.*), sem chamar o scaler.
- Nao altera nada em model_artifacts/; grava apenas output/knn.csv, output/knn.parquet, pipeline_log.jsonl (etapas `score-only k/6 - ...`) e drift_monitor.jsonl (`stage = "score_only"`).
- Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.
- Valores nao finitos em thresholds/estatisticas globais/scaling fazem o treino falhar antes de persistir (meta gravado com `allow_nan=False`).

### 9.1.2 Recalibracao sem retreino (`--recalibrate`)

- `python src/models/_knn.py --recalibrate` (mutuamente exclusivo com `--train-only` e `--score-only`; `main(recalibrate=True)`): le SO model_artifacts/knn.joblib e knn_meta.json (nenhum painel, nao pontua, nao grava output/), aplica a KNN_CONTAMINATION atual do config e regrava payload e meta atomicamente (arquivo `.tmp` + `os.replace`).
- A contamination nao entra no ajuste do kNN (`decision_scores_` nao depende dela); so define `threshold_ = percentile(decision_scores_, 100 * (1 - contamination))` (BaseDetector._process_decision_scores do pyod 2.0.7). O treino persiste `payload["recalibration"] = {schema_version: 1, degree_orientation: "maior = mais atipico", reference: {train_degree: decision_scores_ do ajuste final, float64}, rule, holdout: {aux_train_degree: decision_scores_ do auxiliar, test_degree: graus da amostra do painel_test} ou None}` e `recalibration_schema_version = 1` no payload e no meta. `_threshold_from_reference` e a mesma funcao usada no `_fit_knn` (final e auxiliar) e no `--recalibrate`: recalibrar com a contamination do treino reproduz o threshold exatamente, e recalibrar com outra contamination e identico a treinar do zero com ela (threshold, `labels_`, meta, bloco holdout e saida do score-only; tests/test_knn.py).
- Atualiza `model.threshold_`, `model.labels_`, `model.contamination`, `payload["threshold_degree"]` e `payload["contamination"]`; no meta, `threshold_degree`, `threshold_train_model`, `anomaly_rate_train`, `contamination`, `parameters.contamination`, o bloco `holdout_diagnostics` (recalculado dos graus do auxiliar por `_holdout_from_degrees`, a mesma funcao do treino; tamanhos, caps e seed mantidos) e as chaves top-level de compatibilidade, `recalibrated_at` e `recalibration_history` (lista de `{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`).
- Contamination do config igual a do artefato: no-op com mensagem (nada regravado). Artefato sem `recalibration` (ou schema diferente): `RuntimeError` pedindo retreino. Evento JSON no pipeline_log (`recalibrate - ...`) e print curto. Depois de recalibrar, o `--score-only` nao avisa mais divergencia de contamination.
- Custo no treino: nenhum passo extra; o artefato cresce ~8 B por linha de ajuste (ate 200k) mais as amostras do diagnostico.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- threshold_train_model = model.threshold_
- atipico = 1 quando atipico_degree > threshold_train_model

### 9.3 Features utilizadas (detalhamento)

| Feature | Tipo | Origem | Transformacao | Fill value |
| --- | --- | --- | --- | --- |
| mont_mi_z | float | painel (montante bruto padronizado pela regua do painel_train; train, test e score) | float32 + clip FEATURE_ABS_CLIP; passthrough (identidade no StandardScaler) | 0.0 |
| tipo_doc_hot | int/float | features.py | float32 + StandardScaler | 0.0 |
| sin_data | float | features.py | float32 + StandardScaler | 0.0 |
| cos_data | float | features.py | float32 + StandardScaler | 0.0 |
| dias_ultimo | float | features.py | float32 + StandardScaler | -1.0 |
| e_primeiro | int/float | features.py | float32 + StandardScaler | 0.0 |
| log1p_var_median_3m | float | features.py (NaN sem historico na janela) | float32 + StandardScaler | 0.0 |
| no_conta_5d_emb_* | float[] | dict_account_ik.json | lookup vetorial (sem padronizacao) | vetor OOV |
| area_depto_emb_* | float[] | dict_unit_ik.json | lookup vetorial (sem padronizacao) | vetor AUTO/OOV |

O preenchimento e aplicado antes da padronizacao; os valores ficam em `scalar_fill_values` e `feature_scaling` (media/escala por feature) do meta.

### 9.4 Uso do dicionario de embeddings IK

1. DICT_ACCOUNT_IK_PATH para no_conta_5d e DICT_UNIT_IK_PATH para area_depto.
2. OOV_TOKEN obrigatório; AUTO_TOKEN herdado de OOV quando ausente.
3. Categoria nao mapeada usa vetor OOV.
4. area_depto vazia/nula normalizada para AUTO.
5. Erro em dimensoes inconsistentes ou category_to_vector ausente.

### 9.9 Rodada 6: dicionarios IK do diagnostico, score deduplicado e por blocos, persistencia atomica

1. Diagnostico fora da amostra (contrato C1): o kNN auxiliar (ajustado so no painel_train) usa `dict_account_ik_train.json`/`dict_unit_ik_train.json` (`paths.DICT_ACCOUNT_IK_TRAIN_PATH`/`DICT_UNIT_IK_TRAIN_PATH`, gerados por train_embedding_ik.py so com o painel_train, mesma dimensao/parametros/semente): categorias que so aparecem no painel_test caem em OOV, como no score real. Meta: `holdout_diagnostics.holdout_ik_dicts = "train (ajustados so no painel_train)"` e `holdout_ik_dicts_sha256`. Ausente qualquer um dos dois arquivos: o auxiliar usa os dicionarios completos (train+test), com aviso no console/pipeline_log e `holdout_ik_dicts = "train+test (otimista)"` (os embeddings ja viram o periodo de teste). O modelo final, o threshold e o score continuam com os dicionarios completos; o `--recalibrate` preserva esses campos.
2. Score deduplicado: so as linhas distintas da matriz sao pontuadas (comparacao byte a byte; `models._neighbors_core.unique_rows`, equivalente a `np.unique(X, axis=0, return_inverse=True)` e ~6x mais rapido) e o resultado e expandido pelo inverso. O score de cada linha independe das demais, entao e bit a bit identico ao integral (testes de equivalencia). Ganho = 1 / fracao de linhas distintas (sintetico do auditor: 93% distintas, ~1,07x; medir na base real com scratchpad audit5/ik/diag_real.py).
3. Busca exata por blocos de embedding no score (`KNN_BLOCK_SEARCH = True`, constante local em _knn.py; False = `decision_function` do pyod; `models._neighbors_core`): as colunas de embedding sao subconjunto das colunas, logo ||q - x|| >= ||emb(q) - emb(x)||. Por grupo de consultas com o mesmo par (conta, area): k-dist provisoria nos pares mais proximos em embedding; so pares com ||emb||^2 <= k-dist^2 (+ margem de arredondamento) podem conter vizinhos; sublotes ordenados pelo prefixo necessario, pontuados pelo mesmo brute do sklearn (`ArgKmin`); consultas cujo prefixo cobre >= 50% do treino vao para o brute global. Cada distancia (consulta, linha de treino) e calculada pela mesma rotina, entao as k menores distancias (e o grau: k-esima, media ou mediana) sao bit a bit identicas ao pyod (tests/test_neighbors_core.py, tests/test_knn.py); em empates so pode mudar qual linha empatada e o vizinho, sem efeito no grau. So vale para NearestNeighbors brute euclidiano (KNN_ALGORITHM = "brute"). Ganho medido no score (sintetico audit5/ik/gen.py, 4 CPUs compartilhadas): 200k x 100k 9,2x wall; 1M x 100k 19x wall / 22x CPU (2,1% dos pares avaliados), distancias identicas. Nao aplicada no ajuste (substituiria o fit do pyod/NearestNeighbors; ganho potencial medido no kneighbors do treino, 100k linhas: 7,5x CPU, k-dist identica).
4. Persistencia: `_persist_model` grava payload e meta em temporario + `os.replace`, meta por ultimo (`_atomic_write_artifacts`, a mesma funcao do `--recalibrate`): uma interrupcao nunca deixa artefato parcial nem meta novo com payload antigo.

## 10. Logging e drift

1. execution log em 7 etapas no treino (thresholds, anomaly_rate_train, diagnostico fora da amostra) e 6 no score (`score-only k/6`, com p95/max); avisos (`AVISO: ...`) e erros de validacao (`ERRO: ...`) tambem como eventos JSON.
2. drift log emitido so pelo score (`stage = "score_only"`, inclusive na execucao padrao) com threshold_train_model, `contamination` do artefato, `config_contamination`, score_rows, anomaly_rows, model_created_at, anomaly_rate_train e o bloco holdout_diagnostics do meta (campos de diagnostico None quando desativados ou pulados).
3. Meta: bloco `holdout_diagnostics = {enabled, method, holdout_months, skipped_reason, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, sampling, sampling_seed, train_rows_cap, test_sample_cap, train_rows_total, train_rows_used, test_rows_total, test_rows_scored, holdout_ik_dicts, holdout_ik_dicts_sha256}` (`n_test` = graus finitos na amostra pontuada; campos de amostragem None com o diagnostico desativado; no pulado, `test_rows_scored = 0`). As chaves top-level antigas (`threshold_test_calibrated`, `n_test_calibrated`, `threshold_delta_abs`, `threshold_delta_rel`, `threshold_stability_warning`) e `anomaly_rate_test` repetem os valores do bloco (None quando desativado). anomaly_rate_test volta ao meta: na fase 2 foi removida por ser tautologica (quantil dos mesmos scores dentro da amostra); agora e medida fora da amostra e compara-se com contamination.
4. O meta nao contem afirmacoes empiricas nao calculadas nem falsas (a antiga `complementarity_note` com correlacao Spearman e a `signal_note`, que dizia que o sinal do kNN era oposto ao do IF/EIF, foram removidas: em todos, atipico_degree maior = mais anomalo).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_knn.py | 67 | modos de execucao (padrao = treino e depois score; `train_only` treina sem painel_score e sem gravar saida nem contagens do score no meta; `train_only` + `score_only` identico ao padrao em runtime sintetico), mont_mi_z passthrough (identidade no scaler, roundtrip joblib; desvios moderados plantados entram no top-K so com passthrough), kNN real (threshold_ = quantil 1-contamination de decision_scores_, taxa de ajuste ~ contamination, decision_function = k-esima distancia; com brute sem tree_ e sem FutureWarning), StandardScaler (constante -> escala 1, embeddings intactos) e experimento "dias_ultimo nao domina", sign nulo para mont_mi NaN e conta nula, contrato mont_mi_z sem fallback, estratos com data invalida/conta nula, painel_train pequeno pulado sem ajustar o auxiliar, treino real + score-only em runtime sintetico (aviso e drift log de contamination, troca de dict IK -> RuntimeError, score vazio, painel_train com 10 linhas), regra de score/sinal, diagnostico fora da amostra (auxiliar ajustado so com as linhas do painel_train e final com train+test; flag False sem ajuste extra e `holdout_diagnostics.enabled = false`; score identico com a flag True/False; bloco com delta relativo por abs(); amostra do painel_test respeita KNN_HOLDOUT_TEST_SAMPLE, e deterministica e registra tamanhos/seed no meta; kNN real: payload, threshold e score finais identicos com o diagnostico desligado, sem cap atingido e com cap atingido, e diagnostico sem cap atingido igual ao calculo no painel inteiro), avaliacao do painel_test em lotes com validacao de tamanho e bloco a partir dos graus do auxiliar, --recalibrate (mesma contamination reproduz threshold exato e o bloco holdout; outra contamination == treino do zero em threshold, labels_, meta, holdout e saida do score-only, sem aviso de contamination no score-only; nao le paineis; artefato sem `recalibration` -> RuntimeError; no-op com contamination igual), CSV BRL com serie vazia/so NaN, batch scoring, normalização e embeddings vetorizados (equivalencia com a implementacao anterior), downsample (identico a implementacao anterior), CSV BRL, metadados (chaves score-only, rejeicao de valores nao finitos), score_pipeline e despacho de main (inclusive `recalibrate` exclusivo); rodada 6: dicts IK so do painel_train no auxiliar (presentes -> usados; ausente -> completos com aviso), score deduplicado e busca por blocos bit a bit identicos ao pyod, algorithm_effective no meta, escrita atomica |
| tests/test_neighbors_core.py | 8 | deduplicacao (`unique_rows`) e busca exata por blocos: distancias do kNN bit a bit iguais ao brute (1 e 2 threads; caminhos provisorio, recorte e brute global), `decision_function` do pyod identico (largest/mean/median), LOF seguro com flags identicas e <= 4 ulp (empates exatos no aglomerado de duplicatas -> brute global), nao aplicavel a arvores/outras metricas |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
