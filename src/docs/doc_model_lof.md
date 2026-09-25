# doc_model_lof.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_lof.py
- **Tipo:** Detector de anomalia por densidade local relativa (LOF)
- **Posicao no ensemble:** votante 4 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 35 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9, antes do diagnostico fora da amostra e da separacao treino/score; hoje o treino tem 8 etapas e o score 6), medido ainda com algorithm=ball_tree (antes da migracao para brute e do lookup vetorizado de embeddings; nao remedido) - AMD Ryzen 5 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits. Medicao posterior na base real (Ryzen 5 5400U, 2 threads): treino completo em ~3h40, das quais ~2h50 no diagnostico fora da amostra (auxiliar em 1M linhas pontuando os 2,5M do painel_test); o diagnostico passou a usar amostras (LOF_HOLDOUT_TRAIN_CAP / LOF_HOLDOUT_TEST_SAMPLE) - nao remedido depois da mudanca

## 2. Objetivo

Detectar pontos com densidade local significativamente menor que a de seus vizinhos proximos no espaco de features com embeddings IK.

## 3. Fundamentação teórica

LOF compara densidade local de cada ponto com a densidade media da vizinhanca. Pontos menos densos que os vizinhos tendem a ser outliers.

No pipeline:

1. modelo usa LocalOutlierFactor com novelty=True.
2. atipico_degree = -score_samples.
3. threshold_degree = -offset_.
4. atipico = 1 quando atipico_degree > threshold_degree.

### 3.1 Intuição e Modelo Matemático (Didático)

LOF compara densidade local de um ponto com a densidade local dos seus vizinhos. A pergunta do algoritmo e: "este ponto esta em uma regiao muito mais rarefeita que o entorno imediato?"

Definições essenciais para um ponto $p$:

1. $k$-distance: distância ao $k$-esimo vizinho.
2. Reachability distance para vizinho $o$:
$$
reach\_k(p,o)=\max\{k\text{-distance}(o),\ d(p,o)\}
$$

3. Densidade local (LRD):
$$
LRD\_k(p)=\left(\frac{1}{|N_k(p)|}\sum_{o\in N_k(p)} reach\_k(p,o)\right)^{-1}
$$

4. Fator LOF:
$$
LOF\_k(p)=\frac{1}{|N_k(p)|}\sum_{o\in N_k(p)}\frac{LRD\_k(o)}{LRD\_k(p)}
$$
Se $LOF\_k(p)\gg 1$, o ponto e localmente anomalo. No projeto, esse conceito e convertido para um degree monotonicamente crescente em anomalia.

## 4. Adaptações para o contexto BNDES

1. Montante: mont_mi_z = (mont_mi bruto - media) / desvio da regua do painel_train (mesma coluna no treino e no score; sem fallback para mont_mi_wz). O modelo ve as caudas naturais do montante no treino e a contamination fica calibrada na mesma escala do score.
2. Padronizacao: StandardScaler nas 7 features escalares, ajustado nas linhas de ajuste do modelo (train+test apos o cap; coluna constante fica com escala 1) e persistido no artefato (`feature_scaler`, `scaled_feature_names`); o score-only aplica o mesmo scaler. Substitui o RobustScaler que so padronizava log1p_var_median_3m: sem padronizar as escalares, a distancia era dominada por dias_ultimo (em dias). Embeddings IK nao sao padronizados. Excecao: `mont_mi_z` fica FORA da reescala (passthrough): ja chega padronizado pela regua robusta do painel_train (media/desvio do winsorizado, src/features.py), e o desvio bruto dele, inflado pela cauda contabil (|z| em milhares), comprimiria os desvios moderados do montante. Apos o `fit`, a coluna de `mont_mi_z` do scaler e forcada a identidade (`mean_ = 0`, `scale_ = 1`, `var_ = 1`), inclusive no scaler proprio do auxiliar do holdout; o contrato do payload (scaler com as 7 colunas em `scaled_feature_names`) nao muda; analyze_contamination nao reaplica o scaler (le os graus de `recalibration.reference` do artefato). O meta registra `feature_scaling.passthrough_features = ["mont_mi_z"]` e `passthrough_note`. Evidencia (mesmo painel sintetico do kNN, 5 seeds; 50 plantados com |z| ~ U(4, 6), cauda de 0,5% com |z| em [200, 5000]): antes 1,6 dos 50 plantados no top-K (K = 352; 1,8 acima do threshold), depois 50 no top-K e acima do threshold. Efeito colateral: por ser uma razao de densidades locais, o LOF passa a ver a cauda extrema do treino como vizinhanca propria e sinaliza menos extremos da cauda do score (38,8 -> 31,2 de ~49 acima do threshold; 38,8 -> 29,8 no top-K).
3. Embeddings IK de conta/area combinados as features escalares; o sha256 de dict_account_ik.json e dict_unit_ik.json e gravado no artefato e conferido no score-only.
4. Cap de treino com amostragem estratificada por período e no_conta_1d (data invalida -> estrato "unknown", conta nula -> "?").
5. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): LOF auxiliar com os mesmos parametros, padronizacao e preparo, ajustado SO no painel_train (painel_test = ultimos TEST_HOLDOUT_MONTHS meses). E so diagnostico e roda com amostras estratificadas deterministicas (mesma estratificacao proporcional por periodo YYYY-MM e no_conta_1d do cap de ajuste, seed LOF_RANDOM_STATE): o auxiliar e ajustado em ate LOF_HOLDOUT_TRAIN_CAP = 200.000 linhas do painel_train (no lugar do LOF_TRAINING_ROWS_CAP = 1M do modelo final) e pontua ate LOF_HOLDOUT_TEST_SAMPLE = 250.000 linhas do painel_test (cap <= 0 = sem amostragem). Motivo: pontuar o painel_test inteiro (2,5M linhas) contra 1M de pontos de ajuste custava ~2h50 do treino na base real. threshold_train_only = -offset_ do auxiliar; threshold_test_calibrated = quantil 1-contamination dos graus da amostra do painel_test pelo auxiliar; anomaly_rate_test = fracao da amostra com grau > threshold_train_only; delta relativo e alerta de estabilidade (limite LOF_THRESHOLD_STABILITY_ALERT = 0.10 em config.py). painel_train com menos de n_neighbors + 1 linhas: diagnostico pulado com aviso (`skipped_reason`), sem abortar o treino. O auxiliar e descartado; o modelo final (train+test), o threshold de decisao e o score nao dependem dele nem da amostragem (tests/test_lof.py compara o artefato final com o diagnostico desligado, com caps nao atingidos e com caps atingidos). Com caps nao atingidos o diagnostico e identico ao calculo anterior (painel_train e painel_test inteiros). O meta registra os tamanhos usados (`train_rows_total`, `train_rows_used`, `test_rows_total`, `test_rows_scored`), os caps e a `sampling_seed`.
6. Enriquecimento de output com avg/median via dict_iqr (chaves de mont_mi bruto: mont_mi nulo -> sign nulo e no_conta_5d nulo -> sem match; fallback final = media/mediana globais do treino).

## 5. Premissas adotadas

1. Estrutura de vizinhanca local e informativa para anomalia no painel.
2. Valor inicial de contamination e 0,25% (0.0025); o valor vigente em config.py (0.0352) resulta da calibração por elbow (secao 9.1.1).
3. Distancias comparaveis entre features exigem escalares padronizadas (StandardScaler); os embeddings IK ja estao em escala comparavel entre si.
4. painel_train e painel_test entram juntos no fit final; o painel_test so e fora da amostra para o LOF auxiliar do diagnostico.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| n_neighbors | 20 | LOF_N_NEIGHBORS | Escala local de densidade |
| contamination | 0.0352 | LOF_CONTAMINATION | Calibrado por elbow (valor inicial 0.0025) |
| novelty | True | LOF_NOVELTY | Inferencia em painel_score; False faz o fit falhar com ValueError |
| metric/p | minkowski / 2 | LOF_METRIC, LOF_P | Distância euclidiana |
| algorithm | 3 (brute) | LOF_ALGORITHM | Exato; ArgKmin do sklearn em lotes (d=27 > 15); codigo fora de {1,2,3} gera ValueError |
| n_jobs | N_JOBS (CONTABIL_N_JOBS, padrao 4) | LOF_N_JOBS | Limite de threads OpenMP/BLAS via threadpoolctl no fit e no score |
| leaf_size | 50 | LOF_LEAF_SIZE | So passado ao sklearn com algorithm auto/ball_tree; registrado no meta so quando o ajuste usou arvore de fato (`parameters.algorithm_effective` = kd_tree/ball_tree; auto com d > 15 vira brute) |
| block_search | True | LOF_BLOCK_SEARCH (constante local em _lof.py) | Busca exata por blocos de embedding no score (secao 9.9); False = score_samples do sklearn |
| training_rows_cap | 1000000 | LOF_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | LOF_SCORE_BATCH_SIZE | Controle de memoria (matriz do score montada uma vez e fatiada) |
| random_state | 67 | LOF_RANDOM_STATE (= RANDOM_SEED) | Reprodutibilidade do downsample |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | Ajusta o LOF auxiliar so no painel_train (um ajuste extra); False = diagnosticos None |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | Tamanho do painel_test usado no diagnostico |
| holdout_train_cap | 200000 | LOF_HOLDOUT_TRAIN_CAP | Maximo de linhas do painel_train no ajuste do LOF auxiliar (so diagnostico; amostra estratificada, seed LOF_RANDOM_STATE; <= 0 = sem cap) |
| holdout_test_sample | 250000 | LOF_HOLDOUT_TEST_SAMPLE | Maximo de linhas do painel_test pontuadas pelo auxiliar (so diagnostico; amostra estratificada, seed LOF_RANDOM_STATE; <= 0 = painel inteiro) |
| threshold_stability_alert | 0.10 | LOF_THRESHOLD_STABILITY_ALERT (config.py) | threshold_delta_rel = abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares (mont_mi_z incluso) + mont_mi + no_conta_5d + area_depto | Treino do LOF final (train+test); diagnostico fora da amostra (auxiliar so no painel_train, avaliado no painel_test) |
| painel_score.parquet | mesmas features + chaves de output | Inferencia |
| dict_account_ik.json / dict_unit_ik.json | category_to_vector | Embeddings IK |
| dict_iqr.json | avg/median por grupo/fallback | Contexto de referência |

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
| output/lof.parquet | Parquet snappy | Registros atipicos e degree |
| output/lof.csv | CSV BRL | Saída operacional |
| model_artifacts/lof.joblib | joblib lz4 | Modelo + feature_scaler (StandardScaler das 7 escalares; identidade em mont_mi_z) + scaled_feature_names + contamination + sha256 dos dicionarios IK + `recalibration` (graus de referencia para --recalibrate, secao 9.1.3) + metadados |
| model_artifacts/lof_meta.json | JSON | Parametros, contamination, feature_scaling (media/escala por feature), holdout_diagnostics, recalibration_schema_version/recalibration_rule, recalibrated_at/recalibration_history (apos --recalibrate) e rastreabilidade |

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
| atipico | int8 | Flag binaria | 1 = anomalo pelo threshold |
| atipico_degree | float32 | Grau de anomalia | Maior = mais anomalo |
| avg | float | Media de referência | Contextualizacao |
| median | float | Mediana de referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_lof
- **Campo de grau:** atipico_degree_lof
- **Direção:** maior valor de atipico_degree indica maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline de execução

Treino (`train_pipeline`, 8 etapas; nao le o painel_score nem grava saidas):

1. Carrega paineis train/test (painel_score e dict_iqr nao sao exigidos).
2. Valida colunas obrigatorias (mont_mi_z e mont_mi obrigatorios; erro em stderr + evento JSON no log).
3. Carrega dicionarios IK (com sha256 do arquivo lido).
4. Prepara treino (train+test) e aplica cap estratificado.
5. Diagnostico fora da amostra (LOF auxiliar em ate LOF_HOLDOUT_TRAIN_CAP linhas do painel_train, pontuando por `_predict_lof` uma amostra de ate LOF_HOLDOUT_TEST_SAMPLE linhas do painel_test); pulado com aviso se a amostra do painel_train tiver menos de n_neighbors + 1 linhas. O log da etapa inclui `train_rows_used=usadas/total` e `test_rows_scored=pontuadas/total`.
6. Ajusta o StandardScaler das 7 escalares nas linhas de ajuste (mont_mi_z forcado a identidade) e monta a matriz [escalares (mont_mi_z passthrough) | embedding conta | embedding area].
7. Treina o LOF final.
8. Persiste modelo/meta (nada derivado do painel_score; o meta nao lista o painel_score em `input_files`).

Score (`score_pipeline`, 6 etapas, 9.1.2): aplica score em lotes no painel_score com o threshold_degree do artefato e registra drift stats; filtra atipicos e enriquece com referências (dict_iqr; fallback final = media/mediana globais do treino, em mont_mi bruto); grava as saídas.

### 9.1.2 Modos de execucao e score-only

- `python src/models/_lof.py` (padrao): `train_pipeline()` e depois `score_pipeline()`; so o score exige o painel_score.
- `python src/models/_lof.py --train-only`: so treina e persiste o artefato; nao le o painel_score (pode nao existir) nem grava output/lof.*. Mutuamente exclusivo com `--score-only`; `--train-only` seguido de `--score-only` gera a mesma saida da execucao padrao.
- Execução do score: `python src/models/_lof.py --score-only`.
- Le SOMENTE painel_score, model_artifacts/lof.joblib, lof_meta.json, dict_iqr.json e os dicionarios IK; nao le painel_train/painel_test e nao recalcula threshold nem scaler (usa `payload["threshold_degree"]` e `payload["feature_scaler"]`).
- Exige artefato treinado com `score_only_schema_version >= 2` (payload com `feature_scaler`, `scaled_feature_names`, `embedding_dict_sha256`, `contamination`, `threshold_degree = -offset_`; meta com `global_avg`, `global_median`); artefato anterior gera `RuntimeError` pedindo retreino. sha256 atual de dict_account_ik.json ou dict_unit_ik.json diferente do gravado no treino gera `RuntimeError` pedindo retreino. Divergencia de `feature_names`, `embedding_sizes`, `scalar_features` ou do scaler gera `ValueError`. Erros de validacao vao para stderr e para o pipeline_log como evento JSON.
- LOF_CONTAMINATION do config diferente da contamination do artefato: aviso explicito (console + evento JSON) sugerindo `--recalibrate`; o threshold do artefato continua valendo ate a recalibracao. O drift log registra `contamination` = valor do artefato e `config_contamination` = valor do config.
- painel_score vazio: o scaler nao e chamado e a saida vazia sobrescreve output/lof.csv e output/lof.parquet (nunca fica output antigo).
- Nao altera nada em model_artifacts/; grava apenas output/lof.csv, output/lof.parquet, pipeline_log.jsonl (etapas `score-only k/6 - ...`) e drift_monitor.jsonl (`stage = "score_only"`).
- Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.
- Valores nao finitos em threshold/estatisticas globais/scaling/diagnostico fazem o treino falhar antes de persistir (meta gravado com `allow_nan=False`).

### 9.1.3 Recalibracao sem retreino (`--recalibrate`)

- `python src/models/_lof.py --recalibrate` (mutuamente exclusivo com `--train-only` e `--score-only`; `main(recalibrate=True)`): le SO model_artifacts/lof.joblib e lof_meta.json (nenhum painel, nao pontua, nao grava output/), aplica a LOF_CONTAMINATION atual do config e regrava payload e meta atomicamente (arquivo `.tmp` + `os.replace`).
- A contamination nao entra no ajuste do LOF (`negative_outlier_factor_` nao depende dela); so define `offset_ = np.percentile(negative_outlier_factor_, 100 * contamination)` (LocalOutlierFactor.fit do sklearn 1.7.2). O treino persiste `payload["recalibration"] = {schema_version: 1, degree_orientation: "maior = mais atipico", reference: {train_degree: -negative_outlier_factor_ do ajuste final, float32}, rule, holdout: {aux_train_degree: -negative_outlier_factor_ do auxiliar, test_degree: graus da amostra do painel_test} ou None}` e `recalibration_schema_version = 1` no payload e no meta. `_offset_from_reference` e a mesma funcao usada no `_fit_lof` (final e auxiliar) e no `--recalibrate`, no dtype float32 do sklearn: recalibrar com a contamination do treino reproduz `offset_`/`threshold_degree` bit a bit, e recalibrar com outra contamination e identico a treinar do zero com ela (threshold, `offset_`, bloco holdout e saida do score-only; tests/test_lof.py).
- Atualiza `model.offset_`, `model.contamination`, `payload["threshold_degree"] = -offset_` e `payload["contamination"]`; no meta, `threshold_degree`, `contamination`, `parameters.contamination`, o bloco `holdout_diagnostics` (recalculado dos graus do auxiliar por `_holdout_from_degrees`, a mesma funcao do treino; tamanhos, caps e seed mantidos), `recalibrated_at` e `recalibration_history` (lista de `{at, contamination_anterior, threshold_anterior, contamination_nova, threshold_novo}`).
- Contamination do config igual a do artefato: no-op com mensagem (nada regravado). Artefato sem `recalibration` (ou schema diferente): `RuntimeError` pedindo retreino. Evento JSON no pipeline_log (`recalibrate - ...`) e print curto. Depois de recalibrar, o `--score-only` nao avisa mais divergencia de contamination.
- Custo no treino: nenhum passo extra (os graus ja sao calculados pelo sklearn); o artefato cresce ~4 B por linha de ajuste (ate 1M) mais as amostras do diagnostico.

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Execução inicial com contamination padrão de 0,25% (0.0025) (`--train-only`).
2. Análise posterior por src/analyze_contamination.py.
3. Ajuste persistido por src/set_contamination.py com base no elbow.
4. `python src/models/_lof.py --recalibrate` (sem retreino) e depois `--score-only`.

### 9.2 Sinal e threshold

- atipico_degree = -score_samples(x).
- threshold_degree = -offset_.
- atipico = 1 quando atipico_degree > threshold_degree.

### 9.3 Features utilizadas (detalhamento)

| Feature | Tipo | Origem no painel | Transformacao no modelo | Fill value |
| --- | --- | --- | --- | --- |
| mont_mi_z | float | features.py (montante bruto padronizado pela regua do painel_train; train, test e score) | float32, clip FEATURE_ABS_CLIP; passthrough (identidade no StandardScaler) | 0.0 |
| tipo_doc_hot | int/float | features.py | float32, StandardScaler | 0.0 |
| sin_data | float | features.py | float32, StandardScaler | 0.0 |
| cos_data | float | features.py | float32, StandardScaler | 0.0 |
| dias_ultimo | float | features.py | float32, StandardScaler | -1.0 |
| e_primeiro | int/float | features.py | float32, StandardScaler | 0.0 |
| log1p_var_median_3m | float | features.py (NaN sem historico na janela) | float32, StandardScaler | 0.0 |
| no_conta_5d_emb_* | float[] | dict_account_ik.json | lookup vetorial por categoria (sem padronizacao) | vetor OOV |
| area_depto_emb_* | float[] | dict_unit_ik.json | lookup vetorial por categoria (sem padronizacao) | vetor AUTO/OOV |

Notas operacionais:

1. O LOF usa 7 escalares + embeddings de conta e area na matriz final.
2. O preenchimento (fill value) e aplicado antes da padronizacao; o StandardScaler e ajustado nas linhas de ajuste do modelo e aplicado no score. Os valores ficam em `scalar_fill_values` e `feature_scaling` do meta.

### 9.4 Uso do dicionario de embeddings IK

1. Dicionarios carregados:
    1. DICT_ACCOUNT_IK_PATH para no_conta_5d.
    2. DICT_UNIT_IK_PATH para area_depto.
2. Estrutura esperada: category_to_vector com vetores de dimensao fixa.
3. Tokens e fallback:
    1. OOV_TOKEN obrigatório.
    2. AUTO_TOKEN herdado de OOV_TOKEN quando ausente.
    3. categoria nao mapeada usa OOV_TOKEN.
    4. area_depto vazia/nula e normalizada para AUTO_TOKEN.
4. Validacoes:
    1. erro em dimensoes inconsistentes entre tokens.
    2. erro se category_to_vector estiver ausente.

### 9.9 Rodada 6: dicionarios IK do diagnostico, score deduplicado e por blocos, persistencia atomica

1. Diagnostico fora da amostra (contrato C1): o LOF auxiliar (ajustado so no painel_train) usa `dict_account_ik_train.json`/`dict_unit_ik_train.json` (`paths.DICT_ACCOUNT_IK_TRAIN_PATH`/`DICT_UNIT_IK_TRAIN_PATH`, gerados por train_embedding_ik.py so com o painel_train, mesma dimensao/parametros/semente): categorias que so aparecem no painel_test caem em OOV, como no score real. Meta: `holdout_diagnostics.holdout_ik_dicts = "train (ajustados so no painel_train)"` e `holdout_ik_dicts_sha256`. Ausente qualquer um dos dois arquivos: o auxiliar usa os dicionarios completos (train+test), com aviso no console/pipeline_log e `holdout_ik_dicts = "train+test (otimista)"` (os embeddings ja viram o periodo de teste). O modelo final, o threshold e o score continuam com os dicionarios completos; o `--recalibrate` preserva esses campos.
2. Score deduplicado: so as linhas distintas da matriz sao pontuadas (comparacao byte a byte; `models._neighbors_core.unique_rows`, equivalente a `np.unique(X, axis=0, return_inverse=True)` e ~6x mais rapido) e o resultado e expandido pelo inverso. O score de cada linha independe das demais, entao e bit a bit identico ao integral (testes de equivalencia). Ganho = 1 / fracao de linhas distintas (sintetico do auditor: 93% distintas, ~1,07x; medir na base real com scratchpad audit5/ik/diag_real.py).
3. Busca exata por blocos de embedding no score (`LOF_BLOCK_SEARCH = True`, constante local em _lof.py; False = `LocalOutlierFactor.score_samples`; `models._neighbors_core`): as colunas de embedding sao subconjunto das colunas, logo ||q - x|| >= ||emb(q) - emb(x)||. Por grupo de consultas com o mesmo par (conta, area): k-dist provisoria nos pares mais proximos em embedding (>= 256 linhas); so pares com ||emb||^2 <= k-dist^2 (+ margem de arredondamento proporcional as normas) podem conter vizinhos; as consultas sao ordenadas pelo prefixo necessario e pontuadas em sublotes pelo mesmo brute do sklearn (`ArgKmin`); consultas cujo prefixo cobre >= 50% do treino vao para o brute global. Grupos em threads (1 thread OpenMP por chamada; o limite LOF_N_JOBS vale). Variante segura: busca k+1 vizinhos; linhas com |d_(k+1) - d_k| <= 1e-4 d_k (quase-empate na fronteira) usam os vizinhos do brute global em modo `parallel_on_X` (o mesmo do score integral em lotes grandes, que resolve empates exatos pela ordem do treino). Nas demais linhas os k vizinhos sao os mesmos do brute; so a ordem de vizinhos empatados muda as medias em float32: diferenca <= 4 ulp float32 (~5e-7 relativo), nenhuma flag alterada (tests/test_neighbors_core.py e tests/test_lof.py). Em empates exatos o proprio brute do sklearn ja varia com o numero de threads e o tamanho do lote (medido: grau 1,1002 vs 1,1045 na mesma linha). So vale para modelo brute euclidiano (LOF_ALGORITHM = 3); com arvore o score_samples original e usado. Ganho medido no score (sintetico audit5/ik/gen.py, 4 CPUs compartilhadas): 100k x 30k 2,7x wall / 3,5x CPU; 200k treino x 100k consultas 7,9x wall / 8,4x CPU (2,9% dos pares avaliados); kNN com a mesma busca, 1M x 100k: 19x wall / 22x CPU. Nao aplicada no ajuste: o fit usa os indices dos vizinhos de cada linha de treino (lrd) e empates entre duplicatas mudariam `negative_outlier_factor_`/`offset_` (ganho potencial medido no kneighbors do treino, 100k linhas: 7,5x CPU).
4. Persistencia: `_persist_model` grava payload e meta em temporario + `os.replace`, meta por ultimo (`_atomic_write_artifacts`, a mesma funcao do `--recalibrate`): uma interrupcao nunca deixa artefato parcial nem meta novo com payload antigo.

## 10. Logging e drift

1. execution log em 8 etapas (treino) e 6 (score, `score-only k/6`), com avisos (`AVISO: ...`) e erros de validacao (`ERRO: ...`) como eventos JSON.
2. drift log emitido so pelo score (`stage = "score_only"`, inclusive na execucao padrao) com threshold_degree, `contamination` do artefato, `config_contamination`, score_rows, anomaly_rows, model_created_at e o bloco holdout_diagnostics do meta (enabled, skipped_reason, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_rel, threshold_stability_warning, n_test).
3. Meta: bloco `holdout_diagnostics = {enabled, method, holdout_months, skipped_reason, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, sampling, sampling_seed, train_rows_cap, test_sample_cap, train_rows_total, train_rows_used, test_rows_total, test_rows_scored, holdout_ik_dicts, holdout_ik_dicts_sha256}`. `n_test` = graus finitos na amostra pontuada; os campos de amostragem ficam None com o diagnostico desativado (no pulado, `test_rows_scored = 0`).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_lof.py | 62 | modos de execucao (padrao = treino e depois score; `train_only` treina sem painel_score e sem gravar saida nem contagens do score no meta; `train_only` + `score_only` identico ao padrao em runtime sintetico), mont_mi_z passthrough (identidade no scaler, roundtrip joblib; desvios moderados plantados entram no top-K so com passthrough), normalização vetorizada, embeddings (lookup vetorizado vs implementacao anterior; sha256), StandardScaler das 7 escalares (constante -> escala 1, embeddings intactos) e experimento "dias_ultimo nao domina" (montantes extremos plantados voltam ao topo), sign nulo para mont_mi NaN e conta nula, estratos com data invalida/conta nula, contrato mont_mi_z sem fallback, algoritmo e leaf_size, downsample (identico a implementacao anterior), score em lotes, threshold do artefato no score, painel vazio sem chamar o scaler, diagnostico fora da amostra (auxiliar so no painel_train, flag False sem ajuste extra, painel_train pequeno pulado com aviso, score identico com a flag; amostragem do diagnostico respeita os caps, e deterministica e registra tamanhos/seed no meta; LOF real: payload, threshold e score finais identicos com o diagnostico desligado, sem caps atingidos e com caps atingidos, e diagnostico sem caps atingidos igual ao calculo no painel inteiro), persistencia (schema 2, scaler, hashes, rejeicao de NaN), treino real + score-only em runtime sintetico (aviso e drift log de contamination, troca de dict IK -> RuntimeError, score vazio sobrescreve a saida), --recalibrate (mesma contamination reproduz offset_/threshold exatos e o bloco holdout; outra contamination == treino do zero em threshold, offset_, holdout e saida do score-only, sem aviso de contamination no score-only; nao le paineis; artefato sem `recalibration` -> RuntimeError; no-op com contamination igual), score_pipeline e despacho de main (inclusive `recalibrate` exclusivo); rodada 6: dicts IK so do painel_train no auxiliar (presentes -> usados e sha256 no meta; ausente qualquer um -> dicionarios completos com aviso), score deduplicado bit a bit identico e busca por blocos com as mesmas flags e <= 4 ulp, leaf_size no meta so com arvore efetiva (auto com d > 15 -> brute sem leaf_size), escrita atomica (falha no meta preserva o artefato anterior; payload substituido antes do meta) |
| tests/test_neighbors_core.py | 8 | deduplicacao (`unique_rows`) e busca exata por blocos: distancias do kNN bit a bit iguais ao brute (1 e 2 threads; caminhos provisorio, recorte e brute global), `decision_function` do pyod identico (largest/mean/median), LOF seguro com flags identicas e <= 4 ulp (empates exatos no aglomerado de duplicatas -> brute global), nao aplicavel a arvores/outras metricas |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
