# doc_model_lof.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_lof.py
- **Tipo:** Detector de anomalia por densidade local relativa (LOF)
- **Posicao no ensemble:** votante 4 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 35 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/9 ate fim da etapa 9/9, antes do diagnostico fora da amostra e da separacao treino/score; hoje o treino tem 8 etapas e o score 6), medido ainda com algorithm=ball_tree (antes da migracao para brute e do lookup vetorizado de embeddings; nao remedido) - AMD Ryzen 5 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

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
2. Padronizacao: StandardScaler nas 7 features escalares, ajustado nas linhas de ajuste do modelo (train+test apos o cap; coluna constante fica com escala 1) e persistido no artefato (`feature_scaler`, `scaled_feature_names`); o score-only aplica o mesmo scaler. Substitui o RobustScaler que so padronizava log1p_var_median_3m: sem padronizar as escalares, a distancia era dominada por dias_ultimo (em dias). Embeddings IK nao sao padronizados. Excecao: `mont_mi_z` fica FORA da reescala (passthrough): ja chega padronizado pela regua robusta do painel_train (media/desvio do winsorizado, src/features.py), e o desvio bruto dele, inflado pela cauda contabil (|z| em milhares), comprimiria os desvios moderados do montante. Apos o `fit`, a coluna de `mont_mi_z` do scaler e forcada a identidade (`mean_ = 0`, `scale_ = 1`, `var_ = 1`), inclusive no scaler proprio do auxiliar do holdout; o contrato do payload (scaler com as 7 colunas em `scaled_feature_names`) nao muda, entao analyze_contamination aplica o mesmo transform e reproduz os graus do modulo. O meta registra `feature_scaling.passthrough_features = ["mont_mi_z"]` e `passthrough_note`. Evidencia (mesmo painel sintetico do kNN, 5 seeds; 50 plantados com |z| ~ U(4, 6), cauda de 0,5% com |z| em [200, 5000]): antes 1,6 dos 50 plantados no top-K (K = 352; 1,8 acima do threshold), depois 50 no top-K e acima do threshold. Efeito colateral: por ser uma razao de densidades locais, o LOF passa a ver a cauda extrema do treino como vizinhanca propria e sinaliza menos extremos da cauda do score (38,8 -> 31,2 de ~49 acima do threshold; 38,8 -> 29,8 no top-K).
3. Embeddings IK de conta/area combinados as features escalares; o sha256 de dict_account_ik.json e dict_unit_ik.json e gravado no artefato e conferido no score-only.
4. Cap de treino com amostragem estratificada por período e no_conta_1d (data invalida -> estrato "unknown", conta nula -> "?").
5. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): LOF auxiliar com os mesmos parametros, cap, padronizacao e preparo, ajustado SO no painel_train (painel_test = ultimos TEST_HOLDOUT_MONTHS meses). threshold_train_only = -offset_ do auxiliar; threshold_test_calibrated = quantil 1-contamination dos graus do painel_test pelo auxiliar; anomaly_rate_test = fracao do painel_test com grau > threshold_train_only; delta relativo e alerta de estabilidade (limite LOF_THRESHOLD_STABILITY_ALERT = 0.10 em config.py). painel_train com menos de n_neighbors + 1 linhas: diagnostico pulado com aviso (`skipped_reason`), sem abortar o treino. O auxiliar e descartado; o modelo final (train+test) e a decisao nao dependem dele.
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
| leaf_size | 50 | LOF_LEAF_SIZE | So passado ao sklearn (e registrado no meta) com algorithm auto/ball_tree; ignorado com brute |
| training_rows_cap | 1000000 | LOF_TRAINING_ROWS_CAP | Controle de custo |
| score_batch_size | 250000 | LOF_SCORE_BATCH_SIZE | Controle de memoria (matriz do score montada uma vez e fatiada) |
| random_state | 67 | LOF_RANDOM_STATE (= RANDOM_SEED) | Reprodutibilidade do downsample |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | Ajusta o LOF auxiliar so no painel_train (um ajuste extra); False = diagnosticos None |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | Tamanho do painel_test usado no diagnostico |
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
| model_artifacts/lof.joblib | joblib lz4 | Modelo + feature_scaler (StandardScaler das 7 escalares; identidade em mont_mi_z) + scaled_feature_names + contamination + sha256 dos dicionarios IK + metadados |
| model_artifacts/lof_meta.json | JSON | Parametros, feature_scaling (media/escala por feature), holdout_diagnostics e rastreabilidade |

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
5. Diagnostico fora da amostra (LOF auxiliar so no painel_train, pontuando o painel_test por `_predict_lof`); pulado com aviso se o painel_train tiver menos de n_neighbors + 1 linhas.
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
- LOF_CONTAMINATION do config diferente da contamination do artefato: aviso explicito (console + evento JSON); o threshold do artefato continua valendo (mudar contamination exige retreino). O drift log registra `contamination` = valor do artefato e `config_contamination` = valor do config.
- painel_score vazio: o scaler nao e chamado e a saida vazia sobrescreve output/lof.csv e output/lof.parquet (nunca fica output antigo).
- Nao altera nada em model_artifacts/; grava apenas output/lof.csv, output/lof.parquet, pipeline_log.jsonl (etapas `score-only k/6 - ...`) e drift_monitor.jsonl (`stage = "score_only"`).
- Prints finais: CSV/Parquet salvos, total de atipicos e `Modo: score-only (artefato: ...; treinado em <created_at>)`.
- Valores nao finitos em threshold/estatisticas globais/scaling/diagnostico fazem o treino falhar antes de persistir (meta gravado com `allow_nan=False`).

### 9.1.1 Fluxo de calibração de contamination na rodada

1. Execução inicial com contamination padrão de 0,25% (0.0025).
2. Análise posterior por src/analyze_contamination.py.
3. Ajuste persistido por src/set_contamination.py com base no elbow.
4. Reexecucao de src/models/_lof.py com contamination atualizado.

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

## 10. Logging e drift

1. execution log em 8 etapas (treino) e 6 (score, `score-only k/6`), com avisos (`AVISO: ...`) e erros de validacao (`ERRO: ...`) como eventos JSON.
2. drift log emitido so pelo score (`stage = "score_only"`, inclusive na execucao padrao) com threshold_degree, `contamination` do artefato, `config_contamination`, score_rows, anomaly_rows, model_created_at e o bloco holdout_diagnostics do meta (enabled, skipped_reason, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, threshold_delta_rel, threshold_stability_warning, n_test).
3. Meta: bloco `holdout_diagnostics = {enabled, method, holdout_months, skipped_reason, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test}`.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_lof.py | 47 | modos de execucao (padrao = treino e depois score; `train_only` treina sem painel_score e sem gravar saida nem contagens do score no meta; `train_only` + `score_only` identico ao padrao em runtime sintetico), mont_mi_z passthrough (identidade no scaler, roundtrip joblib, analyze_contamination aplica o mesmo transform; desvios moderados plantados entram no top-K so com passthrough), normalização vetorizada, embeddings (lookup vetorizado vs implementacao anterior; sha256), StandardScaler das 7 escalares (constante -> escala 1, embeddings intactos) e experimento "dias_ultimo nao domina" (montantes extremos plantados voltam ao topo), sign nulo para mont_mi NaN e conta nula, estratos com data invalida/conta nula, contrato mont_mi_z sem fallback, algoritmo e leaf_size, downsample (identico a implementacao anterior), score em lotes, threshold do artefato no score, painel vazio sem chamar o scaler, diagnostico fora da amostra (auxiliar so no painel_train, flag False sem ajuste extra, painel_train pequeno pulado com aviso, score identico com a flag), persistencia (schema 2, scaler, hashes, rejeicao de NaN), treino real + score-only em runtime sintetico (aviso e drift log de contamination, troca de dict IK -> RuntimeError, score vazio sobrescreve a saida), score_pipeline e despacho de main |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
