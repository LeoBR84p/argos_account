# doc_model_autoencoder.md

Última versão em: 25/09/2026

## 1. Identificação

- **Arquivo:** src/models/_autoencoder.py
- **Tipo:** Detector de anomalia por erro de reconstrução (autoencoder denso)
- **Posicao no ensemble:** votante 4 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 61 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa ANTERIOR as otimizacoes de 22/09/2026 (inicio da etapa 1/13 ate fim da etapa 13/13; `train_num_workers=4` com DataLoader por processo; hoje o treino tem 11 etapas e o score 7) - AMD Ryzen 5 5400U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits. Recalcular apos a proxima execucao completa (treino agora fatia tensores residentes com `train_num_workers=0` e `torch_num_threads` threads).

## 2. Objetivo

Aprender padrão normal de comportamento contabil em features escalares + embeddings e detectar desvios por erro de reconstrução.

## 3. Fundamentação teórica

O autoencoder comprime e reconstrui apenas as features escalares, usando embeddings de conta e area como contexto de entrada. Valores com erro acima do quantil definido tornam-se anomalos.

No pipeline:

- x_raw: 7 features escalares; o montante e sempre `mont_mi_z` (ver 9.3), na entrada como sign(z)*log1p(|z|) (`amount_transform = "signed_log1p"`)
- x_scalar = (x_raw - feature_mean) / feature_std (padronizacao por feature; `mont_mi_z` fica fora: mean 0, std 1; ver 9.4)
- recon_error = mean((x_recon - x_scalar)^2), no espaco de entrada do modelo
- threshold = quantil(1 - anomaly_significance_level) no painel_test
- atipico_degree = recon_error
- atipico = 1 quando atipico_degree > threshold

**Referências (ABNT):**

- GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. Deep Learning. Cambridge: MIT Press, 2016.
- LUNDBERG, S. M.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.

### 3.1 Intuição e Modelo Matemático (Didático)

Um autoencoder aprende uma compressão do comportamento normal. Se uma observacao nao pode ser bem reconstruida a partir desse "resumo latente", ela tende a ser anomala.

Estrutura:

1. Encoder: $z = f_\theta(x)$ (comprime entrada).
2. Decoder: $\hat{x}=g_\phi(z)$ (reconstroi).

Função de perda (MSE nas features escalares de entrada: `mont_mi_z` em signed_log1p, demais padronizadas). No treino a entrada do encoder pode receber ruido aditivo (denoising), mas o alvo e sempre a entrada limpa $x$:
$$
\mathcal{L}(x,\hat{x})=\frac{1}{p}\sum_{j=1}^{p}(x_j-\hat{x}_j)^2,\qquad \hat{x}=g_\phi(f_\theta(\tilde{x})),\quad \tilde{x}=x+\epsilon
$$
com $\epsilon=0$ fora das linhas sorteadas para ruido (`noise_fraction_train`) e $\epsilon\sim N(0,\sigma^2)$, $\sigma=$ `noise_std`, nas demais.
No score:
$$
degree(x)=\mathcal{L}(x,\hat{x}),\qquad atipico(x)=\mathbb{1}[degree(x)>T]
$$

Intuição: dados frequentes no treino sao comprimidos/reconstruidos com erro baixo; padroes raros geram erro alto. Embeddings de conta/area fornecem contexto para a reconstrução.

## 4. Adaptações para o contexto BNDES

1. Entrada hibrida: 7 escalares (6 padronizadas com media/desvio do painel_train; `mont_mi_z` em sign(z)*log1p(|z|), sem padronizacao) + embeddings treinados de conta e area.
2. Reconstrução focada nas 7 features escalares (saída do decoder), no espaco de entrada do modelo.
3. Denoising parcial no treino: ruido aditivo na entrada de uma fracao das linhas, perda contra a entrada limpa.
4. Threshold calibrado em painel_test por significancia operacional.
5. Explicabilidade SHAP por feature escalar no conjunto atipico (ver limitacao em 8.2).
6. Conta ausente/vazia mapeada para o token OOV (indice 0 do embedding), nunca para a string "nan"; area ausente/vazia para AUTO. Os indices do vocabulario sao contiguos (1..n): o token OOV presente no painel (conta ausente) e retirado antes de numerar; antes ele abria um buraco e uma conta que ordenava depois de "OOV" (ex.: `P2101`) recebia indice == tamanho do vocabulario e estourava o embedding (`IndexError`, evidencia `vocab_gap.py`).
7. Embedding OOV treinado: a cada lote de treino ~1% das linhas tem a conta trocada pelo indice OOV e, em sorteio independente, ~1% tem a area trocada (`OOV_TRAIN_RATE`), para o vetor OOV representar "conta/area desconhecida" no score.

## 5. Premissas adotadas

1. Padrão normal e comprimivel em espaco latente pequeno.
2. contamination operacional inicial mapeado por significancia de 0,5% no threshold.
3. Embeddings OOV/AUTO garantem inferencia para categorias nao vistas. O vetor OOV e treinado pela troca aleatoria de ~1% dos indices de conta e de area por OOV em cada lote de treino (antes ele so recebia gradiente se o painel_train tivesse contas ausentes/vazias e ficava na inicializacao aleatoria; no experimento sintetico e4_ae o deslocamento L2 do vetor OOV passou de 0,0007 para 0,25, da ordem do das contas vistas, 0,30).

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| random_state | 67 | AUTOENCODER_CONFIG.random_state (= RANDOM_SEED) | reproducibilidade (embaralhamento, ruido, background SHAP e, com +1, sorteio OOV) |
| batch_size | 4096 | AUTOENCODER_CONFIG.batch_size | throughput |
| epochs | 100 | AUTOENCODER_CONFIG.epochs | teto de treino |
| learning_rate | 1e-3 | AUTOENCODER_CONFIG.learning_rate | baseline AdamW |
| weight_decay | 5e-4 | AUTOENCODER_CONFIG.weight_decay | regularizacao |
| layer_dims | [16, 8] | AUTOENCODER_CONFIG.layer_dims | capacidade controlada |
| bottleneck_dim | 6 | AUTOENCODER_CONFIG.bottleneck_dim | compressão |
| dropout_rate | 0.20 | AUTOENCODER_CONFIG.dropout_rate | robustez |
| anomaly_significance_level | 0.005 | AUTOENCODER_CONFIG.anomaly_significance_level | calibração de threshold |
| shap_sample | 200 | AUTOENCODER_CONFIG.shap_sample | explicabilidade |
| standardize_features | True | AUTOENCODER_CONFIG.standardize_features | padronizacao por feature (media/desvio do treino) |
| noise_std / noise_fraction_train | 0.05 / 0.1 | AUTOENCODER_CONFIG.noise_* | denoising: ruido aditivo em 10% das linhas |
| noise_resample_each_epoch | True | AUTOENCODER_CONFIG.noise_resample_each_epoch | True: ruido novo por lote; False: ruido fixo por amostra (gerado uma vez com seed) |
| train_num_workers | 0 | AUTOENCODER_CONFIG.train_num_workers | 0 = fatiamento de tensores residentes (sem DataLoader); >0 = DataLoader com workers |
| torch_num_threads | TORCH_NUM_THREADS | AUTOENCODER_CONFIG.torch_num_threads | threads intra-op do torch (interop fixado em 1) |
| scheduler_patience / early_stopping_patience | 3 / 6 | AUTOENCODER_CONFIG.* | ReduceLROnPlateau reduz o LR na 4a epoca seguida sem melhora; o early stopping para na 6a, logo ao menos 2 epocas treinam com o LR reduzido antes de parar (`early_stopping_patience >= scheduler_patience + 2`; teste `test_early_stopping_patience_leaves_epochs_with_reduced_lr`) |
| OOV_TRAIN_RATE | 0.01 | constante do modulo (src/models/_autoencoder.py) | fracao das linhas de cada lote de treino com conta e (independentemente) area trocadas por OOV |
| SHAP_NSAMPLES / SHAP_GRAD_BATCH_SAMPLES | 200 / 4096 | constantes do modulo | amostras de expected gradients por alvo (default do shap) e amostras por forward/backward no SHAP vetorizado (so desempenho; ver 9.6) |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares (montante de mont_mi_z) + mont_mi bruto + no_conta_5d + area_depto + chaves base | treino e calibração; fallback global de avg/median (mont_mi bruto do treino) |
| painel_score.parquet | mesmas + campos base | inferencia |
| dict_iqr.json | avg/median por grupo/fallback (sobre mont_mi bruto) | enriquecimento |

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
| output/autoencoder.parquet | Parquet snappy | lancamentos atipicos com degree + SHAP |
| output/autoencoder.csv | CSV BRL (`;`, data dd/mm/aaaa; mont_mi, atipico_degree, avg, median como 1.234,56; shap_* com virgula decimal e precisao completa) | saída operacional, mesmo formato dos demais modelos |
| model_artifacts/autoencoder.pt | torch.save | state_dict, feature_names, threshold, config, dims, feature_mean/feature_std, shap_background(+indices), global_avg/global_median, reference_base_column (`mont_mi`), amount_feature_column (`mont_mi_z`), amount_transform (`signed_log1p`), standardize_exempt_features (`["mont_mi_z"]`), score_only_schema_version (5); gravado de forma atomica (temporario + `os.replace`) |
| model_artifacts/autoencoder_meta.json | JSON | config, threshold, feature_mean/feature_std, global_avg/global_median, reference_base_column, amount_feature_column, amount_transform, standardize_exempt_features, training_period, oov_train_rate, shap_scope, histórico de treino (inclui batches nao finitos, `oov_train_rate` e `checkpoint_fingerprint`) e runtime; nunca contem NaN/Infinity; gravado de forma atomica |
| model_artifacts/autoencoder_checkpoint.pt | torch.save | checkpoint por epoca (`checkpoint_version` 3, `fingerprint`, modelo, otimizador, scheduler, RNG incluindo embaralhamento e gerador OOV); removido so depois de `_persist_model` concluir (uma falha no threshold/SHAP/persistencia deixa o checkpoint para retomar sem retreinar; retomar um checkpoint que ja atingiu o early stopping nao treina novas epocas) |
| model_artifacts/dict_account_autoencoder.json | JSON | embedding de no_conta_5d + OOV/AUTO (gravado de forma atomica) |
| model_artifacts/dict_unit_autoencoder.json | JSON | embedding de area_depto + OOV/AUTO (gravado de forma atomica) |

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
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Erro de reconstrução | maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |
| shap_mont_mi_z | float32 | contribuição SHAP | impacto da feature no erro |
| shap_tipo_doc_hot | float32 | contribuição SHAP | impacto da feature no erro |
| shap_sin_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_cos_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_dias_ultimo | float32 | contribuição SHAP | impacto da feature no erro |
| shap_e_primeiro | float32 | contribuição SHAP | impacto da feature no erro |
| shap_log1p_var_median_3m | float32 | contribuição SHAP | impacto da feature no erro |

Limitacao dos campos `shap_*`: cobrem apenas as 7 features escalares, no espaco de entrada do modelo (`mont_mi_z` em signed_log1p, demais no espaco padronizado `feature_mean`/`feature_std`); o background SHAP sai da mesma matriz de treino transformada; as contribuicoes dos embeddings de conta/area sao calculadas pelos expected gradients (9.6) mas omitidas da saida, logo os valores nao sao aditivos (a soma nao reconstroi `atipico_degree`). Registrado em `meta["shap_scope"]`. No modo score-only sem background disponivel (ver 9.5) as colunas ficam NaN.

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_autoencoder
- **Campo de grau:** atipico_degree_autoencoder
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

Treino (`train_pipeline`, 11 etapas; nao le o painel_score nem grava saidas):

1. Carrega painel_train/painel_test e valida schema (todas as colunas usadas sao obrigatorias); painel_score e dict_iqr nao sao exigidos.
2. Prepara chaves e normaliza categorias (vetorizado; NaN/vazio -> OOV para conta, AUTO para area).
3. Monta matriz escalar (fill + clip + signed_log1p em `mont_mi_z`), ajusta e aplica a padronizacao por feature (identidade em `mont_mi_z`), monta indices categóricos; libera painel_train/painel_test da memoria.
4. Treina autoencoder com early stopping (denoising com alvo limpo; troca OOV de ~1% dos indices por lote; tensores residentes quando `train_num_workers=0`; batches com perda nao finita sao contados e logados). Checkpoint: so e retomado se o `fingerprint` gravado nele (SHA-256 das matrizes/indices de treino e validacao, que derivam dos paineis com vocabulario e padronizacao, da config de treino sem os campos de execucao, das formas do modelo, de `CHECKPOINT_SCHEMA_VERSION`, de `SCORE_ONLY_SCHEMA_VERSION` e de `AMOUNT_TRANSFORM`) for igual ao da execucao corrente; checkpoint sem fingerprint ou de outra execucao e ignorado com aviso (stdout + evento JSON `aviso:`) e o treino comeca do zero; checkpoint compativel que falha ao carregar gera aviso estruturado e reinicia do zero.
5. Calibra threshold no painel_test.
6. Monta o background SHAP (amostra do treino) e persiste os artefatos (modelo, meta, dicts de embedding; background SHAP e scaler no .pt), cada um de forma atomica (arquivo temporario + `os.replace`); so entao remove o checkpoint. Nada derivado do painel_score entra no payload/meta (o meta nao lista o painel_score em `input_files`).

Score (`score_pipeline`, 7 etapas, 9.5): pontua painel_score (`torch.inference_mode`) com o threshold do artefato, gera mascaras atipicas, enriquece com dict_iqr, calcula SHAP com o background persistido e grava as saidas.

### 9.2 Sinal e threshold

- atipico_degree = recon_error
- atipico = 1 quando recon_error > threshold

### 9.3 Features utilizadas

- Escalares: mont_mi_z, tipo_doc_hot, sin_data, cos_data, dias_ultimo (fill -1), e_primeiro, log1p_var_median_3m (NaN, sem historico, -> 0).
- Montante (contrato de features): `mont_mi_z` e o valor **bruto** padronizado pela regua do painel_train (media/desvio do winsorizado), a mesma coluna nos tres paineis; nao ha fallback para `mont_mi_wz` (sem `mont_mi_z` ou sem `mont_mi` bruto, `KeyError` pedindo a regeneracao dos paineis). O modelo ve as caudas naturais no treino e o threshold (quantil do painel_test) fica na mesma escala do score. `sign` e o fallback global de avg/median vem do `mont_mi` bruto (mesma base do dict_iqr); montante nulo gera `sign` nulo.
- Transformacao do montante (`AMOUNT_TRANSFORM = "signed_log1p"`): na entrada `mont_mi_z` vira sign(z)*log1p(|z|) (apos fill/clip, em `_prepare_scalar_matrix`), identicamente em treino, validacao, score, score-only, background/explicacao SHAP e alvo do denoising. Motivo: `mont_mi_z` ja esta padronizado pela regua robusta do painel_train, mas a cauda contabil (|z| em milhares) inflaria o desvio bruto e dominaria o MSE; o log com sinal e monotono, preserva o sinal e comprime so a cauda (|z| = 5000 -> ~8,5), mantendo os desvios moderados (|z| ~ 4-6 -> ~1,6-1,9) visiveis. Treino com 5% das linhas em |z| de 1000 a 5000 termina com perda e pesos finitos (tests/test_autoencoder.py).
- Embeddings: no_conta_5d e area_depto (dimensao EMBEDDING_DIM, com OOV/AUTO; OOV treinado, ver secao 4).

### 9.4 Padronizacao por feature

Com `standardize_features=True`, apos fill/clip da matriz escalar do painel_train calcula-se, por feature, `feature_mean` (media) e `feature_std` (desvio com ddof=0; desvio zero ou nao finito vira 1). A transformacao `(x - feature_mean) / feature_std` e aplicada a train, test e score antes do encoder, de modo que o erro de reconstrucao (e o threshold) nao sejam dominados por features de maior escala (ex.: `dias_ultimo` em dias). Os vetores sao persistidos no `.pt` (float32) e no meta (listas) e reaplicados no modo score-only. Com `standardize_features=False` persiste-se media 0 e desvio 1 (identidade). A coluna `mont_mi_z` (ja em signed_log1p) fica sempre fora da padronizacao: `feature_mean = 0` e `feature_std = 1` nela (`standardize_exempt_features` no `.pt`/meta).

### 9.5 Modos de execucao e score-only

- `python src/models/_autoencoder.py` (padrao): `train_pipeline()` e depois `score_pipeline()`; so o score exige o painel_score.
- `python src/models/_autoencoder.py --train-only`: so treina e persiste o artefato; nao le o painel_score (pode nao existir) nem grava `output/autoencoder.*`.
- `--train-only` e `--score-only` sao mutuamente exclusivos; `--train-only` seguido de `--score-only` gera a mesma saida da execucao padrao (o score reinicia a semente, entao o SHAP tambem coincide).
- `--recalibrate`: no-op por paridade com os modelos com contamination (o limite e o quantil 1 - `anomaly_significance_level` do erro na validacao, nao contamination): imprime `Modo: recalibrate. Autoencoder nao usa contamination ...; nada a fazer.`, registra um evento JSON e sai com 0, sem ler paineis nem artefatos; exclusivo com `--train-only`/`--score-only`.

`python src/models/_autoencoder.py --score-only` pontua apenas o painel_score com o artefato treinado, sem treinar e sem alterar nada em `model_artifacts/` (grava apenas `output/autoencoder.csv|parquet` e os logs). Etapas (7, prefixo `score-only k/7` no pipeline_log; drift com `stage="score_only"`):

1. Verifica `autoencoder.pt`, `autoencoder_meta.json`, `dict_iqr.json`, `painel_score.parquet` e os dois `dict_*_autoencoder.json`; exige `score_only_schema_version >= 5` (a versao atual; 5 = vocabulario com indices contiguos, ver secao 4) no meta e no `.pt`, `amount_transform = "signed_log1p"` no meta e no `.pt` e `global_avg`, `global_median`, `threshold`, `feature_mean`, `feature_std` no meta (senao `RuntimeError` pedindo retreino; artefatos do esquema 3 padronizavam `mont_mi_z` bruto, os do esquema 2 foram treinados com `mont_mi_wz`); `feature_mean`/`feature_std` diferentes de 0/1 em `mont_mi_z` -> `ValueError` pedindo retreino. Reconstroi o modelo com `scalar_dim`/`config` do `.pt` e tamanhos de vocab dos embeddings do `state_dict`; vocabularios vem de `category_to_index` dos dict json; `load_state_dict(strict=True)`.
2. Le somente painel_score, valida colunas e prepara chaves.
3. Matriz escalar (mesma signed_log1p em `mont_mi_z`) + padronizacao com `feature_mean`/`feature_std` persistidos + indices; `feature_names` deve coincidir com `SCALAR_FEATURES`.
4. Erro de reconstrucao e `atipico = erro > threshold` (threshold do artefato; nunca recalculado).
5. Enriquecimento com dict_iqr e `global_avg`/`global_median` do meta.
6. SHAP (expected gradients vetorizados, 9.6) com o `shap_background` persistido no `.pt` (mesmo background e mesma seed do treino, logo mesmos valores). O esquema 3 sempre grava o background (a reconstrucao a partir do painel_train para artefatos antigos foi removida); sem background valido, o SHAP e pulado com aviso no log/print e colunas `shap_*` NaN.
7. Salva saidas e imprime `Modo: score-only (artefato: ...; treinado em ...)`.

### 9.6 SHAP vetorizado (expected gradients)

`_compute_shap_values_dense` usa `_expected_gradients`, o mesmo algoritmo do `shap.GradientExplainer` (PyTorch, uma saida, `local_smoothing = 0`) sem a biblioteca shap: para cada bloco de `score_batch_size` alvos (uma chamada `shap_values` no codigo anterior) sorteia `rseed = np.random.randint(0, 1e6)`, faz `np.random.seed(rseed)` e, para cada alvo e cada uma das 200 amostras, `rind = np.random.choice(n_bg)` e `t = np.random.uniform()` (a mesma sequencia de numeros aleatorios do shap); a amostra e `t*x + (1-t)*bg[rind]` em float32 e phi = media(grad * (x - bg[rind])) em float64. A diferenca e so de execucao: os gradientes saem em lotes de ate 4096 amostras (`SHAP_GRAD_BATCH_SAMPLES`), em vez de 50 amostras de um alvo por vez com copias por amostra em Python.

- Equivalencia: identico bit a bit ao shap 0.52 nas medicoes (1 e 4 threads) e mesmo estado final do RNG global do numpy; tolerancia documentada e testada: diferenca <= 1e-6 relativa ao max|phi| (lotes de tamanho diferente podem mudar o arredondamento do BLAS; o auditor mediu <= 3e-7 com a versao sem o arredondamento de `1 - t` em float32). Teste `test_expected_gradients_matches_shap_gradient_explainer` (shap real) e `test_expected_gradients_is_batch_invariant`.
- Ganho medido (`audit5/ae/shap_vec_after.py`, 600 alvos, background 200, 1 thread, maquina compartilhada): 10,30 -> 1,00 ms/alvo (10,3x), resultado identico bit a bit e mesmo estado final do RNG.
- O modulo nao importa mais o shap.

## 10. Logging e drift

- execution log em 11 etapas no treino (inclui treino por epoca com contagem de batches nao finitos, e background SHAP) e 7 etapas no score (`score-only k/7`, tambem na execucao padrao); avisos (checkpoint obsoleto ignorado, checkpoint invalido, SHAP pulado) sao gravados como eventos JSON com `resultado` iniciado por `aviso:` (nunca linhas cruas).
- drift log emitido so pelo score, com threshold_degree, score_rows, anomaly_rows, artifact_created_at e percentis de degree (`stage="score_only"`, inclusive na execucao padrao); o treino nao gera evento de drift.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_autoencoder.py | 61 | modos de execucao (padrao = treino e depois score; `--recalibrate` no-op sem ler entradas e exclusivo com os demais modos; `train_only` treina sem painel_score e sem gravar saida nem referencia ao score no meta; `train_only` + `score_only` identico ao padrao em runtime sintetico, com SHAP deterministico), preparo de features (incl. equivalencia das versoes vetorizadas com as antigas; montante so de mont_mi_z, em signed_log1p e fora da padronizacao; treino com abs(z) em milhares com perda/pesos finitos; score-only aplica a mesma transformacao e recusa artefato sem `amount_transform`, do esquema 3 ou com `mont_mi_z` padronizado; sign do mont_mi bruto e nulo para montante nulo), vocabulario e OOV/AUTO, embedding OOV treinado (troca de ~1% dos indices; sem ela o vetor OOV nao muda), padronizacao por feature, ruido fixo e alvo limpo do denoising, contagem de batches nao finitos e aviso de checkpoint, fingerprint do checkpoint (retomada com fingerprint igual; checkpoint obsoleto ignorado), threads torch, threshold, warm_start, erros de reconstrução, CSV BRL, persistencia (chaves score-only, rejeicao de valores nao finitos) e modo score-only (dispatch, validacao de schema/scaler, reconstrucao do modelo, SHAP pulado sem background); rodada 6: vocabulario com indices contiguos com a conta OOV no painel, checkpoint mantido ate `_persist_model` concluir (falha na persistencia -> retomada sem novas epocas) e removido depois, retomada apos early stopping sem novas epocas, escrita atomica de JSON/.pt, SHAP vetorizado vs `shap.GradientExplainer` real (<= 1e-6 relativo, mesmo estado do RNG) e paciencia do early stopping >= scheduler_patience + 2 |
| tests/test_models_main_happy_paths.py (test_autoencoder_main_happy_path) | 1 | caminho feliz de train_pipeline com dependencias mockadas |
| tests/test_score_only_roundtrip.py (-k autoencoder) | 2 | treino + score-only por subprocess em runtime root sintetico: saida identica (incl. shap_*), artefatos inalterados, falha sem score_only_schema_version |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
