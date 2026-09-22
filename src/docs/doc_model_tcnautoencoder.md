# doc_model_tcnautoencoder.md

Última versão em: 22/09/2026

## 1. Identificação

- **Arquivo:** src/models/_tcnautoencoder.py
- **Tipo:** Detector de anomalia por erro de reconstrução temporal (TCN Autoencoder)
- **Posicao no ensemble:** votante 5 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 25 h 25 min - medido no log/pipeline_log.jsonl da última execução completa, em 12-13/09/2026 (início da etapa 1/13 até fim da etapa 13/13), com 8 threads intra-op do torch e workers de DataLoader; 97% do tempo em 17 épocas de ~87 min cada (validação completa a cada época) e 37 min de SHAP. Máquina: AMD Ryzen 3 5400U (4 núcleos / 8 threads), 16 GB de RAM, sem CUDA. As alterações de 22/09 (threads = N_JOBS e inter-op 1, `train_num_workers = 0`, `patience = 3`, validação por época em subconjunto de 500 mil janelas) ainda não foram medidas em execução completa.

## 2. Objetivo

Detectar anomalias que dependem de padrão temporal por grupo (emp, no_conta_5d, area_depto), nao capturadas integralmente por modelos pontuais.

## 3. Fundamentação teórica

O modelo aplica convoluções temporais 1-D sobre janelas de tamanho fixo e reconstrói a sequência escalar. O erro médio da janela define o grau de anomalia do lançamento que a encerra (endpoint).

Observação importante: a rede **não é uma TCN causal** no sentido de Bai et al. (2018). Todas as convoluções usam padding simétrico (`(kernel_size - 1) // 2` de cada lado, dilatação 1 e 2 nos blocos residuais), logo cada passo da janela vê vizinhos passados e futuros dentro da própria janela. A "causalidade" existe apenas no nível da janela: ela contém exatamente os `sequence_length` lançamentos até o endpoint (inclusive), sem eventos posteriores a ele.

Arquitetura (kernel_size = 3): stem Conv1d 1x1 (input_dim -> 64) -> bloco residual (dilatação 1) -> Conv1d stride 3 -> bloco residual (dilatação 2) -> Conv1d stride 2 (64 -> bottleneck_channels) -> pooling adaptativo para `bottleneck_time` -> interpolação linear -> 2 blocos Conv1d+BN+ReLU+Dropout -> Conv1d 1x1 (64 -> 7). Com `sequence_length = 24` o encoder produz 24 -> 8 -> 4 passos temporais; `bottleneck_time = 5` é maior que 4, então o pooling adaptativo **expande** (não comprime) o eixo temporal do gargalo. O `__init__` valida as formas com um tensor dummy (sem consumir RNG) e rejeita `kernel_size` par.

Padronização das features: as 7 features escalares são padronizadas por feature com média e desvio padrão (ddof = 0; desvio 0 -> 1) calculados no painel de treino após fill/clip (`standardize_features = True`); os mesmos vetores são aplicados a teste, score e ao modo score-only e ficam persistidos no artefato (`feature_mean`, `feature_std`). Sem isso o MSE era dominado por `dias_ultimo` (dias brutos) e por extremos de montante. A feature de montante vem de `mont_mi_wz` (winsorizada) quando a coluna existe (train/test) e de `mont_mi_z` no painel de score; a coluna usada por painel é registrada em `scalar_source_columns` no meta.

No pipeline:

- recon_error_window = mean((x_recon_seq - x_scalar_seq)^2)
- threshold = quantil(1 - anomaly_significance_level) dos erros de reconstrução na validação **completa** (painel_test); a validação por época (early stopping e scheduler) usa um subconjunto fixo de `val_subset_windows` janelas sorteado uma vez com `random_state`
- atipico_degree = recon_error_window no endpoint da janela
- atipico = 1 quando atipico_degree > threshold

**Referências (ABNT):**

- BAI, S.; KOLTER, J. Z.; KOLTUN, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018. (referência para TCN; a implementação deste módulo usa padding simétrico, não causal)
- LUNDBERG, S. M.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.

### 3.1 Intuição e Modelo Matemático (Didático)

O TCN autoencoder aplica a logica de reconstrução do autoencoder em sequencias. Em vez de olhar um ponto isolado, ele aprende padroes temporais locais da janela.

Com uma sequência $X\in\mathbb{R}^{T\times p}$:

1. encoder temporal convolucional produz representacao latente $Z$;
2. decoder temporal reconstrui $\hat{X}$.

Perda media na janela:
$$
\mathcal{L}(X,\hat{X})=\frac{1}{Tp}\sum_{t=1}^{T}\sum_{j=1}^{p}(X_{t,j}-\hat{X}_{t,j})^2
$$
No pipeline, o erro da janela e atribuido ao endpoint (ultimo evento da janela), gerando:
$$
degree=\mathcal{L}(X,\hat{X}),\qquad atipico=\mathbb{1}[degree>T_h]
$$

Intuição: o modelo detecta "quebras de ritmo" temporal. Mesmo que cada ponto isolado pareca normal, a sequência como um todo pode ser inconsistente e gerar erro alto.

## 4. Adaptações para o contexto BNDES

1. Janela deslizante por grupo de negocio (emp, conta, area).
2. Exclusao de grupos com sequência insuficiente (< sequence_length).
3. Score por janela propagado apenas ao endpoint (linha final da janela).
4. SHAP temporal com peak timestep e peak contribution.
5. Persistência de embeddings dedicados do TCN para rastreabilidade.

## 5. Premissas adotadas

1. Dependencias temporais curtas (24 eventos) sao relevantes para o contexto.
2. Anomalia e atribuida ao endpoint da janela; a janela contem apenas os lancamentos ate o endpoint (sem eventos posteriores), mas dentro dela as convolucoes sao nao causais (padding simetrico).
3. contamination operacional inicial e refletido por significance de 0,5%.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| device | cpu | TCN_AUTOENCODER_CONFIG.device | sem CUDA na maquina alvo |
| random_state | 67 | TCN_AUTOENCODER_CONFIG.random_state (= RANDOM_SEED) | reprodutibilidade (seed do treino, do subconjunto de validacao e do background SHAP) |
| torch_num_threads | N_JOBS (default 4; CONTABIL_N_JOBS) | TCN_AUTOENCODER_CONFIG.torch_num_threads | threads intra-op; inter-op fixado em 1 |
| train_num_workers | 0 | TCN_AUTOENCODER_CONFIG.train_num_workers | matrizes mapeadas em memoria; workers so custam processos |
| standardize_features | True | TCN_AUTOENCODER_CONFIG.standardize_features | padronizacao por feature (media/desvio do treino) |
| score_batch_size | 32768 | TCN_AUTOENCODER_CONFIG.score_batch_size | lote de inferencia/SHAP |
| shap_sample | 200 | TCN_AUTOENCODER_CONFIG.shap_sample | janelas de treino no background SHAP (persistido no .pt) |
| sequence_length | 24 | TCN_AUTOENCODER_CONFIG.sequence_length | contexto temporal mínimo |
| bottleneck_channels | 12 | TCN_AUTOENCODER_CONFIG.bottleneck_channels | capacidade latente |
| bottleneck_time | 5 | TCN_AUTOENCODER_CONFIG.bottleneck_time | comprimento temporal do gargalo (com T=24 o encoder gera 4 passos; 5 expande por pooling adaptativo) |
| kernel_size | 3 | TCN_AUTOENCODER_CONFIG.kernel_size | contexto local; deve ser impar (padding simetrico derivado de k) |
| dropout | 0.10 | TCN_AUTOENCODER_CONFIG.dropout | regularizacao |
| batch_size | 3072 | TCN_AUTOENCODER_CONFIG.batch_size | throughput |
| epochs | 80 | TCN_AUTOENCODER_CONFIG.epochs | teto de treino |
| learning_rate | 7e-4 | TCN_AUTOENCODER_CONFIG.learning_rate | baseline TCN |
| scheduler_patience | 2 | TCN_AUTOENCODER_CONFIG.scheduler_patience | ajuste rápido |
| patience | 3 | TCN_AUTOENCODER_CONFIG.patience | early stopping (epocas sem melhora na validacao por epoca) |
| val_subset_windows | 500000 | TCN_AUTOENCODER_CONFIG.val_subset_windows | janelas de validacao por epoca (0 = validacao completa); o threshold usa sempre a validacao completa |
| gradient_clip | 1.0 | TCN_AUTOENCODER_CONFIG.gradient_clip | estabilidade |
| anomaly_significance_level | 0.005 | TCN_AUTOENCODER_CONFIG.anomaly_significance_level | calibração de threshold |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet | 7 escalares (montante de mont_mi_wz) + emp/no_conta_5d/area_depto + data_lancto + chaves base | treino, vocabularios, padronizacao, background SHAP |
| painel_test.parquet | mesmas colunas | validacao por epoca (subconjunto) e threshold (completa) |
| painel_score.parquet | mesmas colunas (montante de mont_mi_z) | inferencia temporal |
| dict_iqr.json | avg/median | enriquecimento de saída |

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
| output/tcnautoencoder.parquet | Parquet snappy | lancamentos atipicos com SHAP temporal |
| output/tcnautoencoder.csv | CSV BRL | saída operacional |
| model_artifacts/tcnautoencoder.pt | torch.save | `state_dict`, `feature_names`, `threshold`, `config`, dimensoes (`scalar_dim`, `embedding_dim`, `input_dim`, `output_dim`, `sequence_length`, `bottleneck_channels`, `bottleneck_time`), `score_only_schema_version` (2), `global_avg`, `global_median`, `reference_base_column`, `training_period`, `feature_mean`, `feature_std`, `standardize_features`, `scalar_source_columns`, `shap_background` (float32, (200, T, input_dim)) |
| model_artifacts/tcnautoencoder_meta.json | JSON (sem NaN/Infinity) | threshold, historico de treino (`train`, incluindo `val_subset_windows` e batches nao finitos), config, `runtime` (threads, workers, `encoder_time_steps`), estatisticas globais, periodo de treino, padronizacao, `shap_background_rows`, `shap_note` |
| model_artifacts/dict_account_tcnautoencoder.json | JSON | vocabulario (`category_to_index`) e embeddings de conta do TCN |
| model_artifacts/dict_unit_tcnautoencoder.json | JSON | vocabulario (`category_to_index`) e embeddings de area do TCN |
| model_artifacts/tcnautoencoder_preproc_cache.json | JSON | cache de pre-processamento (fingerprint dos paineis + sequence_length/FEATURE_ABS_CLIP/SCALAR_FEATURES/standardize_features, vocabularios, `feature_mean`/`feature_std`, `scalar_source_columns`, contagens) reutilizado ao retomar um checkpoint |
| model_artifacts/tcnautoencoder_{train,test,score}_windows.npz | NPZ | especificacao das janelas deslizantes (cache) |
| model_artifacts/tcnautoencoder_{train,test,score}_scalar_dense.npy, *_account_idx.npy, *_unit_idx.npy | NPY | matrizes escalares padronizadas e indices de embedding, mapeados em memoria durante treino/score (cache) |
| model_artifacts/tcnautoencoder_checkpoint.pt | torch.save | checkpoint por epoca (modelo, otimizador, scheduler, RNG); removido ao concluir o treino |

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
| atipico_degree | float32 | Erro de reconstrução temporal | maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |
| shap_peak_timestep | int32 | passo temporal mais influente | local da maior contribuição SHAP |
| shap_peak_contribution | float32 | contribuição maxima temporal | magnitude da explicacao |
| shap_mont_mi_z | float32 | contribuição SHAP | impacto da feature no erro |
| shap_tipo_doc_hot | float32 | contribuição SHAP | impacto da feature no erro |
| shap_sin_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_cos_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_dias_ultimo | float32 | contribuição SHAP | impacto da feature no erro |
| shap_e_primeiro | float32 | contribuição SHAP | impacto da feature no erro |
| shap_log1p_var_median_3m | float32 | contribuição SHAP | impacto da feature no erro |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_tcnautoencoder
- **Campo de grau:** atipico_degree_tcnautoencoder
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

Treino + score (`python src/models/_tcnautoencoder.py`), 13 etapas registradas no pipeline_log.jsonl:

1. Carrega os 3 paineis e o dict_iqr; decide a retomada de checkpoint (ver 9.4).
2. Valida colunas obrigatorias (identidade, chaves de grupo, 7 features escalares, montante base).
3. Prepara chaves de referencia (no_conta_1d, area_depto normalizada, mont_mi, sign).
4. Constroi vocabularios de conta e area a partir do treino (OOV = 0; AUTO para area vazia).
5. Monta matrizes escalares (padronizadas com media/desvio do treino) e indices em .npy.
6. Constroi janelas deslizantes por grupo (emp, no_conta_5d, area_depto) e conta grupos observados/excluidos.
7. Inicializa o modelo (verificacao de formas no `__init__`).
8. Treina com early stopping (`patience`), scheduler e checkpoint por epoca; validacao por epoca em subconjunto fixo.
9. Calibra o threshold na validacao completa.
10. Pontua as janelas de score e projeta o erro para os endpoints.
11. Enriquece com dict_iqr (avg/median; fallback global do treino).
12. Gera SHAP temporal (background de 200 janelas de treino).
13. Persiste dicionarios de embedding, `.pt`, meta e saidas.

Etapas 2-6 sao puladas quando ha checkpoint valido e cache de pre-processamento com o mesmo fingerprint.

### 9.2 Sinal e threshold

- atipico_degree = erro de reconstrução da janela endpoint
- atipico = 1 quando atipico_degree > threshold

### 9.3 Features utilizadas

- Escalares (padronizadas): mont_mi_wz (train/test) / mont_mi_z (score), tipo_doc_hot, sin_data, cos_data, dias_ultimo (fill -1), e_primeiro, log1p_var_median_3m; clip em +-FEATURE_ABS_CLIP antes da padronizacao.
- Embeddings: no_conta_5d e area_depto (dimensao EMBEDDING_DIM, aprendidos no treino).
- Estrutura temporal: janelas de comprimento sequence_length ordenadas por (emp, no_conta_5d, area_depto, data_lancto, id).

### 9.4 Retomada de checkpoint

Se `tcnautoencoder_checkpoint.pt` existir, o script pergunta se deve retomar. Sem TTY (por exemplo, subprocesso do `src/run_pipeline.py`, que roda com `stdin=DEVNULL`) ou com `CONTABIL_NONINTERACTIVE=1`, nao pergunta: usa `CONTABIL_TCN_RESUME` (`1` = retomar, padrao; `0` = ignorar o checkpoint e treinar do zero) e imprime a decisao. Se o checkpoint nao puder ser carregado, o modelo volta ao estado inicial (nunca continua com pesos parciais), otimizador e scheduler sao recriados e o treino recomeca do zero, com evento registrado no log.

### 9.5 Modo score-only

`python src/models/_tcnautoencoder.py --score-only` pontua apenas o painel_score com o artefato existente, sem treinar e sem alterar nada em `model_artifacts/` (so grava `output/tcnautoencoder.csv|parquet` e os logs):

1. Verifica `tcnautoencoder.pt`, `tcnautoencoder_meta.json`, `dict_iqr.json`, `painel_score.parquet` e os dois `dict_*_tcnautoencoder.json` (ausente -> `FileNotFoundError`).
2. Exige `score_only_schema_version >= 1` e `global_avg`, `global_median`, `threshold`, `feature_mean`, `feature_std` no meta e no payload; caso contrario `RuntimeError` pedindo retreino (artefatos anteriores a 22/09 nao tem a padronizacao persistida).
3. Reconstroi o modelo com as dimensoes do payload e os vocabularios de `category_to_index` dos dicionarios, `load_state_dict(strict=True)`, e valida `feature_names == SCALAR_FEATURES`, `scalar_dim` e tamanhos de embedding (divergencia -> `ValueError`).
4. Le somente o painel_score, aplica a mesma padronizacao (`feature_mean`/`feature_std`), grava as matrizes em um diretorio temporario (removido ao final), constroi as janelas e pontua com o `threshold` persistido (nunca recalcula).
5. SHAP com o `shap_background` persistido; se o artefato nao o tiver e `painel_train.parquet` existir, reconstroi o background do painel_train com a mesma padronizacao e amostragem (mesma seed); sem painel_train, pula o SHAP com aviso e grava as colunas `shap_*` vazias (NaN).
6. Drift log com `stage = "score_only"` e pipeline log com etapas `score-only k/8 - ...`; ao final imprime `Modo: score-only (artefato: ...; treinado em <created_at>)`.

O teste `tests/test_score_only_roundtrip.py -k tcnautoencoder` treina em paineis sinteticos e verifica que o score-only reproduz exatamente a saida do treino + score (incluindo `shap_*`) sem alterar os artefatos.

## 10. Logging e drift

- `log/pipeline_log.jsonl` recebe apenas linhas JSON (`log_execution_event`): 13 etapas do treino (ou 8 do score-only), um evento por epoca (train_loss, val_loss, lr, janelas de validacao, batches com loss nao finita descartados), retomada/falha de checkpoint. Banners, metricas por epoca, avisos e as mensagens finais ("CSV salvo" etc.) vao para stdout.
- A contagem de grupos excluidos por sequencia curta usa apenas grupos observados (chaves convertidas para str, `groupby(observed=True)`), nao o produto cartesiano das categorias.
- `log/drift_monitor.jsonl` com threshold_degree, score_windows, anomaly_windows, score_rows, anomaly_rows (stage `score` no treino, `score_only` no modo score-only).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_tcn_autoencoder.py | 40 | preparo de features e padronizacao, janelas (equivalencia com a implementacao anterior), contagem de grupos, threshold, stats globais, SHAP temporal, cache de pre-processamento, checkpoint (prompt interativo/nao interativo, retomada e recuperacao de checkpoint corrompido), subconjunto de validacao, formas do modelo por kernel_size, persistencia e modo score-only |
| tests/test_models_main_happy_paths.py (test_tcn_main_happy_path) | 1 | caminho feliz de `main()` com dependencias patchadas |
| tests/test_score_only_roundtrip.py (-k tcnautoencoder) | 2 | treino + score vs score-only em paineis sinteticos; falha sem `score_only_schema_version` |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
