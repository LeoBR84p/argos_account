# doc_model_tcnautoencoder.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_tcnautoencoder.py
- **Tipo:** Detector de anomalia por erro de reconstrução temporal (TCN Autoencoder)
- **Posicao no ensemble:** votante 5 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 25 h 25 min - medido no log/pipeline_log.jsonl da última execução completa, em 12-13/09/2026 (início da etapa 1/13 até fim da etapa 13/13, antes da separação treino/score; hoje o treino tem 11 etapas e o score 8), com 8 threads intra-op do torch e workers de DataLoader; 97% do tempo em 17 épocas de ~87 min cada (validação completa a cada época) e 37 min de SHAP. Máquina: AMD Ryzen 3 5400U (4 núcleos / 8 threads), 16 GB de RAM, sem CUDA. As alterações de 22/09 (threads = N_JOBS e inter-op 1, `train_num_workers = 0`, `patience = 3`, validação por época em subconjunto de 500 mil janelas) ainda não foram medidas em execução completa. Medição parcial posterior na base real (2 threads): ~2 h por época com todas as ~17 M janelas de treino e val_loss ainda caindo 5-10% por época na época 11 (early stopping não disparava); por isso `epochs = 20` e cada época passou a treinar em uma amostra de `train_windows_per_epoch = 2_000_000` janelas (ver seção 3).

## 2. Objetivo

Detectar anomalias que dependem de padrão temporal por grupo (emp, no_conta_5d, area_depto), nao capturadas integralmente por modelos pontuais.

## 3. Fundamentação teórica

O modelo aplica convoluções temporais 1-D sobre janelas de tamanho fixo e reconstrói a sequência escalar. O grau de anomalia de cada lançamento é o erro de reconstrução do **seu próprio passo de tempo** (média sobre as 7 features de entrada: `mont_mi_z` em signed_log1p, demais padronizadas), e não o erro médio da janela: com a regra antiga (erro médio da janela atribuído ao endpoint) um lançamento extremo elevava o grau das `sequence_length - 1` linhas seguintes cujas janelas o continham, e o próprio extremo, quando estava entre as primeiras 23 linhas do grupo, nem era pontuado.

Observação importante: a rede **não é uma TCN causal** no sentido de Bai et al. (2018). Todas as convoluções usam padding simétrico (`(kernel_size - 1) // 2` de cada lado, dilatação 1 e 2 nos blocos residuais), logo cada passo da janela vê vizinhos passados e futuros dentro da própria janela. A "causalidade" existe apenas no nível da janela: ela contém exatamente os `sequence_length` lançamentos até o endpoint (inclusive), sem eventos posteriores a ele.

Arquitetura (kernel_size = 3): stem Conv1d 1x1 (input_dim -> 64) -> bloco residual (dilatação 1) -> Conv1d stride 3 -> bloco residual (dilatação 2) -> Conv1d stride 2 (64 -> bottleneck_channels) -> pooling adaptativo para `bottleneck_time` -> interpolação linear -> 2 blocos Conv1d+BN+ReLU+Dropout -> Conv1d 1x1 (64 -> 7). Com `sequence_length = 24` o encoder produz 24 -> 8 -> 4 passos temporais; `bottleneck_time = 5` é maior que 4, então o pooling adaptativo **expande** (não comprime) o eixo temporal do gargalo. O default foi mantido (mudança pendente de decisão), mas o treino agora imprime um aviso, registra-o na etapa 7 do pipeline_log e grava o texto em `bottleneck_time_warning` no meta. O `__init__` valida as formas com um tensor dummy (sem consumir RNG) e rejeita `kernel_size` par.

Padronização das features: as 7 features escalares são padronizadas por feature com média e desvio padrão (ddof = 0; desvio 0 -> 1) calculados no painel de treino após fill/clip (`standardize_features = True`); os mesmos vetores são aplicados a teste, score e ao modo score-only e ficam persistidos no artefato (`feature_mean`, `feature_std`). Sem isso o MSE era dominado por `dias_ultimo` (dias brutos) e por extremos de montante. Exceção: `mont_mi_z` fica fora da padronização (`feature_mean = 0`, `feature_std = 1` nessa coluna; `standardize_exempt_features` no artefato), porque já vem padronizado pela régua robusta do painel_train e entra transformado (ver abaixo).

Montante (contrato de features): a feature de montante é sempre `mont_mi_z` nos três painéis, isto é, o valor **bruto** padronizado pela régua do painel_train (média/desvio do valor winsorizado). Não há fallback para `mont_mi_wz`: sem `mont_mi_z` (ou sem `mont_mi` bruto) o treino e o score-only falham com `KeyError` pedindo a regeneração dos painéis. Consequências: o modelo vê as caudas naturais já no treino, e o threshold (quantil da validação) fica calibrado na mesma escala do score. `sign` e o fallback global de `avg`/`median` vêm do `mont_mi` bruto, a mesma base do `dict_iqr`; montante nulo gera `sign` nulo (sem referência de sinal no enriquecimento), e conta nula vira o token OOV (nunca "None").

Transformação do montante (`AMOUNT_TRANSFORM = "signed_log1p"`): na entrada `mont_mi_z` vira sign(z)*log1p(|z|) (após fill/clip, em `_prepare_scalar_matrix`), identicamente em treino, validação, score, score-only, background/explicação SHAP e alvo do denoising. A cauda contábil (|z| em milhares) inflaria o desvio bruto e dominaria o MSE; o log com sinal é monótono, preserva o sinal e comprime só a cauda (|z| = 5000 -> ~8,5), mantendo visíveis os desvios moderados (|z| ~ 4-6 -> ~1,6-1,9). Treino com 5% das linhas em |z| de 1000 a 5000 termina com perda e pesos finitos (tests/test_tcn_autoencoder.py). `amount_transform` é gravado no payload e no meta e validado no score-only.

No pipeline (T = `sequence_length`):

- erro por passo: e[t] = média sobre as 7 features de (x_recon[t] - x[t])^2
- linha na posição >= T - 1 do seu grupo: atipico_degree = e[T - 1] da janela em que ela é o último passo
- primeiras T - 1 linhas do grupo: atipico_degree = e[p] da **primeira** janela do grupo, na posição p da linha
- grupos com menos de T linhas: não pontuados; linhas e grupos excluídos são contados, impressos e registrados (etapas 6 e 10 do pipeline_log e drift log)
- treino por época: amostra aleatória sem reposição de min(`train_windows_per_epoch`, total) janelas de treino (`<= 0` = todas), sorteada com semente `random_state + época` (época 1-based) por um sampler sobre o dataset existente (só índices, sem cópia das janelas); a amostra muda entre épocas, é determinística por época e é refeita igual ao retomar um checkpoint; a troca OOV por lote continua igual
- threshold = quantil(1 - anomaly_significance_level) do erro por linha (mesma definição) na validação **completa** (painel_test); a validação por época (early stopping e scheduler) continua usando o MSE da janela em um subconjunto fixo de `val_subset_windows` janelas sorteado uma vez com `random_state`
- atipico = 1 quando atipico_degree > threshold

**Referências (ABNT):**

- BAI, S.; KOLTER, J. Z.; KOLTUN, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018. (referência para TCN; a implementação deste módulo usa padding simétrico, não causal)
- LUNDBERG, S. M.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.

### 3.1 Intuição e Modelo Matemático (Didático)

O TCN autoencoder aplica a logica de reconstrução do autoencoder em sequencias. Em vez de olhar um ponto isolado, ele aprende padroes temporais locais da janela.

Com uma sequência $X\in\mathbb{R}^{T\times p}$:

1. encoder temporal convolucional produz representacao latente $Z$;
2. decoder temporal reconstrui $\hat{X}$.

Perda de treino (media na janela):
$$
\mathcal{L}(X,\hat{X})=\frac{1}{Tp}\sum_{t=1}^{T}\sum_{j=1}^{p}(X_{t,j}-\hat{X}_{t,j})^2
$$
Grau de cada lançamento: erro do seu passo $t^*$ na sua janela de pontuação (a janela em que ele é o último passo, $t^*=T$; para as $T-1$ primeiras linhas do grupo, a primeira janela do grupo, com $t^*$ igual à posição da linha):
$$
degree=\frac{1}{p}\sum_{j=1}^{p}(X_{t^*,j}-\hat{X}_{t^*,j})^2,\qquad atipico=\mathbb{1}[degree>T_h]
$$

Intuição: o modelo detecta "quebras de ritmo" temporal. A reconstrução de cada passo usa o contexto da janela (vizinhos passados e futuros dentro dela), então um lançamento incoerente com o seu contexto tem erro alto no seu passo, e o grau recai sobre ele e não sobre os vizinhos.

## 4. Adaptações para o contexto BNDES

1. Janela deslizante por grupo de negocio (emp, conta, area).
2. Exclusao de grupos com sequência insuficiente (< sequence_length), com contagem de linhas e grupos não pontuados no log.
3. Score por linha: erro de reconstrução do passo da própria linha (todas as linhas de grupos com pelo menos sequence_length lançamentos são pontuadas).
4. SHAP temporal com peak timestep e peak contribution, explicando o erro do passo da linha.
5. Persistência de embeddings dedicados do TCN para rastreabilidade; o embedding OOV é treinado (ver 9.3).

## 5. Premissas adotadas

1. Dependencias temporais curtas (24 eventos) sao relevantes para o contexto.
2. A anomalia e atribuida a linha pelo erro do seu passo; a janela de pontuacao de uma linha na posicao >= T - 1 contem apenas lancamentos ate ela (sem eventos posteriores), mas dentro da janela as convolucoes sao nao causais (padding simetrico); para as T - 1 primeiras linhas do grupo a primeira janela inclui lancamentos posteriores a elas.
3. contamination operacional inicial e refletido por significance de 0,5%.
4. Limitacao conhecida do erro por passo: como o gargalo comprime a janela em poucos passos (`bottleneck_time`) e as convolucoes sao nao causais, a reconstrucao de um extremo "vaza" para os vizinhos imediatos. No experimento sintetico de 23/09/2026 (mont_mi_z = 300 injetado na posicao 40 de um grupo de 101 linhas do painel_score) o extremo teve o maior grau do grupo (444, threshold 25,4) e as 2 linhas seguintes tambem passaram do threshold (54 e 35); com o codigo anterior (erro medio da janela no endpoint e treino em `mont_mi_wz`) eram sinalizadas o extremo e as 23 linhas seguintes (24 linhas do grupo) e 294 das 2000 linhas do score, contra 19 agora.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| device | cpu | TCN_AUTOENCODER_CONFIG.device | sem CUDA na maquina alvo |
| random_state | 67 | TCN_AUTOENCODER_CONFIG.random_state (= RANDOM_SEED) | reprodutibilidade (seed do treino, do subconjunto de validacao, do background SHAP e, com +1, do sorteio OOV) |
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
| epochs | 20 | TCN_AUTOENCODER_CONFIG.epochs | teto de treino |
| train_windows_per_epoch | 2000000 | TCN_AUTOENCODER_CONFIG.train_windows_per_epoch | janelas de treino sorteadas por epoca (sem reposicao, semente random_state + epoca); <= 0 = todas; entra no fingerprint do checkpoint |
| learning_rate | 7e-4 | TCN_AUTOENCODER_CONFIG.learning_rate | baseline TCN |
| scheduler_patience | 2 | TCN_AUTOENCODER_CONFIG.scheduler_patience | ajuste rápido |
| patience | 3 | TCN_AUTOENCODER_CONFIG.patience | early stopping (epocas sem melhora na validacao por epoca) |
| val_subset_windows | 500000 | TCN_AUTOENCODER_CONFIG.val_subset_windows | janelas de validacao por epoca (0 = validacao completa); o threshold usa sempre a validacao completa |
| gradient_clip | 1.0 | TCN_AUTOENCODER_CONFIG.gradient_clip | estabilidade |
| anomaly_significance_level | 0.005 | TCN_AUTOENCODER_CONFIG.anomaly_significance_level | calibração de threshold |
| OOV_TRAIN_RATE | 0.01 | constante do modulo (src/models/_tcnautoencoder.py) | fracao das janelas de cada lote de treino com conta e (independentemente) area trocadas por OOV |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet | 7 escalares (montante de mont_mi_z) + mont_mi bruto + emp/no_conta_5d/area_depto + data_lancto + chaves base | treino, vocabularios, padronizacao, background SHAP, fallback global de avg/median |
| painel_test.parquet | mesmas colunas | validacao por epoca (subconjunto) e threshold (completa, erro por linha) |
| painel_score.parquet | mesmas colunas | inferencia temporal |
| dict_iqr.json | avg/median (sobre mont_mi bruto) | enriquecimento de saída |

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
| output/tcnautoencoder.csv | CSV BRL (`;`, data dd/mm/aaaa; mont_mi, atipico_degree, avg, median como 1.234,56; shap_* com virgula decimal e precisao completa) | saída operacional, mesmo formato dos demais modelos |
| model_artifacts/tcnautoencoder.pt | torch.save | `state_dict`, `feature_names`, `threshold`, `config`, dimensoes (`scalar_dim`, `embedding_dim`, `input_dim`, `output_dim`, `sequence_length`, `bottleneck_channels`, `bottleneck_time`), `score_only_schema_version` (4), `global_avg`, `global_median`, `reference_base_column` (`mont_mi`), `amount_feature_column` (`mont_mi_z`), `amount_transform` (`signed_log1p`), `standardize_exempt_features` (`["mont_mi_z"]`), `training_period`, `feature_mean`, `feature_std`, `standardize_features`, `shap_background` (float32, (200, T, input_dim)) |
| model_artifacts/tcnautoencoder_meta.json | JSON (sem NaN/Infinity) | threshold e `threshold_source`, `row_error_definition`, `short_group_stats` (linhas/grupos nao pontuados no painel_test; os do painel_score vao para o drift log do score), `oov_train_rate`, `bottleneck_time_warning`, historico de treino (`train`, incluindo `val_subset_windows`, `train_windows_per_epoch` (efetivo), `train_windows_total`, batches nao finitos e `checkpoint_fingerprint`), config, `runtime` (threads, workers, `encoder_time_steps`, `train_windows_per_epoch`, `train_windows_total`, `val_rows_scored`), estatisticas globais, periodo de treino, padronizacao, `amount_transform`, `standardize_exempt_features`, `shap_background_rows`, `shap_note` |
| model_artifacts/dict_account_tcnautoencoder.json | JSON | vocabulario (`category_to_index`) e embeddings de conta do TCN |
| model_artifacts/dict_unit_tcnautoencoder.json | JSON | vocabulario (`category_to_index`) e embeddings de area do TCN |
| model_artifacts/tcnautoencoder_preproc_cache.json | JSON | cache de pre-processamento so de treino/teste (`cache_version` 4, matrizes com `mont_mi_z` em signed_log1p; fingerprint de painel_train/painel_test (mtime/tamanho; o painel_score nao entra, entao um novo painel_score nao invalida o cache) + versao do cache/sequence_length/FEATURE_ABS_CLIP/SCALAR_FEATURES/standardize_features/AMOUNT_TRANSFORM, vocabularios, `feature_mean`/`feature_std`, `short_group_stats` do painel_test) reutilizado ao retomar um checkpoint; cache de versao anterior e descartado e, ao regravar o cache, os arquivos de score legados (versao <= 3) sao removidos |
| model_artifacts/tcnautoencoder_{train,test}_windows.npz | NPZ | especificacao das janelas deslizantes (cache de treino) |
| model_artifacts/tcnautoencoder_{train,test}_scalar_dense.npy, *_account_idx.npy, *_unit_idx.npy | NPY | matrizes escalares de entrada (`mont_mi_z` em signed_log1p; demais padronizadas) e indices de embedding, mapeados em memoria durante o treino (cache); o score grava as suas em diretorio temporario |
| model_artifacts/tcnautoencoder_checkpoint.pt | torch.save | checkpoint por epoca (`checkpoint_version` 2, `fingerprint`, modelo, otimizador, scheduler, RNG incluindo o gerador OOV, `train_windows_per_epoch`; a amostra de cada epoca e refeita pela semente `random_state + epoca`); removido ao concluir o treino |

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
| atipico_degree | float32 | Erro de reconstrução do passo da linha (média das 7 features de entrada) | maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |
| shap_peak_timestep | int32 | passo temporal mais influente (0 a T-1 na janela de pontuação da linha) | local da maior contribuição SHAP |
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

Execucao padrao (`python src/models/_tcnautoencoder.py`): `train_pipeline()` e depois `score_pipeline()` (9.5). `--train-only` so treina (nao le o painel_score, que pode nao existir, nem grava `output/tcnautoencoder.*`); `--score-only` so pontua; as duas flags sao mutuamente exclusivas e `--train-only` seguido de `--score-only` gera a mesma saida da execucao padrao. `--recalibrate` e no-op por paridade com os modelos com contamination (o limite e o quantil 1 - `anomaly_significance_level`): imprime `Modo: recalibrate. TCN Autoencoder nao usa contamination ...; nada a fazer.`, registra um evento JSON e sai com 0, sem ler paineis nem artefatos; exclusivo com as outras duas flags.

Treino (`train_pipeline`), 11 etapas registradas no pipeline_log.jsonl; nada derivado do painel_score entra no payload, no meta (que nao lista o painel_score em `input_files`) ou no cache:

1. Carrega painel_train e painel_test; decide a retomada de checkpoint (ver 9.4).
2. Valida colunas obrigatorias (identidade, chaves de grupo, 6 features escalares, `mont_mi` bruto e `mont_mi_z`).
3. Prepara chaves de referencia (conta normalizada com OOV, no_conta_1d, area_depto normalizada, mont_mi, sign do mont_mi bruto).
4. Constroi vocabularios de conta e area a partir do treino (OOV = 0; AUTO para area vazia).
5. Monta matrizes escalares (`mont_mi_z` em signed_log1p; demais padronizadas com media/desvio do treino) e indices em .npy.
6. Constroi janelas deslizantes por grupo (emp, no_conta_5d, area_depto) e conta linhas e grupos nao pontuados (grupos curtos) no painel_test.
7. Inicializa o modelo (verificacao de formas no `__init__`; aviso se `bottleneck_time` > passos codificados).
8. Treina (cada epoca em `train_windows_per_epoch` janelas sorteadas com semente `random_state + epoca`; o numero por epoca e o total sao impressos e registrados no log) com early stopping (`patience`), scheduler, troca OOV de ~1% das janelas por lote e checkpoint por epoca (com fingerprint); validacao por epoca em subconjunto fixo.
9. Calibra o threshold no erro por linha da validacao completa.
10. Monta o background SHAP (200 janelas de treino), persistido no `.pt`.
11. Persiste dicionarios de embedding, `.pt` e meta.

Etapas 2-6 sao puladas quando ha checkpoint valido e cache de pre-processamento com o mesmo fingerprint (que so depende de painel_train/painel_test).

Score (`score_pipeline`, 8 etapas, 9.5): pontua o painel_score por linha (erro do passo de cada linha), enriquece com dict_iqr (avg/median; fallback global do treino em mont_mi bruto), gera SHAP temporal da janela de pontuacao de cada linha atipica, no passo da linha, com o background persistido, e grava as saidas.

### 9.2 Sinal e threshold

- atipico_degree = erro de reconstrução do passo da linha na sua janela de pontuação (ver seção 3)
- atipico = 1 quando atipico_degree > threshold (threshold calibrado com a mesma definição no painel_test)

### 9.3 Features utilizadas

- Escalares: mont_mi_z (os tres paineis; sign(z)*log1p(|z|), fora da padronizacao), tipo_doc_hot (e demais padronizadas), sin_data, cos_data, dias_ultimo (fill -1), e_primeiro, log1p_var_median_3m (NaN, sem historico, -> 0); clip em +-FEATURE_ABS_CLIP antes da padronizacao.
- Embeddings: no_conta_5d e area_depto (dimensao EMBEDDING_DIM, aprendidos no treino). Conta/area fora do vocabulario do treino usam o indice OOV (0). Para o vetor OOV aprender "desconhecido", a cada lote de treino `OOV_TRAIN_RATE` = 1% das janelas tem a conta trocada por OOV e, em sorteio independente, 1% tem a area trocada (a janela inteira, pois conta e area sao constantes no grupo); gerador com semente `random_state + 1`, salvo no checkpoint; validacao e score nao sao alterados.
- Estrutura temporal: janelas de comprimento sequence_length ordenadas por (emp, no_conta_5d, area_depto, data_lancto, id).

### 9.4 Retomada de checkpoint

Se `tcnautoencoder_checkpoint.pt` existir, o script pergunta se deve retomar. Sem TTY (por exemplo, subprocesso do `src/run_pipeline.py`, que roda com `stdin=DEVNULL`) ou com `CONTABIL_NONINTERACTIVE=1`, nao pergunta: usa `CONTABIL_TCN_RESUME` (`1` = retomar, padrao; `0` = ignorar o checkpoint e treinar do zero) e imprime a decisao.

A resposta e so a intencao: o checkpoint grava um `fingerprint` (SHA-256 do conteudo das matrizes/indices `.npy` de treino e validacao, que derivam dos paineis com vocabulario e padronizacao, das janelas, da config de treino sem os campos de execucao, das formas do modelo, de `CHECKPOINT_SCHEMA_VERSION`, de `SCORE_ONLY_SCHEMA_VERSION` e de `AMOUNT_TRANSFORM`), e `_train_model` so o retoma se o fingerprint for igual ao da execucao corrente. Checkpoint sem fingerprint (versao anterior) ou de outra execucao e ignorado com aviso (stdout + evento `8/11 - checkpoint obsoleto ignorado`) e o treino comeca do zero, sobrescrevendo-o. Se o checkpoint compativel nao puder ser carregado, o modelo volta ao estado inicial (nunca continua com pesos parciais), otimizador e scheduler sao recriados e o treino recomeca do zero, com evento registrado no log.

### 9.5 Modo score-only

`python src/models/_tcnautoencoder.py --score-only` pontua apenas o painel_score com o artefato existente, sem treinar e sem alterar nada em `model_artifacts/` (so grava `output/tcnautoencoder.csv|parquet` e os logs):

1. Verifica `tcnautoencoder.pt`, `tcnautoencoder_meta.json`, `dict_iqr.json`, `painel_score.parquet` e os dois `dict_*_tcnautoencoder.json` (ausente -> `FileNotFoundError`).
2. Exige `score_only_schema_version >= 4` (a versao atual) no meta e no payload, `amount_transform = "signed_log1p"` no meta e no payload, e `global_avg`, `global_median`, `threshold`, `feature_mean`, `feature_std`; caso contrario `RuntimeError` pedindo retreino (artefatos do esquema 3 padronizavam `mont_mi_z` bruto; os do esquema 2 usavam `mont_mi_wz` no treino e o erro medio da janela no threshold). `feature_mean`/`feature_std` diferentes de 0/1 em `mont_mi_z` -> `ValueError` pedindo retreino.
3. Reconstroi o modelo com as dimensoes do payload e os vocabularios de `category_to_index` dos dicionarios, `load_state_dict(strict=True)`, e valida `feature_names == SCALAR_FEATURES`, `scalar_dim` e tamanhos de embedding (divergencia -> `ValueError`).
4. Le somente o painel_score, aplica a mesma transformacao do montante (signed_log1p) e a mesma padronizacao (`feature_mean`/`feature_std`), grava as matrizes em um diretorio temporario (removido ao final), constroi as janelas, conta e registra linhas/grupos nao pontuados e pontua por linha com o `threshold` persistido (nunca recalcula).
5. SHAP com o `shap_background` persistido (o esquema 3 sempre o grava; a reconstrucao a partir do painel_train para artefatos antigos foi removida). Sem background, pula o SHAP com aviso e grava as colunas `shap_*` vazias (NaN).
6. Drift log com `stage = "score_only"` e pipeline log com etapas `score-only k/8 - ...`; ao final imprime `Modo: score-only (artefato: ...; treinado em <created_at>)`.

O teste `tests/test_score_only_roundtrip.py -k tcnautoencoder` treina em paineis sinteticos e verifica que o score-only reproduz exatamente a saida da execucao padrao (incluindo `shap_*`) sem alterar os artefatos; `tests/test_tcn_autoencoder.py` cobre `--train-only` sem painel_score e a igualdade `--train-only` + `--score-only` vs padrao.

## 10. Logging e drift

- `log/pipeline_log.jsonl` recebe apenas linhas JSON (`log_execution_event`): 11 etapas do treino e 8 do score (`score-only k/8`, tambem na execucao padrao), um evento com as janelas de treino por epoca e o total, um evento por epoca (train_loss, val_loss, lr, janelas de treino e de validacao, batches com loss nao finita descartados), retomada/falha de checkpoint. Banners, metricas por epoca, avisos e as mensagens finais ("CSV salvo" etc.) vao para stdout.
- Linhas e grupos nao pontuados (grupos com menos de `sequence_length` lancamentos) sao contados no painel_test (treino) e no painel_score (score), impressos (`TCN: painel_score: X de N linhas em G de M grupos ... nao pontuadas ...`) e registrados nas etapas 6 (treino) e 4 (score); a contagem usa apenas grupos observados (chaves convertidas para str, `groupby(observed=True)`), nao o produto cartesiano das categorias.
- `log/drift_monitor.jsonl` com threshold_degree, score_rows, scored_rows, unscored_rows, unscored_groups, score_windows, anomaly_rows e model_created_at, emitido so pelo score (stage `score_only`, inclusive na execucao padrao).

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_tcn_autoencoder.py | 66 | modos de execucao (padrao = treino e depois score; `--recalibrate` no-op sem ler entradas e exclusivo com os demais modos; `train_only` sem painel_score, sem arquivos de score no cache nem no meta; fingerprint e cache de treino inalterados por um novo painel_score; `train_only` + `score_only` identico ao padrao em runtime sintetico), preparo de features (montante so de mont_mi_z, em signed_log1p e fora da padronizacao; matriz do score-only igual a do treino; treino com abs(z) em milhares com perda/pesos finitos; fingerprints do cache e do checkpoint dependem de AMOUNT_TRANSFORM; score-only recusa artefato sem `amount_transform`; sign do mont_mi bruto) e padronizacao, janelas (equivalencia com a implementacao anterior), mapa linha -> janela/posicao, erro por linha (a linha extrema e a unica sinalizada, inclusive entre as 23 primeiras do grupo; grupos curtos NaN), contagem de linhas/grupos nao pontuados, threshold, stats globais, SHAP temporal por posicao, cache de pre-processamento (versao), checkpoint (prompt interativo/nao interativo, fingerprint, retomada, checkpoint obsoleto ignorado, recuperacao de checkpoint corrompido), troca OOV no treino, amostragem de janelas de treino por epoca (tamanho, variacao entre epocas, determinismo, `<= 0` = todas, fingerprint e retomada com a mesma sequencia de lotes), subconjunto de validacao, formas do modelo por kernel_size, aviso de bottleneck_time, CSV BRL, persistencia e modo score-only (esquema minimo) |
| tests/test_models_main_happy_paths.py (test_tcn_main_happy_path) | 1 | caminho feliz de `main()` com dependencias patchadas |
| tests/test_score_only_roundtrip.py (-k tcnautoencoder) | 2 | treino + score vs score-only em paineis sinteticos; falha sem `score_only_schema_version` |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
