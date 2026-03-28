# doc_model_tcnautoencoder.md

## 1. Identificacao
- **Arquivo:** _tcnautoencoder.py
- **Tipo:** Detector de anomalia por erro de reconstrucao temporal (TCN Autoencoder)
- **Posicao no ensemble:** votante 5 de 15 elegiveis (catalogo com 16 modelos; Benford padrao e check estrutural)
- **Execucao tipica:** 7 h 32 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/13 ate fim da etapa 13/13) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Detectar anomalias que dependem de padrao temporal por grupo (emp, no_conta_5d, area_depto), nao capturadas integralmente por modelos pontuais.

## 3. Fundamentacao teorica
O modelo aplica convolucoes temporais sobre janelas de tamanho fixo e reconstrui a sequencia escalar. O erro medio da janela final (endpoint) define o grau de anomalia por lancamento.

No pipeline:
- recon_error_window = mean((x_recon_seq - x_scalar_seq)^2)
- threshold = quantil(1 - anomaly_significance_level) no conjunto de validacao
- atipico_degree = recon_error_window no endpoint da janela
- atipico = 1 quando atipico_degree > threshold

**Referencias (ABNT):**
- BAI, S.; KOLOTER, J. Z.; KOLTUN, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.
- LUNDBERG, S. M.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.

### 3.1 Intuicao e Modelo Matematico (Didatico)
O TCN autoencoder aplica a logica de reconstrucao do autoencoder em sequencias. Em vez de olhar um ponto isolado, ele aprende padroes temporais locais da janela.

Com uma sequencia $X\in\mathbb{R}^{T\times p}$:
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

Intuicao: o modelo detecta "quebras de ritmo" temporal. Mesmo que cada ponto isolado pareca normal, a sequencia como um todo pode ser inconsistente e gerar erro alto.

## 4. Adaptacoes para o contexto BNDES
1. Janela deslizante por grupo de negocio (emp, conta, area).
2. Exclusao de grupos com sequencia insuficiente (< sequence_length).
3. Score por janela propagado apenas ao endpoint (linha final da janela).
4. SHAP temporal com peak timestep e peak contribution.
5. Persistencia de embeddings dedicados do TCN para rastreabilidade.

## 5. Premissas adotadas
1. Dependencias temporais curtas (24 eventos) sao relevantes para o contexto.
2. Anomalia e atribuida ao endpoint da janela, preservando causalidade operacional.
3. contamination operacional inicial e refletido por significance de 0,5%.

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| sequence_length | 24 | TCN_AUTOENCODER_CONFIG.sequence_length | contexto temporal minimo |
| bottleneck_channels | 12 | TCN_AUTOENCODER_CONFIG.bottleneck_channels | capacidade latente |
| bottleneck_time | 5 | TCN_AUTOENCODER_CONFIG.bottleneck_time | compressao temporal |
| kernel_size | 3 | TCN_AUTOENCODER_CONFIG.kernel_size | contexto local |
| dropout | 0.10 | TCN_AUTOENCODER_CONFIG.dropout | regularizacao |
| batch_size | 3072 | TCN_AUTOENCODER_CONFIG.batch_size | throughput |
| epochs | 80 | TCN_AUTOENCODER_CONFIG.epochs | teto de treino |
| learning_rate | 7e-4 | TCN_AUTOENCODER_CONFIG.learning_rate | baseline TCN |
| scheduler_patience | 2 | TCN_AUTOENCODER_CONFIG.scheduler_patience | ajuste rapido |
| patience | 6 | TCN_AUTOENCODER_CONFIG.patience | early stopping |
| gradient_clip | 1.0 | TCN_AUTOENCODER_CONFIG.gradient_clip | estabilidade |
| anomaly_significance_level | 0.005 | TCN_AUTOENCODER_CONFIG.anomaly_significance_level | calibracao de threshold |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| painel_train.parquet + painel_test.parquet | 7 escalares + no_conta_5d + area_depto + data_lancto + chaves base | treino temporal |
| painel_score.parquet | mesmas colunas | inferencia temporal |
| dict_iqr.json | avg/median | enriquecimento de saida |

## 8. Saidas produzidas

### 8.0 Referencia de contrato de artefatos
Este documento segue o contrato base de artefatos definido em:
- src/docs/template_spec_doc_artifacts.md (governanca geral)
- src/docs/template_doc_artifacts_schemas_operacionais.md (schema base de output/joblib-meta)
- src/docs/template_doc_artifacts_transversais.md (dict_iqr, ruler, embeddings, benford, ik_meta)
- src/docs/template_doc_artifacts_checklist.md (criterios de revisao)

As secoes 8.1+ deste arquivo registram os deltas as-is do modelo sobre esse contrato base.

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteudo |
|---|---|---|
| output/tcnautoencoder.parquet | Parquet snappy | lancamentos atipicos com SHAP temporal |
| output/tcnautoencoder.csv | CSV BRL | saida operacional |
| src/models/artifacts/tcnautoencoder.pt | checkpoint torch | pesos do TCN autoencoder |
| src/models/artifacts/tcnautoencoder_meta.json | JSON | threshold, historico, config e drift |
| src/models/artifacts/dict_account_tcnautoencoder.json | JSON | embeddings de conta do TCN |
| src/models/artifacts/dict_unit_tcnautoencoder.json | JSON | embeddings de area do TCN |

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
|---|---|---|---|
| id | str | Identificador | Chave tecnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| no_conta_5d | str | Conta reduzida | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Erro de reconstrucao temporal | maior = mais anomalo |
| avg | float | Media referencia | Contextualizacao |
| median | float | Mediana referencia | Contextualizacao robusta |
| shap_peak_timestep | int32 | passo temporal mais influente | local da maior contribuicao SHAP |
| shap_peak_contribution | float32 | contribuicao maxima temporal | magnitude da explicacao |
| shap_mont_mi_z | float32 | contribuicao SHAP | impacto da feature no erro |
| shap_tipo_doc_hot | float32 | contribuicao SHAP | impacto da feature no erro |
| shap_sin_data | float32 | contribuicao SHAP | impacto da feature no erro |
| shap_cos_data | float32 | contribuicao SHAP | impacto da feature no erro |
| shap_dias_ultimo | float32 | contribuicao SHAP | impacto da feature no erro |
| shap_e_primeiro | float32 | contribuicao SHAP | impacto da feature no erro |
| shap_log1p_var_median_3m | float32 | contribuicao SHAP | impacto da feature no erro |

### 8.3 Contribuicao ao ensemble
- **Campo de voto:** atipico_tcnautoencoder
- **Campo de grau:** atipico_degree_tcnautoencoder
- **Direcao:** maior atipico_degree = maior anomalia.

## 9. Especificacao tecnica

### 9.1 Pipeline
1. Carrega paineis e valida schema.
2. Prepara referencias e vocabulos de embeddings.
3. Monta matrizes escalares/indices em NPY.
4. Construi janelas deslizantes por grupo.
5. Treina TCN autoencoder com early stopping.
6. Calibra threshold no conjunto de validacao.
7. Pontua janelas de score, projeta para endpoints e enriquece saida.
8. Gera SHAP temporal e persiste artefatos.

### 9.2 Sinal e threshold
- atipico_degree = erro de reconstrucao da janela endpoint
- atipico = 1 quando atipico_degree > threshold

### 9.3 Features utilizadas
- Escalares: mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Embeddings: no_conta_5d e area_depto.
- Estrutura temporal: janelas de comprimento sequence_length.

## 10. Logging e drift
- execution log em 13 etapas com contagem de janelas e grupos excluidos por sequencia curta.
- drift log com threshold_degree, score_windows, anomaly_windows, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_tcn_autoencoder.py | 10 | preparo de features, janelas, threshold, stats globais e SHAP temporal |

### 11.1 Como monitorar o desempenho do modelo
1. Executar os testes unitarios do modulo antes de promover nova versao de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variacao de volume de atipicos e drift_stats (quando disponivel) por periodo.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).



