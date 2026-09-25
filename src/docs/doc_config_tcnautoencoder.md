# doc_config_tcnautoencoder.md

Última versão em: 25/09/2026

## Configuração - TCN Autoencoder

### Contexto

Parametros do autoencoder temporal convolucional (TCN) com janelas deslizantes para capturar dinamica sequencial de lancamentos.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| TCN_AUTOENCODER_CONFIG.device | cpu | dispositivo de execução | backend torch | ambiente local | PyTorch docs |
| TCN_AUTOENCODER_CONFIG.random_state | 67 | reproducibilidade | determinismo aproximado | auditoria | PyTorch randomness |
| TCN_AUTOENCODER_CONFIG.sequence_length | 24 | tamanho da janela temporal | maior -> mais contexto e mais custo; o contexto do score (`painel_score_context.parquet`, `TCN_CONTEXT_ROWS` em features.py) deve ter `sequence_length - 1` linhas por grupo | ciclo operacional por grupo | Decisão de dominio |
| TCN_AUTOENCODER_CONFIG.bottleneck_channels | 12 | canais no gargalo | maior -> mais capacidade | compressão temporal controlada | Arquitetura projeto |
| TCN_AUTOENCODER_CONFIG.bottleneck_time | 5 | eixo temporal no gargalo | menor -> maior compressão | extrair assinatura temporal | Arquitetura projeto |
| TCN_AUTOENCODER_CONFIG.kernel_size | 3 | largura do kernel conv1d | maior -> contexto local maior | baseline robusto | Conv1D practice |
| TCN_AUTOENCODER_CONFIG.dropout | 0.10 | regularizacao temporal | reduz overfit | robustez | Deep Learning practice |
| TCN_AUTOENCODER_CONFIG.batch_size | 3072 | lote de treino | maior -> throughput/memoria | tuning local | Decisão de dominio |
| TCN_AUTOENCODER_CONFIG.epochs | 20 | maximo de epocas | teto de custo | controle operacional (cada epoca usa `train_windows_per_epoch` janelas) | Decisão de dominio |
| TCN_AUTOENCODER_CONFIG.train_windows_per_epoch | 2000000 | janelas de treino sorteadas por epoca (sem reposicao, semente `random_state + epoca`); <= 0 usa todas | menor -> epoca mais curta, mais epocas cabem no tempo | ~17 M janelas levavam ~2 h por epoca | Decisão de dominio |
| TCN_AUTOENCODER_CONFIG.learning_rate | 7e-4 | passo otimização | impacto na convergencia | baseline TCN | AdamW |
| TCN_AUTOENCODER_CONFIG.scheduler_factor | 0.3 | fator de reducao LR | ajuste fino | estabilidade | ReduceLROnPlateau |
| TCN_AUTOENCODER_CONFIG.scheduler_patience | 2 | paciencia scheduler | resposta rápida | treino longo por epoca | ReduceLROnPlateau |
| TCN_AUTOENCODER_CONFIG.patience | 5 | early stopping (>= scheduler_patience + 2) | com 3 (= scheduler_patience + 1) o treino parava na mesma epoca em que o LR seria reduzido; com 5, na sequencia real de val_loss de 21-22/09 o LR cai apos a epoca 9 e 7 epocas treinam com LR reduzido antes de parar na 16 (`sched_es.py`) | custo de treino temporal | Decisão de dominio (teste `test_patience_leaves_epochs_with_reduced_lr`) |
| TCN_AUTOENCODER_CONFIG.weight_decay | 0.0 | regularizacao L2 | controla suavizacao | baseline atual | AdamW |
| TCN_AUTOENCODER_CONFIG.gradient_clip | 1.0 | limite de gradiente | evita explosao de gradientes | estabilidade numerica | Deep Learning practice |
| TCN_AUTOENCODER_CONFIG.anomaly_significance_level | 0.005 | quantil de threshold, por posicao na janela | controla taxa de corte (~0,5% por posicao); minimo de `ceil(20 / nivel)` = 4000 linhas de validacao por posicao (`POSITION_THRESHOLD_MIN_TAIL_ROWS`), senao agrupa posicoes vizinhas esparsas ou usa o quantil global | alinhamento operacional | Decisão de dominio |
| TCN_AUTOENCODER_CONFIG.shap_sample | 200 | amostra SHAP (background) | custo vs estabilidade; cada alvo usa 200 amostras de expected gradients (`SHAP_NSAMPLES`), em lotes de 400 amostras (`SHAP_GRAD_BATCH_SAMPLES`, so desempenho) | explicabilidade | SHAP docs |

### Como modificar com segurança

1. Alteracoes em sequence_length e arquitetura exigem retreino completo e revisao de cobertura de janelas.
2. Mudancas em significance/threshold devem ser avaliadas nos logs de drift e no impacto no ensemble.
3. Revalidar desempenho de SHAP temporal apos ajustes em kernel/gargalo.
