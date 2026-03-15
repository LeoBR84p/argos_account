# doc_config_tcnautoencoder.md
## Configuracao - TCN Autoencoder

### Contexto
Parametros do autoencoder temporal convolucional (TCN) com janelas deslizantes para capturar dinamica sequencial de lancamentos.

### Parametros

| Parametro | Valor | Intuicao | Efeito | Premissa | Referencia |
|---|---|---|---|---|---|
| TCN_AUTOENCODER_CONFIG.device | cpu | dispositivo de execucao | backend torch | ambiente local | PyTorch docs |
| TCN_AUTOENCODER_CONFIG.random_state | 67 | reproducibilidade | determinismo aproximado | auditoria | PyTorch randomness |
| TCN_AUTOENCODER_CONFIG.sequence_length | 24 | tamanho da janela temporal | maior -> mais contexto e mais custo | ciclo operacional por grupo | Decisao de dominio |
| TCN_AUTOENCODER_CONFIG.bottleneck_channels | 12 | canais no gargalo | maior -> mais capacidade | compressao temporal controlada | Arquitetura projeto |
| TCN_AUTOENCODER_CONFIG.bottleneck_time | 5 | eixo temporal no gargalo | menor -> maior compressao | extrair assinatura temporal | Arquitetura projeto |
| TCN_AUTOENCODER_CONFIG.kernel_size | 3 | largura do kernel conv1d | maior -> contexto local maior | baseline robusto | Conv1D practice |
| TCN_AUTOENCODER_CONFIG.dropout | 0.10 | regularizacao temporal | reduz overfit | robustez | Deep Learning practice |
| TCN_AUTOENCODER_CONFIG.batch_size | 3072 | lote de treino | maior -> throughput/memoria | tuning local | Decisao de dominio |
| TCN_AUTOENCODER_CONFIG.epochs | 80 | maximo de epocas | teto de custo | controle operacional | Decisao de dominio |
| TCN_AUTOENCODER_CONFIG.learning_rate | 7e-4 | passo otimizacao | impacto na convergencia | baseline TCN | AdamW |
| TCN_AUTOENCODER_CONFIG.scheduler_factor | 0.3 | fator de reducao LR | ajuste fino | estabilidade | ReduceLROnPlateau |
| TCN_AUTOENCODER_CONFIG.scheduler_patience | 2 | paciencia scheduler | resposta rapida | treino longo por epoca | ReduceLROnPlateau |
| TCN_AUTOENCODER_CONFIG.patience | 6 | early stopping | interrompe estagnacao | custo de treino temporal | Decisao de dominio |
| TCN_AUTOENCODER_CONFIG.weight_decay | 0.0 | regularizacao L2 | controla suavizacao | baseline atual | AdamW |
| TCN_AUTOENCODER_CONFIG.gradient_clip | 1.0 | limite de gradiente | evita explosao de gradientes | estabilidade numerica | Deep Learning practice |
| TCN_AUTOENCODER_CONFIG.anomaly_significance_level | 0.005 | quantil de threshold | controla taxa de corte | alinhamento operacional | Decisao de dominio |
| TCN_AUTOENCODER_CONFIG.shap_sample | 200 | amostra SHAP | custo vs estabilidade | explicabilidade | SHAP docs |

### Como modificar com seguranca
1. Alteracoes em sequence_length e arquitetura exigem retreino completo e revisao de cobertura de janelas.
2. Mudancas em significance/threshold devem ser avaliadas nos logs de drift e no impacto no ensemble.
3. Revalidar desempenho de SHAP temporal apos ajustes em kernel/gargalo.
