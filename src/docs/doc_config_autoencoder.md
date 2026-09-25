# doc_config_autoencoder.md

Última versão em: 25/09/2026

## Configuração - Autoencoder

### Contexto

Parametros de treino e inferencia do autoencoder denso com embeddings treinados de conta e area.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| AUTOENCODER_CONFIG.device | cpu | dispositivo de execução | define backend torch | ambiente atual sem GPU dedicada | PyTorch docs |
| AUTOENCODER_CONFIG.random_state | 67 | semente global | reproducibilidade | auditoria | PyTorch randomness |
| AUTOENCODER_CONFIG.score_batch_size | 32768 | lote de inferencia | maior -> mais throughput e memoria | equilibrio memoria/tempo | Decisão de dominio |
| AUTOENCODER_CONFIG.shap_sample | 200 | amostra de background SHAP | maior -> explicacao mais estavel e mais custo | explicabilidade operacional | SHAP docs |
| AUTOENCODER_CONFIG.train_num_workers | 4 | workers DataLoader | maior -> mais paralelismo | tuning local | PyTorch DataLoader |
| AUTOENCODER_CONFIG.batch_size | 4096 | lote de treino | maior -> melhor throughput | limite de memoria | Decisão de dominio |
| AUTOENCODER_CONFIG.noise_std | 0.05 | ruido gaussiano | regularizacao | robustez a variacoes locais | Denoising AE |
| AUTOENCODER_CONFIG.noise_fraction_train | 0.1 | fracao de treino com ruido | regularizacao parcial | nao degradar todo batch | Decisão de dominio |
| AUTOENCODER_CONFIG.dropout_rate | 0.20 | dropout no encoder | combate overfit | robustez | Deep Learning practice |
| AUTOENCODER_CONFIG.learning_rate | 1e-3 | passo de otimização | maior -> convergencia rápida/instavel | baseline AdamW | PyTorch AdamW |
| AUTOENCODER_CONFIG.weight_decay | 5e-4 | regularizacao L2 | maior -> mais suavizacao | generalização | AdamW |
| AUTOENCODER_CONFIG.scheduler_factor | 0.3 | fator de reducao LR | menor -> reducao mais forte | ajuste fino | ReduceLROnPlateau |
| AUTOENCODER_CONFIG.scheduler_patience | 3 | paciencia do scheduler | maior -> menos reducoes | estabilidade | ReduceLROnPlateau |
| AUTOENCODER_CONFIG.early_stopping_patience | 6 | paciencia early stop (>= scheduler_patience + 2) | o LR e reduzido na 4a epoca sem melhora e ainda ha 2 epocas com LR reduzido antes de parar | evita overfit prolongado sem parar antes de testar o LR menor | Decisão de dominio (teste `test_early_stopping_patience_leaves_epochs_with_reduced_lr`) |
| AUTOENCODER_CONFIG.epochs | 100 | maximo de epocas | teto operacional | controle de tempo | Decisão de dominio |
| AUTOENCODER_CONFIG.layer_dims | [16, 8] | largura encoder/decoder | controla capacidade | baseline compacto | Arquitetura projeto |
| AUTOENCODER_CONFIG.bottleneck_dim | 6 | gargalo latente | menor -> maior compressão | assinatura de normalidade | Arquitetura projeto |
| AUTOENCODER_CONFIG.anomaly_significance_level | 0.005 | nivel para quantil de threshold | menor -> threshold mais extremo | corresponde a 0,5% superior | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes de arquitetura/otimização exigem retreino completo do modulo e atualização dos dicts de embedding.
2. Alteracoes no significance level alteram threshold; devem ser avaliadas via log de drift.
3. Revalidar SHAP e cobertura de testes apos qualquer ajuste estrutural.
