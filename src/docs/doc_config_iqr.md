# doc_config_iqr.md

Última versão em: 29/03/2026

## Configuração — IQR

### Contexto

Este grupo controla o limiar de deteccao por distância interquartil usado na geração do dicionario de referência em src/features.py. O parametro define quao conservadora ou agressiva fica a marcacao de outliers por faixa estatística.

### Parâmetros

#### IQR_MULTIPLIER = 3.0

**Intuição:** controla o tamanho das cercas IQR em torno de Q1 e Q3. Quanto maior o multiplicador, mais larga a faixa considerada normal.
**Efeito de aumentar:** reduz sensibilidade (menos registros marcados como outlier) e aumenta risco de falso negativo para anomalias moderadas.
**Efeito de diminuir:** aumenta sensibilidade (mais registros marcados como outlier) e aumenta risco de falso positivo em caudas naturais da distribuição.
**Premissa subjacente:** a distribuição por grupo (no_conta_5d, area_depto, sign) tem mediana e quartis estaveis o suficiente para usar fences por IQR como regra robusta.
**Referência (ABNT):**
> HYNDMAN, Rob J. et al. Chapter 5: Boxplots. In: WEIRD Data (Forecasting and Anomaly Detection). Disponivel em: <https://otexts.com/weird/05-boxplots.html>. Acesso em: 15 mar. 2026. (Secao 5.2 descreve 1.5 IQR e 3 IQR de Tukey; no projeto, 3.0 foi adotado como decisão de dominio para reduzir falsos positivos.)

### Como modificar com segurança

- Alterar IQR_MULTIPLIER exige reexecucao de src/features.py para recalcular DICT_IQR_PATH.
- Depois da recalibracao de features, reexecutar src/models/_iqr.py para refletir novos limites no output.
- Nao requer retreino de modelos baseados em joblib/torch que nao dependem de DICT_IQR_PATH para score.
