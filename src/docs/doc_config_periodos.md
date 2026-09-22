# doc_config_periodos.md

Última versão em: 29/03/2026

## Configuração — Períodos

### Contexto

Este grupo controla o recorte temporal do pipeline (treino e score), a marcacao de tipo de documento automático e a proporção de split local treino/teste em features.

### Parâmetros

#### START_TRAIN = "2024-01-01"

**Intuição:** data inicial do período usado para montar o painel de treino em src/features.py.
**Efeito de aumentar:** encurta a janela histórica de treino e pode reduzir estabilidade estatística.
**Efeito de diminuir:** amplia histórico de treino e pode incluir regimes antigos menos aderentes ao período atual.
**Premissa subjacente:** o intervalo de treino deve representar comportamento normal recente sem perder massa critica.
**Referência (ABNT):**
> Decisão de dominio. O recorte temporal e definido por janela operacional do projeto para separar base histórica de calibração e janela de aplicacao. Referência mais proxima: SCIKIT-LEARN DEVELOPERS. Cross-validation: evaluating estimator performance. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/cross_validation.html>. Acesso em: 15 mar. 2026.

#### END_TRAIN = "2025-09-30"

**Intuição:** data final do período de treino; delimita ate onde o histórico alimenta painel_train e painel_test.
**Efeito de aumentar:** aproxima treino do período de score, reduzindo gap temporal, mas com risco de vazamento se houver sobreposicao indevida.
**Efeito de diminuir:** aumenta distância temporal para score, com possivel perda de aderencia a mudancas recentes.
**Premissa subjacente:** treino e score devem permanecer separados no tempo para avaliacao operacional mais realista.
**Referência (ABNT):**
> Decisão de dominio. O corte final de treino segue segmentacao temporal definida para o ciclo de análise do projeto. Referência mais proxima: SCIKIT-LEARN DEVELOPERS. Time-related feature engineering. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html>. Acesso em: 15 mar. 2026.

#### START_SCORE = "2025-10-01"

**Intuição:** data inicial do período de score para gerar painel_score e consolidado analítico final.
**Efeito de aumentar:** reduz o volume avaliado no score e pode perder eventos no inicio da janela.
**Efeito de diminuir:** amplia volume avaliado e pode incluir meses mais antigos que nao sao foco da rodada.
**Premissa subjacente:** a janela de score corresponde ao período operacional sob análise da rodada.
**Referência (ABNT):**
> Decisão de dominio. Janela de aplicacao definida para avaliacao de anomalias no período-alvo do negocio. Referência mais proxima: PANDAS DEVELOPERS. pandas.to_datetime. pandas API reference, 2025. Disponivel em: <https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html>. Acesso em: 15 mar. 2026.

#### END_SCORE = "2025-12-31"

**Intuição:** data final da janela de score e base para sufixo de período no arquivo analítico final.
**Efeito de aumentar:** estende horizonte de análise e aumenta volume processado.
**Efeito de diminuir:** encurta horizonte e reduz cobertura de eventos no fechamento do período.
**Premissa subjacente:** a janela de score precisa ter fronteira temporal explicita para rastreabilidade dos outputs.
**Referência (ABNT):**
> Decisão de dominio. O fechamento da janela e definido para consolidacao analítica por período. Referência mais proxima: PANDAS DEVELOPERS. pandas.Timestamp.strftime. pandas API reference, 2025. Disponivel em: <https://pandas.pydata.org/docs/reference/api/pandas.Timestamp.strftime.html>. Acesso em: 15 mar. 2026.

#### DOC_AUTO = [lista de códigos tipo_doc]

**Intuição:** conjunto de códigos de tipo_doc considerados automaticos para gerar a feature binaria tipo_doc_hot.
**Efeito de aumentar:** mais lancamentos recebem tipo_doc_hot=1, reduzindo seletividade da feature.
**Efeito de diminuir:** menos lancamentos recebem tipo_doc_hot=1, aumentando seletividade e risco de subcobertura.
**Premissa subjacente:** a classificação de documento automático por código e estavel e curada pelo dominio.
**Referência (ABNT):**
> Lista de códigos determinada por regra de negocio e taxonomia interna de tipo de documento.

#### TEST_HOLDOUT_MONTHS = 3

**Intuição:** o painel_test são os últimos N meses do período de treino, `(END_TRAIN - N meses, END_TRAIN]`; o painel_train é o restante. Validação temporal: mede deriva entre o passado e o período mais recente.
**Efeito de aumentar:** teste maior e mais recente; treino com menos meses.
**Efeito de diminuir:** mais meses no treino; diagnóstico de deriva com menos dados.
**Premissa subjacente:** 3 meses dão volume suficiente para calibrar thresholds e medir estabilidade. O ajuste final dos modelos continua usando treino + teste.
**Referência (ABNT):**
> HYNDMAN, R. J.; ATHANASOPOULOS, G. Forecasting: principles and practice. 3. ed. Melbourne: OTexts, 2021. Seção 5.8 (avaliação temporal). Disponível em: <https://otexts.com/fpp3/>.

#### HOLDOUT_DIAGNOSTICS = True

**Intuição:** os modelos que ajustam em treino + teste também ajustam um modelo auxiliar só no painel_train para medir, fora da amostra, a taxa de alertas e a estabilidade do threshold no painel_test.
**Efeito de desligar:** economiza um ajuste por modelo; os diagnósticos ficam `null` no meta.
**Premissa subjacente:** o modelo auxiliar é descartado e não altera o score.

### Como modificar com segurança

- START_TRAIN e END_TRAIN: exigem reexecucao de src/features.py para regenerar painel_train/painel_test, regua (ruler.json) e dict_iqr.json; depois, reexecutar todos os modelos e a camada de consolidacao/análise.
- START_SCORE e END_SCORE: exigem reexecucao de src/features.py para regenerar painel_score e, em seguida, reexecucao de todos os modelos e da camada de consolidacao/análise; tambem alteram o nome do arquivo final em output/analise_[YYYYMM]-[YYYYMM].
- DOC_AUTO: exige reexecucao de src/features.py para recalcular tipo_doc_hot em treino/teste/score; como a feature e consumida por multiplos modelos, requer reexecucao completa dos detectores e da camada de consolidacao/análise.
- TEST_HOLDOUT_MONTHS: altera o split temporal de treino/teste em features; requer reexecucao de src/features.py e retreino/recalibracao dos modelos para manter comparabilidade.
- HOLDOUT_DIAGNOSTICS: afeta apenas os diagnosticos fora da amostra dos modelos; nao exige reexecucao de features.
