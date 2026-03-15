# doc_config_periodos.md
## Configuracao — Periodos

### Contexto
Este grupo controla o recorte temporal do pipeline (treino e score), a marcacao de tipo de documento automatico e a proporcao de split local treino/teste em features.

### Parametros

#### START_TRAIN = "2024-01-01"
**Intuicao:** data inicial do periodo usado para montar o painel de treino em src/features.py.
**Efeito de aumentar:** encurta a janela historica de treino e pode reduzir estabilidade estatistica.
**Efeito de diminuir:** amplia historico de treino e pode incluir regimes antigos menos aderentes ao periodo atual.
**Premissa subjacente:** o intervalo de treino deve representar comportamento normal recente sem perder massa critica.
**Referencia (ABNT):**
> Decisao de dominio. O recorte temporal e definido por janela operacional do projeto para separar base historica de calibracao e janela de aplicacao. Referencia mais proxima: SCIKIT-LEARN DEVELOPERS. Cross-validation: evaluating estimator performance. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/cross_validation.html>. Acesso em: 15 mar. 2026.

#### END_TRAIN = "2025-09-30"
**Intuicao:** data final do periodo de treino; delimita ate onde o historico alimenta painel_train e painel_test.
**Efeito de aumentar:** aproxima treino do periodo de score, reduzindo gap temporal, mas com risco de vazamento se houver sobreposicao indevida.
**Efeito de diminuir:** aumenta distancia temporal para score, com possivel perda de aderencia a mudancas recentes.
**Premissa subjacente:** treino e score devem permanecer separados no tempo para avaliacao operacional mais realista.
**Referencia (ABNT):**
> Decisao de dominio. O corte final de treino segue segmentacao temporal definida para o ciclo de analise do projeto. Referencia mais proxima: SCIKIT-LEARN DEVELOPERS. Time-related feature engineering. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html>. Acesso em: 15 mar. 2026.

#### START_SCORE = "2025-10-01"
**Intuicao:** data inicial do periodo de score para gerar painel_score e consolidado final do ensembler.
**Efeito de aumentar:** reduz o volume avaliado no score e pode perder eventos no inicio da janela.
**Efeito de diminuir:** amplia volume avaliado e pode incluir meses mais antigos que nao sao foco da rodada.
**Premissa subjacente:** a janela de score corresponde ao periodo operacional sob analise da rodada.
**Referencia (ABNT):**
> Decisao de dominio. Janela de aplicacao definida para avaliacao de anomalias no periodo-alvo do negocio. Referencia mais proxima: PANDAS DEVELOPERS. pandas.to_datetime. pandas API reference, 2025. Disponivel em: <https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html>. Acesso em: 15 mar. 2026.

#### END_SCORE = "2025-12-31"
**Intuicao:** data final da janela de score e base para sufixo de periodo no arquivo final do ensembler.
**Efeito de aumentar:** estende horizonte de analise e aumenta volume processado.
**Efeito de diminuir:** encurta horizonte e reduz cobertura de eventos no fechamento do periodo.
**Premissa subjacente:** a janela de score precisa ter fronteira temporal explicita para rastreabilidade dos outputs.
**Referencia (ABNT):**
> Decisao de dominio. O fechamento da janela e definido para consolidacao analitica por periodo. Referencia mais proxima: PANDAS DEVELOPERS. pandas.Timestamp.strftime. pandas API reference, 2025. Disponivel em: <https://pandas.pydata.org/docs/reference/api/pandas.Timestamp.strftime.html>. Acesso em: 15 mar. 2026.

#### DOC_AUTO = [lista de codigos tipo_doc]
**Intuicao:** conjunto de codigos de tipo_doc considerados automaticos para gerar a feature binaria tipo_doc_hot.
**Efeito de aumentar:** mais lancamentos recebem tipo_doc_hot=1, reduzindo seletividade da feature.
**Efeito de diminuir:** menos lancamentos recebem tipo_doc_hot=1, aumentando seletividade e risco de subcobertura.
**Premissa subjacente:** a classificacao de documento automatico por codigo e estavel e curada pelo dominio.
**Referencia (ABNT):**
> [VERIFICAR COM AUTOR] — lista de codigos determinada por regra de negocio e taxonomia interna de tipo de documento.

#### TEST_TO_TRAIN_RATIO = 0.2
**Intuicao:** fracao de holdout local dentro do periodo de treino para produzir painel_test estratificado por primeiro digito da conta.
**Efeito de aumentar:** aumenta tamanho do teste local e reduz massa de treino.
**Efeito de diminuir:** aumenta massa de treino e reduz capacidade de validacao local.
**Premissa subjacente:** 20% e suficiente para validacao operacional sem comprometer o ajuste dos detectores.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. train_test_split. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html>. Acesso em: 15 mar. 2026.

### Como modificar com seguranca
- START_TRAIN e END_TRAIN: exigem reexecucao de src/features.py para regenerar painel_train/painel_test, regua (ruler.json) e dict_iqr.json; depois, reexecutar todos os modelos e o ensembler.
- START_SCORE e END_SCORE: exigem reexecucao de src/features.py para regenerar painel_score e, em seguida, reexecucao de todos os modelos e do ensembler; tambem alteram o nome do arquivo final em output/analise_[YYYYMM]-[YYYYMM].
- DOC_AUTO: exige reexecucao de src/features.py para recalcular tipo_doc_hot em treino/teste/score; como a feature e consumida por multiplos modelos, requer reexecucao completa dos detectores e do ensembler.
- TEST_TO_TRAIN_RATIO: altera apenas o split local de treino/teste em features; requer reexecucao de src/features.py e retreino/recalibracao dos modelos para manter comparabilidade.