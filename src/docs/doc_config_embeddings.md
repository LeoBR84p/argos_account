# doc_config_embeddings.md
## Configuracao — Embeddings

### Contexto
Este grupo cobre os parametros ativos do pipeline IK (Isolation Kernel) para dicionarios de conta/area.

### Parametros

#### IK_EMBEDDING_DIM = 10
**Intuicao:** numero de componentes usados para comprimir o feature map IK via SVD no train_embedding_ik.py.
**Efeito de aumentar:** preserva mais variancia, aumenta custo e pode introduzir ruido em dimensoes extras.
**Efeito de diminuir:** reduz custo e simplifica, com risco de perder informacao discriminativa.
**Premissa subjacente:** 10 componentes fornecem compromisso adequado entre compressao e qualidade para os perfis atuais.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.decomposition.TruncatedSVD. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html>. Acesso em: 15 mar. 2026.

#### IK_N_ESTIMATORS = 200
**Intuicao:** numero de particoes aleatorias (estimadores) usadas para construir o feature map IK.
**Efeito de aumentar:** melhora estabilidade estatistica do mapa, com maior custo computacional.
**Efeito de diminuir:** reduz custo, mas pode aumentar variancia e instabilidade entre execucoes.
**Premissa subjacente:** um conjunto de 200 particoes e suficiente para estabilizar a representacao sem custo proibitivo.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026. (Parametro n_estimators como base conceitual de ensemble por particoes aleatorias.)

#### IK_PSI = 0.0025
**Intuicao:** controla o tamanho da amostra de referencia por estimador no IK (fracao quando < 1, absoluto quando >= 1).
**Efeito de aumentar:** referencia mais ampla por particao, com maior custo e tendencia a fronteiras mais estaveis.
**Efeito de diminuir:** referencia menor, reduz custo e pode tornar a particao mais sensivel a ruido.
**Premissa subjacente:** uma fracao pequena da base por estimador preserva eficiencia sem perder separacao util.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026. (Conceito correlato a max_samples; formula exata de psi no projeto deve ser confirmada com autor.)

#### IK_RANDOM_STATE = 42
**Intuicao:** semente pseudoaleatoria para reproducibilidade na amostragem e particionamento do IK.
**Efeito de aumentar:** nao melhora desempenho por si; apenas altera sequencia aleatoria.
**Efeito de diminuir:** idem; qualquer inteiro altera a sequencia, mantendo reproducibilidade se fixo.
**Premissa subjacente:** reproducibilidade e requisito operacional para auditoria de resultados.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026. (Documenta papel de random_state em metodos estocasticos.)

#### IK_MIN_LANCAMENTOS = 30
**Intuicao:** minimo de lancamentos por entidade para incluir conta/area no treino do IK; abaixo disso, entidade usa fallback de centroide.
**Efeito de aumentar:** exclui mais entidades raras do treino, elevando robustez e reduzindo cobertura especifica.
**Efeito de diminuir:** inclui mais entidades raras, aumentando cobertura com possivel perda de estabilidade.
**Premissa subjacente:** perfis com amostra muito pequena nao produzem estatisticas confiaveis para embedding.
**Referencia (ABNT):**
> REHUREK, Radim; SOJKA, Petr. gensim.models.word2vec. Gensim Documentation, 2024. Disponivel em: <https://radimrehurek.com/gensim/models/word2vec.html>. Acesso em: 15 mar. 2026. (Conceito relacionado a corte minimo de frequencia/ocorrencia para estabilidade de representacao.)

### Como modificar com seguranca
- IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI, IK_RANDOM_STATE e IK_MIN_LANCAMENTOS: exigem reexecucao de src/train_embedding_ik.py e, depois, reexecucao dos modelos que consomem dicts IK (ex.: _isoforest.py, _eif.py, _knn.py, _lof.py).
