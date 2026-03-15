# doc_config_global.md
## Configuracao — Global

### Contexto
Este grupo concentra parametros transversais usados por multiplos componentes: embeddings categóricos, guardas numericas e regra de consolidacao do ensemble. Mudancas aqui podem afetar tanto treino/score de modelos quanto a camada analitica final.

### Parametros

#### EMBEDDING_DIM = 10
**Intuicao:** define a dimensionalidade dos embeddings aprendidos no autoencoder (conta e area), impactando capacidade de representacao categorial.
**Efeito de aumentar:** pode capturar mais nuances semanticas, mas aumenta custo computacional e risco de overfitting.
**Efeito de diminuir:** simplifica o modelo e reduz custo, mas pode perder informacao discriminativa de categorias raras.
**Premissa subjacente:** 10 dimensoes oferecem compromisso adequado entre expressividade e estabilidade para os dados atuais do painel.
**Referencia (ABNT):**
> MIKOLOV, Tomas et al. Efficient Estimation of Word Representations in Vector Space. arXiv, 2013. Disponivel em: <https://arxiv.org/abs/1301.3781>. Acesso em: 15 mar. 2026. (Base conceitual para escolha de dimensionalidade de embeddings.)

#### FEATURE_ABS_CLIP = 1000000.0
**Intuicao:** limita valores absolutos de features numericas para prevenir explosao numerica em vetores e scores.
**Efeito de aumentar:** preserva extremos mais altos, mas aumenta risco de instabilidade numerica.
**Efeito de diminuir:** aumenta robustez numerica, mas pode truncar sinais validos de magnitude.
**Premissa subjacente:** valores acima do teto sao raros e mais provaveis de representar ruido/extremos que degradam estabilidade.
**Referencia (ABNT):**
> NUMPY DEVELOPERS. numpy.clip. NumPy Reference, 2025. Disponivel em: <https://numpy.org/doc/stable/reference/generated/numpy.clip.html>. Acesso em: 15 mar. 2026.

#### OOV_TOKEN = "OOV"
**Intuicao:** token de fallback para categorias nao vistas durante treino de dicionarios de embedding.
**Efeito de aumentar:** nao aplicavel (token categorico nominal).
**Efeito de diminuir:** nao aplicavel.
**Premissa subjacente:** sempre existirao categorias fora do vocabulario de treino e elas precisam de representacao deterministica.
**Referencia (ABNT):**
> TENSORFLOW. tf.keras.layers.TextVectorization. TensorFlow API Docs, 2024. Disponivel em: <https://www.tensorflow.org/api_docs/python/tf/keras/layers/TextVectorization>. Acesso em: 15 mar. 2026. (Documenta token OOV em vocabulario de texto/categorias.)

#### AUTO_TOKEN = "AUTO"
**Intuicao:** token padrao para preencher informação de area_depto como lançamento automatizado. Lançamentos automatizados realizados por sistemas não indicam na base de dados de input uma area_depto de origem.
**Efeito de aumentar:** nao aplicavel (token categorico nominal).
**Efeito de diminuir:** nao aplicavel.
**Premissa subjacente:** categorias faltantes ou vazias devem convergir para um identificador unico e estavel para evitar inconsistencias de codificacao.
**Referencia (ABNT):**
> TENSORFLOW. tf.keras.layers.TextVectorization. TensorFlow API Docs, 2024. Disponivel em: <https://www.tensorflow.org/api_docs/python/tf/keras/layers/TextVectorization>. Acesso em: 15 mar. 2026. (Uso de token especial para vocabulario com categorias fora do conjunto observado.)

#### ENSEMBLER_MIN_MODELS = 4
**Intuicao:** define o quorum minimo de votos de modelos para considerar uma chave como candidata no consolidado do ensemble.
**Efeito de aumentar:** regra mais estrita, reduz falsos positivos e pode aumentar falsos negativos.
**Efeito de diminuir:** regra mais permissiva, aumenta cobertura e pode elevar falsos positivos.
**Premissa subjacente:** consenso de pelo menos 4 detectores representa sinal suficiente para triagem inicial no dominio atual.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.VotingClassifier. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html>. Acesso em: 15 mar. 2026. (Base conceitual de regra de voto majoritario; valor 4 e decisao de dominio do projeto.)

#### TOTALLY_ATYPICAL = True
**Intuicao:** habilita filtro adicional no ensembler para manter apenas grupos de lançamentos atípicos onde todos os registros de um mesmo documento contábel tenham atendidod ao criterio de sinalização de atipicidade.
**Efeito de aumentar:** nao aplicavel (booleano); quando habilitado, aumenta rigor do filtro por grupo.
**Efeito de diminuir:** nao aplicavel; quando desabilitado, preserva maior volume de grupos candidatos.
**Premissa subjacente:** no uso atual, a triagem prioriza grupos totalmente consistentes com sinal atipico para reduzir ruido operacional.
**Referencia (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.VotingClassifier. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html>. Acesso em: 15 mar. 2026. (Referencia de mecanismo de voto; esta regra especifica de grupo e customizacao local em src/ensembler.py.)

#### ENSEMBLER_ENABLE_DEGREE_PERCENTILES = True
**Intuicao:** habilita a camada analitica de percentis dos graus por modelo para ordenacao e desempate de casos.
**Efeito de aumentar:** nao aplicavel (booleano); habilitado adiciona colunas percentuais sem alterar voto binario.
**Efeito de diminuir:** nao aplicavel; desabilitado simplifica output, mas perde comparacao relativa intra-modelo.
**Premissa subjacente:** percentis facilitam leitura operacional dos scores, especialmente quando escalas de degree diferem entre modelos.
**Referencia (ABNT):**
> NUMPY DEVELOPERS. numpy.percentile. NumPy Reference, 2025. Disponivel em: <https://numpy.org/doc/stable/reference/generated/numpy.percentile.html>. Acesso em: 15 mar. 2026.

### Como modificar com seguranca
- EMBEDDING_DIM: requer retreino do autoencoder e reexecucao dos modelos que dependem dos dicts gerados por ele.
- FEATURE_ABS_CLIP: requer reexecucao dos scripts/modelos que aplicam clip numerico (ex.: analyze_contamination, train_embedding_ik, autoencoder).
- OOV_TOKEN e AUTO_TOKEN: requer regenerar dicionarios e reexecutar modelos que usam embeddings categoricos para evitar incompatibilidade de chaves.
- ENSEMBLER_MIN_MODELS, TOTALLY_ATYPICAL e ENSEMBLER_ENABLE_DEGREE_PERCENTILES: exigem apenas reexecucao de src/ensembler.py (sem retreino dos modelos base).
