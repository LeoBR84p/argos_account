# contabil

Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.venv\Scripts\activate

1) ajustar src/config.py
    > START_TRAIN + END_TRAIN
    > START_SCORE + END_SCORE
    > ajustar CONTAMINATION em todos os modelos (exceto redes neurais): sugestão inicial 0.0025

2) executar ingestion.py
    > Transforma informações do sqlite em parquet

        - python src/ingestion.py

3) executar features.py

        - python src/features.py 

4) analisar tamanho dos embeddings categóricos -

        - python src/analyze_embedding.py

    > observar recomendação no output IK_EMBEDDING_DIM
    > alterar arquivo em src/analyze/embedding_decisions_template_DATA_HORA.json

        - analyst: seu LOGIN
        - decision_data: data
        - justification: nova execução do modelo (ou outro texto desejado)
        - approved: alterar para true
        "ik_embedding_dim": X, (já vem preenchido com a sugestão)

    > rodar comando para gravar decisão

        - python src/set_embedding.py (escolher os arquivos com a data correta)

5) treinar os embeddings

    > rodar comando

        - python src/train_embedding_ik.py

6) executar plano de contas

        - python src/general_ledger.py

7) rodar modelo de sanidade - benford

        - python src/models/_benford.py

8) rodar modelos de distribuição e distância, dependentes de contamination (ordem sugerida: iqr, mcd, copod, gmm, ecod, isoforest, hbos, benfordregression, kdeadaptive, knn, eif, lof, fastabod )

        - python src/models/_iqr.py
        - python src/models/_mcd.py
        - python src/models/_copod.py
        - python src/models/_gmm.py
        - python src/models/_ecod.py
        - python src/models/_isoforest.py
        - python src/models/_hbos.py
        - python src/models/_benfordregression.py
        - python src/models/_kdeadaptive.py
        - python src/models/_knn.py
        - python src/models/_eif.py
        - python src/models/_lof.py
        - python src/models/_fastabod.py

9) Analisar contamination

        - python src/analyze_contamination.py

    > Verificar src/analyze/contamination_elbow_report_DATA_HORA.html
    Sugestão de usar a mediana dos valores de contamination, excluindo modelos que não convergiram (pode ocorrer com KDE e KNN pode ficar near cap)

    > Preencher src/analyze/contamination_decisions_template_DATA_HORA.json
        - analyst: seu LOGIN
        - decision_date: data
        - justification: medianda dos valores de contamination
        - approved: alterar para true
        "contamination_new": valor em float sem aspas

        - python src/set_contamination.py
        > escolher os arquivos corretos e confirmar

10) Rodar novamente os modelos que usam contamination (exceto iqr, benford e redes neurais)

        - python src/models/_mcd.py
        - python src/models/_copod.py
        - python src/models/_gmm.py
        - python src/models/_ecod.py
        - python src/models/_isoforest.py
        - python src/models/_hbos.py
        - python src/models/_benfordregression.py
        - python src/models/_kdeadaptive.py
        - python src/models/_knn.py
        - python src/models/_eif.py
        - python src/models/_lof.py
        - python src/models/_fastabod.py

11) Rodar as redes neurais

        - python src/models/_autoencoder.py
        - python src/models/_tcnautoencoder.py

12) Gerar conjunto de registros para analise com IA (opcional)

        - python outcome_reader.py

13) Analise com IA

    > Inserir login e senha da rede para conexão AWS, além de escolher o arquivo correto de input

        - python src/proxy.py --run "python src/analyze_ia.py"
