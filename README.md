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
    > alterar arquivo em output/analyze/embedding_decisions_template_DATA_HORA.json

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

9) Rodar as redes neurais

        - python src/models/_autoencoder.py
        - python src/models/_tcnautoencoder.py
  
10) Analisar contamination

        - python src/analyze_contamination.py

    > Verificar output/analyze/contamination_elbow_report_DATA_HORA.html
    Sugestão de usar a mediana dos valores de contamination, excluindo modelos que não convergiram (pode ocorrer com KDE e KNN pode ficar near cap)
    > Preencher output/analyze/contamination_decisions_template_DATA_HORA.json
        - analyst: seu LOGIN
        - decision_date: data
        - justification: medianda dos valores de contamination
        - approved: alterar para true
        "contamination_new": valor em float sem aspas

        - python src/set_contamination.py
        > escolher os arquivos corretos e confirmar

11) Rodar novamente os modelos que usam contamination (exceto iqr, benford e redes neurais)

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

12) Analisar probabilidades conjuntas de erro e acerto de cada modelo Wi, Peso em K e ScoreR

    > Wi é a chance estimada do modelo acertar (encontrar uma atipicidade)
    > Peso em k é a chance do modelo falhar (modelo não encontrar uma atipicidade), não confundir com Falso Positivo
    > O valor k indica, em uma votação cega (sem saber qual modelo está votando, mas assumindo um mínimo de 5 e na certeza de que 1 modelo subótimo vota) qual seria o número de modelos necessários para garantir 99% e 99,99% de certeza de que dados documentos contábeis são uma anomalia
    > O valor k é calibrado como uma taxa estimada de erro/novelty, que é um fator phi revisado humanamente (Human in the loop). O projeto foi iniciado com uma taxa de erro = 0,25 e novelty =0,75 (ou seja, após aplicação piloto, 75% dos valores atípicos foram assumidos como alterações legítimas de comportamento que não indicam erro). Ao longo do tempo, com a aplicação do método, uma matriz de confusão deve ser produzida, permitindo a atualização do fator phi e ajuste.
    > O resultado dessa análise é informativo.

        - python src/probability.py
        - python src/probability.py --only-prints

    > phi = fracao dos documentos (no_doc) enviados a revisao que se confirmam como erro real
      (phi = 0,25: de cada 4 documentos revisados, 1 e erro). Durante o piloto e estimado do registro
      de revisoes com prior Beta(1, 3): phi = (erros + 1) / (revisados + 4), que vale 0,25 sem revisoes.
      phi multiplica o ScoreR de todos os documentos por igual: nao muda quais documentos sao
      selecionados nem a ordem entre eles, apenas o percentual exibido.
    > Registrar cada revisao em input/revisoes/revisoes_piloto.csv (separador ';'):
        no_doc;erro;data_revisao;analista;observacao
      erro = 1/0, sim/nao ou erro/legitimo; vazio = pendente; no_doc repetido vale a revisao mais recente.

        - python src/phi_estimator.py --init      (cria o registro vazio)
        - python src/phi_estimator.py             (mostra phi atual e intervalo de 90%)
        - --phi <valor> em probability.py/outcome_reader.py sobrescreve a estimativa

13) Gerar conjunto de registros para analise com IA (opcional)

    > ScoreR é a chance de um determinado registro ser o não um erro, dados os modelos que o apontaram.

        - python src/outcome_reader.py
        - python src/outcome_reader.py --only-prints

14) Analise com IA

                > Definir token AWS no arquivo .env.local na raiz do projeto
                        AWS_BEARER_TOKEN_BEDROC=seu_token_aqui
                > Inserir login e senha da rede para conexão AWS, além de escolher o arquivo correto de input

        - python src/proxy.py --run "python src/analyze_ia.py"

15) Rodar apenas o score (inferencia) com artefatos de um treino anterior

    > Todos os modelos dos passos 8, 9 e 11 aceitam a flag --score-only. Nesse modo o script
      nao le painel_train/painel_test, nao treina e nao altera nada em model_artifacts/:
      carrega <modelo>.joblib|.pt + <modelo>_meta.json (e os dicionarios de embedding/dict_iqr),
      pontua apenas painel_score e grava output/<modelo>.csv|.parquet e os logs.
    > Pre-requisito: o artefato precisa ter sido gerado por um treino com a versao atual do codigo
      (meta.json com score_only_schema_version >= 1, global_avg/global_median e threshold). Artefato
      antigo gera erro pedindo retreino. Rode um treino completo uma vez antes de usar o modo.
    > O painel_score deve ter sido gerado com o mesmo ruler.json/dict_iqr.json e os mesmos
      dicionarios IK do treino (nao reexecute features.py/train_embedding_ik.py entre o treino e o score).
    > IQR nao possui treino neste modulo (usa dict_iqr.json); a flag e aceita por paridade.
    > Autoencoder/TCN: o background do SHAP e persistido no .pt; se ausente (artefato antigo) e
      painel_train existir, e reconstruido; caso contrario o SHAP e pulado com aviso.

        - python src/models/_iqr.py --score-only
        - python src/models/_mcd.py --score-only
        - python src/models/_copod.py --score-only
        - python src/models/_gmm.py --score-only
        - python src/models/_ecod.py --score-only
        - python src/models/_isoforest.py --score-only
        - python src/models/_hbos.py --score-only
        - python src/models/_benfordregression.py --score-only
        - python src/models/_kdeadaptive.py --score-only
        - python src/models/_knn.py --score-only
        - python src/models/_eif.py --score-only
        - python src/models/_lof.py --score-only
        - python src/models/_fastabod.py --score-only
        - python src/models/_autoencoder.py --score-only
        - python src/models/_tcnautoencoder.py --score-only

16) Execucao paralela / orquestrada (src/run_pipeline.py)

    > Roda os scripts em processos separados, cada um gerando seus artefatos e outputs como hoje.
      Default para a maquina alvo (4 nucleos / 8 threads / 16 GB): 2 processos x 2 threads
      (CONTABIL_N_JOBS, OMP/OPENBLAS/MKL_NUM_THREADS e LOKY_MAX_CPU_COUNT sao definidos por processo).
      Logs individuais em log/run/<timestamp>/<script>.log e resumo em summary.json.

        - python src/run_pipeline.py plan                                  (mostra o plano)
        - python src/run_pipeline.py models                                (15 modelos, 2x2)
        - python src/run_pipeline.py models --score-only                   (so inferencia)
        - python src/run_pipeline.py models --models lof,knn --workers 1 --threads-per-worker 4
        - python src/run_pipeline.py full                                  (ingestion -> ... -> outcome_reader)
        - python src/run_pipeline.py full --from models --to analyze_contamination
        - python src/run_pipeline.py full --decisions-embedding <json> --decisions-contamination <json>

    > As etapas set_embedding e set_contamination exigem decisao humana: sem --decisions-* o modo full
      para antes delas com instrucoes. Modelos que precisam dos dicionarios IK (isoforest, eif, knn, lof)
      falham cedo se dict_account_ik.json/dict_unit_ik.json nao existirem.

17) Extra

    > Executar testes
        - python -m pytest --cov=src --cov-branch
