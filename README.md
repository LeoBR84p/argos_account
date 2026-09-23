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

    > Os graus sao calculados nos DADOS DE AJUSTE dos modelos (painel_train + painel_test), nunca no
      painel_score (que nem precisa existir): no pyod, contamination e a fracao de outliers do treino e o
      threshold e o quantil 1-contamination dos graus de treino. Acima de CONTAMINATION_ANALYSIS_MAX_ROWS
      (config.py, 1_000_000) amostram-se unidades (conta, area, mes) inteiras com RANDOM_SEED; o JSON e o
      HTML registram source_panels, linhas e amostragem.
    > Usa os dicionarios IK (dict_account_ik.json/dict_unit_ik.json, os mesmos do treino de isoforest,
      eif, knn e lof) e os scalers persistidos nos artefatos; os dicionarios do autoencoder nao sao usados.
    > Verificar output/analyze/contamination_elbow_report_DATA_HORA.html
      O cotovelo e o primeiro pico proeminente do log(delta) entre percentis da cauda (vale de densidade
      entre o corpo e um grupo de anomalias). Cauda sem grupo separado nao gera candidato: o modelo aparece
      como "fallback" e o template deixa contamination_new vazio (o analista decide).
    Sugestão de usar a mediana dos valores de contamination, excluindo modelos em fallback
    > Preencher output/analyze/contamination_decisions_template_DATA_HORA.json
        - analyst: seu LOGIN
        - decision_date: ja vem com a data de geracao do template (AAAA-MM-DD); atualize para a data da
          decisao (campo informativo, registrado no audit)
        - justification: mediana dos valores de contamination
        - approved: alterar para true
        "contamination_new": valor em float sem aspas (NaN/Infinity sao rejeitados)

        - python src/set_contamination.py
        > escolher os arquivos corretos e confirmar
    > set_contamination.py regenera src/config.json. Se editar src/config.py a mao, rode
        - python src/convert_config2json.py
      (probability.py recusa um config.json dessincronizado do config.py)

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

    > Wi é a fração dos documentos totalmente atípicos do modelo que foram confirmados por pelo menos um outro
      modelo (concordância com o consenso, não precisão confirmada por revisão)
    > Peso em k = 1 - Wi, lido como chance do modelo falhar; não confundir com Falso Positivo
    > A coluna "1-Cmed/taxa" (antes "P(FP|Alerta)") é max(0, 1 - contamination média / taxa de atípicos do
      modelo): uma razão de contaminations, não uma probabilidade de falso positivo
    > k para 99%/99,99% sem meta atingível com os modelos disponíveis aparece como "inatingivel"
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
          (sem --phi, o padrao e o phi estimado do registro de revisoes; 0,25 sem revisoes)

13) Gerar conjunto de registros para analise com IA (opcional)

    > ScoreR é a chance de um determinado documento (emp, no_doc) ser ou não um erro, dados os modelos que o
      apontaram (phi padrão = estimado do registro de revisões; --phi sobrescreve).
    > Limitação conhecida (redesenho pendente do piloto): com k = 14 quase todos os modelos votam em cada
      documento exportado e o ScoreR fica praticamente constante (~phi); Wi mede concordância, não precisão.
    > Documento = (emp, no_doc); os outputs dos modelos sao lidos do .parquet (o .csv so sem parquet) e um
      modelo sem output conta como zero alertas, com aviso. score_r_pct sai no CSV com ponto decimal (18.75).

        - python src/outcome_reader.py
        - python src/outcome_reader.py --only-prints

14) Analise com IA

                > Definir token AWS no arquivo .env.local na raiz do projeto
                        AWS_BEARER_TOKEN_BEDROC=seu_token_aqui
                > Inserir login e senha da rede para conexão AWS, além de escolher o arquivo correto de input
                > A senha é pedida sem eco (ou lida de PROXY_PASSWORD); --password está deprecado. O comando de
                  --run roda sem shell e só ele recebe as credenciais; --persist grava apenas host:porta (sem senha)

        - python src/proxy.py --run "python src/analyze_ia.py"

15) Treino e score apartados (--train-only / --score-only)

    > Todos os modelos dos passos 8, 9 e 11 (e o Benford) aceitam --train-only: treina e grava
      model_artifacts/ sem ler painel_score e sem gravar output. Sem flag, o script roda o treino e em
      seguida o mesmo score do --score-only (train-only + score-only = execucao padrao).
    > O treino nao depende do periodo de score: mudar START_SCORE/END_SCORE nao exige retreino.
      O KDE pontua por (conta, area, mes): pontuar 6 meses de uma vez = 6 scores mensais.


    > Todos os modelos dos passos 8, 9 e 11 aceitam a flag --score-only. Nesse modo o script
      nao le painel_train/painel_test, nao treina e nao altera nada em model_artifacts/:
      carrega <modelo>.joblib|.pt + <modelo>_meta.json (e os dicionarios de embedding/dict_iqr),
      pontua apenas painel_score e grava output/<modelo>.csv|.parquet e os logs.
    > Pre-requisito: o artefato precisa ter sido gerado por um treino com a versao atual do codigo
      (score_only_schema_version do meta igual ao do codigo). Artefato antigo gera erro pedindo retreino. Rode um treino completo uma vez antes de usar o modo.
    > O painel_score deve ter sido gerado com o mesmo ruler.json/dict_iqr.json e os mesmos
      dicionarios IK do treino (nao reexecute features.py/train_embedding_ik.py entre o treino e o score).
    > IQR nao possui treino neste modulo (usa dict_iqr.json); as flags sao aceitas por paridade
      (--train-only e no-op).
    > Autoencoder/TCN: o background do SHAP e persistido no .pt.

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

        - python src/run_pipeline.py full --from set_contamination --decisions-contamination <json>
        - python src/run_pipeline.py full --score-only                     (pula analyze/set_contamination e models_rescore)
        - python src/run_pipeline.py models --train-only                   (so treino, sem painel_score)
        - python src/run_pipeline.py full --train-only                     (pula probability e outcome_reader)

    > As etapas set_embedding e set_contamination exigem decisao humana: sem --decisions-* o modo full
      para antes delas com instrucoes. Quando o proprio full roda analyze_contamination, a decisao precisa
      apontar (_metadata.analysis_file) para a analise gerada nessa execucao; senao a execucao para antes
      de set_contamination: preencha o template novo e retome com --from set_contamination.
      Modelos que precisam dos dicionarios IK (isoforest, eif, knn, lof) falham cedo se
      dict_account_ik.json/dict_unit_ik.json nao existirem.
    > Com --score-only o full pula analyze_contamination, set_contamination e models_rescore (mudar
      contamination exige retreino). analyze_contamination escolhe a contamination nos dados de ajuste
      (painel_train + painel_test), nunca no painel_score. summary.json e o evento no pipeline_log sao gravados tambem em falha.

17) Extra

    > Executar testes
        - python -m pytest --cov=src --cov-branch
      O conftest.py aponta CONTABIL_RUNTIME_ROOT para um diretorio temporario: os testes nao gravam em
      log/, output/ nem model_artifacts/ do repositorio.
