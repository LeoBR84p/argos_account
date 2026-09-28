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

8) Treinar os modelos de distribuição e distância, sem score (ordem sugerida: iqr, mcd, copod, gmm, ecod, isoforest, hbos, benfordregression, kdeadaptive, knn, eif, lof, fastabod )

    > Fluxo: treino (sem score) -> analise de contamination -> set_contamination -> recalibracao (sem
      retreino) -> score -> probability -> outcome_reader. Contamination nao entra no ajuste de nenhum
      modelo: so define o limite de decisao (quantil de uma distribuicao de graus de referencia gravada no
      artefato). Por isso mudar contamination NUNCA exige retreino: basta --recalibrate e --score-only.
    > O Benford (passo 7) pode rodar com --train-only; o score dele entra no passo 12.

    > --train-only: treina e grava model_artifacts/ (inclusive a distribuicao de referencia do limite,
      payload["recalibration"]), sem ler painel_score e sem gravar output. IQR nao treina (no-op).

        - python src/models/_iqr.py --train-only
        - python src/models/_mcd.py --train-only
        - python src/models/_copod.py --train-only
        - python src/models/_gmm.py --train-only
        - python src/models/_ecod.py --train-only
        - python src/models/_isoforest.py --train-only
        - python src/models/_hbos.py --train-only
        - python src/models/_benfordregression.py --train-only
        - python src/models/_kdeadaptive.py --train-only
        - python src/models/_knn.py --train-only
        - python src/models/_eif.py --train-only
        - python src/models/_lof.py --train-only
        - python src/models/_fastabod.py --train-only

9) Treinar as redes neurais, sem score (nao usam contamination)

        - python src/models/_autoencoder.py --train-only
        - python src/models/_tcnautoencoder.py --train-only

10) Analisar contamination

        - python src/analyze_contamination.py

    > Os graus analisados sao a distribuicao de referencia persistida no treino de cada modelo
      (payload["recalibration"]["reference"] do .joblib): a mesma da qual o limite sai como quantil
      1-contamination (graus de treino; kdeadaptive: unidades do painel_test sob o KDE auxiliar;
      benfordregression: degree K-fold). Nenhum painel e lido e nada e repontuado (roda em segundos).
    > Artefato treinado com versao anterior do codigo (sem "recalibration") gera erro pedindo retreino
      (passo 8 com --train-only).
    > Verificar output/analyze/contamination_elbow_report_DATA_HORA.html
      O cotovelo e o primeiro pico proeminente do log(delta) entre percentis da cauda (vale de densidade
      entre o corpo e um grupo de anomalias). Cauda sem grupo separado nao gera candidato: o modelo aparece
      como "fallback" e o template deixa contamination_new vazio (o analista decide).
      O relatorio mostra, por modelo, a regra do limite, a distribuicao usada, a contamination gravada no
      artefato e avisa quando o config difere dela (recalibracao pendente).
    Sugestão de usar a mediana dos valores de contamination, excluindo modelos em fallback
    > Um modelo so: python src/analyze_contamination_single.py --model <nome ou indice>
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

11) Recalibrar os modelos que usam contamination (sem retreino)

    > --recalibrate le so o artefato (nenhum painel), recalcula o limite com a contamination ATUAL do
      config a partir da distribuicao de referencia e regrava payload e meta (meta.recalibration_history).
      Contamination igual a do artefato: nada muda. Depois dele o --score-only nao avisa mais divergencia de
      contamination. iqr, benford e redes neurais aceitam a flag como no-op.

        - python src/models/_mcd.py --recalibrate
        - python src/models/_copod.py --recalibrate
        - python src/models/_gmm.py --recalibrate
        - python src/models/_ecod.py --recalibrate
        - python src/models/_isoforest.py --recalibrate
        - python src/models/_hbos.py --recalibrate
        - python src/models/_benfordregression.py --recalibrate
        - python src/models/_kdeadaptive.py --recalibrate
        - python src/models/_knn.py --recalibrate
        - python src/models/_eif.py --recalibrate
        - python src/models/_lof.py --recalibrate
        - python src/models/_fastabod.py --recalibrate

      ou, em paralelo: python src/run_pipeline.py models --recalibrate

12) Pontuar o periodo de score (todos os modelos + Benford)

        - python src/models/_benford.py --score-only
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

      ou, em paralelo: python src/run_pipeline.py models --score-only (e o Benford a parte)

13) Analisar probabilidades conjuntas de erro e acerto de cada modelo Wi, Peso em K e ScoreR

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
        emp;no_doc;erro;data_revisao;analista;observacao
      erro = 1/0, sim/nao ou erro/legitimo; vazio = pendente; documento = (emp, no_doc) (no_doc sozinho colide
      entre empresas; registro antigo sem emp funciona com aviso); documento repetido vale a revisao mais recente.

        - python src/phi_estimator.py --init      (cria o registro vazio)
        - python src/phi_estimator.py             (mostra phi atual e intervalo de 90%)
        - --phi <valor> em probability.py/outcome_reader.py sobrescreve a estimativa
          (sem --phi, o padrao e o phi estimado do registro de revisoes; 0,25 sem revisoes)

14) Gerar conjunto de registros para analise com IA (opcional)

    > ScoreR é a chance de um determinado documento (emp, no_doc) ser ou não um erro, dados os modelos que o
      apontaram (phi padrão = estimado do registro de revisões; --phi sobrescreve).
    > Limitação conhecida (redesenho pendente do piloto): com k = 14 quase todos os modelos votam em cada
      documento exportado e o ScoreR fica praticamente constante (~phi); Wi mede concordância, não precisão.
    > Documento = (emp, no_doc); os outputs dos modelos sao lidos do .parquet (o .csv so sem parquet) e um
      modelo sem output conta como zero alertas, com aviso. score_r_pct sai no CSV com ponto decimal (18.75).

        - python src/outcome_reader.py
        - python src/outcome_reader.py --only-prints

15) Analise com IA

                > Definir token AWS no arquivo .env.local na raiz do projeto
                        AWS_BEARER_TOKEN_BEDROC=seu_token_aqui
                > Inserir login e senha da rede para conexão AWS, além de escolher o arquivo correto de input
                > A senha é pedida sem eco (ou lida de PROXY_PASSWORD); --password está deprecado. O comando de
                  --run roda sem shell e só ele recebe as credenciais; --persist grava apenas host:porta (sem senha)

        - python src/proxy.py --run "python src/analyze_ia.py"

    > Depois do analyze_ia, o xlsx para a equipe (uma linha por lancamento; campos do razao lidos do SQLite pelos
      ids do relatorio; nome_conta do general_ledger por emp, ano e no_conta completo):

        - python src/export_xlsx.py            (gera output/relatorio_<periodo>.xlsx)

16) Modos dos scripts de modelo (--train-only / --recalibrate / --score-only)

    > Sem flag, o script roda o treino e em seguida o mesmo score do --score-only
      (train-only + score-only = execucao padrao). As tres flags sao mutuamente exclusivas.
    > --train-only: treina e grava model_artifacts/ sem ler painel_score e sem gravar output. O treino
      nao depende do periodo de score: mudar START_SCORE/END_SCORE nao exige retreino.
      O KDE pontua por (conta, area, mes): pontuar 6 meses de uma vez = 6 scores mensais.
    > --recalibrate (12 modelos com contamination): recalcula o limite com a contamination atual do
      config a partir da distribuicao de referencia persistida no treino, sem ler paineis, sem pontuar e
      sem retreinar; regrava payload e meta. Artefato sem essa distribuicao (treinado com versao anterior
      do codigo) gera erro pedindo retreino. iqr, benford, autoencoder e tcnautoencoder: no-op.
    > Mudar contamination NAO exige retreino: set_contamination (ou editar config.py +
      convert_config2json.py) -> --recalibrate -> --score-only.
    > --score-only: nao le painel_train/painel_test, nao treina e nao altera nada em model_artifacts/:
      carrega <modelo>.joblib|.pt + <modelo>_meta.json (e os dicionarios de embedding/dict_iqr),
      pontua apenas painel_score e grava output/<modelo>.csv|.parquet e os logs.
    > Pre-requisito: o artefato precisa ter sido gerado por um treino com a versao atual do codigo
      (score_only_schema_version do meta igual ao do codigo). Artefato antigo gera erro pedindo retreino. Rode um treino completo uma vez antes de usar o modo.
    > O painel_score deve ter sido gerado com o mesmo ruler.json/dict_iqr.json e os mesmos
      dicionarios IK do treino (nao reexecute features.py/train_embedding_ik.py entre o treino e o score).
    > IQR nao possui treino neste modulo (usa dict_iqr.json); as flags sao aceitas por paridade
      (--train-only e --recalibrate sao no-op).
    > Autoencoder/TCN: o background do SHAP e persistido no .pt.

17) Execucao paralela / orquestrada (src/run_pipeline.py)

    > Roda os scripts em processos separados, cada um gerando seus artefatos e outputs como hoje.
      Default para a maquina alvo (4 nucleos / 8 threads / 16 GB): 2 processos x 2 threads
      (CONTABIL_N_JOBS, OMP/OPENBLAS/MKL_NUM_THREADS e LOKY_MAX_CPU_COUNT sao definidos por processo).
      No score, lof e knn (vizinhos exatos) rodam depois dos demais, um por vez, com workers x threads (4) threads;
      no treino entram no pool (nao esperam o TCN).
      Logs individuais em log/run/<timestamp>/<script>.log e resumo em summary.json.
    > Etapas do full, na ordem (passos 2 a 14 acima):
        ingestion -> features -> analyze_embedding -> set_embedding -> train_embedding_ik ->
        general_ledger -> benford (--train-only) -> models (15 modelos, --train-only, sem score) ->
        analyze_contamination -> set_contamination -> recalibrate (12 modelos, --recalibrate, em paralelo
        com workers x threads processos de 1 thread) -> score (15 modelos --score-only + benford
        --score-only) -> probability -> outcome_reader

        - python src/run_pipeline.py plan                                  (mostra o plano)
        - python src/run_pipeline.py full                                  (ingestion -> ... -> outcome_reader)
        - python src/run_pipeline.py full --decisions-embedding <json>        (para no analyze_contamination; a decisao
          de contamination vem depois, com --from set_contamination --decisions-contamination <json>)
        - python src/run_pipeline.py full --from models --to analyze_contamination
        - python src/run_pipeline.py full --from set_contamination --decisions-contamination <json>
                                                                           (set -> recalibrate -> score -> ...)
        - python src/run_pipeline.py full --from recalibrate               (contamination mudada a mao: recalibra e pontua)
        - python src/run_pipeline.py full --score-only                     (so inferencia)
        - python src/run_pipeline.py full --train-only                     (ate recalibrate; pula score, probability e outcome_reader)
        - python src/run_pipeline.py models                                (15 modelos, treino + score, 2x2)
        - python src/run_pipeline.py models --train-only                   (so treino, sem painel_score)
        - python src/run_pipeline.py models --recalibrate                  (12 modelos, sem retreino)
        - python src/run_pipeline.py models --score-only                   (so inferencia)
        - python src/run_pipeline.py models --models lof,knn --workers 1 --threads-per-worker 4

    > As etapas set_embedding e set_contamination exigem decisao humana: sem --decisions-* o modo full
      para antes delas com instrucoes. Quando o proprio full roda analyze_contamination, a decisao precisa
      apontar (_metadata.analysis_file) para a analise gerada nessa execucao; senao a execucao para antes
      de set_contamination: preencha o template novo e retome com --from set_contamination (o treino nao
      e refeito: seguem recalibrate e score).
      Modelos que precisam dos dicionarios IK (isoforest, eif, knn, lof) falham cedo se
      dict_account_ik.json/dict_unit_ik.json nao existirem.
    > Com --score-only o full so faz inferencia: pula analyze_embedding, set_embedding,
      train_embedding_ik, benford/models (treino), analyze_contamination, set_contamination e
      recalibrate; features roda so o build_score. Com --train-only o full vai ate recalibrate e pula
      score, probability e outcome_reader (nenhuma etapa exige painel_score); depois,
      full --score-only (ou --from score) gera os outputs.
    > Treino nao exige painel_score; analyze_contamination e recalibrate leem so os artefatos dos modelos;
      so a etapa score exige painel_score (e o razao bruto, pelo Benford). --recalibrate so vale no modo
      models. summary.json e o evento no pipeline_log sao gravados tambem em falha.

18) Extra

    > Executar testes
        - python -m pytest --cov=src --cov-branch
      O conftest.py aponta CONTABIL_RUNTIME_ROOT para um diretorio temporario: os testes nao gravam em
      log/, output/ nem model_artifacts/ do repositorio.
