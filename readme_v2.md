# Argos Account: passo a passo de execução (v2)

Fluxo com treino e score separados, e contamination ajustada sem retreino:

```
ingestão -> features -> embeddings -> plano de contas -> Benford (treino)
-> treino dos 15 modelos (sem score) -> análise de contamination -> decisão de contamination
-> recalibração (sem retreino) -> score (15 modelos + Benford) -> probability -> outcome_reader
```

Princípios:
- O **treino** lê só `painel_train` e `painel_test`. Ele nunca lê o `painel_score` e não grava output.
- O **score** lê só os artefatos do treino (`model_artifacts/`) e o `painel_score`. Ele nunca altera `model_artifacts/`.
- A **contamination** não entra no ajuste de nenhum modelo. Ela só define o limite de atípico: o quantil (1 − contamination) dos graus que o modelo deu no treino, que ficam guardados no artefato. Mudar a contamination exige recalibrar e pontuar, nunca retreinar.

Todos os comandos rodam na raiz do projeto, com o `.venv` ativo.

---

## 0. Configuração (`src/config.py`)

```python
START_TRAIN = "2024-01-01"   # início do treino
END_TRAIN   = "2025-12-31"   # fim do treino
START_SCORE = "2026-01-01"   # início do período a pontuar
END_SCORE   = "2026-06-30"   # fim do período a pontuar
```

| Parâmetro | O que faz |
|---|---|
| `TEST_HOLDOUT_MONTHS = 3` | Os últimos 3 meses do treino viram o `painel_test`. O modelo final é treinado com treino + teste; o teste também serve para os diagnósticos fora da amostra e para calibrar o KDE. |
| `FEATURE_HISTORY_LOOKBACK_DAYS = 365` | A ingestão também extrai o histórico anterior ao treino. Ele serve só para calcular `dias_ultimo`, `e_primeiro` e `log1p_var_median_3m`, sem entrar em nenhum painel. Se faltar histórico, só o começo do treino fica um pouco menos preciso. |
| `<MODELO>_CONTAMINATION` | Fração esperada de atípicos por modelo. Ajuste pelos passos 7 e 8, não à mão. |

Depois de editar o `config.py` à mão, regenere o JSON (o `probability.py` recusa um JSON dessincronizado):

```
python src/convert_config2json.py
```

---

## Opção A: pipeline orquestrado (`run_pipeline.py`)

Por padrão roda 2 processos × 2 threads, adequado para 4 núcleos e 16 GB. No score, LOF e kNN rodam depois dos demais, um por vez, com as 4 threads, porque o custo deles cresce com o número de threads; no treino entram no pool normal, para não esperarem o TCN. Depois de uma falha, os modelos ainda não iniciados são cancelados e os em execução são interrompidos (a menos que use `--continue-on-error`). Cada execução grava os logs por script e um `summary.json` em `log/run/<data_hora>/`.

### A1. Até a primeira decisão (embeddings)

```
python src/run_pipeline.py full --to analyze_embedding
```
Roda a ingestão, as features (gera `painel_train`, `painel_test` e `painel_score`) e a análise do tamanho dos embeddings. Preencha a decisão (ver passo 3 da opção B).

### A2. Embeddings, Benford, treino e análise de contamination

```
python src/run_pipeline.py full --from set_embedding --to analyze_contamination --decisions-embedding embedding_decisions_template_<data_hora>.json
```
Grava a decisão de embeddings, treina os embeddings, gera o plano de contas, treina o Benford (`--train-only`) e os 15 modelos (`--train-only`, sem score) e roda a análise de contamination. O arquivo de decisão pode ser informado só pelo nome: ele é procurado em `output/analyze/`.

### A3. Decisão de contamination, recalibração, score e resultados

```
python src/run_pipeline.py full --from set_contamination --decisions-contamination contamination_decisions_template_<data_hora>.json
```
Grava a contamination no config, recalibra os 12 modelos que a usam (segundos, sem retreino), pontua o período de score (15 modelos + Benford) e roda `probability` e `outcome_reader`.

### Outros usos

| Comando | Para quê |
|---|---|
| `python src/run_pipeline.py plan` | Mostra o plano sem executar. |
| `python src/run_pipeline.py models --train-only` | Treina só os modelos (não exige o `painel_score`). |
| `python src/run_pipeline.py models --recalibrate` | Recalcula o limite dos 12 modelos com a contamination atual do config. |
| `python src/run_pipeline.py models --score-only` | Pontua com os artefatos existentes. |
| `python src/run_pipeline.py models --models lof,knn --workers 1 --threads-per-worker 4` | Roda só alguns modelos, com outro paralelismo. |
| `python src/run_pipeline.py full --from recalibrate` | Depois de mudar a contamination à mão: recalibra, pontua e gera os resultados. |
| `python src/run_pipeline.py full --score-only` | Só inferência (novo período): ingestão, features do score, plano de contas, score, probability e outcome_reader. Pula embeddings, treino, análise, decisão e recalibração. |
| `python src/run_pipeline.py full --train-only` | Vai até a recalibração; pula score, probability e outcome_reader. |
| `--continue-on-error` | Não interrompe quando um modelo falha. Sem ela, os modelos pendentes são cancelados. |
| `--from <etapa> --to <etapa>` | Roda um trecho. Etapas: `ingestion, features, analyze_embedding, set_embedding, train_embedding_ik, general_ledger, benford, models, analyze_contamination, set_contamination, recalibrate, score, probability, outcome_reader`. |

---

## Opção B: script a script

### 1. Ingestão

```
python src/ingestion.py
```
Lê a view `lanctos_with_area_and_nature` do SQLite em `input/` e grava o razão bruto em parquet. Período: de `START_TRAIN` menos o histórico até `END_SCORE`.

### 2. Features

```
python src/features.py
```
Gera `input/processed/painel_train`, `painel_test` e `painel_score`, a régua do montante (`model_artifacts/ruler.json`, média e desvio do treino winsorizado) e o `dict_iqr.json`.

### 3. Embeddings (decisão humana)

```
python src/analyze_embedding.py
```
Gera em `output/analyze/` a análise, o relatório e `embedding_decisions_template_<data_hora>.json`. Preencha o template:
- `analyst`: seu login;
- `justification`: texto livre;
- `approved`: `true`;
- `ik_embedding_dim`: já vem com a sugestão.

```
python src/set_embedding.py
python src/train_embedding_ik.py
```
O `set_embedding` grava a dimensão no config (no modo interativo, escolha os arquivos pela data). O `train_embedding_ik` gera `dict_account_ik.json` e `dict_unit_ik.json`.

### 4. Plano de contas

```
python src/general_ledger.py
```

### 5. Benford (treino)

```
python src/models/_benford.py --train-only
```
Grava a referência do período de treino em `model_artifacts/result_benford.json`.

### 6. Treino dos modelos (sem score)

```
python src/models/_iqr.py --train-only            (IQR não tem treino: não faz nada)
python src/models/_mcd.py --train-only
python src/models/_copod.py --train-only
python src/models/_gmm.py --train-only
python src/models/_ecod.py --train-only
python src/models/_isoforest.py --train-only
python src/models/_hbos.py --train-only
python src/models/_benfordregression.py --train-only
python src/models/_kdeadaptive.py --train-only
python src/models/_knn.py --train-only
python src/models/_eif.py --train-only
python src/models/_lof.py --train-only
python src/models/_fastabod.py --train-only
python src/models/_autoencoder.py --train-only
python src/models/_tcnautoencoder.py --train-only
```
Cada modelo grava `model_artifacts/<modelo>.joblib|.pt` e `<modelo>_meta.json`, inclusive a distribuição de graus de referência usada pela análise e pela recalibração. Em paralelo: `python src/run_pipeline.py models --train-only`.

### 7. Análise de contamination

```
python src/analyze_contamination.py
```
Lê a distribuição de referência guardada em cada artefato, sem ler painéis (roda em segundos). Gera em `output/analyze/`:
- `contamination_elbow_report_<data_hora>.html`: cotovelo por modelo, a regra do limite e um aviso quando o config difere do artefato. Modelo sem grupo de anomalias separado aparece como "fallback" e fica a critério do analista.
- `contamination_decisions_template_<data_hora>.json`: o template de decisão.

Para um modelo só: `python src/analyze_contamination_single.py --model <nome>`.

### 8. Decisão de contamination

Preencha o template:
- `analyst`: seu login;
- `decision_date`: data da decisão;
- `justification`: texto livre;
- `approved`: `true`;
- `contamination_new`: número, sem aspas.

```
python src/set_contamination.py
```
Grava no `config.py`, regenera o `config.json` e registra o audit. No fim, mostra os comandos de recalibração.

### 9. Recalibração (sem retreino)

```
python src/models/_mcd.py --recalibrate
python src/models/_copod.py --recalibrate
python src/models/_gmm.py --recalibrate
python src/models/_ecod.py --recalibrate
python src/models/_isoforest.py --recalibrate
python src/models/_hbos.py --recalibrate
python src/models/_benfordregression.py --recalibrate
python src/models/_kdeadaptive.py --recalibrate
python src/models/_knn.py --recalibrate
python src/models/_eif.py --recalibrate
python src/models/_lof.py --recalibrate
python src/models/_fastabod.py --recalibrate
```
Cada modelo lê só o próprio artefato e recalcula o limite com a contamination atual do config. Regrava payload e meta, com o histórico em `recalibration_history`. Se a contamination não mudou, não faz nada.
- IQR, Benford e os autoencoders não usam contamination: aceitam a flag sem fazer nada.
- Em paralelo: `python src/run_pipeline.py models --recalibrate`.

### 10. Score

```
python src/models/_benford.py --score-only
python src/models/_<modelo>.py --score-only        (os 15 modelos)
```
Pontua o `painel_score` com os artefatos e grava `output/<modelo>.parquet|.csv`. O Benford grava `output/benford.*` e `output/benford_score.json` (período de score comparado ao treino). Em paralelo: `python src/run_pipeline.py models --score-only`.

### 11. Resultados

```
python src/probability.py
python src/outcome_reader.py
```
Calcula Wi, k e ScoreR por documento `(emp, no_doc)`. Com `--only-prints`, só mostra o resumo.

φ (fração de documentos sinalizados que são erro real) vem das revisões em `input/revisoes/revisoes_piloto.csv`:
- `python src/phi_estimator.py --init` cria o registro vazio, com as colunas `emp;no_doc;erro;data_revisao;analista;observacao` (documento = empresa + número).
- `python src/phi_estimator.py` mostra o φ atual e o intervalo.
- Sem revisões, φ = 0,25. `--phi <valor>` em `probability.py` e `outcome_reader.py` sobrepõe a estimativa.

### 12. Análise com IA e planilha para a equipe

```
python src/outcome_reader.py --k <k>
python src/proxy.py --run "python src/analyze_ia.py"
python src/export_xlsx.py
```
- `outcome_reader --k` define quantos modelos precisam concordar para o documento ir à IA (veja a curva "cobertura cumulativa" que ele imprime).
- O `analyze_ia` usa o AWS Bedrock (token em `.env.local`: `AWS_BEARER_TOKEN_BEDROCK=...`) pelo proxy da rede e grava `output/analyze/analyze_ia_report_<periodo>.*`, com o motivo da LLM por documento.
- O `export_xlsx` gera `output/relatorio_<periodo>.xlsx`, uma linha por lançamento, com: id, emp, no_doc, data_lancto, data_entrada, unidade, tipo_doc, mont_mi, motivo_atipicidade_LLM, user, nome_user, area, lotacao, no_conta, nome_conta, descricao, conta_contrapartida e modelos_detectaram. Os campos do razão vêm da view do SQLite pelos ids; o nome da conta vem do plano de contas (mesmo emp e ano do lançamento; senão, o ano mais recente da conta).
- No `run_pipeline full`, a etapa `export_xlsx` roda no final e é pulada enquanto o `analyze_ia` não tiver rodado sobre o CSV atual.

---

## O que refazer em cada situação

| Situação | O que rodar |
|---|---|
| Novo período de score (mesmo treino) | Ajuste `START_SCORE`/`END_SCORE`; rode `python src/ingestion.py`, `python src/features.py --score-only` e os passos 10 e 11. Ou `python src/run_pipeline.py full --score-only`. |
| Mudar a contamination | Passos 7 a 11. Ou edite o config, rode `convert_config2json.py` e depois `python src/run_pipeline.py full --from recalibrate`. |
| Novo período de treino | Tudo, desde o passo 1. |
| Mudar parâmetros de modelo (exceto contamination) | Passo 6 para o modelo, depois os passos 7 a 11. |

Rodar 6 meses de uma vez ou mês a mês dá o mesmo resultado por linha: os limites são fixados no treino, o KDE pontua por (conta, área, mês) e o TCN usa como contexto as 23 linhas anteriores ao período de cada grupo (`input/processed/painel_score_context.parquet`, gerado pelo `features.py`). A exceção é o Benford, que por grupo precisa de 300 a 1000 lançamentos no período; com mais meses, menos grupos ficam "insuficiente".

O score usa os dicionários de embeddings do treino, e o `full --score-only` pula as etapas de embeddings. Contas e áreas que não existiam no treino caem no vetor OOV (desconhecido); o AE e o TCN têm esse vetor treinado para isso.

Não rode `features.py` sem `--score-only` nem `train_embedding_ik.py` entre o treino e o score: isso troca a régua e os dicionários e invalida os artefatos (o score falha com a mensagem pedindo retreino).

---

## Tempos de referência e recursos

Tempos observados em Ryzen 3 5400U, 16 GB, com treino de cerca de 20M linhas:

| Etapa | Tempo |
|---|---|
| LOF | Diagnóstico com amostras de 200k/250k. Score de 4,9M linhas: ~3h50 com 2 threads. |
| TCN | Até 20 épocas de 2M janelas sorteadas. |
| kNN, EIF | 1 a 1,5 h cada. |
| Demais modelos | Minutos. |

No `run_pipeline`, no score, LOF e kNN rodam sozinhos com 4 threads, depois dos demais modelos; no treino entram no pool. O total de threads é `--workers` × `--threads-per-worker`.
