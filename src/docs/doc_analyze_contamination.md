# doc_analyze_contamination.md

Última versão em: 25/09/2026

## 1. Identificação

- **Arquivo:** src/analyze_contamination.py
- **Tipo:** Análise de candidatos de contamination por heurística de cotovelos
- **Execução típica:** segundos a poucos minutos (so carrega os 12 artefatos; nenhum painel e lido e nada e repontuado).

## 2. Objetivo

Gerar recomendacoes assistidas (conservador/central/agressivo) de contamination para os 12 detectores com contamination, sem alteracao automática de config.

**Fonte dos graus: a distribuicao de referencia persistida no treino** (`source = "distribuicao de referencia persistida no treino"`). Em nenhum modelo a contamination entra no ajuste: ela so define o limite de decisao, que e o quantil `1 - contamination` de uma distribuicao de graus de referencia (graus de treino; no KDEAdaptive, unidades do painel_test sob o KDE auxiliar; na BenfordRegression, degree K-fold). Cada modelo grava essa distribuicao no payload (`payload["recalibration"]["reference"]`, schema 1, orientacao de atipico_degree: maior = mais atipico) e o modo `--recalibrate` do modelo recalcula o limite a partir dela. O cotovelo e procurado exatamente nessa distribuicao: a contamination escolhida aqui e aplicada com set_contamination + `<modelo> --recalibrate` (sem retreino) e depois `--score-only`.

Antes, a analise recarregava painel_train + painel_test, reconstruia as matrizes (dicionarios IK, scalers, cache `.npz`, amostragem por unidade, prefilter) e repontuava tudo com cada modelo, e a contamination escolhida exigia retreinar (models_rescore). Isso foi removido.

## 3. Metodologia

1. Valida que os 12 artefatos (`model_artifacts/<modelo>.joblib`) existem.
2. Para cada modelo (um por vez; o payload e liberado em seguida), le `payload["recalibration"]`:
    - sem a chave, com `schema_version` diferente de 1, sem `reference` ou com `reference` nao numerico -> `RecalibrationMissingError` (subclasse de RuntimeError) pedindo retreino (`python src/models/_<modelo>.py --train-only`). Os modelos sem recalibration sao reunidos num unico erro, antes de qualquer relatorio. Artefato legado com classes em `__main__` (EIF antigo) tambem pede retreino;
    - outras falhas (ex.: arquivo corrompido) ficam registradas por modelo (`error` no JSON/HTML) e o restante segue.
3. Escolhe a distribuicao analisada (secao 3.1) e a contamination do artefato (`payload.contamination`, senao `meta.contamination`, `recalibration.contamination`, `meta.parameters.contamination`, senao o config).
4. `threshold_current` = quantil `1 - c` da distribuicao analisada, com c = contamination do artefato (reproduz o limite gravado no treino ou no ultimo `--recalibrate`).
5. Detecta o cotovelo pelo primeiro pico proeminente do log(delta) entre percentis da cauda (secao 3.2) e produz os candidatos.
6. Se o config difere da contamination do artefato, o bloco do modelo recebe `artifact_config_mismatch_note` (rodar `--recalibrate` antes do `--score-only`).

### 3.1 Distribuicao analisada (a que define o limite final)

- Uma unica distribuicao em `reference` (ecod, copod, hbos, mcd, gmm, fastabod: `train`; isoforest, eif, knn, lof: `train_degree`) -> ela.
- Varias: a nomeada por `recalibration.primary_reference` (ou `reference_primary`, `threshold_reference`, `primary`), quando existir.
- **kdeadaptive** (mesma regra de `threshold_source` do modulo, ver `recalibration.rule`): `reference.holdout_score_raw` das unidades com modelo proprio (`~holdout_is_fallback`, finitas) quando ha >= `KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS` delas (`threshold_source = holdout_painel_test`); senao `reference.loo_score_raw` das unidades com modelo (`~loo_is_fallback`; todas, se nenhuma), o leave-one-out do modelo final (`loo_in_sample`). E a distribuicao do `threshold` principal; `threshold_global` e `thresholds_by_size` sao variantes por fallback/faixa de n_obs do mesmo score_raw.
- **benfordregression**: o degree K-fold final (primeira chave presente entre `final`, `threshold_final`, `degree`, `degree_oof`, `degree_final`, `oof_degree`); sem ele, reconstruido dos MADs 1d/2d (chaves com `1d`/`2d`) pela regra do modulo: `degree = mean(mad_1d/t1, mad_2d/t2)`, `t1/t2` = quantil `1 - c` (c do artefato), via `models._benfordregression._combined_degree`/`_quantile_threshold`. `threshold_final` e o quantil `1 - c` desse degree.
- Sem nenhum desses: a primeira chave de `reference` (registrado em `reference_selection`).

O JSON registra `reference_key`, `reference_selection`, `reference_keys` (nome -> n), `rule`, `holdout_keys` (graus do auxiliar persistidos para diagnostico) e `artifact_path`.

### 3.2 Racional do elbow (contamination)

O elbow e detectado so na cauda alta do score (95% a 99.99%, passo de 0.01 p.p.). `delta_i = score(p_{i+1}) - score(p_i)` e o inverso da densidade dos scores naquele percentil: um grupo de anomalias separado do corpo cria um vale de densidade, isto e, um PICO interno do log(delta) seguido de queda (nucleo do grupo). Uma cauda sem grupo separado (normal, exponencial, t) tem log(delta) monotono crescente, sem pico.

Passos:

1. `score(p)` para `p` em `[95.00, 95.01, ..., 99.99]`; `delta_i = max(score(p_{i+1}) - score(p_i), 0)`.
2. Deltas nulos (empates) sao levados a `1e-3 x mediana dos deltas positivos` antes do log. Mais da metade dos deltas nulos (score discreto, ex.: um score por grupo) -> sem candidato robusto (`degenerate_ties=true`).
3. `log(delta)` suavizado por gaussiana com `sigma = max(2, 20 / linhas por passo)` pontos (o nucleo cobre >= ~20 linhas; 2 pontos a partir de 200 mil linhas).
4. Ruido: `1.4826 x MAD(diff(log delta)) / sqrt(2)`, levado a escala da curva suavizada (dividido por `sqrt(2 sqrt(pi) sigma)`).
5. Picos do log(delta) suavizado (`scipy.signal.find_peaks`) com proeminencia `>= max(k x ruido, log(1.5))`; o candidato e o PRIMEIRO pico qualificado (menor percentil).
6. Localizacao: maior log(delta) BRUTO na janela de +-2 sigma do pico suavizado (sem o avanco que a suavizacao causaria). `delta_i` cobre o intervalo `[p_i, p_{i+1}]` e o cotovelo e a borda INFERIOR `p_i`: `contamination = (100 - p_i) / 100`. Com a regra `grau > quantil(1 - contamination)` o limite fica em `score(p_i)`, o topo do corpo, e o grupo inteiro acima do salto e sinalizado. Antes: argmax do log(delta) suavizado com sigma 2 e borda superior `p_{i+1}`, o que punha o limite um passo (0.01 p.p.) dentro do grupo (auditoria `elbow_bias.py`/`elbow_fix2.py`: 0.2% plantado em 1 milhao de linhas sinalizava 1.900 de 2.000; 0.2% em 200 mil, 380 de 400). O fallback (maior log(delta) suavizado) e os picos de `delta_stats.peaks` usam a mesma borda inferior; o grafico de log(delta) e plotado em `p_i`.

Sao produzidos tres candidatos:

- **conservador:** `k=7`;
- **central:** `k=5`;
- **agressivo:** `k=3`.

Calibragem em sinteticos (testes em `tests/test_analyze_contamination.py`): normal pura -> sem candidato robusto (fallback); com 200 mil linhas e grupo N(6, 0.7), 1%, 0.3% e 0.2% plantados -> exatamente 1.00%, 0.30% e 0.20%, sinalizando o grupo inteiro (antes da correcao da borda: 0.99%, 0.29% e 0.19%). Nos 50 casos da auditoria (`elbow_fix2.py`: 200 mil e 1 milhao de linhas, grupo N(8, 0.5) de 0.2% a 2%, 5 sementes), 47 sinalizam exatamente o grupo e 3 (com 1 milhao) sinalizam 100 linhas a mais (um passo de 0.01 p.p.); antes, 25 sinalizavam menos que o grupo e nenhum caso sinaliza menos agora. O metodo anterior (primeiro cruzamento do delta linear suavizado acima de mediana + k*MAD) marcava a propria cauda crescente da normal (0.5% a 1.2% sem nenhuma anomalia) e antecipava o salto pela suavizacao (1% plantado -> 1.3% a 1.4%).

Guardrails operacionais:

- contamination final e truncada para o intervalo `[0.0001, 0.10]`;
- sem pico robusto: fallback = maior delta da janela, marcado com `fallback_used=true`; o template deixa `contamination_new` vazio para o analista decidir.
- `delta_stats` do JSON traz o ruido, o sigma usado, a fracao de deltas nulos e os 5 picos mais proeminentes.

Observacoes importantes:

- O metodo e invariante a deslocamento e escala: a escala da distribuicao persistida (decision score, -score_samples, score_raw do KDE, degree Benford) nao muda os candidatos.
- O resultado e suporte a decisão humana, nao auto-calibração.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| model_artifacts/<modelo>.joblib (12 modelos) | `payload["recalibration"]` (reference, rule, holdout) e contamination do artefato |
| model_artifacts/<modelo>_meta.json | fallback da contamination do artefato |

Nao le painel_train, painel_test, painel_score nem os dicionarios IK.

## 5. Saídas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/analyze/contamination_elbow_analysis_{timestamp}.json | JSON | `source`, `source_note`, `recalibration_schema_version`, metodo e, por modelo: contamination (config e artefato), distribuicao analisada, regra, threshold atual, estatisticas, `delta_stats`, candidatos, `requires_retrain_if_changed = false` e `apply_with` (`--recalibrate`, depois `--score-only`) |
| output/analyze/contamination_decisions_template_{timestamp}.json | JSON | template para set_contamination.py (contamination_new = candidato central; vazio em fallback) |
| output/analyze/contamination_elbow_report_{timestamp}.html | HTML | resumo (com n da referencia), histograma/curva/log(delta) por modelo, regra, distribuicoes, contamination do artefato e aviso de recalibracao pendente |

O antigo `scores_raw_{timestamp}.parquet` (scores alinhados as linhas dos paineis) deixou de existir: a distribuicao de referencia nao e alinhada a linhas.

## 6. Pipeline técnico

1. Validar artefatos.
2. Ler a distribuicao de referencia de cada modelo (etapas 2 a 13).
3. Calcular análise de cotovelo por modelo.
4. Salvar JSON de análise, template de decisão e HTML.

## 7. Governança

- Nao altera config.py nem os artefatos.
- Mudancas so devem ser aplicadas por src/set_contamination.py com JSON aprovado; depois `python src/run_pipeline.py models --recalibrate` (ou `<modelo> --recalibrate`) e `--score-only`, sem retreino.

## 8. Logging

- Log estruturado por etapa (1/17 ate 17/17), incluindo a leitura de cada modelo (reference usada, n e contamination do artefato).
- Evento final agregado: `analyze_contamination - pipeline completo`.
- Em falha, resultado inclui tipo de erro e traceback.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_analyze_contamination.py | 34 | fonte = recalibration.reference (sem paineis, IK, matrizes ou cache; main ponta a ponta com payloads sinteticos), erro pedindo retreino (sem recalibration, schema errado, reference vazio/nao numerico, artefato legado), threshold atual = quantil da contamination do artefato, ordem das fontes da contamination, aviso config x artefato, escolha da distribuicao (unica, indicada, KDE holdout/leave-one-out, Benford final e reconstruido de 1d/2d), erros por modelo, cotovelos calibrados (normal pura, 1%, 0.3%, empates, invariancia; limite sinaliza exatamente o grupo plantado de 0.2%/0.3%/1%), template, JSON estrito e HTML |
