# doc_model_benford.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_benford.py
- **Tipo:** Análise estatística de conformidade com Lei de Benford (nao votante do ensemble)
- **Posicao no ensemble:** nao elegivel a pontuacao (check estrutural de Benford padrão; catálogo=16 modelos, elegiveis=15)
- **Modos de execução:** padrão (treino + score), `--train-only` (só grava a referência do treino) e `--score-only` (só pontua com a referência existente; nunca escreve em model_artifacts); `--recalibrate` é no-op por paridade (Benford não usa contamination; o limite são as faixas de MAD de BENFORD_CRITERIA): imprime `Modo: recalibrate. Benford nao usa contamination ...; nada a fazer.`, registra um evento JSON e sai com 0, sem ler ledger nem artefatos
- **Execução típica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/6 ate fim da etapa 6/6) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Produzir relatorio de aderencia a Benford por emp e no_conta_1d para suporte forense e análise exploratoria: a referencia de cada grupo e medida no periodo de treino e o periodo de score e avaliado contra ela (conformidade no score e mudanca vs treino).

## 3. Fundamentação teórica

Calcula frequencias observadas e esperadas para tres testes: 1o digito, 2o digito e dois primeiros digitos. Em seguida calcula qui-quadrado e MAD por grupo.

**Referências (ABNT):**

- BENFORD, F. The Law of Anomalous Numbers. Proceedings of the American Philosophical Society, v. 78, n. 4, p. 551-572, 1938.
- NIGRINI, M. J. Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection. Hoboken: Wiley, 2012.

### 3.1 Intuição e Modelo Matemático (Didático)

Benford afirma que o primeiro digito significativo $d\in\{1,\dots,9\}$ segue:
$$
P(D_1=d)=\log_{10}\left(1+\frac{1}{d}\right)
$$
Ou seja, 1 aparece muito mais que 9 como primeiro digito em muitos conjuntos reais.

Para os dois primeiros digitos $dd\in\{10,\dots,99\}$: $P(D_1D_2=dd)=\log_{10}(1+1/dd)$. O segundo digito usa a marginal EXATA dessa distribuicao conjunta (nao e aproximacao):
$$
P(D_2=d)=\sum_{k=1}^{9}\log_{10}\left(1+\frac{1}{10k+d}\right),\quad d\in\{0,\dots,9\}
$$
No codigo, `TEST_SPECS` lista (tipo_teste, primeiro valor do dominio, tamanho do dominio): (1, 1, 9), (2, 0, 10), (12, 10, 90); graus de liberdade = tamanho - 1.

Para medir aderencia em um grupo:

1. calcular frequencias observadas $f^{real}$;
2. comparar com frequencias esperadas $f^{esp}$;
3. usar métricas de divergencia, como qui-quadrado e MAD.

Qui-quadrado (forma usual):
$$
\chi^2 = n\sum_i\frac{(f^{real}_i-f^{esp}_i)^2}{f^{esp}_i}
$$
MAD:
$$
MAD=\frac{1}{k}\sum_i |f^{real}_i-f^{esp}_i|
$$
Intuição: quanto maiores essas discrepancias, menos "natural" esta a distribuição de digitos do grupo.

## 4. Adaptações para o contexto BNDES

1. Recortes temporais separados em dados brutos: referencia so em START_TRAIN..END_TRAIN; avaliacao so em START_SCORE..END_SCORE. O intervalo entre END_TRAIN e START_SCORE nao entra em nenhum dos dois, e mudar START/END_SCORE nao altera a referencia gravada.
2. Segmentacao por empresa e primeiro digito de conta.
3. Classificação MAD conforme BENFORD_CRITERIA em config.py (a mesma regra no treino e no score, incluindo `insuficiente` abaixo de BENFORD_MIN_N; com um score mensal, grupos pequenos tendem a `insuficiente`).
4. "Avaliado contra o treino" = mesmos testes (chi2, MAD, classificacao) no score + comparacao com a referencia do grupo: `delta_mad` (MAD do score - MAD do treino) e `mad_vs_treino` (media de |freq_score - freq_treino| por digito).

## 5. Premissas adotadas

1. Montantes monetarios validos (nao nulos/nao zero) sao necessarios para extracao de digitos.
2. Este modulo e analítico; nao gera flag atipico por lancamento.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| janela de referencia | START_TRAIN..END_TRAIN | START_TRAIN, END_TRAIN | baseline histórico (unico periodo do artefato) |
| janela avaliada | START_SCORE..END_SCORE | START_SCORE, END_SCORE | ciclo de score comparado a referencia |
| amostra minima | por tipo_teste | BENFORD_MIN_N | abaixo dela o grupo e `insuficiente` |
| critérios MAD | tabela por tipo_teste | BENFORD_CRITERIA | governança de classificação |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| raw_ledger.parquet | emp, no_conta, data_lancto, mont_mi | extracao de digitos e agregação de frequencias |

## 8. Saídas produzidas

### 8.0 Referência de contrato de artefatos

Este documento segue o contrato base de artefatos definido em:

- src/docs/template_spec_doc_artifacts.md (governança geral)
- src/docs/template_doc_artifacts_schemas_operacionais.md (schema base de output/joblib-meta)
- src/docs/template_doc_artifacts_transversais.md (dict_iqr, ruler, embeddings, benford, ik_meta)
- src/docs/template_doc_artifacts_checklist.md (critérios de revisao)

As secoes 8.1+ deste arquivo registram os deltas as-is do modelo sobre esse contrato base.

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| model_artifacts/result_benford.json | JSON | referencia do treino (escrito so pelo treino): chi2, MAD, classificação e freq_real por grupo e tipo_teste, com `score_only_schema_version` |
| output/benford.parquet | Parquet snappy | frequencias do score, esperadas (Benford) e do treino por teste/digito |
| output/benford.csv | CSV BRL | versão tabular operacional (mesmas colunas do parquet) |
| output/benford_score.json | JSON | chi2, MAD e classificação do score e comparacao com o treino por grupo e tipo_teste (gravado ao lado de BENFORD_OUTPUT_PARQUET_PATH) |

### 8.2 Campos de output tabular (CSV/Parquet)

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| emp | str | Empresa | Segmentacao |
| no_conta_1d | str | Primeiro digito da conta | Segmentacao |
| tipo_teste | int | 1, 2 ou 12 | tipo de comparação Benford |
| digito | int | digito avaliado | dominio depende do teste |
| freq_real | float | frequência observada | proporção no grupo |
| freq_esperada | float | frequência Benford esperada | baseline teórico |
| n | int | valores com digito valido do grupo no score | denominador de freq_real |
| freq_treino | float | frequência do digito no treino (referencia) | NaN se o grupo nao existe no treino |
| n_treino | int | valores com digito valido do grupo no treino | 0 se o grupo nao existe no treino |

As sete primeiras colunas mantem o contrato anterior (agora medidas no periodo de score); freq_treino e n_treino foram acrescentadas ao final.

### 8.3 Campos dos JSON analíticos

Chave de grupo `"{emp}_{no_conta_1d}"`; cada grupo traz `emp`, `no_conta_1d` e um bloco por tipo_teste (`"1"`, `"2"`, `"12"`).

- **result_benford.json (referencia do treino):** envelope `score_only_schema_version` (atual: 1), `created_at`, `train_window`, `training_rows_total`, `training_rows_valid_digit`, `benford_min_n`, `tests`, `groups`. Bloco por teste: tipo_teste, n, df, calc_x2, x2_0.01, x2_0.05, mad, mad_result e freq_real (lista no dominio do teste). O formato antigo (JSON plano grupo -> teste, janela START_TRAIN..END_SCORE) nao e aceito pelo score-only.
- **benford_score.json (score vs treino):** envelope `score_window`, `train_window`, `reference_created_at`, `reference_schema_version`, `groups`; cada grupo tem `tem_referencia_treino`. Bloco por teste: os mesmos campos do treino (medidos no score, sem freq_real) mais n_treino, mad_treino, mad_result_treino, delta_mad e mad_vs_treino (None sem referencia ou sem digito valido).

## 9. Especificacao técnica

### 9.1 Pipeline

Treino (padrao e `--train-only`):

1. Carrega raw ledger em START_TRAIN..END_TRAIN.
2. Extrai digitos significativos de mont_mi e calcula frequencias, chi2 e MAD por grupo/teste.
3. Persiste a referencia em model_artifacts/result_benford.json atomicamente (`_write_json_atomic`: arquivo temporario no mesmo diretorio + `os.replace`; falha no meio da escrita deixa a referencia anterior intacta, nunca JSON truncado).

Score (padrao, apos o treino, e `--score-only`):

1. Carrega a referencia (ausente, ilegivel ou com `score_only_schema_version` < 1 -> RuntimeError pedindo retreino) e o raw ledger em START_SCORE..END_SCORE.
2. Calcula os mesmos testes no score e compara com a referencia do grupo.
3. Persiste CSV e Parquet tabulares.
4. Persiste output/benford_score.json.

A execucao padrao pontua a partir do artefato recem-gravado (mesmo caminho do score-only), entao `--score-only` reproduz byte a byte os outputs da execucao padrao.

### 9.2 Sinal e threshold

- Nao ha atipico_degree por lancamento.
- Sinal analítico e fornecido por MAD e estatística qui-quadrado por grupo.

### 9.3 Features utilizadas

- Apenas mont_mi para extracao de digitos, com chaves de agrupamento emp e no_conta_1d.

## 10. Logging

- execution log em 3 etapas de treino (`treino i/3`) e 4 de score (`score i/4`) com contagens de registros, grupos, grupos insuficientes e grupos sem referencia.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_benford.py | 29 | extracao exata de digitos (escalar e vetorizada), distribuicoes esperadas (2o digito = marginal exata), TEST_SPECS, classificação MAD (limites Nigrini 2012, insuficiente abaixo de BENFORD_MIN_N), estatisticas por grupo, main ponta a ponta (referencia do treino + score vs treino, sem prints de depuracao), janela de treino ignora dados do intervalo e do score, mudar START/END_SCORE nao altera o artefato, score-only reproduz a execucao padrao sem escrever em model_artifacts, train-only, e RuntimeError no score-only sem artefato ou com schema antigo; `--recalibrate` no-op e exclusivo; falha simulada na escrita da referencia preserva o `result_benford.json` anterior |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
