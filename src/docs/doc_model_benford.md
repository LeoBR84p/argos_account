# doc_model_benford.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/models/_benford.py
- **Tipo:** Análise estatística de conformidade com Lei de Benford (nao votante do ensemble)
- **Posicao no ensemble:** nao elegivel a pontuacao (check estrutural de Benford padrão; catálogo=16 modelos, elegiveis=15)
- **Execução típica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/6 ate fim da etapa 6/6) - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Produzir relatorio de aderencia a Benford por emp e no_conta_1d para suporte forense e análise exploratoria.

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

1. Recorte temporal START_TRAIN ate END_SCORE em dados brutos.
2. Segmentacao por empresa e primeiro digito de conta.
3. Classificação MAD conforme BENFORD_CRITERIA em config.py.

## 5. Premissas adotadas

1. Montantes monetarios validos (nao nulos/nao zero) sao necessarios para extracao de digitos.
2. Este modulo e analítico; nao gera flag atipico por lancamento.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| período inicial | START_TRAIN | START_TRAIN | baseline histórico |
| período final | END_SCORE | END_SCORE | comparabilidade com ciclo score |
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
| output/benford.parquet | Parquet snappy | frequencias observadas e esperadas por teste/digito |
| output/benford.csv | CSV BRL | versão tabular operacional |
| output/benford.json | JSON | chi2, MAD e classificação por grupo e tipo_teste |

### 8.2 Campos de output tabular (CSV/Parquet)

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| emp | str | Empresa | Segmentacao |
| no_conta_1d | str | Primeiro digito da conta | Segmentacao |
| tipo_teste | int | 1, 2 ou 12 | tipo de comparação Benford |
| digito | int | digito avaliado | dominio depende do teste |
| freq_real | float | frequência observada | proporção no grupo |
| freq_esperada | float | frequência Benford esperada | baseline teórico |

### 8.3 Campos do JSON analítico

- tipo_teste, df, calc_x2, x2_0.01, x2_0.05, mad e mad_result para cada grupo.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega raw ledger e aplica recorte temporal.
2. Extrai digitos significativos de mont_mi.
3. Calcula frequencias observadas por grupo/teste.
4. Calcula chi2 e MAD por grupo/teste.
5. Persiste CSV e Parquet tabulares.
6. Persiste JSON consolidado.

### 9.2 Sinal e threshold

- Nao ha atipico_degree por lancamento.
- Sinal analítico e fornecido por MAD e estatística qui-quadrado por grupo.

### 9.3 Features utilizadas

- Apenas mont_mi para extracao de digitos, com chaves de agrupamento emp e no_conta_1d.

## 10. Logging

- execution log em 6 etapas com contagens de registros, grupos e artefatos.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_benford.py | 18 | extracao exata de digitos (escalar e vetorizada), distribuicoes esperadas (2o digito = marginal exata), TEST_SPECS, classificação MAD (limites Nigrini 2012, insuficiente abaixo de BENFORD_MIN_N), estatisticas por grupo e main ponta a ponta (sem prints de depuracao) |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
