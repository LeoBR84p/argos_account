# doc_model_benford.md

## 1. Identificacao
- **Arquivo:** _benford.py
- **Tipo:** Analise estatistica de conformidade com Lei de Benford (nao votante do ensemble)
- **Posicao no ensemble:** fora do ensemble binario
- **Execucao tipica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execucao completa (inicio da etapa 1/6 ate fim da etapa 6/6) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo
Produzir relatorio de aderencia a Benford por emp e no_conta_1d para suporte forense e analise exploratoria.

## 3. Fundamentacao teorica
Calcula frequencias observadas e esperadas para tres testes: 1o digito, 2o digito e dois primeiros digitos. Em seguida calcula qui-quadrado e MAD por grupo.

**Referencias (ABNT):**
- BENFORD, F. The Law of Anomalous Numbers. Proceedings of the American Philosophical Society, v. 78, n. 4, p. 551-572, 1938.
- NIGRINI, M. J. Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection. Hoboken: Wiley, 2012.

## 4. Adaptacoes para o contexto BNDES
1. Recorte temporal START_TRAIN ate END_SCORE em dados brutos.
2. Segmentacao por empresa e primeiro digito de conta.
3. Classificacao MAD conforme BENFORD_CRITERIA em config.py.

## 5. Premissas adotadas
1. Montantes monetarios validos (nao nulos/nao zero) sao necessarios para extracao de digitos.
2. Este modulo e analitico; nao gera flag atipico por lancamento.

## 6. Parametros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
|---|---|---|---|
| periodo inicial | START_TRAIN | START_TRAIN | baseline historico |
| periodo final | END_SCORE | END_SCORE | comparabilidade com ciclo score |
| criterios MAD | tabela por tipo_teste | BENFORD_CRITERIA | governanca de classificacao |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| raw_ledger.parquet | emp, no_conta, data_lancto, mont_mi | extracao de digitos e agregacao de frequencias |

## 8. Saidas produzidas

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteudo |
|---|---|---|
| output/benford.parquet | Parquet zstd | frequencias observadas e esperadas por teste/digito |
| output/benford.csv | CSV BRL | versao tabular operacional |
| output/benford.json | JSON | chi2, MAD e classificacao por grupo e tipo_teste |

### 8.2 Campos de output tabular (CSV/Parquet)

| Campo | Tipo | Descricao | Como interpretar |
|---|---|---|---|
| emp | str | Empresa | Segmentacao |
| no_conta_1d | str | Primeiro digito da conta | Segmentacao |
| tipo_teste | int | 1, 2 ou 12 | tipo de comparacao Benford |
| digito | int | digito avaliado | dominio depende do teste |
| freq_real | float | frequencia observada | proporcao no grupo |
| freq_esperada | float | frequencia Benford esperada | baseline teorico |

### 8.3 Campos do JSON analitico
- tipo_teste, df, calc_x2, x2_0.01, x2_0.05, mad e mad_result para cada grupo.

## 9. Especificacao tecnica

### 9.1 Pipeline
1. Carrega raw ledger e aplica recorte temporal.
2. Extrai digitos significativos de mont_mi.
3. Calcula frequencias observadas por grupo/teste.
4. Calcula chi2 e MAD por grupo/teste.
5. Persiste CSV e Parquet tabulares.
6. Persiste JSON consolidado.

### 9.2 Sinal e threshold
- Nao ha atipico_degree por lancamento.
- Sinal analitico e fornecido por MAD e estatistica qui-quadrado por grupo.

### 9.3 Features utilizadas
- Apenas mont_mi para extracao de digitos, com chaves de agrupamento emp e no_conta_1d.

## 10. Logging
- execution log em 6 etapas com contagens de registros, grupos e artefatos.

## 11. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_benford.py | 4 | extracao de digitos e classificacao MAD |
