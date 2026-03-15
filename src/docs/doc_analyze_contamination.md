# doc_analyze_contamination.md

## 1. Identificacao
- **Arquivo:** analyze_contamination.py
- **Tipo:** Analise de candidatos de contamination por heuristica de cotovelos
- **Execucao tipica:** 1 min 11 s - calculado pelo log/pipeline_log.jsonl (evento pipeline completo)

## 2. Objetivo
Gerar recomendacoes assistidas (conservador/central/agressivo) de contamination para os detectores, sem alteracao automatica de config.

## 3. Metodologia
1. Carrega painel_score e artefatos de todos os modelos.
2. Gera scores normalizados no sentido "maior = mais anomalo".
3. Computa razoes entre percentis sucessivos (95% a 99.99%).
4. Detecta salto por regra median + k*MAD (k=7,5,3).
5. Produz candidatos de contamination por modelo.

### 3.1 Grupos de modelos (A, B, C)
O processamento de score e organizado em tres grupos para controlar concorrencia e custo computacional durante a coleta de sinais:

- **Grupo A** (cap de paralelismo 3): `ecod`, `hbos`, `fastabod`, `mcd`, `gmm`.
- **Grupo B** (cap de paralelismo 1): `isoforest`, `eif`, `lof`, `knn`.
- **Grupo C** (cap de paralelismo 2): `copod`, `kdeadaptive`, `benfordregression`.

Racional da divisao:
- balancear tempo total de execucao por grupo;
- evitar sobrecarga de memoria/CPU em modelos mais pesados;
- manter previsibilidade operacional quando `ANALYZE_CONTAMINATION_PARALLEL_WORKERS` esta em `auto`.

### 3.2 Racional do elbow (contamination)
O elbow e detectado olhando apenas a cauda alta do score (95% a 100%, passo de 0.01 p.p.). A ideia e identificar o primeiro salto estrutural da curva de score no extremo superior.

Passos matematicos:
1. Ordena os scores em ordem decrescente.
2. Calcula `score(p)` para `p` em `[95.00, 95.01, ..., 99.99]`.
3. Calcula razoes consecutivas:
	`ratio_i = score(p_{i+1}) / (abs(score(p_i)) + 1e-10)`
4. Suaviza `ratio` com filtro gaussiano (`sigma = max(1% do tamanho da serie, 1.0)`).
5. Estima baseline robusta por mediana e MAD:
	`threshold(k) = median(ratio_suavizado) + k * MAD(ratio_suavizado)`
6. Detecta o primeiro indice com `ratio_suavizado > threshold(k)`.
7. Converte o percentile do salto em contamination:
	`contamination = (100 - percentile_elbow) / 100`

Sao produzidos tres candidatos:
- **conservador:** `k=7` (menos sensivel a saltos pequenos);
- **central:** `k=5`;
- **agressivo:** `k=3` (mais sensivel a saltos pequenos).

Guardrails operacionais:
- contamination final e truncada para o intervalo `[0.0001, 0.10]`;
- se nao houver salto robusto (ou MAD ~ 0), o candidato pode sair como `None`.

Observacoes importantes:
- COPOD usa proxy com decision_scores_ de treino (nao alinhado por registro no score parquet).
- O resultado e suporte a decisao humana, nao auto-calibracao.

## 4. Entradas

| Fonte | Conteudo |
|---|---|
| painel_score.parquet | base para score |
| dict_account_autoencoder.json + dict_unit_autoencoder.json | embeddings para modelos com IK |
| artefatos de modelos (joblib/pt/meta) | scoring por detector |

## 5. Saidas

| Arquivo | Formato | Conteudo |
|---|---|---|
| src/analyze/scores_raw_<timestamp>.parquet | Parquet zstd | colunas score_<modelo> alinhadas ao painel_score (exceto COPOD) |
| src/analyze/elbow_analysis_<timestamp>.json | JSON | candidatos por modelo, estatisticas e metadados |
| src/analyze/decisions_template_<timestamp>.json | JSON | template para set_contamination.py |
| src/analyze/elbow_report_<timestamp>.html | HTML | relatorio visual dos cotovelos e histogramas |

## 6. Pipeline tecnico
1. Validar inputs.
2. Carregar painel_score e embeddings.
3. Carregar/construir matrizes precomputadas (cache NPY).
4. Coletar scores por grupos de modelos (A, B, C).
5. Montar parquet de scores alinhados.
6. Calcular analise de cotovelo por modelo.
7. Salvar JSON de analise e template de decisao.
8. Gerar HTML de apoio.

## 7. Governanca
- Nao altera config.py.
- Mudancas so devem ser aplicadas por src/set_contamination.py com JSON aprovado.

## 8. Logging
- process_step: analyze_contamination - pipeline completo.
- log detalha sucesso/erro e traceback em falha.

## 9. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_analyze_contamination.py | 17 | normalizacao, score por grupo, cache, cotovelos, templates e paralelismo |
