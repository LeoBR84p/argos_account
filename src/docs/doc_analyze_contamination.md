# doc_analyze_contamination.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/analyze_contamination.py
- **Tipo:** Análise de candidatos de contamination por heurística de cotovelos
- **Execução típica:** 91 min conforme último benchmark.

## 2. Objetivo

Gerar recomendacoes assistidas (conservador/central/agressivo) de contamination para os detectores, sem alteracao automática de config.

## 3. Metodologia

1. Carrega painel_score e artefatos de todos os modelos.
2. Executa prefilter opcional em dois blocos:
    - bloco full (modelos rápidos) no painel completo;
    - bloco candidato (modelos lentos) apenas na mascara candidata.
3. Gera scores normalizados no sentido "maior = mais anomalo".
4. Computa razoes entre percentis sucessivos (95% a 99.99%).
5. Detecta salto por regra median + k*MAD (k=7,5,3).
6. Produz candidatos de contamination por modelo.

### 3.1 Grupos de modelos (A, B, C)

O processamento de score e organizado em tres grupos para controlar concorrencia e custo computacional durante a coleta de sinais:

- **Grupo A** (cap de paralelismo 3): `ecod`, `hbos`, `fastabod`, `mcd`, `gmm`.
- **Grupo B** (cap de paralelismo 1): `isoforest`, `eif`, `lof`, `knn`.
- **Grupo C** (cap de paralelismo 2): `copod`, `kdeadaptive`, `benfordregression`.

### 3.1.1 Prefilter de candidatos (implementado)

Objetivo: reduzir custo dos modelos mais lentos mantendo compatibilidade com o restante do pipeline.

Constantes operacionais:

- `PREFILTER_FULL_MODELS = [ecod, gmm, hbos, mcd, isoforest, eif]`
- `PREFILTER_CANDIDATE_MODELS = [fastabod, lof, knn, kdeadaptive, benfordregression]`
- `PREFILTER_TOP_FRACTION = 0.10`
- guardrails de cobertura: mínimo `5%` e maximo `35%` (fora disso, fallback para full)

Detalhes:

- A mascara candidata usa uniao dos top-k scores dos modelos full (`k = top_fraction * n_total` por modelo).
- `copod` fica fora do bloco candidato por usar proxy de treino (`decision_scores_`) e nao score alinhado por registro.
- Modelos candidatos sao expandidos de volta para `n_total` com piso seguro por modelo (nao usa `0.0` fixo).

Flags de execução:

- `ANALYZE_CONTAMINATION_PREFILTER_ENABLED` (default `1`)
- `ANALYZE_CONTAMINATION_PREFILTER_TOP_FRACTION` (default `0.10`)

Racional da divisao:

- balancear tempo total de execução por grupo;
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
- O resultado e suporte a decisão humana, nao auto-calibração.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| painel_score.parquet | base para score |
| dict_account_autoencoder.json + dict_unit_autoencoder.json | embeddings para modelos com IK |
| artefatos de modelos (joblib/pt/meta) | scoring por detector |

## 5. Saídas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/analyze/scores_raw_{timestamp}.parquet | Parquet snappy | colunas score_{modelo} alinhadas ao painel_score (exceto COPOD) |
| output/analyze/contamination_elbow_analysis.json | JSON | candidatos por modelo, estatísticas e metadados |
| output/analyze/contamination_decisions_template_{timestamp}.json | JSON | template para set_contamination.py |
| output/analyze/contamination_elbow_report_{timestamp}.html | HTML | relatorio visual dos cotovelos/histogramas + resumo operacional do prefilter |

## 6. Pipeline técnico

1. Validar inputs.
2. Carregar painel_score e embeddings.
3. Carregar/construir matrizes precomputadas (cache NPY).
4. Coletar scores por grupos de modelos (A, B, C), com prefilter em dois blocos quando habilitado.
5. Montar parquet de scores alinhados.
6. Calcular análise de cotovelo por modelo.
7. Salvar JSON de análise e template de decisão.
8. Gerar HTML de apoio.

Observacao operacional:

- O progresso detalhado e registrado em 21 etapas numeradas no pipeline log.

## 7. Governança

- Nao altera config.py.
- Mudancas so devem ser aplicadas por src/set_contamination.py com JSON aprovado.

## 8. Logging

- Log estruturado por etapa (1/21 ate 21/21), incluindo cada modelo coletado.
- Evento adicional de resumo: `prefilter - resumo` com cobertura de candidatos.
- Evento final agregado permanece: `analyze_contamination - pipeline completo`.
- Em falha, resultado inclui tipo de erro e traceback.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_analyze_contamination.py | 17 | normalização, score por grupo, cache, cotovelos, templates e paralelismo |
