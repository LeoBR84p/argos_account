# Spec de documentação — Projeto contabil (BNDES)
## Instruções para geração por LLM + critérios de revisão

---

## 0. Contexto e objetivo deste spec

Este documento instrui uma LLM a gerar a documentação técnica completa do projeto de detecção de anomalias financeiras do BNDES. O revisor humano usará as métricas de sucesso da seção 8 para aceitar ou solicitar revisão de cada documento gerado.

**A LLM geradora deve:**
1. Ler cada arquivo-fonte antes de documentá-lo
2. Preencher todos os campos obrigatórios do template correspondente
3. Não inventar informações — usar apenas o que está no código
4. Quando uma informação não puder ser inferida do código, escrever `[VERIFICAR COM AUTOR]`

---

## 1. Localização dos arquivos gerados

Todos os documentos devem ser criados em `src/docs/`.

**Convenção de nomes:**

| Tipo de arquivo | Convenção de nome |
|---|---|
| Não-modelo (ex: `features.py`) | `doc_features.md` |
| Calibração (ex: `analyze_contamination.py`) | `doc_analyze_contamination.md` |
| Config por grupo (ex: parâmetros do IsoForest) | `doc_config_isoforest.md` |
| Config parâmetros globais | `doc_config_global.md` |
| `paths.py` | `doc_paths.md` |
| `helpers.py` | `doc_helpers.md` |
| Modelo (ex: `_isoforest.py`) | `doc_model_isoforest.md` |
| Modelo (ex: `_mcd.py`) | `doc_model_mcd.md` |

Regra geral: `doc_[nome sem .py].md` para não-modelos e infraestrutura; `doc_model_[nome sem _ e sem .py].md` para modelos (arquivos `_*.py` na pasta models).

---

## 2. Classificação dos arquivos por template

### 2.1 Template MODELO (seção 4)
Arquivos `_*.py` que implementam detectores de anomalia (escopo final: 16 modelos):
`_isoforest.py`, `_eif.py`, `_lof.py`, `_knn.py`, `_ecod.py`, `_hbos.py`, `_copod.py`, `_fastabod.py`, `_mcd.py`, `_gmm.py`, `_kdeadaptive.py`, `_benfordregression.py`, `_benford.py`, `_autoencoder.py`, `_tcnautoencoder.py`, `_iqr.py`

### 2.2 Template CALIBRAÇÃO (seção 5)
Scripts que calibram parâmetros do pipeline sem treinar modelos:
`analyze_contamination.py`, `set_contamination.py`, `analyze_embedding.py`, `set_embedding.py`, `train_embedding_ik.py`

### 2.3 Template NÃO-MODELO (seção 6)
Scripts de pipeline, orquestração e utilitários:
`features.py`, `ingestion.py`, `ensembler.py`, e outros scripts `.py` que não se enquadrem nas categorias anteriores

### 2.4 Template INFRAESTRUTURA (seção 7)
`paths.py`, `helpers.py`

### 2.5 Template CONFIG por grupo (seção 7.1)
18 arquivos `doc_config_[grupo].md` — ver tabela completa em 7.1

---

## 3. Instruções gerais para a LLM geradora

- **Ler o arquivo-fonte completo** antes de preencher qualquer campo
- **Ser precisa e objetiva** — documentação técnica, não marketing
- **Usar linguagem mista PT/EN** conforme o padrão do projeto: termos técnicos em inglês, explicações em português
- **Não omitir campos obrigatórios** — se a informação não existir no código, escrever `[VERIFICAR COM AUTOR]`
- **Formato Markdown** com headers `##` e `###`
- **Tabelas** para listas de parâmetros, features e campos de log
- **Blocos de código** para exemplos de configuração e saídas JSON
- **Tamanho esperado por documento:** infraestrutura ~300 palavras; não-modelo ~600 palavras; calibração ~900 palavras; modelo ~1800 palavras
- **Referências bibliográficas em ABNT** com URL verificável
- **Regra anti-alucinação para referências:** confirmar existência da fonte e aderência do conteúdo ao que foi citado

---

## 4. Template MODELO (`_*.py`)

```markdown
# doc_model_[nome].md

## 1. Identificação
- **Arquivo:** `_[nome].py`
- **Tipo:** Detector de anomalia — [tipo: estatístico / baseado em distância / baseado em densidade / baseado em reconstrução / forense]
- **Posição no ensemble:** votante N de 16
- **Execução típica:** [tempo de fit + score baseado em log benchmark]

## 2. Objetivo
[1–3 frases: o que o modelo detecta e qual ângulo único traz ao ensemble]

## 3. Fundamentação teórica
[Explicação do algoritmo base em 3–5 parágrafos. Incluir:]
- Mecanismo matemático central (fórmula se relevante)
- Pressupostos do algoritmo (gaussianidade, independência, etc.)
- Comportamento esperado em dados assimétricos como pagamentos financeiros

**Referências para consulta online (ABNT):**
- [Autor. Título. Ano. URL/DOI. Relevância para este detector]
- [mínimo 2, máximo 5 referências com URL acessível]

## 4. Adaptações para o contexto BNDES
[O que foi alterado, simplificado ou especializado em relação ao algoritmo padrão da literatura. Exemplos:]
- Implementação própria vs biblioteca (e por quê)
- Features específicas escolhidas
- Thresholds ajustados ao domínio de pagamentos contábeis
- Tratamentos especiais (ex: LOF com RobustScaler em log1p_var_median_3m)

## 5. Premissas adotadas
[Lista numerada das premissas implícitas na escolha e configuração do modelo. Exemplos:]
1. Os lançamentos do painel_train são representativos do comportamento normal
2. A contaminação real está abaixo de [X]%
3. [premissa específica do algoritmo]

## 6. Parâmetros configurados

| Parâmetro | Valor | Localização em config.py | Justificativa |
|---|---|---|---|
| [nome] | [valor] | [constante] | [por que esse valor] |

[Incluir TODOS os parâmetros do config.py prefixados com o nome do modelo]

**Regra obrigatória para modelos com contamination:**
- Registrar no documento que o valor padrão de execução inicial é **0,25% (0.0025)**.
- Registrar que a calibração posterior deve seguir o fluxo: `analyze_contamination.py` -> `set_contamination.py`.
- Informar que o novo valor é definido por análise de elbow e então reaplicado ao modelo.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
|---|---|---|
| `painel_train.parquet` | [lista] | [motivo] |
| `painel_test.parquet` | [lista ou "idem"] | [motivo] |
| `painel_score.parquet` | [lista ou "idem"] | [motivo] |
| [outros arquivos] | [colunas] | [motivo] |

## 8. Saídas produzidas

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteúdo |
|---|---|---|
| `[nome].parquet` | Parquet snappy | Registros atípicos com colunas: id, atipico, atipico_degree, avg, median, ... |
| `[nome].csv` | CSV BRL | Idem, formatado para análise humana (separador `;`, decimais com `,`) |
| `[nome].joblib` | joblib lz4 | Modelo serializado + feature_names + fill_values |
| `[nome]_meta.json` | JSON | Metadados de treino, threshold, métricas de qualidade |

### 8.2 Campos do arquivo de output (parquet e CSV)

[Tabela com TODOS os campos presentes no arquivo de saída deste modelo:]

| Campo | Tipo | Descrição | Como interpretar |
|---|---|---|---|
| `id` | str | Identificador único do lançamento | Chave para cruzamento com sistemas transacionais |
| `emp` | str | Código da empresa | — |
| `no_doc` | str | Número do documento | — |
| `tipo_doc` | str | Tipo do documento contábil | — |
| `no_conta_5d` | str | Conta contábil (5 dígitos) | — |
| `area_depto` | str | Área/departamento | — |
| `data_lancto` | date | Data do lançamento | — |
| `mont_mi` | float | Valor monetário original | Valor em moeda corrente |
| `mont_mi_z` | float | Valor z-scored por conta/área | Quantos desvios padrões acima/abaixo da média histórica da conta |
| `atipico` | int8 | Flag de anomalia: 1=anômalo, 0=normal | Resultado da regra `atipico_degree > threshold` |
| `atipico_degree` | float32 | Score de anomalia do modelo | [Descrever escala e direção: ex. "positivo; maior = mais anômalo"] |
| `avg` | float | Média histórica de referência da conta/área | Referência para contextualizar mont_mi |
| `median` | float | Mediana histórica de referência da conta/área | Referência robusta a outliers |

[Se o modelo produzir campos adicionais (ex: SHAP values), adicionar aqui com descrição completa]

### 8.3 Campos SHAP (quando presentes)
[Se este modelo gerar SHAP values no output, descrever:]
- **O que é SHAP:** [explicação em 2–3 frases: Shapley values, contribuição marginal de cada feature]
- **Interpretação prática:** valor SHAP positivo = feature aumentou o score de anomalia; negativo = diminuiu
- **Campos presentes:** `shap_[feature]` para cada feature usada pelo modelo
- **Como usar na análise:** identificar qual feature mais contribuiu para a classificação de um lançamento específico como anômalo
- **Limitação:** SHAP explica o score, não confirma que o lançamento é fraudulento

### 8.4 Contribuição ao ensemble

[Descrever como este modelo participa do ensemble:]

**Campo de voto:** `atipico_[nome]` (int8, 0 ou 1) — contribui para a contagem de votos do ensembler. O lançamento é marcado como anômalo pelo ensemble quando a soma dos votos de todos os modelos >= `ENSEMBLER_MIN_MODELS`.

**Campo de grau:** `atipico_degree_[nome]` (float32) — score bruto preservado no output do ensembler para a camada analítica de percentis. Permite ordenar lançamentos por intensidade da anomalia segundo este modelo específico.

**Escala do grau neste modelo:** [positivo / negativo — indicar direção: maior ou menor = mais anômalo]

**Quando este modelo tende a ser o único a votar:** [descrever o perfil de anomalia que este modelo detecta e os outros tendem a não detectar]

**Quando este modelo tende a não votar mas outros votam:** [situações em que o mecanismo deste modelo é insensível mas outros detectam]

## 9. Especificação técnica

### 9.1 Pipeline de execução (etapas)
[Descrever cada etapa do main() com: entrada, transformação, saída]

### 9.2 Matemática e estatística do modelo

[Fórmulas completas com notação matemática. Derivações quando relevantes para entender o comportamento do modelo nos dados do BNDES. Nível de detalhe: cientista de dados.]

Estrutura obrigatória desta seção:

**Função de score — fórmula exata:**
[Fórmula exata extraída do código ou da referência original, com todas as variáveis definidas]

Exemplo de formato esperado:
```
score(x) = -E[h(x)] / c(n)      # Isolation Forest — Liu et al. 2008
h(x)   = profundidade média de isolamento em t árvores
c(n)   = 2·H(n−1) − 2(n−1)/n   # custo médio de busca em BST, H = número harmônico
atipico_degree = −score(x)      # negado: maior = mais anômalo (convenção do pipeline)
```

**Distribuição dos scores:**
[Como os scores se distribuem para dados normais vs anômalos neste modelo. Incluir se há distribuição teórica conhecida ou apenas comportamento empírico.]

**Comportamento em dados não-gaussianos:**
[Dado que pagamentos contábeis tipicamente seguem distribuição log-normal ou Pareto, descrever como o pressuposto do modelo (se houver) afeta os scores.]

**Threshold — derivação:**
[Como `threshold_train_model` é calculado matematicamente. Ex: `quantile(decision_scores_, 1 − contamination)`. O que muda quando `contamination` é alterado.]

**Complexidade computacional:**
- Fit: O([expressão em n, d]) — [interpretação prática para n=1M, d=27]
- Score: O([expressão]) — [interpretação prática]

### 9.3 Sinal do score
- **Direção:** [MAIOR = mais anômalo / MENOR = mais anômalo]
- **Escala:** [positivo / negativo / ambos]
- **Fórmula:** `atipico_degree = [expressão]`
- **Regra de classificação:** `atipico = 1 quando [condição]`

### 9.4 Threshold
- **Fonte:** [model.threshold_ / quantil observacional / regra de negócio]
- **Calibração no painel_test:** [como threshold_test_calibrated é calculado]
- **Alerta de estabilidade:** [threshold_delta_rel > X% gera warning]

### 9.4.1 Fluxo de calibração de contamination (quando aplicável)
- **Valor inicial de execução:** 0,25% (0.0025), conforme config.py.
- **Análise posterior:** executar `analyze_contamination.py` para avaliar curvas e ponto de elbow.
- **Aplicação do novo valor:** executar `set_contamination.py` para persistir o ajuste.
- **Reprocessamento:** reexecutar o modelo com o novo contamination e atualizar artefatos/output.

### 9.5 Features utilizadas
[Tabela: feature, tipo, fill_value, justificativa de inclusão]
[Indicar se usa embeddings IK ou AE, e qual dimensão]

## 10. Stack tecnológico

| Componente | Biblioteca / implementação | Versão relevante |
|---|---|---|
| Algoritmo base | [PyOD / sklearn / implementação própria] | [versão] |
| Compressão de modelo | joblib lz4 | — |
| Serialização de saída | pyarrow snappy | — |
| [outros] | [biblioteca] | [versão] |

[Se implementação própria: explicar por que a biblioteca disponível foi insuficiente]

## 11. Logging e monitoramento de drift

### 11.1 Campos logados no execution log

| Campo | Onde aparece | O que monitorar |
|---|---|---|
| `threshold_train_model` | etapa 4 | Estabilidade entre re-treinos |
| `anomaly_rate_train` | etapa 4 | Deve ser ~= contamination |
| `threshold_delta_rel` | etapa 5 | > [X]% = sinal de drift |
| `atipicos` (contagem) | etapa 6 | Volume de anomalias no período |
| `p95`, `max` do degree | etapa 6 | Distribuição de scores |

### 11.2 Campos no drift log (log_drift_event)

| Campo | Interpretação | Limiar de atenção |
|---|---|---|
| `drift_stats_all.p95` | Percentil 95 dos scores no período | Elevação > 20% vs treino |
| `drift_stats_all.mean` | Score médio do período | — |
| `drift_stats_anomalies.count` | Volume de anomalias detectadas | — |

### 11.3 Como analisar o log de drift
[3–5 frases: quais padrões indicam drift real vs ruído, como comparar entre períodos]

## 12. Testes disponíveis

| Arquivo de teste | Número de testes | O que cobrem |
|---|---|---|
| `unit_tests/test_[nome].py` | [N] | [lista dos testes por nome e o que cada um valida] |

### 12.1 Como monitorar o desempenho do modelo
[Como interpretar os resultados dos testes em contexto de produção:]
- Testes funcionais que devem passar em 100% a cada re-treino
- Métricas do meta JSON que devem ser monitoradas entre execuções
- Sinais de degradação: o que observar no `atipico_degree` ao longo do tempo
```

---

## 5. Template CALIBRAÇÃO

```markdown
# doc_[nome].md

## 1. Identificação
- **Arquivo:** `[nome].py`
- **Tipo:** Script de calibração
- **Execução:** [quando rodar: antes do treino / após análise exploratória / etc.]
- **Tempo de execução (benchmark):** [tempo extraído do log benchmark]

## 2. Objetivo
[2–4 frases: o que o script calibra, por que a calibração é necessária, o que seria o impacto de não calibrar]

## 3. Posição no fluxo de calibração
[Descrever a sequência: qual script precede, qual sucede. Exemplo:]
`analyze_embedding.py` -> `set_embedding.py` -> `train_embedding_ik.py` -> re-treino dos detectores dependentes de IK

## 4. Parâmetros configurados

| Parâmetro | Valor padrão | Origem | Justificativa |
|---|---|---|---|
| [nome] | [valor] | [config.py / constante interna] | [motivo] |

## 5. Dados de entrada

| Arquivo | Motivo de uso |
|---|---|
| [arquivo] | [motivo] |

## 6. Artefatos gerados

| Arquivo | Formato | Conteúdo | Onde é consumido |
|---|---|---|---|
| [arquivo] | [formato] | [descrição] | [próximo script / analista] |

## 7. Especificação técnica
[Descrição das etapas principais do fluxo, incluindo:]
- Algoritmo ou método utilizado
- Decisões automáticas vs decisões humanas
- Modo interativo (se aplicável)
- Mecanismos de segurança (backup, escrita atômica, auditoria)

## 8. Premissas e limitações
[Lista das premissas do método e limitações conhecidas. Exemplos:]
- Limitações do método de detecção de elbow
- Casos em que a recomendação automática pode falhar

## 9. Como analisar os artefatos gerados
[Guia prático para o analista interpretar os outputs:]
- O que observar primeiro no HTML/JSON
- Como identificar resultados anômalos
- Critérios de aceitação documentados
```

---

## 6. Template NÃO-MODELO

**Nota especial para `doc_features.md`:** este arquivo requer tratamento diferenciado — ver instrução adicional ao final desta seção.

```markdown
# doc_[nome].md

## 1. Identificação
- **Arquivo:** `[nome].py`
- **Tipo:** [Orquestrador / Utilitário / Pipeline de features / etc.]
- **Tempo de execução (benchmark):** [tempo extraído do log benchmark]

## 2. Objetivo
[2–3 frases objetivas]

## 3. Posição no pipeline completo

[Indicar ordem de execução em relação aos outros arquivos. Exemplo:]
```
ingestion.py -> features.py -> [_modelos.py] -> ensembler.py
```
[Indicar dependências: quais arquivos devem ter sido executados antes]

## 4. Dados de entrada

| Arquivo | Motivo |
|---|---|
| [arquivo] | [motivo] |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
|---|---|
| [arquivo] | [descrição] |

## 6. Funcionamento
[Descrição do fluxo interno em prosa. Para scripts com etapas numeradas, descrever cada etapa.]

## 7. Parâmetros relevantes
[Parâmetros de config.py utilizados por este script, com breve explicação do impacto]
```

### Instrução especial para `doc_features.md`

`features.py` calcula todas as features usadas pelos modelos. Requer seção adicional com exemplos numéricos para cada feature calculada.

```markdown
## 7. Cálculo das features — fórmulas e exemplos numéricos

Para cada feature calculada por features.py, documentar no seguinte formato:

### [nome_da_feature]

**O que representa:** [significado de negócio em 1–2 frases]

**Fórmula:**
```
[fórmula matemática exata, extraída do código]
```

**Exemplo numérico com variáveis do código (simbólico):**
[Usar as variáveis e expressões exatas do código-fonte de features.py. Não inventar valores; deixar explícito que o exemplo é simbólico.]

Exemplo esperado para `mont_mi_z`:
> Código: `mont_mi_z = (mont_mi - group_mean) / group_std`
> onde `group_mean` e `group_std` são calculados por `(no_conta_5d, area_depto, sign)` no painel_train.
> Substituindo com variáveis: para um lançamento com `mont_mi=V`, `group_mean=mu`, `group_std=sigma`:
> `mont_mi_z = (V - mu) / sigma`
> Interpretação: número de desvios padrão acima (+) ou abaixo (-) da média histórica do grupo.

**Comportamento em casos extremos:**
- Quando std=0 (conta com um único lançamento histórico): [o que o código faz]
- Quando valor é NaN: [fill_value aplicado]
- Intervalo típico esperado: [min, max aproximados para dados do BNDES]

**Consumida por:** [lista dos modelos que usam esta feature]
```

---

## 6.1 Template especial — `doc_ensembler.md`

O ensembler tem template próprio porque seu output consolida todos os 16 modelos. A LLM geradora deve ler `ensembler.py` e o output real do ensembler antes de preencher.

```markdown
# doc_ensembler.md

## 1. Identificação
- **Arquivo:** `ensembler.py`
- **Tipo:** Consolidador de ensemble — não é um modelo individual
- **Execução típica:** [tempo benchmark]
- **Posição no pipeline:** último passo após todos os 16 modelos individuais

## 2. Objetivo
[2–3 frases: como combina os 16 votos, critério de decisão, o que o output representa]

## 3. Lógica de votação
[Descrever exatamente:]
- **Regra de maioria:** `atipico_ensemble = 1` quando soma dos votos >= ENSEMBLER_MIN_MODELS
- **ENSEMBLER_MIN_MODELS:** valor atual + intuição de por que esse limiar
- **Comportamento quando modelos falham:** como ENSEMBLER_MIN_MODELS trata ausência de votantes

## 4. Campos do output do ensembler

### 4.1 Campos de voto por modelo
[Tabela completa: um campo por modelo]

| Campo | Modelo de origem | Tipo | Interpretação |
|---|---|---|---|
| `atipico_isoforest` | Isolation Forest | int8 | 1 = IF votou anômalo |
| `atipico_eif` | Extended IF | int8 | — |
| ... | ... | ... | ... |
| `atipico_ensemble` | Consolidado | int8 | 1 = >= ENSEMBLER_MIN_MODELS votos |

### 4.2 Campos de grau por modelo (camada analítica)
[Tabela: campos atipico_degree_* para cada modelo, com escala e como comparar entre modelos]

| Campo | Escala | Direção | Comparável entre modelos? |
|---|---|---|---|
| `atipico_degree_isoforest` | negativo | menor = mais anômalo | Não diretamente — escalas diferentes |
| `atipico_degree_mcd` | positivo | maior = mais anômalo | Não diretamente |
| ... | | | |

### 4.3 Campos de percentil (quando ENSEMBLER_ENABLE_DEGREE_PERCENTILES=True)
[Descrever campos de percentil derivados dos graus, como são calculados e como interpretar]

### 4.4 Campos de contexto
[avg, median, campos de identidade presentes no output final]

## 5. Como analisar o output do ensembler

### 5.1 Triagem primária
[Como ordenar e filtrar os registros do ensembler para priorizar revisão manual:]
- Ordenar por número de votos (do maior para o menor)
- Filtrar por modelos que votaram (quais modelos concordam é tão informativo quanto quantos)
- Usar atipico_degree para desempate dentro do mesmo número de votos

### 5.2 Interpretação dos padrões de voto
[Orientação sobre o que significa cada padrão:]
- Muitos modelos votaram anômalo -> anomalia de maior confiança
- Apenas modelos estatísticos (IQR, HBOS, ECOD) votaram -> anomalia de magnitude
- Apenas modelos de distância (kNN, LOF, MCD) votaram -> anomalia de padrão relativo ao histórico
- Apenas modelos de isolamento (IF, EIF) votaram -> anomalia de raridade no espaço de features
- Mistura diversa de mecanismos -> anomalia multidimensional, prioridade alta

### 5.3 Casos que requerem atenção especial
[Padrões de voto que indicam possíveis problemas no pipeline vs anomalias reais]

## 6. Limitações conhecidas
[O que o ensemble não detecta bem, quando falsos positivos são esperados,
quando falsos negativos são prováveis]
```

---

## 7. Templates INFRAESTRUTURA

### 7.1 Template CONFIG — um arquivo por grupo (`doc_config_[grupo].md`)

A documentação de `config.py` é dividida em **18 arquivos**, um por grupo de parâmetros. Isso permite que cada documento seja gerado e revisado de forma independente, e que o doc de cada modelo fique co-localizado com o doc do modelo correspondente.

**Convenção de nomes:** `doc_config_[grupo].md` em `src/docs/`.

**Lista de arquivos a gerar:**

| Arquivo | Parâmetros cobertos |
|---|---|
| `doc_config_global.md` | EMBEDDING_DIM, FEATURE_ABS_CLIP, OOV_TOKEN, AUTO_TOKEN, ENSEMBLER_MIN_MODELS, TOTALLY_ATYPICAL, ENSEMBLER_ENABLE_DEGREE_PERCENTILES |
| `doc_config_periodos.md` | START_TRAIN, END_TRAIN, START_SCORE, END_SCORE, DOC_AUTO, TEST_TO_TRAIN_RATIO |
| `doc_config_embeddings.md` | IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI, IK_RANDOM_STATE, IK_MIN_LANCAMENTOS |
| `doc_config_iqr.md` | IQR_MULTIPLIER |
| `doc_config_isoforest.md` | ISOFOR_* |
| `doc_config_eif.md` | EIF_* |
| `doc_config_lof.md` | LOF_* |
| `doc_config_knn.md` | KNN_* |
| `doc_config_ecod.md` | ECOD_* |
| `doc_config_hbos.md` | HBOS_* |
| `doc_config_copod.md` | COPOD_* |
| `doc_config_fastabod.md` | FABOD_* |
| `doc_config_mcd.md` | MCD_* |
| `doc_config_gmm.md` | GMM_* |
| `doc_config_kdeadaptive.md` | KDEADAPTIVE_* |
| `doc_config_benfordregression.md` | BENFORDREGRESSION_*, BENFORD_CRITERIA |
| `doc_config_autoencoder.md` | AutoencoderConfig dataclass (todos os campos) |
| `doc_config_tcnautoencoder.md` | TcnAutoencoderConfig dataclass (todos os campos) |

**Template para cada arquivo `doc_config_[grupo].md`:**

```markdown
# doc_config_[grupo].md
## Configuração — [Nome do grupo/modelo]

### Contexto
[1–2 frases: a que componente do pipeline estes parâmetros pertencem e o que controlam coletivamente]

### Parâmetros

#### [NOME_DO_PARAMETRO] = [valor atual]
**Intuição:** [O que este parâmetro controla na prática — em linguagem acessível, sem jargão desnecessário]
**Efeito de aumentar:** [o que muda no pipeline se o valor sobe]
**Efeito de diminuir:** [o que muda no pipeline se o valor cai]
**Premissa subjacente:** [qual suposição sobre os dados ou o domínio está implícita neste valor]
**Referência (ABNT):** [uma das três opções abaixo:]

Opção A — literatura direta disponível online:
> [Autor(es). Título. Ano. URL direta (arXiv / ACM DL / scikit-learn docs / PyOD docs / equivalente com acesso público)]

Opção B — parâmetro de regra de negócio sem literatura direta:
> Decisão de domínio — [justificativa em 1–2 frases]. Referência mais próxima: [Autor. Título. Ano. URL]

Opção C — valor determinado empiricamente sem justificativa documentada:
> [VERIFICAR COM AUTOR] — valor determinado empiricamente

[Repetir para cada parâmetro do grupo]

### Como modificar com segurança
[Para este grupo específico: quais mudanças requerem re-treino, quais só re-score, quais nenhuma reexecução]
```

**Regras absolutas para referências:**
- **Nunca inventar URLs** — verificar que o link abre antes de incluir
- Todo parâmetro deve ter o campo **Referência** preenchido — campo em branco é erro de geração
- Parâmetros de regra de negócio devem usar Opção B (não Opção C) sempre que houver literatura relacionada, mesmo que indireta
- Além de abrir, a referência deve **conter conteúdo aderente** ao parâmetro/algoritmo citado (regra anti-alucinação)

### 7.2 Template PATHS (`doc_paths.md`) — documentação mínima

```markdown
# doc_paths.md

## 1. Objetivo
[1 frase]

## 2. Estrutura de diretórios
| Constante | Caminho relativo | Conteúdo |
|---|---|---|

## 3. Paths por categoria
| Constante | Arquivo | Gerado por | Consumido por |
|---|---|---|---|

[Agrupar: painéis de entrada / modelos / outputs / dicts de embedding / calibração]
```

### 7.3 Template HELPERS (`doc_helpers.md`) — documentação mínima

```markdown
# doc_helpers.md

## 1. Objetivo
[1 frase]

## 2. Funções disponíveis
| Função | Assinatura simplificada | O que faz | Usada em |
|---|---|---|---|
```

---

## 8. Métricas de sucesso para revisão

O revisor avaliará cada documento gerado segundo os seguintes critérios. Um documento é **aceito** quando atinge todos os critérios obrigatórios e ao menos 80% dos recomendados.

### 8.1 Critérios obrigatórios (todos devem ser atendidos)

| # | Critério | Como verificar |
|---|---|---|
| O1 | Todos os campos do template estão presentes (sem campos omitidos) | Checar headers vs template |
| O2 | Nenhuma informação inventada — tudo rastreável ao código-fonte | Spot-check de 3 campos aleatórios |
| O3 | `[VERIFICAR COM AUTOR]` usado corretamente para informações ausentes no código | Busca no texto |
| O4 | Arquivo salvo em `src/docs/` com nome correto conforme convenção da seção 1 | Verificar path e nome |
| O5 | Parâmetros de config.py listados com valores corretos | Comparar com config.py |
| O5b | Em `doc_config.md`: cada parâmetro tem Intuição + Efeito + Premissa + Referência | Checar 5 parâmetros aleatórios |
| O6 | Dados de entrada com todas as colunas efetivamente usadas pelo script | Comparar com código |

### 8.2 Critérios recomendados (>= 80% devem ser atendidos)

| # | Critério | Aplicável a |
|---|---|---|
| R1 | Referências bibliográficas em ABNT com URL acessível, verificável e aderente ao conteúdo citado | Modelos + Config |
| R2 | Sinal do score descrito corretamente (maior/menor = mais anômalo) | Modelos |
| R3 | Adaptações BNDES vs literatura claramente separadas do algoritmo base | Modelos |
| R4 | Tabela de testes com número correto (verificável em `unit_tests/`) | Modelos |
| R5 | Tempo de execução com base em benchmarks reais do código (logs) | Todos |
| R6 | Seção de drift com limiares concretos (não apenas "monitorar") | Modelos |
| R7 | Artefatos gerados listados com todos os campos do schema JSON/parquet | Calibração + Modelos |
| R8 | Posição no pipeline indicada com setas ou diagrama de dependência | Todos |
| R9 | Seção 9.2 contém fórmula exata do score, distribuição esperada, comportamento não-gaussiano e complexidade computacional | Modelos |
| R10 | Campos do output documentados com descrição e como interpretar cada um | Modelos + Ensembler |
| R11 | Exemplos passo-a-passo para cada feature em `doc_features.md` (podem ser simbólicos, se explicitado) | features.py |
| R12 | Padrões de voto do ensemble documentados com interpretação de negócio | doc_ensembler.md |

### 8.3 Critérios disqualificadores (qualquer um reprova o documento)

| # | Critério |
|---|---|
| D1 | Informação factualmente errada sobre o código (ex: parâmetro com valor errado) |
| D2 | Seção obrigatória do template completamente ausente |
| D3 | Documentação de um arquivo diferente do indicado no nome do doc |
| D4 | Referência bibliográfica com URL inválida/inacessível ou não aderente ao conteúdo citado |
| D5 | Parâmetro em `doc_config.md` sem campo Referência (mesmo que seja "Decisão de domínio") |

---

## 9. Ordem de geração recomendada

Gerar na seguinte ordem para maximizar reuso de contexto entre documentos relacionados:

1. `doc_config_global.md` — lido por todos os outros
2. `doc_config_periodos.md`
3. `doc_config_embeddings.md`
4. `doc_paths.md`
5. `doc_helpers.md`
6. `doc_ingestion.md`
7. `doc_features.md`
8. `doc_config_iqr.md` + `doc_model_iqr.md`
9. `doc_config_isoforest.md` + `doc_model_isoforest.md`
10. `doc_config_eif.md` + `doc_model_eif.md`
11. `doc_config_lof.md` + `doc_model_lof.md`
12. `doc_config_knn.md` + `doc_model_knn.md`
13. `doc_config_ecod.md` + `doc_model_ecod.md`
14. `doc_config_hbos.md` + `doc_model_hbos.md`
15. `doc_config_copod.md` + `doc_model_copod.md`
16. `doc_config_fastabod.md` + `doc_model_fastabod.md`
17. `doc_config_mcd.md` + `doc_model_mcd.md`
18. `doc_config_gmm.md` + `doc_model_gmm.md`
19. `doc_config_kdeadaptive.md` + `doc_model_kdeadaptive.md`
20. `doc_config_benfordregression.md` + `doc_model_benfordregression.md`
21. `doc_model_benford.md`
22. `doc_config_autoencoder.md` + `doc_model_autoencoder.md`
23. `doc_config_tcnautoencoder.md` + `doc_model_tcnautoencoder.md`
24. `doc_ensembler.md` ← **template especial: ver seção 6.1**
25. `doc_analyze_contamination.md`
26. `doc_set_contamination.md`
27. `doc_analyze_embedding.md`
28. `doc_set_embedding.md`
29. `doc_train_embedding_ik.md`

*Nota: itens com `+` devem ser gerados juntos na mesma sessão — o doc de config e o doc do modelo compartilham contexto e referências.*

---

## 10. Notas para o revisor

**O que verificar com prioridade em `doc_config.md`:**
- Verificar 5 parâmetros aleatórios: valor correto vs config.py, URL acessível, intuição coerente com o código
- Campo Referência não pode estar em branco — "Decisão de domínio" é aceitável, ausência não é
- Mais de 20% dos parâmetros com `[VERIFICAR COM AUTOR]` indica pesquisa insuficiente

**O que verificar com prioridade em documentos de modelos:**
- Sinal do score (maior/menor = mais anômalo) — erro aqui invalida toda a seção de análise
- Parâmetros de contamination — valor atual vs valor calibrado (se calibração já foi feita)
- Referências — ao menos uma deve ser o paper original do algoritmo

**O que verificar com prioridade em documentos de calibração:**
- Sequência correta no fluxo (seção 3)
- Artefatos gerados com schema correto

**Campos que frequentemente contêm `[VERIFICAR COM AUTOR]` — são aceitáveis:**
- Tempo de execução em produção (depende do volume real dos dados do BNDES)
- Interpretação de limiares de drift (depende de conhecimento do domínio)
- Justificativas de parâmetros sem comentário explícito no código

---

## 11. Benchmark e ambiente padrão da rodada

Para esta rodada, quando houver tempos de execução:
1. Declarar explicitamente que o valor veio de log benchmark já existente.
2. Registrar no documento o ambiente de execução:
- notebook com processador AMD Ryzen 5 5600U (6 núcleos e 12 threads)
- 16 GB de memória RAM DDR4 3200 MHz
- vídeo integrada AMD Radeon Graphics
- SSD de 238 GB
- sistema operacional de 64 bits
3. Registrar também os recursos do config.py relevantes ao tempo observado (ex.: `*_N_JOBS`, `*_TRAINING_ROWS_CAP`, `*_SCORE_BATCH_SIZE`, parâmetros equivalentes de batch/cap nos demais modelos).
