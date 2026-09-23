# doc_probability.md

Última versão em: 22/09/2026

## 1. Identificação

- **Arquivo:** src/probability.py
- **Tipo:** Utilitario de análise de confiabilidade do ensemble
- **Execução típica:** leitura dos outputs dos 15 modelos + `config.json` + `painel_score.parquet`; exibição de painel textual e escrita de `output/probabilidades.csv`

---

## 2. Objetivo

Calcular, para cada um dos 15 modelos votantes do ensemble, quatro métricas de confiabilidade estatística:

| Métrica | Pergunta respondida |
| --- | --- |
| **Unicidade** | Que fração dos alertas desse modelo nao foi confirmada por nenhum outro? |
| **P(FP\|Alerta)** | Se a taxa real de anomalias for `C_real`, qual a probabilidade de um alerta desse modelo ser falso positivo? |
| **Wi_Score** | Qual o score de confiança desse modelo relativo ao consenso do ensemble? |
| **Peso em K** | Qual a contribuição de erro individual desse modelo em uma coalizao de alertas? |

Ao fim, o script imprime e salva o número mínimo de modelos (`k`) que precisam concordar para que a chance de falso positivo seja menor que 1% (confiança 99%) e menor que 0,01% (confiança 99,99%).

---

## 3. Entradas

| Fonte | Conteúdo |
| --- | --- |
| `input/processed/painel_score.parquet` | Baseline total de registros e distribuição por `no_doc` |
| `output/{modelo}.parquet` ou `output/{modelo}.csv` | Saída de cada modelo com coluna `atipico` (usa o arquivo mais recente; se ausente, modelo permanece na tabela com zeros) |
| `src/config.json` | Campo `models.<chave>.contamination` para cada modelo que tenha esse parametro |
| `model_artifacts/{modelo}_meta.json` | Opcional; `ensemble_eligible: false` exclui o modelo da votacao e das estatisticas (ver 3.1) |

**Mapeamento nome ensemble -> chave config.json:**

| Modelo ensemble | Chave config.json | Tem contamination? |
| --- | --- | --- |
| `iqr` | — | Nao (usa `IQR_MULTIPLIER`) |
| `isoforest` | `isofor` | Sim |
| `lof` | `lof` | Sim |
| `autoencoder` | `autoencoder` | Nao (usa `anomaly_significance_level`) |
| `tcnautoencoder` | `tcn_autoencoder` | Nao (usa `anomaly_significance_level`) |
| `ecod` | `ecod` | Sim |
| `hbos` | `hbos` | Sim |
| `copod` | `copod` | Sim |
| `benfordregression` | `benfordregression` | Sim |
| `kdeadaptive` | `kdeadaptive` | Sim |
| `eif` | `eif` | Sim |
| `knn` | `knn` | Sim |
| `fastabod` | `fastabod` | Sim |
| `mcd` | `mcd` | Sim |
| `gmm` | `gmm` | Sim |

Modelos sem `contamination` no config usam o proprio `% atipicos` como fallback (marcado com `*` na tabela).

### 3.1 Elegibilidade para a votacao

Antes de ler os outputs, o script aplica `outcome_reader._filter_ensemble_eligible`: modelos cujo meta tem `ensemble_eligible: false` (hoje apenas o GMM quando o BIC escolhe k = 1) saem da tabela, de `C_real`, `pct_k2`, unicidade, `Wi_Score`, `Peso em K`, `k_X` e `k cego`, com aviso impresso (e `logger.warning`). Meta ausente, ilegivel ou sem a chave mantem o modelo.

Com menos modelos elegiveis que o k pedido, o script usa `min(k, n_elegiveis)` (minimo 1) e imprime aviso explicito, sem falhar:

- `--min-voters` (piso do k cego) -> `min(min_voters, n_elegiveis)`;
- `ENSEMBLER_MIN_MODELS` (k do ensemble usado pelo outcome_reader) -> `min(ENSEMBLER_MIN_MODELS, n_elegiveis)`, exibido como `k do ensemble (ENSEMBLER_MIN_MODELS) efetivo` e registrado nas notas.

As notas (`probabilidades_notas.txt`) listam os modelos excluidos e o numero de elegiveis.

---

## 4. Definições e Formulas

### 4.1 Terminologia

- **`total_score_rows`**: número total de registros em `painel_score.parquet`.
- **`total_unique_no_doc`**: número de `no_doc` unicos em `painel_score.parquet`.
- **`atypical_rows_i`**: registros com `atipico == 1` no output do modelo `i`.
- **`model_no_doc_counts_i`**: serie indexada por `no_doc`, com contagem de registros atipicos por no_doc no output do modelo `i`.
- **`fully_atypical_i`**: boolean series — True para `no_doc` em que **todos** os registros do score foram classificados como atipicos pelo modelo `i`:

$$\text{fully\_atypical}_i[\text{no\_doc}] = \left( \text{model\_no\_doc\_counts}_i[\text{no\_doc}] = \text{total\_no\_doc\_counts}[\text{no\_doc}] \right)$$

- **`coverage_by_model`**: serie contando quantos modelos marcaram todos os registros de cada `no_doc` como atipicos:

$$\text{coverage}[\text{no\_doc}] = \sum_{i=1}^{15} \mathbb{1}[\text{fully\_atypical}_i[\text{no\_doc}]]$$

- **`pct_k2`**: fracao de `no_doc` com cobertura >= 2:

$$\text{pct\_k2} = \frac{|\{\text{no\_doc} : \text{coverage} \ge 2\}|}{\text{total\_unique\_no\_doc}}$$

### 4.2 Contaminação e C_real

Para modelos com `contamination` configurado:
$$C_i = \text{config.json}[\text{modelos}][i][\text{contamination}]$$

Para modelos sem `contamination` (IQR, Autoencoder, TCN):
$$C_i = \frac{\text{atypical\_rows}_i}{\text{total\_score\_rows}} \quad \text{(marcado com *)}$$

Taxa real esperada de anomalias (media das contaminacoes da tabela):
$$C_{\text{real}} = \frac{1}{15} \sum_{i=1}^{15} C_i$$

### 4.3 Unicidade ($U_i$)

Fracao dos alertas-no_doc do modelo `i` que nenhum outro modelo confirmou:

$$U_i = \frac{|\{\text{no\_doc} : \text{fully\_atypical}_i = \text{True} \;\wedge\; \text{coverage} = 1\}|}{|\{\text{no\_doc} : \text{fully\_atypical}_i = \text{True}\}|}$$

> **Interpretação:** $U_i = 80\%$ significa que 80% dos documentos cujos registros foram inteiramente marcados pelo modelo `i` nao foram confirmados por nenhum outro modelo — indicio de alto potencial de falso positivo.

### 4.4 P(FP|Alerta) — Probabilidade de Falso Positivo

Dado que um modelo alerta para um registro, e dado que a taxa real de anomalias e $C_{\text{real}}$, a probabilidade de que o alerta seja falso positivo e:

$$P(\text{FP} \mid \text{Alerta}_i) = \max\!\left(0,\; 1 - \frac{C_{\text{real}}}{\% \text{Atipicos}_i}\right)$$

onde $\% \text{Atipicos}_i = \text{atypical\_rows}_i / \text{total\_score\_rows}$.

> **Exemplo:** $C_{\text{real}} = 1\%$, $\% \text{Atipicos}_{iqr} = 16.61\%$:
> $$P(\text{FP} \mid \text{Alerta}_{iqr}) = 1 - \frac{0.01}{0.1661} \approx 94\%$$

Se $\% \text{Atipicos}_i < C_{\text{real}}$ (modelo mais restritivo que a contaminação esperada), $P(\text{FP}) = 0$.

### 4.5 Wi_Score — Score de Confiança por Consenso

Razao entre a taxa de consenso ($k \ge 2$) e a taxa de alerta do modelo `i`:

$$w_i = \min\!\left(1.0,\; \frac{\text{pct\_k2}}{\text{unique\_no\_doc\_pct}_i}\right)$$

- Se a taxa do modelo for menor ou igual ao consenso: $w_i = 1.0$ (toda cobertura do modelo esta dentro do consenso).
- Se o modelo alerta muito alem do consenso: $w_i < 1$ (parte dos alertas nao e confirmada).

> **Interpretação:** $w_i = 0.45$ para o IQR significa que apenas 45% dos seus alertas-no_doc coincidem com o consenso de pelo menos 2 modelos.

**Apresentação na tabela/CSV:** o script exibe e salva esta métrica como percentual:

$$\text{Wi\_Score\_%} = 100 \times w_i$$

### 4.6 Peso em K ($1 - w_i$)

Probabilidade de erro individual do modelo `i` quando incluso numa coalizao de alertas:

$$\text{Peso em K}_i = 1 - w_i$$

**Apresentação na tabela/CSV:** o script exibe e salva esta métrica como percentual:

$$\text{Peso em K\_%} = 100 \times (1 - w_i)$$

### 4.7 Confiança Conjunta de uma Coalizao

Para um conjunto $K$ de modelos que acusaram o mesmo `no_doc`, a probabilidade de que o alerta seja um falso positivo e:

$$P(\text{FP conjunto}) = \prod_{i \in K} (1 - w_i)$$

A confiança e $1 - P(\text{FP conjunto})$.

### 4.8 k para Confiança de X%

Para determinar o número mínimo de modelos necessarios para atingir um limiar de confiança, o algoritmo usa os modelos mais confiaveis primeiro (ordem decrescente de $w_i$):

$$k_{X} = \min\!\left\{k : \prod_{j=1}^{k} (1 - w_{(j)}) < 1 - X\right\}$$

onde $w_{(1)} \ge w_{(2)} \ge \cdots \ge w_{(15)}$ e a ordenação decrescente.

> **Exemplo:** $k_{99\%} = 2$ significa que se os 2 modelos mais confiaveis concordarem, a chance de FP conjunto cai abaixo de 1%.

### 4.9 k cego dinamico com fator de conversao ($\phi$)

Para o cenario operacional em que a auditoria histórica indica precisão de revisao abaixo de 100%, usa-se o fator:

$$\phi = P(E\mid A)$$

No arranque do projeto, adota-se $\phi = 0.25$.

Com isso, para uma meta de erro de mesa ($E_{alvo}$), o k cego dinamico e:

$$k_{atualizado} = \frac{\log(E_{alvo} / \phi)}{\log(\bar{P}_{err})}$$

onde:

- $\bar{P}_{err}$ e a media de `Peso em K` dos modelos com `Peso em K > 0`.
- O valor final aplicado pelo script respeita piso de votantes:

$$k_{cego} = \max(k_{atualizado}, \text{min\_voters})$$

Parametros operacionais no script:

- `--phi` (padrão `0.25`)
- `--min-voters` (padrão `5`)

Regra de segurança:

- Se nao houver nenhum modelo com `Peso em K > 0`, o k cego e marcado como nao aplicavel e o script informa isso no print/CSV.

---

## 5. Algoritmo (fluxo de execução)

```text
1. Carregar painel_score.parquet -> total_score_rows, no_doc_total_counts
2. Ler config.json -> contamination por modelo
2b. Excluir modelos com ensemble_eligible=false no meta (aviso) e ajustar min_voters / ENSEMBLER_MIN_MODELS
    para min(k, n_elegiveis) quando necessario (aviso)
3. Para cada modelo elegivel (ordenado por arquivo-fonte):
   a. Localizar output mais recente (.parquet ou .csv)
   b. Se output ausente: usar zeros e registrar aviso
   c. Filtrar atipico == 1 -> atypical_rows, model_no_doc_counts
   d. Calcular fully_atypical (eq entre contagens)
   e. Acumular coverage_by_model
   f. Registrar contamination (config ou fallback *)

4. Calcular pct_k2 e C_real
5. Para cada modelo:
   a. Unicidade = exclusive / total_alerts
   b. P(FP|Alerta) = max(0, 1 - C_real / atyp_pct)
   c. Wi_Score = min(1, pct_k2 / unique_no_doc_pct)
   d. Peso_K = 1 - Wi_Score

6. Calcular k_99 e k_9999 (sort DESC por wi, produto acumulado)
7. Imprimir tabela ASCII
8. Salvar output/probabilidades.csv (com notas de rodape)
```

---

## 6. Saídas

### 6.1 Print no terminal

Tabela com uma linha por modelo e as seguintes colunas:

| Coluna | Descricao |
| --- | --- |
| `modelo` | Nome do modelo |
| `reg atipicos` | Total de registros com `atipico == 1` |
| `%` | `atypical_rows / total_score_rows * 100` |
| `no_docs` | no_docs com ao menos um registro atipico |
| `% no_docs` | `unique_no_doc / total_unique_no_doc * 100` |
| `contamination` | Contaminação configurada (ou `%*` se fallback) |
| `unicidade` | $U_i$ em percentual |
| `P(FP\|Alerta)` | Probabilidade de falso positivo dado alerta |
| `Wi_Score` | Chance estimada de o modelo estar correto (em %) |
| `Peso em K` | Chance estimada de o modelo estar errado (em %) |

Apos a tabela:

```text
k cego (phi=..., min_voters=...) para 99%    = Xc modelo(s)
k cego (phi=..., min_voters=...) para 99.99% = Yc modelo(s)
```

Nota de rodape exibida:

```text
Wi_Score e a chance estimada do modelo estar correto; Peso em K e a chance estimada de estar errado
```

### 6.2 output/probabilidades.csv

- Separador `;`, encoding UTF-8.
- Uma linha por modelo com as métricas numericas.
- Colunas `wi_score_pct` e `peso_em_k_pct` sao gravadas em percentual.
- Notas de rodape com `C_real`, `pct_k2`, os valores de `k`, `phi`, `min_voters`, `P_err_medio` e a interpretação de `Wi_Score`/`Peso em K`.

---

## 7. Uso no terminal

```bash

# Execucao completa (imprime + salva CSV)

python src/probability.py

# Execucao com calibragem cega customizada

python src/probability.py --phi 0.25 --min-voters 5

# Apenas prints, sem salvar arquivo

python src/probability.py --only-prints
```

---

## 8. Relação com outros scripts

| Script | Relação |
| --- | --- |
| `src/outcome_reader.py` | Reutiliza `_load_score_baseline`, `_find_latest_model_output`, `_load_output_rows_and_no_doc_counts`, `_filter_ensemble_eligible`, `_resolve_min_models` e `ENSEMBLE_MODELS` |
| `model_artifacts/<m>_meta.json` | Chave `ensemble_eligible` (hoje gravada por `src/models/_gmm.py`) |
| `src/config.json` | Fonte dos valores de `contamination` por modelo |
| `src/analyze_contamination.py` | Gera os valores de `contamination` que acabam persistidos em `config.json` |

---

## 9. Notas sobre interpretação

- **Unicidade alta + W baixo**: modelo com perfil de "rede de arrasto" — alerta muito, confirma pouco. Util como sensor de larga cobertura, nao como evidencia isolada.
- **Wi_Score = 1.0**: todo o universo de alertas do modelo esta contido no consenso de $k \ge 2$; alta precisão relativa.
- **k_99 = 1**: existe pelo menos um modelo tao preciso que sua concordancia isolada ja e suficiente para 99% de confiança.
- **C_real**: e uma estimativa de primeira ordem. Modelos com fallback (`*`) inflam a media; em producao, os valores calibrados por `analyze_contamination.py` devem substituir os defaults.

## Estimativa de phi (piloto)

- Definicao: phi = P(erro | documento sinalizado), a fracao dos `no_doc` enviados a revisao que se confirmam como erro real.
- Fonte: `input/revisoes/revisoes_piloto.csv` (`no_doc;erro;data_revisao;analista;observacao`), lido por `src/phi_estimator.py`.
- Formula: phi = (erros + a) / (revisados + a + b), com prior Beta(a, b) = Beta(`PHI_PRIOR_ERRORS`, `PHI_PRIOR_NON_ERRORS`) = Beta(1, 3), media 0,25 e peso de 4 revisoes. Intervalo de credibilidade de `PHI_CREDIBLE_LEVEL` (90%) pelos quantis da posterior.
- Sem registro ou sem revisoes decididas, phi = 0,25. `--phi` sobrescreve a estimativa.
- O valor e impresso em cada execucao de `probability.py` e `outcome_reader.py`, com a fonte, o numero de revisoes e o intervalo.
