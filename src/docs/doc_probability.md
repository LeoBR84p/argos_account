# doc_probability.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/probability.py
- **Tipo:** Utilitario de análise de confiabilidade do ensemble
- **Execução típica:** leitura dos outputs dos 15 modelos + `config.py` (import; `config.json` so verificado por sha256) + `painel_score.parquet`; exibição de painel textual e escrita de `output/probabilidades.csv` e `output/probabilidades_notas.txt`

---

## 2. Objetivo

Calcular, para cada um dos 15 modelos votantes do ensemble, quatro métricas de confiabilidade estatística:

| Métrica | Pergunta respondida |
| --- | --- |
| **Unicidade** | Que fração dos alertas desse modelo nao foi confirmada por nenhum outro? |
| **1-Cmed/taxa** (`excesso_c_medio_pct`; antes rotulada `P(FP\|Alerta)`) | Quanto o modelo alerta acima da contamination media? E uma razao de contaminations, NAO uma probabilidade de falso positivo (nao usa rotulos). |
| **Wi_Score** | Que fracao dos documentos totalmente atipicos do modelo foi confirmada por pelo menos um outro modelo? |
| **Peso em K** | Qual a contribuição de erro individual desse modelo em uma coalizao de alertas? |

Ao fim, o script imprime e salva o número mínimo de modelos (`k`) que precisam concordar para que a chance de falso positivo seja menor que 1% (confiança 99%) e menor que 0,01% (confiança 99,99%). Quando nem todos os modelos com Wi definido atingem a meta, o k e reportado como `inatingivel` (antes devolvia o numero de modelos, um k que nao atinge a confianca pedida).

---

## 3. Entradas

| Fonte | Conteúdo |
| --- | --- |
| `input/processed/painel_score.parquet` | Baseline total de registros e distribuição por `no_doc` |
| `output/{modelo}.parquet` ou `output/{modelo}.csv` | Saída de cada modelo com colunas `emp`, `no_doc`, `atipico` (o parquet tem precedência; se ausente, modelo permanece na tabela com zeros e aviso) |
| `src/config.py` | Constantes `<MODELO>_CONTAMINATION` (import) |
| `src/config.json` | So verificado: `_meta.config_sha256` precisa bater com o sha256 do config.py (senao `RuntimeError` pedindo `python src/convert_config2json.py`); ausente -> aviso. O hash e calculado com fins de linha normalizados (CRLF -> LF, `convert_config2json.config_text_sha256`): o mesmo config.py com CRLF (checkout no Windows) nao aborta mais. `.gitattributes` fixa `eol=lf` para `src/config.py` e `src/config.json` |
| `model_artifacts/{modelo}_meta.json` | Opcional; `ensemble_eligible: false` exclui o modelo da votacao e das estatisticas (ver 3.1) |

**Mapeamento nome ensemble -> constante de config.py (`_CONFIG_MODEL_KEY`):**

| Modelo ensemble | Prefixo da constante | Tem contamination? |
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

Antes de ler os outputs, o script aplica `outcome_reader._filter_ensemble_eligible`: modelos cujo meta tem `ensemble_eligible: false` (hoje apenas o GMM quando o BIC escolhe k = 1) saem da tabela, de `C_real`, `pct_k2`, unicidade, `Wi_Score`, `Peso em K`, `k_X` e `k cego`, com aviso impresso (e evento JSON no pipeline_log). Meta ausente, ilegivel ou sem a chave mantem o modelo.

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

Taxa esperada de anomalias: media das contaminations CONFIGURADAS dos modelos elegiveis com output:
$$C_{\text{real}} = \frac{1}{|M|} \sum_{i \in M} C_i, \quad M = \{i : C_i \text{ vem do config e o modelo tem output}\}$$

Ficam fora de $M$ os modelos sem contamination no config (IQR, Autoencoder, TCN: a coluna `contamination` mostra a taxa observada, marcada com `*`) e os modelos sem output (nao rodaram). Antes a media misturava as contaminations configuradas com essas taxas observadas (a regra IQR sozinha alerta ~10%) e contava modelos sem output; no sintetico da auditoria (`synth_prob.py`, 12 contaminations do config com media 1,60%, GMM sem output) C_real saia 2,37% e passou a 1,53% (media das 11 configuradas com output). $M$ vazio -> C_real indefinido (`n/a`).

### 4.3 Unicidade ($U_i$)

Fracao dos alertas-no_doc do modelo `i` que nenhum outro modelo confirmou:

$$U_i = \frac{|\{\text{no\_doc} : \text{fully\_atypical}_i = \text{True} \;\wedge\; \text{coverage} = 1\}|}{|\{\text{no\_doc} : \text{fully\_atypical}_i = \text{True}\}|}$$

> **Interpretação:** $U_i = 80\%$ significa que 80% dos documentos cujos registros foram inteiramente marcados pelo modelo `i` nao foram confirmados por nenhum outro modelo — indicio de alto potencial de falso positivo.

### 4.4 1-Cmed/taxa — razao de contaminations (antes "P(FP|Alerta)")

$$\text{excesso}_i = \max\!\left(0,\; 1 - \frac{C_{\text{real}}}{\% \text{Atipicos}_i}\right)$$

onde $\% \text{Atipicos}_i = \text{atypical\_rows}_i / \text{total\_score\_rows}$. So seria $P(\text{FP} \mid \text{Alerta})$ se $C_{\text{real}}$ fosse a taxa verdadeira de anomalias e todas as anomalias verdadeiras estivessem entre os alertas do modelo; como nenhuma das duas hipoteses e verificada (nao ha rotulos), a quantidade e apenas a fracao dos alertas do modelo acima da contamination media. Coluna `1-Cmed/taxa` na tabela e `excesso_c_medio_pct` no CSV.

> **Exemplo:** $C_{\text{real}} = 1\%$, $\% \text{Atipicos}_{iqr} = 16.61\%$: excesso $= 1 - 0.01/0.1661 \approx 94\%$.

Se $\% \text{Atipicos}_i < C_{\text{real}}$, o excesso e 0. Modelo sem nenhum alerta ($\% \text{Atipicos}_i = 0$, inclusive output ausente) ou C_real indefinido: excesso indefinido (`n/a` na tabela, vazio no CSV). Antes aparecia como 100%, o maximo, que e o limite oposto ao correto ($C/\text{taxa} \to \infty$ quando a taxa $\to 0$).

### 4.5 Wi_Score — Score de Confiança por Consenso

Fracao dos documentos totalmente atipicos do modelo `i` confirmados por pelo menos um outro modelo (intersecao com o consenso; funcao compartilhada `outcome_reader._compute_model_wi_scores`):

$$w_i = \frac{|\{\text{doc} : \text{fully\_atypical}_i \wedge \text{coverage} \ge 2\}|}{|\{\text{doc} : \text{fully\_atypical}_i\}|}$$

- Modelo sem nenhum documento totalmente atipico: peso indefinido (`n/a` na tabela, vazio no CSV), fora de $\bar{P}_{err}$ e de $k_X$.
- $w_i$ mede concordancia com o consenso, nao precisao confirmada por revisao.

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

onde $w_{(1)} \ge w_{(2)} \ge \cdots \ge w_{(15)}$ e a ordenação decrescente. Sem k que satisfaca a desigualdade (todos os modelos juntos nao chegam a meta), o resultado e `inatingivel` (`None`).

> **Exemplo:** $k_{99\%} = 2$ significa que se os 2 modelos mais confiaveis concordarem, a chance de FP conjunto cai abaixo de 1%.

### 4.9 k cego dinamico com fator de conversao ($\phi$)

Para o cenario operacional em que a auditoria histórica indica precisão de revisao abaixo de 100%, usa-se o fator:

$$\phi = P(E\mid A)$$

Padrão: $\phi$ estimado do registro de revisoes do piloto (secao "Estimativa de phi"); sem revisoes, 0.25. `--phi` sobrescreve.

Com isso, para uma meta de erro de mesa ($E_{alvo}$), o k cego dinamico e:

$$k_{atualizado} = \frac{\log(E_{alvo} / \phi)}{\log(\bar{P}_{err})}$$

onde:

- $\bar{P}_{err}$ e a media de `Peso em K` de todos os modelos com Peso definido (inclusive Peso 0); modelos sem nenhum documento totalmente atipico (Peso indefinido, `n/a`) ficam de fora.
- O valor final aplicado pelo script respeita piso de votantes:

$$k_{cego} = \max(k_{atualizado}, \text{min\_voters})$$

Parametros operacionais no script:

- `--phi` (padrão: estimado do registro de revisoes; 0.25 sem revisoes)
- `--min-voters` (padrão `5`)

Regra de segurança:

- Se nao houver nenhum modelo com Peso em K definido, o k cego e marcado como nao aplicavel e o script informa isso no print e nas notas.

---

## 5. Algoritmo (fluxo de execução)

```text
1. Carregar painel_score.parquet -> total_score_rows, no_doc_total_counts
2. Importar config.py -> contamination por modelo; verificar sha256 do config.json
2b. Excluir modelos com ensemble_eligible=false no meta (aviso) e ajustar min_voters / ENSEMBLER_MIN_MODELS
    para min(k, n_elegiveis) quando necessario (aviso)
3. Para cada modelo elegivel (ordenado por arquivo-fonte):
   a. Localizar output (.parquet; .csv so sem parquet)
   b. Se output ausente: usar zeros e registrar aviso
   c. Filtrar atipico == 1 -> atypical_rows, model_no_doc_counts
   d. Calcular fully_atypical (eq entre contagens)
   e. Acumular coverage_by_model
   f. Registrar contamination (config ou fallback *)

4. Calcular pct_k2 e C_real (media das contaminations do config dos modelos com output; None se nenhum)
5. Para cada modelo:
   a. Unicidade = exclusive / total_alerts
   b. excesso_c_medio = max(0, 1 - C_real / atyp_pct)   (razao de contaminations; None se atyp_pct = 0 ou C_real None)
   c. Wi_Score = |FA_i e cobertura >= 2| / |FA_i|        (None sem FA_i)
   d. Peso_K = 1 - Wi_Score

6. Calcular k_99 e k_9999 (sort DESC por wi, produto acumulado; None = inatingivel)
7. Imprimir tabela ASCII
8. Salvar output/probabilidades.csv e output/probabilidades_notas.txt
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
| `1-Cmed/taxa` | Razao de contaminations `max(0, 1 - C_real / % atipicos)` (nao e P(FP\|Alerta)) |
| `Wi_Score` | Fracao dos documentos totalmente atipicos confirmados por outro modelo (em %; `n/a` = indefinido) |
| `Peso em K` | `1 - Wi` (em %; `n/a` = indefinido) |

Apos a tabela:

```text
k cego (phi=..., min_voters=...) para 99%    = Xc modelo(s)
k cego (phi=..., min_voters=...) para 99.99% = Yc modelo(s)
k_X (melhores Wi primeiro) para 99%    = N modelo(s) | inatingivel
k_X (melhores Wi primeiro) para 99.99% = N modelo(s) | inatingivel
```

### 6.2 output/probabilidades.csv

- Separador `;`, encoding UTF-8, sem linhas de rodape (parseavel).
- Uma linha por modelo: `modelo;reg_atipicos;pct_atipicos;no_docs_atipicos;pct_no_docs;contamination;contamination_from_config;unicidade;excesso_c_medio_pct;wi_score_pct;peso_em_k_pct`.
- `wi_score_pct`/`peso_em_k_pct` em percentual (vazios quando indefinidos); `contamination` vazio (NaN) quando nao configurado.
- `output/probabilidades_notas.txt`: `C_real`, `pct_k2`, os `k` (ou `inatingivel`), `phi`, `min_voters`, `P_err_medio`, modelos excluidos e a interpretação das colunas.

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
| `src/config.py` / `src/config.json` | config.py e a fonte dos valores de `contamination`; config.json so e conferido (sha256) |
| `src/analyze_contamination.py` / `src/set_contamination.py` | Geram/aplicam os valores de `contamination` em config.py (set_contamination regenera config.json) |

---

## 9. Notas sobre interpretação

- **Unicidade alta + W baixo**: modelo com perfil de "rede de arrasto" — alerta muito, confirma pouco. Util como sensor de larga cobertura, nao como evidencia isolada.
- **Wi_Score = 1.0**: todo o universo de alertas do modelo esta contido no consenso de $k \ge 2$; alta precisão relativa.
- **k_99 = 1**: existe pelo menos um modelo tao preciso que sua concordancia isolada ja e suficiente para 99% de confiança.
- **C_real**: e uma estimativa de primeira ordem, so com as contaminations configuradas (modelos com fallback `*` e sem output ficam fora); em producao, os valores calibrados por `analyze_contamination.py` devem substituir os defaults.

## Estimativa de phi (piloto)

- Definicao: phi = P(erro | documento sinalizado), a fracao dos documentos `(emp, no_doc)` enviados a revisao que se confirmam como erro real.
- Fonte: `input/revisoes/revisoes_piloto.csv` (`emp;no_doc;erro;data_revisao;analista;observacao`), lido por `src/phi_estimator.py`; `python src/phi_estimator.py --init` cria o registro com esse cabecalho.
- Chave do documento: `(emp, no_doc)`, a mesma do `outcome_reader` (no_doc sozinho colide entre empresas). Para cada chave vale a ultima revisao decidida (por `data_revisao`, depois ordem no arquivo). Registro antigo sem a coluna `emp`: aceito com AVISO, emp vazio em todas as linhas e chave so `no_doc` (o mesmo no_doc de duas empresas conta como um documento; no exemplo da auditoria `phi_emp.py`, 0001/123 erro e 0002/123 legitimo viravam 1 documento legitimo, phi 0,1667; com `emp`, 3 documentos e 1 erro, phi = 2/7 = 0,2857).
- Formula: phi = (erros + a) / (revisados + a + b), com prior Beta(a, b) = Beta(`PHI_PRIOR_ERRORS`, `PHI_PRIOR_NON_ERRORS`) = Beta(1, 3), media 0,25 e peso de 4 revisoes. Intervalo de credibilidade de `PHI_CREDIBLE_LEVEL` (90%) pelos quantis da posterior.
- Sem registro ou sem revisoes decididas, phi = 0,25. `--phi` sobrescreve a estimativa (padrao do `--phi` = a estimativa).
- `data_revisao` aceita AAAA-MM-DD (ISO) e dd/mm/aaaa, detectados por linha (dayfirst so para dd/mm).
- O valor e impresso em cada execucao de `probability.py` e `outcome_reader.py`, com a fonte, o numero de revisoes e o intervalo.
