# doc_analyze_contamination_single.md

## 1. Identificacao
- **Arquivo:** analyze_contamination_single.py
- **Tipo:** Calibracao assistida de contamination para um unico modelo
- **Execucao tipica:** interativa no terminal com selecao de modelo por nome ou indice

## 2. Objetivo
Executar a analise de contamination para apenas um detector, sem prefilter, para validacao isolada do candidato conservador/central/agressivo e apoio a decisao antes de alterar config.

## 3. Escopo e diferencas vs analyze_contamination.py
1. Processa **um unico modelo** por execucao.
2. Usa **painel_score completo** (prefilter desligado por desenho).
3. Gera artefatos isolados com prefixo `single_<modelo>_<timestamp>` para nao sobrescrever a analise global.
4. Mantem a mesma heuristica de elbow por razao de percentis com MAD.

## 4. Entradas
| Fonte | Conteudo |
|---|---|
| input/processed/painel_score.parquet | Base de score completa |
| src/models/artifacts/*.joblib ou .pt | Payload do modelo selecionado |
| src/models/artifacts/dict_account_autoencoder.json | Dicionario de embeddings (quando aplicavel) |
| src/models/artifacts/dict_unit_autoencoder.json | Dicionario de embeddings (quando aplicavel) |

## 5. Fluxo tecnico
1. Validar arquivos obrigatorios.
2. Carregar e preparar painel_score.
3. Carregar dicionarios de embedding.
4. Carregar/construir matrizes precomputadas (cache).
5. Coletar score somente do modelo selecionado no painel completo.
6. Persistir parquet de score isolado.
7. Calcular elbow (conservador/central/agressivo) no score do modelo.
8. Persistir JSON de analise, template de decisao e relatorio HTML.

## 6. Artefatos gerados
Todos em `src/analyze/`.

| Arquivo | Formato | Conteudo |
|---|---|---|
| scores_raw_single_<modelo>_<timestamp>.parquet | Parquet snappy | id, no_conta_5d, area_depto, score_<modelo> |
| contamination_elbow_analysis_single_<modelo>_<timestamp>.json | JSON | resumo da analise para o modelo selecionado |
| contamination_decisions_template_single_<modelo>_<timestamp>.json | JSON | template para aplicacao manual posterior |
| contamination_elbow_report_single_<modelo>_<timestamp>.html | HTML | painel visual da curva de score/ratio e top percentis |

## 7. Uso no terminal
### 7.1 Modo interativo (menu)
```bash
python src/analyze_contamination_single.py
```
O script exibe uma lista numerada de modelos e pede a selecao no terminal.

### 7.2 Modo nao interativo
```bash
python src/analyze_contamination_single.py --model kdeadaptive
```
ou por indice:
```bash
python src/analyze_contamination_single.py --model 11
```

## 8. Logging
- Etapas registradas no logger geral com eventos `1/9` ate `9/9`.
- Evento final: `analyze_contamination_single - pipeline completo`.
- Resultado inclui o modelo escolhido e a indicacao explicita de `prefilter=False`.

## 9. Integracao com testes
- Arquivo de teste: `unit_tests/test_analyze_contamination_single.py`.
- Integrado ao catalogo 1:1 de unit tests e ao mapeamento de smoke tests em `unit_tests/_config_tests.py`.
