# doc_analyze_contamination_single.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/analyze_contamination_single.py
- **Tipo:** Calibração assistida de contamination para um único modelo
- **Execução típica:** interativa no terminal com seleção de modelo por nome ou índice

## 2. Objetivo

Executar a análise de contamination para apenas um detector, sem prefilter, para validação isolada do candidato conservador/central/agressivo e apoio à decisão antes de alterar config.

## 3. Escopo e diferenças vs analyze_contamination.py

1. Processa **um único modelo** por execução.
2. Usa **painel_score completo** (prefilter desligado por desenho).
3. Gera artefatos isolados com prefixo `single_{modelo}_{timestamp}` para não sobrescrever a análise global.
4. Mantém a mesma heurística de elbow por razão de percentis com MAD.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| input/processed/painel_score.parquet | Base de score completa |
| model_artifacts/*.joblib ou .pt | Payload do modelo selecionado |
| model_artifacts/dict_account_autoencoder.json | Dicionário de embeddings (quando aplicável) |
| model_artifacts/dict_unit_autoencoder.json | Dicionário de embeddings (quando aplicável) |

## 5. Fluxo técnico

1. Validar arquivos obrigatórios.
2. Carregar e preparar painel_score.
3. Carregar dicionários de embedding.
4. Carregar/construir matrizes precomputadas (cache).
5. Coletar score somente do modelo selecionado no painel completo.
6. Persistir parquet de score isolado.
7. Calcular elbow (conservador/central/agressivo) no score do modelo.
8. Persistir JSON de análise, template de decisão e relatório HTML.

## 6. Artefatos gerados

Todos em `output/analyze/`.

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| scores_raw_single_{modelo}_{timestamp}.parquet | Parquet snappy | id, no_conta_5d, area_depto, score_{modelo} |
| contamination_elbow_analysis_single_{modelo}_{timestamp}.json | JSON | resumo da análise para o modelo selecionado |
| contamination_decisions_template_single_{modelo}_{timestamp}.json | JSON | template para aplicação manual posterior |
| contamination_elbow_report_single_{modelo}_{timestamp}.html | HTML | painel visual da curva de score/ratio e top percentis |

## 7. Uso no terminal

### 7.1 Modo interativo (menu)

```bash
python src/analyze_contamination_single.py
```

O script exibe uma lista numerada de modelos e pede a seleção no terminal.

### 7.2 Modo não interativo

```bash
python src/analyze_contamination_single.py --model kdeadaptive
```

ou por índice:

```bash
python src/analyze_contamination_single.py --model 11
```

## 8. Logging

- Etapas registradas no logger geral com eventos `1/9` até `9/9`.
- Evento final: `analyze_contamination_single - pipeline completo`.
- Resultado inclui o modelo escolhido e a indicação explícita de `prefilter=False`.

## 9. Integração com testes

- Arquivo de teste: `tests/test_analyze_contamination_single.py`.
- Integrado ao catálogo 1:1 de unit tests e ao mapeamento de smoke tests em `tests/_config_tests.py`.
