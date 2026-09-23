# doc_analyze_contamination_single.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/analyze_contamination_single.py
- **Tipo:** Calibração assistida de contamination para um único modelo
- **Execução típica:** interativa no terminal com seleção de modelo por nome ou índice

## 2. Objetivo

Executar a análise de contamination para apenas um detector, sem prefilter, para validação isolada do candidato conservador/central/agressivo e apoio à decisão antes de alterar config.

## 3. Escopo e diferenças vs analyze_contamination.py

1. Processa **um único modelo** por execução.
2. Usa os **dados de ajuste** (painel_train + painel_test, amostrados por unidade acima de `CONTAMINATION_ANALYSIS_MAX_ROWS`, como no analyze_contamination.py; ver doc_analyze_contamination.md, secao 3.0), com prefilter desligado por desenho. O painel_score nao e lido.
3. Gera artefatos isolados com prefixo `single_{modelo}_{timestamp}` para não sobrescrever a análise global.
4. Mantém a mesma heurística de elbow do analyze_contamination.py (primeiro pico proeminente do log(delta) entre percentis; ver doc_analyze_contamination.md, seção 3.2).
5. COPOD usa `decision_scores_` da sua amostra de ajuste (tamanho do cap de treino do COPOD, não das linhas analisadas): não há parquet por registro; o JSON marca `included_in_scores_parquet=false` e `n_scores_analyzed`.
6. O JSON e o HTML registram a fonte (`source`, `source_panels`, `source_rows_total`, `source_rows_analyzed`, `sampling`).

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| input/processed/painel_train.parquet + painel_test.parquet | Dados de ajuste do modelo final (fonte dos graus) |
| model_artifacts/*.joblib ou .pt | Payload do modelo selecionado |
| model_artifacts/dict_account_ik.json | Dicionário IK de contas (isoforest/eif/knn/lof) |
| model_artifacts/dict_unit_ik.json | Dicionário IK de áreas (isoforest/eif/knn/lof) |

## 5. Fluxo técnico

1. Validar arquivos obrigatórios.
2. Carregar painel_train + painel_test, amostrar por unidade e preparar.
3. Carregar dicionários de embedding IK.
4. Carregar/construir matrizes precomputadas (cache).
5. Coletar score somente do modelo selecionado no painel completo.
6. Persistir parquet de score isolado (pulado para COPOD/proxy não alinhado).
7. Calcular elbow (conservador/central/agressivo) no score do modelo.
8. Persistir JSON de análise, template de decisão e relatório HTML.

## 6. Artefatos gerados

Todos em `output/analyze/`.

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| scores_raw_single_{modelo}_{timestamp}.parquet | Parquet snappy | id, no_conta_5d, area_depto, source_panel, score_{modelo} (não gerado para COPOD) |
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

- Etapas registradas no logger geral com eventos `1/8` até `8/8`.
- Evento final: `analyze_contamination_single - pipeline completo`.
- Resultado inclui o modelo escolhido e a indicação explícita de `prefilter=False`.

## 9. Integração com testes

- Arquivo de teste: `tests/test_analyze_contamination_single.py`.
- Integrado ao catálogo 1:1 de unit tests e ao mapeamento de smoke tests em `tests/_config_tests.py`.
