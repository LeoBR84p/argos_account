# doc_analyze_contamination_single.md

Última versão em: 25/09/2026

## 1. Identificação

- **Arquivo:** src/analyze_contamination_single.py
- **Tipo:** Calibração assistida de contamination para um único modelo
- **Execução típica:** interativa no terminal com seleção de modelo por nome ou índice

## 2. Objetivo

Executar a análise de contamination para apenas um detector, para validação isolada do candidato conservador/central/agressivo e apoio à decisão antes de alterar config.

## 3. Escopo e diferenças vs analyze_contamination.py

1. Processa **um único modelo** por execução.
2. Mesma fonte do analyze_contamination.py: a **distribuicao de referencia persistida no treino** (`payload["recalibration"]["reference"]`; escolha da distribuicao em doc_analyze_contamination.md, secao 3.1). Nenhum painel e lido e nada e repontuado. Artefato sem `recalibration` -> `RecalibrationMissingError` pedindo retreino.
3. Gera artefatos isolados com prefixo `single_{modelo}_{timestamp}` para não sobrescrever a análise global.
4. Mantém a mesma heurística de elbow (primeiro pico proeminente do log(delta) entre percentis; ver doc_analyze_contamination.md, seção 3.2) e o mesmo bloco por modelo no JSON (`analyze_contamination._model_analysis_block`).
5. O JSON e o HTML registram a fonte (`source`, `source_note`, `recalibration_schema_version`) e, no modelo, a distribuicao analisada, a regra do limite e a contamination do artefato.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| model_artifacts/<modelo>.joblib | `payload["recalibration"]` do modelo selecionado |
| model_artifacts/<modelo>_meta.json | fallback da contamination do artefato |

## 5. Fluxo técnico

1. Validar o artefato do modelo selecionado.
2. Ler a distribuicao de referencia persistida no treino.
3. Calcular elbow (conservador/central/agressivo) e persistir JSON de análise e template de decisão.
4. Persistir relatório HTML.

## 6. Artefatos gerados

Todos em `output/analyze/`.

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| contamination_elbow_analysis_single_{modelo}_{timestamp}.json | JSON | resumo da análise para o modelo selecionado |
| contamination_decisions_template_single_{modelo}_{timestamp}.json | JSON | template para aplicação manual posterior |
| contamination_elbow_report_single_{modelo}_{timestamp}.html | HTML | painel visual da distribuicao de referencia, curva percentil x grau, log(delta) e top percentis |

O antigo `scores_raw_single_{modelo}_{timestamp}.parquet` deixou de existir (a distribuicao de referencia nao e alinhada a linhas).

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
python src/analyze_contamination_single.py --model 12
```

## 8. Logging

- Etapas registradas no logger geral com eventos `1/4` até `4/4` (a etapa 2 registra a distribuicao usada, n e a contamination do artefato).
- Evento final: `analyze_contamination_single - pipeline completo`.

## 9. Integração com testes

- Arquivo de teste: `tests/test_analyze_contamination_single.py` (12 testes: main com payload sintetico sem paineis, erro pedindo retreino, artefato ausente, selecao de modelo, bloco compartilhado, templates, HTML e argumentos).
- Integrado ao catálogo 1:1 de unit tests e ao mapeamento de smoke tests em `tests/_config_tests.py`.
