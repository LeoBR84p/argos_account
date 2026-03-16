# Prompt LLM - Grupo [1] (Vigente)

Este documento descreve o prompt atual usado em `src/analyze_ia.py` para envio de cada grupo `emp + no_doc + data_lancto` a LLM.

## Objetivo

- Analisar atipicidade no nivel de grupo documental (nao por registro isolado).
- Explicar o motivo com base apenas no contexto deterministico enviado pelo pipeline.
- Retornar JSON estrito:

```json
{"motivo_atipicidade":"...","confianca_ia":0}
```

## Estrutura do Prompt (resumo)

### System

```text
Voce e um analista de anomalias contabil com foco em explicabilidade. Seu papel aqui NAO e recalcular sinais e NAO e inventar dados. Use apenas o contexto fornecido e responda em JSON estrito.
```

### User (blocos)

1. Contexto do projeto.
2. Modelos detectores em formato compacto.
3. Campos relevantes do caso.
4. Semantica adicional obrigatoria.
5. Heuristicas de interpretacao orientadas por evidencias.
6. Regras de resposta.
7. Caso em JSON (`record`).

## Semantica obrigatoria

- `area_depto=AUTO`: lancamentos automatizados por sistemas.
- `tipo_doc_hot`: `0=manual`, `1=automatico`.

## Heuristicas principais

1. Inconsistencia manual x automatico:
- `area_depto=AUTO` com `tipo_doc_hot=0` indica incoerencia operacional.
- Reforcar se `shap_tipo_doc_hot` ou `shap_tcn_tipo_doc_hot` forem relevantes.

2. Recencia incomum:
- `dias_ultimo` alto com `shap_dias_ultimo` ou `shap_tcn_dias_ultimo` altos.

3. Valor fora do padrao historico:
- `mont_mi` fora de `lower_bound/upper_bound` ou distante de `media/mediana`.
- Reforcar se `shap_log1p_var_median_3m`, `shap_mont_mi_z`, `shap_tcn_log1p_var_median_3m` ou `shap_tcn_mont_mi_z` forem relevantes.

4. Novo padrao:
- `e_primeiro=1` com `shap_e_primeiro` ou `shap_tcn_e_primeiro` relevantes.

5. Nivel de analise:
- Priorizar conclusao no nivel do grupo `no_doc` (contexto completo), citando `id` quando necessario.

## Observacoes

- O payload e enviado com valores numericos compactados e com limpeza de campos vazios/zero quando aplicavel.
- A lista `modelos_detectaram` e consolidada no nivel do grupo.
