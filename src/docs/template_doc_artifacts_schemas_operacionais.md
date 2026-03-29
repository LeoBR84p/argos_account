# template_doc_artifacts_schemas_operacionais.md

Última versão em: 29/03/2026

## Output, model payload e meta JSON

---

## 1. Output de anomalias (`.parquet` / `.csv`)

### 1.1 Contrato base (todos os votantes)

| Campo | Tipo esperado | Interpretação operacional |
| --- | --- | --- |
| `id` | string | chave técnica do lancamento |
| `emp` | string | empresa |
| `no_doc` | string | documento contabil |
| `tipo_doc` | string | categoria documental |
| `no_conta_5d` | string | conta contabil reduzida |
| `area_depto` | string | area/departamento |
| `data_lancto` | date/string | data do lancamento |
| `mont_mi` | float | valor monetario bruto |
| `mont_mi_z` ou `mont_mi_wz` | float | magnitude padronizada |
| `atipico` | int/bool | flag final de anomalia |
| `atipico_degree` | float | intensidade da anomalia no modelo |
| `avg` | float | media de referência do grupo |
| `median` | float | mediana de referência do grupo |

### 1.2 Deltas por modelo/grupo

| Campo adicional | Presenca típica | Uso |
| --- | --- | --- |
| `is_new_account` | BenfordRegression, KDEAdaptive | sinaliza conta/grupo novo sem histórico robusto |
| `is_fallback` | BenfordRegression, KDEAdaptive | score obtido por fallback global/hierarquico |
| `shap_*` | modelos com explainability habilitada | atribuicao por feature |

### 1.3 Formatos

- Parquet: compressão snappy.
- CSV: formato BRL para uso humano.

---

## 2. `atipico_degree` — direção e escala

Regra geral de classificação:

- `atipico = 1` quando condicao de threshold do modelo e satisfeita.

Atenção:

- a direção semantica do `atipico_degree` nao e universal por formula crua;
- a documentação do modelo deve declarar explicitamente se maior valor implica maior anomalia apos transformacoes internas.

Checklist mínimo por doc de modelo:

1. formula declarada;
2. direção declarada;
3. regra de threshold declarada.

---

## 3. Modelo serializado (`.joblib` / `.pt`)

### 3.1 Contrato base para `.joblib`

```python
payload = {
  "model": object,
  "feature_names": list[str],
  "fill_values": dict[str, float],
  "threshold_train_model": float,
  "model_type": str,
  "trained_at": str,
  "script_version": str,
}
```

Campos opcionais comuns:

- `scaler` (LOF e similares);
- campos de embedding (dimensoes/fontes);
- estruturas de fallback (BenfordRegression/KDEAdaptive).

### 3.2 Contrato base para `.pt`

- checkpoint de rede neural com pesos e metadados auxiliares definidos pelo modulo.
- a documentação deve indicar:
  - como restaurar o modelo;
  - quais dicts/artefatos complementares sao obrigatorios.

---

## 4. Meta JSON (`*_meta.json`)

### 4.1 Bloco base esperado

| Campo | Tipo | Papel |
| --- | --- | --- |
| `model_type` | string | identificacao do detector |
| `created_at` | string ISO | timestamp de geração |
| `input_files` | object | rastreabilidade de entradas |
| `output_files` | object | rastreabilidade de saídas |
| `parameters` | object | parametros usados na execução |
| `feature_names` | array | ordem efetiva da matriz de score |
| `score_rows` / equivalente | inteiro | volume de score |
| `anomaly_rows` / equivalente | inteiro | volume de anomalias |

### 4.2 Campos de estabilidade/drift (quando presentes)

- `threshold_test_calibrated*`
- `threshold_delta_abs*`
- `threshold_delta_rel*`
- `threshold_stability_warning`
- `drift_stats_all`
- `drift_stats_anomalies`

### 4.3 Deltas por modelo

Cada doc de modelo deve listar apenas os deltas relevantes do seu meta, por exemplo:

- BenfordRegression: blocos `threshold_1d/2d`, `exceedance_rate_*`, `score_groups`.
- IF/EIF/LOF/kNN: `embedding_source`, `embedding_sizes`, `anomaly_degree_definition`.

---

## 5. Arrays `.npy` (quando aplicavel)

Quando houver persistência de NPY, documentar:

1. nome do arquivo;
2. shape e dtype;
3. etapa de pipeline que gera;
4. consumidor;
5. impacto se ausente.

---

## 6. Guidance para secao 8 dos `doc_model_*.md`

Ao documentar um modelo:

1. herdar contrato base deste arquivo;
2. adicionar apenas deltas do modelo;
3. citar dependencias transversais em `template_doc_artifacts_transversais.md`;
4. validar consistencia com checklist oficial.
