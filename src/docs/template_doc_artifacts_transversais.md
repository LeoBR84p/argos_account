# template_doc_artifacts_transversais.md

Última versão em: 29/03/2026

## Contratos compartilhados por multiplos modelos

---

## 1. `dict_iqr.json`

### 1.1 Papel

Régua estatística por grupo para:

- detector IQR (classificação);
- enriquecimento de referência (`avg`/`median`) nos demais modelos.

### 1.2 Estrutura observada (as-is)

```json
{
  "feature": "mont_mi_w",
  "period": {"start_train": "YYYY-MM-DD", "end_train": "YYYY-MM-DD"},
  "iqr_multiplier": 3.0,
  "rows": [
    {
      "no_conta_5d": "string",
      "area_depto": "string",
      "sign": "positive|negative",
      "iqr": 0.0,
      "lower_bound": 0.0,
      "upper_bound": 0.0,
      "avg": 0.0,
      "median": 0.0
    }
  ],
  "rows_no_conta_1d": [
    {
      "no_conta_1d": "string",
      "sign": "positive|negative",
      "iqr": 0.0,
      "lower_bound": 0.0,
      "upper_bound": 0.0,
      "avg": 0.0,
      "median": 0.0
    }
  ]
}
```

---

## 2. `ruler.json`

### 2.1 Papel

Regua de padronizacao de magnitude para `features.py`:

- salva `mean/std` no treino;
- reaplica no score para construir `mont_mi_z`.

### 2.2 Estrutura observada

```json
{
  "feature": "mont_mi_w",
  "mean": 0.0,
  "std": 1.0
}
```

Nota importante:

- `dict_iqr.json` e `ruler.json` sao artefatos distintos e ativos.

---

## 3. Dicts de embedding

### 3.1 Contrato comum

```json
{
  "embedding_dim": 10,
  "embedding_type": "autoencoder|isolation_kernel|tcn_autoencoder",
  "category_to_vector": {
    "token": [0.0, 0.0]
  }
}
```

### 3.2 Families

- AE: `dict_account_autoencoder.json`, `dict_unit_autoencoder.json`
- IK: `dict_account_ik.json`, `dict_unit_ik.json`
- TCN: `dict_account_tcnautoencoder.json`, `dict_unit_tcnautoencoder.json`

### 3.3 Tokens especiais

- `OOV`: categoria nao vista no treino.
- `AUTO`: area normalizada para vazio/nulo.

---

## 4. `ik_meta.json`

### 4.1 Papel

Registrar qualidade e contexto da geração dos embeddings IK.

### 4.2 Campos relevantes (as-is)

- `trained_at`
- `config` (`ik_embedding_dim`, `ik_n_estimators`, `ik_psi`, `ik_random_state`, `ik_min_lancamentos`)
- blocos `accounts` e `units` com:
  - `n_included`, `n_excluded_rare`
  - `svd_explained_variance`
  - `knn_overlap_at_10`
  - `quality_ok`
  - `output_path`

---

## 5. `result_benford.json`

### 5.1 Papel

Resultado da análise Benford classica (`_benford.py`), usado como artefato forense e de apoio analítico.

### 5.2 Schema

Schema (score_only_schema_version=1):

- envelope: score_only_schema_version, created_at, train_window, contagens, benford_min_n, groups
- groups: por (emp, no_conta_1d), com blocos por teste (1, 2, 12)
- campos por teste: n, df, calc_x2, x2_0.01, x2_0.05, mad, mad_result, freq_real
- contem so dados de START_TRAIN..END_TRAIN; o score (output/benford_score.json) e comparado a esta referencia

Importante:

- esse schema as-is pode divergir de modelos teoricos mais completos com `summary`/`thresholds_mad`.
- no contrato documental, tratar diferenca como `GAP_AS_IS` quando aplicavel.

---

## 6. `.npy` do TCN Autoencoder

Arquivos técnicos observados:

- `tcnautoencoder_train_dense.npy`
- `tcnautoencoder_test_dense.npy`
- `tcnautoencoder_score_dense.npy`
- variantes `*_scalar_dense.npy`, `*_account_idx.npy`, `*_unit_idx.npy`

Uso:

- cache/intermediarios de treino e score no pipeline TCN.

Documentar em cada doc de modelo:

- shape/dtype esperado;
- etapa de geração;
- impacto de ausencia.
