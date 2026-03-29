# doc_artifacts_schemas_operacionais.md

Última versão em: 29/03/2026

## 1. Objetivo

Documentar o schema as-is dos artifacts operacionais: output de modelo, payload serializado e meta JSON.

## 2. Schema base de output de anomalia (parquet/csv)

Campos base observados na maioria dos modelos:

| Campo | Tipo observado | Significado |
| --- | --- | --- |
| id | string | identificador técnico do lancamento |
| emp | string | empresa |
| no_doc | string | documento contabil |
| tipo_doc | string | tipo documental |
| no_conta_5d | string | conta reduzida |
| area_depto | string | area/departamento |
| data_lancto | date/string | data do lancamento |
| mont_mi | float | valor monetario bruto |
| mont_mi_z ou mont_mi_wz | float | valor padronizado |
| atipico | int/bool | flag final de anomalia |
| atipico_degree | float | score de anomalia |
| avg | float | media de referência |
| median | float | mediana de referência |

Campos adicionais por modelo (quando presentes):

- is_new_account
- is_fallback
- shap_* e shap_tcn_*

Formato:

- Parquet com compressão snappy.
- CSV em padrão BRL para leitura operacional.

## 3. Payload de modelo serializado

### 3.1 Joblib (modelos classicos)

Estrutura típica observada no projeto:

- model
- feature_names
- fill_values
- threshold_train_model
- model_type
- trained_at
- script_version

Campos extras variam por modelo (scaler, fallback, embedding metadata etc).

### 3.2 PT (modelos neurais)

- autoencoder.pt
- tcnautoencoder.pt

Esses checkpoints dependem dos metadados JSON e dicts auxiliares para re-score completo.

## 4. Meta JSON (as-is)

### 4.1 Bloco recorrente observado

- model_type
- created_at
- input_files
- output_files
- parameters ou config
- feature_names
- threshold/threshold_source (quando aplicavel)
- score_rows / anomaly_rows (ou equivalentes)

### 4.2 Exemplo real: isoforest_meta.json

Campos relevantes observados:

- parameters: n_estimators, contamination, max_samples, bootstrap, random_state, n_jobs
- embedding_sizes e embedding_source
- training_rows, training_rows_fit
- anomaly_degree_definition

### 4.3 Exemplo real: benfordregression_meta.json

Campos relevantes observados:

- threshold_1d, threshold_2d
- threshold_test_calibrated_1d/2d
- threshold_delta_abs_1d/2d
- threshold_delta_rel_1d/2d
- threshold_stability_warning
- score_groups, score_groups_fallback
- drift_stats_all, drift_stats_anomalies

### 4.5 Exemplo real: kdeadaptive_meta.json

Campos relevantes observados:

- threshold, threshold_global
- thresholds_by_size.enabled
- thresholds_by_size.cuts (q1/q2, cut_n_train_small_max, cut_n_train_medium_max)
- thresholds_by_size.thresholds (small, medium, large)
- thresholds_by_size.bucket_counts e fallback_counts
- threshold_test_calibrated, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning
- n_train_distribution, score_groups, score_groups_fallback

### 4.4 Exemplo real: autoencoder_meta.json e tcnautoencoder_meta.json

Campos relevantes observados:

- config completo de treino
- threshold e threshold_source
- train.history por epoca
- input_files e output_files detalhados

## 5. Atipico_degree: direção por modelo

A regra de classificação e dependente do modelo e deve ser lida no doc_model correspondente. Em todos os casos, a secao de artifacts do modelo deve declarar explicitamente:

1. formula do degree
2. direção (maior/menor = mais anomalo)
3. threshold aplicado

Para KDEAdaptive com size buckets habilitado, o threshold aplicado por grupo pode variar pela faixa de n_train; a direção continua maior = mais anomalo pois atipico_degree = score_raw / threshold_da_faixa.

## 6. Regra de documentação para secao 8 dos modelos

- herdar contrato base deste arquivo;
- listar apenas deltas as-is do modelo;
- referenciar artifacts transversais em doc_artifacts_transversais.md.
