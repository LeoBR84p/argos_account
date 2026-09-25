# doc_paths.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/paths.py
- **Tipo:** Catálogo central de constantes de caminho do projeto
- **Execução típica:** importado por scripts de pipeline, modelos e análise

## 2. Objetivo

Documentar as constantes de caminhos de src/paths.py e seu papel no fluxo de dados do pipeline.

## 3. Estrutura de diretórios

| Constante | Caminho relativo | Conteúdo |
| --- | --- | --- |
| SRC_DIR | src/ | Código-fonte do projeto |
| PROJ_DIR | . | Raiz do runtime: a raiz do repositório, ou `CONTABIL_RUNTIME_ROOT` quando definida (o pytest aponta para um diretório temporário via `conftest.py`) |
| MODELS_DIR | src/models/ | Implementações dos detectores |
| MODEL_ARTIFACTS_DIR | model_artifacts/ | Modelos serializados, metadados e dicionários |
| INPUT_DIR | input/ | Dados de entrada |
| PROCESSED_DIR | input/processed/ | Painéis processados para treino/teste/score |
| OUTPUT_DIR | output/ | Saídas tabulares por modelo e ensemble |
| ANALYZE_DIR | output/analyze/ | Artefatos analíticos complementares (ex.: analyze_ia) |
| LOG_DIR | log/ | Logs JSONL de execução, drift e testes |

## 4. Paths por categoria

### Painéis de entrada/processados

| Constante | Arquivo | Gerado por | Consumido por |
| --- | --- | --- | --- |
| RAW_LEDGER_PATH | input/lanc_contabeis_sap.parquet | src/ingestion.py | src/features.py, src/models/_benford.py |
| PANEL_TRAIN_PATH | input/processed/painel_train.parquet | src/features.py | src/train_embedding_ik.py, src/models/_*.py, src/analyze_embedding.py |
| PANEL_TEST_PATH | input/processed/painel_test.parquet | src/features.py | src/models/_*.py (modelos que usam teste) |
| PANEL_SCORE_PATH | input/processed/painel_score.parquet | src/features.py | src/models/_*.py, src/outcome_reader.py, src/probability.py, src/analyze_contamination.py |
| PANEL_SCORE_CONTEXT_PATH | input/processed/painel_score_context.parquet | src/features.py (modos normal e --score-only) | src/models/_tcnautoencoder.py no score (contexto das primeiras janelas de cada grupo; linhas nunca pontuadas) |

### Modelos e metadados

| Constante | Arquivo | Gerado por | Consumido por |
| --- | --- | --- | --- |
| AUTOENCODER_MODEL_PATH / AUTOENCODER_META_PATH | model_artifacts/autoencoder.pt, autoencoder_meta.json | src/models/_autoencoder.py | Reexecução do próprio modelo e análise técnica |
| TCN_AUTOENCODER_MODEL_PATH / TCN_AUTOENCODER_META_PATH | model_artifacts/tcnautoencoder.pt, tcnautoencoder_meta.json | src/models/_tcnautoencoder.py | Reexecução do próprio modelo e análise técnica |
| ISOFOREST_MODEL_PATH / ISOFOREST_META_PATH | model_artifacts/isoforest.joblib, isoforest_meta.json | src/models/_isoforest.py | Reexecução do próprio modelo e análise técnica |
| LOF_MODEL_PATH / LOF_META_PATH | model_artifacts/lof.joblib, lof_meta.json | src/models/_lof.py | Reexecução do próprio modelo e análise técnica |
| ECOD_MODEL_PATH / ECOD_META_PATH | model_artifacts/ecod.joblib, ecod_meta.json | src/models/_ecod.py | Reexecução do próprio modelo e análise técnica |
| HBOS_MODEL_PATH / HBOS_META_PATH | model_artifacts/hbos.joblib, hbos_meta.json | src/models/_hbos.py | Reexecução do próprio modelo e análise técnica |
| COPOD_MODEL_PATH / COPOD_META_PATH | model_artifacts/copod.joblib, copod_meta.json | src/models/_copod.py | Reexecução do próprio modelo e análise técnica |
| BENFORDREGRESSION_MODEL_PATH / BENFORDREGRESSION_META_PATH | model_artifacts/benfordregression.joblib, benfordregression_meta.json | src/models/_benfordregression.py | Reexecução do próprio modelo e análise técnica |
| KDEADAPTIVE_MODEL_PATH / KDEADAPTIVE_META_PATH | model_artifacts/kdeadaptive.joblib, kdeadaptive_meta.json | src/models/_kdeadaptive.py | Reexecução do próprio modelo e análise técnica |
| EIF_MODEL_PATH / EIF_META_PATH | model_artifacts/eif.joblib, eif_meta.json | src/models/_eif.py | Reexecução do próprio modelo e análise técnica |
| KNN_MODEL_PATH / KNN_META_PATH | model_artifacts/knn.joblib, knn_meta.json | src/models/_knn.py | Reexecução do próprio modelo e análise técnica |
| FABOD_MODEL_PATH / FABOD_META_PATH | model_artifacts/fastabod.joblib, fastabod_meta.json | src/models/_fastabod.py | Reexecução do próprio modelo e análise técnica |
| MCD_MODEL_PATH / MCD_META_PATH | model_artifacts/mcd.joblib, mcd_meta.json | src/models/_mcd.py | Reexecução do próprio modelo e análise técnica |
| GMM_MODEL_PATH / GMM_META_PATH | model_artifacts/gmm.joblib, gmm_meta.json | src/models/_gmm.py | Reexecução do próprio modelo e análise técnica |
| BENFORD_RESULT_JSON_PATH | model_artifacts/result_benford.json | src/models/_benford.py | Referência Benford do treino (START_TRAIN..END_TRAIN) |
| BENFORD_SCORE_JSON_PATH | output/benford_score.json | src/models/_benford.py | Benford do período de score comparado à referência do treino |

### Outputs de modelos e do ensemble

| Constante | Arquivo | Gerado por | Consumido por |
| --- | --- | --- | --- |
| IQR_OUTPUT_PARQUET_PATH / IQR_OUTPUT_CSV_PATH | output/iqr.parquet, iqr.csv | src/models/_iqr.py | src/outcome_reader.py, src/probability.py, análise humana |
| ISOFOREST_OUTPUT_PARQUET_PATH / ISOFOREST_OUTPUT_CSV_PATH | output/isoforest.parquet, isoforest.csv | src/models/_isoforest.py | src/outcome_reader.py, src/probability.py, análise humana |
| LOF_OUTPUT_PARQUET_PATH / LOF_OUTPUT_CSV_PATH | output/lof.parquet, lof.csv | src/models/_lof.py | src/outcome_reader.py, src/probability.py, análise humana |
| AUTOENCODER_OUTPUT_PARQUET_PATH / AUTOENCODER_OUTPUT_CSV_PATH | output/autoencoder.parquet, autoencoder.csv | src/models/_autoencoder.py | src/outcome_reader.py, src/probability.py, análise humana |
| TCN_AUTOENCODER_OUTPUT_PARQUET_PATH / TCN_AUTOENCODER_OUTPUT_CSV_PATH | output/tcnautoencoder.parquet, tcnautoencoder.csv | src/models/_tcnautoencoder.py | src/outcome_reader.py, src/probability.py, análise humana |
| ECOD_OUTPUT_PARQUET_PATH / ECOD_OUTPUT_CSV_PATH | output/ecod.parquet, ecod.csv | src/models/_ecod.py | src/outcome_reader.py, src/probability.py, análise humana |
| HBOS_OUTPUT_PARQUET_PATH / HBOS_OUTPUT_CSV_PATH | output/hbos.parquet, hbos.csv | src/models/_hbos.py | src/outcome_reader.py, src/probability.py, análise humana |
| COPOD_OUTPUT_PARQUET_PATH / COPOD_OUTPUT_CSV_PATH | output/copod.parquet, copod.csv | src/models/_copod.py | src/outcome_reader.py, src/probability.py, análise humana |
| BENFORDREGRESSION_OUTPUT_PARQUET_PATH / BENFORDREGRESSION_OUTPUT_CSV_PATH | output/benfordregression.parquet, benfordregression.csv | src/models/_benfordregression.py | src/outcome_reader.py, src/probability.py, análise humana |
| KDEADAPTIVE_OUTPUT_PARQUET_PATH / KDEADAPTIVE_OUTPUT_CSV_PATH | output/kdeadaptive.parquet, kdeadaptive.csv | src/models/_kdeadaptive.py | src/outcome_reader.py, src/probability.py, análise humana |
| EIF_OUTPUT_PARQUET_PATH / EIF_OUTPUT_CSV_PATH | output/eif.parquet, eif.csv | src/models/_eif.py | src/outcome_reader.py, src/probability.py, análise humana |
| KNN_OUTPUT_PARQUET_PATH / KNN_OUTPUT_CSV_PATH | output/knn.parquet, knn.csv | src/models/_knn.py | src/outcome_reader.py, src/probability.py, análise humana |
| FABOD_OUTPUT_PARQUET_PATH / FABOD_OUTPUT_CSV_PATH | output/fastabod.parquet, fastabod.csv | src/models/_fastabod.py | src/outcome_reader.py, src/probability.py, análise humana |
| MCD_OUTPUT_PARQUET_PATH / MCD_OUTPUT_CSV_PATH | output/mcd.parquet, mcd.csv | src/models/_mcd.py | src/outcome_reader.py, src/probability.py, análise humana |
| GMM_OUTPUT_PARQUET_PATH / GMM_OUTPUT_CSV_PATH | output/gmm.parquet, gmm.csv | src/models/_gmm.py | src/outcome_reader.py, src/probability.py, análise humana |
| BENFORD_OUTPUT_PARQUET_PATH / BENFORD_OUTPUT_CSV_PATH | output/benford.parquet, benford.csv | src/models/_benford.py | Análise humana |
| ANALYZE_DIR / analyze_ia_report_[período].{html,csv,parquet} | output/analyze/analyze_ia_report_[período].html, .csv, .parquet | src/analyze_ia.py | Revisão analítica com explicabilidade via IA |

### Dicts de embedding e calibração

| Constante | Arquivo | Gerado por | Consumido por |
| --- | --- | --- | --- |
| DICT_IQR_PATH | model_artifacts/dict_iqr.json | src/features.py | src/models/_iqr.py |
| RULER_PATH | model_artifacts/ruler.json | src/features.py | src/features.py (build_score), modelos que referenciam padronização |
| DICT_ACCOUNT_AUTOENCODER_PATH / DICT_UNIT_AUTOENCODER_PATH | model_artifacts/dict_account_autoencoder.json, dict_unit_autoencoder.json | src/models/_autoencoder.py | src/models/_autoencoder.py (apenas; os modelos com embeddings e o analyze_contamination usam os dicionários IK) |
| DICT_ACCOUNT_TCN_AUTOENCODER_PATH / DICT_UNIT_TCN_AUTOENCODER_PATH | model_artifacts/dict_account_tcnautoencoder.json, dict_unit_tcnautoencoder.json | src/models/_tcnautoencoder.py | src/models/_tcnautoencoder.py |
| DICT_ACCOUNT_IK_PATH / DICT_UNIT_IK_PATH | model_artifacts/dict_account_ik.json, dict_unit_ik.json | src/train_embedding_ik.py | _isoforest.py, _eif.py, _knn.py, _lof.py e src/analyze_contamination.py (+ _single) |
| DICT_ACCOUNT_IK_TRAIN_PATH / DICT_UNIT_IK_TRAIN_PATH | model_artifacts/dict_account_ik_train.json, dict_unit_ik_train.json | src/train_embedding_ik.py (ajustados so no painel_train) | _isoforest.py, _eif.py, _knn.py, _lof.py, apenas no auxiliar do diagnostico fora da amostra |
| IK_META_PATH | model_artifacts/ik_meta.json | src/train_embedding_ik.py | Auditoria e análise de qualidade de embedding |

### Logs

| Constante | Arquivo | Gerado por | Consumido por |
| --- | --- | --- | --- |
| GENERAL_LOG_PATH | log/pipeline_log.jsonl | src/helpers.py (via get_general_logger(log_path=GENERAL_LOG_PATH) + log_execution_event) | Scripts do pipeline e revisão operacional |
| DRIFT_MONITOR_LOG_PATH | log/drift_monitor.jsonl | src/helpers.py (via get_drift_logger + log_drift_event) | Monitoramento de drift |
| TESTS_LOG_PATH | log/tests_log.jsonl | src/helpers.py (via get_tests_logger + log_test_event) | Execução/revisão de testes |
